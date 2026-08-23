from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from .artifacts import ArtifactReference
from .domain import Artifact, StageRun
from .store import WayfinderStore


@dataclass(frozen=True)
class StageResult:
    run: StageRun
    artifact: Artifact
    resumed: bool


@dataclass(frozen=True)
class JobProgress:
    job_key: str
    completed: int
    total: int
    percent: int
    status: str
    current_stage: Optional[str] = None


class JobRunner:
    """Run small local stages using StageRun as the durable queue."""

    def __init__(self, store: WayfinderStore):
        self.store = store

    def run_stage(
        self,
        *,
        job_key: str,
        stage_key: str,
        idempotency_key: str,
        operation: Callable[[], ArtifactReference],
        input_json: Optional[dict] = None,
        map_game_id: Optional[int] = None,
    ) -> StageResult:
        stage, _created = self.store.get_or_create_stage_run(
            job_key=job_key,
            stage_key=stage_key,
            idempotency_key=idempotency_key,
            input_json=input_json,
            map_game_id=map_game_id,
        )
        if stage.status == "completed" and not stage.stale:
            artifact = (
                self.store.artifact(stage.output_artifact_id)
                if stage.output_artifact_id is not None
                else None
            )
            if artifact is None:
                raise RuntimeError("completed stage has no output artifact")
            return StageResult(stage, artifact, True)
        if stage.stale:
            raise RuntimeError("stale stage requires a new idempotency key")

        self.store.start_stage_run(stage.id)
        try:
            reference = operation()
            artifact = self.store.register_artifact(reference)
            completed = self.store.complete_stage_run(stage.id, artifact.id)
            return StageResult(completed, artifact, False)
        except Exception as error:
            self.store.fail_stage_run(stage.id, str(error))
            raise

    def progress(self, job_key: str, total: int) -> JobProgress:
        runs = self.store.stage_runs_for_job(job_key)
        completed = sum(run.status == "completed" and not run.stale for run in runs)
        current = next((run.stage_key for run in runs if run.status == "running"), None)
        if any(run.status == "failed" for run in runs):
            status = "failed"
        elif total and completed >= total:
            status = "completed"
        elif current:
            status = "running"
        else:
            status = "pending"
        percent = 100 if total == 0 else min(100, completed * 100 // total)
        return JobProgress(job_key, completed, total, percent, status, current)
