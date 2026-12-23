from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

from .artifacts import ArtifactReference, ArtifactStore
from .domain import Artifact, StageRun
from .store import WayfinderStore


STAGE_WAIT_TIMEOUT_SECONDS = 30.0
STAGE_WAIT_INTERVAL_SECONDS = 0.05


class StageBusyError(RuntimeError):
    pass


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

    def __init__(self, store: WayfinderStore, artifacts: Optional[ArtifactStore] = None):
        """With artifacts, a completed stage whose saved file is gone makes it again."""

        self.store = store
        self.artifacts = artifacts

    def run_stage(
        self,
        *,
        job_key: str,
        stage_key: str,
        idempotency_key: str,
        operation: Callable[[], ArtifactReference],
        input_json: Optional[dict] = None,
        map_game_id: Optional[int] = None,
        recover_abandoned: bool = False,
        remake: Optional[Callable[[Artifact], ArtifactReference]] = None,
    ) -> StageResult:
        """Run or resume one stage.

        remake takes the place of operation when a completed stage has lost its file, and is given what was saved.

        Pass recover_abandoned only while holding the process lock that every writer of this stage holds:
        a stage still marked running then belongs to a dead worker.
        """
        if recover_abandoned:
            self.store.reset_abandoned_stage(stage_key, idempotency_key)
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
            if self._has_file(artifact):
                return StageResult(stage, artifact, True)
            return self._make_again(stage, artifact, remake or (lambda _saved: operation()))
        if stage.stale:
            raise RuntimeError("stale stage requires a new idempotency key")

        stage, acquired = self.store.claim_stage_run(
            stage.id, expected_updated_at_ms=stage.updated_at_ms
        )
        if not acquired:
            return self._wait_for_stage(stage)

        owner_version = stage.updated_at_ms
        try:
            reference = operation()
            artifact = self.store.register_artifact(reference)
            completed = self.store.complete_stage_run(
                stage.id,
                artifact.id,
                owner_updated_at_ms=owner_version,
            )
            return StageResult(completed, artifact, False)
        except Exception as error:
            try:
                self.store.fail_stage_run(
                    stage.id,
                    str(error),
                    owner_updated_at_ms=owner_version,
                )
            except RuntimeError:
                pass  # A newer owner or completed run keeps its terminal state.
            raise

    def _has_file(self, artifact: Artifact) -> bool:
        # Only a look at the folder. To read the file as well would cost every start the time of a whole recording.
        return self.artifacts is None or self.artifacts.resolve(ArtifactReference(
            artifact.sha256, artifact.relative_path, artifact.size_bytes, artifact.media_type)).is_file()

    def _make_again(
        self, stage: StageRun, artifact: Artifact, operation: Callable[[Artifact], ArtifactReference]
    ) -> StageResult:
        """The stage stays completed meanwhile, so a failure here leaves the next run to try again."""

        reference = operation(artifact)
        if reference.sha256 != artifact.sha256:
            # Some files also say how long the reading took, so they never come out the same twice.
            made = self.store.register_artifact(reference)
            stage = self.store.replace_lost_output(stage.id, artifact.id, made.id)
            artifact = self.store.artifact(stage.output_artifact_id)
        return StageResult(stage, artifact, False)

    def _wait_for_stage(self, stage: StageRun) -> StageResult:
        deadline = time.monotonic() + STAGE_WAIT_TIMEOUT_SECONDS
        while True:
            current = self.store.stage_run(stage.id)
            if current is None:
                raise RuntimeError(f"stage run {stage.id} disappeared")
            if current.status == "completed" and not current.stale:
                artifact = (
                    self.store.artifact(current.output_artifact_id)
                    if current.output_artifact_id is not None
                    else None
                )
                if artifact is None:
                    raise RuntimeError("completed stage has no output artifact")
                return StageResult(current, artifact, True)
            if current.status == "failed":
                raise RuntimeError(current.error or "concurrent stage owner failed")
            if current.stale:
                raise RuntimeError("stale stage requires a new idempotency key")
            if current.status != "running":
                raise StageBusyError("concurrent stage owner was interrupted")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise StageBusyError(
                    f"stage {current.stage_key} is still running in another local worker"
                )
            time.sleep(min(STAGE_WAIT_INTERVAL_SECONDS, remaining))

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
