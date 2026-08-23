from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict
from typing import Any, Iterable, Mapping

from sqlalchemy import select

from wayfinder.artifacts import ArtifactReference, ArtifactStore
from wayfinder.domain import MapGame, Segment, Series, StageRun
from wayfinder.ingest import Ingestor
from wayfinder.jobs import JobRunner
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


class LocalWorkflowService:
    """Local workflow API over the existing durable Wayfinder services."""

    def __init__(self, store: WayfinderStore, artifacts: ArtifactStore):
        self.store = store
        self.artifacts = artifacts
        self.runner = JobRunner(store)
        self.ingestor = Ingestor(store=store, artifacts=artifacts)

    def submit_batch(
        self, *, sources: Iterable[str], target_team: str, meta_window_id: str
    ) -> dict[str, Any]:
        rows = [str(source).strip() for source in sources if str(source).strip()]
        if not rows:
            raise ValueError("Add at least one local path or supported video URL")
        if len(rows) > 100:
            raise ValueError("A batch can contain at most 100 sources")
        team = " ".join(target_team.split())
        window = " ".join(meta_window_id.split())
        if not team or not window:
            raise ValueError("Target Team and Meta Window are required")
        if len(team) > 128 or len(window) > 128:
            raise ValueError("Target Team and Meta Window must be 128 characters or fewer")

        batch_id = str(uuid.uuid4())
        job_key = self._batch_key(batch_id)
        common = {"target_team": team, "meta_window_id": window}
        self.store.get_or_create_stage_run(
            job_key=job_key,
            stage_key="batch",
            idempotency_key=job_key,
            input_json={**common, "sources": rows},
        )
        for index, source in enumerate(rows):
            self.store.get_or_create_stage_run(
                job_key=job_key,
                stage_key=f"source:{index}",
                idempotency_key=f"{job_key}:source:{index}:{_digest(source)}",
                input_json={**common, "source": source, "index": index},
            )
        return self.batch(batch_id)

    def run_batch(self, batch_id: str) -> None:
        batch = self.batch(batch_id)
        job_key = self._batch_key(batch_id)

        def run_all() -> ArtifactReference:
            outcomes = []
            for source in batch["sources"]:
                index = source["index"]
                raw_source = source["source"]
                stage_key = f"source:{index}"

                def ingest_one() -> ArtifactReference:
                    result = self.ingestor.ingest(
                        raw_source,
                        target_team_hint=batch["target_team"],
                        job_key=self._source_job_key(batch_id, index),
                    )
                    return self.artifacts.put_bytes(
                        json.dumps(
                            {**asdict(result), "meta_window_id": batch["meta_window_id"]},
                            sort_keys=True,
                        ).encode(),
                        "application/json",
                    )

                try:
                    result = self.runner.run_stage(
                        job_key=job_key,
                        stage_key=stage_key,
                        idempotency_key=f"{job_key}:source:{index}:{_digest(raw_source)}",
                        operation=ingest_one,
                        input_json={
                            "source": raw_source,
                            "index": index,
                            "target_team": batch["target_team"],
                            "meta_window_id": batch["meta_window_id"],
                        },
                    )
                    outcomes.append({"index": index, "artifact_id": result.artifact.id})
                except Exception as error:  # One bad VOD must not stop a bulk batch.
                    outcomes.append({"index": index, "error": str(error)})
            return self.artifacts.put_bytes(
                json.dumps({"sources": outcomes}, sort_keys=True).encode(),
                "application/json",
            )

        try:
            self.runner.run_stage(
                job_key=job_key,
                stage_key="batch",
                idempotency_key=job_key,
                operation=run_all,
                input_json={
                    "sources": [row["source"] for row in batch["sources"]],
                    "target_team": batch["target_team"],
                    "meta_window_id": batch["meta_window_id"],
                },
            )
        except Exception:
            # JobRunner has already recorded the actionable error for polling clients.
            return

    def batch(self, batch_id: str) -> dict[str, Any]:
        job_key = self._batch_key(batch_id)
        runs = self.store.stage_runs_for_job(job_key)
        batch_run = next((run for run in runs if run.stage_key == "batch"), None)
        if batch_run is None:
            raise ValueError("Batch not found")

        source_runs = sorted(
            (run for run in runs if run.stage_key.startswith("source:")),
            key=lambda run: int(run.stage_key.split(":", 1)[1]),
        )
        sources = [self._source_payload(batch_id, run) for run in source_runs]
        failed = sum(row["status"] == "failed" for row in sources)
        completed = sum(row["status"] == "completed" for row in sources)
        terminal = completed + failed
        if batch_run.status == "failed":
            status = "failed"
        elif terminal < len(sources):
            status = "processing" if batch_run.status == "running" else "pending"
        elif failed:
            status = "partial"
        else:
            status = "completed"

        return {
            "id": batch_id,
            "status": status,
            "progress": round(100 * terminal / len(sources)) if sources else 100,
            "target_team": batch_run.input_json.get("target_team", ""),
            "meta_window_id": batch_run.input_json.get("meta_window_id", ""),
            "sources": sources,
            "map_games": self._map_games(sources),
            "error": batch_run.error,
        }

    def dossier(self, *, target_team: str, meta_window_id: str) -> dict[str, Any]:
        with self.store.session() as session:
            runs = list(
                session.scalars(
                    select(StageRun)
                    .where(
                        StageRun.stage_key == "dossier",
                        StageRun.status == "completed",
                        StageRun.stale.is_(False),
                    )
                    .order_by(StageRun.id.desc())
                )
            )
        for run in runs:
            inputs = run.input_json or {}
            if (
                str(inputs.get("target_team", "")).casefold() != target_team.casefold()
                or inputs.get("meta_window_id") != meta_window_id
                or run.output_artifact_id is None
            ):
                continue
            payload = self._artifact_json(run.output_artifact_id)
            if _valid_dossier_payload(payload, target_team, meta_window_id):
                review = ReviewService(self.store)
                blocked = []
                for map_game_id in _dossier_map_game_ids(payload):
                    try:
                        ready = review.readiness(map_game_id).ready
                    except ValueError:
                        ready = False
                    if not ready:
                        blocked.append(map_game_id)
                if blocked:
                    unknowns = list(payload["unknowns"])
                    unknowns.append(
                        "Critical review or recomputation is still required for one or more Map Games"
                    )
                    return {
                        **payload,
                        "unknowns": list(dict.fromkeys(unknowns)),
                        "blocking_map_game_ids": blocked,
                        "partial": True,
                    }
                return {**payload, "partial": False}
        return {
            "target_team": target_team,
            "meta_window_id": meta_window_id,
            "emergency_brief": {
                "strengths": [],
                "weaknesses": [],
                "tells": [],
                "ranked_counterplay": [],
                "veto_forecast": None,
                "unknowns": ["No completed evidence-backed dossier is available"],
            },
            "map_playbooks": [],
            "pattern_library": {"claims": [], "unknowns": ["No reviewed patterns available"]},
            "round_explorer": {"rounds": [], "unknowns": ["No reviewed rounds available"]},
            "veto_forecast": None,
            "unknowns": ["Analysis is incomplete or awaiting critical review"],
            "partial": True,
        }

    def _source_payload(self, batch_id: str, run: StageRun) -> dict[str, Any]:
        index = int(run.stage_key.split(":", 1)[1])
        source = str(run.input_json.get("source", ""))
        planned = ["source_probe", "source_acquire"] if source.startswith(("http://", "https://")) else ["source_acquire"]
        inner_runs = {
            row.stage_key: row
            for row in self.store.stage_runs_for_job(self._source_job_key(batch_id, index))
        }
        result = self._artifact_json(run.output_artifact_id) if run.output_artifact_id else None
        stages = [
            {
                "key": key,
                "status": (
                    inner_runs[key].status
                    if key in inner_runs
                    else "completed"
                    if run.status == "completed" and result is not None
                    else "pending"
                ),
                "error": inner_runs[key].error if key in inner_runs else None,
            }
            for key in planned
        ]
        return {
            "index": index,
            "source": source,
            "status": run.status,
            "progress": round(
                100 * sum(row["status"] == "completed" for row in stages) / len(stages)
            ),
            "stages": stages,
            "result": result,
            "error": run.error,
        }

    def _map_games(self, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
        source_ids = [
            row["result"].get("source_id")
            for row in sources
            if isinstance(row.get("result"), dict) and row["result"].get("source_id")
        ]
        if not source_ids:
            return []
        with self.store.session() as session:
            games = list(
                session.scalars(
                    select(MapGame)
                    .join(Series, MapGame.series_id == Series.id)
                    .join(Segment, Series.segment_id == Segment.id)
                    .where(Segment.source_id.in_(source_ids))
                    .order_by(MapGame.id)
                )
            )
            rows = [
                {
                    "id": game.id,
                    "official_map": game.official_map,
                    "ordinal": game.ordinal,
                    "target_team": game.series.target_team,
                    "opponent": game.series.opponent,
                    "completed": game.completed,
                    "truncated": game.truncated,
                }
                for game in games
            ]
        review = ReviewService(self.store)
        for row in rows:
            readiness = review.readiness(row["id"])
            row.update(readiness.to_dict())
        return rows

    def _artifact_json(self, artifact_id: int | None) -> Any:
        artifact = self.store.artifact(artifact_id) if artifact_id is not None else None
        if artifact is None:
            return None
        path = self.artifacts.resolve(
            ArtifactReference(
                artifact.sha256,
                artifact.relative_path,
                artifact.size_bytes,
                artifact.media_type,
            )
        )
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    @staticmethod
    def _batch_key(batch_id: str) -> str:
        try:
            return f"batch:{uuid.UUID(batch_id)}"
        except ValueError as error:
            raise ValueError("Batch not found") from error

    @staticmethod
    def _source_job_key(batch_id: str, index: int) -> str:
        return f"batch:{batch_id}:source:{index}:ingest"


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _valid_dossier_payload(
    payload: Any, target_team: str, meta_window_id: str
) -> bool:
    if not isinstance(payload, Mapping):
        return False
    if str(payload.get("target_team", "")).casefold() != target_team.casefold():
        return False
    if payload.get("meta_window_id") != meta_window_id:
        return False
    brief = payload.get("emergency_brief")
    patterns = payload.get("pattern_library")
    rounds = payload.get("round_explorer")
    playbooks = payload.get("map_playbooks")
    if not all(
        (
            isinstance(brief, Mapping),
            isinstance(patterns, Mapping),
            isinstance(rounds, Mapping),
            isinstance(playbooks, list),
            isinstance(payload.get("unknowns"), list),
        )
    ):
        return False
    claim_groups = (
        brief.get("strengths"),
        brief.get("weaknesses"),
        brief.get("tells"),
        patterns.get("claims"),
    )
    recommendation_groups = (brief.get("ranked_counterplay"),)
    if not all(isinstance(rows, list) for rows in claim_groups + recommendation_groups):
        return False
    if not isinstance(brief.get("unknowns"), list) or not isinstance(
        patterns.get("unknowns"), list
    ):
        return False
    if not isinstance(rounds.get("rounds"), list) or not isinstance(
        rounds.get("unknowns"), list
    ):
        return False
    for playbook in playbooks:
        if not isinstance(playbook, Mapping):
            return False
        if not all(
            isinstance(playbook.get(key), list)
            for key in ("map_games", "claims", "ranked_counterplay", "unknowns")
        ):
            return False
        claim_groups += (playbook["claims"],)
        recommendation_groups += (playbook["ranked_counterplay"],)
    return all(_valid_claim(row) for rows in claim_groups for row in rows) and all(
        _valid_recommendation(row) for rows in recommendation_groups for row in rows
    )


def _valid_claim(value: Any) -> bool:
    return _valid_evidence_record(value, "inference") and isinstance(
        value.get("label"), str
    )


def _valid_recommendation(value: Any) -> bool:
    return _valid_evidence_record(value, "recommendation") and all(
        isinstance(value.get(key), str) and value[key]
        for key in ("inference_id", "trigger", "proposed_response", "expected_tradeoff")
    )


def _valid_evidence_record(value: Any, record_type: str) -> bool:
    if not isinstance(value, Mapping) or value.get("record_type") != record_type:
        return False
    if not isinstance(value.get("id"), str) or not value["id"]:
        return False
    if not all(
        isinstance(value.get(key), list)
        for key in (
            "supporting_observation_ids",
            "evidence_ids",
            "supporting_rounds",
            "contradictory_evidence_ids",
            "unknowns",
        )
    ):
        return False
    confidence = value.get("confidence")
    return (
        isinstance(value.get("sample_size"), int)
        and not isinstance(value["sample_size"], bool)
        and value["sample_size"] > 0
        and isinstance(value.get("denominator"), int)
        and not isinstance(value["denominator"], bool)
        and value["denominator"] > 0
        and isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and 0 <= confidence <= 1
        and bool(value["supporting_observation_ids"])
        and bool(value["evidence_ids"])
    )


def _dossier_map_game_ids(payload: Mapping[str, Any]) -> list[int]:
    values = []
    for playbook in payload.get("map_playbooks", []):
        values.extend(playbook.get("map_games", []))
    values.extend(
        row.get("map_game_id") for row in payload["round_explorer"].get("rounds", [])
    )
    return sorted(
        {
            int(value)
            for value in values
            if (isinstance(value, int) and not isinstance(value, bool))
            or (isinstance(value, str) and value.isdigit())
        }
    )
