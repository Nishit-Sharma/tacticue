from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    Iterator,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
)

from sqlalchemy import Engine, create_engine, event, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from .artifacts import ArtifactReference
from .corrections import validate_active_correction_ownership
from .domain import (
    Artifact,
    Base,
    Detection,
    GroundTruthCorrection,
    Inference,
    MapGame,
    Observation,
    RawSample,
    Recommendation,
    Round,
    Segment,
    Series,
    Source,
    StageRun,
    StateInterval,
    VetoForecastRecord,
    VetoOutcomeRecord,
    inference_observations,
    now_ms,
    recommendation_inferences,
)

if TYPE_CHECKING:
    from .analysis.veto import VetoForecast


_CORRECTABLE: Dict[str, Type[Base]] = {
    model.__tablename__: model
    for model in (
        Source,
        Segment,
        Series,
        MapGame,
        Round,
        StateInterval,
        RawSample,
        Detection,
        Observation,
        Inference,
        Recommendation,
    )
}


class WayfinderStore:
    def __init__(self, database_path: Path | str):
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite+pysqlite:///{self.database_path}")
        _configure_sqlite(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)
        Base.metadata.create_all(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def journal_mode(self) -> str:
        with self.engine.connect() as connection:
            return str(connection.exec_driver_sql("PRAGMA journal_mode").scalar_one()).lower()

    def register_artifact(self, reference: ArtifactReference) -> Artifact:
        with self.session() as session:
            artifact = session.scalar(select(Artifact).where(Artifact.sha256 == reference.sha256))
            if artifact is not None:
                return artifact
            artifact = Artifact(
                sha256=reference.sha256,
                relative_path=reference.relative_path,
                size_bytes=reference.size_bytes,
                media_type=reference.media_type,
            )
            session.add(artifact)
            session.flush()
            return artifact

    def artifact(self, artifact_id: int) -> Optional[Artifact]:
        with self.session() as session:
            return session.get(Artifact, artifact_id)

    def get_or_create_source(
        self,
        *,
        kind: str,
        locator: str,
        content_sha256: str,
        duration_ms: Optional[int] = None,
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Source, bool]:
        with self.session() as session:
            source = session.scalar(
                select(Source).where(Source.content_sha256 == content_sha256)
            )
            if source is not None:
                incoming = dict(metadata_json or {})
                merged = {**source.metadata_json, **incoming}
                aliases = list(source.metadata_json.get("locators", []))
                alias = {"kind": kind, "locator": locator}
                if alias not in aliases:
                    aliases.append(alias)
                merged["locators"] = aliases
                for key in ("probes", "target_team_hints"):
                    values = list(source.metadata_json.get(key, []))
                    for value in incoming.get(key, []):
                        if value not in values:
                            values.append(value)
                    if values:
                        merged[key] = values
                source.metadata_json = merged
                if source.duration_ms is None and duration_ms is not None:
                    source.duration_ms = duration_ms
                return source, False

            metadata = dict(metadata_json or {})
            metadata["locators"] = [{"kind": kind, "locator": locator}]
            source = Source(
                kind=kind,
                locator=locator,
                content_sha256=content_sha256,
                duration_ms=duration_ms,
                metadata_json=metadata,
            )
            session.add(source)
            try:
                session.flush()
            except IntegrityError:
                session.rollback()
                source = session.scalar(
                    select(Source).where(Source.content_sha256 == content_sha256)
                )
                if source is None:
                    raise
                return source, False
            return source, True

    def get_or_create_stage_run(
        self,
        *,
        job_key: str,
        stage_key: str,
        idempotency_key: str,
        map_game_id: Optional[int] = None,
        input_json: Optional[Dict[str, Any]] = None,
    ) -> Tuple[StageRun, bool]:
        with self.session() as session:
            existing = session.scalar(
                select(StageRun).where(
                    StageRun.stage_key == stage_key,
                    StageRun.idempotency_key == idempotency_key,
                )
            )
            if existing is not None:
                return existing, False
            stage_run = StageRun(
                map_game_id=map_game_id,
                job_key=job_key,
                stage_key=stage_key,
                idempotency_key=idempotency_key,
                input_json=input_json or {},
            )
            session.add(stage_run)
            try:
                session.flush()
            except IntegrityError:
                session.rollback()
                existing = session.scalar(
                    select(StageRun).where(
                        StageRun.stage_key == stage_key,
                        StageRun.idempotency_key == idempotency_key,
                    )
                )
                if existing is None:
                    raise
                return existing, False
            return stage_run, True

    def apply_correction(
        self,
        *,
        target_type: str,
        target_id: int,
        replacement_json: Dict[str, Any],
        reason: str,
        reviewer: str,
        stale_stage_keys: Iterable[str],
        correction_kind: str = "record",
        map_game_id: Optional[int] = None,
        review_item_key: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        supersedes_id: Optional[int] = None,
    ) -> GroundTruthCorrection:
        model = _CORRECTABLE.get(target_type)
        if model is None:
            raise ValueError(f"unsupported correction target: {target_type}")
        stale_keys = sorted(set(stale_stage_keys))
        correction_key = idempotency_key or _correction_key(
            correction_kind=correction_kind,
            map_game_id=map_game_id,
            target_type=target_type,
            target_id=target_id,
            replacement_json=replacement_json,
            reason=reason,
            reviewer=reviewer,
            review_item_key=review_item_key,
            supersedes_id=supersedes_id,
        )
        with self.session() as session:
            session.execute(text("BEGIN IMMEDIATE"))
            if session.get(model, target_id) is None:
                raise ValueError(f"{target_type} {target_id} does not exist")
            existing = session.scalar(
                select(GroundTruthCorrection).where(
                    GroundTruthCorrection.idempotency_key == correction_key
                )
            )
            if existing is not None:
                return existing
            if supersedes_id is not None:
                previous = session.get(GroundTruthCorrection, supersedes_id)
                if previous is None:
                    raise ValueError("superseded correction does not exist")
                expected_scope = (
                    target_type,
                    target_id,
                    correction_kind,
                    map_game_id,
                    review_item_key,
                )
                previous_scope = (
                    previous.target_type,
                    previous.target_id,
                    previous.correction_kind,
                    previous.map_game_id,
                    previous.review_item_key,
                )
                if previous_scope != expected_scope:
                    raise ValueError(
                        "superseded correction must match target, kind, Map Game, and review item"
                    )
                if session.scalar(
                    select(GroundTruthCorrection.id).where(
                        GroundTruthCorrection.supersedes_id == supersedes_id
                    )
                ) is not None:
                    raise ValueError("superseded correction is not an active leaf")
            correction = GroundTruthCorrection(
                correction_kind=correction_kind,
                map_game_id=map_game_id,
                target_type=target_type,
                target_id=target_id,
                replacement_json=replacement_json,
                reason=reason,
                reviewer=reviewer,
                review_item_key=review_item_key,
                idempotency_key=correction_key,
                supersedes_id=supersedes_id,
                stale_stage_keys=stale_keys,
            )
            session.add(correction)
            session.flush()
            history = list(
                session.scalars(
                    select(GroundTruthCorrection).order_by(GroundTruthCorrection.id)
                )
            )
            validate_active_correction_ownership(history)
            if stale_keys:
                stage_filter = StageRun.stage_key.in_(stale_keys)
                if map_game_id is not None:
                    stage_filter &= StageRun.map_game_id == map_game_id
                session.execute(update(StageRun).where(stage_filter).values(stale=True))
            if map_game_id is not None:
                _invalidate_claims(session, map_game_id)
            return correction

    def corrections_for_map_game(self, map_game_id: int) -> list[GroundTruthCorrection]:
        with self.session() as session:
            return list(
                session.scalars(
                    select(GroundTruthCorrection)
                    .where(GroundTruthCorrection.map_game_id == map_game_id)
                    .order_by(GroundTruthCorrection.id)
                )
            )

    def stage_run(self, stage_run_id: int) -> Optional[StageRun]:
        with self.session() as session:
            return session.get(StageRun, stage_run_id)

    def claim_stage_run(
        self, stage_run_id: int, *, expected_updated_at_ms: int
    ) -> Tuple[StageRun, bool]:
        with self.session() as session:
            stage_run = session.get(StageRun, stage_run_id)
            if stage_run is None:
                raise ValueError(f"stage run {stage_run_id} does not exist")
            claim_version = max(now_ms(), expected_updated_at_ms + 1)
            acquired = (
                session.execute(
                    update(StageRun)
                    .where(
                        StageRun.id == stage_run_id,
                        StageRun.status.in_(("pending", "failed")),
                        StageRun.updated_at_ms == expected_updated_at_ms,
                        StageRun.stale.is_(False),
                    )
                    .values(
                        status="running",
                        error=None,
                        updated_at_ms=claim_version,
                    )
                ).rowcount
                == 1
            )
            session.expire_all()
            refreshed = session.get(StageRun, stage_run_id)
            if refreshed is None:  # pragma: no cover - guarded by the update target.
                raise ValueError(f"stage run {stage_run_id} does not exist")
            return refreshed, acquired

    def complete_stage_run(
        self,
        stage_run_id: int,
        output_artifact_id: int,
        *,
        owner_updated_at_ms: Optional[int] = None,
    ) -> StageRun:
        with self.session() as session:
            stage_run = session.get(StageRun, stage_run_id)
            if stage_run is None:
                raise ValueError(f"stage run {stage_run_id} does not exist")
            if session.get(Artifact, output_artifact_id) is None:
                raise ValueError(f"artifact {output_artifact_id} does not exist")
            if stage_run.output_artifact_id not in (None, output_artifact_id):
                raise ValueError("an idempotent stage output cannot be replaced")
            if stage_run.status == "completed":
                return stage_run
            expected_status = "running" if owner_updated_at_ms is not None else "pending"
            expected_version = (
                owner_updated_at_ms
                if owner_updated_at_ms is not None
                else stage_run.updated_at_ms
            )
            completed = session.execute(
                update(StageRun)
                .where(
                    StageRun.id == stage_run_id,
                    StageRun.status == expected_status,
                    StageRun.updated_at_ms == expected_version,
                    StageRun.stale.is_(False),
                )
                .values(
                    status="completed",
                    output_artifact_id=output_artifact_id,
                    stale=False,
                    error=None,
                    updated_at_ms=max(now_ms(), expected_version + 1),
                )
            ).rowcount
            if completed != 1:
                raise RuntimeError(f"stage run {stage_run_id} is not owned by this caller")
            session.expire_all()
            refreshed = session.get(StageRun, stage_run_id)
            if refreshed is None:  # pragma: no cover - guarded by the update target.
                raise ValueError(f"stage run {stage_run_id} does not exist")
            return refreshed

    def fail_stage_run(
        self,
        stage_run_id: int,
        error: str,
        *,
        owner_updated_at_ms: int,
    ) -> StageRun:
        with self.session() as session:
            stage_run = session.get(StageRun, stage_run_id)
            if stage_run is None:
                raise ValueError(f"stage run {stage_run_id} does not exist")
            failed = session.execute(
                update(StageRun)
                .where(
                    StageRun.id == stage_run_id,
                    StageRun.status == "running",
                    StageRun.updated_at_ms == owner_updated_at_ms,
                    StageRun.stale.is_(False),
                )
                .values(
                    status="failed",
                    error=error,
                    updated_at_ms=max(now_ms(), owner_updated_at_ms + 1),
                )
            ).rowcount
            if failed != 1:
                raise RuntimeError(f"stage run {stage_run_id} is not owned by this caller")
            session.expire_all()
            refreshed = session.get(StageRun, stage_run_id)
            if refreshed is None:  # pragma: no cover - guarded by the update target.
                raise ValueError(f"stage run {stage_run_id} does not exist")
            return refreshed

    def reset_running_stage_runs(
        self,
        job_key_prefix: str,
        *,
        map_game_ids: Iterable[int] = (),
    ) -> int:
        map_game_ids = tuple(map_game_ids)
        job_scope = (StageRun.job_key == job_key_prefix) | StageRun.job_key.startswith(
            f"{job_key_prefix}:"
        )
        if map_game_ids:
            job_scope |= StageRun.map_game_id.in_(map_game_ids)
        with self.session() as session:
            rows = list(
                session.scalars(
                    select(StageRun).where(
                        job_scope,
                        StageRun.status == "running",
                    )
                )
            )
            reset = 0
            for row in rows:
                reset += session.execute(
                    update(StageRun)
                    .where(
                        StageRun.id == row.id,
                        StageRun.status == "running",
                        StageRun.updated_at_ms == row.updated_at_ms,
                    )
                    .values(
                        status="pending",
                        error=None,
                        updated_at_ms=max(now_ms(), row.updated_at_ms + 1),
                    )
                ).rowcount
            return reset

    def stage_runs_for_job(self, job_key: str) -> list[StageRun]:
        with self.session() as session:
            return list(
                session.scalars(
                    select(StageRun)
                    .where(StageRun.job_key == job_key)
                    .order_by(StageRun.id)
                )
            )

    def record_veto_forecast(
        self,
        *,
        series_key: str,
        forecast: "VetoForecast",
    ) -> VetoForecastRecord:
        if not series_key:
            raise ValueError("series_key must be non-empty")
        record = VetoForecastRecord(
            series_key=series_key,
            forecast_json=forecast.to_dict(),
        )
        with self.session() as session:
            session.add(record)
            session.flush()
            return record

    def record_veto_outcome(
        self,
        *,
        forecast_id: int,
        actual_steps: Sequence[Mapping[str, Any]],
        occurred_at_ms: int,
    ) -> VetoOutcomeRecord:
        recorded_at_ms = now_ms()
        if occurred_at_ms < 0:
            raise ValueError("outcome timestamp cannot be negative")
        if recorded_at_ms < occurred_at_ms:
            raise ValueError("a veto outcome cannot be recorded before it occurs")
        from .analysis.veto import evaluate_serialized_forecast

        outcome_json = [dict(step) for step in actual_steps]
        with self.session() as session:
            forecast = session.get(VetoForecastRecord, forecast_id)
            if forecast is None:
                raise ValueError(f"veto forecast {forecast_id} does not exist")
            if session.scalar(
                select(VetoOutcomeRecord).where(
                    VetoOutcomeRecord.forecast_id == forecast_id
                )
            ) is not None:
                raise ValueError("a veto outcome is already recorded for this forecast")
            evaluation = evaluate_serialized_forecast(
                forecast.forecast_json, outcome_json
            )
            outcome = VetoOutcomeRecord(
                forecast_id=forecast_id,
                outcome_json=outcome_json,
                evaluation_json=evaluation.to_dict(),
                occurred_at_ms=occurred_at_ms,
                recorded_at_ms=recorded_at_ms,
                backfilled=forecast.created_at_ms >= occurred_at_ms,
            )
            session.add(outcome)
            session.flush()
            return outcome

    def veto_evaluation_summary(self) -> Dict[str, Any]:
        from .analysis.veto import summarize_veto_evaluations

        with self.session() as session:
            outcomes = list(session.scalars(select(VetoOutcomeRecord)))
        return {
            "pre_match": summarize_veto_evaluations(
                outcome.evaluation_json
                for outcome in outcomes
                if not outcome.backfilled
            ),
            "backfilled": summarize_veto_evaluations(
                outcome.evaluation_json for outcome in outcomes if outcome.backfilled
            ),
        }

    def close(self) -> None:
        self.engine.dispose()


def _configure_sqlite(engine: Engine) -> None:
    @event.listens_for(engine, "connect")
    def set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


def _correction_key(**payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _invalidate_claims(session: Session, map_game_id: int) -> None:
    inference_ids = list(
        session.scalars(
            select(inference_observations.c.inference_id)
            .join(Observation, Observation.id == inference_observations.c.observation_id)
            .join(Detection, Detection.id == Observation.detection_id)
            .join(RawSample, RawSample.id == Detection.raw_sample_id)
            .join(StateInterval, StateInterval.id == RawSample.state_interval_id)
            .join(Round, Round.id == StateInterval.round_id)
            .where(Round.map_game_id == map_game_id)
            .distinct()
        )
    )
    if not inference_ids:
        return
    recommendation_ids = list(
        session.scalars(
            select(recommendation_inferences.c.recommendation_id)
            .where(recommendation_inferences.c.inference_id.in_(inference_ids))
            .distinct()
        )
    )
    session.execute(update(Inference).where(Inference.id.in_(inference_ids)).values(stale=True))
    if recommendation_ids:
        session.execute(
            update(Recommendation)
            .where(Recommendation.id.in_(recommendation_ids))
            .values(stale=True)
        )
