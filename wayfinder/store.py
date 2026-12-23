from __future__ import annotations

import hashlib
import json
import fcntl
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
)

from sqlalchemy import Engine, create_engine, delete, event, select, text, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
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
    SourceEvidence,
    SourcePublication,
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
_PROCESS_LOCKS = threading.local()
_LOCK_HANDLES: set[Any] = set()


def _close_inherited_locks() -> None:
    for handle in tuple(_LOCK_HANDLES):
        handle.close()
    _LOCK_HANDLES.clear()
    _PROCESS_LOCKS.held = set()


os.register_at_fork(after_in_child=_close_inherited_locks)


def _merge_source(source: Source, kind: str, locator: str, metadata: Optional[Dict[str, Any]], duration_ms: Optional[int]) -> None:
    incoming = dict(metadata or {})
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


class WayfinderStore:
    def __init__(self, database_path: Path | str):
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite+pysqlite:///{self.database_path}")
        _configure_sqlite(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)
        # The folder of the saved files, once the app has opened it. Every session knows it.
        self.artifact_root: Path | None = None
        Base.metadata.create_all(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        session = self.SessionLocal(info={"artifact_root": self.artifact_root})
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

    @contextmanager
    def process_lock(self, kind: str, key: str, *, blocking: bool = True):
        lock_dir = self.database_path.parent / (self.database_path.name + ".locks")
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / (hashlib.sha256(f"{kind}:{key}".encode()).hexdigest() + ".lock")
        if lock_path in getattr(_PROCESS_LOCKS, "held", ()):
            yield
            return
        with lock_path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            _LOCK_HANDLES.add(handle)
            try:
                _PROCESS_LOCKS.held = {*getattr(_PROCESS_LOCKS, "held", ()), lock_path}
                yield
            finally:
                # A forked child unwinding this frame owns only what it acquired itself.
                _PROCESS_LOCKS.held = _PROCESS_LOCKS.held - {lock_path}
                _LOCK_HANDLES.discard(handle)
                if not handle.closed:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def set_source_publication(self, source_id: int, target_team: str, meta_window_id: str,
                               status: str, result_artifact_id: int | None = None,
                               artifact_root: str | None = None,
                               validate: Optional[Callable[[Session], None]] = None) -> None:
        with self.session() as session:
            if validate is not None:
                session.execute(text("BEGIN IMMEDIATE"))
                validate(session)
            session.execute(sqlite_insert(SourcePublication).values(
                source_id=source_id, target_team=target_team.casefold(), meta_window_id=meta_window_id,
                status=status, result_artifact_id=result_artifact_id, artifact_root=artifact_root,
            ).on_conflict_do_update(index_elements=["source_id", "target_team", "meta_window_id"],
                set_={"status": status, "result_artifact_id": result_artifact_id, "artifact_root": artifact_root}))

    def reset_abandoned_acquisition(self, acquire_key: str, probe_key: str) -> None:
        self.reset_abandoned_stage("source_acquire", acquire_key)
        self.reset_abandoned_stage("source_probe", probe_key)

    def reset_abandoned_stage(self, stage_key: str, idempotency_key: str) -> None:
        """Free a dead worker's stage. The caller must hold the process lock every writer of this stage holds."""
        with self.session() as session:
            row = session.scalar(select(StageRun).where(StageRun.stage_key == stage_key,
                StageRun.idempotency_key == idempotency_key, StageRun.status == "running"))
            if row is not None:
                session.execute(update(StageRun).where(StageRun.id == row.id,
                    StageRun.status == "running", StageRun.updated_at_ms == row.updated_at_ms).values(
                        status="pending", error=None, updated_at_ms=max(now_ms(), row.updated_at_ms + 1)))

    def report_lock(self, target_team: str, meta_window_id: str):
        """Exclusive right to publish the per-map and corrected reports of one team and Meta Window."""
        return self.process_lock("report", json.dumps([target_team.casefold(), meta_window_id]))

    def register_artifact(self, reference: ArtifactReference) -> Artifact:
        with self.session() as session:
            session.execute(sqlite_insert(Artifact).values(sha256=reference.sha256,
                relative_path=reference.relative_path, size_bytes=reference.size_bytes,
                media_type=reference.media_type).on_conflict_do_nothing(index_elements=["sha256"]))
            return session.scalar(select(Artifact).where(Artifact.sha256 == reference.sha256))

    def artifact(self, artifact_id: int) -> Optional[Artifact]:
        with self.session() as session:
            return session.get(Artifact, artifact_id)

    def _record_source_clip(self, reference: ArtifactReference, *, source_sha256: str, start_ms: int, end_ms: int) -> None:
        with self.session() as session:
            source = session.scalar(select(Source).where(Source.content_sha256 == source_sha256))
            artifact = session.scalar(select(Artifact).where(Artifact.sha256 == reference.sha256))
            if source is None or artifact is None or artifact.media_type != "video/mp4":
                raise ValueError("source-bound clip requires a registered source and MP4 artifact")
            session.execute(sqlite_insert(SourceEvidence).values(source_id=source.id, artifact_id=artifact.id,
                source_sha256=source_sha256, start_ms=start_ms, end_ms=end_ms).on_conflict_do_nothing())
            # The same bytes always show the same length of footage, so a wider claim for them is false.
            session.execute(delete(SourceEvidence).where(SourceEvidence.source_id == source.id,
                SourceEvidence.artifact_id == artifact.id, SourceEvidence.start_ms <= start_ms,
                SourceEvidence.end_ms >= end_ms,
                SourceEvidence.end_ms - SourceEvidence.start_ms > end_ms - start_ms))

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
            # The saved metadata is read and written back whole, and a person's choice in it may not get lost in between.
            session.execute(text("BEGIN IMMEDIATE"))
            source = session.scalar(
                select(Source).where(Source.content_sha256 == content_sha256)
            )
            if source is not None:
                _merge_source(source, kind, locator, metadata_json, duration_ms)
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
                _merge_source(source, kind, locator, metadata_json, duration_ms)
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
        validate: Optional[Callable[[Session], None]] = None,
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
            if validate is not None:
                validate(session)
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

    def report_corrections(self, map_game_ids: Iterable[int]) -> list[GroundTruthCorrection]:
        """The corrections of these Map Games, oldest first, after which their saved report must be rebuilt.

        One of a reading does not count: it changes what the app read itself, which is put into a report when it opens.
        """
        with self.session() as session:
            return list(
                session.scalars(
                    select(GroundTruthCorrection)
                    .where(GroundTruthCorrection.map_game_id.in_(set(map_game_ids)),
                           GroundTruthCorrection.correction_kind != "reading")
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

    def replace_lost_output(self, stage_run_id: int, lost_artifact_id: int, artifact_id: int) -> StageRun:
        """Give a completed stage the file that was made in place of a lost one. The first of two programs wins."""

        with self.session() as session:
            session.execute(update(StageRun).where(
                StageRun.id == stage_run_id, StageRun.status == "completed", StageRun.output_artifact_id == lost_artifact_id,
            ).values(output_artifact_id=artifact_id))
            stage_run = session.get(StageRun, stage_run_id)
            if stage_run is None or stage_run.output_artifact_id is None:
                raise RuntimeError(f"stage run {stage_run_id} disappeared")
            return stage_run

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
