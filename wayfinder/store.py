from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional, Tuple, Type

from sqlalchemy import Engine, create_engine, event, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from .artifacts import ArtifactReference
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
)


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
        supersedes_id: Optional[int] = None,
    ) -> GroundTruthCorrection:
        model = _CORRECTABLE.get(target_type)
        if model is None:
            raise ValueError(f"unsupported correction target: {target_type}")
        stale_keys = sorted(set(stale_stage_keys))
        with self.session() as session:
            if session.get(model, target_id) is None:
                raise ValueError(f"{target_type} {target_id} does not exist")
            if supersedes_id is not None:
                previous = session.get(GroundTruthCorrection, supersedes_id)
                if previous is None or (previous.target_type, previous.target_id) != (target_type, target_id):
                    raise ValueError("superseded correction must revise the same target")
            correction = GroundTruthCorrection(
                target_type=target_type,
                target_id=target_id,
                replacement_json=replacement_json,
                reason=reason,
                reviewer=reviewer,
                supersedes_id=supersedes_id,
                stale_stage_keys=stale_keys,
            )
            session.add(correction)
            if stale_keys:
                session.execute(
                    update(StageRun).where(StageRun.stage_key.in_(stale_keys)).values(stale=True)
                )
            session.flush()
            return correction

    def complete_stage_run(self, stage_run_id: int, output_artifact_id: int) -> StageRun:
        with self.session() as session:
            stage_run = session.get(StageRun, stage_run_id)
            if stage_run is None:
                raise ValueError(f"stage run {stage_run_id} does not exist")
            if session.get(Artifact, output_artifact_id) is None:
                raise ValueError(f"artifact {output_artifact_id} does not exist")
            if stage_run.output_artifact_id not in (None, output_artifact_id):
                raise ValueError("an idempotent stage output cannot be replaced")
            stage_run.status = "completed"
            stage_run.output_artifact_id = output_artifact_id
            stage_run.stale = False
            session.flush()
            return stage_run

    def start_stage_run(self, stage_run_id: int) -> StageRun:
        with self.session() as session:
            stage_run = session.get(StageRun, stage_run_id)
            if stage_run is None:
                raise ValueError(f"stage run {stage_run_id} does not exist")
            stage_run.status = "running"
            stage_run.error = None
            session.flush()
            return stage_run

    def fail_stage_run(self, stage_run_id: int, error: str) -> StageRun:
        with self.session() as session:
            stage_run = session.get(StageRun, stage_run_id)
            if stage_run is None:
                raise ValueError(f"stage run {stage_run_id} does not exist")
            stage_run.status = "failed"
            stage_run.error = error
            session.flush()
            return stage_run

    def stage_runs_for_job(self, job_key: str) -> list[StageRun]:
        with self.session() as session:
            return list(
                session.scalars(
                    select(StageRun)
                    .where(StageRun.job_key == job_key)
                    .order_by(StageRun.id)
                )
            )

    def close(self) -> None:
        self.engine.dispose()


def _configure_sqlite(engine: Engine) -> None:
    @event.listens_for(engine, "connect")
    def set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()
