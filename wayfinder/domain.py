from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Column,
    DDL,
    Float,
    ForeignKey,
    Integer,
    String,
    Table,
    Text,
    UniqueConstraint,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def now_ms() -> int:
    return time.time_ns() // 1_000_000


class Base(DeclarativeBase):
    pass


inference_observations = Table(
    "inference_observations",
    Base.metadata,
    Column("inference_id", ForeignKey("inferences.id", ondelete="CASCADE"), primary_key=True),
    Column("observation_id", ForeignKey("observations.id", ondelete="RESTRICT"), primary_key=True),
)

recommendation_inferences = Table(
    "recommendation_inferences",
    Base.metadata,
    Column("recommendation_id", ForeignKey("recommendations.id", ondelete="CASCADE"), primary_key=True),
    Column("inference_id", ForeignKey("inferences.id", ondelete="RESTRICT"), primary_key=True),
)


class Source(Base):
    __tablename__ = "sources"

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))
    locator: Mapped[str] = mapped_column(Text)
    content_sha256: Mapped[Optional[str]] = mapped_column(String(64), unique=True)
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at_ms: Mapped[int] = mapped_column(Integer, default=now_ms)

    segments: Mapped[List["Segment"]] = relationship(back_populates="source")


class SourcePublication(Base):
    __tablename__ = "source_publications"
    __table_args__ = (UniqueConstraint("source_id", "target_team", "meta_window_id", name="source_publication_scope"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id", ondelete="RESTRICT"), index=True)
    target_team: Mapped[str] = mapped_column(String(128))
    meta_window_id: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16))
    result_artifact_id: Mapped[Optional[int]] = mapped_column(ForeignKey("artifacts.id", ondelete="RESTRICT"))
    artifact_root: Mapped[Optional[str]] = mapped_column(Text)


class Segment(Base):
    __tablename__ = "segments"
    __table_args__ = (
        CheckConstraint("start_ms >= 0 AND end_ms > start_ms", name="segment_valid_interval"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id", ondelete="RESTRICT"), index=True)
    start_ms: Mapped[int] = mapped_column(Integer)
    end_ms: Mapped[int] = mapped_column(Integer)
    broadcast_state: Mapped[str] = mapped_column(String(32), default="unknown")
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)

    source: Mapped[Source] = relationship(back_populates="segments")
    series: Mapped[List["Series"]] = relationship(back_populates="segment")
    state_intervals: Mapped[List["StateInterval"]] = relationship(back_populates="segment")


class Series(Base):
    __tablename__ = "series"

    id: Mapped[int] = mapped_column(primary_key=True)
    segment_id: Mapped[int] = mapped_column(ForeignKey("segments.id", ondelete="RESTRICT"), index=True)
    external_id: Mapped[Optional[str]] = mapped_column(String(255), index=True)
    target_team: Mapped[str] = mapped_column(String(128))
    opponent: Mapped[str] = mapped_column(String(128))
    best_of: Mapped[Optional[int]] = mapped_column(Integer)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)

    segment: Mapped[Segment] = relationship(back_populates="series")
    map_games: Mapped[List["MapGame"]] = relationship(back_populates="series")


class MapGame(Base):
    __tablename__ = "map_games"
    __table_args__ = (UniqueConstraint("series_id", "ordinal", name="map_game_series_ordinal"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    series_id: Mapped[int] = mapped_column(ForeignKey("series.id", ondelete="RESTRICT"), index=True)
    ordinal: Mapped[int] = mapped_column(Integer)
    official_map: Mapped[str] = mapped_column(String(64))
    completed: Mapped[bool] = mapped_column(Boolean, default=False)
    truncated: Mapped[bool] = mapped_column(Boolean, default=False)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)

    series: Mapped[Series] = relationship(back_populates="map_games")
    rounds: Mapped[List["Round"]] = relationship(back_populates="map_game")


class Round(Base):
    __tablename__ = "rounds"
    __table_args__ = (UniqueConstraint("map_game_id", "number", name="round_map_game_number"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    map_game_id: Mapped[int] = mapped_column(ForeignKey("map_games.id", ondelete="RESTRICT"), index=True)
    number: Mapped[int] = mapped_column(Integer)
    setup_start_ms: Mapped[int] = mapped_column(Integer)
    live_start_ms: Mapped[Optional[int]] = mapped_column(Integer)
    resolution_ms: Mapped[Optional[int]] = mapped_column(Integer)
    winner: Mapped[Optional[str]] = mapped_column(String(128))
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)

    map_game: Mapped[MapGame] = relationship(back_populates="rounds")
    state_intervals: Mapped[List["StateInterval"]] = relationship(back_populates="round")


class StateInterval(Base):
    __tablename__ = "state_intervals"
    __table_args__ = (
        CheckConstraint("start_ms >= 0 AND end_ms > start_ms", name="state_interval_valid_interval"),
        CheckConstraint(
            "detector_confidence IS NULL OR (detector_confidence >= 0 AND detector_confidence <= 1)",
            name="state_interval_detector_confidence",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    segment_id: Mapped[int] = mapped_column(ForeignKey("segments.id", ondelete="RESTRICT"), index=True)
    round_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("rounds.id", ondelete="RESTRICT"), index=True
    )
    start_ms: Mapped[int] = mapped_column(Integer)
    end_ms: Mapped[int] = mapped_column(Integer)
    broadcast_state: Mapped[str] = mapped_column(String(32))
    game_state: Mapped[str] = mapped_column(String(32))
    round_stage: Mapped[Optional[str]] = mapped_column(String(32))
    detector_confidence: Mapped[Optional[float]] = mapped_column(Float)
    evidence_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)

    segment: Mapped[Segment] = relationship(back_populates="state_intervals")
    round: Mapped[Optional[Round]] = relationship(back_populates="state_intervals")
    raw_samples: Mapped[List["RawSample"]] = relationship(back_populates="state_interval")


class Artifact(Base):
    __tablename__ = "artifacts"

    id: Mapped[int] = mapped_column(primary_key=True)
    sha256: Mapped[str] = mapped_column(String(64), unique=True)
    relative_path: Mapped[str] = mapped_column(Text, unique=True)
    size_bytes: Mapped[int] = mapped_column(Integer)
    media_type: Mapped[Optional[str]] = mapped_column(String(255))
    created_at_ms: Mapped[int] = mapped_column(Integer, default=now_ms)


class SourceEvidence(Base):
    __tablename__ = "source_evidence"
    __table_args__ = (
        UniqueConstraint("source_id", "artifact_id", "start_ms", "end_ms", name="source_evidence_unique"),
        CheckConstraint("start_ms >= 0 AND end_ms > start_ms", name="source_evidence_interval"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id", ondelete="RESTRICT"), index=True)
    artifact_id: Mapped[int] = mapped_column(ForeignKey("artifacts.id", ondelete="RESTRICT"), index=True)
    source_sha256: Mapped[str] = mapped_column(String(64))
    start_ms: Mapped[int] = mapped_column(Integer)
    end_ms: Mapped[int] = mapped_column(Integer)


class RawSample(Base):
    __tablename__ = "raw_samples"

    id: Mapped[int] = mapped_column(primary_key=True)
    state_interval_id: Mapped[int] = mapped_column(
        ForeignKey("state_intervals.id", ondelete="RESTRICT"), index=True
    )
    timestamp_ms: Mapped[int] = mapped_column(Integer, index=True)
    artifact_id: Mapped[Optional[int]] = mapped_column(ForeignKey("artifacts.id", ondelete="RESTRICT"))
    payload_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)

    state_interval: Mapped[StateInterval] = relationship(back_populates="raw_samples")
    artifact: Mapped[Optional[Artifact]] = relationship()
    detections: Mapped[List["Detection"]] = relationship(back_populates="raw_sample")


class Detection(Base):
    __tablename__ = "detections"
    __table_args__ = (
        CheckConstraint(
            "detector_confidence >= 0 AND detector_confidence <= 1",
            name="detection_detector_confidence",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    raw_sample_id: Mapped[int] = mapped_column(ForeignKey("raw_samples.id", ondelete="RESTRICT"), index=True)
    detector_key: Mapped[str] = mapped_column(String(128))
    label: Mapped[str] = mapped_column(String(128))
    output_json: Mapped[Dict[str, Any]] = mapped_column(JSON)
    detector_confidence: Mapped[float] = mapped_column(Float)
    created_at_ms: Mapped[int] = mapped_column(Integer, default=now_ms)

    raw_sample: Mapped[RawSample] = relationship(back_populates="detections")
    observations: Mapped[List["Observation"]] = relationship(back_populates="detection")


class Observation(Base):
    __tablename__ = "observations"

    id: Mapped[int] = mapped_column(primary_key=True)
    detection_id: Mapped[int] = mapped_column(ForeignKey("detections.id", ondelete="RESTRICT"), index=True)
    kind: Mapped[str] = mapped_column(String(64))
    value_json: Mapped[Dict[str, Any]] = mapped_column(JSON)
    source_timestamp_ms: Mapped[int] = mapped_column(Integer)
    reviewed: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at_ms: Mapped[int] = mapped_column(Integer, default=now_ms)

    detection: Mapped[Detection] = relationship(back_populates="observations")
    inferences: Mapped[List["Inference"]] = relationship(
        secondary=inference_observations, back_populates="observations"
    )


class Inference(Base):
    __tablename__ = "inferences"
    __table_args__ = (
        CheckConstraint("claim_confidence >= 0 AND claim_confidence <= 1", name="inference_claim_confidence"),
        CheckConstraint("sample_size > 0", name="inference_sample_size"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(64))
    summary: Mapped[str] = mapped_column(Text)
    claim_confidence: Mapped[float] = mapped_column(Float)
    sample_size: Mapped[int] = mapped_column(Integer)
    contradictions_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list)
    unknowns_json: Mapped[List[str]] = mapped_column(JSON, default=list)
    stale: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at_ms: Mapped[int] = mapped_column(Integer, default=now_ms)

    observations: Mapped[List[Observation]] = relationship(
        secondary=inference_observations, back_populates="inferences"
    )
    recommendations: Mapped[List["Recommendation"]] = relationship(
        secondary=recommendation_inferences, back_populates="inferences"
    )


class Recommendation(Base):
    __tablename__ = "recommendations"
    __table_args__ = (
        CheckConstraint(
            "claim_confidence >= 0 AND claim_confidence <= 1", name="recommendation_claim_confidence"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    text: Mapped[str] = mapped_column(Text)
    claim_confidence: Mapped[float] = mapped_column(Float)
    stale: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at_ms: Mapped[int] = mapped_column(Integer, default=now_ms)

    inferences: Mapped[List[Inference]] = relationship(
        secondary=recommendation_inferences, back_populates="recommendations"
    )


class GroundTruthCorrection(Base):
    __tablename__ = "ground_truth_corrections"

    id: Mapped[int] = mapped_column(primary_key=True)
    correction_kind: Mapped[str] = mapped_column(String(32), default="record", index=True)
    map_game_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("map_games.id", ondelete="RESTRICT"), index=True
    )
    target_type: Mapped[str] = mapped_column(String(64), index=True)
    target_id: Mapped[int] = mapped_column(Integer, index=True)
    replacement_json: Mapped[Dict[str, Any]] = mapped_column(JSON)
    reason: Mapped[str] = mapped_column(Text)
    reviewer: Mapped[str] = mapped_column(String(128))
    review_item_key: Mapped[Optional[str]] = mapped_column(String(64), index=True)
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(64), unique=True)
    supersedes_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("ground_truth_corrections.id", ondelete="RESTRICT")
    )
    stale_stage_keys: Mapped[List[str]] = mapped_column(JSON, default=list)
    created_at_ms: Mapped[int] = mapped_column(Integer, default=now_ms)

    supersedes: Mapped[Optional["GroundTruthCorrection"]] = relationship(remote_side=[id])


class StageRun(Base):
    __tablename__ = "stage_runs"
    __table_args__ = (
        UniqueConstraint("stage_key", "idempotency_key", name="stage_run_idempotency"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    map_game_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("map_games.id", ondelete="RESTRICT"), index=True
    )
    job_key: Mapped[str] = mapped_column(String(128), index=True)
    stage_key: Mapped[str] = mapped_column(String(128), index=True)
    idempotency_key: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(32), default="pending")
    input_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    output_artifact_id: Mapped[Optional[int]] = mapped_column(ForeignKey("artifacts.id", ondelete="RESTRICT"))
    stale: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    error: Mapped[Optional[str]] = mapped_column(Text)
    created_at_ms: Mapped[int] = mapped_column(Integer, default=now_ms)
    updated_at_ms: Mapped[int] = mapped_column(Integer, default=now_ms, onupdate=now_ms)

    output_artifact: Mapped[Optional[Artifact]] = relationship()


class VetoForecastRecord(Base):
    __tablename__ = "veto_forecasts"

    id: Mapped[int] = mapped_column(primary_key=True)
    series_key: Mapped[str] = mapped_column(String(255), index=True)
    forecast_json: Mapped[Dict[str, Any]] = mapped_column(JSON)
    created_at_ms: Mapped[int] = mapped_column(Integer, default=now_ms)

    outcome: Mapped[Optional["VetoOutcomeRecord"]] = relationship(
        back_populates="forecast"
    )


class VetoOutcomeRecord(Base):
    __tablename__ = "veto_outcomes"
    __table_args__ = (UniqueConstraint("forecast_id", name="veto_outcome_forecast"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    forecast_id: Mapped[int] = mapped_column(
        ForeignKey("veto_forecasts.id", ondelete="RESTRICT"), index=True
    )
    outcome_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON)
    evaluation_json: Mapped[Dict[str, Any]] = mapped_column(JSON)
    occurred_at_ms: Mapped[int] = mapped_column(Integer)
    recorded_at_ms: Mapped[int] = mapped_column(Integer, default=now_ms)
    backfilled: Mapped[bool] = mapped_column(Boolean, index=True)

    forecast: Mapped[VetoForecastRecord] = relationship(back_populates="outcome")


for operation in ("UPDATE", "DELETE"):
    event.listen(
        VetoForecastRecord.__table__,
        "after_create",
        DDL(
            f"CREATE TRIGGER IF NOT EXISTS veto_forecasts_no_{operation.lower()} "
            f"BEFORE {operation} ON veto_forecasts BEGIN "
            "SELECT RAISE(ABORT, 'stored veto forecasts are immutable'); END"
        ).execute_if(dialect="sqlite"),
    )


event.listen(
    Detection.__table__,
    "after_create",
    DDL(
        "CREATE TRIGGER IF NOT EXISTS detections_no_update "
        "BEFORE UPDATE ON detections BEGIN "
        "SELECT RAISE(ABORT, 'detector output is immutable'); END"
    ).execute_if(dialect="sqlite"),
)
event.listen(
    Detection.__table__,
    "after_create",
    DDL(
        "CREATE TRIGGER IF NOT EXISTS detections_no_delete "
        "BEFORE DELETE ON detections BEGIN "
        "SELECT RAISE(ABORT, 'detector output is immutable'); END"
    ).execute_if(dialect="sqlite"),
)
