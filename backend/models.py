from sqlalchemy import Column, String, Integer, Float, JSON, ForeignKey, Boolean, Text
from sqlalchemy.orm import relationship, Mapped, mapped_column
try:
    from .database import Base
except ImportError:  # Support running the backend directory as a script.
    from database import Base
from typing import Optional, List

class Analysis(Base):
    __tablename__ = "analyses"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ext_id: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    map: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    
    events = relationship("Event", back_populates="analysis", cascade="all, delete-orphan")
    rounds = relationship("Round", back_populates="analysis", cascade="all, delete-orphan")
    conclusions = relationship("StrategicConclusion", back_populates="analysis", cascade="all, delete-orphan")

class Event(Base):
    __tablename__ = "events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    timestamp_ms: Mapped[int] = mapped_column(Integer, index=True)
    event_type: Mapped[str] = mapped_column(String(64), index=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    detection_method: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    details: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    analysis = relationship("Analysis", back_populates="events")

class Round(Base):
    __tablename__ = "analysis_rounds"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    number: Mapped[int] = mapped_column(Integer)
    start_ts: Mapped[int] = mapped_column(Integer)
    end_ts: Mapped[int] = mapped_column(Integer)
    winner: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    spike_plant_site: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    details: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    analysis = relationship("Analysis", back_populates="rounds")

class StrategicConclusion(Base):
    __tablename__ = "strategic_conclusions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    text: Mapped[str] = mapped_column(Text)
    team: Mapped[Optional[str]] = mapped_column(String(32), nullable=True) # Ally/Enemy
    side: Mapped[Optional[str]] = mapped_column(String(32), nullable=True) # Attack/Defense
    location: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    destination: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    details: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    analysis = relationship("Analysis", back_populates="conclusions")

class JobStatus(Base):
    __tablename__ = "job_status"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    status: Mapped[str] = mapped_column(String(32), default="pending") # pending, processing, completed, failed
    progress: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    result_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True) # ID of created analysis
    created_at: Mapped[int] = mapped_column(Integer)
    updated_at: Mapped[int] = mapped_column(Integer)


