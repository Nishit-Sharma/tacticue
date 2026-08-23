from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Any, List, Optional
import os
import time
import uuid
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

try:
    from .database import engine, Base, SessionLocal, store
    from .models import Analysis, Event, Round, StrategicConclusion, JobStatus
    from .serializers import build_analysis_response
except ImportError:  # Support running the backend directory as a script.
    from database import engine, Base, SessionLocal, store
    from models import Analysis, Event, Round, StrategicConclusion, JobStatus
    from serializers import build_analysis_response

from wayfinder.review import ReviewService
from wayfinder.domain import MapGame

# Initialize DB
Base.metadata.create_all(bind=engine)

app = FastAPI(title="VOD-Net Backend", version="0.2.0")

CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Dependencies
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Schemas
class AnalysisOut(BaseModel):
    id: int
    ext_id: str
    map: Optional[str]
    created_ms: Optional[int]
    count: int

class JobSubmit(BaseModel):
    video_url: str
    map_name: str = "ascent"

class JobStatusOut(BaseModel):
    job_id: str
    status: str
    progress: int
    error: Optional[str] = None
    result_id: Optional[int] = None


class CorrectionSubmit(BaseModel):
    correction_kind: str
    map_game_id: int
    target_id: int
    replacement: dict[str, Any] = Field(min_length=1)
    reason: str = Field(min_length=1)
    author: str = Field(min_length=1)
    review_item_key: Optional[str] = None
    supersedes_id: Optional[int] = None

# Endpoints

@app.get("/health")
def health():
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"ok": True, "worker": "unknown"} # TODO: Check redis ping
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.get("/review/items")
def list_review_items(map_game_id: Optional[int] = None, include_resolved: bool = False):
    try:
        return [
            item.to_dict()
            for item in ReviewService(store).review_items(
                map_game_id=map_game_id, include_resolved=include_resolved
            )
        ]
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/review/corrections")
def list_corrections(map_game_id: int):
    try:
        return ReviewService(store).corrections(map_game_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/review/corrections")
def apply_correction(payload: CorrectionSubmit):
    service = ReviewService(store)
    try:
        correction = service.apply_correction(**payload.model_dump())
        return service.correction_dict(correction)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/review/map-games")
def list_map_game_readiness():
    service = ReviewService(store)
    with store.session() as session:
        map_game_ids = list(session.scalars(select(MapGame.id).order_by(MapGame.id)))
    return {
        "ready_map_game_ids": service.ready_map_games(),
        "map_games": [service.readiness(map_game_id).to_dict() for map_game_id in map_game_ids],
    }

@app.post("/analyses/job", response_model=JobStatusOut)
def submit_analysis_job(payload: JobSubmit, db: Session = Depends(get_db)):
    try:
        from .worker import analyze_video_task
    except ImportError:  # Support running the backend directory as a script.
        from worker import analyze_video_task

    job_id = str(uuid.uuid4())
    
    # Create job record
    job = JobStatus(
        job_id=job_id,
        status="pending",
        created_at=int(time.time()),
        updated_at=int(time.time())
    )
    db.add(job)
    db.commit()
    
    # Dispatch Celery task
    analyze_video_task.delay(job_id, payload.video_url, payload.map_name)
    
    return JobStatusOut(
        job_id=job.job_id,
        status=job.status,
        progress=job.progress
    )

@app.get("/jobs/{job_id}", response_model=JobStatusOut)
def get_job_status(job_id: str, db: Session = Depends(get_db)):
    job = db.query(JobStatus).filter(JobStatus.job_id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusOut(
        job_id=job.job_id,
        status=job.status,
        progress=job.progress,
        error=job.error,
        result_id=job.result_id
    )

@app.get("/analyses", response_model=List[AnalysisOut])
def list_analyses(limit: int = 50, db: Session = Depends(get_db)):
    rows = (
        db.query(Analysis)
        .outerjoin(Event, Event.analysis_id == Analysis.id)
        .with_entities(
            Analysis.id,
            Analysis.ext_id,
            Analysis.map,
            Analysis.created_ms,
            func.count(Event.id).label("count"),
        )
        .group_by(Analysis.id, Analysis.ext_id, Analysis.map, Analysis.created_ms)
        .order_by(Analysis.id.desc())
        .limit(limit)
        .all()
    )
    return [
        AnalysisOut(
            id=row.id,
            ext_id=row.ext_id,
            map=row.map,
            created_ms=row.created_ms,
            count=int(row.count or 0),
        )
        for row in rows
    ]

@app.get("/analyses/{id_or_ext_id}")
def get_analysis(id_or_ext_id: str, db: Session = Depends(get_db)):
    # Try integer ID first
    if id_or_ext_id.isdigit():
        a = db.query(Analysis).filter(Analysis.id == int(id_or_ext_id)).first()
    else:
        a = db.query(Analysis).filter(Analysis.ext_id == id_or_ext_id).first()
        
    if not a:
        raise HTTPException(status_code=404, detail="Not found")
    
    # Fetch related data
    events = sorted(a.events, key=lambda x: x.timestamp_ms)
    rounds = sorted(a.rounds, key=lambda x: x.number)
    conclusions = a.conclusions
    
    return build_analysis_response(a, events, rounds, conclusions)
