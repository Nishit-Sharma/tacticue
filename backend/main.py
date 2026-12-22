import asyncio
import logging
import os
import re
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, List, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session
from starlette.datastructures import Headers

try:
    from .database import DATABASE_PATH, artifact_store, engine, Base, SessionLocal, store
    from .models import Analysis, Event, Round, StrategicConclusion
    from .serializers import build_analysis_response
    from .workflow import LocalWorkflowService
except ImportError:  # Support running the backend directory as a script.
    from database import DATABASE_PATH, artifact_store, engine, Base, SessionLocal, store
    from models import Analysis, Event, Round, StrategicConclusion
    from serializers import build_analysis_response
    from workflow import LocalWorkflowService

from wayfinder.review import ReviewService
from wayfinder.domain import MapGame
from wayfinder.official_data import OfficialData

# Initialize DB
Base.metadata.create_all(bind=engine)

_root = Path(__file__).resolve().parents[1]
workflow = LocalWorkflowService.production(
    store,
    artifact_store,
    root=_root,
    manifest_path=(
        Path(value) if (value := os.getenv("WAYFINDER_VISION_RUNTIME_MANIFEST")) else None
    ),
    manifest_sha256=os.getenv("WAYFINDER_VISION_RUNTIME_MANIFEST_SHA256"),
    cache_root=(
        Path(value) if (value := os.getenv("WAYFINDER_VISION_CACHE")) else None
    ),
    official=OfficialData(DATABASE_PATH.parent / "official"),
)
logger = logging.getLogger(__name__)
_startup_tasks: set[asyncio.Task[None]] = set()


def _observe_startup_task(task: asyncio.Task[None]) -> None:
    _startup_tasks.discard(task)
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        logger.error("startup batch recovery failed: %s", error)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    workflow.finish_match_changes()
    for batch_id in workflow.recoverable_batch_ids():
        workflow.prepare_batch_recovery(batch_id)
        task = asyncio.create_task(
            asyncio.to_thread(workflow.run_batch, batch_id),
            name=f"recover-batch-{batch_id}",
        )
        _startup_tasks.add(task)
        task.add_done_callback(_observe_startup_task)
    yield


def only_json(request: Request) -> None:
    """Refuse a body that is not marked as JSON.

    A browser sends such a body for any web page without asking this app first. A JSON body needs its permission."""

    if request.method not in {"GET", "HEAD", "OPTIONS"} and (
            request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json"):
        raise HTTPException(status_code=415, detail="Send this request as application/json")


app = FastAPI(title="VOD-Net Backend", version="0.2.0", lifespan=lifespan, dependencies=[Depends(only_json)])

CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_LOCAL_HOST = re.compile(r"(localhost|127\.0\.0\.1|\[::1\])(:\d+)?", re.IGNORECASE)


class LocalHostOnly:
    """Refuse a request for any other host name.

    A foreign website can point its own name at this computer. Its page then counts as this app's own page."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] in {"http", "websocket"} and not _LOCAL_HOST.fullmatch(Headers(scope=scope).get("host", "")):
            refusal = JSONResponse({"detail": "Open TactiCue at localhost or 127.0.0.1"}, status_code=403)
            await refusal(scope, receive, send)
            return
        await self.app(scope, receive, send)


# Added last, so that it comes before everything else.
app.add_middleware(LocalHostOnly)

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

class BatchSubmit(BaseModel):
    sources: list[str] = Field(min_length=1, max_length=100)
    target_team: str = Field(min_length=1, max_length=128)
    # Empty means: the event of the match that the app finds.
    meta_window_id: str = Field(default="", max_length=256)


class MatchChoice(BaseModel):
    source: int = Field(ge=0)
    series_id: str = Field(min_length=1, max_length=64)
    ordinal: int = Field(ge=1, le=9)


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
        return {"ok": True, "mode": "local"}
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
    try:
        return workflow.apply_correction(**payload.model_dump())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/review/map-games")
def list_map_game_readiness():
    service = ReviewService(store, artifact_store)
    readiness = service.readiness_many()
    return {
        "ready_map_game_ids": [row.map_game_id for row in readiness if row.ready],
        "map_games": [row.to_dict() for row in readiness],
    }

@app.post("/workflow/batches", status_code=202)
def submit_batch(payload: BatchSubmit, background_tasks: BackgroundTasks):
    try:
        batch = workflow.submit_batch(**payload.model_dump())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    background_tasks.add_task(workflow.run_batch, batch["id"])
    return batch


@app.get("/workflow/meta-windows")
def workflow_meta_windows():
    return {"items": workflow.meta_windows()}


@app.get("/workflow/batches/{batch_id}")
def get_batch(batch_id: str):
    try:
        return workflow.batch(batch_id, include_results=False)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/workflow/batches/{batch_id}/official-match", status_code=202)
def choose_official_match(batch_id: str, payload: MatchChoice, background_tasks: BackgroundTasks):
    try:
        batch = workflow.pick_match(batch_id, payload.source, payload.series_id, payload.ordinal)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    background_tasks.add_task(workflow.run_batch, batch["id"])
    return batch


@app.get("/workflow/official-data")
def official_data_status():
    return {"key_saved": workflow.official.has_key()}


@app.get("/workflow/official-data/credit")
def official_data_credit():
    return {"needed": workflow.shows_official_data()}


@app.post("/workflow/official-data/key")
async def enter_official_data_key(request: Request):
    # Read by hand, because the usual check of the request repeats what was sent in its error.
    try:
        payload = await request.json()
    except ValueError:
        payload = None
    key = payload.get("key") if isinstance(payload, dict) else None
    if not isinstance(key, str) or not key.strip():
        raise HTTPException(status_code=400, detail="Enter your GRID key")
    try:
        await asyncio.to_thread(workflow.enter_key, key)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    return {"key_saved": True}


@app.get("/workflow/review")
def workflow_review(map_game_id: Optional[int] = None):
    try:
        items = ReviewService(store).review_items(map_game_id=map_game_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {
        "items": [item.to_dict() for item in items],
        "critical_count": sum(item.critical for item in items),
        "unknown_count": sum(not item.competing_facts for item in items),
    }


@app.post("/workflow/review/corrections")
def workflow_apply_correction(payload: CorrectionSubmit):
    return apply_correction(payload)


@app.get("/workflow/dossiers/{target_team}")
def workflow_dossier(target_team: str, meta_window_id: str):
    if not target_team.strip() or not meta_window_id.strip():
        raise HTTPException(status_code=400, detail="Target Team and Meta Window are required")
    return workflow.dossier(
        target_team=" ".join(target_team.split()),
        meta_window_id=" ".join(meta_window_id.split()),
    )


@app.get("/workflow/evidence/{sha256}")
def workflow_evidence(sha256: str, request: Request):
    try:
        path, media_type = workflow.evidence_artifact(sha256)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    headers = {
        "Cache-Control": "private, max-age=31536000, immutable",
        "X-Content-Type-Options": "nosniff",
        "Accept-Ranges": "bytes",
    }
    requested = request.headers.get("range")
    if requested:
        size = path.stat().st_size
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
        if not match or not size or not any(match.groups()) or any(len(part) > 20 for part in match.groups()):
            return Response(status_code=416, headers={**headers, "Content-Range": f"bytes */{size}"})
        first, last = match.groups()
        if first:
            start, end = int(first), min(int(last) if last else size - 1, size - 1)
        else:
            count = int(last)
            start, end = max(0, size - count), size - 1
        if start >= size or end < start or (not first and not int(last)):
            return Response(status_code=416, headers={**headers, "Content-Range": f"bytes */{size}"})

        def chunks():
            remaining = end - start + 1
            with path.open("rb") as stream:
                stream.seek(start)
                while remaining:
                    data = stream.read(min(64 * 1024, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        return StreamingResponse(chunks(), status_code=206, media_type=media_type, headers={
            **headers, "Content-Range": f"bytes {start}-{end}/{size}", "Content-Length": str(end - start + 1),
        })
    return FileResponse(
        path,
        media_type=media_type,
        headers=headers,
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
