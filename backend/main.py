import asyncio
import logging
import os
import re
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import text

try:
    from .database import artifact_store, engine, store
    from .workflow import LocalWorkflowService
except ImportError:  # Support running the backend directory as a script.
    from database import artifact_store, engine, store
    from workflow import LocalWorkflowService

from wayfinder.review import ReviewService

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
    for batch_id in workflow.recoverable_batch_ids():
        workflow.prepare_batch_recovery(batch_id)
        task = asyncio.create_task(
            asyncio.to_thread(workflow.run_batch, batch_id),
            name=f"recover-batch-{batch_id}",
        )
        _startup_tasks.add(task)
        task.add_done_callback(_observe_startup_task)
    yield


app = FastAPI(title="VOD-Net Backend", version="0.2.0", lifespan=lifespan)

CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Schemas
class BatchSubmit(BaseModel):
    sources: list[str] = Field(min_length=1, max_length=100)
    target_team: str = Field(min_length=1, max_length=128)
    meta_window_id: str = Field(min_length=1, max_length=256)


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
