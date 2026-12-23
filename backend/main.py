import asyncio
import json
import logging
import math
import os
import re
import time
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Annotated, Any, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import text
from starlette.datastructures import Headers

try:
    from . import match_search, screen_readings
    from .database import DATABASE_PATH, artifact_store, engine, store
    from .workflow import LocalWorkflowService
except ImportError:  # Support running the backend directory as a script.
    import match_search
    import screen_readings
    from database import DATABASE_PATH, artifact_store, engine, store
    from workflow import LocalWorkflowService

from wayfinder.official_data import OfficialData, key_file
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
    official=OfficialData(DATABASE_PATH.parent / "official"),
    screen=screen_readings.ScreenReaders(DATABASE_PATH.parent / "riot"),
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
    again = asyncio.create_task(asyncio.to_thread(match_search.look, workflow), name="look-for-matches-again")
    _startup_tasks.add(again)
    again.add_done_callback(_observe_startup_task)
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


async def only_plain_values(request: Request) -> None:
    """Refuse a body with a value that the database or an answer cannot hold: half a character, a number that is too long
    or not a number at all, or lists within lists without end."""

    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return
    try:
        left = [(json.loads(await request.body()), 0)]
    except RecursionError:
        raise HTTPException(status_code=400, detail="Something in this request cannot be saved. Check what you typed.") from None
    except ValueError:
        return  # Every route refuses a body that is not JSON itself.
    while left:
        value, depth = left.pop()
        if isinstance(value, (dict, list)) and depth < _DEEPEST:
            left += [(each, depth + 1) for each in (value if isinstance(value, list) else (*value, *value.values()))]
        elif (isinstance(value, (dict, list)) or isinstance(value, str) and _HALF_CHARACTER.search(value)
              or isinstance(value, float) and not math.isfinite(value) or isinstance(value, int) and abs(value) > _LARGEST):
            raise HTTPException(status_code=400, detail="Something in this request cannot be saved. Check what you typed.")


# What one number in the database can hold, and how deep the values of a request may lie in each other.
_LARGEST, _DEEPEST = 2**63 - 1, 20
_HALF_CHARACTER = re.compile("[\ud800-\udfff]")

app = FastAPI(title="TactiCue", version="0.2.0", lifespan=lifespan,
              dependencies=[Depends(only_json), Depends(only_plain_values)])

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

# What names a row, or a moment: one number that the database can hold.
Number = Annotated[int, Field(ge=-_LARGEST, le=_LARGEST)]


# Schemas
class BatchSubmit(BaseModel):
    sources: list[str] = Field(min_length=1, max_length=100)
    target_team: str = Field(min_length=1, max_length=128)
    # Empty means: the event of the match that the app finds, or none when it finds no match.
    meta_window_id: str = Field(default="", max_length=256)


class MatchChoice(BaseModel):
    source: int = Field(ge=0, le=_LARGEST)
    series_id: str = Field(min_length=1, max_length=64)
    ordinal: int = Field(ge=1, le=9)
    # Where the map starts in a recording with several.
    start_ms: int | None = Field(default=None, ge=0, le=_LARGEST)


class TeamChoice(BaseModel):
    source: int = Field(ge=0, le=_LARGEST)
    # The two names that the scoreboard shows, and the one that is the scouted team.
    names: list[str] = Field(min_length=2, max_length=2)
    team: str = Field(min_length=1, max_length=128)


class MatchSearch(BaseModel):
    target_team: str = Field(min_length=1, max_length=128)
    meta_window_id: str = Field(min_length=1, max_length=256)
    # A person pressed the button, so it does not matter when the app looked last.
    again: bool = False


class CorrectionSubmit(BaseModel):
    correction_kind: str
    map_game_id: Number
    target_id: Number
    replacement: dict[str, Any] = Field(min_length=1)
    reason: str = Field(min_length=1)
    author: str = Field(min_length=1)
    review_item_key: Optional[str] = None
    supersedes_id: Optional[Number] = None
    shown_result: Optional[str] = None

class ReadingCorrection(BaseModel):
    map_game_id: Number
    # A round or a kill, as the report names it. kill:<milliseconds>: with no victim is one that the app missed.
    key: str = Field(min_length=1, max_length=256)
    # None takes the correction back.
    change: Optional[dict[str, Any]]
    reason: str = Field(min_length=1)
    author: str = Field(min_length=1)
    # The state of the round that the page showed.
    saw: Optional[str] = None


class ReadAgain(BaseModel):
    map_game_id: Number


class LeaveOut(BaseModel):
    target_team: str = Field(min_length=1, max_length=128)
    meta_window_id: str = Field(min_length=1, max_length=256)
    source_id: Number
    # What the person wants from now on, so sending it twice changes nothing.
    left_out: bool


class OpenedStretch(BaseModel):
    source_id: Number
    start_ms: Number
    end_ms: Number

# Endpoints

@app.get("/health")
def health():
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"ok": True, "mode": "local"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.post("/workflow/batches", status_code=202)
def submit_batch(payload: BatchSubmit, background_tasks: BackgroundTasks):
    try:
        batch = workflow.submit_batch(**payload.model_dump())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    background_tasks.add_task(workflow.run_batch, batch["id"])
    return batch


@app.post("/workflow/match-search")
def search_match_again(payload: MatchSearch, background_tasks: BackgroundTasks):
    """What the app knows about the missing matches of one report. Opening its page looks again for those that are due."""

    jobs = match_search.due(workflow, (payload.target_team, payload.meta_window_id), at_once=payload.again)
    if payload.again and jobs:
        workflow.official.newer_than = time.time()
    background_tasks.add_task(match_search.look, workflow, jobs)
    return {"items": match_search.state(workflow, payload.target_team, payload.meta_window_id)}


@app.get("/workflow/meta-windows")
def workflow_meta_windows():
    return {"items": workflow.meta_windows()}


@app.get("/workflow/batches")
def list_batches(limit: int = Query(default=20, ge=1, le=10_000)):
    return workflow.recent_batches(limit)


@app.get("/workflow/batches/{batch_id}")
def get_batch(batch_id: str):
    try:
        return workflow.batch(batch_id, include_results=False)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/workflow/batches/{batch_id}/official-match", status_code=202)
def choose_official_match(batch_id: str, payload: MatchChoice, background_tasks: BackgroundTasks):
    try:
        batch = workflow.pick_match(batch_id, payload.source, payload.series_id, payload.ordinal, payload.start_ms)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    background_tasks.add_task(workflow.run_batch, batch["id"])
    return batch


@app.post("/workflow/batches/{batch_id}/scouted-team", status_code=202)
def choose_scouted_team(batch_id: str, payload: TeamChoice, background_tasks: BackgroundTasks):
    try:
        batch = workflow.choose_team(batch_id, payload.source, payload.names, payload.team)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    background_tasks.add_task(workflow.run_batch, batch["id"])
    return batch


@app.get("/workflow/official-data")
def official_data_status():
    return {"key_saved": workflow.official.key_saved(), "key_file": key_file()}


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


@app.delete("/workflow/official-data/key")
def remove_official_data_key():
    try:
        return {"key_saved": False, "removed": workflow.remove_key()}
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from None


@app.get("/workflow/review")
def workflow_review(map_game_id: Optional[int] = Query(default=None, ge=1, le=_LARGEST)):
    try:
        items = ReviewService(store).review_list(map_game_id=map_game_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {
        "items": [item.to_dict() for item in items],
        "critical_count": sum(item.critical for item in items),
        "unknown_count": sum(not item.competing_facts for item in items),
    }


@app.post("/workflow/review/corrections")
def workflow_apply_correction(payload: CorrectionSubmit):
    try:
        # A page from before this name was sent cannot say what it shows.
        if payload.review_item_key is not None and payload.shown_result is None:
            raise ValueError("This page was opened before the app was updated, so your correction was not saved. "
                             "Copy what you wrote and reload the page.")
        return workflow.apply_correction(**payload.model_dump())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/workflow/readings/corrections")
def correct_reading(payload: ReadingCorrection):
    try:
        return workflow.correct_reading(**payload.model_dump(), from_page=True)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/workflow/readings/newer-reader", status_code=202)
def read_map_again(payload: ReadAgain, background_tasks: BackgroundTasks):
    try:
        batch = workflow.read_again(payload.map_game_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    background_tasks.add_task(workflow.run_batch, batch["id"])
    return batch


@app.get("/workflow/dossiers/{target_team:path}")
def workflow_dossier(target_team: str, meta_window_id: str):
    if not target_team.strip() or not meta_window_id.strip():
        raise HTTPException(status_code=400, detail="Target Team and Meta Window are required")
    return workflow.dossier(
        target_team=" ".join(target_team.split()),
        meta_window_id=" ".join(meta_window_id.split()),
    )


@app.post("/workflow/recordings/left-out")
def leave_recording_out(payload: LeaveOut):
    try:
        return workflow.leave_out(**payload.model_dump())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/workflow/clips")
def open_clip(payload: OpenedStretch):
    """The clip of any stretch of a recording. It is cut now, unless somebody opened it before."""

    try:
        return workflow.opened_clips.clip(**payload.model_dump())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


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
