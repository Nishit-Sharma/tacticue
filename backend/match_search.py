"""Looks again for the match of recordings that were saved without one, because GRID did not answer or did not list it yet.

A recording that a person called a scrim is never looked for. Each search leaves a stage "match_search" with its result, so
that no recording is looked for more than once an hour, also after the app was started again.
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Iterable, NamedTuple

from sqlalchemy import select

from wayfinder.domain import MapGame, Segment, Series, Source, StageRun, now_ms
from wayfinder.official_data import NO_KEY
from wayfinder.recorded_context import NOT_KNOWN_WINDOW, SCRIM_WINDOW
from wayfinder.unknown_match import NOT_READ_YET, SERIES

EVERY_MS = 3_600_000
_STAGE = "match_search"
logger = logging.getLogger(__name__)


class Job(NamedTuple):
    sha256: str
    locator: str
    team: str
    window: str
    # Its match is known, and only the analysis with it is missing.
    matched: bool = False


def note(service: Any, sha256: str, team: str, window: str, reason: str, batch_id: str | None = None) -> None:
    """Save that the app looked for this match, and what came of it."""

    saved = {"target_team": team, "meta_window_id": window or NOT_KNOWN_WINDOW, "reason": reason, "batch_id": batch_id}
    service.runner.run_stage(
        job_key=f"recording:{sha256}", stage_key=_STAGE, idempotency_key=f"{_STAGE}:{uuid.uuid4()}", input_json=saved,
        operation=lambda: service.artifacts.put_bytes(json.dumps(saved, sort_keys=True).encode(), "application/json"))


def _without_match(service: Any, report: tuple[str, str] | None) -> list[Job]:
    with service.store.session() as session:
        rows = session.execute(select(Source.content_sha256, Source.locator, Series.target_team, MapGame.metadata_json)
                               .join(Segment, Segment.source_id == Source.id).join(Series, Series.segment_id == Segment.id)
                               .join(MapGame, MapGame.series_id == Series.id).where(
                                   Series.external_id.startswith(SERIES) | MapGame.metadata_json[NOT_READ_YET].as_boolean().is_(True))).all()
        # A batch that a person started names only the place of the recording, and is recovered at the start.
        waiting = {(name, str(row.input_json["target_team"]).casefold())
                   for row in session.scalars(select(StageRun).where(
                       StageRun.stage_key.like("source:%"), StageRun.status.in_(("pending", "running"))))
                   # The saved place of a recording is its real path, and a person can have given a linked one.
                   for source in [str(row.input_json.get("source"))]
                   for name in (row.input_json.get("recording"), source, os.path.realpath(os.path.expanduser(source)))}
    jobs = dict.fromkeys(Job(sha, locator, team, str(data.get("meta_window_id")), bool(data.get(NOT_READ_YET))) for sha, locator, team, data in rows
                         if not (data.get(NOT_READ_YET) and not waiting.isdisjoint({(sha, team.casefold()), (locator, team.casefold())})))
    return [job for job in jobs if job.window != SCRIM_WINDOW and (
        report is None or (job.team.casefold(), job.window) == (service.recorded_context.report_team(report[0]).casefold(), report[1]))]


def _searches(service: Any, sha256: str) -> list[StageRun]:
    return [run for run in service.store.stage_runs_for_job(f"recording:{sha256}") if run.stage_key == _STAGE]


def due(service: Any, report: tuple[str, str] | None = None, *, at_once: bool = False) -> list[Job]:
    """The recordings to look for now. Each one is taken, so that nobody else looks for it at the same time."""

    jobs = []
    for job in _without_match(service, report) if service.official is not None else ():
        with service._context_lock:
            last = max(_searches(service, job.sha256), key=lambda run: run.id, default=None)
            old = last is None or now_ms() - last.created_at_ms >= EVERY_MS or (
                last.input_json["reason"] == NO_KEY and service.official.has_key())
            if job.sha256 not in service.looking and (at_once or old or job.matched and report is None):
                service.looking.add(job.sha256)
                jobs.append(job)
    return jobs


def look(service: Any, jobs: Iterable[Job] | None = None) -> None:
    """Look for these matches one after the other. Where one is found, the recording is analyzed again with it."""

    for job in due(service) if jobs is None else jobs:
        batch = None
        try:
            window = "" if job.window == NOT_KNOWN_WINDOW else job.window
            before = service.recorded_context.source_maps(job.sha256)
            reason = "" if job.matched else service.find_match_again(job.sha256, job.team, window)
            if job.matched or service.recorded_context.source_maps(job.sha256) != before:
                batch = service.submit_batch(sources=[job.locator], target_team=job.team, meta_window_id=window,
                                             match_known=True, recording=job.sha256)["id"]
            note(service, job.sha256, job.team, job.window, reason, batch)
        except Exception as error:  # The next look can work, and the others do not wait for it.
            logger.warning("a match was not looked for again: %s", error)
            note(service, job.sha256, job.team, job.window, "The app could not look for the match")
        finally:
            service.looking.discard(job.sha256)
        if batch:
            service.run_batch(batch)
            if jobs is None or not job.matched:  # The same recording can be in the report of its other team too.
                look(service, [row for row in _without_match(service, None) if row.matched and row.sha256 == job.sha256 and row.team != job.team])


def state(service: Any, target_team: str, window: str) -> list[dict[str, Any]]:
    """Every recording of this report without its match, and those that left it because their match was found."""

    team = service.recorded_context.report_team(target_team).casefold()
    waiting = {job.sha256: job.locator for job in _without_match(service, (target_team, window)) if not job.matched}
    with service.store.session() as session:
        found = [run for run in session.scalars(select(StageRun).where(StageRun.stage_key == _STAGE).order_by(StageRun.id))
                 if run.input_json["batch_id"] and run.input_json["meta_window_id"] == window
                 and run.input_json["target_team"].casefold() == team and window == NOT_KNOWN_WINDOW
                 # A person can have said since then that it is a scrim.
                 and service.recorded_context.source_maps(run.job_key.partition(":")[2])]
        names = dict(session.execute(select(Source.content_sha256, Source.locator)).tuples().all())
    items = {run.job_key.partition(":")[2]: {"batch_id": run.input_json["batch_id"], "looking": False, "reason": ""} for run in found}
    for sha256 in waiting:
        last = next(reversed(_searches(service, sha256)), None)
        items[sha256] = {"batch_id": None, "looking": sha256 in service.looking, "reason": last.input_json["reason"] if last else ""}
    return [{"id": sha256, "recording": Path(names[sha256]).name, **row} for sha256, row in items.items()]
