"""The recordings of one report as a coach sees them: name, maps, when each was added and what became of it.

Only words about what is saved. What the report counts is decided in backend.report, and this list follows it.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from sqlalchemy import LargeBinary, cast, select

from backend import unfinished
from backend.left_out import recordings_left_out
from backend.machine_read import opponent_name
from backend.report import Opened
from wayfinder.corrections import effective_replacement
from wayfinder.domain import GroundTruthCorrection, MapGame, Source, StageRun
from wayfinder.recorded_context import RecordedContext
from wayfinder.review import report_publication

_ACTIVE = ("pending", "running")


@dataclass(frozen=True)
class Run:
    """One analysis of one recording, as its batch has it."""

    source: str
    # What the app calls the recording, once it has read the file.
    source_id: int | None
    status: str
    error: str | None
    started_at_ms: int


def saved_runs(session: Any, *, is_for: Callable[[Mapping[str, Any], str], bool], source_of: Callable[[int], int | None]) -> list[Run]:
    """Every analysis for one report, oldest first. is_for gets what a batch was started with, and its key."""

    fields = (StageRun.job_key, StageRun.stage_key, StageRun.status, StageRun.error, StageRun.created_at_ms, StageRun.output_artifact_id,
              cast(StageRun.input_json, LargeBinary).label("inputs"))
    batches = {}
    for row in session.execute(select(*fields).where(StageRun.stage_key == "batch")):
        inputs = _inputs(row.inputs)
        if inputs is not None and is_for(inputs, row.job_key):
            batches[row.job_key] = row
    found = []
    for row in session.execute(select(*fields).where(StageRun.stage_key.like("source:%")).order_by(StageRun.id)):
        batch, inputs = batches.get(row.job_key), _inputs(row.inputs)
        if batch is None or inputs is None:
            continue
        status, error = row.status, row.error
        if status in _ACTIVE and batch.status not in _ACTIVE:
            # The batch ended before it came to this recording.
            status, error = "failed", batch.error
        found.append(Run(str(inputs.get("source", "")), source_of(row.output_artifact_id) if row.output_artifact_id else None,
                         status, error, row.created_at_ms))
    return found


def recordings(session: Any, context: RecordedContext, *, target_team: str, meta_window_id: str, opened: Opened,
               runs: Iterable[Run]) -> list[dict[str, Any]]:
    names, found, shown = opened.names, opened.found, set(opened.map_game_ids)
    choices = recordings_left_out(session, target_team, meta_window_id)
    sources = {row.id: row for row in session.scalars(select(Source).where(Source.id.in_({*names, *choices})))}
    games, analyses, published = list(found.games), dict(found.analyses), set(found.published)
    if choices:
        out = report_publication(session, target_team, meta_window_id, set(sources) - set(choices))
        games, analyses, published = [*games, *out.games], {**analyses, **out.analyses}, {*published, *out.published}
    maps: dict[int, list[MapGame]] = defaultdict(list)
    for game in games:
        # A map without a verified result can still be shown from an earlier saved copy of the report.
        if game.id in published or game.id in shown:
            maps[game.series.segment.source_id].append(game)
    by_source, unnamed = _by_recording(runs, sources.values())
    rows = []
    for source_id, source in sources.items():
        own, last = by_source.get(source_id, []), next(reversed(by_source.get(source_id, [])), None)
        name = names.get(source_id) or Path(source.locator).name
        broken = (unfinished.results_missing([name], copy_shown=opened.shows_copy_of(source_id),
                                             can_run=source_id in opened.can_run) if source_id in opened.gone else
                  unfinished.result_damaged(name, copy_shown=opened.shows_copy_of(source_id)) if source_id in opened.damaged else None)
        state, text = _state(source_id in choices, analyses.get(source_id), source_id in analyses, maps[source_id], opened, last, broken,
                             copy_shown=opened.not_made and opened.shows_copy_of(source_id))
        rows.append({
            "source_id": source_id, "name": name,
            "maps": [_map(session, context, game, target_team, game.id in shown, opened.people.maps.get(game.id, {})) for game in maps[source_id]],
            "added_at_ms": min((run.started_at_ms for run in own), default=source.created_at_ms),
            "state": state, "left_out": source_id in choices, "text": text})
    for text, own in unnamed.items():
        state, words = _state(False, None, False, [], opened, own[-1])
        rows.append({"source_id": None, "name": text if text.startswith(("http://", "https://")) else Path(text).name, "maps": [],
                     "added_at_ms": own[0].started_at_ms, "state": state, "left_out": False, "text": words})
    return sorted(rows, key=lambda row: (-row["added_at_ms"], -(row["source_id"] or 0)))


def _state(left: bool, analysis: Mapping[str, Any] | None, was_run: bool, maps: list[MapGame], opened: Opened,
           last: Run | None, broken: str | None = None, *, copy_shown: bool = False) -> tuple[str, str]:
    active, failed = last is not None and last.status in _ACTIVE, last is not None and last.status == "failed"
    why = _sentence(last.error or "The app saved no reason for this.") if failed else ""
    here = [game for game in maps if game.id in opened.map_game_ids]
    if left:
        return "left_out", "Left out. Nothing in this report counts it." + (
            " It is being analyzed now, and it stays left out." if active else f" Its last run failed: {why}" if failed else "")
    missing = " ".join(opened.lost[game.id] for game in maps if game.id in opened.lost)
    if opened.not_made and (absent := [game.official_map for game in maps if game.id not in opened.map_game_ids]):
        missing = unfinished.not_in_the_copy(absent if here else ())
    again = (" It is being analyzed again. Until that has finished, the earlier result counts." if active else
             f" Its last run failed, and the earlier result still counts: {why}" if failed else "")
    if broken:
        return "damaged", broken + (" It is being analyzed again now." if active else f" Its last run failed: {why}" if failed else "")
    if here and analysis is None and was_run:
        return "damaged", "Its analysis is not finished. The report shows an earlier saved copy of it. Run the recording again."
    if here:
        no_rounds = unfinished.why_no_rounds(analysis) if analysis else None
        instead = [f"The rounds of {opened.people.maps.get(game.id, {}).get('official_map', game.official_map)} are taken from {opened.instead[game.id]}, which shows the same map."
                   for game in here if game.id in opened.instead]
        return "in_report", " ".join(filter(None, [
            f"In the report, but without rounds: {_sentence(no_rounds)}" if no_rounds else
            "The report shows an earlier saved copy of it." if copy_shown else "In the report.", *instead, missing, again.strip()]))
    if missing:
        return "not_shown", missing + (" It is being analyzed again now." if active else f" Its last run failed: {why}" if failed else "")
    if active:
        return "running", "Still being analyzed." if last.status == "running" else "Waiting to be analyzed."
    if analysis is not None:
        why_not = unfinished.why_no_rounds(analysis)
        return "nothing_found", f"Not in the report, because no map of it was saved{f': {_sentence(why_not)}' if why_not else '.'}{again}"
    if failed:
        return "failed", f"Failed: {why}"
    if was_run or last is not None:
        return "damaged", "Not in the report, because its analysis is not finished. Run the recording again."
    return "not_shown", "Not in the report."


def _by_recording(runs: Iterable[Run], sources: Iterable[Source]) -> tuple[dict[int, list[Run]], dict[str, list[Run]]]:
    """The runs of each known recording, and those of files that the app never got to know, by what a person entered."""

    runs, place_of = list(runs), {}
    for source in sources:
        for text in (source.locator, *(row.get("locator") for row in source.metadata_json.get("locators") or () if isinstance(row, dict))):
            place_of[text] = source.id
    # The newest result says which recording a place holds.
    place_of.update((run.source, run.source_id) for run in runs if run.source_id is not None)
    known, unnamed = defaultdict(list), defaultdict(list)
    for run in runs:
        source_id = run.source_id if run.source_id is not None else place_of.get(run.source, place_of.get(_resolved(run.source)))
        (unnamed[run.source] if source_id is None else known[source_id]).append(run)
    return known, unnamed


def _resolved(text: str) -> str:
    try:
        return text if text.startswith(("http://", "https://")) else str(Path(text).expanduser().resolve())
    except (OSError, RuntimeError, ValueError):
        return text


def _map(session: Any, context: RecordedContext, game: MapGame, target_team: str, in_report: bool, people: Mapping[str, str]) -> dict[str, Any]:
    try:
        said = effective_replacement(session.scalars(select(GroundTruthCorrection).where(
            GroundTruthCorrection.map_game_id == game.id)), target_type="map_games", target_id=game.id)
    except ValueError:
        said = {}
    said = {**said, **people}
    key = (context.metadata.resolve_team(target_team) or target_team).casefold()
    return {"map_game_id": str(game.id), "official_map": said.get("official_map", game.official_map),
            "opponent": said.get("opponent", opponent_name(context, game, key)), "in_report": in_report}


def _sentence(text: str) -> str:
    text = " ".join(text.split())
    return text if text.endswith((".", "!", "?")) or not text else f"{text}."


def _inputs(saved: bytes | None) -> Mapping[str, Any] | None:
    try:
        value = json.loads(saved or b"")
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
