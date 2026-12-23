"""Which recordings a person left out of a report.

The choice is kept with the recording itself, in Source.metadata_json, for one team and one event. Nothing that analyzes,
publishes or fails touches it, and a file with other content is another recording without it.
"""
from __future__ import annotations

import json
from typing import Any

from sqlalchemy import Text, case, cast, func, select, text
from sqlalchemy.exc import OperationalError

from wayfinder.domain import MapGame, Segment, Series, Source, SourcePublication, now_ms
from wayfinder.store import WayfinderStore

_KEY = "left_out_of"


def recordings_left_out(session: Any, target_team: str, meta_window_id: str) -> dict[int, int]:
    """The recordings left out of this report, each with the time of that choice."""

    return {source_id: row["at_ms"] for source_id, rows in _saved(session) for row in rows
            if _is_for(row, target_team, meta_window_id)}


def every_choice(session: Any) -> list[Any]:
    """Something that changes with every choice."""

    return [(source_id, str(rows)) for source_id, rows in _saved(session)]


def leave_out(store: WayfinderStore, source_id: int, target_team: str, meta_window_id: str, *, left: bool) -> None:
    """Save what a person wants, not a change of what they saw. So a second click or a second window cannot turn it around."""

    try:
        _leave_out(store, source_id, target_team, meta_window_id, left)
    except OperationalError as error:
        if "database is locked" not in str(error.orig):
            raise
        raise ValueError("Another program is saving something right now, so your choice was not saved. Try again in a moment.") from error


def _leave_out(store: WayfinderStore, source_id: int, target_team: str, meta_window_id: str, left: bool) -> None:
    with store.session() as session:
        # The new value is made from the saved one, so nobody may write between the two.
        session.execute(text("BEGIN IMMEDIATE"))
        source = session.get(Source, source_id)
        if source is None or not _belongs(session, source_id, target_team, meta_window_id):
            raise ValueError("This recording is not in this report any more, so nothing was changed. Reload the page.")
        _write(source, target_team, meta_window_id, left)


def move_choice(session: Any, source_id: int, target_team: str, before: str, now: str, *, keep: bool) -> None:
    """Take the choice along when the app itself moves a recording to the report of another event.

    With keep, the earlier report still has a part of the recording, so its own choice stays."""

    if before == now or source_id not in recordings_left_out(session, target_team, before):
        return
    source = session.get(Source, source_id)
    _write(source, target_team, now, True)
    if not keep:
        _write(source, target_team, before, False)


def _write(source: Source, target_team: str, meta_window_id: str, left: bool) -> None:
    saved = _rows(source.metadata_json.get(_KEY))
    if left and any(_is_for(row, target_team, meta_window_id) for row in saved):
        return
    rows = [row for row in saved if not _is_for(row, target_team, meta_window_id)]
    if left:
        rows.append({"target_team": target_team.casefold(), "meta_window_id": meta_window_id, "at_ms": now_ms()})
    metadata = {name: value for name, value in source.metadata_json.items() if name != _KEY}
    source.metadata_json = {**metadata, _KEY: rows} if rows else metadata


def _belongs(session: Any, source_id: int, target_team: str, meta_window_id: str) -> bool:
    if session.scalar(select(SourcePublication.id).where(
            SourcePublication.source_id == source_id, SourcePublication.target_team == target_team.casefold(),
            SourcePublication.meta_window_id == meta_window_id)):
        return True
    return any(game.metadata_json.get("meta_window_id") == meta_window_id and game.series.target_team.casefold() == target_team.casefold()
               for game in session.scalars(select(MapGame).join(Series).join(Segment).where(Segment.source_id == source_id)))


def _saved(session: Any) -> list[tuple[int, list[Any]]]:
    # Only this part is read, because what a downloader saved about a video can be long. A damaged row hides no other one.
    part = case((func.json_valid(Source.metadata_json) == 1, func.json_extract(Source.metadata_json, f"$.{_KEY}")))
    found = session.execute(select(Source.id, cast(part, Text)).where(part.is_not(None)).order_by(Source.id))
    return [(source_id, _rows(json.loads(rows))) for source_id, rows in found]


def _rows(value: Any) -> list[Any]:
    return [row for row in value if isinstance(row, dict) and type(row.get("at_ms")) is int] if isinstance(value, list) else []


def _is_for(row: Any, target_team: str, meta_window_id: str) -> bool:
    return (row.get("target_team"), row.get("meta_window_id")) == (target_team.casefold(), meta_window_id)
