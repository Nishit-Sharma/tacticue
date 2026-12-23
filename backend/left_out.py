"""Which recordings a person left out of a report.

The choice is kept with the recording itself, in Source.metadata_json, for one team and one event. Nothing that analyzes,
publishes or fails touches it, and a file with other content is another recording without it.
"""
from __future__ import annotations

import json
from typing import Any

from sqlalchemy import Text, case, cast, func, select

from wayfinder.domain import Source

_KEY = "left_out_of"


def left_out(session: Any, target_team: str, meta_window_id: str) -> dict[int, int]:
    """The recordings left out of this report, each with the time of that choice."""

    return {source_id: row["at_ms"] for source_id, rows in _saved(session) for row in rows
            if _is_for(row, target_team, meta_window_id)}


def _saved(session: Any) -> list[tuple[int, list[Any]]]:
    # Only this part is read, because what a downloader saved about a video can be long. A damaged row hides no other one.
    part = case((func.json_valid(Source.metadata_json) == 1, func.json_extract(Source.metadata_json, f"$.{_KEY}")))
    found = session.execute(select(Source.id, cast(part, Text)).where(part.is_not(None)).order_by(Source.id))
    return [(source_id, _rows(json.loads(rows))) for source_id, rows in found]


def _rows(value: Any) -> list[Any]:
    return [row for row in value if isinstance(row, dict) and type(row.get("at_ms")) is int] if isinstance(value, list) else []


def _is_for(row: Any, target_team: str, meta_window_id: str) -> bool:
    return (row.get("target_team"), row.get("meta_window_id")) == (target_team.casefold(), meta_window_id)
