from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .competitive import CompetitiveContext, normalize_snapshot, reconcile_snapshots
from .indexer import MetadataCatalog
from .maps import OfficialMapRegistry
from .meta import MetaWindow, RosterWindow, TimeWindow, build_meta_windows


class RecordedContext:
    def __init__(
        self,
        snapshots: Iterable[Path | str],
        *,
        map_registry: Path | str,
    ):
        normalized = [
            normalize_snapshot(json.loads(Path(path).read_text(encoding="utf-8")))
            for path in snapshots
        ]
        if not normalized:
            raise ValueError("at least one recorded VLR/rib snapshot is required")
        self.context: CompetitiveContext = reconcile_snapshots(normalized)
        self.metadata = MetadataCatalog.from_competitive_context(self.context)
        self.windows = _meta_windows(self.context)
        if not self.windows:
            raise ValueError("recorded provider data contains no exact Meta Window")
        self.maps = OfficialMapRegistry(map_registry)
        self._validate_maps()

    def resolve_window(self, window_id: str) -> MetaWindow:
        matches = [row for row in self.windows if row.id == window_id]
        if len(matches) != 1:
            raise ValueError("Select one exact recorded Patch Window x Competition Phase")
        return matches[0]

    def choices(self) -> list[dict[str, Any]]:
        return [
            {
                "id": row.id,
                "patch_window_id": row.patch_window_id,
                "competition_phase_id": row.competition_phase_id,
                "start": row.start.isoformat(),
                "end": row.end.isoformat(),
                "roster_revisions": [list(value) for value in row.roster_revisions],
            }
            for row in self.windows
        ]

    def _validate_maps(self) -> None:
        for window in self.windows:
            referenced = _maps_for_window(self.context, window)
            for official_map in referenced:
                self.maps.resolve(
                    official_map,
                    source_date=window.start.date(),
                    patch_window_id=window.patch_window_id,
                )


def default_recorded_context(root: Path) -> RecordedContext:
    return RecordedContext(
        sorted((root / "data" / "competitive").glob("*.json")),
        map_registry=root / "data" / "maps" / "registry.json",
    )


def _meta_windows(context: CompetitiveContext) -> tuple[MetaWindow, ...]:
    patches = _windows(context, "patch_window")
    phases = _windows(context, "competition_phase")
    phase_by_id = {row.id: row for row in phases}
    rosters = []
    for fact in context.facts:
        if fact.entity_type != "roster" or fact.field != "players":
            continue
        try:
            team, phase_id = fact.entity_key.rsplit(":", 1)
            phase = phase_by_id[phase_id]
        except (KeyError, ValueError):
            continue
        revision = hashlib.sha256(
            json.dumps(fact.value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:12]
        rosters.append(RosterWindow(team, revision, phase.start, phase.end))
    unique_rosters = {
        (row.team_id, row.revision, row.start, row.end): row for row in rosters
    }.values()
    windows = build_meta_windows(patches, phases, unique_rosters)
    return tuple({row.id: row for row in windows}.values())


def _windows(context: CompetitiveContext, entity_type: str) -> tuple[TimeWindow, ...]:
    grouped: dict[str, dict[str, str]] = {}
    for fact in context.facts:
        if fact.entity_type == entity_type and fact.field in {"start", "end"}:
            grouped.setdefault(fact.entity_key, {})[fact.field] = str(fact.value)
    return tuple(
        TimeWindow.from_iso(key, values["start"], values["end"])
        for key, values in grouped.items()
        if set(values) == {"start", "end"}
    )


def _maps_for_window(context: CompetitiveContext, window: MetaWindow) -> set[str]:
    values = set()
    for fact in context.facts:
        if fact.entity_type == "map_game" and fact.field == "official_map":
            values.add(str(fact.value))
        elif fact.entity_type == "veto" and fact.field == "action" and isinstance(fact.value, dict):
            values.add(str(fact.value.get("map", "")))
    return {value for value in values if value}
