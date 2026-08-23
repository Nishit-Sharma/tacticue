from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

from .competitive import CompetitiveContext, normalize_snapshot, reconcile_snapshots
from .indexer import MetadataCatalog, SourceBinding
from .maps import OfficialMapRegistry
from .meta import MetaWindow, RosterWindow, TimeWindow, build_meta_windows


class RecordedContext:
    def __init__(
        self,
        snapshots: Iterable[Path | str],
        *,
        map_registry: Path | str,
        source_bindings: Iterable[Path | str] = (),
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
        self._source_bindings = _source_bindings(source_bindings, self.metadata)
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

    def source_binding(self, source_sha256: str) -> SourceBinding | None:
        return self._source_bindings.get(source_sha256.casefold())

    def map_game_context(
        self, series_key: str | None, map_ordinal: int | None
    ) -> dict[str, Any] | None:
        if not series_key or map_ordinal is None:
            return None
        game_key = f"{series_key}:{map_ordinal}"
        facts = [
            fact
            for fact in self.context.facts
            if (
                fact.entity_type == "map_game" and fact.entity_key == game_key
            )
            or (
                fact.entity_type == "composition"
                and fact.entity_key.startswith(f"{game_key}:")
            )
        ]
        if not facts:
            return None
        values: dict[str, Any] = {
            "series_key": series_key,
            "map_ordinal": map_ordinal,
            "scores": {},
            "compositions": {},
            "provenance": [],
        }
        seen_provenance = set()
        for fact in facts:
            if fact.entity_type == "composition":
                team = fact.entity_key.removeprefix(f"{game_key}:")
                values["compositions"][team] = fact.value
            elif fact.field.startswith("score."):
                values["scores"][fact.field.removeprefix("score.")] = fact.value
            elif fact.field.startswith("provider_id."):
                values.setdefault("provider_game_ids", {})[
                    fact.field.removeprefix("provider_id.")
                ] = fact.value
            else:
                values[fact.field] = fact.value
            provenance = fact.provenance.to_dict()
            marker = json.dumps(provenance, sort_keys=True, separators=(",", ":"))
            if marker not in seen_provenance:
                seen_provenance.add(marker)
                values["provenance"].append(provenance)
        return values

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
        source_bindings=sorted(
            (root / "data" / "competitive" / "source-bindings").glob("*.json")
        ),
    )


def _source_bindings(
    paths: Iterable[Path | str], metadata: MetadataCatalog
) -> dict[str, SourceBinding]:
    known_series = {row.key: row for row in metadata.series}
    bindings: dict[str, SourceBinding] = {}
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != "1.0":
            raise ValueError("unsupported recorded source-binding schema")
        rows = payload.get("bindings")
        if not isinstance(rows, list):
            raise ValueError("recorded source bindings must be a list")
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("recorded source binding must be an object")
            source_sha256 = str(row.get("source_sha256", "")).casefold()
            if re.fullmatch(r"[0-9a-f]{64}", source_sha256) is None:
                raise ValueError("recorded source binding requires a SHA-256")
            binding = SourceBinding(
                series_key=str(row.get("series_key", "")),
                map_ordinal=row.get("map_ordinal"),
                provider=str(row.get("provider", "")),
                provider_match_id=str(row.get("provider_match_id", "")),
                provider_game_id=str(row.get("provider_game_id", "")),
                source_url=str(row.get("source_url", "")),
            )
            series = known_series.get(binding.series_key)
            if series is None or binding.map_ordinal > len(series.maps):
                raise ValueError("recorded source binding references an unknown Map Game")
            previous = bindings.get(source_sha256)
            if previous is not None and previous != binding:
                raise ValueError("one source SHA-256 cannot bind to competing Map Games")
            bindings[source_sha256] = binding
    return bindings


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
