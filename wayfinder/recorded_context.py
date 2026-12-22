from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .artifacts import is_sha256
from .competitive import (
    CompetitiveContext,
    TeamMapProfile,
    derive_team_map_profiles,
    normalize_snapshot,
    reconcile_snapshots,
)
from .indexer import MetadataCatalog, SourceBinding
from .maps import OfficialMapRegistry
from .meta import MetaWindow, RosterWindow, TimeWindow, build_meta_windows


logger = logging.getLogger(__name__)


class RecordedContext:
    """What is known about matches: the reviewed files of the app, and the official matches it found itself.

    A reviewed file always wins over an official match, and its Meta Windows stay the same with or without them.
    """

    def __init__(
        self,
        snapshots: Iterable[Path | str],
        *,
        map_registry: Path | str,
        source_bindings: Iterable[Path | str] = (),
        official: Path | None = None,
        changed: Mapping[str, Any] | None = None,
    ):
        """changed is an official match that is not saved yet. It counts instead of the saved one of its recording."""

        snapshots, source_bindings = tuple(snapshots), tuple(source_bindings)
        self.reloaded = lambda changed=None: RecordedContext(
            snapshots, map_registry=map_registry, source_bindings=source_bindings, official=official, changed=changed)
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
        self._reviewed_series = {row.key for row in self.metadata.series}
        self._official: dict[str, Mapping[str, Any]] = {}
        saved = {path.name: path.read_text for path in official.glob("*.json")} if official is not None else {}
        if changed is not None:
            saved[f"{changed['source_sha256']}.json"] = lambda **_options: json.dumps(changed)
        for _name, read in sorted(saved.items()):
            try:
                self._add_official(json.loads(read(encoding="utf-8")))
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                # One damaged file must not keep the app from starting. The app looks for that match again.
                logger.warning("a saved official match cannot be used (%s)", type(error).__name__)
        self._name_official_maps()

    def _add_official(self, saved: Mapping[str, Any]) -> None:
        source_sha256, record = str(saved["source_sha256"]), saved["record"]
        if saved["schema_version"] != "1.0" or not is_sha256(source_sha256) or not record["rounds"]:
            raise ValueError("unsupported saved official match")
        context, metadata, windows = self.context, self.metadata, self.windows
        if snapshot := saved.get("snapshot"):
            known = {fact.key for fact in context.facts}
            added = tuple(fact for fact in normalize_snapshot(snapshot).facts if fact.key not in known)
            context = CompetitiveContext((*context.facts, *added), context.conflicts)
            metadata = MetadataCatalog.from_competitive_context(context)
            event = snapshot["match"]["event"]
            patch, phase = event["patch"]["id"], event["phase"]["id"]
            if not any((row.patch_window_id, row.competition_phase_id) == (patch, phase) for row in windows):
                dates = TimeWindow.from_iso(phase, event["phase"]["start"], event["phase"]["end"])
                windows = (*windows, MetaWindow(patch, phase, dates.start, dates.end, ()))
        if (binding := saved.get("binding")) and source_sha256 not in self._source_bindings:
            self._source_bindings.update(_bindings([binding], metadata))
        self.context, self.metadata, self.windows = context, metadata, windows
        self._official[source_sha256] = record

    def _name_official_maps(self) -> None:
        """Every official map can be named in its own window, also one that no reviewed file knows."""

        named = [(window, fact.value) for series in self.metadata.series if (window := self._series_window(series.key))
                 for fact in self.context.facts
                 if fact.entity_type == "map_game" and fact.field == "official_map" and fact.provenance.provider == "grid"
                 and fact.entity_key.rsplit(":", 1)[0] == series.key]
        for window, name in sorted(named, key=lambda row: (row[0].start, row[1])):
            self.maps.add_identity(str(name), window.patch_window_id, window.start.date(),
                                   window.end.date() + timedelta(days=1))

    def official_record(self, source_sha256: str) -> Mapping[str, Any] | None:
        """The official map that this recording shows, with its rounds."""

        return self._official.get(source_sha256)

    def is_official(self, source_sha256: str) -> bool:
        """The match of this recording is known only from the official record."""

        binding = self.source_binding(source_sha256)
        return binding is not None and binding.provider == "grid"

    def recorded_series(self, teams: Sequence[str], ordinal: int, official_map: str, score: Sequence[int],
                        played: str) -> str | None:
        """The reviewed series with this very map, or None."""

        for series in (row for row in self.metadata.series if row.key in self._reviewed_series):
            window = self._series_window(series.key)
            game = self.map_game_context(series.key, ordinal)
            if (set(series.teams) == set(teams) and game and game.get("official_map") == official_map
                    and game["scores"] == dict(zip(teams, score))
                    and window is not None and window.start <= _moment(played) < window.end):
                return series.key
        return None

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

    def source_binding(
        self,
        source_sha256: str,
        series_key: str | None = None,
        map_ordinal: int | None = None,
    ) -> SourceBinding | None:
        stored = self._source_bindings.get(source_sha256, ())
        rows = (stored,) if isinstance(stored, SourceBinding) else stored
        if series_key is not None and map_ordinal is not None:
            rows = tuple(
                row
                for row in rows
                if row.series_key == series_key and row.map_ordinal == map_ordinal
            )
        return rows[0] if len(rows) == 1 else None

    def source_segments(self, source_sha256: str) -> tuple[SourceBinding, ...]:
        stored = self._source_bindings.get(source_sha256, ())
        rows = (stored,) if isinstance(stored, SourceBinding) else stored
        return tuple(
            row
            for row in rows
            if row.start_ms is not None
        )

    def source_window(self, source_sha256: str) -> MetaWindow | None:
        stored = self._source_bindings.get(source_sha256, ())
        rows = (stored,) if isinstance(stored, SourceBinding) else stored
        series_keys = {row.series_key for row in rows}
        if len(series_keys) != 1:
            return None
        return self._series_window(next(iter(series_keys)))

    def _series_window(self, series_key: str) -> MetaWindow | None:
        values = {
            fact.field: str(fact.value)
            for fact in self.context.facts
            if fact.entity_type == "series"
            and fact.entity_key == series_key
            and fact.field in {"patch_window_id", "competition_phase_id"}
        }
        matches = [
            row
            for row in self.windows
            if row.patch_window_id == values.get("patch_window_id")
            and row.competition_phase_id == values.get("competition_phase_id")
        ]
        return matches[0] if len(matches) == 1 else None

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

    def team_map_profiles(self, meta_window_id: str) -> tuple[TeamMapProfile, ...]:
        self.resolve_window(meta_window_id)
        return derive_team_map_profiles(
            self.context.facts, meta_window_id=meta_window_id
        )

    def report_team(self, typed: str) -> str:
        """The recorded key of the team this name means. A name of no team, or of several, stays as typed."""

        key = self.metadata.resolve_team(typed)
        return typed if key is None or key.casefold() == typed.casefold() else key

    def team_doubt(self, typed: str) -> str | None:
        """Why this name does not mean exactly one recorded team."""

        teams = [self.team_name(key) for key in self.metadata.teams_named(typed)]
        if len(teams) > 1:
            return f'"{typed}" can mean {" or ".join(teams)}. Type the full team name.'
        return None if teams else f'"{typed}" matches no team in the recorded match data.'

    def team_name(self, team_key: str) -> str:
        """The team's recorded name, or the key when the providers give none or disagree."""

        names = {
            str(fact.value)
            for fact in self.context.facts
            if fact.entity_type == "team" and fact.entity_key == team_key and fact.field == "name"
        }
        return names.pop() if len(names) == 1 else team_key

    def _validate_maps(self) -> None:
        unknown = _referenced_maps(self.context) - self.maps.map_ids
        if unknown:
            raise ValueError(f"recorded provider data contains unknown maps: {sorted(unknown)}")


def default_recorded_context(root: Path, official: Path | None = None) -> RecordedContext:
    return RecordedContext(
        sorted((root / "data" / "competitive").glob("*.json")),
        map_registry=root / "data" / "maps" / "registry.json",
        source_bindings=sorted(
            (root / "data" / "competitive" / "source-bindings").glob("*.json")
        ),
        official=official,
    )


def _moment(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _source_bindings(
    paths: Iterable[Path | str], metadata: MetadataCatalog
) -> dict[str, tuple[SourceBinding, ...]]:
    found = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != "1.0":
            raise ValueError("unsupported recorded source-binding schema")
        rows = payload.get("bindings")
        if not isinstance(rows, list):
            raise ValueError("recorded source bindings must be a list")
        found.extend(rows)
    return _bindings(found, metadata)


def _bindings(found: Iterable[Any], metadata: MetadataCatalog) -> dict[str, tuple[SourceBinding, ...]]:
    known_series = {row.key: row for row in metadata.series}
    bindings: dict[str, list[SourceBinding]] = {}
    for row in found:
        if not isinstance(row, dict):
            raise ValueError("recorded source binding must be an object")
        source_sha256 = str(row.get("source_sha256", ""))
        if not is_sha256(source_sha256):
            raise ValueError("recorded source binding requires a SHA-256")
        binding = SourceBinding(
            series_key=str(row.get("series_key", "")),
            map_ordinal=row.get("map_ordinal"),
            provider=str(row.get("provider", "")),
            provider_match_id=str(row.get("provider_match_id", "")),
            provider_game_id=str(row.get("provider_game_id", "")),
            source_url=str(row.get("source_url", "")),
            hud_player_order=(
                tuple(row["hud_player_order"])
                if isinstance(row.get("hud_player_order"), list)
                else None
            ),
            start_ms=row.get("start_ms"),
            end_ms=row.get("end_ms"),
            segment_review_status=row.get("segment_review_status"),
        )
        series = known_series.get(binding.series_key)
        if series is None or binding.map_ordinal > len(series.maps):
            raise ValueError("recorded source binding references an unknown Map Game")
        rows_for_source = bindings.setdefault(source_sha256, [])
        if binding not in rows_for_source:
            rows_for_source.append(binding)
    resolved = {}
    for source_sha256, rows in bindings.items():
        rows.sort(key=lambda row: row.start_ms if row.start_ms is not None else -1)
        if len(rows) > 1 and any(row.start_ms is None for row in rows):
            raise ValueError("one source SHA-256 cannot bind to competing Map Games")
        if any(
            current.start_ms < previous.end_ms
            for previous, current in zip(rows, rows[1:])
        ):
            raise ValueError("source segment bindings must not overlap")
        resolved[source_sha256] = tuple(rows)
    return resolved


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


def _referenced_maps(context: CompetitiveContext) -> set[str]:
    values = set()
    for fact in context.facts:
        if fact.entity_type == "map_game" and fact.field == "official_map":
            values.add(str(fact.value).casefold())
        elif (
            fact.entity_type == "veto"
            and fact.field == "action"
            and isinstance(fact.value, dict)
        ):
            values.add(str(fact.value.get("map", "")).casefold())
    return {value for value in values if value}
