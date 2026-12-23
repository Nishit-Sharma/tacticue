from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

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


# How a saved official match is written: for a recording with one map, and for one with several.
ONE_MAP, SEVERAL_MAPS = "1.0", "2.0"
# What stands for the event where no official match is known: a person said that there is none, or nobody knows yet.
SCRIM_WINDOW, NOT_KNOWN_WINDOW = "no-official-match", "match-not-known"
NO_MATCH_WINDOWS = {SCRIM_WINDOW: "No official match (scrim)", NOT_KNOWN_WINDOW: "Match not known yet"}
_RECORD_FIELDS = {"series_id", "ordinal", "official_map", "date", "event", "teams", "score", "team_keys", "left", "chosen_by",
                  "closest", "rounds"}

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
        # The recordings with several maps whose saved matches cannot be used.
        self.refused_matches: set[str] = set()
        # The events that only official matches name.
        self.official_windows: set[str] = set()
        saved = {path.name: path.read_text for path in official.glob("*.json")} if official is not None else {}
        if changed is not None:
            saved[f"{changed['source_sha256']}.json"] = lambda **_options: json.dumps(changed)
        for name, read in sorted(saved.items()):
            payload = None
            try:
                payload = json.loads(read(encoding="utf-8"))
                self._add_official(payload)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                if not isinstance(payload, dict) or payload.get("schema_version") != ONE_MAP:
                    self.refused_matches.add(name.removesuffix(".json"))
                # One damaged file must not keep the app from starting. The app looks for that match again.
                logger.warning("a saved official match cannot be used (%s)", type(error).__name__)
        self._name_official_maps()

    def _add_official(self, saved: Mapping[str, Any]) -> None:
        source_sha256, version = str(saved["source_sha256"]), saved["schema_version"]
        several = version == SEVERAL_MAPS
        maps = saved["maps"] if several else [saved]
        if version not in {ONE_MAP, SEVERAL_MAPS} or not is_sha256(source_sha256) or not maps or not all(
                row["record"]["rounds"] for row in maps):
            raise ValueError("unsupported saved official match")
        context, metadata, windows = self.context, self.metadata, self.windows
        for snapshot in saved["snapshots"] if several else filter(None, [saved.get("snapshot")]):
            known = {fact.key for fact in context.facts}
            added = tuple(fact for fact in normalize_snapshot(snapshot).facts if fact.key not in known)
            context = CompetitiveContext((*context.facts, *added), context.conflicts)
            metadata = MetadataCatalog.from_competitive_context(context)
            event = snapshot["match"]["event"]
            if not all(isinstance(game["map"], str) for game in snapshot["match"]["maps"]):
                raise ValueError("a map of the saved official match has no name")
            patch, phase = event["patch"]["id"], event["phase"]["id"]
            if not any((row.patch_window_id, row.competition_phase_id) == (patch, phase) for row in windows):
                dates = TimeWindow.from_iso(phase, event["phase"]["start"], event["phase"]["end"])
                windows = (*windows, MetaWindow(patch, phase, dates.start, dates.end, ()))
        parts = lambda rows: [{**row["binding"], "source_sha256": source_sha256, "start_ms": row["start_ms"],
                               "end_ms": row["end_ms"], "segment_review_status": "unreviewed_candidate"} for row in rows]
        bindings = _bindings(parts(maps) if several else [row["binding"] for row in maps if row.get("binding")], metadata)
        if several:
            _bindings(parts(waiting_choices(saved)), metadata)
            _check_several(saved, self._source_bindings.get(source_sha256) or bindings[source_sha256],
                           lambda series_key: _window_of(context, windows, series_key))
        if source_sha256 not in self._source_bindings:
            self._source_bindings.update(bindings)
        self.official_windows.update(row.id for row in windows[len(self.windows):])
        self.context, self.metadata, self.windows = context, metadata, windows
        self._official[source_sha256] = saved

    def _name_official_maps(self) -> None:
        """Every official map can be named in its own window, also one that no reviewed file knows."""

        named = [(window, fact.value) for series in self.metadata.series if (window := self.series_window(series.key))
                 for fact in self.context.facts
                 if fact.entity_type == "map_game" and fact.field == "official_map" and fact.provenance.provider == "grid"
                 and fact.entity_key.rsplit(":", 1)[0] == series.key]
        for window, name in sorted(named, key=lambda row: (row[0].start, row[1])):
            self.maps.add_identity(str(name), window.patch_window_id, window.start.date(),
                                   window.end.date() + timedelta(days=1))

    def official_record(self, source_sha256: str, series_key: str | None = None,
                        map_ordinal: int | None = None) -> Mapping[str, Any] | None:
        """The official map that this recording shows, with its rounds. With several maps, the one that is asked for."""

        saved = self._official.get(source_sha256)
        if saved is None or saved["schema_version"] == ONE_MAP:
            return saved and saved["record"]
        return next((row["record"] for row in saved["maps"] if _map_key(row) == (series_key, map_ordinal)), None)

    def several_official(self, source_sha256: str) -> Mapping[str, Any] | None:
        """The saved matches of a recording with several maps, with the maps that were left out."""

        saved = self._official.get(source_sha256)
        return saved if saved is not None and saved["schema_version"] == SEVERAL_MAPS else None

    def has_official(self, source_sha256: str) -> bool:
        """Whether the official record of this recording, or of a map in it, is saved."""

        return source_sha256 in self._official

    def source_maps(self, source_sha256: str) -> set[tuple[str, int]]:
        """The maps this recording shows, each as its series and its place there."""

        if (binding := self.source_binding(source_sha256)) is not None:
            return {(binding.series_key, binding.map_ordinal)}
        return {(row.series_key, row.map_ordinal) for row in self.source_segments(source_sha256)}

    def is_official(self, source_sha256: str) -> bool:
        """The matches of this recording are known only from the official record."""

        binding = self.source_binding(source_sha256)
        rows = self.source_segments(source_sha256) if binding is None else (binding,)
        return bool(rows) and all(row.provider == "grid" for row in rows)

    def recorded_series(self, teams: Sequence[str], ordinal: int, official_map: str, score: Sequence[int],
                        played: str) -> str | None:
        """The reviewed series with this very map, or None."""

        for series in (row for row in self.metadata.series if row.key in self._reviewed_series):
            window = self.series_window(series.key)
            game = self.map_game_context(series.key, ordinal)
            if (set(series.teams) == set(teams) and game and game.get("official_map") == official_map
                    and game["scores"] == dict(zip(teams, score))
                    and window is not None and window.start <= _moment(played) < window.end):
                return series.key
        return None

    def resolve_window(self, window_id: str) -> MetaWindow:
        matches = [row for row in self.windows if row.id == window_id]
        if len(matches) != 1:
            raise ValueError("This event is not known. Reload the page, and start a new batch with an event it lists.")
        return matches[0]

    def choices(self) -> list[dict[str, Any]]:
        return [
            {
                "id": row.id,
                "name": self.window_name(row.id),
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
        elif any(row.start_ms is not None for row in rows):
            # These belong to a part of the recording, and source_segments lists them.
            return None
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
        windows = {self.series_window(series_key) for series_key in {row.series_key for row in rows}}
        return windows.pop() if len(windows) == 1 else None

    def series_window(self, series_key: str) -> MetaWindow | None:
        return _window_of(self.context, self.windows, series_key)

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
        if meta_window_id in NO_MATCH_WINDOWS:
            return ()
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

    def window_name(self, window_id: str) -> str:
        """Event, stage and patch of a Meta Window by their recorded names. A part without one name gives the words of its id."""

        if window_id in NO_MATCH_WINDOWS:
            return NO_MATCH_WINDOWS[window_id]
        patch, _, phase = window_id.partition("@")[0].partition("&")
        series = {fact.entity_key for fact in self.context.facts
                  if (fact.entity_type, fact.field, fact.value) == ("series", "competition_phase_id", phase)}
        found: dict[str, set[str]] = {"event": set(), "competition_phase": set(), "patch_window": set()}
        for fact in self.context.facts:
            if fact.entity_type == "series" and fact.field == "event" and fact.entity_key in series:
                found["event"].add(str(fact.value))
            elif fact.field == "name" and (fact.entity_type, fact.entity_key) in {
                    ("competition_phase", phase), ("patch_window", patch)} and fact.value != fact.entity_key:
                found[fact.entity_type].add(str(fact.value))
        event, stage, version = (names.pop() if len(names) == 1 else fallback
                                 for names, fallback in zip(found.values(), ("", _words(phase), _words(patch))))
        return ", ".join(dict.fromkeys(part for part in (event, stage, version) if part))

    def _validate_maps(self) -> None:
        unknown = _referenced_maps(self.context) - self.maps.map_ids
        if unknown:
            raise ValueError(f"recorded provider data contains unknown maps: {sorted(unknown)}")


def _words(key: str) -> str:
    return key[:1].upper() + key[1:].replace("-", " ")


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


def _window_of(context: CompetitiveContext, windows: Iterable[MetaWindow], series_key: str) -> MetaWindow | None:
    """The event and patch a series was played in."""

    values = {
        fact.field: str(fact.value)
        for fact in context.facts
        if fact.entity_type == "series"
        and fact.entity_key == series_key
        and fact.field in {"patch_window_id", "competition_phase_id"}
    }
    matches = [
        row
        for row in windows
        if row.patch_window_id == values.get("patch_window_id")
        and row.competition_phase_id == values.get("competition_phase_id")
    ]
    return matches[0] if len(matches) == 1 else None


def _map_key(row: Mapping[str, Any]) -> tuple[str, int]:
    return row["binding"]["series_key"], row["binding"]["map_ordinal"]


def waiting_choices(saved: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What a person chose for the maps that are left out because the report covers another event."""

    return [{**row["choice"], "start_ms": row["start_ms"], "end_ms": row["end_ms"]}
            for row in saved["left_out"] if "choice" in row]


def _check_several(saved: Mapping[str, Any], bindings: Iterable[SourceBinding],
                   window_of: Callable[[str], MetaWindow | None]) -> None:
    """Refuse the saved matches of a recording as a whole when any of its maps cannot be right."""

    maps, left_out, waiting = saved["maps"], saved["left_out"], waiting_choices(saved)
    known = [*maps, *waiting]
    parts = sorted((row["start_ms"], row["end_ms"]) for row in (*maps, *left_out))
    records = [row["record"] for row in known]
    windows = {window_of(series_key) for series_key, _ordinal in map(_map_key, maps)}
    if (
        any(later[0] < end for (_start, end), later in zip(parts, parts[1:]))
        or not all(start < end for start, end in parts)
        # Two parts of a recording never show the same official map.
        or len({_map_key(row) for row in known}) < len(known)
        or len({(row["series_id"], row["ordinal"]) for row in records}) < len(known)
        or not {_map_key(row) for row in maps} <= {(row.series_key, row.map_ordinal) for row in bindings}
        or not all(row.keys() >= _RECORD_FIELDS and all(map(_is_round, row["rounds"]))
                   and (row["left"] in (0, 1) or row["left"] is None and row["chosen_by"] == "person") for row in records)
        or not all(isinstance(value, str) for row in records
                   for value in (row["official_map"], row["date"], row["event"], *row["teams"]))
        or not all(row["record"]["chosen_by"] == "person" and row["record"]["rounds"]
                   and window_of(row["binding"]["series_key"]) for row in waiting)
        or not all(isinstance(row["reason"], str) and isinstance(row["closest"], list) for row in left_out)
        # A report covers one event.
        or len(windows) != 1 or None in windows
    ):
        raise ValueError("the saved official matches of this recording contradict each other")


def _is_round(row: Mapping[str, Any]) -> bool:
    return row["winner"] in (0, 1) and len(row["sides"]) == 2 and all(
        type(count) is int for field in ("kills", "deaths") for count in row[field].values())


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
