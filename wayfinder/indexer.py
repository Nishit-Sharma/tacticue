from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, replace
from typing import Callable, Collection, Iterable, Mapping, Sequence, Tuple

from .competitive import CompetitiveContext
from .extraction.broadcast_signals import (
    BroadcastInterval,
    BroadcastSample,
    BroadcastState,
    iter_broadcast_intervals,
)
from .extraction.contract import ContractError


INDEX_CONTRACT_VERSION = "1.1"
_TOKEN = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class IndexSample:
    """One cheap timestamp sample plus optional map-slate identity evidence."""

    broadcast: BroadcastSample
    official_map: str | None = None
    identity_confidence: float | None = None

    def __post_init__(self) -> None:
        confidence = (
            self.broadcast.confidence
            if self.identity_confidence is None
            else self.identity_confidence
        )
        if not 0.0 <= confidence <= 1.0:
            raise ContractError("identity confidence must be in [0, 1]")

    @property
    def timestamp_ms(self) -> int:
        return self.broadcast.timestamp_ms

    @property
    def confidence(self) -> float:
        return (
            self.broadcast.confidence
            if self.identity_confidence is None
            else self.identity_confidence
        )


@dataclass(frozen=True)
class SeriesMetadata:
    key: str
    teams: Tuple[str, ...]
    maps: Tuple[str, ...]


@dataclass(frozen=True)
class SourceBinding:
    series_key: str
    map_ordinal: int
    provider: str
    provider_match_id: str
    provider_game_id: str
    source_url: str
    hud_player_order: Tuple[str, ...] | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    segment_review_status: str | None = None

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, str) and value.strip()
            for value in (
                self.series_key,
                self.provider,
                self.provider_match_id,
                self.provider_game_id,
                self.source_url,
            )
        ):
            raise ValueError("source binding identity and provenance must be non-empty")
        if (
            isinstance(self.map_ordinal, bool)
            or not isinstance(self.map_ordinal, int)
            or self.map_ordinal < 1
        ):
            raise ValueError("source binding map ordinal must be positive")
        if (self.start_ms is None) != (self.end_ms is None) or (
            self.start_ms is not None
            and (
                isinstance(self.start_ms, bool)
                or isinstance(self.end_ms, bool)
                or not isinstance(self.start_ms, int)
                or not isinstance(self.end_ms, int)
                or self.start_ms < 0
                or self.end_ms <= self.start_ms
            )
        ):
            raise ValueError("source segment binding must have an ordered millisecond range")
        if (
            self.start_ms is not None
            and self.segment_review_status
            not in {"unreviewed_candidate", "human_reviewed"}
        ) or (self.start_ms is None and self.segment_review_status is not None):
            raise ValueError("source segment binding must declare its review status")
        if self.hud_player_order is not None and (
            not isinstance(self.hud_player_order, tuple)
            or len(self.hud_player_order) != 10
            or not all(
                isinstance(player, str) and player.strip()
                for player in self.hud_player_order
            )
            or len({player.casefold() for player in self.hud_player_order}) != 10
        ):
            raise ValueError("source binding HUD player order must name ten unique slots")

    @property
    def evidence(self) -> Tuple[str, ...]:
        return (
            (
                "recorded_source_segment"
                if self.start_ms is not None
                else "recorded_source_binding"
            ),
            f"provider:{self.provider}",
            f"provider_match_id:{self.provider_match_id}",
            f"provider_game_id:{self.provider_game_id}",
            f"source_url:{self.source_url}",
            *(
                (f"source_range_ms:{self.start_ms}:{self.end_ms}",)
                if self.start_ms is not None
                else ()
            ),
            *(
                (f"segment_review_status:{self.segment_review_status}",)
                if self.segment_review_status is not None
                else ()
            ),
        )

    def to_dict(self) -> dict[str, object]:
        value: dict[str, object] = {
            "series_key": self.series_key,
            "map_ordinal": self.map_ordinal,
            "provider": self.provider,
            "provider_match_id": self.provider_match_id,
            "provider_game_id": self.provider_game_id,
            "source_url": self.source_url,
        }
        if self.hud_player_order is not None:
            value["hud_player_order"] = list(self.hud_player_order)
        if self.start_ms is not None:
            value["start_ms"] = self.start_ms
            value["end_ms"] = self.end_ms
            value["segment_review_status"] = self.segment_review_status
        return value


@dataclass(frozen=True)
class MetadataCatalog:
    """The small identity subset needed by the broadcast index."""

    aliases: Mapping[str, Tuple[str, ...]]
    series: Tuple[SeriesMetadata, ...]
    source_binding: SourceBinding | None = None
    source_segments: Tuple[SourceBinding, ...] = ()

    def __post_init__(self) -> None:
        if self.source_binding is not None and self.source_binding.start_ms is not None:
            raise ContractError("single-map source binding cannot contain a source range")
        previous_end = -1
        for binding in self.source_segments:
            if binding.start_ms is None or binding.start_ms < previous_end:
                raise ContractError("source segment bindings must be ranged and non-overlapping")
            previous_end = binding.end_ms or previous_end

    @classmethod
    def from_competitive_context(cls, context: CompetitiveContext) -> "MetadataCatalog":
        aliases: dict[str, set[str]] = {}
        team_keys = {
            fact.entity_key for fact in context.facts if fact.entity_type == "team"
        }
        for key in team_keys:
            aliases.setdefault(_identity(key), set()).add(key)
        for fact in context.facts:
            if fact.entity_type == "team" and fact.field == "name":
                aliases.setdefault(_identity(str(fact.value)), set()).add(fact.entity_key)
            elif fact.entity_type == "team" and fact.field == "aliases":
                if isinstance(fact.value, list):
                    for alias in fact.value:
                        aliases.setdefault(_identity(str(alias)), set()).add(
                            fact.entity_key
                        )

        teams_by_series: dict[str, set[tuple[str, ...]]] = {}
        maps_by_series: dict[str, dict[int, set[str]]] = {}
        for fact in context.facts:
            if fact.entity_type == "series" and fact.field == "teams":
                if isinstance(fact.value, list):
                    teams_by_series.setdefault(fact.entity_key, set()).add(
                        tuple(str(team) for team in fact.value)
                    )
            elif fact.entity_type == "map_game" and fact.field == "official_map":
                try:
                    series_key, ordinal_text = fact.entity_key.rsplit(":", 1)
                    ordinal = int(ordinal_text)
                except (ValueError, TypeError):
                    continue
                maps_by_series.setdefault(series_key, {}).setdefault(ordinal, set()).add(
                    str(fact.value)
                )

        series = []
        for key, team_values in sorted(teams_by_series.items()):
            maps = maps_by_series.get(key, {})
            if len(team_values) != 1 or any(len(values) != 1 for values in maps.values()):
                continue
            teams = next(iter(team_values))
            series.append(
                SeriesMetadata(
                    key=key,
                    teams=teams,
                    maps=tuple(next(iter(maps[index])) for index in sorted(maps)),
                )
            )
        return cls(
            aliases={key: tuple(sorted(values)) for key, values in aliases.items()},
            series=tuple(series),
        )

    def among(self, teams: Collection[str]) -> "MetadataCatalog":
        """The same names where only these teams play. Several teams can share a tag, and here it means one of these."""

        return replace(self, aliases={
            name: tuple(key for key in keys if key in teams) or keys for name, keys in self.aliases.items()})

    def resolve_team(self, value: str) -> str | None:
        matches = self.teams_named(value)
        return matches[0] if len(matches) == 1 else None

    def teams_named(self, value: str) -> Tuple[str, ...]:
        return self.aliases.get(_identity(value), ())

    def to_dict(self) -> dict[str, object]:
        return {
            "aliases": {key: list(value) for key, value in sorted(self.aliases.items())},
            "series": [
                {"key": row.key, "teams": list(row.teams), "maps": list(row.maps)}
                for row in self.series
            ],
            "source_binding": (
                self.source_binding.to_dict() if self.source_binding is not None else None
            ),
            "source_segments": [row.to_dict() for row in self.source_segments],
        }


@dataclass(frozen=True)
class MapGameCandidate:
    start_ms: int
    end_ms: int
    series_key: str | None
    ordinal: int | None
    official_map: str | None
    team_keys: Tuple[str, ...]
    observed_team_names: Tuple[str, ...]
    confidence: float
    terminal_map_end: bool
    selected_for_deep_analysis: bool
    deep_queue_key: str | None
    ambiguities: Tuple[str, ...] = ()
    identity_evidence: Tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "series_key": self.series_key,
            "ordinal": self.ordinal,
            "official_map": self.official_map,
            "team_keys": list(self.team_keys),
            "observed_team_names": list(self.observed_team_names),
            "confidence": self.confidence,
            "terminal_map_end": self.terminal_map_end,
            "selected_for_deep_analysis": self.selected_for_deep_analysis,
            "deep_queue_key": self.deep_queue_key,
            "ambiguities": list(self.ambiguities),
            "identity_evidence": list(self.identity_evidence),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "MapGameCandidate":
        return cls(
            start_ms=int(payload["start_ms"]),
            end_ms=int(payload["end_ms"]),
            series_key=_optional_text(payload.get("series_key")),
            ordinal=(int(payload["ordinal"]) if payload.get("ordinal") is not None else None),
            official_map=_optional_text(payload.get("official_map")),
            team_keys=tuple(str(value) for value in payload.get("team_keys", [])),
            observed_team_names=tuple(
                str(value) for value in payload.get("observed_team_names", [])
            ),
            confidence=float(payload["confidence"]),
            terminal_map_end=bool(payload["terminal_map_end"]),
            selected_for_deep_analysis=bool(payload["selected_for_deep_analysis"]),
            deep_queue_key=_optional_text(payload.get("deep_queue_key")),
            ambiguities=tuple(str(value) for value in payload.get("ambiguities", [])),
            identity_evidence=tuple(
                str(value) for value in payload.get("identity_evidence", [])
            ),
        )


@dataclass(frozen=True)
class BroadcastIndex:
    source_key: str
    target_team: str
    sample_count: int
    intervals: Tuple[BroadcastInterval, ...]
    map_games: Tuple[MapGameCandidate, ...]
    contract_version: str = INDEX_CONTRACT_VERSION

    @property
    def selected_map_games(self) -> tuple[MapGameCandidate, ...]:
        return tuple(row for row in self.map_games if row.selected_for_deep_analysis)

    def to_dict(self) -> dict[str, object]:
        return {
            "contract_version": self.contract_version,
            "source_key": self.source_key,
            "target_team": self.target_team,
            "sample_count": self.sample_count,
            "intervals": [row.to_dict() for row in self.intervals],
            "map_games": [row.to_dict() for row in self.map_games],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "BroadcastIndex":
        if payload.get("contract_version") != INDEX_CONTRACT_VERSION:
            raise ContractError("unsupported broadcast index contract")
        intervals = tuple(
            BroadcastInterval(
                start_ms=int(row["start_ms"]),
                end_ms=int(row["end_ms"]),
                state=BroadcastState(str(row["state"])),
                confidence=float(row["confidence"]),
                evidence=tuple(str(value) for value in row.get("evidence", [])),
                conflicts=tuple(str(value) for value in row.get("conflicts", [])),
            )
            for row in payload.get("intervals", [])
            if isinstance(row, Mapping)
        )
        map_games = tuple(
            MapGameCandidate.from_dict(row)
            for row in payload.get("map_games", [])
            if isinstance(row, Mapping)
        )
        return cls(
            source_key=str(payload["source_key"]),
            target_team=str(payload["target_team"]),
            sample_count=int(payload["sample_count"]),
            intervals=intervals,
            map_games=map_games,
        )


ReadyCallback = Callable[[MapGameCandidate], None]
ProgressCallback = Callable[[int, int, int, int], None]


def build_broadcast_index(
    samples: Iterable[IndexSample],
    *,
    source_key: str,
    end_ms: int,
    metadata: MetadataCatalog,
    target_team: str,
    on_ready: ReadyCallback | None = None,
    on_progress: ProgressCallback | None = None,
    min_identity_confidence: float = 0.75,
) -> BroadcastIndex:
    """Index sampled timestamps; work is proportional to samples, never source frames."""

    if not source_key.strip():
        raise ContractError("source key is required")
    target_key = metadata.resolve_team(target_team)
    if target_key is None:
        raise ContractError("Target Team must resolve uniquely against competitive metadata")
    if metadata.source_segments:
        return _build_source_segment_index(
            samples,
            source_key=source_key,
            end_ms=end_ms,
            metadata=metadata,
            target_key=target_key,
            on_ready=on_ready,
            on_progress=on_progress,
        )
    consumed: deque[IndexSample] = deque()
    sample_count = 0

    def broadcasts():
        nonlocal sample_count
        for row in samples:
            consumed.append(row)
            sample_count += 1
            yield row.broadcast

    intervals = []
    map_games: list[MapGameCandidate] = []
    candidate_start: int | None = None
    candidate_samples: list[IndexSample] = []
    pending_start: int | None = None
    pending_samples: list[IndexSample] = []
    selected_count = 0

    def finalize(end: int, terminal: bool) -> None:
        nonlocal candidate_start, candidate_samples, selected_count
        if candidate_start is None:
            return
        candidate = _resolve_candidate(
            source_key=source_key,
            start_ms=candidate_start,
            end_ms=end,
            terminal_map_end=terminal,
            samples=candidate_samples,
            metadata=metadata,
            target_key=target_key,
            min_identity_confidence=min_identity_confidence,
        )
        map_games.append(candidate)
        if candidate.selected_for_deep_analysis and on_ready is not None:
            on_ready(candidate)
        selected_count += candidate.selected_for_deep_analysis
        candidate_start = None
        candidate_samples = []

    for interval in iter_broadcast_intervals(broadcasts(), end_ms=end_ms):
        intervals.append(interval)
        rows = []
        while consumed and consumed[0].timestamp_ms < interval.end_ms:
            row = consumed.popleft()
            if row.timestamp_ms >= interval.start_ms:
                rows.append(row)

        if interval.state == BroadcastState.PRE_MAP:
            if candidate_start is not None:
                finalize(interval.start_ms, False)
            pending_start = pending_start if pending_start is not None else interval.start_ms
            pending_samples.extend(rows)
        elif interval.state == BroadcastState.LIVE_OBSERVER_FEED:
            if candidate_start is None:
                candidate_start = pending_start if pending_start is not None else interval.start_ms
                candidate_samples = pending_samples + rows
                pending_start = None
                pending_samples = []
            else:
                candidate_samples.extend(rows)
        elif candidate_start is not None:
            candidate_samples.extend(rows)
            if interval.state == BroadcastState.MAP_END:
                finalize(interval.end_ms, True)
            elif (
                interval.state == BroadcastState.DESK_INTERMISSION
                and metadata.source_binding is None
            ):
                finalize(interval.start_ms, False)
        elif interval.state == BroadcastState.DESK_INTERMISSION:
            pending_start = None
            pending_samples = []

        if on_progress is not None:
            on_progress(interval.end_ms, end_ms, len(map_games), selected_count)

    finalize(end_ms, False)
    return BroadcastIndex(
        source_key=source_key,
        target_team=target_key,
        sample_count=sample_count,
        intervals=tuple(intervals),
        map_games=tuple(map_games),
    )


def _build_source_segment_index(
    samples: Iterable[IndexSample],
    *,
    source_key: str,
    end_ms: int,
    metadata: MetadataCatalog,
    target_key: str,
    on_ready: ReadyCallback | None,
    on_progress: ProgressCallback | None,
) -> BroadcastIndex:
    bindings = deque(metadata.source_segments)
    if bindings[-1].end_ms is None or bindings[-1].end_ms > end_ms:
        raise ContractError("source segment binding exceeds the source duration")
    sample_count = 0
    intervals: list[BroadcastInterval] = []
    map_games: list[MapGameCandidate] = []
    selected_count = 0

    def broadcasts():
        nonlocal sample_count
        for row in samples:
            sample_count += 1
            yield row.broadcast

    for interval in iter_broadcast_intervals(broadcasts(), end_ms=end_ms):
        intervals.append(interval)
        while bindings and bindings[0].end_ms <= interval.end_ms:
            binding = bindings.popleft()
            series = next(row for row in metadata.series if row.key == binding.series_key)
            has_live_evidence = any(
                row.state == BroadcastState.LIVE_OBSERVER_FEED
                and row.start_ms < binding.end_ms
                and row.end_ms > binding.start_ms
                for row in intervals
            )
            selected = target_key in series.teams and has_live_evidence
            candidate = MapGameCandidate(
                start_ms=binding.start_ms,
                end_ms=binding.end_ms,
                series_key=series.key,
                ordinal=binding.map_ordinal,
                official_map=series.maps[binding.map_ordinal - 1],
                team_keys=tuple(sorted(series.teams)),
                observed_team_names=(),
                confidence=1.0 if has_live_evidence else 0.0,
                terminal_map_end=False,
                selected_for_deep_analysis=selected,
                deep_queue_key=(
                    f"deep:{source_key}:{binding.start_ms}:{binding.end_ms}:"
                    f"{series.key}:{binding.map_ordinal}"
                    if selected
                    else None
                ),
                ambiguities=(
                    () if has_live_evidence else ("source_segment_live_evidence_unavailable",)
                ),
                identity_evidence=binding.evidence,
            )
            map_games.append(candidate)
            if selected and on_ready is not None:
                on_ready(candidate)
            selected_count += selected
        if on_progress is not None:
            on_progress(interval.end_ms, end_ms, len(map_games), selected_count)

    return BroadcastIndex(
        source_key=source_key,
        target_team=target_key,
        sample_count=sample_count,
        intervals=tuple(intervals),
        map_games=tuple(map_games),
    )


def _resolve_candidate(
    *,
    source_key: str,
    start_ms: int,
    end_ms: int,
    terminal_map_end: bool,
    samples: Sequence[IndexSample],
    metadata: MetadataCatalog,
    target_key: str,
    min_identity_confidence: float,
) -> MapGameCandidate:
    team_votes: dict[tuple[str, ...], list[float]] = {}
    map_votes: dict[str, list[float]] = {}
    observed_names: set[str] = set()
    for row in samples:
        hud = row.broadcast.hud
        if hud is not None:
            names = tuple(
                value.strip()
                for value in (hud.left_team_name, hud.right_team_name)
                if value and value.strip()
            )
            observed_names.update(names)
            resolved = tuple(sorted(filter(None, (metadata.resolve_team(name) for name in names))))
            if len(resolved) == 2 and len(set(resolved)) == 2:
                team_votes.setdefault(resolved, []).append(hud.confidence)
        if row.official_map and row.official_map.strip():
            map_votes.setdefault(_identity(row.official_map), []).append(row.confidence)

    teams, team_confidence = _winning_vote(team_votes)
    teams = teams or ()
    map_token, map_confidence = _winning_vote(map_votes)
    official_map = None
    if map_token is not None:
        known_maps = {
            _identity(map_name): map_name
            for series in metadata.series
            for map_name in series.maps
        }
        official_map = known_maps.get(map_token)

    ambiguities = []
    identity_evidence: tuple[str, ...] = ()
    binding_conflict = False
    binding = metadata.source_binding
    if binding is not None:
        bound_series = next(
            (row for row in metadata.series if row.key == binding.series_key), None
        )
        if (
            bound_series is None
            or binding.map_ordinal > len(bound_series.maps)
        ):
            ambiguities.append("source_binding_invalid")
            binding_conflict = True
        else:
            bound_teams = tuple(sorted(bound_series.teams))
            bound_map = bound_series.maps[binding.map_ordinal - 1]
            if teams and set(teams) != set(bound_teams):
                ambiguities.append("source_binding_team_conflict")
                binding_conflict = True
            else:
                teams = bound_teams
                team_confidence = 1.0
            if official_map is not None and _identity(official_map) != _identity(bound_map):
                ambiguities.append("source_binding_map_conflict")
                binding_conflict = True
            else:
                official_map = bound_map
                map_confidence = 1.0
            identity_evidence = binding.evidence

    matches: list[tuple[SeriesMetadata, int]] = []
    if binding is not None and not binding_conflict:
        # Two teams can play one map in several series, and only the binding says which one this is.
        matches.append((bound_series, binding.map_ordinal))
    elif teams and official_map:
        for series in metadata.series:
            if set(series.teams) == set(teams):
                for ordinal, map_name in enumerate(series.maps, start=1):
                    if _identity(map_name) == _identity(official_map):
                        matches.append((series, ordinal))
    if not teams:
        ambiguities.append("team_identity_unresolved")
    if official_map is None:
        ambiguities.append("map_identity_unresolved")
    if len(matches) != 1:
        ambiguities.append("series_map_identity_unresolved")

    series_key = matches[0][0].key if len(matches) == 1 else None
    ordinal = matches[0][1] if len(matches) == 1 else None
    identity_confidence = min(team_confidence, map_confidence) if matches else 0.0
    confidence = identity_confidence
    selected = (
        target_key in teams
        and len(matches) == 1
        and confidence >= min_identity_confidence
        and not binding_conflict
    )
    queue_key = (
        f"deep:{source_key}:{start_ms}:{end_ms}:{series_key}:{ordinal}"
        if selected
        else None
    )
    return MapGameCandidate(
        start_ms=start_ms,
        end_ms=end_ms,
        series_key=series_key,
        ordinal=ordinal,
        official_map=official_map,
        team_keys=teams,
        observed_team_names=tuple(sorted(observed_names)),
        confidence=confidence,
        terminal_map_end=terminal_map_end,
        selected_for_deep_analysis=selected,
        deep_queue_key=queue_key,
        ambiguities=tuple(ambiguities),
        identity_evidence=identity_evidence,
    )


def _winning_vote(votes):
    if not votes:
        return None, 0.0
    ranked = sorted(
        ((sum(weights), value, weights) for value, weights in votes.items()),
        key=lambda row: (-row[0], str(row[1])),
    )
    total = sum(row[0] for row in ranked)
    weight, value, supports = ranked[0]
    if total <= 0:
        return None, 0.0
    confidence = (weight / total) * (sum(supports) / len(supports))
    return value, confidence


def _identity(value: str) -> str:
    return _TOKEN.sub("", value.casefold())


def _optional_text(value: object) -> str | None:
    return str(value) if value is not None else None
