from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple


class CompetitiveSnapshotError(ValueError):
    """Raised when a recorded provider snapshot does not satisfy its contract."""


@dataclass(frozen=True)
class TeamMapProfile:
    """Opportunity-adjusted inputs for one team on one Official Map."""

    team: str
    official_map: str
    meta_window_id: str
    preference: Optional[float] = None
    avoidance: Optional[float] = None
    strength: Optional[float] = None
    weakness: Optional[float] = None
    attack_strength: Optional[float] = None
    defense_strength: Optional[float] = None
    opportunities: int = 0
    days_since_played: Optional[float] = None

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, str) or not value
            for value in (self.team, self.official_map, self.meta_window_id)
        ):
            raise ValueError("team, official_map, and meta_window_id must be non-empty")
        for field in (
            "preference",
            "avoidance",
            "strength",
            "weakness",
            "attack_strength",
            "defense_strength",
        ):
            value = getattr(self, field)
            if isinstance(value, bool):
                raise ValueError(f"{field} must be numeric")
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{field} must be between 0 and 1")
        if (
            isinstance(self.opportunities, bool)
            or not isinstance(self.opportunities, int)
            or self.opportunities < 0
        ):
            raise ValueError("opportunities must be a non-negative integer")
        if isinstance(self.days_since_played, bool):
            raise ValueError("days_since_played must be numeric")
        if self.days_since_played is not None and self.days_since_played < 0:
            raise ValueError("days_since_played cannot be negative")

    @property
    def recency_weight(self) -> float:
        if self.days_since_played is None:
            return 0.5
        return math.exp(-self.days_since_played / 90.0)

    @property
    def sample_weight(self) -> float:
        return self.opportunities / (self.opportunities + 5.0)

    def adjusted(self, field: str) -> float:
        value = getattr(self, field)
        if value is None:
            return 0.5
        reliability = self.sample_weight * self.recency_weight
        return 0.5 + (value - 0.5) * reliability

    def to_dict(self) -> Dict[str, Any]:
        return {
            "team": self.team,
            "official_map": self.official_map,
            "meta_window_id": self.meta_window_id,
            "preference": self.preference,
            "avoidance": self.avoidance,
            "strength": self.strength,
            "weakness": self.weakness,
            "attack_strength": self.attack_strength,
            "defense_strength": self.defense_strength,
            "opportunities": self.opportunities,
            "days_since_played": self.days_since_played,
            "recency_weight": self.recency_weight,
            "sample_weight": self.sample_weight,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TeamMapProfile":
        return cls(
            team=value["team"],
            official_map=value["official_map"],
            meta_window_id=value["meta_window_id"],
            preference=_optional_float(value.get("preference")),
            avoidance=_optional_float(value.get("avoidance")),
            strength=_optional_float(value.get("strength")),
            weakness=_optional_float(value.get("weakness")),
            attack_strength=_optional_float(value.get("attack_strength")),
            defense_strength=_optional_float(value.get("defense_strength")),
            opportunities=_opportunity_count(value.get("opportunities", 0)),
            days_since_played=_optional_float(value.get("days_since_played")),
        )


@dataclass(frozen=True)
class Provenance:
    provider: str
    upstream_lineage: str
    source_url: str
    retrieved_at: str
    provider_object_id: str
    schema_version: str
    raw_value: Any

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "upstream_lineage": self.upstream_lineage,
            "source_url": self.source_url,
            "retrieved_at": self.retrieved_at,
            "provider_object_id": self.provider_object_id,
            "schema_version": self.schema_version,
            "raw_value": self.raw_value,
        }


@dataclass(frozen=True)
class CompetitiveFact:
    entity_type: str
    entity_key: str
    field: str
    value: Any
    provenance: Provenance

    @property
    def key(self) -> Tuple[str, str, str]:
        return self.entity_type, self.entity_key, self.field

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_type": self.entity_type,
            "entity_key": self.entity_key,
            "field": self.field,
            "value": self.value,
            "provenance": self.provenance.to_dict(),
        }


@dataclass(frozen=True)
class NormalizedSnapshot:
    provider: str
    facts: Tuple[CompetitiveFact, ...]

    @property
    def entity_types(self) -> frozenset[str]:
        return frozenset(fact.entity_type for fact in self.facts)

    def to_dict(self) -> Dict[str, Any]:
        return {"provider": self.provider, "facts": [fact.to_dict() for fact in self.facts]}


@dataclass(frozen=True)
class CompetitiveConflict:
    entity_type: str
    entity_key: str
    field: str
    facts: Tuple[CompetitiveFact, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity_type": self.entity_type,
            "entity_key": self.entity_key,
            "field": self.field,
            "facts": [fact.to_dict() for fact in self.facts],
        }


@dataclass(frozen=True)
class CompetitiveContext:
    facts: Tuple[CompetitiveFact, ...]
    conflicts: Tuple[CompetitiveConflict, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "facts": [fact.to_dict() for fact in self.facts],
            "conflicts": [conflict.to_dict() for conflict in self.conflicts],
        }


def normalize_snapshot(payload: Mapping[str, Any]) -> NormalizedSnapshot:
    capture = _mapping(payload, "capture")
    provider = str(_required(capture, "provider")).lower()
    adapter = _ADAPTERS.get(provider)
    if adapter is None:
        raise CompetitiveSnapshotError(f"unsupported competitive provider: {provider}")
    return NormalizedSnapshot(provider, tuple(adapter(payload, capture)))


def reconcile_snapshots(snapshots: Iterable[NormalizedSnapshot]) -> CompetitiveContext:
    facts = tuple(fact for snapshot in snapshots for fact in snapshot.facts)
    grouped: Dict[Tuple[str, str, str], list[CompetitiveFact]] = {}
    for fact in facts:
        grouped.setdefault(fact.key, []).append(fact)

    conflicts = []
    for key, candidates in sorted(grouped.items()):
        values = {_canonical(fact.value) for fact in candidates}
        if len(values) > 1:
            conflicts.append(CompetitiveConflict(*key, tuple(candidates)))
    return CompetitiveContext(facts=facts, conflicts=tuple(conflicts))


def derive_team_map_profiles(
    facts: Iterable[CompetitiveFact], *, meta_window_id: str
) -> Tuple[TeamMapProfile, ...]:
    """Derive veto inputs from recorded map scores and complete veto sequences."""

    if not isinstance(meta_window_id, str) or not meta_window_id.strip():
        raise CompetitiveSnapshotError("profile derivation requires one Meta Window")
    index: Dict[Tuple[str, str, str], Any] = {}
    for fact in facts:
        if not isinstance(fact, CompetitiveFact):
            raise CompetitiveSnapshotError("profiles require normalized competitive facts")
        previous = index.get(fact.key)
        if previous is not None and _canonical(previous) != _canonical(fact.value):
            raise CompetitiveSnapshotError(f"conflicting competitive fact: {fact.key}")
        index[fact.key] = fact.value

    series_windows: Dict[str, Dict[str, str]] = {}
    for (entity, key, field), value in index.items():
        if entity == "series" and field in {
            "patch_window_id",
            "competition_phase_id",
        }:
            series_windows.setdefault(key, {})[field] = str(value)
    selected_series = {
        key
        for key, values in series_windows.items()
        if set(values) == {"patch_window_id", "competition_phase_id"}
        and meta_window_id.split("@", 1)[0]
        == f"{values['patch_window_id']}&{values['competition_phase_id']}"
    }
    series_teams = {
        key: tuple(value)
        for (entity, key, field), value in index.items()
        if entity == "series" and field == "teams" and key in selected_series
    }
    games: Dict[str, Dict[str, Any]] = {}
    vetoes: Dict[str, list[Mapping[str, Any]]] = {}
    for (entity, key, field), value in index.items():
        if entity == "map_game":
            if key.rsplit(":", 1)[0] in selected_series:
                games.setdefault(key, {})[field] = value
        elif entity == "veto" and field == "action" and isinstance(value, Mapping):
            series_key = key.rsplit(":", 1)[0]
            if series_key in selected_series:
                vetoes.setdefault(series_key, []).append(value)

    opportunities: Dict[Tuple[str, str], set[str]] = {}
    picks: Dict[Tuple[str, str], set[str]] = {}
    bans: Dict[Tuple[str, str], set[str]] = {}
    plays: Dict[Tuple[str, str], list[bool]] = {}
    series_keys = set(series_teams)
    series_keys.update(key.rsplit(":", 1)[0] for key in games)
    series_keys.update(vetoes)
    for series_key in series_keys:
        teams = series_teams.get(series_key, ())
        if len(teams) != 2:
            continue
        series_games = {
            key: value
            for key, value in games.items()
            if key.rsplit(":", 1)[0] == series_key
        }
        maps = {
            str(value["official_map"])
            for value in series_games.values()
            if value.get("official_map")
        }
        maps.update(
            str(value["map"])
            for value in vetoes.get(series_key, ())
            if value.get("map")
        )
        for team in teams:
            for official_map in maps:
                opportunities.setdefault((str(team), official_map), set()).add(series_key)

        for value in vetoes.get(series_key, ()):
            actor, action, official_map = value.get("team"), value.get("action"), value.get("map")
            if actor not in teams or action not in {"pick", "ban"} or not official_map:
                continue
            target = picks if action == "pick" else bans
            target.setdefault((str(actor), str(official_map)), set()).add(series_key)

        for value in series_games.values():
            official_map = value.get("official_map")
            if not official_map:
                continue
            picker = value.get("picked_by")
            if picker in teams:
                picks.setdefault((str(picker), str(official_map)), set()).add(series_key)
            scores = {
                field.removeprefix("score."): score
                for field, score in value.items()
                if field.startswith("score.")
            }
            if set(scores) != set(teams) or scores[teams[0]] == scores[teams[1]]:
                continue
            winner = max(teams, key=lambda team: scores[team])
            for team in teams:
                plays.setdefault((str(team), str(official_map)), []).append(team == winner)

    profiles = []
    for key, series in opportunities.items():
        team, official_map = key
        played = plays.get(key, [])
        count = len(series)
        wins = sum(played)
        profiles.append(
            TeamMapProfile(
                team,
                official_map,
                meta_window_id,
                preference=len(picks.get(key, ())) / count,
                avoidance=len(bans.get(key, ())) / count,
                strength=wins / len(played) if played else None,
                weakness=(len(played) - wins) / len(played) if played else None,
                opportunities=count,
            )
        )
    return tuple(sorted(profiles, key=lambda row: (row.team, row.official_map)))


def _normalize_vlr(
    payload: Mapping[str, Any], capture: Mapping[str, Any]
) -> Iterable[CompetitiveFact]:
    match = _mapping(payload, "match")
    series_key = str(_required(match, "series_key"))
    series_id = str(_required(match, "id"))
    yield _fact(
        capture,
        "series",
        series_key,
        f"provider_id.{capture['provider']}",
        series_id,
        series_id,
    )
    yield _fact(capture, "series", series_key, "best_of", match["best_of"], series_id)
    yield _fact(
        capture,
        "series",
        series_key,
        "teams",
        [str(team["team_key"]) for team in _sequence(match, "teams")],
        series_id,
    )

    event = _mapping(match, "event")
    yield _fact(capture, "series", series_key, "event", event["name"], series_id)
    yield _fact(capture, "series", series_key, "patch_window_id", event["patch"]["id"], series_id)
    yield _fact(capture, "series", series_key, "competition_phase_id", event["phase"]["id"], series_id)
    yield from _window_facts(capture, "patch_window", event["patch"], series_id)
    yield from _window_facts(capture, "competition_phase", event["phase"], series_id)

    for team in _sequence(match, "teams"):
        team_key = str(_required(team, "team_key"))
        provider_id = str(_required(team, "id"))
        yield _fact(capture, "team", team_key, "name", team["name"], provider_id)
        aliases = team.get("aliases", [])
        if not isinstance(aliases, list) or not all(
            isinstance(alias, str) and alias.strip() for alias in aliases
        ):
            raise CompetitiveSnapshotError("team aliases must be non-empty strings")
        if aliases:
            yield _fact(
                capture,
                "team",
                team_key,
                "aliases",
                aliases,
                provider_id,
            )
        yield _fact(
            capture,
            "team",
            team_key,
            f"provider_id.{capture['provider']}",
            provider_id,
            provider_id,
        )
        yield _fact(
            capture,
            "roster",
            f"{team_key}:{event['phase']['id']}",
            "players",
            [player["handle"] for player in team["players"]],
            provider_id,
            raw=team["players"],
        )

    for game in _sequence(match, "maps"):
        game_key = f"{series_key}:{game['ordinal']}"
        game_id = str(game.get("id") or series_id)
        if game.get("id") is not None:
            yield _fact(
                capture,
                "map_game",
                game_key,
                f"provider_id.{capture['provider']}",
                game_id,
                game_id,
            )
        yield _fact(capture, "map_game", game_key, "official_map", game["map"], game_id)
        for field in ("picked_by", "duration", "halves"):
            if game.get(field) is not None:
                yield _fact(
                    capture,
                    "map_game",
                    game_key,
                    field,
                    game[field],
                    game_id,
                )
        for team_key, score in game["score"].items():
            yield _fact(capture, "map_game", game_key, f"score.{team_key}", score, game_id)
        for team_key, composition in game["compositions"].items():
            yield _fact(
                capture,
                "composition",
                f"{game_key}:{team_key}",
                "agents",
                composition,
                game_id,
            )

    for veto in _sequence(match, "vetoes"):
        yield _fact(
            capture,
            "veto",
            f"{series_key}:{veto['order']}",
            "action",
            {"team": veto["team"], "action": veto["action"], "map": veto["map"]},
            series_id,
            raw=veto,
        )


def _normalize_rib(
    payload: Mapping[str, Any], capture: Mapping[str, Any]
) -> Iterable[CompetitiveFact]:
    series = _mapping(payload, "series")
    series_key = str(_required(series, "key"))
    series_id = str(_required(series, "uid"))
    yield _fact(
        capture,
        "series",
        series_key,
        f"provider_id.{capture['provider']}",
        series_id,
        series_id,
    )
    try:
        best_of = int(str(series["format"]).removeprefix("BO"))
    except ValueError as error:
        raise CompetitiveSnapshotError("rib series format must be BO followed by a number") from error
    yield _fact(capture, "series", series_key, "best_of", best_of, series_id, raw=series["format"])
    yield _fact(
        capture,
        "series",
        series_key,
        "teams",
        list(series["rosters"]),
        series_id,
    )
    yield _fact(capture, "series", series_key, "event", series["event_name"], series_id)
    yield _fact(capture, "series", series_key, "patch_window_id", series["patch_context"]["id"], series_id)
    yield _fact(capture, "series", series_key, "competition_phase_id", series["phase"]["id"], series_id)
    yield from _window_facts(capture, "patch_window", series["patch_context"], series_id)
    yield from _window_facts(capture, "competition_phase", series["phase"], series_id)

    for team_key, team in series["rosters"].items():
        provider_id = str(_required(team, "team_uid"))
        yield _fact(capture, "team", team_key, "name", team["display_name"], provider_id)
        yield _fact(
            capture,
            "team",
            team_key,
            f"provider_id.{capture['provider']}",
            provider_id,
            provider_id,
        )
        yield _fact(
            capture,
            "roster",
            f"{team_key}:{series['phase']['id']}",
            "players",
            list(team["members"]),
            provider_id,
        )

    for game in _sequence(series, "games"):
        game_key = f"{series_key}:{game['number']}"
        yield _fact(capture, "map_game", game_key, "official_map", game["map_name"], series_id)
        for team_key, score in game["score_by_team"].items():
            yield _fact(capture, "map_game", game_key, f"score.{team_key}", score, series_id)
        for team_key, composition in game["agents_by_team"].items():
            yield _fact(
                capture,
                "composition",
                f"{game_key}:{team_key}",
                "agents",
                composition,
                series_id,
            )

    for veto in _sequence(series, "veto"):
        yield _fact(
            capture,
            "veto",
            f"{series_key}:{veto['sequence']}",
            "action",
            {"team": veto["by"], "action": veto["type"], "map": veto["map_name"]},
            series_id,
            raw=veto,
        )


def _window_facts(
    capture: Mapping[str, Any], entity_type: str, window: Mapping[str, Any], object_id: str
) -> Iterable[CompetitiveFact]:
    key = str(_required(window, "id"))
    for field in ("name", "start", "end"):
        yield _fact(capture, entity_type, key, field, _required(window, field), object_id)


def _fact(
    capture: Mapping[str, Any],
    entity_type: str,
    entity_key: str,
    field: str,
    value: Any,
    object_id: str,
    *,
    raw: Any = None,
) -> CompetitiveFact:
    return CompetitiveFact(
        entity_type=entity_type,
        entity_key=entity_key,
        field=field,
        value=value,
        provenance=Provenance(
            provider=str(capture["provider"]).lower(),
            upstream_lineage=str(_required(capture, "upstream_lineage")),
            source_url=str(_required(capture, "source_url")),
            retrieved_at=str(_required(capture, "retrieved_at")),
            provider_object_id=object_id,
            schema_version=str(_required(capture, "schema_version")),
            raw_value=value if raw is None else raw,
        ),
    )


def _mapping(payload: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = _required(payload, key)
    if not isinstance(value, Mapping):
        raise CompetitiveSnapshotError(f"{key} must be an object")
    return value


def _sequence(payload: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    value = _required(payload, key)
    if not isinstance(value, list) or not all(isinstance(item, Mapping) for item in value):
        raise CompetitiveSnapshotError(f"{key} must be a list of objects")
    return value


def _required(payload: Mapping[str, Any], key: str) -> Any:
    if key not in payload or payload[key] is None:
        raise CompetitiveSnapshotError(f"missing required field: {key}")
    return payload[key]


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _optional_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        raise ValueError("profile values must be numeric")
    return None if value is None else float(value)


def _opportunity_count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("opportunities must be an integer")
    return value


_ADAPTERS: Dict[str, Callable[[Mapping[str, Any], Mapping[str, Any]], Iterable[CompetitiveFact]]] = {
    "vlr": _normalize_vlr,
    # The app saves an official match in the same form.
    "grid": _normalize_vlr,
    "rib": _normalize_rib,
}
