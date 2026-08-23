from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Mapping, Tuple


class CompetitiveSnapshotError(ValueError):
    """Raised when a recorded provider snapshot does not satisfy its contract."""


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
    yield from _window_facts(capture, "patch_window", event["patch"], series_id)
    yield from _window_facts(capture, "competition_phase", event["phase"], series_id)

    for team in _sequence(match, "teams"):
        team_key = str(_required(team, "team_key"))
        provider_id = str(_required(team, "id"))
        yield _fact(capture, "team", team_key, "name", team["name"], provider_id)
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
        yield _fact(capture, "map_game", game_key, "official_map", game["map"], series_id)
        for team_key, score in game["score"].items():
            yield _fact(capture, "map_game", game_key, f"score.{team_key}", score, series_id)
        for team_key, composition in game["compositions"].items():
            yield _fact(
                capture,
                "composition",
                f"{game_key}:{team_key}",
                "agents",
                composition,
                series_id,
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


_ADAPTERS: Dict[str, Callable[[Mapping[str, Any], Mapping[str, Any]], Iterable[CompetitiveFact]]] = {
    "vlr": _normalize_vlr,
    "rib": _normalize_rib,
}
