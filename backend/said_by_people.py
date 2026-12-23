"""What people said about an official map, in whichever recording of it they said it.

It holds for that map in every recording, also when the recording itself cannot be shown now. Both parts of a report ask
here for the map's name and opponent, and give the winners and sides to one_per_round with what each recording shows.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import replace
from typing import Any, Iterable, Mapping, NamedTuple

from sqlalchemy import select

from backend import machine_read
from wayfinder.corrections import effective_replacement
from wayfinder.domain import GroundTruthCorrection, MapGame
from wayfinder.recorded_context import RecordedContext
from wayfinder.round_corrections import READING_CORRECTION, changes_for, corrected
from wayfinder.round_facts import PERSON, SIDES, RoundFact, round_facts

logger = logging.getLogger(__name__)
UNKNOWN = "Unknown"
_NOT_SAID = "nobody said it"


class SaidByPeople(NamedTuple):
    # The name and the opponent that people gave the map of each Map Game. Nothing for one that nobody corrected.
    maps: Mapping[int, Mapping[str, str]]
    # Winners and sides, one fact for every round of every recording where a person said something.
    rounds: list[RoundFact]
    # Where they contradict each other about a map.
    notes: list[str]


def fact(key: Any, game_id: int, official_map: str, number: int, won: bool | None, side: str | None, by_person: Iterable[str] = ()) -> RoundFact:
    """Winner and side of one round, for one_per_round. It has no kills, because those are never mixed."""

    side = side if side in SIDES else None
    unknown = {"first_kill": _NOT_SAID, **({"winner": _NOT_SAID} if won is None else {}), **({"side": _NOT_SAID} if side is None else {})}
    return RoundFact(key="", map_game_id=str(game_id), map_key=key, official_map=official_map, number=number, won=won, side=side,
                     live_start_ms=None, end_ms=None, kills=(), kills_known_until_ms=0, unknown=unknown, by_person=frozenset(by_person),
                     side_from=PERSON if side and "side" in by_person else None)


def said_by_people(session: Any, context: RecordedContext, games: Iterable[MapGame], analyses: Mapping[int, Mapping[str, Any] | None],
                   names: Mapping[int, str], target_team: str) -> SaidByPeople:
    """games are those of every recording that nobody left out. analyses and names are by the id of their source."""

    same: dict[Any, list[MapGame]] = defaultdict(list)
    for game in games:
        same[machine_read._map_key(game) or game.id].append(game)
    found = SaidByPeople({}, [], [])
    team = lambda name: context.report_team(name).casefold()
    for key, shown in same.items():
        about: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
        for game in shown:
            source_id = game.series.segment.source_id
            try:
                rows = list(session.scalars(select(GroundTruthCorrection).where(GroundTruthCorrection.map_game_id == game.id)
                                            .order_by(GroundTruthCorrection.id)))
                own = [row for row in rows if row.correction_kind != READING_CORRECTION]
                values = effective_replacement(own, target_type="map_games", target_id=game.id)
                for name in values.keys() & {"official_map", "opponent"}:
                    newest = max(row.id for row in own if row.target_type == "map_games" and name in row.replacement_json)
                    about[name].append((newest, values[name], names[source_id]))
                for round_ in game.rounds if own else ():
                    values = effective_replacement(own, target_type="rounds", target_id=round_.id)
                    if said := {name for name in ("winner", "side") if values.get(name)}:
                        found.rounds.append(fact(
                            key, game.id, game.official_map, values.get("number", round_.number),
                            team(values["winner"]) == team(target_team) if "winner" in said else None, values.get("side"), said))
                if len(own) < len(rows):
                    found.rounds.extend(_about_readings(session, context, game, key, analyses.get(source_id), target_team))
            except (KeyError, TypeError, ValueError) as error:
                logger.warning("what people said about Map Game %s cannot be read: %s", game.id, error)
        chosen = {}
        for name, rows in about.items():
            _newest, value, _recording = max(rows)
            if len({team(row[1]) if name == "opponent" else row[1].casefold() for row in rows}) > 1:
                each = " and ".join(f"{text} in {recording}" for _id, text, recording in sorted(rows))
                if name == "opponent":
                    found.notes.append(f"{shown[0].official_map}: people corrected the opponent to {each}, so it is unknown.")
                    value = UNKNOWN
                else:
                    found.notes.append(f"{value}: people named this map {each}. The newest name counts.")
            chosen[name] = value
        found.maps.update((game.id, chosen) for game in shown if chosen)
    # Under the name that the map has now, because the rounds of a half are looked for by it.
    names_now = {str(game_id): values["official_map"] for game_id, values in found.maps.items() if "official_map" in values}
    return found._replace(rounds=[replace(row, official_map=names_now.get(row.map_game_id, row.official_map)) for row in found.rounds])


def _about_readings(session: Any, context: RecordedContext, game: MapGame, key: Any, analysis: Mapping[str, Any] | None,
                    target_team: str) -> list[RoundFact]:
    """The same from the rounds that the app read. Without its result, nothing says which round a correction is about."""

    rows = machine_read._rounds_by_game(analysis or {}).get(game.id)
    if not rows or not isinstance(analysis.get("machine_read_rounds"), list):
        return []
    teams = machine_read._teams(session, context, game, target_team)
    keys = {"target_key": teams["key"], "opponent_key": teams["opponent_key"]}
    laid = corrected(rows, changes_for(session, game.id), **keys)
    return [fact(key, game.id, game.official_map, row.number, row.won if "winner" in said else None,
                 row.side if "side" in said else None, said)
            for row in round_facts(laid.rows, said=(), record=None, **keys) if (said := row.by_person & {"winner", "side"})]
