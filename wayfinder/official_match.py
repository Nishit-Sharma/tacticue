"""Find the official map that a recording shows, and compare what the app read with it.

A map is found by its whole run of scores. The scores the recording shows must fit exactly one official map
of the two teams. When none or several fit, or the other team is not known, a person decides.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import cached_property, lru_cache
from itertools import accumulate
from typing import Any, Iterable, Mapping, Sequence

from .extraction.hud import HUDSignal
from .official_data import OfficialData
from .scoreboard_rounds import is_final_score


Score = tuple[int, int]
SOURCE = "GRID"
# Two maps with the same first scores become rarer with every round. With one score wrong, more rounds are needed for
# the same certainty.
MIN_SCORES = 16
MIN_SCORES_WITH_ONE_WRONG = 19
MIN_READS = 2
MIN_AGREEMENT = 0.8
TAG_MATCH = 0.8
# So many players of each team must be named in the killfeed to know both teams from it.
MIN_PLAYERS_NAMED = 2
CLOSEST = 5
WORTH_SHOWING = 4
_NUMBERED = re.compile(r"\s*\(\d+\)$")
_TOKEN = re.compile(r"[\W_]+")
_SIDES = {"attacker": "attack", "defender": "defense"}
_AGENTS = {"kay/o": "Kayo"}


@dataclass(frozen=True)
class ShownMap:
    """What the scoreboard and the killfeed of one map show, without knowing the teams."""

    # The score as (left, right), by the number of finished rounds.
    scores: Mapping[int, Score]
    tags: tuple[str | None, str | None] = (None, None)
    names: tuple[str, ...] = ()

    @property
    def finished(self) -> bool:
        return is_final_score(self.scores[max(self.scores)])


@dataclass(frozen=True)
class OfficialRound:
    winner: int
    # The side of each team, attack or defense.
    sides: tuple[str | None, str | None]
    kills: Mapping[str, int]
    deaths: Mapping[str, int]


@dataclass(frozen=True, eq=False)
class OfficialMap:
    series_id: str
    ordinal: int
    official_map: str
    date: str
    event: str
    teams: tuple[str, str]
    tags: tuple[str, str]
    # Player and agent, by team.
    players: tuple[Mapping[str, str], Mapping[str, str]]
    rounds: tuple[OfficialRound, ...]

    @cached_property
    def scores(self) -> tuple[Score, ...]:
        """The score after every number of finished rounds."""

        won = accumulate((row.winner for row in self.rounds), initial=0)
        return tuple((finished - second, second) for finished, second in enumerate(won))

    def to_dict(self) -> dict[str, Any]:
        """What a person needs to recognize this map."""

        return {"series_id": self.series_id, "ordinal": self.ordinal, "official_map": self.official_map,
                "date": self.date[:10], "event": self.event, "teams": list(self.teams),
                "score": list(self.scores[-1])}


@dataclass(frozen=True)
class Match:
    official: OfficialMap
    # Which official team is on the left of the scoreboard, or None when the picture does not prove it.
    left: int | None
    chosen_by: str = "app"


@dataclass(frozen=True)
class NoMatch:
    reason: str
    closest: tuple[OfficialMap, ...] = ()


def shown_map(readings: Iterable[HUDSignal], names: Iterable[str] = ()) -> ShownMap:
    seen: dict[int, Counter[Score]] = defaultdict(Counter)
    tags: tuple[Counter[str], Counter[str]] = Counter(), Counter()
    for row in readings:
        if not row.overlay_present:
            continue
        for found, tag in zip(tags, (row.left_team_name, row.right_team_name)):
            if tag:
                found[tag] += 1
        if row.score is None:
            continue
        finished = sum(row.score)
        if row.round_number is None or row.round_number - finished in {0, 1}:
            seen[finished][row.score] += 1
    scores = {0: (0, 0)}
    for finished, counts in seen.items():
        score, count = counts.most_common(1)[0]
        if count >= MIN_READS and count >= MIN_AGREEMENT * counts.total():
            scores[finished] = score
    return ShownMap(
        dict(sorted(scores.items())),
        tuple(found.most_common(1)[0][0] if found else None for found in tags), tuple(names),
    )


def official_maps(series: Mapping[str, Any], state: Mapping[str, Any] | None) -> tuple[OfficialMap, ...]:
    """The finished maps of a series whose rounds are complete and add up to the final score."""

    found = []
    for game in (state or {}).get("games") or ():
        teams = game["teams"]
        rounds = sorted((row for row in game["segments"] if row["type"] == "round"), key=lambda row: row["sequenceNumber"])
        if len(teams) != 2 or not rounds or not game["finished"]:
            continue
        ids = [team["id"] for team in teams]
        rows = []
        for number, row in enumerate(rounds, 1):
            by_id = {team["id"]: team for team in row["teams"]}
            won = [by_id[team]["won"] for team in ids] if set(by_id) == set(ids) else []
            if row["sequenceNumber"] != number or sorted(won) != [False, True]:
                break
            players = [player for team in ids for player in by_id[team]["players"]]
            rows.append(OfficialRound(
                won.index(True), tuple(_SIDES.get(by_id[team]["side"]) for team in ids),
                {player["name"]: player["kills"] for player in players if player["kills"]},
                {player["name"]: player["deaths"] for player in players if player["deaths"]},
            ))
        planned = {row["baseInfo"]["id"]: row["baseInfo"] for row in series["teams"]}
        result = OfficialMap(
            str(series["id"]), game["sequenceNumber"], game["map"]["name"].title(),
            series["startTimeScheduled"], series["tournament"]["name"],
            tuple(_NUMBERED.sub("", (planned.get(team["id"]) or team)["name"]).strip() for team in teams),
            tuple((planned.get(team["id"]) or {}).get("nameShortened") or "" for team in teams),
            tuple({player["name"]: _agent(player.get("character")) for player in team["players"]} for team in teams),
            tuple(rows),
        )
        if len(rows) == len(rounds) and result.scores[-1] == (teams[0]["score"], teams[1]["score"]):
            found.append(result)
    return tuple(found)


def find_match(data: OfficialData, shown: ShownMap, team_names: Sequence[str]) -> Match | NoMatch:
    """Find the one official map of this team that fits what the recording shows."""

    team_ids = _team_ids(data, team_names)
    if not team_ids:
        return NoMatch(f"GRID has no team named {team_names[0]}")
    series = data.series_of(team_ids)
    likely = [row for row in series if _tags_fit(shown.tags, _series_teams(row))]
    # Without a readable tag of the other team, every match of this team has to be looked at.
    rest = [row for row in series if row not in likely]
    result: Match | NoMatch = NoMatch(f"No official match of {team_names[0]} fits")
    for rows in (likely, rest):
        if rows:
            maps = [row for one in rows for row in official_maps(one, data.rounds(one["id"]))]
            result = choose(shown, maps)
            if isinstance(result, Match) or result.closest:
                return result
    return result


def choose(shown: ShownMap, maps: Sequence[OfficialMap]) -> Match | NoMatch:
    """The only map that fits, or why there is none and the closest ones."""

    ranked = sorted(((fit(shown, row, left), row, left) for row in maps for left in _places(shown.tags, row)),
                    key=lambda value: (value[0], value[1].series_id, value[1].ordinal))
    closest = tuple(dict.fromkeys(row for wrong, row, _left in ranked if wrong <= WORTH_SHOWING))[:CLOSEST]
    read = len(shown.scores) - 1
    if read < MIN_SCORES:
        return NoMatch(f"The app read the score after {read} rounds. It needs {MIN_SCORES} to be sure which official map "
                       "this is", closest)
    fitting = [(row, left) for wrong, row, left in ranked if wrong <= (read >= MIN_SCORES_WITH_ONE_WRONG)]
    if not fitting:
        return NoMatch("No official map fits the scores in this recording", closest)
    if len(fitting) > 1:
        return NoMatch("Several official maps fit the scores in this recording", closest)
    row, left = fitting[0]
    if not _teams_known(shown, row):
        return NoMatch("The scores fit one official map, but the app could not read enough names to be sure of both teams",
                       closest)
    return Match(row, left)


def fit(shown: ShownMap, official: OfficialMap, left: int) -> int:
    """How many of the shown scores are wrong for this map."""

    played = len(official.rounds)
    if shown.finished and max(shown.scores) != played:
        return len(shown.scores)
    return sum(finished > played or score[0] != official.scores[finished][left] for finished, score in shown.scores.items())


def _teams_known(shown: ShownMap, official: OfficialMap) -> bool:
    if _tags_fit(shown.tags, tuple(zip(official.teams, official.tags))):
        return True
    named = players_named(shown.names, official)
    return all(len(named.intersection(team)) >= MIN_PLAYERS_NAMED for team in official.players)


def players_named(texts: Iterable[str], official: OfficialMap) -> set[str]:
    """The players of this map whose names are among the texts read in the killfeed."""

    words = {_plain(word) for text in texts for word in (text, *text.split())}
    players = {player for team in official.players for player in team}
    return {player for player in players if any(_similar(_plain(player), word) for word in words)}


def _places(tags: tuple[str | None, str | None], official: OfficialMap) -> tuple[int, ...]:
    """The official teams that can be on the left of the scoreboard."""

    names = tuple(zip(official.teams, official.tags))
    straight, crossed = (sum(_named(tag, names[team]) for tag, team in zip(tags, order)) for order in ((0, 1), (1, 0)))
    return (0, 1) if straight == crossed else (0,) if straight > crossed else (1,)


def _tags_fit(tags: tuple[str | None, str | None], teams: Sequence[tuple[str, str]]) -> bool:
    return len(teams) == 2 and any(all(_named(tag, teams[team]) for tag, team in zip(tags, order))
                                   for order in ((0, 1), (1, 0)))


def _series_teams(series: Mapping[str, Any]) -> list[tuple[str, str]]:
    return [(_NUMBERED.sub("", row["baseInfo"]["name"]), row["baseInfo"].get("nameShortened") or "") for row in series["teams"]]


def _named(tag: str | None, names: Iterable[str]) -> bool:
    return bool(tag) and any(_similar(_plain(name), _plain(tag)) for name in names)


@lru_cache(maxsize=65_536)
def _similar(name: str, read: str) -> bool:
    return bool(name and read) and (
        name == read or min(len(name), len(read)) > 3 and SequenceMatcher(None, name, read).ratio() >= TAG_MATCH)


def _plain(text: str) -> str:
    return _TOKEN.sub("", text.casefold())


def _agent(character: Mapping[str, str] | None) -> str:
    name = (character or {}).get("name") or "Unknown"
    return _AGENTS.get(name.casefold(), name.title())


def _team_ids(data: OfficialData, names: Iterable[str]) -> list[str]:
    ids = []
    for name in dict.fromkeys(names):
        ids.extend(row["id"] for row in data.teams(name)
                   if _plain(name) in {_plain(_NUMBERED.sub("", row["name"])), _plain(row.get("nameShortened") or "")})
    return list(dict.fromkeys(ids))
