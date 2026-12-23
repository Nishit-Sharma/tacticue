"""Find the official map that a recording shows, and compare what the app read with it.

A map is found by its whole run of scores. The scores the recording shows must fit exactly one official map
of the two teams. When none or several fit, or the other team is not known, a person decides.

A recording can show several maps. Each one is matched on its own, and then they are looked at together: the other
maps of the same series can settle which of several fitting maps it is, or show that a match is doubtful.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from functools import cached_property, lru_cache
from itertools import accumulate, count, takewhile
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .extraction import killfeed
from .extraction.contract import ContractError, Frame
from .extraction.decode import DecodePlan, visit_selective
from .extraction.hud import HUDSignal
from .extraction.layouts import LayoutProfile
from .indexer import SourceBinding
from .meta import MetaWindow
from .official_data import OfficialData, OfficialDataUnavailable, readable_map
from .recorded_context import ONE_MAP, SEVERAL_MAPS, RecordedContext
from .scoreboard_maps import find_maps, is_final_score, only_this_map


Score = tuple[int, int]
PROVIDER = "grid"
SOURCE_URL = "https://grid.gg/riot-open-access/"
# Two maps with the same first scores become rarer with every round. With one score wrong, more rounds are needed for
# the same certainty.
MIN_SCORES = 16
MIN_SCORES_WITH_ONE_WRONG = 19
MIN_READS = 2
MIN_AGREEMENT = 0.8
TAG_MATCH = 0.8
# So many players of each team must be named in the killfeed to know both teams from it.
MIN_PLAYERS_NAMED = 2
# A kill stays in the killfeed for about five seconds, so frames over the whole map show every player often.
NAME_FRAMES = 60
CLOSEST = 5
# So much of the recording around a map still belongs to it, for the start before its first readable score and the last kills.
EDGE_MS = 15_000
WORTH_SHOWING = 4
_NUMBERED = re.compile(r"\s*\(\d+\)$")
_TOKEN = re.compile(r"[\W_]+")
_SIDES = {"attacker": "attack", "defender": "defense"}
_AGENTS = {"kay/o": "Kayo"}
TRY_LATER = "Try again in an hour or later, when the app asks GRID again"
# With one of these gaps, the app did not see all the play of a Round. A kill it lacks there was not read.
_HIDDEN_PLAY = {"live_start_not_shown", "live_play_not_shown", "round_end_not_shown", "view_interrupted"}
# These events are one competition phase. A league stage has a regular season and playoffs, which are two.
_ONE_PHASE = re.compile(r"masters|champions", re.IGNORECASE)


@dataclass(frozen=True)
class ShownMap:
    """What the scoreboard and the killfeed of one map show, without knowing the teams."""

    # The score as (left, right), by the number of finished rounds.
    scores: Mapping[int, Score]
    tags: tuple[str | None, str | None] = (None, None)
    names: tuple[str, ...] = ()
    # The moments that show the scoreboard of this map.
    seen_ms: tuple[int, ...] = ()
    # The part of the recording that belongs to this map, when it has several.
    start_ms: int = 0
    end_ms: int = 0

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
    team_ids: tuple[str, str]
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
    # The maps that fit best, this one included, for a person who knows better.
    closest: tuple[OfficialMap, ...] = ()


@dataclass(frozen=True)
class NoMatch:
    reason: str
    closest: tuple[OfficialMap, ...] = ()
    # The names in the killfeed can settle this.
    needs_names: bool = False
    # The maps that fit equally well, each with the official team on the left of the scoreboard.
    fitting: tuple[tuple[OfficialMap, int], ...] = ()


@dataclass(frozen=True)
class SavedMatch:
    """The match that a map of the recording got in an earlier run."""

    series_id: str
    ordinal: int
    chosen_by: str


Found = Match | NoMatch | SavedMatch


def shown_maps(readings: Sequence[HUDSignal]) -> tuple[ShownMap, ...]:
    """What the readings say about every map of a recording, without recaps of other maps and replays.

    Never empty. Without one clear map, all readings count together."""

    found = find_maps(readings)
    if len(found.maps) < 2:
        return _shown(only_this_map(readings, found, found.maps[0]) if found.maps else readings),
    # Where two maps are close, the moment between them divides what belongs to each.
    between = [(before.end_ms + after.start_ms + 1) // 2 for before, after in zip(found.maps, found.maps[1:])]
    first, last = readings[0].timestamp_ms, readings[-1].timestamp_ms + 1
    return tuple(
        replace(_shown(only_this_map(readings, found, row)), start_ms=max(since, row.start_ms - EDGE_MS),
                end_ms=min(until, row.end_ms + EDGE_MS))
        for row, since, until in zip(found.maps, (first, *between), (*between, last)))


def _shown(readings: Iterable[HUDSignal]) -> ShownMap:
    readings = [row for row in readings if row.overlay_present]
    seen: dict[int, Counter[Score]] = defaultdict(Counter)
    tags: tuple[Counter[str], Counter[str]] = Counter(), Counter()
    for row in readings:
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
        tuple(found.most_common(1)[0][0] if found else None for found in tags),
        seen_ms=tuple(row.timestamp_ms for row in readings),
    )


def killfeed_texts(source: Path, *, source_sha256: str, layout: LayoutProfile,
                   times: Sequence[int], failed: list[int] | None = None) -> tuple[str, ...]:
    """Every text in the killfeed at some of these moments. Empty where macOS cannot read text.

    failed gets the moments at which text recognition failed."""

    times = times[:: max(1, len(times) // NAME_FRAMES)]
    texts: dict[str, None] = {}

    def read(frame: Frame) -> None:
        try:
            boxes = killfeed._apple_vision_ocr(killfeed.killfeed_pixels(frame, layout), ())
        except killfeed._UnreadableOCR:
            if failed is not None:
                failed.append(frame.timestamp_ms)
            return
        except ContractError:
            return
        texts.update(dict.fromkeys(box.text for box in boxes or ()))

    if times:
        visit_selective(source, DecodePlan.requested(timestamps_ms=times), read, source_id=source_sha256)
    return tuple(texts)


def official_maps(series: Mapping[str, Any], state: Mapping[str, Any] | None) -> tuple[OfficialMap, ...]:
    """The finished maps of a series whose rounds are complete and add up to the final score."""

    found = []
    for game in filter(readable_map, (state or {}).get("games") or ()):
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
            series["startTimeScheduled"], series["tournament"]["name"], tuple(str(team_id) for team_id in ids),
            tuple(_NUMBERED.sub("", (planned.get(team["id"]) or team)["name"]).strip() for team in teams),
            tuple((planned.get(team["id"]) or {}).get("nameShortened") or "" for team in teams),
            tuple({player["name"]: _agent(player.get("character")) for player in team["players"]} for team in teams),
            tuple(rows),
        )
        if len(rows) == len(rounds) and result.scores[-1] == (teams[0]["score"], teams[1]["score"]):
            found.append(result)
    return tuple(found)


def find_match(data: OfficialData, shown: ShownMap, team_names: Sequence[str],
               checked: Callable[[int, int], None] = lambda done, total: None,
               known: dict[str, tuple[OfficialMap, ...]] | None = None) -> Match | NoMatch:
    """Find the one official map of this team that fits what the recording shows.

    checked is told how many matches were looked at so far, and how many there are to look at. known holds the maps of
    the matches that were looked at for another map of the recording, so that none is asked for twice."""

    known = {} if known is None else known
    team_ids = _team_ids(data, team_names)
    if not team_ids:
        return NoMatch(f"GRID has no team named {team_names[0]}")
    series = data.series_of(team_ids)
    likely = [row for row in series if _tags_fit(shown.tags, _series_teams(row))]
    # Without a readable tag of the other team, every match of this team has to be looked at.
    rest = [row for row in series if row not in likely]
    result: Match | NoMatch = NoMatch(f"No official match of {team_names[0]} fits")
    done = 0
    for rows in (likely, rest):
        if rows:
            total, maps = done + len(rows), []
            for one in rows:
                checked(done, total)
                if one["id"] not in known:
                    known[one["id"]] = official_maps(one, data.rounds(one["id"]))
                maps.extend(known[one["id"]])
                done += 1
            checked(done, total)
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
    fitting = [(row, left) for wrong, row, left in ranked if wrong <= _wrong_allowed(shown)]
    if not fitting:
        return NoMatch("No official map fits the scores in this recording", closest)
    if len(fitting) > 1:
        return NoMatch("Several official maps fit the scores in this recording", closest, fitting=tuple(fitting))
    row, left = fitting[0]
    if not _teams_known(shown, row):
        return NoMatch("The scores fit one official map, but the app could not read enough names to be sure of both teams",
                       closest, needs_names=True)
    return Match(row, left, closest=tuple(dict.fromkeys(official for _wrong, official, _left in ranked))[:CLOSEST])


def _wrong_allowed(shown: ShownMap) -> int:
    # The score before the first round is known, not read.
    return int(len(shown.scores) - 1 >= MIN_SCORES_WITH_ONE_WRONG)


def fit(shown: ShownMap, official: OfficialMap, left: int) -> int:
    """How many of the shown scores are wrong for this map."""

    return _wrong_scores(shown, official.scores, left)


def _wrong_scores(shown: ShownMap, official: Sequence[Score], left: int) -> int:
    played = len(official) - 1
    if shown.finished and max(shown.scores) != played:
        return len(shown.scores)
    return sum(finished > played or score[0] != official[finished][left] for finished, score in shown.scores.items())


def shown_again(maps: Sequence[ShownMap], saved: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any] | None] | None:
    """The saved match of every map a recording shows, or None when the saved ones no longer agree with the recording."""

    result: list[Mapping[str, Any] | None] = [None] * len(maps)
    for row in saved:
        places = [place for place, shown in enumerate(maps) if same_part(shown, row["start_ms"], row["end_ms"])]
        if len(places) != 1 or result[places[0]] is not None or not _still_fits(maps[places[0]], row["record"]):
            return None
        result[places[0]] = row
    return result


def chosen_again(maps: Sequence[ShownMap], saved: Iterable[Mapping[str, Any]]
                 ) -> tuple[list[Mapping[str, Any] | None], list[Mapping[str, Any]]]:
    """What a person chose, when the other saved matches no longer agree with the recording.

    Gives the choice for every map whose part is still shown exactly once, and the choices that no map can keep."""

    chosen = [row for row in saved if row["record"]["chosen_by"] == "person"]
    places = [[place for place, shown in enumerate(maps) if same_part(shown, row["start_ms"], row["end_ms"])] for row in chosen]
    kept: list[Mapping[str, Any] | None] = [None] * len(maps)
    lost = []
    for row, found in zip(chosen, places):
        if len(found) == 1 and places.count(found) == 1:
            kept[found[0]] = row
        else:
            lost.append(row)
    return kept, lost


def same_part(shown: ShownMap, start_ms: int, end_ms: int) -> bool:
    """Whether this map and this part of the recording share more than half of the shorter one."""

    shared = min(shown.end_ms, end_ms) - max(shown.start_ms, start_ms)
    return 2 * shared > min(shown.end_ms - shown.start_ms, end_ms - start_ms)


def _still_fits(shown: ShownMap, record: Mapping[str, Any]) -> bool:
    # A person can choose a map that the app read wrong.
    return record["chosen_by"] == "person" or _wrong_scores(
        shown, _scores(record["rounds"]), record["left"]) <= _wrong_allowed(shown)


def _scores(rounds: Iterable[Mapping[str, Any]]) -> list[Score]:
    """The score of a saved match after every number of finished rounds."""

    scores = [(0, 0)]
    for row in rounds:
        scores.append((scores[-1][0] + (row["winner"] == 0), scores[-1][1] + (row["winner"] == 1)))
    return scores


def settle(maps: Sequence[ShownMap], found: Sequence[Found]) -> list[Found]:
    """Look at the maps of one recording together, in the order it shows them.

    Where several official maps fit, the one that follows the sure ones of the same series is taken. Matches that cannot
    all be right are left out: the same official map twice, or another order than the official one. A match that a person
    chose stays, and so does one from an earlier run beside a new one. Only a newer choice of a person takes its official
    map away from an older one."""

    # Only a match that stays can say which of several official maps its neighbor is.
    staying = _without_contradictions(found)
    return _without_contradictions([_beside_the_others(maps[place], staying, place) for place in range(len(found))])


def _without_contradictions(rows: Sequence[Found]) -> list[Found]:
    settled = list(rows)
    for place, row in enumerate(rows):
        for other_place, other in enumerate(rows):
            if place == other_place or not (doubt := _contradiction(row, other, place < other_place)):
                continue
            settled[place] = left_out(row, doubt)
            break
    return settled


def _beside_the_others(shown: ShownMap, found: Sequence[Found], place: int) -> Found:
    """The match of a map that several official maps fit, when only one of them goes with its neighbors."""

    row = found[place]
    if not isinstance(row, NoMatch) or not row.fitting:
        return row
    sure = [(number, *_identity(other)) for number, other in enumerate(found) if not isinstance(other, NoMatch)]
    possible = []
    for official, left in row.fitting:
        series = [(number, ordinal) for number, series_id, ordinal in sure if series_id == official.series_id]
        if series and _teams_known(shown, official) and all(
                (number < place) == (ordinal < official.ordinal) and ordinal != official.ordinal for number, ordinal in series):
            possible.append(Match(official, left, closest=row.closest))
    return possible[0] if len(possible) == 1 else row


def _contradiction(row: Found, other: Found, comes_first: bool) -> str | None:
    """Why this match cannot stay beside the other one, or None when it can."""

    if isinstance(row, NoMatch) or isinstance(other, NoMatch) or _trust(row) > _trust(other):
        return None
    (series_id, ordinal), (other_series, other_ordinal) = _identity(row), _identity(other)
    if _trust(row) == 2:
        return ("A person now chose its official map for another map of this recording"
                if isinstance(other, Match) and (series_id, ordinal) == (other_series, other_ordinal) else None)
    if series_id != other_series or ordinal != other_ordinal and comes_first == (ordinal < other_ordinal):
        return None
    if ordinal != other_ordinal:
        return "The maps of this match come in another order here than in the official record"
    if _trust(other) == 2:
        return "A person chose the official map that fits this one for another map of this recording"
    return "Two maps of this recording fit the same official map"


def _identity(row: Match | SavedMatch) -> tuple[str, int]:
    match = row.official if isinstance(row, Match) else row
    return match.series_id, match.ordinal


def _trust(row: Match | SavedMatch) -> int:
    return 2 if row.chosen_by == "person" else int(isinstance(row, SavedMatch))


def one_event(found: Sequence[Found], chosen: Iterable[str], events: Sequence[str | None]) -> list[Found]:
    """Leave out the maps of every other event, because a report covers one event.

    events names the event of each match. The chosen ones count, or else the one with the most maps. When two have as
    many, all are left out, and a person has to choose."""

    chosen, tie = set(chosen), ""
    if not chosen:
        counts = Counter(event for row, event in zip(found, events) if not isinstance(row, NoMatch))
        chosen = {event for event, count in counts.items() if count == max(counts.values())}
        tie = " as from ".join(sorted(chosen)) if len(chosen) > 1 else ""
    result = []
    for row, event in zip(found, events):
        if not isinstance(row, NoMatch) and (tie or event not in chosen):
            row = left_out(row, (f"This recording has as many maps from {tie}. Choose the match of one map, and the app uses "
                                 "its event") if tie else
                           f"This map is from {event}, and the report of this recording covers {' and '.join(sorted(chosen))}")
        result.append(row)
    return result


def left_out(row: Match | SavedMatch, reason: str) -> NoMatch:
    """Why a match is not used, with the match itself first among those a person can choose."""

    return NoMatch(reason, tuple(dict.fromkeys((row.official, *row.closest)))[:CLOSEST] if isinstance(row, Match) else ())


def picked(data: OfficialData, shown: ShownMap, series_id: str, ordinal: int, team_names: Sequence[str]) -> Match:
    """The map that a person chose."""

    series = next((row for row in data.series_of(_team_ids(data, team_names)) if str(row["id"]) == series_id), None)
    maps = official_maps(series, data.rounds(series_id)) if series else ()
    official = next((row for row in maps if row.ordinal == ordinal), None)
    if official is None:
        raise ValueError(f"GRID has no finished map {ordinal} of this match for {team_names[0]}")
    wrong = {left: fit(shown, official, left) for left in _places(shown.tags, official)}
    left = min(wrong, key=wrong.__getitem__)
    # With as many wrong scores on either side, the picture does not say who is on the left.
    return Match(official, None if list(wrong.values()).count(wrong[left]) > 1 else left, "person")


def match_file(source_sha256: str, match: Match, shown: ShownMap, *, data: OfficialData, context: RecordedContext,
               window: MetaWindow | None, closest: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The match of a recording in the form RecordedContext reads. closest is what a person can choose instead."""

    saved: dict[str, Any] = {"schema_version": ONE_MAP, "source_sha256": source_sha256,
                             "record": _record(match, context=context, closest=closest)}
    if context.source_binding(source_sha256) is None or context.is_official(source_sha256):
        binding, snapshot = _series(match, shown, data=data, context=context,
                                    event=lambda: event_facts(data, [match.official], window))
        if snapshot:
            saved["snapshot"] = snapshot
        saved["binding"] = {"source_sha256": source_sha256, **binding}
    return saved


def map_part(match: Match, shown: ShownMap, *, data: OfficialData, context: RecordedContext,
             event: Callable[[], Mapping[str, Any]], closest: Sequence[Mapping[str, Any]],
             reviewed: SourceBinding | None = None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """One map of a recording with several, and its series as recorded match data when the app does not know it yet.

    event gives the event_facts that all maps of the recording share. reviewed is the map that a reviewed file names for
    this part of the recording."""

    binding, snapshot = _series(match, shown, data=data, context=context, event=event)
    if reviewed is not None:
        binding, snapshot = {**binding, "series_key": reviewed.series_key, "map_ordinal": reviewed.map_ordinal}, None
    return {"start_ms": shown.start_ms, "end_ms": shown.end_ms, "binding": binding,
            "record": _record(match, context=context, closest=closest)}, snapshot


def matches_file(source_sha256: str, maps: Iterable[Mapping[str, Any]], left_out: Iterable[Mapping[str, Any]],
                 snapshots: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The matches of a recording with several maps in the form RecordedContext reads.

    A series can come more than once in snapshots. The last one counts, with the team tags of all of them."""

    maps, left_out = (sorted(rows, key=lambda row: row["start_ms"]) for rows in (maps, left_out))
    used = {row["binding"]["series_key"] for row in (*maps, *(row["choice"] for row in left_out if "choice" in row))}
    series: dict[str, Any] = {}
    for snapshot in snapshots:
        match = snapshot["match"]
        earlier = {team["id"]: team["aliases"] for team in series.get(match["series_key"], {}).get("match", {}).get("teams", ())}
        teams = [{**team, "aliases": list(dict.fromkeys((*earlier.get(team["id"], ()), *team["aliases"])))}
                 for team in match["teams"]]
        if match["series_key"] in used:
            series[match["series_key"]] = {**snapshot, "match": {**match, "teams": teams}}
    return {"schema_version": SEVERAL_MAPS, "source_sha256": source_sha256, "maps": maps,
            "left_out": left_out, "snapshots": list(series.values())}


def _record(match: Match, *, context: RecordedContext, closest: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    official = match.official
    return {
        **official.to_dict(), "team_keys": _team_keys(official, context), "left": match.left, "chosen_by": match.chosen_by,
        "closest": [official.to_dict(), *(row for row in closest if row != official.to_dict())],
        "rounds": [{"winner": row.winner, "sides": list(row.sides), "kills": dict(row.kills), "deaths": dict(row.deaths)}
                   for row in official.rounds],
    }


def _team_keys(official: OfficialMap, context: RecordedContext) -> list[str]:
    return [context.metadata.resolve_team(name) or name.casefold() for name in official.teams]


def _series(match: Match, shown: ShownMap, *, data: OfficialData, context: RecordedContext,
            event: Callable[[], Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Which recorded map this official map is, and its series as recorded match data unless a reviewed file has it."""

    official, keys = match.official, _team_keys(match.official, context)
    series_key, snapshot = recorded_series(official, context), None
    if series_key is None:
        series_key = f"{PROVIDER}-{official.series_id}"
        snapshot = _snapshot(match, shown, keys, series_key, data=data, event=event())
    return {"series_key": series_key, "map_ordinal": official.ordinal, "provider": PROVIDER,
            "provider_match_id": official.series_id, "provider_game_id": f"{official.series_id}:{official.ordinal}",
            "source_url": SOURCE_URL}, snapshot


def recorded_series(official: OfficialMap, context: RecordedContext) -> str | None:
    """The reviewed series with this official map, or None."""

    return context.recorded_series(_team_keys(official, context), official.ordinal, official.official_map,
                                   official.scores[-1], official.date)


def _snapshot(match: Match, shown: ShownMap, keys: Sequence[str], series_key: str, *, data: OfficialData,
              event: Mapping[str, Any]) -> dict[str, Any]:
    """The whole series as recorded match data. Its teams get the tags that the scoreboard shows."""

    official = match.official
    key_of = dict(zip(official.team_ids, keys))
    readable = {game["sequenceNumber"]: game for game in (data.rounds(official.series_id) or {}).get("games") or ()
                if readable_map(game) and {team["id"] for team in game["teams"]} == set(official.team_ids)}
    # A map is known by its place in the match, so the list ends before the first one that cannot be read.
    games = [readable[number] for number in takewhile(readable.__contains__, count(1))]
    if len(games) < official.ordinal:
        raise OfficialDataUnavailable(
            f"GRID's data of an earlier map in this match cannot be read, so the app cannot tell which map this is. {TRY_LATER}")
    maps = []
    for game in games:
        teams = {key_of[str(team["id"])]: team for team in game["teams"]}
        maps.append({
            "ordinal": game["sequenceNumber"], "map": game["map"]["name"].title(),
            "score": {key: team["score"] for key, team in teams.items()},
            "compositions": {key: {player["name"]: _agent(player.get("character")) for player in team["players"]}
                             for key, team in teams.items()},
        })
    teams = []
    for place, key in enumerate(keys):
        read = None if match.left is None else shown.tags[place if match.left == 0 else 1 - place]
        aliases = [tag for tag in dict.fromkeys((official.tags[place], read)) if tag and tag.strip()]
        teams.append({"id": official.team_ids[place], "team_key": key, "name": official.teams[place], "aliases": aliases,
                      "players": [{"handle": player} for player in official.players[place]]})
    return {
        "capture": {"provider": PROVIDER, "upstream_lineage": "Riot Games via GRID", "source_url": SOURCE_URL,
                    "retrieved_at": official.date, "schema_version": "recorded-v1"},
        "match": {"id": official.series_id, "series_key": series_key, "best_of": len(games),
                  "event": {"name": official.event, **event}, "teams": teams, "maps": maps, "vetoes": []},
    }


def event_name(event: str) -> str:
    """The event and stage of a match, without its group or bracket."""

    name, _, stage = event.partition("(")
    name = name.strip()
    return f"{name} ({stage.rstrip(')').partition(':')[0].strip()})" if stage and not _ONE_PHASE.search(name) else name


def of_event(official: OfficialMap, window: MetaWindow) -> bool:
    """Whether this map belongs to the event of a window that was made from official matches."""

    return _slug(event_name(official.event)) == window.competition_phase_id


def event_facts(data: OfficialData, officials: Sequence[OfficialMap], window: MetaWindow | None) -> dict[str, Any]:
    """The patch and phase of these maps of one event. A known window keeps its own."""

    if window is not None:
        dates = {"start": window.start.isoformat(), "end": window.end.isoformat()}
        return {"patch": {"id": window.patch_window_id, "name": window.patch_window_id, **dates},
                "phase": {"id": window.competition_phase_id, "name": window.competition_phase_id, **dates}}
    played = sorted(officials, key=lambda row: row.date)
    first, last = played[0], played[-1]
    name = event_name(last.event)
    # GRID is asked for the names that begin like this, whatever their group.
    start, end = data.event_dates(name.removesuffix(")")) or (first.date, last.date)
    dates = {"start": start, "end": _day_after(max(end, last.date))}
    patch = data.patch(last.series_id) or "unknown"
    return {"patch": {"id": f"patch-{_slug(patch)}", "name": f"Patch {patch}", **dates},
            "phase": {"id": _slug(name), "name": name, **dates}}


def _day_after(moment: str) -> str:
    return (datetime.fromisoformat(moment.replace("Z", "+00:00")) + timedelta(days=1)).isoformat()


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", text.casefold()).strip("-")


def check_rounds(rows: Iterable[Mapping[str, Any]], record: Mapping[str, Any], target_key: str, *, kills_read: bool,
                 name_of: Mapping[str, str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compare the Rounds of one map with the official record.

    Every Round gets what differs, and the winner and score where the app read none. Its own readings stay as they are.
    A map without a single kill says why itself, so its kills are not compared. A Round that a person corrected is compared
    as they left it, and what still differs is said of the person where it is theirs.
    """

    rows = list(rows)
    kills_read = kills_read and any(_kills(row["observations"]) for row in rows)
    keys, rounds, left = record["team_keys"], record["rounds"], record["left"]
    scores = _scores(rounds)
    checked, numbers = [], {"agreed": [], "differ": [], "filled": [], "partly_read": []}
    for row in rows:
        number, taken = row["number"], {"winner": None, "score_before": None, "score_after": None}
        person = row.get("person") or {}
        kills_by_person = bool(row.get("rejected_kills") or person.get("complete")) or any(
            item.get("person") for item in row["observations"])
        unread: list[str] = []
        if not 1 <= number <= len(rounds):
            differences = [f"The official record has only {len(rounds)} rounds"]
        else:
            official = rounds[number - 1]
            winner = keys[official["winner"]]
            differences = _side_difference(row, official, keys, target_key, name_of)
            if row["winner"] is None:
                taken["winner"] = winner
            elif row["winner"].casefold() != winner.casefold():
                read = name_of.get(row["winner"], row["winner"])
                differences.append(f"A person says that {read} won, but in the official record {name_of[winner]} won"
                                   if "winner" in person else
                                   f"The app read {read} as the winner, but in the official record {name_of[winner]} won")
            for field, finished in (("score_before", number - 1), ("score_after", number)):
                read, score = row[field], scores[finished]
                if read is None:
                    taken[field] = dict(zip(keys, score))
                elif tuple(read) != (score if left == 0 else score[::-1]) and (left is not None or sorted(read) != sorted(score)):
                    when = "before" if field == "score_before" else "after"
                    # The official record knows whose score is whose. The scoreboard's order is known only with its left team.
                    named = f"{read[0]}:{read[1]}, in the order on screen," if left is None else _named_score(
                        read if left == 0 else read[::-1], keys, target_key, name_of)
                    differences.append(f"The app read the score {named} {when} this round, but in the official "
                                       f"record it is {_named_score(score, keys, target_key, name_of)}")
            if kills_read:
                hidden = any(gap["code"] in _HIDDEN_PLAY for gap in row["critical_ambiguities"])
                different, unread = _kill_differences(row["observations"], official, hidden=hidden,
                                                      by_person=kills_by_person)
                differences += different
        kind = "differ" if differences else "filled" if taken["winner"] else "partly_read" if unread else "agreed"
        numbers[kind].append(number)
        checked.append({**row, "official": {"differences": differences, "unread": unread, **taken}})
    found = {row["number"] for row in checked}
    return checked, {
        "official_map": record["official_map"], "teams": record["teams"], "event": record["event"], "date": record["date"],
        "chosen_by": record["chosen_by"], "rounds": len(rounds), "kills_compared": kills_read, **numbers,
        "not_read": [number for number in range(1, len(rounds) + 1) if number not in found],
    }


def _named_score(score: Sequence[int], keys: Sequence[str], target_key: str, name_of: Mapping[str, str]) -> str:
    """A score in the order of the teams' keys, with the target team first."""

    rows = sorted(zip(keys, score), key=lambda row: row[0] != target_key)
    return ", ".join(f"{name_of[key]} {number}" for key, number in rows)


def _side_difference(row: Mapping[str, Any], official: Mapping[str, Any], keys: Sequence[str], target_key: str,
                     name_of: Mapping[str, str]) -> list[str]:
    side = dict(zip(keys, official["sides"])).get(target_key)
    if side is None or row["side"] in (None, side):
        return []
    says = "A person puts" if "side" in (row.get("person") or {}) else "The app read"
    return [f"{says} {name_of[target_key]} on {row['side']}, but in the official record they were on {side}"]


def _kills(observations: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row["attributes"]["vision_value"] for row in observations if row["attributes"].get("vision_kind") == "kill"]


def _kill_differences(observations: Iterable[Mapping[str, Any]], official: Mapping[str, Any], *,
                      hidden: bool, by_person: bool = False) -> tuple[list[str], list[str]]:
    """What differs, and what the app could not have read because play was hidden."""

    kills = _kills(observations)
    rows = []
    for role, field in (("killer", "kills"), ("victim", "deaths")):
        names = {_plain(name): name for name in (*(row[role] for row in kills if row.get(role)), *official[field])}
        read = Counter(_plain(row[role]) for row in kills if row.get(role))
        recorded = {_plain(name): count for name, count in official[field].items()}
        rows += [(name, field, read[player], recorded.get(player, 0)) for player, name in sorted(names.items())]
    if hidden and all(read <= recorded for _name, _field, read, recorded in rows):
        return [], [f"{name}: {_count(recorded - read, field)}" for name, field, read, recorded in rows if read < recorded]
    counted = "with the corrections it is" if by_person else "the app counted"
    return [f"{name}: {counted} {_count(read, field)}, the official record {recorded}"
            for name, field, read, recorded in rows if read != recorded], []


def _count(number: int, field: str) -> str:
    return f"{number} {field[:-1] if number == 1 else field}"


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
