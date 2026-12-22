"""Find the Map Games in scoreboard readings.

A broadcast also shows scoreboards that are not the map being played: a recap of another match, an
earlier meeting of the same teams, or an old round again. In one Map Game no score ever falls, no Round
is shorter than its buy phase, the teams stay the same, and nothing follows the final score. Whatever
breaks these rules is another scoreboard. It is another Map Game only when it stays on screen for long.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Iterable, Sequence

from .extraction.hud import HUDSignal


Score = tuple[int, int]
Names = tuple[str, str]

# Rules of the game.
WINNING_SCORE = 13
WINNING_LEAD = 2
OVERTIME_TOTAL = 2 * (WINNING_SCORE - 1)
MIN_ROUND_MS = 30_000

# The reader's mark on a scoreboard whose label says OVERTIME, where other Rounds show their number.
OVERTIME_LABEL = "overtime_label"
# After a Round the broadcast keeps its label this long, with the new score already shown.
OLD_LABEL_MS = 8_000
# Two readings this close show the score change between them.
CHANGE_SEEN_MS = 5_000
# Recaps and replays keep one scoreboard on screen for less than a minute at a time.
MAP_SECONDS = 150
# After a longer break, a short view of a scoreboard is no longer taken for the end of the map.
MAX_BREAK_MS = 300_000


def is_final_score(score: Score | None) -> bool:
    return score is not None and max(score) >= WINNING_SCORE and abs(score[0] - score[1]) >= WINNING_LEAD


@dataclass(frozen=True)
class _Standing:
    """One score, or one Round number without a score, read at least twice in a row."""

    first_ms: int
    last_ms: int
    score: Score | None
    number: int | None
    names: Names | None
    seconds: int
    setup: bool

    @property
    def fewest(self) -> int:
        """The smallest number of finished Rounds this can stand for."""

        return sum(self.score) if self.score else self.number - 1

    @property
    def most(self) -> int:
        return sum(self.score) if self.score else self.number


class _Run:
    """Standings that follow one another without a break in the rules."""

    def __init__(self, standing: _Standing):
        self.standings = [standing]
        self.is_map = False

    first = property(lambda self: self.standings[0])
    last = property(lambda self: self.standings[-1])
    seconds = property(lambda self: sum(row.seconds for row in self.standings))
    first_score = property(lambda self: next((row.score for row in self.standings if row.score), None))
    last_score = property(lambda self: next((row.score for row in reversed(self.standings) if row.score), None))
    names = property(lambda self: _most_shown(self.standings))


@dataclass(frozen=True)
class ShownMap:
    """The views of one Map Game."""

    standings: tuple[_Standing, ...]

    @property
    def start_ms(self) -> int:
        return self.standings[0].first_ms

    @property
    def end_ms(self) -> int:
        return self.standings[-1].last_ms

    @property
    def names(self) -> Names | None:
        return _most_shown(self.standings)

    @property
    def last_scored(self) -> _Standing | None:
        return next((row for row in reversed(self.standings) if row.score), None)


@dataclass(frozen=True)
class ShownMaps:
    maps: tuple[ShownMap, ...]
    # Scoreboards from elsewhere, as (first, last) moments.
    others: tuple[tuple[int, int], ...]
    # Setups at 0-0 too short to be counted as a map of their own.
    openings: tuple[tuple[int, int], ...]


def find_maps(readings: Sequence[HUDSignal]) -> ShownMaps:
    runs = _runs(_standings(readings))
    if not runs:
        return ShownMaps((), (), ())
    for run in runs:
        run.is_map = run.seconds >= MAP_SECONDS
    if not any(run.is_map for run in runs):
        max(runs, key=lambda run: run.seconds).is_map = True
    chains = _chains(runs)
    used = {index for chain in chains for index in chain}
    others = [run for index, run in enumerate(runs) if index not in used]
    return ShownMaps(
        tuple(ShownMap(tuple(row for index in chain for row in runs[index].standings)) for chain in chains),
        tuple((run.first.first_ms, run.last.last_ms) for run in others),
        tuple((run.first.first_ms, run.last.last_ms) for run in others
              if run.first_score == (0, 0) and run.first.setup),
    )


def only_this_map(readings: Sequence[HUDSignal], shown: ShownMaps, chosen: ShownMap) -> list[HUDSignal]:
    """Take every other scoreboard off the screen, and number the overtime Rounds of this map."""

    outside = [*shown.others, *((row.start_ms, row.end_ms) for row in shown.maps if row is not chosen)]
    # Between two views of this map, a scoreboard from elsewhere can have single readings beside its own.
    interrupted = [
        (before.last_ms, after.first_ms) for before, after in zip(chosen.standings, chosen.standings[1:])
        if any(before.last_ms < start < after.first_ms for start, _end in outside)
    ]
    since = max((end for _start, end in outside if end < chosen.start_ms), default=-1)
    ends = [start for start, _end in outside if start > chosen.end_ms]
    if chosen.last_scored is not None and is_final_score(chosen.last_scored.score):
        ends.append(chosen.end_ms + OLD_LABEL_MS)
    until = min(ends, default=None)
    kept = []
    for row in readings:
        moment = row.timestamp_ms
        elsewhere = moment <= since or until is not None and moment >= until or any(
            start < moment < end for start, end in interrupted
        )
        if elsewhere and row.overlay_present:
            row = HUDSignal(moment, overlay_present=False)
        elif OVERTIME_LABEL in row.evidence:
            row = replace(row, round_number=_overtime_round(row, chosen.standings))
        kept.append(row)
    return kept


@lru_cache(maxsize=4_096)
def are_different_teams(one: Names | None, other: Names | None) -> bool:
    """Whether two scoreboards surely name other teams. Similar names can be one name read twice."""

    return one is not None and other is not None and any(
        SequenceMatcher(None, left, right).ratio() < 0.5 for left, right in zip(one, other)
    )


def _overtime_round(row: HUDSignal, standings: Sequence[_Standing]) -> int | None:
    """Work out the Round number from the score, which already counts a Round that has just ended."""

    moment = row.timestamp_ms
    index = next((
        index for index, standing in enumerate(standings)
        if standing.first_ms <= moment <= standing.last_ms and standing.score is not None
    ), None)
    if index is None or row.score != standings[index].score:
        return None
    standing, finished = standings[index], sum(row.score)
    if finished == OVERTIME_TOTAL or moment >= standing.first_ms + OLD_LABEL_MS:
        return finished + 1
    before = standings[index - 1] if index else None
    if before is not None and standing.first_ms - before.last_ms <= CHANGE_SEEN_MS:
        return finished
    # The scoreboard came back with a new score. Only a clock above the end countdown proves the next Round.
    return finished + 1 if row.timer_seconds is not None and row.timer_seconds * 1_000 > OLD_LABEL_MS else None


def _standings(readings: Iterable[HUDSignal]) -> list[_Standing]:
    groups: list[list[HUDSignal]] = []
    for row in readings:
        if _state(row) is None:
            continue
        if groups and _same_board(groups[-1], row):
            groups[-1].append(row)
        else:
            groups.append([row])
    merged: list[list[HUDSignal]] = []
    for rows in groups:
        # One reading between others is a misread, or shows too little to count.
        if merged and _same_board(merged[-1], rows[0]):
            merged[-1].extend(rows)
        elif len(rows) > 1:
            merged.append(rows)
    return [_standing(rows) for rows in merged]


def _same_board(rows: Sequence[HUDSignal], following: HUDSignal) -> bool:
    if _state(rows[0]) != _state(following):
        return False
    known = next((names for row in reversed(rows) if (names := _names(row))), None)
    return not are_different_teams(known, _names(following))


def _names(row: HUDSignal) -> Names | None:
    """Both team names. No team is called by one letter: that is the rest of a name that was not read."""

    names = (row.left_team_name or "", row.right_team_name or "")
    return names if min(map(len, names)) > 1 else None


def _state(row: HUDSignal) -> object:
    """What a reading says about the state of the map, or None when it contradicts itself."""

    if not row.overlay_present:
        return None
    if row.score is None:
        return row.round_number
    finished = sum(row.score)
    if max(row.score) > WINNING_SCORE and (
        min(row.score) < WINNING_SCORE - 1 or abs(row.score[0] - row.score[1]) > WINNING_LEAD
    ):
        return None
    if OVERTIME_LABEL in row.evidence and finished < OVERTIME_TOTAL:
        return None
    if row.round_number is not None and row.round_number - finished not in {0, 1}:
        return None
    return row.score


def _standing(rows: Sequence[HUDSignal]) -> _Standing:
    names = Counter(filter(None, map(_names, rows))).most_common(1)
    return _Standing(
        rows[0].timestamp_ms, rows[-1].timestamp_ms, rows[0].score, rows[0].round_number,
        names[0][0] if names and names[0][1] > 1 else None,
        len({row.timestamp_ms // 1_000 for row in rows}),
        sum(row.timer_seconds is not None and row.timer_seconds <= 45 for row in rows) > 1,
    )


def _most_shown(standings: Iterable[_Standing]) -> Names | None:
    seconds: Counter[Names] = Counter()
    for row in standings:
        if row.names:
            seconds[row.names] += row.seconds
    return seconds.most_common(1)[0][0] if seconds else None


def _runs(standings: Iterable[_Standing]) -> list[_Run]:
    runs: list[_Run] = []
    for row in standings:
        following = _Run(row)
        if runs and _continues(runs[-1], following):
            runs[-1].standings.append(row)
        else:
            runs.append(following)
    return runs


def _can_follow(before: _Run, after: _Run) -> bool:
    """Whether both can belong to one Map Game."""

    old, new = before.last_score, after.first_score
    if are_different_teams(before.names, after.names):
        return False
    if is_final_score(old):
        return new == old and _break_ms(before, after) <= OLD_LABEL_MS
    if old and new and (new[0] < old[0] or new[1] < old[1]) or after.first.most < before.last.fewest:
        return False
    return _break_ms(before, after) >= _missed_rounds(before, after) * MIN_ROUND_MS


def _continues(before: _Run, after: _Run) -> bool:
    """Whether the second surely shows the same Map Game a little later."""

    return (
        _can_follow(before, after)
        and _missed_rounds(before, after) < 1
        and _break_ms(before, after) <= MAX_BREAK_MS
    )


def _missed_rounds(before: _Run, after: _Run) -> int:
    """How many whole Rounds were surely played between the two."""

    return after.first.fewest - before.last.most - 1


def _break_ms(before: _Run, after: _Run) -> int:
    return after.first.first_ms - before.last.last_ms


def _chains(runs: Sequence[_Run]) -> list[list[int]]:
    """Join the runs of each Map Game. Only a short run may be left out between two that are joined."""

    seconds: list[int] = []
    parents: list[int | None] = []
    # The last long run on the way to each run.
    anchors: list[_Run | None] = []
    for index, run in enumerate(runs):
        most, parent = 0, None
        for earlier in range(index - 1, -1, -1):
            anchor = anchors[earlier]
            if (
                seconds[earlier] > most
                and _can_follow(runs[earlier], run)
                and (anchor is None or _can_follow(anchor, run))
            ):
                most, parent = seconds[earlier], earlier
            if runs[earlier].is_map:
                break
        seconds.append(most + run.seconds)
        parents.append(parent)
        anchors.append(run if run.is_map else anchors[parent] if parent is not None else None)

    chains: list[list[int]] = []
    for index, run in enumerate(runs):
        if not run.is_map:
            continue
        chain = [index]
        while (parent := parents[chain[0]]) is not None:
            chain.insert(0, parent)
        if chains and chain[0] == chains[-1][0]:
            chains.pop()
        chains.append(chain)
    for chain, following in zip(chains, [*chains[1:], [len(runs)]]):
        for index in range(chain[-1] + 1, following[0]):
            if _continues(runs[chain[-1]], runs[index]):
                chain.append(index)
    return chains
