"""Find the Map Games in scoreboard readings.

A broadcast also shows scoreboards that are not the map being played: a recap of another match, an
earlier meeting of the same teams, or an old round again. A score can also be misread the same way for
some seconds. In one Map Game no score ever falls, no Round is shorter than its buy phase, the teams stay
the same, and nothing follows the final score. A Map Game is the heaviest chain of views that keeps these
rules. Whatever is left out is another scoreboard, or a misread one.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import groupby
from typing import Iterable, Mapping, Sequence

from .extraction.hud import HUDSignal


Score = tuple[int, int]
Names = tuple[str, str]

# Rules of the game.
WINNING_SCORE = 13
WINNING_LEAD = 2
OVERTIME_TOTAL = 2 * (WINNING_SCORE - 1)
MIN_ROUND_MS = 30_000
LIVE_CLOCK_S = 100
SETUP_CLOCK_MAX_S = 45
# Only the clock of a live Round shows more than this.
LIVE_CLOCK_MIN_S = 60
# How closely two readings of one running clock must agree.
CLOCK_TOLERANCE_S = 1.5

# The reader's mark on a scoreboard whose label says OVERTIME, where other Rounds show their number.
OVERTIME_LABEL = "overtime_label"
# After a Round the broadcast keeps its label this long, with the new score already shown.
OLD_LABEL_MS = 8_000
# One failed reading does not end a view, two in a row do. A frame read without a scoreboard always does.
# The half sample covers frames that fall just beside the requested moment.
VIEW_BRIDGE_MS = 2_500
# Two readings this close show the score change between them.
CHANGE_SEEN_MS = 5_000
# Recaps and replays keep one scoreboard on screen for less than a minute at a time, so half of this outweighs one.
MAP_SECONDS = 150
# After a longer break, a short view of a scoreboard is no longer taken for the end of the map.
MAX_BREAK_MS = 300_000
# A wrong score has been read the same way for this long at most.
MAX_MISREAD_S = 5
# A longer misread was never seen, but it is allowed for. Only a score read for longer than this is surely right.
SURE_SCORE_S = 30


def is_final_score(score: Score | None) -> bool:
    return score is not None and max(score) >= WINNING_SCORE and abs(score[0] - score[1]) >= WINNING_LEAD


@dataclass(frozen=True)
class _Standing:
    """One score, or one Round number without a score, read at least twice in a row."""

    first_ms: int
    last_ms: int
    score: Score | None
    # The highest Round number read. Beside a score only the old or the next one can stand, so one reading of the next is enough.
    number: int | None
    names: Names | None
    seconds: int
    # The readings with a clock, as (moment, seconds on the clock).
    clocks: tuple[tuple[int, int], ...]
    # Whether a clock shows that a Round was being played.
    is_live: bool

    @property
    def fewest(self) -> int:
        """The smallest number of finished Rounds this can stand for."""

        return sum(self.score) if self.score else self.number - 1

    @property
    def most(self) -> int:
        return sum(self.score) if self.score else self.number

    @property
    def in_setup(self) -> bool:
        return sum(clock <= SETUP_CLOCK_MAX_S for _moment, clock in self.clocks) > 1


@dataclass(frozen=True)
class ShownMap:
    """The views of one Map Game."""

    standings: tuple[_Standing, ...]
    # The Rounds whose new score may be misread, each with the other score read there, if there was one.
    doubtful: Mapping[int, Score | None] = field(default_factory=dict)

    @property
    def start_ms(self) -> int:
        return self.standings[0].first_ms

    @property
    def end_ms(self) -> int:
        return self.standings[-1].last_ms

    @property
    def names(self) -> Names | None:
        seconds: Counter[Names] = Counter()
        for row in self.standings:
            if row.names:
                seconds[row.names] += row.seconds
        return seconds.most_common(1)[0][0] if seconds else None

    @property
    def last_scored(self) -> _Standing | None:
        return next((row for row in reversed(self.standings) if row.score), None)


@dataclass(frozen=True)
class ShownMaps:
    maps: tuple[ShownMap, ...]
    # Scoreboards from elsewhere and misread ones, as (first, last) moments.
    others: tuple[tuple[int, int], ...]
    # Setups at 0-0 too short to be counted as a map of their own.
    openings: tuple[tuple[int, int], ...]


def find_maps(readings: Sequence[HUDSignal]) -> ShownMaps:
    standings = _standings(readings)
    maps = [
        replace(shown, doubtful=_doubtful_rounds(readings, standings, shown))
        for shown in map(ShownMap, map(tuple, _chains(readings, _without_doubtful(standings))))
    ]
    used = {row.first_ms for shown in maps for row in shown.standings}
    others = [row for row in standings if row.first_ms not in used]
    return ShownMaps(
        tuple(maps),
        tuple((row.first_ms, row.last_ms) for row in others),
        tuple((row.first_ms, row.last_ms) for row in others if row.score == (0, 0) and row.in_setup),
    )


def only_this_map(readings: Sequence[HUDSignal], shown: ShownMaps, chosen: ShownMap) -> list[HUDSignal]:
    """Take every other scoreboard off the screen, and number the Rounds that only the score can number."""

    on_screen = [span for span in shown.others if _stays_on_screen(readings, span)]
    outside = [span for span in shown.others if span not in on_screen]
    outside += [(row.start_ms, row.end_ms) for row in shown.maps if row is not chosen]
    # Between two views of this map, a scoreboard from elsewhere can have single readings beside its own.
    interrupted = [
        (before.last_ms, after.first_ms) for before, after in zip(chosen.standings, chosen.standings[1:])
        if any(before.last_ms < start < after.first_ms for start, _end in outside)
    ]
    scores = {row.timestamp_ms: row.score for row in readings}
    misread = []
    # Single readings of the score before or after are left close to the change, where they make its moment unclear.
    views = [
        (view, (before.score, view.first_ms + CHANGE_SEEN_MS), (after.score, after.first_ms - CHANGE_SEEN_MS))
        for before, view, after in zip(
            [chosen.standings[0], *chosen.standings], chosen.standings, [*chosen.standings[1:], chosen.standings[-1]])
    ]
    for before, after in zip(chosen.standings, chosen.standings[1:]):
        spans = [span for span in on_screen if before.last_ms < span[0] < after.first_ms]
        # Beside a view with the same score, only the team names were misread.
        while spans and scores[spans[0][0]] == before.score:
            spans.pop(0)
        while spans and scores[spans[-1][0]] == after.score:
            spans.pop()
        # Single readings of a misread score beside its view are misread too.
        wrong = {scores[start] for start, _end in spans}
        misread += spans + [
            (moment, moment) for moment, score in scores.items() if before.last_ms < moment < after.first_ms and score in wrong
        ]
    since = max((end for _start, end in outside if end < chosen.start_ms), default=-1)
    ends = [start for start, _end in outside if start > chosen.end_ms]
    final = chosen.last_scored if chosen.last_scored and is_final_score(chosen.last_scored.score) else None
    if final is not None:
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
        elif any(start <= moment <= end for start, end in misread) or any(
            view.first_ms < moment < view.last_ms and row.score != view.score
            and not (row.score == earlier and moment <= until_ms) and not (row.score == following and moment >= since_ms)
            for view, (earlier, until_ms), (following, since_ms) in views
        ):
            row = replace(row, left_score=None, right_score=None)
        if OVERTIME_LABEL in row.evidence:
            row = replace(row, round_number=_overtime_round(row, chosen.standings))
        elif final is not None and moment >= final.first_ms and row.round_number == sum(final.score) + 1:
            # No Round follows the final score, whatever its label says.
            row = replace(row, round_number=sum(final.score))
        kept.append(row)
    return kept


def _stays_on_screen(readings: Sequence[HUDSignal], span: tuple[int, int]) -> bool:
    """Whether the scoreboard of the map stayed on screen, with only its score or names misread."""

    first = bisect_left(readings, span[0], key=lambda row: row.timestamp_ms)
    last = bisect_right(readings, span[1], key=lambda row: row.timestamp_ms)
    before, inside, after = readings[max(0, first - 3) : first], readings[first:last], readings[last : last + 3]
    around = [*before, *after]
    if (
        not before or not after or not all(row.overlay_present for row in around)
        or max(span[0] - before[-1].timestamp_ms, after[0].timestamp_ms - span[1]) > VIEW_BRIDGE_MS
        or {row.round_number for row in inside} - {row.round_number for row in around} - {None}
    ):
        return False
    old, shown, new = _clocks(before), _clocks(inside), _clocks(after)
    if not shown:
        return not (old and new)
    pairs = [(one, other) for one, other in ((old, shown), (shown, new)) if one and other]
    return bool(pairs) and all(_runs_on(one, other) or _goes_live(one[-1], other[0]) for one, other in pairs)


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
    if is_final_score(row.score):
        return finished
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
        rows[0].timestamp_ms, rows[-1].timestamp_ms, rows[0].score,
        max((row.round_number for row in rows if row.round_number is not None), default=None),
        names[0][0] if names and names[0][1] > 1 else None,
        len({row.timestamp_ms // 1_000 for row in rows}),
        clocks := _clocks(rows),
        sum(clock > LIVE_CLOCK_MIN_S for _moment, clock in clocks) > 1,
    )


def _clocks(rows: Iterable[HUDSignal]) -> tuple[tuple[int, int], ...]:
    return tuple((row.timestamp_ms, row.timer_seconds) for row in rows if row.timer_seconds is not None)


def _runs_on(before: Sequence[tuple[int, int]], after: Sequence[tuple[int, int]]) -> bool:
    """Whether one clock was running, or stood still, from the first readings to the second."""

    return any(
        min(abs(clock - later), abs(clock - later - (moment - since) / 1_000)) <= CLOCK_TOLERANCE_S
        for since, clock in before[-3:] for moment, later in after[:3]
    )


def _goes_live(setup: tuple[int, int], live: tuple[int, int]) -> bool:
    """Whether the setup clock ran out between the two, and the live clock started."""

    since_start_s = (live[0] - setup[0]) / 1_000 - setup[1]
    return setup[1] <= SETUP_CLOCK_MAX_S and abs(LIVE_CLOCK_S - live[1] - since_start_s) <= CLOCK_TOLERANCE_S


def _without_doubtful(standings: Sequence[_Standing]) -> list[_Standing]:
    """Settle which views count when a score comes back after the score of the next Round.

    Either the next score was not this map's, or the old one is a replay of the Round that just ended. Its
    clock tells them apart. Without a clock neither view counts, so the moment the Round ended stays unknown.
    """

    kept: list[_Standing] = []
    for row in standings:
        place = next((
            index for index in range(len(kept) - 1, -1, -1)
            if row.score and kept[index].score == row.score and not are_different_teams(kept[index].names, row.names)
        ), len(kept))
        between = kept[place + 1 :]
        ahead = next((other for other in between if _is_next(kept[place], other)), None)
        seconds = sum(other.seconds for other in between)
        # When the next score was there right before too, and now for longer than a misread, the old one is a recap shown
        # twice. A longer misread keeps the label of the old Round, and its clock runs on or is gone after the plant.
        if ahead is None or seconds >= MAP_SECONDS // 2 or (
            place and seconds > MAX_MISREAD_S and kept[place - 1].score == ahead.score
            and (ahead.number != sum(ahead.score) or ahead.clocks and not _runs_on(kept[place].clocks, ahead.clocks))
        ):
            kept.append(row)
            continue
        # Earlier views of the same score right before it belong to the same Round.
        first = place
        while first and kept[first - 1].score == row.score:
            first -= 1
        same = kept[first : place + 1]
        before = replace(kept[place], first_ms=same[0].first_ms, is_live=any(view.is_live for view in same))
        went_on = _went_on(before, ahead, row)
        if went_on is not False:
            del kept[place + 1 :]
        if went_on:
            kept.append(row)
    return kept


def _is_next(before: _Standing, after: _Standing) -> bool:
    return after.score is not None and sum(after.score) == sum(before.score) + 1 and not _falls(
        before.score, after.score) and not are_different_teams(before.names, after.names)


def _went_on(before: _Standing, ahead: _Standing, back: _Standing) -> bool | None:
    """Whether the Round went on when its score came back, or None when nothing shows it."""

    if _break_ms(ahead, back) <= VIEW_BRIDGE_MS and _runs_on(ahead.clocks, back.clocks):
        # One clock ran under both scores.
        return True
    if not before.is_live:
        # A Round that was not live yet cannot have ended at once.
        return True if back.clocks or ahead.first_ms - before.first_ms < MIN_ROUND_MS else None
    # Right after a Round, the live clock is gone. Only a countdown or the next setup clock can be shown.
    first_clocks = [row for row in ahead.clocks if 1_000 < row[0] - ahead.first_ms <= CHANGE_SEEN_MS]
    ended = _break_ms(before, ahead) <= VIEW_BRIDGE_MS and not _runs_on(before.clocks, first_clocks) and all(
        clock <= SETUP_CLOCK_MAX_S for _moment, clock in first_clocks)
    if back.clocks:
        left = _break_ms(ahead, back) > VIEW_BRIDGE_MS
        # A clock that was gone before the scoreboard left does not come back in the same Round.
        ended = ended or left and bool(ahead.clocks) and ahead.last_ms - ahead.clocks[-1][0] > VIEW_BRIDGE_MS
        return not (ended and (first_clocks or left)) and _runs_on(before.clocks, back.clocks)
    return False if ended and ahead.last_ms - ahead.first_ms > OLD_LABEL_MS else None


def _doubtful_rounds(
    readings: Sequence[HUDSignal], standings: Sequence[_Standing], shown_map: ShownMap
) -> dict[int, Score | None]:
    """Find the Rounds that the other team may have won, because no later score settles a misread one."""

    scored = [row for row in standings if row.score]
    neighbors = [
        pair for pair in zip(scored, scored[1:])
        # Only a live Round proves another match. A final view with a misread name must not settle the last score.
        if not any(row.is_live and are_different_teams(shown_map.names, row.names) for row in pair)
        and (_break_ms(*pair) <= OLD_LABEL_MS or _never_left(readings, *pair))
    ]
    own = (row for row in shown_map.standings if row.score)
    shown = [list(rows) for _score, rows in groupby(own, key=lambda row: row.score)]
    found: dict[int, Score | None] = {}
    for index, (before, rows) in enumerate(zip(shown, shown[1:]), 2):
        old, new = before[-1].score, rows[0].score
        other = (old[0] + new[1] - old[1], old[1] + new[0] - old[0])
        later = shown[index][0].score if index < len(shown) else None
        seconds = sum(row.seconds for row in rows)
        if not _is_next(before[-1], rows[0]) or later and _falls(other, later) or seconds > SURE_SCORE_S:
            continue
        # How long the other score was read right before and right after this one.
        sooner = next((one.seconds for one, two in neighbors if two == rows[0] and one.score == other), 0)
        after = next((two.seconds for one, two in neighbors if one == rows[-1] and two.score == other), 0)
        # Only a short score right before a longer one is surely the misread one.
        if after or sooner and not sooner <= MAX_MISREAD_S < seconds:
            found[sum(new)] = other
        elif later and not sooner and seconds <= MAX_MISREAD_S:
            found[sum(new)] = None
    return found


def _never_left(readings: Sequence[HUDSignal], before: _Standing, after: _Standing) -> bool:
    """Whether the scoreboard stayed on screen between two views."""

    first = bisect_left(readings, before.last_ms, key=lambda row: row.timestamp_ms)
    last = bisect_right(readings, after.first_ms, key=lambda row: row.timestamp_ms)
    moments = [row.timestamp_ms for row in readings[first:last] if row.overlay_present]
    return all(row.overlay_present is not False for row in readings[first:last]) and all(
        later - moment <= VIEW_BRIDGE_MS for moment, later in zip(moments, moments[1:])
    )


def _falls(before: Score, after: Score) -> bool:
    return after[0] < before[0] or after[1] < before[1]


@dataclass(frozen=True)
class _Path:
    """The heaviest way to a view."""

    weight: int
    parent: int | None
    starts_map: bool
    # How long this map was on screen, and how long since views that are not surely one map were joined.
    seconds: int
    sure_seconds: int
    score: Score | None
    names: Names | None

    @property
    def is_map(self) -> bool:
        return self.seconds >= MAP_SECONDS and self.can_end

    @property
    def can_end(self) -> bool:
        """Whether a map can end here. A short view that is not surely of the map is not its end."""

        return self.sure_seconds == self.seconds or self.sure_seconds >= MAP_SECONDS


def _chains(readings: Sequence[HUDSignal], standings: Sequence[_Standing]) -> list[list[_Standing]]:
    """Choose the maps that explain the most seconds."""

    paths: list[_Path] = []
    for index, row in enumerate(standings):
        _weight, earlier_map = max(((path.weight, place) for place, path in enumerate(paths) if path.is_map), default=(0, None))
        best = _Path((paths[earlier_map].weight - MAP_SECONDS if earlier_map is not None else 0) + row.seconds,
                     earlier_map, True, row.seconds, row.seconds, row.score, row.names)
        for place in range(index - 1, -1, -1):
            path, before = paths[place], standings[place]
            change_seen = _shows_change(readings, standings[place : index + 1])
            weight = path.weight + row.seconds + (MAP_SECONDS // 2 if change_seen else 0)
            if weight > best.weight and _can_follow(path, before, row):
                sure = _missed_rounds(before, row) < 1 and _break_ms(before, row) <= MAX_BREAK_MS
                best = _Path(weight, place, False, path.seconds + row.seconds,
                             (path.sure_seconds if sure else 0) + row.seconds, row.score or path.score, row.names or path.names)
        paths.append(best)
    cursor = max(range(len(paths)), key=lambda place: (paths[place].is_map, paths[place].can_end, paths[place].weight), default=None)
    chains: list[list[_Standing]] = []
    while cursor is not None:
        if not chains or ends_map:
            chains.insert(0, [])
        chains[0].insert(0, standings[cursor])
        ends_map, cursor = paths[cursor].starts_map, paths[cursor].parent
    return chains


def _shows_change(readings: Sequence[HUDSignal], views: Sequence[_Standing]) -> bool:
    """Whether the end of a Round was seen, so that no recap weighs more than its new score.

    A misread score between the two does not hide it, as long as the scoreboard stayed on screen.
    """

    before, *between, after = views
    return before.is_live and before.score is not None and _is_next(before, after) and (
        _break_ms(before, after) <= CHANGE_SEEN_MS
        or all(row.score != before.score for row in between) and _never_left(readings, before, after)
    )


def _can_follow(path: _Path, before: _Standing, after: _Standing) -> bool:
    """Whether a view can belong to the Map Game of the path that ends with `before`."""

    if are_different_teams(path.names, after.names):
        return False
    if is_final_score(path.score):
        return after.score == path.score and _break_ms(before, after) <= OLD_LABEL_MS
    if path.score and (_falls(path.score, after.score) if after.score else after.most < sum(path.score)):
        return False
    return after.most >= before.fewest and _break_ms(before, after) >= _missed_rounds(before, after) * MIN_ROUND_MS


def _missed_rounds(before: _Standing, after: _Standing) -> int:
    """How many whole Rounds were surely played between the two."""

    return after.fewest - before.most - 1


def _break_ms(before: _Standing, after: _Standing) -> int:
    return after.first_ms - before.last_ms
