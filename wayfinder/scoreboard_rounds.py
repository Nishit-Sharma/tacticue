"""Turn scoreboard readings into Round signals by the rules of the game.

A Round exists because its number was on the live scoreboard. Each start, end, winner and side
is stated only when the picture shows it. Everything else becomes a gap with a reason.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Hashable, Iterable, Mapping, Sequence, TypeVar

from .extraction.broadcast_signals import BroadcastInterval, BroadcastState
from .extraction.hud import HUDSignal
from .rounds import CriticalAmbiguity, RoundSide, RoundSignal, RoundSignalKind


SCOREBOARD_ROUNDS_VERSION = "scoreboard-rounds@1.0"
SCOREBOARD_SOURCE = "scoreboard"

# Rules of the game.
LIVE_CLOCK_S = 100
SETUP_CLOCK_MAX_S = 45
WINNING_SCORE = 13
WINNING_LEAD = 2

# How the recording is sampled and what counts as seen.
SAMPLE_MS = 1_000
EDGE_STEP_MS = 200
# An edge is known when readings on both sides of it are at most this far apart.
EDGE_MAX_GAP_MS = 1_000
# One unread sample inside a view is a failed reading, two in a row are a cut away.
# The half sample covers frames that fall just beside the requested moment.
VIEW_BRIDGE_MS = 5 * SAMPLE_MS // 2
MIN_READS = 2
MIN_AGREEMENT = 0.8
# How closely two readings of one running clock must agree.
CLOCK_TOLERANCE_S = 1.5
CLOCK_SUPPORT_MS = 10_000
# This long without a clock, a live scoreboard shows the planted Spike or the end of the Round.
NO_CLOCK_LIVE_MS = 3_000
_CONFIDENCE = 0.85

_Value = TypeVar("_Value", bound=Hashable)
Score = tuple[int, int]


@dataclass(frozen=True)
class ScoreboardTimeline:
    intervals: tuple[BroadcastInterval, ...]
    signals: tuple[RoundSignal, ...]
    gaps: tuple[CriticalAmbiguity, ...]


@dataclass(frozen=True)
class _Edge:
    before: HUDSignal
    after: HUDSignal


def edge_timestamps(readings: Sequence[HUDSignal]) -> tuple[int, ...]:
    """Choose the extra moments to read so that every shown edge is timed to EDGE_STEP_MS."""

    wanted: set[int] = set()

    def look_between(index: int) -> None:
        before, after = readings[index].timestamp_ms, readings[index + 1].timestamp_ms
        wanted.update(range(before + EDGE_STEP_MS, after, EDGE_STEP_MS))

    scored: int | None = None
    for index, row in enumerate(readings):
        if index + 1 < len(readings) and _may_go_live(row, readings[index + 1]):
            look_between(index)
        if row.score is None:
            continue
        if scored is not None and readings[scored].score != row.score:
            # In a long gap only its two ends can show the score change.
            near = row.timestamp_ms - readings[scored].timestamp_ms <= 2 * VIEW_BRIDGE_MS
            for step in range(scored, index) if near else (scored, index - 1):
                look_between(step)
        scored = index
    return tuple(sorted(wanted.difference(row.timestamp_ms for row in readings)))


def _may_go_live(before: HUDSignal, after: HUDSignal) -> bool:
    """Whether the setup clock can run out, or the live clock can start, between two readings."""

    span_s = (after.timestamp_ms - before.timestamp_ms) / 1_000 + 1
    runs_out = _in_setup(before) and before.timer_seconds <= span_s and not _in_setup(after)
    just_live = after.timer_seconds is not None and LIVE_CLOCK_S - span_s <= after.timer_seconds <= LIVE_CLOCK_S
    return runs_out or (just_live and (before.timer_seconds is None or _in_setup(before)))


def read_timeline(
    readings: Sequence[HUDSignal],
    *,
    start_ms: int,
    end_ms: int,
    side_colors: Mapping[str, str],
    resolve_team: Callable[[str], str | None],
    target: str,
) -> ScoreboardTimeline:
    """Read the Rounds of one Map Game from ordered scoreboard readings."""

    readings = [row for row in readings if start_ms <= row.timestamp_ms < end_ms]
    rounds = _by_number(readings)
    boards = {number: _Board(number, rows) for number, rows in rounds.items()}
    signals: list[RoundSignal] = []
    gaps: list[CriticalAmbiguity] = []
    views: list[tuple[int, int, int]] = []
    numbers = sorted(boards)
    for index, number in enumerate(numbers):
        board = boards[number]
        following = boards.get(number + 1)
        if index and numbers[index - 1] != number - 1:
            previous = numbers[index - 1]
            since, until = rounds[previous][-1].timestamp_ms, board.rows[0].timestamp_ms
            for missing in range(previous + 1, number):
                gaps.append(_gap(
                    "round_not_shown", missing, since, until,
                    f"The scoreboard never shows this round. It was played between "
                    f"{_clock(since)} and {_clock(until)}, so nothing else about it is known and its kills were not read.",
                ))
        views.extend((*view, number) for view in board.views)
        next_seen = following.rows[0].timestamp_ms if following else None

        teams = board.teams(resolve_team)
        side = board.side(teams, side_colors, target)
        before, after = board.score_before, board.score_after
        previous_board = boards.get(number - 1)
        if before is None:
            before = (0, 0) if number == 1 else previous_board.score_after if previous_board else None
        after_next = following.score_before if following else None
        conflict = after is not None and after_next is not None and after != after_next
        after = None if conflict else after or after_next
        winner_index = _winner_index(before, after)
        winner = teams[winner_index] if teams and winner_index is not None else None

        start = board.live_start()
        end = board.round_end(before, after)
        live_play_ms = start.after.timestamp_ms if start else board.live_play_ms(end)

        def add(kind: RoundSignalKind, timestamp_ms: int, **facts: object) -> None:
            signals.append(RoundSignal(
                timestamp_ms, kind, SCOREBOARD_SOURCE, round_number=number, side=side, confidence=_CONFIDENCE, **facts,
            ))

        add(RoundSignalKind.IN_VIEW, board.rows[0].timestamp_ms, score=before)
        setup = next((row for row in board.rows if _in_setup(row)), None)
        if setup is not None and (live_play_ms is None or setup.timestamp_ms < live_play_ms):
            add(RoundSignalKind.SETUP, setup.timestamp_ms, score=before)
        if start is not None:
            add(RoundSignalKind.LIVE_START, live_play_ms, score=before)
        elif live_play_ms is not None:
            add(RoundSignalKind.LIVE_PLAY, live_play_ms, score=before)
        final = winner_index is not None and is_final_score(after)
        if end is not None:
            add(
                RoundSignalKind.FINAL_ROUND_OUTCOME if final else RoundSignalKind.ROUND_OUTCOME,
                end.after.timestamp_ms, score=after, winner=winner,
            )
        # A Round seen for less than the fusion window still needs separate first and last views.
        add(RoundSignalKind.LAST_VIEW, board.rows[-1].timestamp_ms, score=after, winner=winner)
        if final:
            signals.append(RoundSignal(
                (end.after if end else board.rows[-1]).timestamp_ms, RoundSignalKind.TERMINAL_SCORE,
                SCOREBOARD_SOURCE, score=after, confidence=_CONFIDENCE,
            ))

        first_ms, last_ms = board.rows[0].timestamp_ms, board.rows[-1].timestamp_ms
        if start is None:
            if board.restarted:
                reason = "The round clock starts more than once in this round, so its live start is unknown."
            else:
                since = max((row.timestamp_ms for row in board.rows if _in_setup(row)
                             and (live_play_ms is None or row.timestamp_ms < live_play_ms)), default=None)
                if since is None:
                    since = rounds[numbers[index - 1]][-1].timestamp_ms if index else start_ms
                until = live_play_ms if live_play_ms is not None else next_seen or end_ms
                reason = f"{_hidden(readings, since, until)}, so the moment this round went live is unknown."
            if live_play_ms is not None:
                reason += f" Kills before {_clock(live_play_ms)} were not counted."
            gaps.append(_gap("live_start_not_shown", number, first_ms, live_play_ms or last_ms, reason))
            if live_play_ms is None:
                gaps.append(_gap("live_play_not_shown", number, first_ms, last_ms,
                                 "The scoreboard never shows this round being played, so its kills were not read."))
        if end is None:
            since = board.last_score_ms(before) or last_ms
            until = board.first_score_ms(after) or next_seen or end_ms
            gaps.append(_gap("round_end_not_shown", number, since, until,
                             f"{_hidden(readings, since, until)}, so the moment this round ended is unknown."))
        if winner is None:
            gaps.append(_gap("winner_not_shown", number, last_ms, next_seen or end_ms, (
                "The scores shown during and after this round disagree, so its winner is unknown." if conflict
                else "The team names on the scoreboard could not be matched to the two teams, so the winner is unknown."
                if teams is None and winner_index is not None
                else "The score before and after this round is not shown clearly, so its winner is unknown.")))
        if side is None:
            gaps.append(_gap("side_not_shown", number, first_ms, last_ms,
                             "The scoreboard colors or team names are not clear, so the side is unknown."))
        play_from = live_play_ms if live_play_ms is not None else last_ms
        play_to = end.after.timestamp_ms if end else last_ms
        cuts = [
            (left[1], right[0]) for left, right in zip(board.views, board.views[1:])
            if left[1] >= play_from and right[0] <= play_to
        ]
        if cuts:
            spans = ", ".join(f"{_clock(a)} to {_clock(b)}" for a, b in cuts)
            gaps.append(_gap("view_interrupted", number, cuts[0][0], cuts[-1][1],
                             f"The scoreboard is not on screen during the round at {spans}. Kills there may be missing."))
    return ScoreboardTimeline(_intervals(views, start_ms, end_ms), tuple(signals), tuple(gaps))


def is_final_score(score: Score | None) -> bool:
    return score is not None and max(score) >= WINNING_SCORE and abs(score[0] - score[1]) >= WINNING_LEAD


class _Board:
    """The readings of one Round number, in order."""

    def __init__(self, number: int, rows: Sequence[HUDSignal]):
        self.number = number
        self.rows = tuple(rows)
        self.score_before = _agreed((row.score for row in rows if row.score and sum(row.score) == number - 1), 0)
        self.score_after = _agreed((row.score for row in rows if row.score and sum(row.score) == number), 0)
        self.views = self._views()
        self._starts = self._live_starts()

    @property
    def restarted(self) -> bool:
        return len(self._starts) > 1

    def live_start(self) -> _Edge | None:
        return self._starts[0] if len(self._starts) == 1 else None

    def round_end(self, before: Score | None, after: Score | None) -> _Edge | None:
        """The score change, when the old and the new score are both read close to it."""

        if before is None or after is None or _winner_index(before, after) is None:
            return None
        old = [row for row in self.rows if row.score == before]
        new = [row for row in self.rows if row.score == after]
        if not old or len(new) < MIN_READS or new[0].timestamp_ms < old[-1].timestamp_ms:
            return None
        edge = _Edge(old[-1], new[0])
        return edge if _span(edge) <= EDGE_MAX_GAP_MS else None

    def live_play_ms(self, end: _Edge | None) -> int | None:
        """The first reading that proves the barriers are down, when the start itself is hidden."""

        found = [row.timestamp_ms for row in self.rows if self._runs_live(row)][:1]
        bare: list[HUDSignal] = []
        for row in self.rows:
            bare = [*bare, row] if row.timer_seconds is None else []
            if len(bare) >= MIN_READS and row.timestamp_ms - bare[0].timestamp_ms >= NO_CLOCK_LIVE_MS:
                found.append(bare[0].timestamp_ms)
                break
        if end is not None:
            found.append(end.before.timestamp_ms)
        return min(found, default=None)

    def last_score_ms(self, score: Score | None) -> int | None:
        return max((row.timestamp_ms for row in self.rows if score and row.score == score), default=None)

    def first_score_ms(self, score: Score | None) -> int | None:
        return min((row.timestamp_ms for row in self.rows if score and row.score == score), default=None)

    def teams(self, resolve: Callable[[str], str | None]) -> tuple[str, str] | None:
        pairs = []
        for row in self.rows:
            left, right = (resolve(name) if name else None for name in (row.left_team_name, row.right_team_name))
            if left and right and left != right:
                pairs.append((left, right))
        return _agreed(pairs, MIN_AGREEMENT)

    def side(
        self, teams: tuple[str, str] | None, side_colors: Mapping[str, str], target: str
    ) -> RoundSide | None:
        by_color = {color: side for side, color in side_colors.items()}
        colors = _agreed(
            (
                (row.left_team_color, row.right_team_color)
                for row in self.rows
                if row.left_team_color and row.right_team_color
            ),
            MIN_AGREEMENT,
        )
        if teams is None or target not in teams or colors is None or colors[0] == colors[1]:
            return None
        return RoundSide(by_color[colors[teams.index(target)]])

    def _views(self) -> tuple[tuple[int, int], ...]:
        views: list[tuple[int, int]] = []
        for row in self.rows:
            if views and row.timestamp_ms - views[-1][1] <= VIEW_BRIDGE_MS:
                views[-1] = views[-1][0], row.timestamp_ms + 1
            else:
                views.append((row.timestamp_ms, row.timestamp_ms + 1))
        return tuple(views)

    def _live_starts(self) -> list[_Edge]:
        starts = []
        setup: HUDSignal | None = None
        for row in self.rows:
            if _in_setup(row):
                setup = row
            elif setup is not None and self._runs_live(row):
                edge = _Edge(setup, row)
                setup = None
                gap = _span(edge)
                if gap <= EDGE_MAX_GAP_MS and LIVE_CLOCK_S - row.timer_seconds <= gap / 1_000 + 1:
                    starts.append(edge)
        return starts

    def _runs_live(self, row: HUDSignal) -> bool:
        """Whether a clock above any setup clock counts down with another reading of it."""

        if row.timer_seconds is None or not 60 < row.timer_seconds <= LIVE_CLOCK_S:
            return False
        return any(
            other is not row
            and other.timer_seconds is not None
            and other.timer_seconds != row.timer_seconds
            and abs(other.timestamp_ms - row.timestamp_ms) <= CLOCK_SUPPORT_MS
            and abs(
                (row.timer_seconds - other.timer_seconds) - (other.timestamp_ms - row.timestamp_ms) / 1_000
            ) <= CLOCK_TOLERANCE_S
            for other in self.rows
        )


def _by_number(readings: Iterable[HUDSignal]) -> dict[int, list[HUDSignal]]:
    """Keep the heaviest run of readings whose Round number never falls.

    A misread number falls outside that run. A reading whose two scores add up to its Round
    number, or one less, is worth more than one that breaks this rule. A missed or misread number
    between two readings of one Round still shows that Round, so its clock and score count there.
    """

    shown = [row for row in readings if row.overlay_present]
    places = [index for index, row in enumerate(shown) if row.round_number is not None]
    rows = [shown[index] for index in places]
    best: dict[int, tuple[int, int]] = {}
    parents: list[int] = []
    for index, row in enumerate(rows):
        fits = row.score is not None and row.round_number - sum(row.score) in {0, 1}
        weight, parent = max(
            ((total, -at) for number, (total, at) in best.items() if number <= row.round_number),
            default=(0, 1),
        )
        parents.append(-parent)
        total = weight + (3 if fits else 1)
        if total > best.get(row.round_number, (0, 0))[0]:
            best[row.round_number] = total, index
    chain: list[int] = []
    cursor = max(best.values(), default=(0, -1))[1]
    while cursor >= 0:
        chain.append(cursor)
        cursor = parents[cursor]
    grouped: dict[int, list[int]] = {}
    for index in reversed(chain):
        grouped.setdefault(rows[index].round_number, []).append(places[index])
    return {
        number: shown[group[0] : group[-1] + 1] for number, group in grouped.items() if len(group) >= MIN_READS
    }


def _intervals(
    views: Sequence[tuple[int, int, int]], start_ms: int, end_ms: int
) -> tuple[BroadcastInterval, ...]:
    """Mark the live scoreboard's views, and leave everything between them unknown."""

    rows = []
    cursor = start_ms
    for start, end, number in sorted(views):
        if start > cursor:
            rows.append(BroadcastInterval(cursor, start, BroadcastState.UNKNOWN, 0.0, ("scoreboard_not_seen",)))
        rows.append(BroadcastInterval(
            start, end, BroadcastState.LIVE_OBSERVER_FEED, _CONFIDENCE, (f"scoreboard_round:{number}",)))
        cursor = end
    if cursor < end_ms:
        rows.append(BroadcastInterval(cursor, end_ms, BroadcastState.UNKNOWN, 0.0, ("scoreboard_not_seen",)))
    return tuple(rows)


def _in_setup(row: HUDSignal) -> bool:
    return row.timer_seconds is not None and row.timer_seconds <= SETUP_CLOCK_MAX_S


def _span(edge: _Edge) -> int:
    return edge.after.timestamp_ms - edge.before.timestamp_ms


def _winner_index(before: Score | None, after: Score | None) -> int | None:
    if before is None or after is None:
        return None
    return {(1, 0): 0, (0, 1): 1}.get((after[0] - before[0], after[1] - before[1]))


def _agreed(values: Iterable[_Value], share: float) -> _Value | None:
    counts = Counter(values)
    if not counts:
        return None
    (value, count), *rest = counts.most_common(2)
    if count < MIN_READS or count < share * counts.total() or (rest and rest[0][1] == count):
        return None
    return value


def _hidden(readings: Sequence[HUDSignal], since_ms: int, until_ms: int) -> str:
    between = [row for row in readings if since_ms < row.timestamp_ms < until_ms]
    span = f"from {_clock(since_ms)} to {_clock(until_ms)}"
    if any(row.overlay_present is None for row in between):
        return f"The scoreboard could not be read {span}"
    if any(row.overlay_present for row in between) or not between:
        return f"The scoreboard does not show it clearly {span}"
    return f"The scoreboard is not on screen {span}"


def _gap(code: str, number: int, start_ms: int, end_ms: int, message: str) -> CriticalAmbiguity:
    return CriticalAmbiguity(code, message, start_ms, max(start_ms + 1, end_ms), number)


def _clock(timestamp_ms: int) -> str:
    seconds = timestamp_ms // 1_000
    return f"{seconds // 3_600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
