"""Turn scoreboard readings into Round signals by the rules of the game.

A Round exists because its number was on the live scoreboard. Each start, end, winner and side
is stated only when the picture shows it. Everything else becomes a gap with a reason.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Collection, Hashable, Iterable, Mapping, Sequence, TypeVar

from .extraction.broadcast_signals import BroadcastInterval, BroadcastState
from .extraction.hud import HUDSignal
from .notices import NoticeKind
from .rounds import CriticalAmbiguity, RoundSide, RoundSignal, RoundSignalKind
from .scoreboard_maps import (
    CHANGE_SEEN_MS, CLOCK_TOLERANCE_S, LIVE_CLOCK_S, MAX_MISREAD_S, SETUP_CLOCK_MAX_S, VIEW_BRIDGE_MS, ShownMap, ShownMaps,
    are_different_teams, find_maps, is_final_score, only_this_map,
)


SCOREBOARD_ROUNDS_VERSION = "scoreboard-rounds@1.4"
SCOREBOARD_SOURCE = "scoreboard"

# After a Round, the clock counts down from less than this to the next one.
END_COUNTDOWN_S = 8
# Kills still count until the next buy phase.
AFTER_END_MS = 7_000

# How the recording is sampled and what counts as seen.
SAMPLE_MS = 1_000
EDGE_STEP_MS = 200
# An edge is known when readings on both sides of it are at most this far apart.
EDGE_MAX_GAP_MS = 1_000
MIN_READS = 2
MIN_AGREEMENT = 0.8
CLOCK_SUPPORT_MS = 10_000
# A recap keeps one scoreboard on screen for less than this.
MAX_RECAP_S = 60
# This long without a clock, a live scoreboard shows the planted Spike or the end of the Round.
NO_CLOCK_LIVE_MS = 3_000
_CONFIDENCE = 0.85
# Kills are sampled up to a second apart and seen twice, so one just before a cut can be missed too.
KILLS_MISSING = "Kills there or in the two seconds before may be missing."
# The reason for a map that was not read at all. It covers the kills too, so the app gives no second one.
NOTHING_READ = "no rounds or kills were read"

_Value = TypeVar("_Value", bound=Hashable)
Score = tuple[int, int]


@dataclass(frozen=True)
class ScoreboardTimeline:
    intervals: tuple[BroadcastInterval, ...]
    signals: tuple[RoundSignal, ...]
    gaps: tuple[CriticalAmbiguity, ...]
    # What is unknown about the map as a whole, in plain words.
    unknowns: tuple[str, ...] = ()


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
    match_teams: Collection[str],
    target: str,
    team_name: Callable[[str], str] = str,
) -> ScoreboardTimeline:
    """Read the Rounds of the one Map Game that `match_teams` played from ordered scoreboard readings.

    `team_name` gives the name of a team that notices show.
    """

    readings = [row for row in readings if start_ms <= row.timestamp_ms < end_ms]
    shown = find_maps(readings)
    chosen, unknowns = _choose_map(shown, resolve_team, match_teams)
    if chosen is None and shown.maps:
        return ScoreboardTimeline(_intervals((), start_ms, end_ms), (), (), unknowns)
    if chosen is not None:
        readings = only_this_map(readings, shown, chosen)
    doubtful = chosen.doubtful if chosen else {}
    rounds = _by_number(readings)
    absent = [row.timestamp_ms for row in readings if row.overlay_present is False]
    boards = {number: _Board(number, rows, absent) for number, rows in rounds.items()}
    shown_orders = {teams for board in boards.values() if (teams := board.teams(resolve_team))}
    # One order for the whole map, or none: a score with the wrong names is worse than one without.
    order = shown_orders.pop() if len(shown_orders) == 1 else None

    def say(score: Score) -> str:
        if order is None or target not in order:
            return f"{score[0]}-{score[1]} in the order on screen"
        place = order.index(target)
        return f"{team_name(target)} {score[place]}, {team_name(order[1 - place])} {score[1 - place]}"

    if chosen is not None:
        unknowns = _about_map(shown, chosen, say)
    signals: list[RoundSignal] = []
    gaps: list[CriticalAmbiguity] = []
    views: list[tuple[int, int, int]] = []
    numbers = sorted(boards)
    if numbers and numbers[0] > 1:
        unknowns = (_missing_start(boards, numbers[0], say), *unknowns)
    for index, number in enumerate(numbers):
        board = boards[number]
        following = boards.get(number + 1)
        if index and numbers[index - 1] != number - 1:
            previous = numbers[index - 1]
            since, until = rounds[previous][-1].timestamp_ms, board.rows[0].timestamp_ms
            for missing in range(previous + 1, number):
                gaps.append(_gap(
                    NoticeKind.ROUND_NOT_SHOWN, missing, since, until,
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
        if number - 1 in doubtful:
            before = None
        winner_index = _winner_index(before, after)
        winner = teams[winner_index] if teams and winner_index is not None else None

        start = board.live_start()
        # Two scores were read there, so the first of them may not be the end.
        end = None if doubtful.get(number) else board.round_end(before, after)
        new_score_ms = board.first_score_ms(after)
        if number in doubtful:
            after = winner_index = winner = None
        live_play_ms = start.after.timestamp_ms if start else board.live_play_ms(end)

        def add(kind: RoundSignalKind, timestamp_ms: int, **facts: object) -> None:
            signals.append(RoundSignal(
                timestamp_ms, kind, SCOREBOARD_SOURCE, round_number=number, side=side, confidence=_CONFIDENCE, **facts,
            ))

        add(RoundSignalKind.IN_VIEW, board.rows[0].timestamp_ms, score=before)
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
        previous_ms = rounds[numbers[index - 1]][-1].timestamp_ms if index else start_ms
        if board.restarted and live_play_ms is not None:
            gaps.append(_gap(NoticeKind.ROUND_RESTARTED, number, first_ms, live_play_ms, (
                "This round was restarted. Only play after its last start counts, "
                f"so kills before {_moment(live_play_ms)} were not counted.")))
        if start is None:
            since = max((row.timestamp_ms for row in board.rows if _in_setup(row)
                         and (live_play_ms is None or row.timestamp_ms < live_play_ms)), default=None)
            if since is None:
                since = previous_ms
            until = live_play_ms if live_play_ms is not None else next_seen or end_ms
            reason = f"{_hidden(readings, since, until)}, so the moment this round went live is unknown."
            if live_play_ms is not None and not board.restarted:
                reason += f" Kills before {_moment(live_play_ms)} were not counted."
            gaps.append(_gap(NoticeKind.START_UNKNOWN, number, first_ms, live_play_ms or last_ms, reason))
            if live_play_ms is None:
                gaps.append(_gap(NoticeKind.PLAY_NOT_SHOWN, number, first_ms, last_ms,
                                 "The scoreboard never shows this round being played, so its kills were not read."))
        if end is None:
            unscored_ms = last_ms if new_score_ms is None else first_ms if first_ms < new_score_ms else previous_ms
            since = board.last_score_ms(before) or unscored_ms
            until = new_score_ms or next_seen or end_ms
            since, until = sorted((since, until))
            reason = f"{_hidden(readings, since, until)}, so the moment this round ended is unknown."
            if _left_screen(absent, last_ms, until):
                reason += f" {KILLS_MISSING}"
            gaps.append(_gap(NoticeKind.END_UNKNOWN, number, since, until, reason))
        ended_ms = end.after.timestamp_ms if end else new_score_ms
        if ended_ms is not None:
            # Until the end is known, every cut between two views is one during play, reported below.
            exits = [until - 1 for _since, until in (board.views if end else board.views[-1:])]
            shown = [row.timestamp_ms for row in (*board.rows, *(following.rows if following else ()))]
            away = []
            for left_ms in exits:
                back_ms = min((ms for ms in shown if ms > left_ms), default=end_ms)
                if ended_ms <= left_ms < ended_ms + AFTER_END_MS and _left_screen(absent, left_ms, back_ms):
                    away.append((left_ms, min(back_ms, ended_ms + AFTER_END_MS)))
            if away:
                gaps.append(_gap(NoticeKind.AFTER_END, number, away[0][0], away[-1][1], (
                    f"The scoreboard is not on screen right after this round, from {_spans(away)}. {KILLS_MISSING}")))
        if winner is None:
            gaps.append(_gap(NoticeKind.WINNER_UNKNOWN, number, last_ms, next_seen or end_ms, (
                f"The new score after this round {_doubt(doubtful[number], say)}, so its winner is unknown." if number in doubtful
                else "The scores shown during and after this round disagree, so its winner is unknown." if conflict
                else "The team names on the scoreboard could not be matched to the two teams, so the winner is unknown."
                if teams is None and winner_index is not None
                else "The score before and after this round is not shown clearly, so its winner is unknown.")))
        if side is None:
            gaps.append(_gap(NoticeKind.SIDE_UNKNOWN, number, first_ms, last_ms,
                             "The scoreboard colors or team names are not clear, so the side is unknown."))
        play_from = live_play_ms if live_play_ms is not None else last_ms
        play_to = end.after.timestamp_ms if end else last_ms
        cuts = [
            (left[1], right[0]) for left, right in zip(board.views, board.views[1:])
            if left[1] >= play_from and right[0] <= play_to
        ]
        if cuts:
            gaps.append(_gap(NoticeKind.VIEW_INTERRUPTED, number, cuts[0][0], cuts[-1][1],
                             f"The scoreboard is not on screen during the round at {_spans(cuts)}. {KILLS_MISSING}"))
    return ScoreboardTimeline(_intervals(views, start_ms, end_ms), tuple(signals), tuple(gaps), unknowns)


def _missing_start(boards: Mapping[int, _Board], first: int, say: Callable[[Score], str]) -> str:
    """Say which Rounds were played before the first one that was read."""

    row = next((row for number in sorted(boards) for row in boards[number].rows
                if row.score and row.score in (boards[number].score_before, boards[number].score_after)), None)
    known = (f"score read is {say(row.score)}, at {_clock(row.timestamp_ms)}" if row else
             f"round read is round {first}, at {_clock(boards[first].rows[0].timestamp_ms)}")
    missing = "Round 1 was" if first == 2 else f"Rounds 1 {'and' if first == 3 else 'to'} {first - 1} were"
    return f"The first {known}. {missing} played before that, but not shown in this recording, or could not be read."


def _doubt(other: Score | None, say: Callable[[Score], str]) -> str:
    if other is None:
        return "was read for only a few seconds, and no later score confirms it"
    return f"was also read as {say(other)}, and no later score settles which is right"


def _choose_map(
    shown: ShownMaps, resolve: Callable[[str], str | None], teams: Collection[str]
) -> tuple[ShownMap | None, tuple[str, ...]]:
    """Pick the map these two teams played, or say why none can be picked."""

    played = [row for row in shown.maps if row.names and {resolve(name) for name in row.names} == set(teams)]
    possible = [
        row for row in shown.maps
        if row in played or not any(are_different_teams(row.names, other.names) for other in played)
    ]
    spans = _spans((row.start_ms, row.end_ms) for row in shown.maps)
    if len(possible) != 1:
        if not possible:
            return None, ()
        return None, (
            f"This recording shows {len(shown.maps)} maps: {spans}. The app cannot tell which of them is the one to "
            f"read, so {NOTHING_READ}. Cut the recording so that it holds only that map, and analyze it again.",
        )
    return possible[0], ()


def _about_map(shown: ShownMaps, chosen: ShownMap, say: Callable[[Score], str]) -> tuple[str, ...]:
    """Say what is unknown about the map that was picked."""

    unknowns = []
    if len(shown.maps) > 1:
        spans = _spans((row.start_ms, row.end_ms) for row in shown.maps)
        unknowns.append(
            f"This recording shows {len(shown.maps)} maps: {spans}. "
            f"Only the one from {_spans([(chosen.start_ms, chosen.end_ms)])} is between these two teams, so only it was read."
        )
    openings = [span for span in shown.openings if span[0] > chosen.end_ms]
    if openings:
        unknowns.append(f"Another map starts in this recording, from {_spans(openings)}. It was not read.")
    last = chosen.last_scored
    other = chosen.doubtful.get(sum(last.score)) if last else None
    if other is not None:
        unknowns.append(
            f"The last score was read as {say(last.score)} and as {say(other)}. The scoreboard "
            "does not settle which is right, so the recording does not show who won the last round."
        )
    if last is not None and not is_final_score(last.score) and not is_final_score(other):
        unknowns.append(
            f"The last score read is {say(last.score)}, at {_clock(last.last_ms)}. That is not a final "
            "score, so the map is not finished in this recording, or its end is not shown."
        )
    before = next((row for row in reversed(chosen.standings) if row.score and row.score != last.score), None) if last else None
    if before is not None and other is None:
        change_seen = last.first_ms - before.last_ms <= CHANGE_SEEN_MS
        if last.seconds <= (MAX_MISREAD_S if change_seen else MAX_RECAP_S):
            unknowns.append(
                f"The last score, {say(last.score)}, was read for only {last.seconds} "
                f"second{'s' if last.seconds > 1 else ''}. If it was misread or is from an earlier map, "
                "the last round ended differently."
            )
    return tuple(unknowns)


class _Board:
    """The readings of one Round number, in order."""

    def __init__(self, number: int, rows: Sequence[HUDSignal], absent: Sequence[int]):
        self.number = number
        self.rows = tuple(rows)
        self.score_before = _agreed((row.score for row in rows if row.score and sum(row.score) == number - 1), 0)
        self.score_after = _agreed((row.score for row in rows if row.score and sum(row.score) == number), 0)
        self.views = self._views(absent)
        self._played = self._before_the_new_score()
        # The first moment that can belong to the last start, when the round was restarted.
        self._restart_ms = self._last_restart_ms()

    @property
    def restarted(self) -> bool:
        return self._restart_ms is not None

    def live_start(self) -> _Edge | None:
        """The barrier drop. Play before a restart does not count, so the last start is the one."""

        return next((edge for edge in self._live_starts() if edge.after.timestamp_ms >= (self._restart_ms or 0)), None)

    def round_end(self, before: Score | None, after: Score | None) -> _Edge | None:
        """The score change, when the old and the new score are both read close to it."""

        if before is None or after is None or _winner_index(before, after) is None:
            return None
        old = [row for row in self.rows if row.score == before]
        new = [row for row in self.rows if row.score == after]
        if not old or len(new) < MIN_READS or new[0].timestamp_ms < old[-1].timestamp_ms:
            return None
        edge = _Edge(old[-1], new[0])
        return edge if _span(edge) <= EDGE_MAX_GAP_MS and not self._clock_denies(edge) else None

    def _clock_denies(self, end: _Edge) -> bool:
        """Whether the live clock ran on under the new score, so that this score was misread."""

        clocks = [row for row in self.rows if row.timer_seconds is not None]
        live = max((row for row in clocks if row.timestamp_ms <= end.before.timestamp_ms
                    and row.timer_seconds > END_COUNTDOWN_S), key=lambda row: row.timestamp_ms, default=None)
        if live is None:
            return False

        def expected(row: HUDSignal) -> float:
            return live.timer_seconds - (row.timestamp_ms - live.timestamp_ms) / 1_000

        return any(
            row.timer_seconds > END_COUNTDOWN_S and abs(row.timer_seconds - expected(row)) <= CLOCK_TOLERANCE_S
            for row in clocks if row.timestamp_ms - end.after.timestamp_ms > EDGE_MAX_GAP_MS
        )

    def live_play_ms(self, end: _Edge | None) -> int | None:
        """The first reading that proves the barriers are down, when the start itself is hidden."""

        rows = [row for row in self.rows if row.timestamp_ms >= (self._restart_ms or 0)]
        found = [row.timestamp_ms for row in rows if self._runs_live(row)][:1]
        bare: list[HUDSignal] = []
        no_clock_ms = None
        played_until_ms = self._played[-1].timestamp_ms if self._played else 0
        for row in rows:
            bare = [*bare, row] if row.timer_seconds is None else []
            if row.timestamp_ms <= played_until_ms and self._ticks(row):
                # A clock never comes back once the Spike is planted, so the board was only paused.
                no_clock_ms = None
            elif (
                no_clock_ms is None
                and len(bare) >= MIN_READS
                and row.timestamp_ms - bare[0].timestamp_ms >= NO_CLOCK_LIVE_MS
            ):
                no_clock_ms = bare[0].timestamp_ms
        if no_clock_ms is not None:
            found.append(no_clock_ms)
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

    def _views(self, absent: Sequence[int]) -> tuple[tuple[int, int], ...]:
        views: list[tuple[int, int]] = []
        for row in self.rows:
            if views and not _left_screen(absent, views[-1][1] - 1, row.timestamp_ms):
                views[-1] = views[-1][0], row.timestamp_ms + 1
            else:
                views.append((row.timestamp_ms, row.timestamp_ms + 1))
        return tuple(views)

    def _before_the_new_score(self) -> tuple[HUDSignal, ...]:
        """The readings up to the end of the round. A replay after it can show an old scoreboard."""

        scored = [row for row in self.rows if row.score]
        ended_ms = next((
            row.timestamp_ms for row, following in zip(scored, scored[1:])
            if row.score == following.score == self.score_after
        ), None)
        return tuple(row for row in self.rows if ended_ms is None or row.timestamp_ms < ended_ms)

    def _last_restart_ms(self) -> int | None:
        """Find a live clock that must have started after an earlier live reading."""

        restart_ms = previous_ms = None
        for row in self._played:
            if not self._runs_live(row):
                continue
            began_ms = row.timestamp_ms - (LIVE_CLOCK_S - row.timer_seconds) * 1_000 - round(CLOCK_TOLERANCE_S * 1_000)
            if previous_ms is not None and began_ms > previous_ms:
                restart_ms = began_ms
            previous_ms = row.timestamp_ms
        return restart_ms

    def _live_starts(self) -> list[_Edge]:
        starts = []
        setup: HUDSignal | None = None
        for row in self._played:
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
        """Whether a clock above any setup clock counts down."""

        return row.timer_seconds is not None and 60 < row.timer_seconds <= LIVE_CLOCK_S and self._ticks(row)

    def _ticks(self, row: HUDSignal) -> bool:
        """Whether another reading shows the same clock counting down."""

        return row.timer_seconds is not None and any(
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


def _left_screen(absent: Sequence[int], since_ms: int, until_ms: int) -> bool:
    """Whether the scoreboard went away between two readings that show it."""

    following = bisect_right(absent, since_ms)
    return until_ms - since_ms > VIEW_BRIDGE_MS or following < len(absent) and absent[following] < until_ms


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


def _gap(kind: NoticeKind, number: int, start_ms: int, end_ms: int, message: str) -> CriticalAmbiguity:
    return CriticalAmbiguity(kind.value, message, start_ms, max(start_ms + 1, end_ms), number)


def _clock(timestamp_ms: int) -> str:
    seconds = timestamp_ms // 1_000
    return f"{seconds // 3_600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def _spans(spans: Iterable[tuple[int, int]]) -> str:
    return ", ".join(f"{_clock(since)} to {_clock(until)}" for since, until in spans)


def _moment(timestamp_ms: int) -> str:
    return f"{_clock(timestamp_ms)}.{timestamp_ms % 1_000:03d}"
