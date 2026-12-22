"""One Map Game at a time: overtime, replays, other matches and several maps in generated readings."""

from __future__ import annotations

import random
import unittest
from dataclasses import replace

from tests.test_scoreboard_rounds import COLORS, absent, board, hide
from wayfinder.extraction.broadcast_signals import BroadcastState
from wayfinder.rounds import RoundSignalKind
from wayfinder.scoreboard_maps import MAP_SECONDS, OVERTIME_LABEL, find_maps
from wayfinder.scoreboard_rounds import read_timeline


OURS, THEIRS = ("AAA", "BBB"), ("CCC", "DDD")
SETUP_S, AFTER_S = 28, 8


def left_color(number):
    return "red" if number <= 12 or number > 24 and number % 2 else "green"


def shown(second, number, score, clock, *, names=OURS):
    """A scoreboard as broadcast: in overtime its label holds no number."""

    row = board(second, number, score, clock, left=left_color(number), names=names)
    return replace(row, round_number=None, evidence=(OVERTIME_LABEL,)) if number > 24 else row


def play(second, winners, *, first=1, score=(0, 0), live_s=lambda: 40, names=OURS):
    """Play Rounds one after another. The label changes 8 s after the score does, as in real broadcasts."""

    rows, truth = [], {}
    for number, winner in enumerate(winners, first):
        after = (score[0] + (winner == 0), score[1] + (winner == 1))
        live = live_s()
        clocks = [SETUP_S - 1 - i for i in range(SETUP_S)] + [99 - i for i in range(live)]
        rows += [shown(second + i, number, score, clock, names=names) for i, clock in enumerate(clocks)]
        start, end = second + SETUP_S, second + SETUP_S + live
        rows += [shown(end + i, number, after, None, names=names) for i in range(AFTER_S)]
        truth[number] = (start * 1_000, end * 1_000, score, after, ("alpha", "beta")[winner],
                         "attack" if left_color(number) == "red" else "defense")
        second, score = end + AFTER_S, after
    return rows, truth


def whole_map(rng, overtime=False):
    """The winners of a finished map."""

    if overtime:
        winners = [0, 1] * 12
        rng.shuffle(winners)
        for _tie in range(rng.randint(0, 3)):
            winners += rng.choice(([0, 1], [1, 0]))
        return winners + [rng.randint(0, 1)] * 2
    winner = rng.randint(0, 1)
    winners = [winner] * 12 + [1 - winner] * rng.randint(0, 11)
    rng.shuffle(winners)
    return winners + [winner]


def timeline(rows):
    rows = sorted(rows, key=lambda row: row.timestamp_ms)
    return read_timeline(
        rows, start_ms=0, end_ms=rows[-1].timestamp_ms + 1_000, side_colors=COLORS,
        resolve_team={"AAA": "alpha", "BBB": "beta"}.get, match_teams=("alpha", "beta"), target="alpha",
    )


def read(rows):
    found = timeline(rows)
    rounds = {}
    for signal in found.signals:
        if signal.round_number is not None:
            rounds.setdefault(signal.round_number, {})[signal.kind] = signal
    facts = {}
    for number, kinds in rounds.items():
        start = kinds.get(RoundSignalKind.LIVE_START)
        end = kinds.get(RoundSignalKind.ROUND_OUTCOME) or kinds.get(RoundSignalKind.FINAL_ROUND_OUTCOME)
        first, last = kinds[RoundSignalKind.IN_VIEW], kinds[RoundSignalKind.LAST_VIEW]
        facts[number] = (start and start.timestamp_ms, end and end.timestamp_ms, first.score, last.score,
                         last.winner, last.side and last.side.value)
    return facts, found


def end_of(rows):
    return rows[-1].timestamp_ms // 1_000 + 1


TWELVE_ALL = [0, 1] * 12


class OvertimeTests(unittest.TestCase):
    def test_overtime_rounds_are_numbered_from_the_score(self):
        rows, truth = play(0, TWELVE_ALL + [0, 1, 1, 1])
        facts, found = read(rows)
        self.assertEqual(truth, facts)
        self.assertEqual((), found.unknowns)
        self.assertEqual([], [gap.code for gap in found.gaps])

    def test_a_broadcast_that_keeps_numbering_its_overtime_rounds_is_read_too(self):
        rows, truth = play(0, whole_map(random.Random(3), overtime=True))
        number = {row.timestamp_ms: n for n, (start, end, *_rest) in truth.items()
                  for row in rows if start - SETUP_S * 1_000 <= row.timestamp_ms < end + AFTER_S * 1_000}
        numbered = [replace(row, round_number=number[row.timestamp_ms], evidence=()) for row in rows]
        self.assertEqual(truth, read(numbered)[0])

    def test_an_unread_score_in_overtime_invents_no_round(self):
        rows, truth = play(0, TWELVE_ALL + [0, 1, 1, 1])
        unread = [replace(row, left_score=None, right_score=None) if row.evidence else row for row in rows]
        facts, _found = read(unread)
        self.assertEqual(list(range(1, 25)), sorted(facts))
        # A few unread seconds inside a Round change nothing.
        start, end = truth[26][0], truth[26][1]
        some = [replace(row, left_score=None, right_score=None) if start < row.timestamp_ms < end - 3_000 else row for row in rows]
        self.assertEqual(truth, read(some)[0])

    def test_a_scoreboard_that_returns_with_a_new_score_starts_no_round_by_itself(self):
        rows, truth = play(0, TWELVE_ALL + [0, 1, 1, 1])
        end = truth[25][1] // 1_000
        facts, _found = read(hide(rows, end - 10, end + 4))
        self.assertEqual(truth[26], facts[26])
        self.assertIsNone(facts[25][1])
        self.assertEqual(((12, 12), (13, 12), "alpha"), facts[25][2:5])

    def test_a_file_that_starts_in_overtime_is_read(self):
        rows, truth = play(0, TWELVE_ALL + [0, 1, 1, 1])
        facts, _found = read([row for row in rows if row.timestamp_ms >= truth[25][1] + 9_000])
        self.assertEqual({number: truth[number] for number in (26, 27, 28)}, facts)


class OneMapTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.truth = play(200, [0, 1] * 7 + [0] * 6)
        self.end = end_of(self.rows)

    def test_nothing_shown_after_the_map_changes_it(self):
        later = {
            "another match at round 22": [board(self.end + 60 + i, 22, (12, 9), 80 - i, names=THEIRS) for i in range(5)],
            "another match at the same score": [board(self.end + 60 + i, 20, (13, 7), 80 - i, names=THEIRS) for i in range(9)],
            "an old round again": [shown(self.end + 60 + i, 6, (3, 2), 80 - i) for i in range(30)],
            "an earlier match of these teams": [shown(self.end + 60 + i, 24, (12, 11), 80 - i) for i in range(50)],
            "a number without a score": [shown(self.end + 60 + i, 21, None, 80 - i) for i in range(20)],
        }
        for name, rows in later.items():
            for cut in (0, 9):
                with self.subTest(name, cut=cut):
                    # Without its last seconds the map has no final score to stop at.
                    if cut and name in {"an earlier match of these teams", "a number without a score"}:
                        continue
                    facts, _found = read(self.rows[: len(self.rows) - cut] + rows)
                    self.assertEqual(sorted(self.truth), sorted(facts))
                    if not cut:
                        self.assertEqual(self.truth, facts)

    def test_nothing_shown_before_the_map_changes_it(self):
        for name, rows in {
            "another match": [board(20 + i, 11, (5, 5), 80 - i, names=THEIRS) for i in range(20)],
            "an earlier match of these teams": [shown(20 + i, 24, (12, 11), 80 - i) for i in range(50)],
        }.items():
            with self.subTest(name):
                self.assertEqual(self.truth, read(rows + self.rows)[0])

    def test_an_old_round_shown_during_the_map_changes_nothing(self):
        pause = self.truth[10][1] // 1_000 + AFTER_S
        later = [replace(row, timestamp_ms=row.timestamp_ms + 60_000) if row.timestamp_ms >= pause * 1_000 else row for row in self.rows]
        old = [shown(pause + 5 + i, 4, (2, 1), 70 - i) for i in range(40)]
        facts, found = read(later + [absent(pause + i) for i in range(5)] + old + [absent(pause + 45 + i) for i in range(15)])
        self.assertEqual(sorted(self.truth), sorted(facts))
        self.assertEqual([row[2:] for row in self.truth.values()], [row[2:] for row in facts.values()])
        live = [row for row in found.intervals if row.state == BroadcastState.LIVE_OBSERVER_FEED]
        self.assertFalse(any(row.start_ms < (pause + 45) * 1_000 and row.end_ms > (pause + 5) * 1_000 for row in live))

    def test_another_match_at_the_very_same_score_is_left_out(self):
        pause = self.truth[10][0] // 1_000 - SETUP_S + 5
        rows = [board(row.timestamp_ms // 1_000, 10, row.score, 70, names=THEIRS)
                if pause <= row.timestamp_ms // 1_000 < pause + 9 else row for row in self.rows]
        facts, found = read(rows)
        self.assertEqual(self.truth, facts)
        self.assertFalse(any(row.state == BroadcastState.LIVE_OBSERVER_FEED and row.start_ms < (pause + 9) * 1_000
                             and row.end_ms > pause * 1_000 for row in found.intervals))

    def test_a_name_read_as_one_letter_does_not_cut_the_map(self):
        rows, truth = play(0, whole_map(random.Random(5)))
        last = end_of(rows) - 60
        rows = [replace(row, left_team_name="H") if last < row.timestamp_ms / 1_000 < last + 20 else row for row in rows]
        self.assertEqual(truth, read(rows)[0])

    def test_a_file_that_starts_in_the_middle_of_a_map_is_read(self):
        rows = [row for row in self.rows if row.timestamp_ms >= self.truth[8][0] - SETUP_S * 1_000]
        self.assertEqual({number: row for number, row in self.truth.items() if number >= 8}, read(rows)[0])

    def test_a_map_of_other_teams_in_the_same_file_is_named_and_left_out(self):
        other, _truth = play(self.end + 100, [1, 0] * 9 + [1] * 4, names=THEIRS)
        facts, found = read(self.rows + other)
        self.assertEqual(self.truth, facts)
        said, = found.unknowns
        self.assertIn("This recording shows 2 maps: 0:03:20 to 0:28:", said)
        self.assertIn("between these two teams, so only it was read", said)

    def test_two_maps_of_the_same_teams_are_refused_with_their_times(self):
        for cut in (0, 9):
            with self.subTest(cut=cut):
                other, _truth = play(self.end + 100, [1, 0] * 9 + [1] * 4)
                facts, found = read(self.rows[: len(self.rows) - cut] + other)
                self.assertEqual(({}, ()), (facts, found.gaps))
                said, = found.unknowns
                self.assertIn("shows 2 maps: 0:03:20 to 0:28:", said)
                self.assertIn("no rounds or kills were read. Cut the recording", said)

    def test_the_start_of_the_next_map_is_named_and_not_read(self):
        other, _truth = play(self.end + 80, [1])
        facts, found = read(self.rows + other)
        self.assertEqual(self.truth, facts)
        self.assertEqual(1, len(found.unknowns))
        self.assertIn("Another map starts in this recording", found.unknowns[0])

    def test_an_unfinished_map_is_said_to_be_unfinished(self):
        rows, _truth = play(0, [0, 1, 0])
        _facts, found = read(rows)
        said, = found.unknowns
        self.assertIn(f"The last score read is 2-1, at 0:03:{rows[-1].timestamp_ms // 1_000 - 180:02d}. That is not a final", said)
        self.assertEqual((), read(self.rows)[1].unknowns)

    def test_twelve_twelve_and_a_lead_of_one_in_overtime_are_unfinished(self):
        for more in ([], [0], [0, 1, 1]):
            with self.subTest(more=more):
                self.assertIn("not a final score", read(play(0, TWELVE_ALL + more)[0])[1].unknowns[0])


class RandomBroadcastTests(unittest.TestCase):
    """Whole broadcasts whose truth is known. No stated fact may be wrong, and no Round may be lost or added."""

    def broadcast(self, rng):
        overtime = rng.random() < 0.5
        winners = whole_map(rng, overtime)
        rows, truth, others, second, score = [], {}, [], rng.randint(0, 100), (0, 0)

        def other(score, names, number=None):
            nonlocal second
            seconds = rng.randint(3, 55)
            second += rng.randint(3, 20)
            number = number or sum(score) + 1
            rows.extend(shown(second + i, number, score, 80 - i, names=names) for i in range(seconds))
            others.append((second * 1_000, (second + seconds) * 1_000))
            second += seconds + rng.randint(3, 20)

        def any_score():
            high = rng.randint(0, 12)
            return rng.sample([high, rng.randint(0, 12)], 2)

        for _index in range(rng.randint(0, 2)):
            before = tuple(any_score())
            # These teams at 0-0 just before their map starts at 0-0 cannot be told apart from it.
            other(before, THEIRS if before == (0, 0) else rng.choice((OURS, THEIRS)))
        for number, winner in enumerate(winners, 1):
            played, facts = play(second, [winner], first=number, score=score, live_s=lambda: rng.randint(15, 60))
            rows += played
            truth.update(facts)
            second, score = end_of(played), facts[number][3]
            if rng.random() < 0.15 and number < len(winners):
                if rng.random() < 0.5:
                    other(tuple(any_score()), THEIRS)
                elif number > 1:
                    # An old Round of this map again.
                    old = rng.randint(1, number - 1)
                    other(truth[old][2], OURS, old)
        for _index in range(rng.randint(0, 3)):
            other(tuple(any_score()), rng.choice((OURS, THEIRS)))
        return rows, truth, others, second

    def spoil(self, rng, rows):
        """Misread or miss single pictures, as text recognition does."""

        spoiled = []
        for row in rows:
            if rng.random() < 0.02:
                row = rng.choice((
                    lambda row: replace(row, left_score=None, right_score=None),
                    lambda row: replace(row, left_score=rng.randint(0, 13)),
                    lambda row: replace(row, round_number=None),
                    lambda row: replace(row, timer_seconds=None),
                    lambda row: replace(row, left_team_name=None),
                ))(row)
            spoiled.append(row)
        return spoiled

    def check(self, seed):
        rng = random.Random(seed)
        rows, truth, others, second = self.broadcast(rng)
        second_map = rng.choice((None, None, THEIRS, OURS))
        if second_map:
            more, _truth = play(second + 90, whole_map(rng), names=second_map)
            rows += more
        if rng.random() < 0.5:
            rows = self.spoil(rng, rows)
        facts, found = read(rows)
        if second_map == OURS:
            self.assertEqual({}, facts)
            self.assertIn("shows 2 maps", found.unknowns[0])
            return
        self.assertEqual(list(truth), sorted(facts))
        for number, stated in facts.items():
            for place, (value, true) in enumerate(zip(stated, truth[number], strict=True)):
                if place < 2 and value is not None:
                    self.assertAlmostEqual(true, value, delta=2_000, msg=f"round {number}")
                elif value is not None:
                    self.assertEqual(true, value, f"round {number}")
        live = [row for row in found.intervals if row.state == BroadcastState.LIVE_OBSERVER_FEED]
        for start, end in others:
            self.assertFalse(any(row.start_ms < end and row.end_ms > start for row in live), (start, end))
        self.assertEqual(second_map is not None, any("shows 2 maps" in text for text in found.unknowns))
        self.assertFalse(any("not a final score" in text for text in found.unknowns))

    def test_random_broadcasts(self):
        for seed in range(60):
            with self.subTest(seed=seed):
                self.check(seed)

    def test_a_short_view_is_never_a_map_of_its_own_beside_a_long_one(self):
        rows, _truth = play(0, [0, 1] * 5)
        extra = [shown(end_of(rows) + 30 + i, 4, (2, 1), 70 - i) for i in range(MAP_SECONDS - 80)]
        self.assertEqual(1, len(find_maps(rows + extra).maps))


if __name__ == "__main__":
    unittest.main()
