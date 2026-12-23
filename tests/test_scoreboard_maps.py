"""One Map Game at a time: overtime, replays, other matches and several maps in generated readings."""

from __future__ import annotations

import random
import re
import unittest
from dataclasses import replace

from tests.test_scoreboard_rounds import COLORS, absent, board, hide
from wayfinder.extraction.broadcast_signals import BroadcastState
from wayfinder.rounds import RoundSignalKind
from wayfinder.scoreboard_maps import MAP_SECONDS, OVERTIME_LABEL, WINNING_LEAD, WINNING_SCORE, find_maps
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


def misread(rows, second, seconds, score):
    """The scoreboard stays, and only its score is read wrongly, the same way each time."""

    return [replace(row, left_score=score[0], right_score=score[1])
            if second <= row.timestamp_ms // 1_000 < second + seconds else row for row in rows]


def paused(rows, second, view):
    """Stop the broadcast of the map at this second to show something else, ten seconds after and before the map."""

    length = len(view) + 20
    moved = [replace(row, timestamp_ms=row.timestamp_ms + length * 1_000) if row.timestamp_ms >= second * 1_000 else row
             for row in rows]
    gone = [absent(second + i) for i in (*range(10), *range(length - 10, length))]
    return moved + gone + [replace(row, timestamp_ms=(second + 10 + i) * 1_000) for i, row in enumerate(view)]


def end_of(rows):
    return rows[-1].timestamp_ms // 1_000 + 1


TWELVE_ALL = [0, 1] * 12


class MissingStartTests(unittest.TestCase):
    """A recording that starts after round 1."""

    def test_the_rounds_before_the_first_one_read_are_named_once(self):
        for first, score, missing in ((2, (0, 1), "Round 1 was"), (3, (1, 1), "Rounds 1 and 2 were"), (4, (2, 1), "Rounds 1 to 3 were")):
            with self.subTest(first=first):
                rows, truth = play(5, [0, 1], first=first, score=score)
                facts, found = read(rows)
                self.assertEqual(truth, facts)
                said, *others = found.unknowns
                self.assertEqual(said, f"The first score read is alpha {score[0]}, beta {score[1]}, at 0:00:05. {missing} played before that, "
                                       "but not shown in this recording, or could not be read.")
                # The end has its own notice.
                self.assertIn("The last score read is", others[0])
                self.assertFalse([text for text in others if "The first" in text])
                self.assertEqual((), found.gaps)

    def test_a_recording_that_starts_after_a_round_names_only_the_rounds_before_it(self):
        rows, _truth = play(0, [0, 1], first=3, score=(1, 1))
        facts, found = read(rows[SETUP_S + 40:])
        self.assertEqual([3, 4], sorted(facts))
        self.assertIn("The first score read is alpha 2, beta 1, at 0:01:08. Rounds 1 and 2 were played before that", found.unknowns[0])

    def test_a_score_names_its_teams_or_says_that_it_is_in_the_order_on_screen(self):
        rows, _truth = play(0, [0, 1], first=4, score=(2, 1))
        nameless = [replace(row, left_team_name=None, right_team_name=None) for row in rows]
        # Only names as alike as these can change places without looking like the start of another map.
        alike = [replace(row, left_team_name=names[0], right_team_name=names[1]) for row in rows
                 for names in [("KOI A", "KOI B")[::-1 if row.round_number == 5 else 1]]]
        full = {"alpha": "Paper Rex", "beta": "KRÜ Visa"}
        for name, shown_rows, target, first, last in (
            ("left", rows, "alpha", "Paper Rex 2, KRÜ Visa 1", "Paper Rex 3, KRÜ Visa 2"),
            ("right", rows, "beta", "KRÜ Visa 1, Paper Rex 2", "KRÜ Visa 2, Paper Rex 3"),
            ("no names", nameless, "alpha", "2-1 in the order on screen", "3-2 in the order on screen"),
            ("the teams change places", alike, "alpha", "2-1 in the order on screen", "3-2 in the order on screen"),
        ):
            with self.subTest(name):
                found = read_timeline(
                    shown_rows, start_ms=0, end_ms=rows[-1].timestamp_ms + 1_000, side_colors=COLORS, team_name=full.get,
                    resolve_team={"AAA": "alpha", "BBB": "beta", "KOI A": "alpha", "KOI B": "beta"}.get, match_teams=("alpha", "beta"), target=target)
                self.assertIn(f"The first score read is {first}, at ", found.unknowns[0])
                self.assertIn(f"The last score read is {last}, at ", " ".join(found.unknowns[1:]))

    def test_without_any_score_the_first_round_is_named(self):
        rows, _truth = play(0, [0, 1], first=4, score=(2, 1))
        _facts, found = read([replace(row, left_score=None, right_score=None) for row in rows])
        self.assertIn("The first round read is round 4, at 0:00:00. Rounds 1 to 3 were played before that", found.unknowns[0])

    def test_a_recording_from_round_1_says_nothing_about_its_start(self):
        for rows in (play(0, [0, 1])[0], play(0, TWELVE_ALL + [0, 0])[0], play(0, [0, 1])[0][SETUP_S + 40:]):
            self.assertFalse([text for text in read(rows)[1].unknowns if "The first" in text])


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

    def test_names_misread_right_before_the_end_of_a_round_do_not_hide_it(self):
        end = self.truth[10][1]
        rows = [replace(row, left_team_name="XQZ", right_team_name="WVK") if end - 4_000 <= row.timestamp_ms < end else row
                for row in self.rows]
        self.assertEqual(self.truth, read(rows)[0])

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
        self.assertIn(f"The last score read is alpha 2, beta 1, at 0:03:{rows[-1].timestamp_ms // 1_000 - 180:02d}. That is not a final", said)
        self.assertEqual((), read(self.rows)[1].unknowns)

    def test_twelve_twelve_and_a_lead_of_one_in_overtime_are_unfinished(self):
        for more in ([], [0], [0, 1, 1]):
            with self.subTest(more=more):
                self.assertIn("not a final score", read(play(0, TWELVE_ALL + more)[0])[1].unknowns[0])


class WrongScoreTests(unittest.TestCase):
    """A score that is not this map's, misread or from a recap of the same teams, and the true score comes back."""

    def setUp(self):
        # 6-4 after round 10, 12-8 after round 20, 13-9 at the end.
        self.rows, self.truth = play(5, [0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0])

    def assert_facts(self, rows, hidden=()):
        """Every fact is right, but for the moments the break moved. Return the reading."""

        facts, found = read(rows)
        self.assertEqual({number: row[2:] for number, row in self.truth.items()}, {number: row[2:] for number, row in facts.items()})
        self.assertEqual((), found.unknowns)
        return facts, found

    def test_a_misread_score_changes_nothing(self):
        for number, score in ((2, (2, 0)), (11, (7, 4)), (21, (13, 8)), (15, (8, 7)), (15, (9, 6))):
            for seconds in range(1, 6):
                with self.subTest(number=number, score=score, seconds=seconds):
                    start = self.truth[number][0] // 1_000 + 10
                    facts, found = self.assert_facts(misread(self.rows, start, seconds, score))
                    self.assertEqual(self.truth, facts)
                    self.assertEqual((), found.gaps)

    def test_a_score_misread_as_the_round_goes_live_after_a_recap_of_the_same_score_changes_nothing(self):
        view = [shown(i, 11, (6, 4), 80 - i) for i in range(17)]
        moved = len(view) + 20
        rows = paused(self.rows, self.truth[10][1] // 1_000 + AFTER_S, view)
        start, end = (moment + moved * 1_000 for moment in self.truth[11][:2])
        for score in ((7, 4), (6, 5)):
            with self.subTest(score=score):
                facts, _found = self.assert_facts(misread(rows, start // 1_000, 3, score))
                self.assertEqual((start, end), facts[11][:2])

    def test_a_replay_after_a_long_round_with_a_misread_score_changes_nothing(self):
        # Once the score was misread, the clock left is too low to show by itself that the round was live.
        rows, truth = play(5, [0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0], live_s=lambda: 62)
        end = truth[11][1] // 1_000
        view = [shown(i, 11, (6, 4), 80 - i) for i in range(24)]
        facts, found = read(paused(misread(rows, end - 10, 4, (6, 5)), end + AFTER_S, view))
        self.assertEqual(truth[11], facts[11])
        live = [row for row in found.intervals if row.state == BroadcastState.LIVE_OBSERVER_FEED]
        self.assertFalse(any(row.start_ms < (end + 42) * 1_000 and row.end_ms > (end + 18) * 1_000 for row in live))

    def test_a_recap_at_the_same_clock_after_a_score_misread_up_to_the_end_is_left_out(self):
        # The next score was read 5 seconds early. The clock of the recap goes on where the clock was before that.
        end = self.truth[11][1] // 1_000
        clock = next(row.timer_seconds for row in self.rows if row.timestamp_ms == (end - 6) * 1_000)
        view = [shown(i, 11, (6, 4), clock - i) for i in range(30)]
        _facts, found = self.assert_facts(paused(misread(self.rows, end - 5, 5, self.truth[11][3]), end + AFTER_S, view))
        live = [row for row in found.intervals if row.state == BroadcastState.LIVE_OBSERVER_FEED]
        self.assertFalse(any(row.start_ms < (end + 48) * 1_000 and row.end_ms > (end + 18) * 1_000 for row in live))

    def test_a_misread_overtime_score_changes_nothing(self):
        rows, truth = play(0, TWELVE_ALL + [0, 1, 1, 0, 0, 0])
        for number, score in ((25, (13, 12)), (26, (14, 12)), (27, (14, 13)), (30, (16, 14))):
            with self.subTest(number=number):
                self.assertEqual(truth, read(misread(rows, truth[number][0] // 1_000 + 10, 3, score))[0])

    def test_a_recap_of_the_same_teams_between_rounds_changes_nothing(self):
        for number, score, seconds in (
            (21, (13, 9), 6), (11, (7, 5), 6), (2, (2, 1), 6), (20, (13, 8), 50), (11, (7, 5), 50),  # ahead
            (21, (12, 9), 6), (11, (6, 5), 40),  # the same score
            (21, (12, 8), 50), (11, (6, 4), 50), (11, (2, 1), 50),  # behind
        ):
            with self.subTest(number=number, score=score, seconds=seconds):
                view = [shown(i, sum(score) + 1, score, 80 - i) for i in range(seconds)]
                _facts, found = self.assert_facts(paused(self.rows, self.truth[number][1] // 1_000 + AFTER_S, view))
                self.assertEqual([], [gap.code for gap in found.gaps if gap.round_number not in {number, number + 1}])

    def test_the_same_recap_before_and_after_a_short_round_changes_nothing(self):
        # Round 12 starts at 7-4, after 7-3. The recap shows 6-4, which this map never had, on both sides of it.
        rows, truth = play(5, [0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1], live_s=lambda: 15)
        for number in (12, 11):
            view = [shown(i, 11, (6, 4), 80 - i) for i in range(6)]
            rows = paused(rows, truth[number][1] // 1_000 + AFTER_S, view)
        facts, _found = read(rows)
        self.assertEqual({number: row[2:] for number, row in truth.items()}, {number: row[2:] for number, row in facts.items()})

    def test_a_round_between_the_same_recap_is_kept_when_its_clock_or_label_is_not_read_well(self):
        # The recap shows a score this map never had. In overtime the label has no number that could tell.
        normal, overtime = [0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1], TWELVE_ALL + [0, 1, 1, 1]
        for name, winners, number, recap, clock, old_label in (
            ("no clock", normal, 12, (6, 4), False, range(0)),
            ("no clock, and the label changes late", normal, 12, (6, 4), False, range(3)),
            ("no clock, and the last label is misread", normal, 12, (6, 4), False, range(SETUP_S + 14, SETUP_S + 15)),
            ("the label is misread", normal, 12, (6, 4), True, range(SETUP_S + 15)),
            ("no clock in overtime", overtime, 26, (13, 11), False, range(0)),
        ):
            with self.subTest(name):
                rows, truth = play(5, winners, live_s=lambda: 15)
                start, end = truth[number][0] - SETUP_S * 1_000, truth[number][1]
                rows = [replace(row, timer_seconds=row.timer_seconds if clock else None,
                                round_number=number - 1 if (row.timestamp_ms - start) // 1_000 in old_label else row.round_number)
                        if start <= row.timestamp_ms < end else row for row in rows]
                for at in (number, number - 1):
                    view = [shown(i, sum(recap) + 1, recap, 80 - i) for i in range(6)]
                    rows = paused(rows, truth[at][1] // 1_000 + AFTER_S, view)
                facts, _found = read(rows)
                self.assertIn(number, facts)
                if len(old_label) < SETUP_S:
                    self.assertEqual({n: row[2:] for n, row in truth.items()}, {n: row[2:] for n, row in facts.items()})

    def test_an_earlier_view_of_the_next_score_does_not_let_a_misread_through(self):
        # 7-4 is misread in round 11, at 6-4, after the plant. The scoreboard showed 7-4 before: in another match, in
        # an earlier map of these teams, or in a recap that hid the end of round 10.
        start, end, before = self.truth[11][0] // 1_000, self.truth[11][1] // 1_000, self.truth[10][1] // 1_000
        planted = [replace(row, timer_seconds=None) if start + 5 <= row.timestamp_ms // 1_000 < end else row for row in self.rows]
        rows, longer = ([replace(row, timestamp_ms=row.timestamp_ms + 60_000) for row in misread(planted, start + 10, seconds, (7, 4))]
                        for seconds in (3, 8))
        cut = [replace(row, timestamp_ms=row.timestamp_ms + 30_000) if row.timestamp_ms >= (before + 60 + AFTER_S) * 1_000 else row
               for row in rows if not before + 58 <= row.timestamp_ms // 1_000 < before + 60 + AFTER_S]
        for name, views, played, moved in (
            ("another match", [shown(20 + i, 12, (7, 4), 80 - i, names=THEIRS) for i in range(12)], rows, 60),
            ("an earlier map", [shown(20 + i, 12, (7, 4), 80 - i) for i in range(12)], rows, 60),
            ("a longer misread", [shown(20 + i, 12, (7, 4), 80 - i) for i in range(12)], longer, 60),
            ("a recap right before", [shown(before + 66 + i, 12, (7, 4), 80 - i) for i in range(18)], cut, 90),
        ):
            with self.subTest(name):
                facts, found = read(views + played)
                self.assertEqual((self.truth[11][0] + moved * 1_000, None, *self.truth[11][2:]), facts[11])
                self.assertIn(("round_end_not_shown", 11), [(gap.code, gap.round_number) for gap in found.gaps])

    def test_a_long_misread_after_a_view_of_the_same_score_does_not_end_the_round_there(self):
        # 6-5 is misread for 8 seconds in round 11, at 6-4. Right before the round, 6-5 was shown in a recap or another match.
        start, end, before = self.truth[11][0] // 1_000, self.truth[11][1] // 1_000, self.truth[10][1] // 1_000
        view = [shown(i, 12, (6, 5), 80 - i) for i in range(15)]
        moved = (len(view) + 20) * 1_000
        for planted_at in (start + 7, start + 12):
            rows = [replace(row, timer_seconds=None) if planted_at <= row.timestamp_ms // 1_000 < end else row for row in self.rows]
            rows = misread(rows, start + 10, 8, (6, 5))
            for names in (OURS, THEIRS):
                for hidden_s in (0, 9):
                    with self.subTest(planted_at=planted_at - start, names=names, hidden_s=hidden_s):
                        other = [replace(row, left_team_name=names[0], right_team_name=names[1]) for row in view]
                        facts, found = read(paused(hide(rows, before + AFTER_S - hidden_s, before + AFTER_S), before + AFTER_S, other))
                        self.assertEqual((self.truth[11][0] + moved, None, *self.truth[11][2:]), facts[11])
                        self.assertIn(("round_end_not_shown", 11), [(gap.code, gap.round_number) for gap in found.gaps])

    def test_a_failed_reading_inside_a_misread_does_not_end_the_round_there(self):
        # 7-4 is read once, then nothing, then three times more. The Spike is planted, so no clock tells.
        rows, truth = play(5, [0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1])
        start, end = truth[11][0] // 1_000, truth[11][1] // 1_000
        planted = [replace(row, timer_seconds=None) if start + 10 <= row.timestamp_ms // 1_000 < end else row for row in rows]
        failed = [replace(row, left_score=None, right_score=None) if row.timestamp_ms == (end - 12) * 1_000 else row
                  for row in misread(planted, end - 13, 5, (7, 4))]
        facts, found = read(failed)
        self.assertEqual({**truth, 11: (truth[11][0], None, *truth[11][2:])}, facts)
        self.assertEqual([("round_end_not_shown", 11)], [(gap.code, gap.round_number) for gap in found.gaps])

    def test_an_earlier_view_of_a_score_misread_in_the_last_round_does_not_end_the_map_there(self):
        # The last round ends 13-9. 12-10 is misread for 3 seconds after the plant, and another match was shown at 12-10.
        end = self.truth[22][1] // 1_000
        planted = [replace(row, timer_seconds=None) if end - 25 <= row.timestamp_ms // 1_000 < end else row for row in self.rows]
        rows = [replace(row, timestamp_ms=row.timestamp_ms + 60_000) for row in misread(planted, end - 7, 3, (12, 10))]
        facts, found = read([shown(20 + i, 23, (12, 10), 80 - i, names=THEIRS) for i in range(12)] + rows)
        self.assertEqual(((13, 9), "alpha"), facts[22][3:5])
        self.assertNotIn("not a final score", " ".join(found.unknowns))

    def test_a_score_that_comes_back_without_a_clock_leaves_only_the_end_unknown(self):
        # After the plant no clock tells whether 7-4 was misread, or 6-4 was replayed after the round had ended.
        rows, truth = play(5, [0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1])
        planted = [replace(row, timer_seconds=None) if truth[11][0] + 10_000 <= row.timestamp_ms < truth[11][1] else row for row in rows]
        facts, found = read(misread(planted, truth[11][0] // 1_000 + 25, 3, (7, 4)))
        self.assertEqual({**truth, 11: (truth[11][0], None, *truth[11][2:])}, facts)
        self.assertEqual([("round_end_not_shown", 11)], [(gap.code, gap.round_number) for gap in found.gaps])

    def test_the_next_score_under_a_running_clock_is_not_the_end(self):
        end = self.truth[11][1] // 1_000
        facts, found = self.assert_facts(misread(self.rows, end - 4, 4, self.truth[11][3]))
        self.assertIsNone(facts[11][1])
        self.assertEqual([("round_end_not_shown", 11)], [(gap.code, gap.round_number) for gap in found.gaps])

    def test_a_last_score_read_for_a_moment_is_named(self):
        # Nothing after it can tell whether the score is right.
        live = [row for row in self.rows if row.timestamp_ms < self.truth[21][1]]
        _facts, found = read(misread(live, self.truth[21][1] // 1_000 - 3, 3, (13, 8)))
        self.assertIn("The last score, alpha 13, beta 8, was read for only 3 seconds. If it was misread", " ".join(found.unknowns))

    def test_a_last_score_misread_up_to_the_end_names_no_wrong_winner(self):
        # The last round ends 13-9, but 12-10 is read right before its end.
        end = self.truth[22][1] // 1_000
        planted = [replace(row, timer_seconds=None) if end - 25 <= row.timestamp_ms // 1_000 < end else row for row in self.rows]
        for rows in (self.rows, planted):
            for final_s in (3, 7, 20):
                final = [replace(rows[-1], timestamp_ms=(end + i) * 1_000) for i in range(final_s)]
                for wrong_s in (2, 5, 6, 12):
                    with self.subTest(planted=rows is planted, final_s=final_s, wrong_s=wrong_s):
                        live = [row for row in rows if row.timestamp_ms < end * 1_000]
                        facts, found = read(misread(live, end - wrong_s, wrong_s, (12, 10)) + final)
                        # No misread ever lasted longer than 5 seconds, so a longer true score settles it.
                        known = wrong_s <= 5 < final_s
                        self.assertEqual("alpha" if known else None, facts[22][4])
                        self.assertEqual(known, "winner_not_shown" not in [gap.code for gap in found.gaps])
                        self.assertEqual(known, "so the recording does not show who won the last round" not in " ".join(found.unknowns))
                        # One of the two scores is final, so nothing says that the map is not finished.
                        self.assertNotIn("not a final score", " ".join(found.unknowns))

    def test_a_last_score_misread_before_the_scoreboard_leaves_names_no_wrong_winner(self):
        # 12-10 is misread up to the end, the scoreboard leaves, and comes back with the true 13-9.
        end = self.truth[22][1] // 1_000
        for wrong_s in (2, 5, 8):
            rows = misread(self.rows, end - wrong_s, wrong_s, (12, 10))
            for gone_s in (1, 3, 6):
                for final_s in (4, 15):
                    with self.subTest(wrong_s=wrong_s, gone_s=gone_s, final_s=final_s):
                        final = [replace(rows[-1], timestamp_ms=(end + gone_s + i) * 1_000) for i in range(final_s)]
                        gone = [absent(end + i) for i in range(gone_s)]
                        facts, found = read([row for row in rows if row.timestamp_ms < end * 1_000] + gone + final)
                        said = "so the recording does not show who won the last round" in " ".join(found.unknowns)
                        self.assertIn((facts[22][4], said), ((None, True), ("alpha", False)))

    def test_two_last_scores_that_are_not_final_keep_the_map_unfinished(self):
        end = self.truth[11][1] // 1_000
        live = [row for row in self.rows if row.timestamp_ms < (end + 4) * 1_000]
        _facts, found = read(misread(live, end - 6, 6, (7, 4)))
        self.assertEqual(2, len(found.unknowns))
        self.assertIn("The last score was read as", found.unknowns[0])
        self.assertIn("so the map is not finished in this recording", found.unknowns[1])

    def test_a_final_score_misread_at_the_very_end_leaves_the_winner_unknown(self):
        facts, found = read(misread(self.rows, end_of(self.rows) - 3, 3, (12, 10)))
        self.assertIsNone(facts[22][4])
        said, = found.unknowns
        self.assertIn("The last score was read as alpha 13, beta 9 and as alpha 12, beta 10.", said)

    def test_another_match_at_the_other_possible_score_right_after_the_end_leaves_the_winner_known(self):
        # The map ends 13-9, and another match is shown at 12-10.
        end = self.truth[22][1]
        unnamed = [replace(row, left_team_name=None) if row.timestamp_ms >= end else row for row in self.rows]
        for rows in (self.rows, unnamed):
            for wait in (0, 1, 5):
                with self.subTest(named=rows is self.rows, wait=wait):
                    other = [shown(end_of(rows) + wait + i, 23, (12, 10), 80 - i, names=THEIRS) for i in range(9)]
                    facts, found = read(rows + other)
                    self.assertEqual(((13, 9), "alpha"), facts[22][3:5])
                    self.assertEqual((), found.unknowns)

    def test_a_misread_name_in_the_final_view_does_not_settle_a_misread_last_score(self):
        # 12-10 is misread up to the end. The true 13-9 follows, with one team name misread.
        end = self.truth[22][1]
        for wrong_s in (3, 8):
            for gone_s in (0, 3):
                with self.subTest(wrong_s=wrong_s, gone_s=gone_s):
                    rows = [replace(row, left_team_name="XQZ") if row.timestamp_ms >= end else row
                            for row in misread(self.rows, end // 1_000 - wrong_s, wrong_s, (12, 10))]
                    facts, found = read(hide(rows, end // 1_000, end // 1_000 + gone_s))
                    self.assertIsNone(facts[22][4])
                    self.assertIn("so the recording does not show who won the last round", " ".join(found.unknowns))

    def test_a_brief_new_score_before_hidden_rounds_names_no_winner(self):
        # It is 6-5 after round 11. The scoreboard comes back in round 14 at 8-5, which fits 7-4 after round 11 too.
        end, back = self.truth[11][1] // 1_000, self.truth[14][0] // 1_000
        for score, first, cut in (((7, 4), end - 5, end), ((6, 5), end, end + 4)):
            with self.subTest(score=score):
                rows = [row for row in self.rows if not cut <= row.timestamp_ms // 1_000 < back]
                facts, found = read(misread(rows, first, 5, score))
                self.assertIsNone(facts[11][4])
                self.assertIn("was read for only a few seconds, and no later score confirms it",
                              " ".join(gap.message for gap in found.gaps if gap.round_number == 11))
                self.assertEqual({}, {n: row[4] for n, row in facts.items() if row[4] not in (None, self.truth[n][4])})

    def test_a_later_score_that_leaves_one_way_only_names_the_winner(self):
        # 5-4 after round 9 is up for 4 seconds. Round 11 starts at 6-4, which does not fit 4-5 after round 9.
        end, back = self.truth[9][1] // 1_000, self.truth[11][0] // 1_000
        facts, _found = read([row for row in self.rows if not end + 4 <= row.timestamp_ms // 1_000 < back])
        self.assertEqual("alpha", facts[9][4])

    def test_a_long_misread_before_the_end_does_not_hide_a_winner_that_the_next_round_shows(self):
        end = self.truth[11][1] // 1_000
        self.assert_facts(misread(self.rows, end - 8, 8, (7, 4)))

    def test_a_doubtful_score_does_not_decide_the_next_round(self):
        # 7-4 was read for 12 seconds and the true 6-5 for 4. Of round 12 only the end is seen, and then 7-5.
        end, next_end = self.truth[11][1] // 1_000, self.truth[12][1] // 1_000
        rows = [replace(row, timer_seconds=None) if end - 25 <= row.timestamp_ms // 1_000 < end else row for row in self.rows
                if not end + 4 <= row.timestamp_ms // 1_000 < next_end - 5]
        rows = [replace(row, left_score=None, right_score=None) if next_end - 5 <= row.timestamp_ms // 1_000 < next_end else row
                for row in misread(rows, end - 12, 12, (7, 4))]
        facts, _found = read(rows)
        self.assertEqual((None, None), (facts[11][4], facts[12][4]))

    def test_the_old_score_seen_once_after_the_new_one_leaves_the_end_unknown(self):
        # The Spike is planted, so no clock tells which reading of the next score was the first true one.
        end = self.truth[11][1] // 1_000
        planted = [replace(row, timer_seconds=None) if end - 25 <= row.timestamp_ms // 1_000 < end else row for row in self.rows]
        for seconds in (2, 3, 5):
            with self.subTest(seconds=seconds):
                facts, found = self.assert_facts(misread(planted, end - 1 - seconds, seconds, self.truth[11][3]))
                self.assertIsNone(facts[11][1])
                self.assertEqual([("round_end_not_shown", 11)], [(gap.code, gap.round_number) for gap in found.gaps])

    def test_a_notice_about_an_unseen_old_score_names_its_times_in_order(self):
        start, end = self.truth[11][0] // 1_000 - SETUP_S, self.truth[11][1] // 1_000
        unread = [replace(row, left_score=None, right_score=None)
                  if start <= row.timestamp_ms // 1_000 < end else row for row in self.rows]
        for name, rows in (("unread", unread), ("hidden", hide(self.rows, start, end))):
            with self.subTest(name):
                message, = (gap.message for gap in read(rows)[1].gaps if gap.code == "round_end_not_shown")
                since, until = re.search(r"from ([\d:]+) to ([\d:]+)", message).groups()
                self.assertLess(since, until)

    def test_a_short_view_long_after_an_unfinished_map_adds_no_round(self):
        rows, truth = play(5, [0, 1] * 4)
        for wait, score in ((320, (5, 4)), (200, (6, 5)), (600, (7, 7))):
            for seconds in (6, 50):
                with self.subTest(wait=wait, score=score, seconds=seconds):
                    view = [shown(end_of(rows) + wait + i, sum(score) + 1, score, 80 - i) for i in range(seconds)]
                    self.assertEqual(sorted(truth), sorted(read(rows + view)[0]))

    def test_a_recap_one_round_ahead_after_an_unfinished_map_is_named(self):
        rows = [row for row in self.rows if row.timestamp_ms < self.truth[20][1] + AFTER_S * 1_000]
        _facts, found = read(rows + [shown(end_of(rows) + 20 + i, 21, (13, 8), None) for i in range(20)])
        self.assertIn("The last score, alpha 13, beta 8, was read for only 20 seconds. If it was misread or is from an earlier map",
                      " ".join(found.unknowns))

    def test_a_final_score_makes_no_other_round_however_long_it_stays(self):
        for winners in ([0, 1] * 7 + [0] * 6, TWELVE_ALL + [0, 0], TWELVE_ALL + [0, 1, 1, 1]):
            rows, truth = play(0, winners)
            last, final = len(winners), truth[len(winners)][3]
            for seconds in (5, 12, 14, 30, 100):
                for label in (last, last + 1):
                    with self.subTest(final=final, seconds=seconds, label=label):
                        # The label may already count another round.
                        board_again = [replace(rows[-1], timestamp_ms=(end_of(rows) + i) * 1_000,
                                               round_number=label if last <= 24 else None) for i in range(seconds)]
                        facts, found = read(rows + board_again)
                        self.assertEqual(truth, facts)
                        self.assertEqual(((), ()), (found.unknowns, found.gaps))


class RandomBroadcastTests(unittest.TestCase):
    """Whole broadcasts whose truth is known. No stated fact may be wrong, and no Round may be lost or added."""

    def broadcast(self, rng):
        overtime = rng.random() < 0.5
        winners = whole_map(rng, overtime)
        rows, truth, others, second, score = [], {}, [], rng.randint(0, 100), (0, 0)
        # A recap of these teams at the very score of this map cannot be told apart from it.
        now = None

        def other(score, names, number=None):
            nonlocal second
            seconds = rng.randint(3, 55)
            second += rng.randint(3, 20)
            number = number or sum(score) + 1
            rows.extend(shown(second + i, number, score, 80 - i, names=names) for i in range(seconds))
            if (names, score) != (OURS, now):
                others.append((second * 1_000, (second + seconds) * 1_000))
            second += seconds + rng.randint(3, 20)

        def near(score):
            """What an earlier map of these teams can show: a little ahead, behind, or the very same."""

            while True:
                other = tuple(max(0, one + rng.randint(-2, 2)) for one in score)
                if max(other) <= WINNING_SCORE or min(other) >= WINNING_SCORE - 1 and abs(other[0] - other[1]) <= WINNING_LEAD:
                    return other

        def any_score():
            high = rng.randint(0, 12)
            return rng.sample([high, rng.randint(0, 12)], 2)

        for _index in range(rng.randint(0, 2)):
            before = tuple(any_score())
            # These teams at 0-0 just before their map starts at 0-0 cannot be told apart from it.
            other(before, THEIRS if before == (0, 0) else rng.choice((OURS, THEIRS)))
        for number, winner in enumerate(winners, 1):
            wrong = None
            if rng.random() < (0.3 if number == len(winners) else 0.05):
                wrong = score[0] + (add := rng.randint(0, 1)), score[1] + 1 - add
                if number > 1 and rng.random() < 0.5:
                    # The score that will be misread was on screen before, in another match or an earlier map.
                    other(wrong, rng.choice((OURS, THEIRS)))
            played, facts = play(second, [winner], first=number, score=score, live_s=lambda: rng.randint(15, 60))
            start, end = facts[number][0] // 1_000, facts[number][1] // 1_000
            if wrong:
                # The same wrong score for some seconds, up to the end of the Round at most.
                seconds = rng.randint(1, 5)
                first = rng.randint(start, end - seconds)
                played = misread(played, first, seconds, wrong)
                if first + seconds < end and rng.random() < 0.5:
                    # No clock tells that the Round went on, when the Spike is planted. Nobody can do that in 10 seconds.
                    planted = rng.randint(start + 10, max(start + 10, first))
                    played = [replace(row, timer_seconds=None) if planted <= row.timestamp_ms // 1_000 < end else row for row in played]
            if number == len(winners) and rng.random() < 0.3:
                # The scoreboard leaves for some seconds before it shows the final score.
                back = end + rng.randint(1, 6)
                played = [row for row in played if not end <= row.timestamp_ms // 1_000 < back]
            rows += played
            truth.update(facts)
            second, score = end_of(played), facts[number][3]
            if number == len(winners):
                # The final score stays for up to half a minute, and the label may count one more Round.
                label = number + (number < 24 and rng.random() < 0.5)
                rows += [replace(played[-1], timestamp_ms=(second + i) * 1_000, round_number=label if number <= 24 else None)
                         for i in range(rng.randint(0, 22))]
                second = end_of(rows)
            if rng.random() < 0.15 and number < len(winners):
                now, kind = score, rng.randint(0, 2)
                if kind == 0:
                    other(tuple(any_score()), THEIRS)
                elif kind == 1:
                    other(near(score), OURS)
                elif number > 1:
                    # An old Round of this map again.
                    old = rng.randint(1, number - 1)
                    other(truth[old][2], OURS, old)
                now = None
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
        for gap in found.gaps:
            for since, until in re.findall(r"([\d:]+) to ([\d:]+)", gap.message):
                self.assertLessEqual(since, until, gap.message)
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
