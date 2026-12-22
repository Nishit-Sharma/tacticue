"""Rounds read from generated scoreboard readings, by the rules of the game."""

from __future__ import annotations

import json
import re
import unittest

from wayfinder.extraction.hud import HUDSignal
from wayfinder.rounds import RoundSide, RoundSignalKind
from wayfinder.scoreboard_rounds import EDGE_STEP_MS, edge_timestamps, is_final_score, read_timeline


COLORS = {"attack": "red", "defense": "green"}
SETUP_S, LIVE_S, AFTER_S = 10, 20, 5
ROUND_S = SETUP_S + LIVE_S + AFTER_S


def board(second, number, score, clock, *, left="red", names=("AAA", "BBB")):
    return HUDSignal(
        round(second * 1_000), overlay_present=True, overlay_layout="test", round_number=number,
        left_score=score[0] if score else None, right_score=score[1] if score else None, timer_seconds=clock,
        left_team_name=names[0], right_team_name=names[1],
        left_team_color=left, right_team_color="green" if left == "red" else "red", confidence=0.85,
    )


def absent(second):
    return HUDSignal(round(second * 1_000), overlay_present=False)


def play(second, winners, *, left="red", first=1, score=(0, 0)):
    """One reading a second: setup clock to 0:00, live clock from 1:39, then the new score."""

    rows = []
    for number, winner in enumerate(winners, first):
        after = (score[0] + (winner == 0), score[1] + (winner == 1))
        side = left(number) if callable(left) else left
        rows += [board(second + i, number, score, SETUP_S - 1 - i, left=side) for i in range(SETUP_S)]
        rows += [board(second + SETUP_S + i, number, score, 99 - i, left=side) for i in range(LIVE_S)]
        rows += [board(second + SETUP_S + LIVE_S + i, number, after, None, left=side) for i in range(AFTER_S)]
        second, score = second + ROUND_S, after
    return rows


def read(rows, *, target="alpha"):
    rows = sorted(rows, key=lambda row: row.timestamp_ms)
    timeline = read_timeline(
        rows, start_ms=0, end_ms=rows[-1].timestamp_ms + 1_000, side_colors=COLORS,
        resolve_team={"AAA": "alpha", "BBB": "beta"}.get,
        match_teams=("alpha", "beta"), target=target,
    )
    rounds = {}
    for signal in timeline.signals:
        if signal.round_number is not None:
            rounds.setdefault(signal.round_number, {})[signal.kind] = signal
    gaps = {}
    for gap in timeline.gaps:
        gaps.setdefault(gap.round_number, {})[gap.code] = gap.message
    return rounds, gaps


def replace(rows, start, end, make):
    return [make(row) if start <= row.timestamp_ms / 1_000 < end else row for row in rows]


def hide(rows, start, end):
    return replace(rows, start, end, lambda row: absent(row.timestamp_ms / 1_000))


def seconds(clock):
    hours, minutes, rest = clock.split(":")
    return int(hours) * 3_600 + int(minutes) * 60 + float(rest)


def says_kills_are_missing(gap):
    """The spans in seconds, written in the notice, in which it says that kills may be missing."""

    if "were not read" in gap.message:
        return [(gap.start_ms / 1_000, gap.end_ms / 1_000)]
    if before := re.search(r"ills before ([\d:.]+) were not counted", gap.message):
        return [(0, seconds(before[1]))]
    if "may be missing" in gap.message:
        return [(seconds(since), seconds(until)) for since, until in re.findall(r"([\d:]+) to ([\d:]+)", gap.message)]
    return []


class ScoreboardRoundsTest(unittest.TestCase):
    def test_reads_number_edges_score_winner_and_side(self):
        rounds, gaps = read(play(0, [0, 1]))
        self.assertEqual([1, 2], sorted(rounds))
        self.assertEqual({}, gaps)
        self.assertEqual(10_000, rounds[1][RoundSignalKind.LIVE_START].timestamp_ms)
        end = rounds[2][RoundSignalKind.ROUND_OUTCOME]
        self.assertEqual((65_000, (1, 1), "beta", RoundSide.ATTACK), (end.timestamp_ms, end.score, end.winner, end.side))

    def test_a_replay_a_break_and_a_timeout_make_no_round(self):
        rows = play(0, [0]) + [absent(35 + i) for i in range(40)]
        # A timeout keeps the scoreboard on screen in setup with a clock of its own.
        rows += [board(75 + i, 2, (1, 0), 45 - i) for i in range(30)]
        rounds, gaps = read(rows + play(105, [1], first=2, score=(1, 0)))
        self.assertEqual([1, 2], sorted(rounds))
        self.assertEqual(115_000, rounds[2][RoundSignalKind.LIVE_START].timestamp_ms)
        # The replay begins while kills still count.
        self.assertEqual({1: ["after_end_not_shown"]}, {number: list(found) for number, found in gaps.items()})

    def test_a_hidden_start_is_unknown_and_says_why(self):
        rounds, gaps = read(hide(play(0, [0]), 6, 15))
        self.assertNotIn(RoundSignalKind.LIVE_START, rounds[1])
        self.assertEqual(15_000, rounds[1][RoundSignalKind.LIVE_PLAY].timestamp_ms)
        self.assertEqual(["live_start_not_shown"], list(gaps[1]))
        self.assertIn("not on screen from 0:00:05 to 0:00:15", gaps[1]["live_start_not_shown"])

    def test_a_hidden_end_is_unknown_and_the_next_score_names_the_winner(self):
        rounds, gaps = read(hide(play(0, [1, 0]), 25, 38))
        self.assertNotIn(RoundSignalKind.ROUND_OUTCOME, rounds[1])
        last = rounds[1][RoundSignalKind.LAST_VIEW]
        self.assertEqual(((0, 1), "beta"), (last.score, last.winner))
        self.assertEqual(["round_end_not_shown"], list(gaps[1]))
        self.assertIn("may be missing", gaps[1]["round_end_not_shown"])

    def test_an_unread_score_on_a_shown_scoreboard_hides_no_kill(self):
        rows = replace(play(0, [1, 0]), 27, 33, lambda row: board(row.timestamp_ms / 1_000, 1, None, row.timer_seconds))
        _rounds, gaps = read(rows)
        self.assertNotIn("may be missing", gaps[1]["round_end_not_shown"])

    def test_a_scoreboard_that_leaves_right_after_the_end_is_reported(self):
        rows = play(0, [0]) + [absent(35 + i) for i in range(10)] + play(45, [1], first=2, score=(1, 0))
        _rounds, gaps = read(hide(rows, 32, 35))
        self.assertEqual(["after_end_not_shown"], list(gaps[1]))
        self.assertIn("from 0:00:31 to 0:00:37. Kills there", gaps[1]["after_end_not_shown"])

    def test_a_scoreboard_that_leaves_while_kills_still_count_is_reported(self):
        for last_seen, reported in ((34, True), (36, True), (37, False), (40, False)):
            with self.subTest(last_seen=last_seen):
                rows = play(0, [0]) + [board(second, 1, (1, 0), None) for second in range(35, last_seen + 1)]
                rows += [absent(second) for second in range(last_seen + 1, 60)] + play(60, [1], first=2, score=(1, 0))
                _rounds, gaps = read(rows)
                self.assertEqual(reported, "after_end_not_shown" in gaps.get(1, {}))

    def test_every_hidden_moment_in_which_kills_count_is_reported_exactly_once(self):
        """Every cut, and every two short cuts near the end, of a round that is live from 10 s and won at 30 s."""

        whole = play(0, [0]) + [board(35 + i, 1, (1, 0), None) for i in range(5)] + play(40, [1], first=2, score=(1, 0))
        cuts = [((start, end),) for start in range(10, 39) for end in range(start + 1, 41)]
        short = [(start, start + length) for start in range(26, 38) for length in (1, 2, 3)]
        cuts += [(one, two) for one in short for two in short if one[1] < two[0]]
        for unread_s in (0, 1, 3):
            shown = replace(whole, 30, 30 + unread_s, lambda row: board(row.timestamp_ms / 1_000, 1, None, None))
            for spans in cuts:
                rows = shown
                for span in spans:
                    rows = hide(rows, *span)
                timeline = read_timeline(rows, start_ms=0, end_ms=76_000, side_colors=COLORS,
                                         resolve_team={"AAA": "alpha", "BBB": "beta"}.get,
                                         match_teams=("alpha", "beta"), target="alpha")
                said = [(gap, says_kills_are_missing(gap)) for gap in timeline.gaps if gap.round_number == 1]
                for second in (second for span in spans for second in range(*span) if second < 37):
                    codes = [gap.code for gap, named in said if gap.start_ms <= second * 1_000 < gap.end_ms
                             and any(start <= second < end for start, end in named)]
                    if len(codes) != 1:
                        self.fail(f"score unread for {unread_s} s, hidden {spans}: {second} s is named by {codes or 'nothing'}")

    def test_a_round_seen_only_in_setup_states_no_live_play(self):
        rounds, gaps = read(hide(play(0, [0, 1]), 45, 70))
        self.assertNotIn(RoundSignalKind.LIVE_PLAY, rounds[2])
        self.assertLessEqual({"live_start_not_shown", "live_play_not_shown", "round_end_not_shown", "winner_not_shown"}, set(gaps[2]))
        self.assertIsNone(rounds[2][RoundSignalKind.LAST_VIEW].winner)

    def test_only_play_after_the_last_start_of_a_restarted_round_counts(self):
        first = play(0, [0])[: SETUP_S + 8]
        rounds, gaps = read(first + play(18, [0]))
        self.assertEqual(28_000, rounds[1][RoundSignalKind.LIVE_START].timestamp_ms)
        self.assertEqual(["round_restarted"], list(gaps[1]))
        self.assertIn("kills before 0:00:28.000 were not counted", gaps[1]["round_restarted"])

    def test_play_before_a_restart_whose_start_is_hidden_does_not_count(self):
        rounds, gaps = read(hide(play(0, [0])[: SETUP_S + 8] + play(18, [0]), 24, 31))
        self.assertNotIn(RoundSignalKind.LIVE_START, rounds[1])
        self.assertEqual(31_000, rounds[1][RoundSignalKind.LIVE_PLAY].timestamp_ms)
        self.assertEqual({"round_restarted", "live_start_not_shown"}, set(gaps[1]))

    def test_a_replay_of_the_start_after_the_end_is_no_restart(self):
        rows = play(0, [0])
        rows += [board(35 + i, 1, (0, 0), SETUP_S - 1 - i) for i in range(5, SETUP_S)]
        rows += [board(45 + i, 1, (0, 0), 99 - i) for i in range(5)]
        rounds, gaps = read(rows)
        self.assertEqual(10_000, rounds[1][RoundSignalKind.LIVE_START].timestamp_ms)
        self.assertNotIn("round_restarted", gaps[1])

    def test_a_pause_before_a_hidden_start_is_no_live_play(self):
        pause = [board(i, 1, (0, 0), None) for i in range(20)]
        rounds, _gaps = read(hide(pause + play(20, [0]), 26, 34))
        self.assertEqual(34_000, rounds[1][RoundSignalKind.LIVE_PLAY].timestamp_ms)

    def test_a_planted_spike_after_a_hidden_start_is_live_play(self):
        rows = [board(row.timestamp_ms / 1_000, 1, row.score, None) if row.timestamp_ms >= 15_000 else row for row in play(0, [0])]
        rounds, _gaps = read(hide(rows, 6, 15))
        self.assertEqual(15_000, rounds[1][RoundSignalKind.LIVE_PLAY].timestamp_ms)

    def test_a_round_never_shown_is_named_and_not_guessed(self):
        rounds, gaps = read(hide(play(0, [0, 1, 0]), 35, 70))
        self.assertEqual([1, 3], sorted(rounds))
        self.assertEqual(["round_not_shown"], list(gaps[2]))

    def test_the_last_round_without_a_new_score_has_no_winner(self):
        rounds, gaps = read(hide(play(0, [0]), 28, 35))
        self.assertIsNone(rounds[1][RoundSignalKind.LAST_VIEW].winner)
        self.assertLessEqual({"winner_not_shown", "round_end_not_shown"}, set(gaps[1]))

    def test_sides_follow_the_colors_through_the_swap_and_overtime(self):
        winners = [index % 2 for index in range(24)] + [0, 1, 0, 0]
        rounds, gaps = read(play(0, winners, left=lambda number: "red" if number <= 12 or number in (25, 27) else "green"))
        self.assertEqual(list(range(1, 29)), sorted(rounds))
        self.assertEqual({}, gaps)
        side = {number: rounds[number][RoundSignalKind.IN_VIEW].side for number in (12, 13, 24, 25, 26, 27, 28)}
        self.assertEqual([RoundSide.ATTACK, RoundSide.DEFENSE, RoundSide.DEFENSE, RoundSide.ATTACK,
                          RoundSide.DEFENSE, RoundSide.ATTACK, RoundSide.DEFENSE], list(side.values()))
        # Overtime ends only at a lead of two.
        self.assertEqual([28], [n for n, row in rounds.items() if RoundSignalKind.FINAL_ROUND_OUTCOME in row])

    def test_a_map_ends_at_thirteen_with_a_lead_of_two(self):
        self.assertTrue(is_final_score((13, 7)))
        self.assertTrue(is_final_score((13, 11)))
        self.assertFalse(is_final_score((13, 12)))
        self.assertFalse(is_final_score((12, 10)))
        self.assertTrue(is_final_score((15, 13)))
        self.assertFalse(is_final_score(None))

    def test_misread_and_missed_numbers_inside_a_round_stay_in_it(self):
        rows = play(0, [0, 1, 0])
        misread = {48: 1, 49: 22, 52: None, 53: None, 54: None}
        rows = [
            board(row.timestamp_ms / 1_000, misread[row.timestamp_ms // 1_000], row.score, row.timer_seconds)
            if row.timestamp_ms // 1_000 in misread else row for row in rows
        ]
        rounds, gaps = read(rows)
        self.assertEqual([1, 2, 3], sorted(rounds))
        self.assertEqual({}, gaps)

    def test_a_cut_during_play_is_reported(self):
        _rounds, gaps = read(hide(play(0, [0]), 16, 22))
        self.assertIn("0:00:15 to 0:00:22", gaps[1]["view_interrupted"])

    def test_one_frame_without_a_scoreboard_is_a_cut_and_one_failed_reading_is_not(self):
        rows = play(0, [0])
        self.assertIn("0:00:15 to 0:00:17", read(hide(rows, 16, 17))[1][1]["view_interrupted"])
        failed = replace(rows, 16, 17, lambda row: HUDSignal(row.timestamp_ms, conflicts=("failed",)))
        self.assertEqual({}, read(failed)[1])

    def test_unmatched_teams_leave_winner_and_side_unknown(self):
        rows = play(0, [0])
        rows = replace(rows, 0, 99, lambda row: board(
            row.timestamp_ms / 1_000, row.round_number, row.score, row.timer_seconds, names=("XXX", "BBB")))
        rounds, gaps = read(rows)
        self.assertEqual({"winner_not_shown", "side_not_shown"}, set(gaps[1]))
        self.assertIn("team names", gaps[1]["winner_not_shown"])
        self.assertEqual((1, 0), rounds[1][RoundSignalKind.LAST_VIEW].score)

    def test_an_unreadable_frame_is_not_called_a_cutaway(self):
        rows = replace(play(0, [0]), 6, 15, lambda row: HUDSignal(row.timestamp_ms, conflicts=("failed",)))
        self.assertIn("could not be read", read(rows)[1][1]["live_start_not_shown"])

    def test_the_closer_look_covers_only_the_edges(self):
        rows = play(0, [0, 1])
        rows[14] = board(14, 1, None, 95)
        looked = {stamp // 1_000 for stamp in edge_timestamps(rows)}
        self.assertLessEqual({9, 29, 44, 64}, looked)
        self.assertNotIn(14, looked)
        self.assertLess(len(edge_timestamps(rows)), 12 * 1_000 // EDGE_STEP_MS)

    def test_readings_survive_storage(self):
        row = board(3, 7, (4, 2), 99)
        self.assertEqual(row, HUDSignal.from_dict(json.loads(json.dumps(row.to_dict()))))


if __name__ == "__main__":
    unittest.main()
