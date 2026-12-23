"""Rounds the app read itself keep every gap, own only live kills, and never count as reviewed."""

from __future__ import annotations

import random
import unittest
from functools import lru_cache
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tests.test_killfeed_round_window import ALPHA, BLACK, BRAVO, CHARLIE, DELTA, FIRST, SECOND, SOURCE
from tests.test_scoreboard_rounds import COLORS, SETUP_S, absent, hide, play
from wayfinder.extraction import vision
from wayfinder.extraction.broadcast_signals import BroadcastInterval, BroadcastState
from wayfinder.extraction.contract import ContractError, CoverageState, Frame
from wayfinder.extraction.killfeed import KillfeedRow, KillfeedSample
from wayfinder.extraction.layouts import load_layout_registry
from wayfinder.extraction.observations import CombatEvent, ObservationContext
from wayfinder.extraction.vision import extract_visual_facts, timestamps
from wayfinder.game_state import reconstruct_game_state
from wayfinder.rounds import CompletionStatus, ConfidenceState, RoundSignal, RoundSignalKind
from wayfinder.scoreboard_rounds import read_timeline


def state(rows):
    rows = sorted(rows, key=lambda row: row.timestamp_ms)
    timeline = read_timeline(
        rows, start_ms=0, end_ms=rows[-1].timestamp_ms + 1_000, side_colors=COLORS,
        resolve_team={"AAA": "alpha", "BBB": "beta"}.get, match_teams=("alpha", "beta"), target="alpha",
    )
    return reconstruct_game_state(timeline.intervals, timeline.signals, gaps=timeline.gaps)


def codes(round_):
    return {row.code for row in round_.ambiguities}


class MachineReadStateTests(unittest.TestCase):
    def test_one_clear_reading_gives_the_round_without_calling_it_corroborated(self):
        first, second = state(play(0, [0, 1])).rounds
        self.assertEqual(
            (0, 10_000, 30_000, (0, 0), (1, 0), "alpha", "attack", ConfidenceState.OBSERVED, ()),
            (first.start_ms, first.live_start_ms, first.resolution_ms, first.score_before, first.score_after,
             first.winner, first.side.value, first.confidence, first.ambiguities),
        )
        self.assertEqual((35_000, "beta"), (second.start_ms, second.winner))

    def test_a_round_the_app_read_is_never_reviewed_truth(self):
        result = state(play(0, [0]))
        self.assertTrue(result.rounds[0].machine_read)
        self.assertEqual(((), ()), (result.ready_rounds, result.live_owned_rounds))
        self.assertEqual(["machine_read_rounds"], [row.code for row in result.ambiguities])
        stored = result.rounds[0].to_dict()
        self.assertEqual((True, 10_000), (stored["machine_read"], stored["live_play_ms"]))

    def test_a_hidden_end_keeps_its_reason_and_the_known_winner(self):
        round_ = state(hide(play(0, [1, 0]), 25, 38)).rounds[0]
        self.assertEqual((None, (0, 1), "beta"), (round_.resolution_ms, round_.score_after, round_.winner))
        self.assertEqual({"round_end_not_shown"}, codes(round_))
        self.assertIn("not on screen from", round_.to_dict()["critical_ambiguities"][0]["message"])

    def test_a_cut_during_play_does_not_cancel_the_result(self):
        round_ = state(hide(play(0, [0]), 16, 22)).rounds[0]
        self.assertEqual((10_000, 30_000, "alpha"), (round_.live_start_ms, round_.resolution_ms, round_.winner))
        self.assertEqual({"view_interrupted"}, codes(round_))

    def test_a_round_never_shown_is_kept_with_its_reason(self):
        result = state(hide(play(0, [0, 1, 0]), 35, 70))
        self.assertEqual([1, 2, 3], [row.number for row in result.rounds])
        hidden = result.rounds[1]
        self.assertEqual((None, None, None, None), (hidden.live_start_ms, hidden.live_play_ms, hidden.resolution_ms, hidden.winner))
        self.assertEqual({"round_not_shown"}, codes(hidden))
        self.assertIn("kills", hidden.ambiguities[0].message)
        self.assertEqual(CompletionStatus.TRUNCATED, result.completion)

    def test_a_map_is_complete_only_when_every_round_to_the_final_score_was_seen(self):
        whole = play(0, [0] * 13)
        self.assertEqual(CompletionStatus.COMPLETE, state(whole).completion)
        self.assertEqual(CompletionStatus.TRUNCATED, state(whole[:-40]).completion)

    def test_no_reading_gives_no_round(self):
        result = state([absent(value) for value in range(20)])
        self.assertEqual((), result.rounds)
        self.assertEqual(["no_corroborated_round_truth"], [row.code for row in result.ambiguities])

    def test_a_reviewed_companion_cannot_use_the_reader_only_facts(self):
        interval = (BroadcastInterval(0, 9_000, BroadcastState.LIVE_OBSERVER_FEED, 1.0),)
        for kind in (RoundSignalKind.IN_VIEW, RoundSignalKind.LIVE_PLAY, RoundSignalKind.LAST_VIEW):
            with self.subTest(kind=kind), self.assertRaises(ContractError):
                reconstruct_game_state(interval, [RoundSignal(1_000, kind, "x", 1, reviewed=True)])


STEP_MS = 500


@lru_cache
def rows_in_black(shape, count):
    return find_rows(np.zeros(shape, np.uint8), count)


# Every picture in report() is black, so looking for killfeed rows in one of them is enough.
find_rows = vision._localized_row_crops
rows_once = mock.patch.object(vision, "_localized_row_crops", lambda pixels, count: rows_in_black(pixels.shape, count))
LEFT_OUT = "Ascent: no kills were read that can be counted. The rounds say which kills were left out, and why."


def kills(rows, *shown):
    return report(rows, *shown)[:2]


@rows_once
def report(rows, *shown):
    """Show (pair, start, end) killfeed rows over the given scoreboard and return the kills found, and the unknowns."""

    game_state = state(rows)

    def read(frame, layout, _roster, round_id):
        visible = tuple(
            KillfeedRow(killer, victim, None, None, 0.99, ("read",))
            for (killer, victim), start, end in shown if start <= frame.timestamp_ms < end
        )
        return KillfeedSample(frame.source_id, frame.timestamp_ms, round_id, CoverageState.VISIBLE,
                              layout.layout_id, layout.layout_version, visible)

    result = extract_visual_facts(
        [Frame(SOURCE, value, value // 100, 1920, 1080, BLACK) for value in timestamps(game_state) if value % STEP_MS == 0],
        context=ObservationContext(SOURCE, SOURCE, "1", "Ascent", "ascent-2025-01", "Target", "Opponent"),
        game_state=game_state, roster=(ALPHA, BRAVO, CHARLIE, DELTA), layout_registry=load_layout_registry(),
        provenance={
            "source_sha256": SOURCE, "contract_version": "1.0", "contract_hash": "c" * 64,
            "layout_registry_hash": "d" * 64, "detector_hashes": {}, "template_hashes": {},
            "model_hashes": {}, "temporal_rule_versions": {},
        },
        killfeed_reader=SimpleNamespace(read=read),
    )
    found = [row for row in result.observations if isinstance(row.value, CombatEvent)]
    # Every fact must have an owner, or saving the whole video fails.
    assert len(found) == len([row for row in result.facts if isinstance(row.value, CombatEvent)])
    return [(row.value.killer, row.round_number, row.start_ms) for row in found], found, result.unknowns


class MachineReadKillTests(unittest.TestCase):
    def test_a_kill_in_a_round_the_app_read_is_found(self):
        self.assertEqual([("Alpha", 1, 15_000)], kills(play(0, [0]), (FIRST, 15_000, 20_000))[0])

    def test_a_setup_replay_is_no_kill_when_the_start_is_hidden(self):
        rows = hide(play(0, [0]), 6, 15)
        self.assertEqual([], kills(rows, (FIRST, 2_000, 5_000))[0])
        self.assertEqual([("Bravo", 1, 18_000)], kills(rows, (FIRST, 2_000, 5_000), (SECOND, 18_000, 23_000))[0])

    def test_a_row_before_proven_live_play_is_named_with_its_reason(self):
        rows = hide(play(0, [0]), 6, 15)
        found, _observations, unknowns = report(rows, (FIRST, 2_000, 5_000))
        self.assertEqual([], found)
        self.assertEqual(LEFT_OUT, unknowns[0])
        self.assertEqual(2, len(unknowns), unknowns)
        self.assertIn("Ascent round 1: a killfeed row that shows Alpha killing Charlie at 0:00:02.000 was left out", unknowns[1])
        self.assertIn("did not show live play yet", unknowns[1])

    def test_a_replay_of_a_counted_kill_before_proven_live_play_is_not_named(self):
        rows = hide(play(0, [0, 1]), 45, 50)
        self.assertEqual(35_000, state(rows).rounds[1].start_ms)
        found, _observations, unknowns = report(rows, (FIRST, 15_000, 20_000), (FIRST, 38_000, 43_000))
        self.assertEqual([("Alpha", 1, 15_000)], found)
        self.assertEqual((), unknowns)

    def test_a_kill_counts_from_the_moment_live_play_is_proven(self):
        rows = hide(play(0, [0]), 6, 15)
        self.assertEqual(15_000, state(rows).rounds[0].live_play_ms)
        self.assertEqual([("Alpha", 1, 15_500)], kills(rows, (FIRST, 15_500, 20_000))[0])

    def test_a_row_already_shown_when_the_scoreboard_returns_is_named_with_the_time_it_must_be_from(self):
        for name, hidden, onset_ms in (("cut", (16, 22), 19_000), ("hidden start", (6, 15), 12_000)):
            with self.subTest(name=name):
                rows, back_ms = hide(play(0, [0]), *hidden), hidden[1] * 1_000
                found, _observations, unknowns = report(rows, (FIRST, onset_ms, onset_ms + 5_000))
                self.assertEqual([], found)
                self.assertEqual(LEFT_OUT, unknowns[0])
                self.assertEqual(2, len(unknowns), unknowns)
                self.assertIn("Alpha killing Charlie", unknowns[1])
                self.assertIn("already on screen when the scoreboard came into view", unknowns[1])
                self.assertIn(f"between 0:00:{(back_ms - 5_100) / 1_000:06.3f} and 0:00:{back_ms / 1_000:06.3f}", unknowns[1])

    def test_any_hidden_part_leaves_no_wrong_time_and_no_silent_loss(self):
        pairs = [(killer, victim) for killer in (ALPHA, BRAVO) for victim in (CHARLIE, DELTA)]
        for seed in range(150):
            pick = random.Random(seed)
            start = pick.randrange(4, 30)
            hidden = start, start + pick.randrange(1, 10)
            onsets = sorted(pick.sample(range(10_500, 30_000, 500), len(pairs)))
            shown = [(pair, onset, onset + 5_000) for pair, onset in zip(pairs, onsets)]
            with self.subTest(seed=seed, hidden=hidden, onsets=onsets):
                rows = hide(play(0, [0, 1]), *hidden)
                _found, observations, unknowns = report(rows, *shown)
                listed = {(row.value.killer, row.value.victim): row.start_ms for row in observations}
                self.assertEqual(len(listed), len(observations))
                gaps = [gap for gap in state(rows).rounds[0].ambiguities if "missing" in gap.message or "not counted" in gap.message
                        or "not read" in gap.message]
                for (killer, victim), onset, _end in shown:
                    if (killer.player, victim.player) in listed:
                        self.assertEqual(onset, listed[killer.player, victim.player])
                        continue
                    self.assertTrue(
                        any(f"{killer.player} killing {victim.player}" in text for text in unknowns)
                        or any(gap.start_ms - 1_000 <= onset < gap.end_ms for gap in gaps),
                        (killer.player, victim.player, onset, unknowns, gaps),
                    )

    def test_a_kill_before_a_restart_is_left_out_with_that_reason(self):
        rows = play(0, [0])[: SETUP_S + 8] + play(18, [0])
        found, _observations, unknowns = report(rows, (FIRST, 13_000, 18_000), (SECOND, 31_000, 36_000))
        self.assertEqual([("Bravo", 1, 31_000)], found)
        self.assertEqual(1, len(unknowns), unknowns)
        self.assertIn("before the last start of the restarted round", unknowns[0])

    def test_a_round_seen_only_in_setup_gives_no_kills_and_says_so(self):
        rows = hide(play(0, [0, 1]), 45, 70)
        self.assertEqual([], kills(rows, (FIRST, 38_000, 43_000))[0])
        self.assertIn("its kills were not read", " ".join(row.message for row in state(rows).rounds[1].ambiguities))

    def test_a_hidden_start_says_which_kills_were_not_counted(self):
        round_ = state(hide(play(0, [0]), 6, 15)).rounds[0]
        self.assertIn("Kills before 0:00:15.000 were not counted", round_.ambiguities[0].message)

    def test_a_kill_row_that_outlasts_a_cut_counts_once_and_stays_in_view(self):
        rows = hide(play(0, [0]), 16, 19)
        found, observations = kills(rows, (FIRST, 14_000, 21_000))
        self.assertEqual([("Alpha", 1, 14_000)], found)
        self.assertLessEqual(observations[0].end_ms, 15_001)

    def test_the_clip_of_a_kill_never_shows_the_hidden_part(self):
        _found, observations = kills(hide(play(0, [0]), 16, 19), (FIRST, 14_000, 15_800), (SECOND, 20_000, 25_000))
        self.assertLessEqual(observations[0].clip.end_ms, 15_001)
        self.assertGreaterEqual(observations[1].clip.start_ms, 19_000)


if __name__ == "__main__":
    unittest.main()
