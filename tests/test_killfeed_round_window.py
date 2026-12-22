"""Kills count from the barrier drop to the next buy phase; replay rows do not."""
import unittest
from types import SimpleNamespace

import numpy as np

from wayfinder.extraction import BroadcastInterval, BroadcastState, ObservationContext, ObservationKind, TeamRole
from wayfinder.extraction.contract import CoverageState, Frame
from wayfinder.extraction.killfeed import KillfeedRow, KillfeedSample, RosterPlayer
from wayfinder.extraction.killfeed_rounds import REPLAY_MARGIN_MS
from wayfinder.extraction.layouts import load_layout_registry
from wayfinder.extraction.observations import CombatEvent
from wayfinder.extraction.vision import extract_visual_facts
from wayfinder.game_state import reconstruct_game_state
from wayfinder.rounds import RoundSignal, RoundSignalKind


SOURCE = load_layout_registry().layouts[0].source_sha256[0]
ALPHA = RosterPlayer("Alpha", TeamRole.TARGET, "Jett")
BRAVO = RosterPlayer("Bravo", TeamRole.TARGET, "Sova")
CHARLIE = RosterPlayer("Charlie", TeamRole.OPPONENT, "Omen")
DELTA = RosterPlayer("Delta", TeamRole.OPPONENT, "Raze")
FIRST, SECOND = (ALPHA, CHARLIE), (BRAVO, DELTA)
STEP_MS = 800
BLACK = np.zeros((1080, 1920, 3), dtype=np.uint8)
# Round 1: buy phase from 2 s, barriers drop at 30 s, decided at 60 s. Round 2 starts at 70 s.
LIVE_MS, OUTCOME_MS, NEXT_SETUP_MS, NEXT_LIVE_MS = 30_000, 60_000, 70_000, 98_000


def game_state(times=(LIVE_MS, OUTCOME_MS, NEXT_SETUP_MS, NEXT_LIVE_MS, 120_000), end_ms=122_000):
    """Two rounds; `times` holds live start, outcome, next buy phase, next live start and last outcome."""

    live_ms, outcome_ms, next_setup_ms, next_live_ms, last_outcome_ms = times
    signals = [
        RoundSignal(timestamp, kind, "reviewed", number, reviewed=True)
        for timestamp, kind, number in (
            (2_000, RoundSignalKind.SETUP, 1),
            (live_ms, RoundSignalKind.LIVE_START, 1),
            (outcome_ms, RoundSignalKind.ROUND_OUTCOME, 1),
            (next_setup_ms, RoundSignalKind.SETUP, 2),
            (next_live_ms, RoundSignalKind.LIVE_START, 2),
            (last_outcome_ms, RoundSignalKind.FINAL_ROUND_OUTCOME, 2),
        )
    ]
    return reconstruct_game_state(
        (
            BroadcastInterval(0, 2_000, BroadcastState.PRE_MAP, 1.0),
            BroadcastInterval(2_000, end_ms, BroadcastState.LIVE_OBSERVER_FEED, 1.0),
            BroadcastInterval(end_ms, end_ms + 1_000, BroadcastState.MAP_END, 1.0),
        ),
        signals,
    )


def kills(*shown, **options):
    return report(*shown, **options)[0]


def report(*shown, failed=(), missed=(), step_ms=STEP_MS, roster=(ALPHA, BRAVO, CHARLIE, DELTA)):
    """Show (pair, start, end) rows and return (killer, round, start) for every kill in the report, and the unknowns.

    Text recognition fails in the `failed` spans and finds no names in the `missed` ones.
    """

    def within(spans, timestamp_ms):
        return any(start <= timestamp_ms < end for start, end in spans)

    def read(frame, layout, _roster, round_id):
        if within(failed, frame.timestamp_ms):
            return KillfeedSample(frame.source_id, frame.timestamp_ms, round_id, CoverageState.UNREADABLE,
                                  None, None, ())
        rows = tuple(
            KillfeedRow(killer, victim, None, None, 0.99, ("read",))
            for (killer, victim), start, end in shown
            if start <= frame.timestamp_ms < end and not within(missed, frame.timestamp_ms)
        )
        return KillfeedSample(frame.source_id, frame.timestamp_ms, round_id, CoverageState.VISIBLE,
                              layout.layout_id, layout.layout_version, rows)

    result = extract_visual_facts(
        [Frame(SOURCE, value, value // 100, 1920, 1080, BLACK) for value in range(2_000, 122_000, step_ms)],
        context=ObservationContext(SOURCE, SOURCE, "1", "Ascent", "ascent-2025-01", "Target", "Opponent"),
        game_state=game_state(), roster=roster, layout_registry=load_layout_registry(),
        provenance={
            "source_sha256": SOURCE, "contract_version": "1.0", "contract_hash": "c" * 64,
            "layout_registry_hash": "d" * 64, "detector_hashes": {}, "template_hashes": {},
            "model_hashes": {}, "temporal_rule_versions": {},
        },
        killfeed_reader=SimpleNamespace(read=read),
    )
    return [(row.value.killer, row.round_number, row.start_ms) for row in result.observations
            if row.kind == ObservationKind.KILL and isinstance(row.value, CombatEvent)], result.unknowns


class RoundWindowTests(unittest.TestCase):
    def test_a_kill_between_the_outcome_and_the_next_buy_phase_counts(self):
        self.assertEqual(kills((FIRST, 65_200, 69_000)), [("Alpha", 1, 65_200)])

    def test_a_row_that_first_shows_after_the_next_buy_phase_is_due_is_a_replay(self):
        self.assertEqual(kills((FIRST, 67_600, 69_900)), [])

    def test_a_replayed_kill_after_the_outcome_is_not_counted_twice(self):
        self.assertEqual(
            kills((FIRST, 40_400, 45_200), (FIRST, 65_200, 69_900)), [("Alpha", 1, 40_400)]
        )

    def test_a_new_kill_beside_a_replayed_one_still_counts(self):
        self.assertEqual(
            kills((FIRST, 40_400, 45_200), (FIRST, 64_400, 68_000), (SECOND, 65_200, 69_900)),
            [("Alpha", 1, 40_400), ("Bravo", 1, 65_200)],
        )

    def test_a_replay_row_in_the_buy_phase_is_not_a_kill_of_the_next_round(self):
        self.assertEqual(kills((FIRST, 72_400, 77_200)), [])

    def test_a_replay_row_that_outlasts_the_buy_phase_is_still_not_a_kill(self):
        self.assertEqual(kills((FIRST, 94_000, 100_400)), [])

    def test_a_kill_right_at_the_barrier_drop_counts(self):
        self.assertEqual(kills((FIRST, LIVE_MS + 800, 35_600)), [("Alpha", 1, LIVE_MS + 800)])

    def test_the_same_pair_can_count_twice_before_the_outcome(self):
        self.assertEqual(
            kills((FIRST, 34_000, 38_800), (FIRST, 50_000, 54_800)),
            [("Alpha", 1, 34_000), ("Alpha", 1, 50_000)],
        )

    def test_the_same_pair_counts_again_until_a_replay_can_be_on_screen(self):
        # The first replayed row on the reviewed full map appears 5.0 seconds after the outcome.
        self.assertEqual(REPLAY_MARGIN_MS, 3_000)
        for start_ms in (59_600, 60_400, 62_800):
            with self.subTest(start_ms=start_ms):
                self.assertEqual(
                    kills((FIRST, 45_200, 50_000), (FIRST, start_ms, start_ms + 4_900)),
                    [("Alpha", 1, 45_200), ("Alpha", 1, start_ms)],
                )

    def test_a_left_out_repeat_is_named_when_the_victim_could_have_returned(self):
        def team(*agents):
            others = [RosterPlayer(f"Player{index}", TeamRole.OPPONENT, agent) for index, agent in enumerate(agents)]
            return (ALPHA, BRAVO, CHARLIE, *others)

        shown = ((FIRST, 45_200, 50_000), (FIRST, 64_400, 69_300))
        plain = team("Raze", "Viper", "Jett", "Fade")
        clove = RosterPlayer("Charlie", TeamRole.OPPONENT, "Clove")
        for name, roster, named in (
            ("nobody can revive", plain, False),
            ("a teammate can revive", team("Sage", "Viper", "Jett", "Fade"), True),
            ("the victim can return", tuple(clove if row == CHARLIE else row for row in plain), True),
            ("an agent is unknown", team(None, "Viper", "Jett", "Fade"), True),
        ):
            with self.subTest(name=name):
                found, unknowns = report(*shown, roster=roster)
                self.assertEqual(found, [("Alpha", 1, 45_200)])
                self.assertEqual(len(unknowns), int(named), unknowns)
                if named:
                    for part in ("Ascent round 1", "Alpha killing Charlie", "0:01:04.400", "left out"):
                        self.assertIn(part, unknowns[0])

    def test_a_row_outside_the_round_is_named_unless_it_repeats_a_counted_kill(self):
        for name, shown, expected in (
            ("too late", ((FIRST, 68_400, 69_900),), "0:01:08.400"),
            ("before the round is live", ((FIRST, 90_000, 94_900),), "0:01:30.000"),
            ("replay of this round", ((FIRST, 45_200, 50_000), (FIRST, 68_400, 69_900)), None),
            ("replay of the round before", ((FIRST, 45_200, 50_000), (FIRST, 90_000, 94_900)), None),
        ):
            with self.subTest(name=name):
                found, unknowns = report(*shown)
                self.assertEqual(len(found), int(expected is None))
                self.assertEqual(len(unknowns), 2 * int(expected is not None), unknowns)
                if expected:
                    self.assertIn("no kills were read that can be counted", unknowns[0])
                    self.assertIn(f"Alpha killing Charlie at {expected} was left out", unknowns[1])

    def test_one_kill_counts_once_when_reads_fail_and_are_then_missed(self):
        for step_ms in (100, STEP_MS):
            for name, spans in {
                "missed right after": {"failed": ((41_000, 41_700),), "missed": ((41_700, 42_500),)},
                "missed later": {"failed": ((41_000, 41_700),), "missed": ((42_500, 43_300),)},
                "two gaps": {"failed": ((41_000, 41_700), (43_000, 43_700)), "missed": ((43_700, 44_400),)},
            }.items():
                with self.subTest(step_ms=step_ms, spans=name):
                    self.assertEqual(
                        kills((FIRST, 40_400, 45_300), step_ms=step_ms, **spans), [("Alpha", 1, 40_400)]
                    )

    def test_the_same_pair_counts_again_once_the_row_before_a_gap_is_gone(self):
        self.assertEqual(
            kills((FIRST, 34_000, 38_900), (FIRST, 42_000, 46_900), failed=((35_000, 35_900),)),
            [("Alpha", 1, 34_000), ("Alpha", 1, 42_000)],
        )


if __name__ == "__main__":
    unittest.main()
