"""Kills count from the barrier drop to the next buy phase; replay rows do not."""
import unittest
from types import SimpleNamespace

from wayfinder.extraction import BroadcastInterval, BroadcastState, ObservationContext, ObservationKind, TeamRole
from wayfinder.extraction.contract import CoverageState, Frame
from wayfinder.extraction.killfeed import KillfeedRow, KillfeedSample, RosterPlayer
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
# Round 1: buy phase from 2 s, barriers drop at 30 s, decided at 60 s. Round 2 starts at 70 s.
LIVE_MS, OUTCOME_MS, NEXT_SETUP_MS, NEXT_LIVE_MS = 30_000, 60_000, 70_000, 98_000


def game_state():
    signals = [
        RoundSignal(timestamp, kind, "reviewed", number, reviewed=True)
        for timestamp, kind, number in (
            (2_000, RoundSignalKind.SETUP, 1),
            (LIVE_MS, RoundSignalKind.LIVE_START, 1),
            (OUTCOME_MS, RoundSignalKind.ROUND_OUTCOME, 1),
            (NEXT_SETUP_MS, RoundSignalKind.SETUP, 2),
            (NEXT_LIVE_MS, RoundSignalKind.LIVE_START, 2),
            (120_000, RoundSignalKind.FINAL_ROUND_OUTCOME, 2),
        )
    ]
    return reconstruct_game_state(
        (
            BroadcastInterval(0, 2_000, BroadcastState.PRE_MAP, 1.0),
            BroadcastInterval(2_000, 122_000, BroadcastState.LIVE_OBSERVER_FEED, 1.0),
            BroadcastInterval(122_000, 123_000, BroadcastState.MAP_END, 1.0),
        ),
        signals,
    )


def kills(*shown):
    """Show (pair, start, end) rows and return (killer, start) for every kill in the report."""

    def read(frame, layout, _roster, round_id):
        rows = tuple(
            KillfeedRow(killer, victim, None, None, 0.99, ("read",))
            for (killer, victim), start, end in shown
            if start <= frame.timestamp_ms < end
        )
        return KillfeedSample(frame.source_id, frame.timestamp_ms, round_id, CoverageState.VISIBLE,
                              layout.layout_id, layout.layout_version, rows)

    result = extract_visual_facts(
        [Frame(SOURCE, value, value // 100, 1920, 1080, None) for value in range(2_000, 122_000, STEP_MS)],
        context=ObservationContext(SOURCE, SOURCE, "1", "Ascent", "ascent-2025-01", "Target", "Opponent"),
        game_state=game_state(), roster=(ALPHA, BRAVO, CHARLIE, DELTA), layout_registry=load_layout_registry(),
        provenance={
            "source_sha256": SOURCE, "contract_version": "1.0", "contract_hash": "c" * 64,
            "layout_registry_hash": "d" * 64, "detector_hashes": {}, "template_hashes": {},
            "model_hashes": {}, "temporal_rule_versions": {},
        },
        killfeed_reader=SimpleNamespace(read=read),
    )
    return [(row.value.killer, row.round_number, row.start_ms) for row in result.observations
            if row.kind == ObservationKind.KILL and isinstance(row.value, CombatEvent)]


class RoundWindowTests(unittest.TestCase):
    def test_a_kill_between_the_outcome_and_the_next_buy_phase_counts(self):
        self.assertEqual(kills((FIRST, 65_200, 69_000)), [("Alpha", 1, 65_200)])

    def test_a_row_that_first_shows_after_the_next_buy_phase_is_due_is_a_replay(self):
        self.assertEqual(kills((FIRST, 67_600, 69_900)), [])

    def test_a_replayed_kill_after_the_outcome_is_not_counted_twice(self):
        self.assertEqual(
            kills((FIRST, 40_400, 45_200), (FIRST, 61_200, 69_900)), [("Alpha", 1, 40_400)]
        )

    def test_a_new_kill_beside_a_replayed_one_still_counts(self):
        self.assertEqual(
            kills((FIRST, 40_400, 45_200), (FIRST, 62_000, 66_000), (SECOND, 63_600, 68_400)),
            [("Alpha", 1, 40_400), ("Bravo", 1, 63_600)],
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


if __name__ == "__main__":
    unittest.main()
