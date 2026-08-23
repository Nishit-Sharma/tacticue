import unittest

from wayfinder.extraction import BroadcastInterval, BroadcastState
from wayfinder.game_state import reconstruct_game_state
from wayfinder.rounds import (
    CompletionStatus,
    ConfidenceState,
    RoundSide,
    RoundSignal,
    RoundSignalKind,
    TruncationReason,
)


def interval(start, end, state):
    return BroadcastInterval(start, end, BroadcastState(state), 1.0)


def supported(timestamp, kind, number, **facts):
    return [
        RoundSignal(timestamp, kind, "hud", number, confidence=0.9, **facts),
        RoundSignal(timestamp, kind, "event", number, confidence=0.9, **facts),
    ]


class OfficialRoundTests(unittest.TestCase):
    def test_setup_is_owned_by_the_following_round(self):
        intervals = [
            interval(0, 7_000, "live_observer_feed"),
            interval(7_000, 10_000, "replay"),
            interval(10_000, 18_000, "live_observer_feed"),
        ]
        signals = []
        signals += supported(0, RoundSignalKind.SETUP, 1)
        signals += supported(2_000, RoundSignalKind.LIVE_START, 1)
        signals += supported(6_000, RoundSignalKind.ROUND_OUTCOME, 1)
        signals += supported(10_000, RoundSignalKind.SETUP, 2)
        signals += supported(12_000, RoundSignalKind.LIVE_START, 2)
        signals += supported(17_000, RoundSignalKind.ROUND_OUTCOME, 2)

        first, second = reconstruct_game_state(intervals, signals).rounds

        self.assertEqual(first.end_ms, 7_000)
        self.assertEqual(second.start_ms, 10_000)
        self.assertEqual(second.intervals[0].kind.value, "setup")
        self.assertEqual(
            (second.intervals[0].start_ms, second.intervals[0].end_ms),
            (10_000, 12_000),
        )

    def test_late_start_round_is_explicit_and_map_stays_truncated(self):
        intervals = [
            interval(0, 7_000, "live_observer_feed"),
            interval(7_000, 9_000, "map_end"),
        ]
        signals = []
        signals += supported(0, RoundSignalKind.LIVE_START, 7)
        signals += supported(6_000, RoundSignalKind.FINAL_ROUND_OUTCOME, 7)

        result = reconstruct_game_state(intervals, signals)

        self.assertEqual(result.rounds[0].number, 7)
        self.assertTrue(result.rounds[0].source_truncated_start)
        self.assertIn(TruncationReason.LATE_START, result.truncation_reasons)
        self.assertEqual(result.completion, CompletionStatus.TRUNCATED)

    def test_early_eof_does_not_stretch_unresolved_round(self):
        intervals = [interval(0, 100_000, "live_observer_feed")]
        signals = []
        signals += supported(10_000, RoundSignalKind.SETUP, 1)
        signals += supported(12_000, RoundSignalKind.LIVE_START, 1)

        result = reconstruct_game_state(intervals, signals)

        self.assertEqual(result.rounds[0].end_ms, 12_001)
        self.assertIsNone(result.rounds[0].resolution_ms)
        self.assertIn(TruncationReason.EARLY_EOF, result.truncation_reasons)

    def test_halftime_and_overtime_side_swaps_are_preserved(self):
        intervals = [
            interval(0, 5_000, "live_observer_feed"),
            interval(5_000, 7_000, "halftime"),
            interval(7_000, 12_000, "live_observer_feed"),
            interval(12_000, 17_000, "live_observer_feed"),
            interval(17_000, 22_000, "live_observer_feed"),
        ]
        signals = []
        for number, start, side in (
            (12, 0, RoundSide.ATTACK),
            (13, 7_000, RoundSide.DEFENSE),
            (25, 12_000, RoundSide.ATTACK),
            (26, 17_000, RoundSide.DEFENSE),
        ):
            signals += supported(start, RoundSignalKind.SETUP, number, side=side)
            signals += supported(start + 1_000, RoundSignalKind.LIVE_START, number, side=side)
            signals += supported(start + 4_000, RoundSignalKind.ROUND_OUTCOME, number)

        result = reconstruct_game_state(intervals, signals)

        self.assertEqual(result.rounds[1].side, RoundSide.DEFENSE)
        self.assertIn("halftime_side_swap", result.rounds[1].evidence)
        self.assertTrue(result.rounds[2].overtime)
        self.assertTrue(result.rounds[3].overtime)
        self.assertIn("overtime_side_swap", result.rounds[3].evidence)

    def test_conflicting_boundary_facts_block_only_that_round(self):
        intervals = [interval(0, 10_000, "live_observer_feed")]
        signals = [
            RoundSignal(
                0,
                RoundSignalKind.SETUP,
                "hud",
                1,
                score=(0, 0),
                confidence=0.95,
            ),
            RoundSignal(
                0,
                RoundSignalKind.SETUP,
                "metadata",
                1,
                score=(1, 0),
                confidence=0.95,
            ),
        ]
        signals += supported(2_000, RoundSignalKind.LIVE_START, 1)
        signals += supported(8_000, RoundSignalKind.ROUND_OUTCOME, 1)

        result = reconstruct_game_state(intervals, signals)
        round_ = result.rounds[0]

        self.assertEqual(round_.confidence, ConfidenceState.UNRESOLVED)
        self.assertTrue(round_.truncated)
        self.assertIn("conflicting_score", round_.conflicts)
        self.assertEqual(round_.ambiguities[0].code, "boundary_evidence_conflict")
        self.assertEqual(result.ambiguities, ())

    def test_reviewed_fact_supersedes_without_deleting_detector_evidence(self):
        intervals = [interval(0, 10_000, "live_observer_feed")]
        signals = [
            RoundSignal(
                0,
                RoundSignalKind.SETUP,
                "ground_truth",
                1,
                score=(0, 0),
                reviewed=True,
            ),
            RoundSignal(
                0,
                RoundSignalKind.SETUP,
                "hud",
                1,
                score=(1, 0),
                confidence=0.95,
            ),
        ]
        signals += supported(2_000, RoundSignalKind.LIVE_START, 1)
        signals += supported(8_000, RoundSignalKind.ROUND_OUTCOME, 1, score=(1, 0))

        round_ = reconstruct_game_state(intervals, signals).rounds[0]

        self.assertEqual(round_.score_before, (0, 0))
        self.assertIn("ground_truth_supersedes_score", round_.conflicts)
        self.assertTrue(any("setup:hud@0" == item for item in round_.evidence))
        self.assertFalse(round_.ambiguities)

    def test_one_source_boundary_is_affected_ambiguity_not_official_truth(self):
        intervals = [interval(0, 10_000, "live_observer_feed")]
        signals = [
            RoundSignal(0, RoundSignalKind.SETUP, "hud", 1, confidence=0.95),
            RoundSignal(2_000, RoundSignalKind.LIVE_START, "hud", 1, confidence=0.95),
        ]

        result = reconstruct_game_state(intervals, signals)

        self.assertEqual(result.rounds, ())
        self.assertEqual(result.confidence, ConfidenceState.UNRESOLVED)
        self.assertEqual(
            {row.code for row in result.ambiguities},
            {"no_corroborated_round_truth", "uncorroborated_round_boundary"},
        )


if __name__ == "__main__":
    unittest.main()
