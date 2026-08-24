import json
import unittest
from pathlib import Path

from wayfinder.evaluation import evaluate_fixture
from wayfinder.extraction import BroadcastInterval, BroadcastState
from wayfinder.game_state import reconstruct_game_state
from wayfinder.rounds import (
    CompletionStatus,
    RoundSide,
    RoundSignal,
    RoundSignalKind,
    SpikeState,
    TruncationReason,
)


GROUND_TRUTH = Path(__file__).parent / "ground_truth"


def interval(start, end, state):
    return BroadcastInterval(start, end, BroadcastState(state), 1.0)


def supported(timestamp, kind, number, **facts):
    return [
        RoundSignal(timestamp, kind, "hud", number, confidence=0.95, **facts),
        RoundSignal(timestamp, kind, "event", number, confidence=0.95, **facts),
    ]


def from_ground_truth(payload):
    game = payload["map_game"]
    intervals = [
        interval(row["start_ms"], row["end_ms"], row["state"])
        for row in game["broadcast_intervals"]
    ]
    signals = []
    for index, row in enumerate(game["rounds"]):
        number = row["number"]
        if not row.get("source_truncated_start"):
            signals.append(
                RoundSignal(
                    row["start_ms"],
                    RoundSignalKind.SETUP,
                    "ground_truth",
                    number,
                    reviewed=True,
                )
            )
        signals.append(
            RoundSignal(
                row["live_start_ms"],
                RoundSignalKind.LIVE_START,
                "ground_truth",
                number,
                reviewed=True,
            )
        )
        signals.append(
            RoundSignal(
                row["resolution_ms"],
                (
                    RoundSignalKind.FINAL_ROUND_OUTCOME
                    if game["completion"] == "complete" and index == len(game["rounds"]) - 1
                    else RoundSignalKind.ROUND_OUTCOME
                ),
                "ground_truth",
                number,
                reviewed=True,
            )
        )
    return reconstruct_game_state(intervals, signals)


class ReviewedGameStateTests(unittest.TestCase):
    def test_ground_truth_boundary_and_replay_gates(self):
        for path in sorted(GROUND_TRUTH.glob("package_*.json")):
            with self.subTest(path=path.name):
                truth = json.loads(path.read_text(encoding="utf-8"))
                result = from_ground_truth(truth)
                report = evaluate_fixture(truth, result.to_dict())

                self.assertEqual(report.interval_iou, 1.0)
                self.assertEqual(report.boundary_error_ms, 0.0)
                self.assertEqual(report.round_identity_order_accuracy, 1.0)
                self.assertEqual(report.replay_leakage, 0.0)
                self.assertEqual(report.completion_truncation_accuracy, 1.0)

    def test_replay_and_wipes_never_create_or_own_a_round(self):
        intervals = [
            interval(0, 7_000, "live_observer_feed"),
            interval(7_000, 8_000, "replay_transition"),
            interval(8_000, 10_000, "replay"),
            interval(10_000, 11_000, "replay_transition"),
            interval(11_000, 18_000, "live_observer_feed"),
        ]
        signals = []
        signals += supported(0, RoundSignalKind.SETUP, 1)
        signals += supported(2_000, RoundSignalKind.LIVE_START, 1)
        signals += supported(6_000, RoundSignalKind.ROUND_OUTCOME, 1)
        signals += supported(8_500, RoundSignalKind.SETUP, 99)
        signals += supported(9_000, RoundSignalKind.LIVE_START, 99)
        signals += supported(11_000, RoundSignalKind.SETUP, 2)
        signals += supported(13_000, RoundSignalKind.LIVE_START, 2)
        signals += supported(17_000, RoundSignalKind.ROUND_OUTCOME, 2)

        result = reconstruct_game_state(intervals, signals)

        self.assertEqual([round_.number for round_ in result.rounds], [1, 2])
        self.assertEqual(result.rounds[0].end_ms, 7_000)
        self.assertEqual(result.rounds[1].start_ms, 11_000)
        self.assertFalse(any("@8500" in item for item in result.rounds[0].evidence))
        self.assertTrue(any(item.startswith("excluded_replay:") for item in result.conflicts))

    def test_pause_preserves_round_and_excludes_tactical_wall_time(self):
        intervals = [
            interval(0, 4_000, "live_observer_feed"),
            interval(4_000, 7_000, "pause_timeout"),
            interval(7_000, 12_000, "live_observer_feed"),
            interval(12_000, 14_000, "map_end"),
        ]
        signals = []
        signals += supported(0, RoundSignalKind.SETUP, 1, score=(0, 0))
        signals += supported(2_000, RoundSignalKind.LIVE_START, 1, side=RoundSide.ATTACK)
        signals += supported(
            10_000,
            RoundSignalKind.FINAL_ROUND_OUTCOME,
            1,
            score=(1, 0),
            winner="target",
            spike_state=SpikeState.DEFUSED,
        )

        result = reconstruct_game_state(intervals, signals)
        round_ = result.rounds[0]

        self.assertEqual(result.completion, CompletionStatus.COMPLETE)
        self.assertEqual(round_.tactical_duration_ms, 5_000)
        pause = next(row for row in round_.intervals if row.kind.value == "pause")
        self.assertEqual(pause.tactical_duration_ms, 0)
        self.assertEqual(round_.score_before, (0, 0))
        self.assertEqual(round_.score_after, (1, 0))
        self.assertEqual(round_.spike_state, SpikeState.DEFUSED)

    def test_lost_state_truncates_at_last_corroborated_interval(self):
        intervals = [
            interval(0, 4_000, "live_observer_feed"),
            interval(8_000, 12_000, "live_observer_feed"),
        ]
        signals = []
        signals += supported(0, RoundSignalKind.SETUP, 1)
        signals += supported(2_000, RoundSignalKind.LIVE_START, 1)
        signals += supported(10_000, RoundSignalKind.FINAL_ROUND_OUTCOME, 1)

        result = reconstruct_game_state(intervals, signals)

        self.assertEqual(result.completion, CompletionStatus.TRUNCATED)
        self.assertIn(TruncationReason.LOST_GAME_STATE, result.truncation_reasons)
        self.assertEqual(result.rounds[0].end_ms, 4_000)
        self.assertIsNone(result.rounds[0].resolution_ms)
        self.assertEqual(result.rounds[0].ambiguities[0].code, "lost_game_state")

    def test_final_outcome_needs_independent_terminal_evidence(self):
        intervals = [interval(0, 10_000, "live_observer_feed")]
        signals = []
        signals += supported(0, RoundSignalKind.SETUP, 1)
        signals += supported(2_000, RoundSignalKind.LIVE_START, 1)
        signals += supported(8_000, RoundSignalKind.FINAL_ROUND_OUTCOME, 1)

        without_terminal = reconstruct_game_state(intervals, signals)
        self.assertEqual(without_terminal.completion, CompletionStatus.TRUNCATED)

        signals += supported(
            9_000,
            RoundSignalKind.TERMINAL_SCORE,
            None,
            score=(13, 9),
        )
        with_terminal = reconstruct_game_state(intervals, signals)
        self.assertEqual(with_terminal.completion, CompletionStatus.COMPLETE)
        self.assertEqual(
            [row["kind"] for row in with_terminal.terminal_evidence],
            ["final_round_outcome", "terminal_score"],
        )

    def test_timer_gaps_first_frame_and_eof_create_no_truth(self):
        result = reconstruct_game_state(
            [interval(0, 60_000, "live_observer_feed")],
            [],
        )

        self.assertEqual(result.rounds, ())
        self.assertEqual(result.completion, CompletionStatus.TRUNCATED)
        self.assertIn(TruncationReason.EARLY_EOF, result.truncation_reasons)
        self.assertLess(result.end_ms, 60_000)

    def test_reviewed_live_bounds_own_facts_when_setup_was_not_broadcast(self):
        result = reconstruct_game_state(
            [interval(0, 10_000, "live_observer_feed")],
            [
                RoundSignal(
                    2_000,
                    RoundSignalKind.LIVE_START,
                    "reviewed-analyst",
                    1,
                    reviewed=True,
                ),
                RoundSignal(
                    8_000,
                    RoundSignalKind.ROUND_OUTCOME,
                    "reviewed-analyst",
                    1,
                    reviewed=True,
                ),
            ],
        )

        self.assertEqual(result.ready_rounds, ())
        self.assertEqual([row.number for row in result.live_owned_rounds], [1])
        self.assertEqual(result.rounds[0].ambiguities[0].code, "missing_setup")


if __name__ == "__main__":
    unittest.main()
