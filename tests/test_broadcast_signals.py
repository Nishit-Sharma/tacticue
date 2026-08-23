import json
import unittest
from pathlib import Path

from wayfinder.extraction import (
    BroadcastSample,
    BroadcastState,
    HUDSignal,
    TimerMode,
    annotate_hud_sequence,
    extract_broadcast_intervals,
    iter_broadcast_intervals,
)


FIXTURE = Path(__file__).parent / "fixtures" / "broadcast_signals" / "replay_sequence.json"


class BroadcastSignalTests(unittest.TestCase):
    def test_replay_and_both_wipes_are_intervals_despite_valid_replayed_hud(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        samples = []
        for row in fixture["samples"]:
            hud = HUDSignal(
                timestamp_ms=row["timestamp_ms"],
                overlay_present=row.get("overlay_present"),
                left_score=row.get("left_score"),
                right_score=row.get("right_score"),
                confidence=0.9,
                evidence=("reviewed_sequence_fixture",),
            )
            samples.append(
                BroadcastSample(
                    timestamp_ms=row["timestamp_ms"],
                    hud=hud,
                    observer_feed=row.get("observer_feed"),
                    replay_bug=row.get("replay_bug"),
                    wipe_transition=row.get("wipe_transition"),
                    desk_layout=row.get("desk_layout"),
                    confidence=0.9,
                )
            )

        intervals = extract_broadcast_intervals(samples, end_ms=fixture["end_ms"])
        streamed = tuple(iter_broadcast_intervals(samples, end_ms=fixture["end_ms"]))

        self.assertEqual(
            [(row.start_ms, row.end_ms, row.state.value) for row in intervals],
            [tuple(row) for row in fixture["expected"]],
        )
        self.assertEqual(
            [(row.start_ms, row.end_ms, row.state) for row in streamed],
            [(row.start_ms, row.end_ms, row.state) for row in intervals],
        )
        self.assertEqual(intervals[3].state, BroadcastState.REPLAY)
        self.assertIn("replay_bug", intervals[3].evidence)

    def test_digits_on_desk_and_overlay_loss_do_not_imply_live(self):
        samples = [
            BroadcastSample(
                timestamp_ms=0,
                desk_layout=True,
                observer_feed=False,
                hud=HUDSignal(
                    0,
                    overlay_present=False,
                    left_score=12,
                    right_score=8,
                    confidence=0.8,
                ),
                confidence=0.8,
            ),
            BroadcastSample(
                timestamp_ms=500,
                desk_layout=True,
                observer_feed=False,
                hud=HUDSignal(
                    500,
                    overlay_present=False,
                    left_score=12,
                    right_score=8,
                    confidence=0.8,
                ),
                confidence=0.8,
            ),
            BroadcastSample(
                timestamp_ms=1000,
                observer_feed=True,
                hud=HUDSignal(1000, overlay_present=False, confidence=0.5),
                confidence=0.5,
            ),
            BroadcastSample(
                timestamp_ms=1500,
                observer_feed=True,
                hud=HUDSignal(1500, overlay_present=False, confidence=0.5),
                confidence=0.5,
            ),
        ]

        intervals = extract_broadcast_intervals(samples, end_ms=2000)

        self.assertEqual(intervals[0].state, BroadcastState.DESK_INTERMISSION)
        self.assertIn("hud_values_without_overlay", intervals[0].conflicts)
        self.assertEqual(intervals[1].state, BroadcastState.UNKNOWN)
        self.assertIn("observer_feed_without_hud_overlay", intervals[1].conflicts)

    def test_hud_missing_values_stay_none_and_transitions_are_evidence(self):
        signals = annotate_hud_sequence(
            [
                HUDSignal(
                    0,
                    True,
                    left_score=5,
                    right_score=4,
                    timer_seconds=42,
                    timer_mode=TimerMode.LIVE,
                ),
                HUDSignal(
                    500,
                    True,
                    left_score=None,
                    right_score=4,
                    timer_seconds=None,
                    timer_mode=None,
                ),
                HUDSignal(
                    1000,
                    True,
                    left_score=6,
                    right_score=4,
                    timer_seconds=100,
                    timer_mode=TimerMode.SETUP,
                ),
                HUDSignal(
                    1500,
                    True,
                    left_score=4,
                    right_score=4,
                    timer_seconds=99,
                    timer_mode=TimerMode.LIVE,
                ),
            ]
        )

        self.assertIsNone(signals[1].left_score)
        self.assertIsNone(signals[1].timer_seconds)
        self.assertIsNone(signals[1].timer_mode)
        self.assertIn("left_score_increment", signals[2].evidence)
        self.assertIn("implausible_score_transition", signals[3].conflicts)


if __name__ == "__main__":
    unittest.main()
