import unittest
from contextlib import redirect_stdout
from io import StringIO

from cv_processing.analytics import segment_events_into_rounds
from cv_processing.hybrid_detector import HybridGameEventExtractor
from cv_processing.round_phase import SampleSignal
from wayfinder.rounds import CompletionStatus, TruncationReason


class _Capture:
    def get(self, _key):
        return 30.0

    def release(self):
        pass


class _Detector:
    def __init__(self, samples):
        self.samples = samples

    def analyze_video(self, *_args, **_kwargs):
        return [], [], [], self.samples


class HybridGameStateIntegrationTests(unittest.TestCase):
    def test_legacy_replay_timer_reset_and_eof_never_persist_round_truth(self):
        samples = [
            SampleSignal(0, 1, 100),
            SampleSignal(1_000, 1, 50),
            SampleSignal(2_000, 1, 10, is_replay=True),
            SampleSignal(3_000, 1, 5),
            SampleSignal(60_000, 2, 100),
            SampleSignal(61_000, 2, 90),
        ]
        extractor = HybridGameEventExtractor.__new__(HybridGameEventExtractor)
        extractor.video_path = "fixture.mp4"
        extractor.video_width = 1920
        extractor.video_height = 1080
        extractor.cap = _Capture()
        extractor.detector = _Detector(samples)
        extractor.round_segmentation = None
        extractor.game_state = None
        extractor.rounds_data = []

        with redirect_stdout(StringIO()):
            events = extractor.extract_events()

        self.assertEqual(
            [round_.number for round_ in extractor.round_segmentation.rounds],
            [1, 2],
            "the old timer/gap path still exists only as a diagnostic",
        )
        self.assertEqual(extractor.rounds_data, [])
        self.assertEqual(extractor.game_state.rounds, ())
        self.assertEqual(extractor.game_state.completion, CompletionStatus.TRUNCATED)
        self.assertIn(TruncationReason.EARLY_EOF, extractor.game_state.truncation_reasons)
        self.assertEqual(
            [row.code for row in extractor.game_state.ambiguities],
            ["no_corroborated_round_truth"],
        )
        self.assertEqual([event["event_type"] for event in events], ["game_state_status"])
        self.assertEqual(segment_events_into_rounds(events, canonical_rounds=[]), [])


if __name__ == "__main__":
    unittest.main()
