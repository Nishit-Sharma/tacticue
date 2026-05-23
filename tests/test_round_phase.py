import json
import unittest
from pathlib import Path

from cv_processing.round_phase import (
    RoundPhase,
    SampleSignal,
    attach_round_phase_metadata,
    legacy_phase_bin,
    segment_match_rounds,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "round_phase"


def _load_samples(rows):
    return [
        SampleSignal(
            timestamp_ms=row["timestamp_ms"],
            round_number_ocr=row.get("round_number_ocr"),
            round_timer_seconds=row.get("round_timer_seconds"),
            bomb_planted=row.get("bomb_planted", False),
            is_replay=row.get("is_replay", False),
            is_scoreboard_trusted=row.get("is_scoreboard_trusted", True),
        )
        for row in rows
    ]


class RoundPhaseGoldenFixtureTests(unittest.TestCase):
    def test_golden_fixtures(self):
        fixtures = sorted(FIXTURE_DIR.glob("*.json"))
        self.assertGreater(len(fixtures), 0, "Expected at least one golden fixture")

        for fixture_path in fixtures:
            with self.subTest(fixture=fixture_path.name):
                payload = json.loads(fixture_path.read_text(encoding="utf-8"))
                samples = _load_samples(payload["samples"])
                result = segment_match_rounds(samples)

                expected_round_numbers = payload["expected"]["round_numbers"]
                self.assertEqual([r.number for r in result.rounds], expected_round_numbers)

                expected_starts = payload["expected"]["round_starts"]
                self.assertEqual([r.start_ts for r in result.rounds], expected_starts)

                phase_points = payload["expected"]["phase_points"]
                for ts_str, phase_name in phase_points.items():
                    ts = int(ts_str)
                    phase = result.phase_at(ts)
                    self.assertIsNotNone(phase, f"Phase missing for {ts} in {fixture_path.name}")
                    self.assertEqual(phase.value, phase_name)


class RoundPhaseMetadataTests(unittest.TestCase):
    def test_attach_round_phase_metadata(self):
        samples = [
            SampleSignal(timestamp_ms=0, round_number_ocr=1, round_timer_seconds=100),
            SampleSignal(timestamp_ms=1000, round_number_ocr=1, round_timer_seconds=70),
            SampleSignal(timestamp_ms=2000, round_number_ocr=1, round_timer_seconds=35),
            SampleSignal(timestamp_ms=3000, round_number_ocr=1, round_timer_seconds=10),
        ]
        result = segment_match_rounds(samples)
        events = [
            {"timestamp_ms": 0, "event_type": "agent_detection", "details": {}},
            {"timestamp_ms": 2000, "event_type": "agent_detection", "details": {}},
        ]

        updated = attach_round_phase_metadata(events, result)
        first = updated[0]["details"]
        second = updated[1]["details"]

        self.assertEqual(first.get("round_number"), 1)
        self.assertEqual(first.get("round_phase"), RoundPhase.EARLY.value)
        self.assertEqual(first.get("round_phase_bin"), legacy_phase_bin(RoundPhase.EARLY))

        self.assertEqual(second.get("round_phase"), RoundPhase.LATE.value)


if __name__ == "__main__":
    unittest.main()

