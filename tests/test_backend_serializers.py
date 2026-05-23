import unittest
from types import SimpleNamespace

from backend.serializers import build_analysis_response, extract_round_summaries


class BackendSerializerTests(unittest.TestCase):
    def test_build_analysis_response_contract(self):
        analysis = SimpleNamespace(id=7, ext_id="abc-123", map="ascent", created_ms=1700000000)
        events = [
            SimpleNamespace(
                timestamp_ms=1000,
                event_type="agent_detection",
                confidence=0.9,
                detection_method="yolo",
                details={"class_name": "Enemy_Jett"},
            )
        ]
        rounds = [
            SimpleNamespace(
                number=1,
                start_ts=0,
                end_ts=70000,
                winner=None,
                spike_plant_site=None,
                details={"summary": "Round 1 summary"},
            )
        ]
        conclusions = [
            SimpleNamespace(
                text="Enemy ends at A Site.",
                team="Enemy",
                side="Observed",
                location="A Main",
                destination="A Site",
            )
        ]

        payload = build_analysis_response(analysis, events, rounds, conclusions)
        self.assertEqual(payload["id"], 7)
        self.assertEqual(payload["ext_id"], "abc-123")
        self.assertEqual(payload["map"], "ascent")
        self.assertEqual(len(payload["events"]), 1)
        self.assertEqual(len(payload["rounds"]), 1)
        self.assertEqual(len(payload["conclusions"]), 1)
        self.assertIn("details", payload["events"][0])
        self.assertIn("details", payload["rounds"][0])

    def test_extract_round_summaries_from_round_payload(self):
        rounds_payload = [
            {"number": 1, "details": {"summary": "Round 1: text"}},
            {"number": 2, "details": {"summary": "Round 2: text"}},
            {"number": 3, "details": {}},
        ]
        summaries = extract_round_summaries(rounds_payload)
        self.assertEqual(summaries, ["Round 1: text", "Round 2: text"])


if __name__ == "__main__":
    unittest.main()

