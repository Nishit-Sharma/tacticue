import copy
import unittest
from pathlib import Path

from wayfinder.evaluation import (
    REQUIRED_CORPUS_LABELS,
    evaluate_fixture,
    load_fixture,
    validate_corpus,
    validate_fixture,
)


FIXTURE_DIR = Path(__file__).parent / "ground_truth"


class GroundTruthValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.complete = load_fixture(FIXTURE_DIR / "package_a_1080p.json")
        cls.truncated = load_fixture(FIXTURE_DIR / "package_b_720p_truncated.json")

    def test_corpus_covers_truth_contract_and_two_packages(self):
        result = validate_corpus([self.complete, self.truncated])
        self.assertTrue(result.valid, result.errors)
        self.assertEqual(result.package_count, 2)
        self.assertEqual(set(result.covered_labels) & REQUIRED_CORPUS_LABELS, REQUIRED_CORPUS_LABELS)
        self.assertEqual(set(result.resolutions), {"1280x720", "1920x1080"})

    def test_unavailable_media_is_an_explicit_skip(self):
        result = validate_fixture(self.complete, base_dir=FIXTURE_DIR)
        self.assertTrue(result.valid, result.errors)
        self.assertEqual(result.media_status, "skipped")
        self.assertIn("unavailable", result.media_message)

    def test_rejects_overlapping_official_rounds(self):
        fixture = copy.deepcopy(self.complete)
        fixture["map_game"]["rounds"][1]["start_ms"] = 11000
        result = validate_fixture(fixture)
        self.assertTrue(any("rounds[1] overlaps" in error for error in result.errors), result.errors)

    def test_rejects_replay_owned_game_state(self):
        fixture = copy.deepcopy(self.complete)
        stage = fixture["map_game"]["rounds"][0]["stages"][-1]
        stage["start_ms"], stage["end_ms"] = 12000, 13000
        result = validate_fixture(fixture)
        self.assertIn("replay/transition footage cannot own Game State", result.errors)

    def test_rejects_following_setup_owned_by_previous_round(self):
        fixture = copy.deepcopy(self.complete)
        fixture["map_game"]["rounds"][1]["stages"][0]["round_id"] = "round-a-1"
        result = validate_fixture(fixture)
        self.assertIn("a Round stage cannot be owned by another official Round", result.errors)

    def test_rejects_complete_map_without_terminal_evidence(self):
        fixture = copy.deepcopy(self.complete)
        fixture["map_game"]["terminal_evidence"] = []
        result = validate_fixture(fixture)
        self.assertTrue(any("terminal score/post-map evidence" in error for error in result.errors), result.errors)


class EvaluationMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth = load_fixture(FIXTURE_DIR / "package_a_1080p.json")

    def test_perfect_prediction_reports_all_required_metrics(self):
        report = evaluate_fixture(self.truth, copy.deepcopy(self.truth))
        self.assertEqual(
            set(report.to_dict()),
            {
                "interval_iou",
                "boundary_error_ms",
                "round_identity_order_accuracy",
                "replay_leakage",
                "completion_truncation_accuracy",
                "claim_evidence_precision",
            },
        )
        self.assertEqual(report.interval_iou, 1.0)
        self.assertEqual(report.boundary_error_ms, 0.0)
        self.assertEqual(report.round_identity_order_accuracy, 1.0)
        self.assertEqual(report.replay_leakage, 0.0)
        self.assertEqual(report.completion_truncation_accuracy, 1.0)
        self.assertEqual(report.claim_evidence_precision, 1.0)

    def test_imperfect_prediction_is_measured_not_validated_as_truth(self):
        prediction = copy.deepcopy(self.truth)
        prediction["map_game"]["broadcast_intervals"][0]["end_ms"] = 900
        prediction["map_game"]["rounds"][0]["number"] = 99
        prediction["map_game"]["rounds"][0]["stages"][-1].update(start_ms=12000, end_ms=13000)
        prediction["map_game"]["completion"] = "truncated"
        prediction["map_game"]["claims"][0]["evidence_ids"].append("wrong-evidence")
        report = evaluate_fixture(self.truth, prediction)
        self.assertLess(report.interval_iou, 1.0)
        self.assertGreater(report.boundary_error_ms, 0.0)
        self.assertLess(report.round_identity_order_accuracy, 1.0)
        self.assertGreater(report.replay_leakage, 0.0)
        self.assertEqual(report.completion_truncation_accuracy, 0.0)
        self.assertEqual(report.claim_evidence_precision, 0.5)

    def test_missing_intervals_cannot_report_zero_boundary_error(self):
        prediction = {"map_game": {"broadcast_intervals": [], "rounds": [], "claims": []}}
        report = evaluate_fixture(self.truth, prediction)
        self.assertEqual(report.interval_iou, 0.0)
        self.assertGreater(report.boundary_error_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
