import json
import unittest
from pathlib import Path

from wayfinder.artifacts import is_sha256


REPORT = Path("data/vision/minimap-runtime-review.json")


class MinimapRuntimeReviewTests(unittest.TestCase):
    def test_runtime_is_hash_bound_but_quality_and_full_vision_stay_gated(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))

        self.assertTrue(is_sha256(report["model"]["checkpoint_sha256"]))
        self.assertTrue(is_sha256(report["artifacts"]["coreml"]["sha256"]))
        self.assertEqual(report["model"]["output"]["shape"], [1, 58, 8400])
        self.assertEqual(report["m5_pro_measurement"]["parity"]["status"], "passed")
        self.assertEqual(report["gates"]["reviewed_minimap_quality"], "gated")
        self.assertEqual(report["gates"]["runtime_promotion"], "gated")
        self.assertFalse(report["gates"]["full_core_vision"])


if __name__ == "__main__":
    unittest.main()
