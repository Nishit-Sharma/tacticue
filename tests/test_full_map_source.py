"""The complete Ascent recording resolves to its official match and its reviewed layout."""
import json
import unittest
from pathlib import Path

from wayfinder.extraction.contract import CoverageState, Frame
from wayfinder.extraction.layouts import identify_layout, load_layout_registry
from wayfinder.recorded_context import default_recorded_context

ROOT = Path(__file__).resolve().parents[1]
CLIP = "f94e75da851303216d40be486882984742dd29ee05501836cd4ca7b46e900f64"


class FullMapSourceTests(unittest.TestCase):
    def setUp(self):
        corpus = json.loads((ROOT / "data/vision/vod-corpus.json").read_text(encoding="utf-8"))
        self.source = next(
            row["sha256"] for row in corpus["sources"]
            if row["id"] == "vct-emea-2025-stage2-koi-fnatic-ascent-map1-1080p"
        )

    def test_full_map_is_bound_to_the_same_match_as_its_clip(self):
        context = default_recorded_context(ROOT)
        full, clip = context.source_binding(self.source), context.source_binding(CLIP)

        self.assertIsNotNone(full)
        self.assertEqual(full, clip)
        self.assertEqual((full.provider_match_id, full.provider_game_id), ("511554", "226457"))
        self.assertEqual(
            context.source_window(self.source).competition_phase_id, "vct-emea-2025-stage2-groups"
        )

    def test_full_map_selects_the_reviewed_1080p_layout(self):
        frame = Frame(self.source, 0, 0, 1920, 1080, None)
        match = identify_layout(frame, registry=load_layout_registry(), coverage=CoverageState.VISIBLE)

        self.assertEqual(match.coverage, CoverageState.VISIBLE)
        self.assertEqual(match.layout.layout_id, "vct-emea-2025-stage2-mapfeed-1080p")


if __name__ == "__main__":
    unittest.main()
