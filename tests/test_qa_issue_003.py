import unittest

import cv2
import numpy as np

from wayfinder.extraction.automatic_broadcast import BroadcastCandidateDetector
from wayfinder.extraction.contract import Frame
from wayfinder.indexer import (
    MetadataCatalog,
    SeriesMetadata,
    SourceBinding,
    build_broadcast_index,
)


# Regression: ISSUE-003 — missing OCR made an obvious HUD-only clip produce no Map Game
# Found by /qa on 2026-08-23
# Report: .gstack/qa-reports/qa-report-wayfinder-local-2026-08-23.md
class StructuralHudFallbackRegressionTests(unittest.TestCase):
    def test_repeated_hud_layout_indexes_only_truncated_candidate_truth(self):
        metadata = MetadataCatalog(
            aliases={"fnatic": ("fnatic",), "giantx": ("giantx",)},
            series=(
                SeriesMetadata(
                    "fnatic-giantx", ("fnatic", "giantx"), ("Ascent",)
                ),
            ),
            source_binding=SourceBinding(
                series_key="fnatic-giantx",
                map_ordinal=1,
                provider="reviewed-test",
                provider_match_id="match-1",
                provider_game_id="game-1",
                source_url="https://example.test/match-1/game-1",
            ),
        )
        detector = BroadcastCandidateDetector(metadata, ocr=lambda _pixels, _config: "")
        samples = []
        for timestamp_ms in (0, 1_000):
            pixels = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(
                pixels,
                "ROUND 1 0:50",
                (190, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                pixels,
                "PLAYER",
                (480, 325),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            samples.append(
                detector.detect(
                    Frame(
                        "generated",
                        timestamp_ms,
                        timestamp_ms // 100,
                        640,
                        360,
                        pixels,
                    ),
                    source_sha256="a" * 64,
                )
            )

        index = build_broadcast_index(
            samples,
            source_key="a" * 64,
            end_ms=2_000,
            metadata=metadata,
            target_team="Fnatic",
        )

        self.assertTrue(all(row.broadcast.observer_feed for row in samples))
        self.assertTrue(
            all("structural_hud_fallback" in row.broadcast.evidence for row in samples)
        )
        self.assertEqual(len(index.selected_map_games), 1)
        self.assertEqual(index.selected_map_games[0].official_map, "Ascent")
        self.assertEqual(index.selected_map_games[0].observed_team_names, ())
        self.assertFalse(index.selected_map_games[0].terminal_map_end)


if __name__ == "__main__":
    unittest.main()
