import unittest
from pathlib import Path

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
from wayfinder.recorded_context import default_recorded_context


ROOT = Path(__file__).parents[1]
SOURCE_SHA256 = "f94e75da851303216d40be486882984742dd29ee05501836cd4ca7b46e900f64"


# Regression: ISSUE-005 — structural HUD fallback mislabeled KOI as GiantX
class CompetitiveIdentityBindingRegressionTests(unittest.TestCase):
    @staticmethod
    def _samples(metadata):
        detector = BroadcastCandidateDetector(
            metadata, ocr=lambda _pixels, _config: ""
        )
        rows = []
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
            rows.append(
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
        return rows

    @staticmethod
    def _metadata(binding=None):
        return MetadataCatalog(
            aliases={
                "fnatic": ("fnatic",),
                "fnc": ("fnatic",),
                "koi": ("koi",),
                "mkoi": ("koi",),
            },
            series=(
                SeriesMetadata(
                    "vct-emea-2025-stage2-koi-fnatic",
                    ("koi", "fnatic"),
                    ("Ascent", "Haven"),
                ),
            ),
            source_binding=binding,
        )

    def test_structural_hud_never_invents_observed_team_or_map_identity(self):
        metadata = self._metadata()
        index = build_broadcast_index(
            self._samples(metadata),
            source_key="a" * 64,
            end_ms=2_000,
            metadata=metadata,
            target_team="Fnatic",
        )

        self.assertEqual(index.selected_map_games, ())
        self.assertEqual(index.map_games[0].observed_team_names, ())
        self.assertIsNone(index.map_games[0].official_map)
        self.assertIn("team_identity_unresolved", index.map_games[0].ambiguities)

    def test_exact_source_binding_selects_vlr_game_without_fake_observations(self):
        binding = SourceBinding(
            series_key="vct-emea-2025-stage2-koi-fnatic",
            map_ordinal=1,
            provider="vlr",
            provider_match_id="511554",
            provider_game_id="226457",
            source_url=(
                "https://www.vlr.gg/511554/koi-vs-fnatic-vct-2025-emea-stage-2-w2/"
                "?game=226457&tab=overview"
            ),
        )
        metadata = self._metadata(binding)
        index = build_broadcast_index(
            self._samples(metadata),
            source_key="a" * 64,
            end_ms=2_000,
            metadata=metadata,
            target_team="Fnatic",
        )

        self.assertEqual(len(index.selected_map_games), 1)
        candidate = index.selected_map_games[0]
        self.assertEqual(candidate.series_key, binding.series_key)
        self.assertEqual(candidate.ordinal, 1)
        self.assertEqual(candidate.official_map, "Ascent")
        self.assertEqual(set(candidate.team_keys), {"fnatic", "koi"})
        self.assertEqual(candidate.observed_team_names, ())
        self.assertIn("provider_game_id:226457", candidate.identity_evidence)

    def test_default_context_records_the_exact_vlr_only_binding(self):
        context = default_recorded_context(ROOT)
        binding = context.source_binding(SOURCE_SHA256)

        self.assertIsNotNone(binding)
        self.assertEqual(binding.provider, "vlr")
        self.assertEqual(binding.provider_game_id, "226457")
        self.assertEqual(binding.map_ordinal, 1)
        self.assertEqual(context.metadata.resolve_team("FNC"), "fnatic")
        self.assertEqual(context.metadata.resolve_team("MKOI"), "koi")
        game = context.map_game_context(binding.series_key, binding.map_ordinal)
        self.assertEqual(game["official_map"], "Ascent")
        self.assertEqual(game["scores"], {"fnatic": 13, "koi": 7})
        self.assertEqual(game["picked_by"], "fnatic")
        self.assertEqual(game["duration"], "47:44")
        self.assertEqual(game["provider_game_ids"], {"vlr": "226457"})
        self.assertEqual(game["compositions"]["fnatic"]["Alfajer"], "Chamber")
        self.assertEqual({row["provider"] for row in game["provenance"]}, {"vlr"})


if __name__ == "__main__":
    unittest.main()
