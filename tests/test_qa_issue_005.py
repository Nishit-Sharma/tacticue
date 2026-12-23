import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from wayfinder.extraction.automatic_broadcast import BroadcastCandidateDetector
from wayfinder.extraction import BroadcastInterval, BroadcastState
from wayfinder.extraction.abilities import AbilityRuleSet, AbilityTransitionRule
from wayfinder.extraction.contract import Frame
from wayfinder.extraction.decode import DecodeStopped
from wayfinder.extraction.observations import TeamRole
from wayfinder.extraction.vision import extract_candidate, roster
from wayfinder.game_state import reconstruct_game_state
from wayfinder.indexer import (
    MetadataCatalog,
    SeriesMetadata,
    SourceBinding,
    build_broadcast_index,
)
from wayfinder.recorded_context import default_recorded_context
from wayfinder.rounds import RoundSignal, RoundSignalKind


ROOT = Path(__file__).parents[1]
SOURCE_SHA256 = "f94e75da851303216d40be486882984742dd29ee05501836cd4ca7b46e900f64"
NRG_SOURCE_SHA256 = "2de6bf1c56ccae908c55d2fb388ca378e5f2d5344faef7a40197f9ebae8706fc"
NRG_FULL_MAP_SHA256 = "50c3a6d56f7d93cd5055a7fca13c78a1877808597658bc1d3122880aa20e4ede"
NRG_FNC_BROADCAST_SHA256 = "f896079bbe1debb14574fc0f35d1a1d0c80eead07f7d51aeb0470903e08cee3d"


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
            hud_player_order=(
                "nataNk",
                "MONSTEERR",
                "flyuh",
                "Filu",
                "baddyG",
                "Chronicle",
                "kaajak",
                "Boaster",
                "Alfajer",
                "crashies",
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
        self.assertEqual(
            binding.hud_player_order,
            (
                "nataNk",
                "MONSTEERR",
                "flyuh",
                "Filu",
                "baddyG",
                "Chronicle",
                "kaajak",
                "Boaster",
                "Alfajer",
                "crashies",
            ),
        )
        self.assertEqual(context.metadata.resolve_team("FNC"), "fnatic")
        self.assertEqual(context.metadata.resolve_team("MKOI"), "koi")
        self.assertEqual(
            context.source_window(SOURCE_SHA256).competition_phase_id,
            "vct-emea-2025-stage2-groups",
        )
        game = context.map_game_context(binding.series_key, binding.map_ordinal)
        self.assertEqual(game["official_map"], "Ascent")
        self.assertEqual(game["scores"], {"fnatic": 13, "koi": 7})
        self.assertEqual(game["picked_by"], "fnatic")
        self.assertEqual(game["duration"], "47:44")
        self.assertEqual(game["provider_game_ids"], {"vlr": "226457"})
        self.assertEqual(game["compositions"]["fnatic"]["Alfajer"], "Chamber")
        self.assertEqual({row["provider"] for row in game["provenance"]}, {"vlr"})

        players, unresolved = roster(game, "fnatic")
        self.assertEqual(len(players), 10)
        self.assertIsNone(unresolved)

        _players, bindings = roster(game, "fnatic", binding.hud_player_order)
        self.assertEqual(
            [bindings[slot].player for slot in range(10)],
            [
                "nataNk",
                "MONSTEERR",
                "flyuh",
                "Filu",
                "baddyG",
                "Chronicle",
                "kaajak",
                "Boaster",
                "Alfajer",
                "crashies",
            ],
        )
        self.assertEqual(
            [bindings[slot].team_role for slot in range(10)],
            [TeamRole.OPPONENT] * 5 + [TeamRole.TARGET] * 5,
        )
        self.assertIsNone(
            roster(
                game,
                "fnatic",
                (*binding.hud_player_order[:-1], "unknown-player"),
            )[1]
        )

        nrg_binding = context.source_binding(NRG_SOURCE_SHA256)
        self.assertEqual(nrg_binding, context.source_binding(NRG_FULL_MAP_SHA256))
        self.assertEqual(
            nrg_binding.hud_player_order,
            (
                "grubinho",
                "ara",
                "Cloud",
                "Flickless",
                "westside",
                "skuba",
                "brawk",
                "Ethan",
                "s0m",
                "mada",
            ),
        )
        broadcast_segments = context.source_segments(NRG_FNC_BROADCAST_SHA256)
        self.assertEqual(
            [(row.map_ordinal, row.start_ms, row.end_ms) for row in broadcast_segments],
            [
                (1, 5_040_000, 7_440_000),
                (2, 7_950_000, 10_590_000),
                (3, 10_800_000, 13_950_000),
                (4, 14_490_000, 18_450_000),
                (5, 18_840_000, 25_860_000),
            ],
        )
        self.assertTrue(
            all(
                row.segment_review_status == "unreviewed_candidate"
                for row in broadcast_segments
            )
        )
        self.assertEqual(
            context.source_binding(
                NRG_FNC_BROADCAST_SHA256,
                "valorant-champions-2025-nrg-fnatic-final",
                5,
            ),
            broadcast_segments[-1],
        )

    def test_extract_candidate_uses_exact_source_hud_order_and_rejects_mismatch(self):
        context = default_recorded_context(ROOT)
        window = next(
            row["id"]
            for row in context.choices()
            if row["patch_window_id"] == "vct-emea-stage2-patch-a"
        )
        game_state = reconstruct_game_state(
            (BroadcastInterval(0, 5_000, BroadcastState.LIVE_OBSERVER_FEED, 1.0),),
            tuple(
                RoundSignal(timestamp, kind, "reviewed", 1, reviewed=True)
                for timestamp, kind in (
                    (1_000, RoundSignalKind.SETUP),
                    (1_500, RoundSignalKind.LIVE_START),
                    (4_000, RoundSignalKind.ROUND_OUTCOME),
                )
            ),
        )
        candidate = SimpleNamespace(
            series_key="vct-emea-2025-stage2-koi-fnatic",
            ordinal=1,
            official_map="Ascent",
            team_keys=("koi", "fnatic"),
            start_ms=0,
            end_ms=5_000,
        )
        rules = AbilityRuleSet(
            "vct-emea-stage2-patch-a",
            "candidate@test",
            (AbilityTransitionRule("Omen", "Shrouded Step", 2, hud_slot="C"),),
            complete_agent_coverage=False,
            coverage_reason="binding integration test",
        )
        visited = []

        def classifier(_crop, binding):
            visited.append(binding.player)
            return None

        def visit(_source, plan, visitor, *, source_id):
            timestamp = plan.timestamps_ms[0]
            visitor(
                Frame(
                    source_id,
                    timestamp,
                    timestamp // 33,
                    1920,
                    1080,
                    np.zeros((1080, 1920, 3), dtype=np.uint8),
                )
            )
            return SimpleNamespace(backend="generated"), 30.0

        adapters = {
            "ability_classifier": classifier,
            "ability_rules": rules,
            "ability_package_ids": {"vct-emea-2025-stage2"},
            "model_hashes": {"ability_classifier": "a" * 64},
        }
        with patch("wayfinder.extraction.vision.visit_selective", side_effect=visit):
            extract_candidate(
                source_path=Path("unused.mp4"),
                source_sha256=SOURCE_SHA256,
                readable_end_ms=5_000,
                candidate=candidate,
                game_state=game_state,
                game_id=1,
                target_team="Fnatic",
                meta_window_id=window,
                recorded_context=context,
                adapters=adapters,
            )
            self.assertEqual(
                visited,
                list(context.source_binding(SOURCE_SHA256).hud_player_order),
            )

            visited.clear()
            extract_candidate(
                source_path=Path("unused.mp4"),
                source_sha256=SOURCE_SHA256,
                readable_end_ms=5_000,
                candidate=SimpleNamespace(**{**vars(candidate), "ordinal": 2}),
                game_state=game_state,
                game_id=2,
                target_team="Fnatic",
                meta_window_id=window,
                recorded_context=context,
                adapters=adapters,
            )
            self.assertEqual(visited, [])

        with patch("wayfinder.extraction.vision.visit_selective", side_effect=DecodeStopped("cut off", "hardware, then software")):
            unread = extract_candidate(
                source_path=Path("unused.mp4"),
                source_sha256=SOURCE_SHA256,
                readable_end_ms=5_000,
                candidate=candidate,
                game_state=game_state,
                game_id=1,
                target_team="Fnatic",
                meta_window_id=window,
                recorded_context=context,
                adapters=adapters,
            )
        self.assertEqual((unread.facts, unread.backends), ((), ("hardware, then software",)))

    def test_review_candidates_keep_offsets_replays_and_review_gates_consistent(self):
        five_minute = json.loads(
            (ROOT / "data/vision/five-minute-ability-objective-review-candidate.json")
            .read_text(encoding="utf-8")
        )
        nrg = json.loads(
            (ROOT / "data/vision/nrg-giantx-haven-review-candidate.json").read_text(
                encoding="utf-8"
            )
        )

        self.assertFalse(five_minute["ground_truth"])
        self.assertEqual(five_minute["review_status"], "partially_reviewed")
        ability_times = [row["timestamp_ms"] for row in five_minute["ability_uses"]]
        self.assertEqual(ability_times, sorted(ability_times))
        self.assertTrue(
            all(
                row["review_status"] == "human_reviewed"
                for row in five_minute["ability_uses"]
                + five_minute["objective_events"]
            )
        )

        self.assertFalse(nrg["ground_truth"])
        self.assertEqual(nrg["review_status"], "partially_reviewed")
        self.assertEqual(
            nrg["reviewed_round_scope"],
            {
                "round_count": 2,
                "round_ids": ["1", "2"],
                "killfeed_event_counts": {"1": 6, "2": 2},
                "review_status": "human_reviewed",
            },
        )
        kill_times = [row["timestamp_ms"] for row in nrg["killfeed_events"]]
        self.assertEqual(kill_times, sorted(kill_times))
        self.assertTrue(
            all(
                row["source_timestamp_ms"]
                == nrg["source_offset_ms"] + row["timestamp_ms"]
                and row["review_status"] == "human_reviewed"
                for row in nrg["killfeed_events"]
            )
        )
        self.assertEqual(
            [row["round_id"] for row in nrg["killfeed_events"]],
            ["1"] * 6 + ["2"] * 2,
        )
        self.assertTrue(
            all(
                not interval["start_ms"] <= timestamp < interval["end_ms"]
                for timestamp in kill_times
                for interval in nrg["broadcast_intervals"]
                if interval["state"] == "replay"
            )
        )
        self.assertTrue(
            all(
                row["source_timestamp_ms"]
                == nrg["source_offset_ms"] + row["timestamp_ms"]
                and row["review_status"] == "human_reviewed"
                for row in nrg["objective_events"]
            )
        )
        spike_deaths = nrg["spike_detonation_deaths"]
        self.assertNotIn("unresolved_killfeed_rows", nrg)
        self.assertEqual(len(spike_deaths), 1)
        self.assertEqual(spike_deaths[0]["round_id"], "2")
        self.assertEqual(spike_deaths[0]["cause"], "spike_detonation")
        self.assertFalse(spike_deaths[0]["ordinary_kills"])
        self.assertEqual(spike_deaths[0]["review_status"], "human_reviewed")
        self.assertEqual(
            spike_deaths[0]["source_start_ms"],
            nrg["source_offset_ms"] + spike_deaths[0]["start_ms"],
        )
        self.assertEqual(
            spike_deaths[0]["source_end_ms"],
            nrg["source_offset_ms"] + spike_deaths[0]["end_ms"],
        )
        self.assertIn("kill money", spike_deaths[0]["tactical_interpretation"])
        self.assertIn("ultimate progress", spike_deaths[0]["tactical_interpretation"])


if __name__ == "__main__":
    unittest.main()
