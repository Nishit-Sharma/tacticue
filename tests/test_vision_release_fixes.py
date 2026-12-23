import json
import tempfile
import unittest
from unittest import mock
from hashlib import sha256
from pathlib import Path

from sqlalchemy import select

from backend.workflow import LocalWorkflowService
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import StageRun
from wayfinder.review import ReviewService
from wayfinder.extraction.observations import (
    AbilityState,
    DetectedFact,
    DetectorVersion,
    ObservationKind,
    TeamRole,
)
from wayfinder.extraction.vision import load_production_vision_adapters
from wayfinder.extraction.vision import VisionExtractionResult
from wayfinder.extraction.layouts import load_layout_registry
from wayfinder.extraction.contract import CoverageState, Frame
from wayfinder.store import WayfinderStore
from wayfinder.recorded_context import default_recorded_context


class ProductionVisionConstructionTests(unittest.TestCase):
    def test_production_construction_uses_safe_baseline_and_reviewed_hash_bound_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            cache.mkdir()
            rules = {
                "patch_window_id": "vct-2025-stage2",
                "rule_version": "reviewed-test@1",
                "complete_agent_coverage": False,
                "coverage_reason": "test subset",
                "rules": [
                    {
                        "agent": "Sova",
                        "ability": "Recon Bolt",
                        "max_charges": 1,
                        "rechargeable": True,
                    }
                ],
            }
            rules_bytes = json.dumps(rules, sort_keys=True).encode()
            rules_digest = sha256(rules_bytes).hexdigest()
            (cache / f"{rules_digest}.json").write_bytes(rules_bytes)
            import cv2
            import numpy as np

            ok, encoded = cv2.imencode(".png", np.array([[0, 255], [255, 0]], dtype=np.uint8))
            self.assertTrue(ok)
            template_bytes = encoded.tobytes()
            template_digest = sha256(template_bytes).hexdigest()
            (cache / f"{template_digest}.png").write_bytes(template_bytes)
            source_bytes = b"reviewed objective-template Broadcast VOD"
            source_digest = sha256(source_bytes).hexdigest()
            (cache / f"{source_digest}.mp4").write_bytes(source_bytes)
            layout = {
                "schema_version": "1.0",
                "layouts": [
                    {
                        "layout_id": "reviewed-objective-layout",
                        "layout_version": "1",
                        "package_id": "vct-emea-2025-stage2",
                        "width": 2,
                        "height": 2,
                        "source_sha256": [source_digest],
                        "regions": {"objective": [0, 0, 1, 1]},
                    }
                ],
            }
            layout_bytes = json.dumps(layout, sort_keys=True).encode()
            layout_digest = sha256(layout_bytes).hexdigest()
            (cache / f"{layout_digest}.json").write_bytes(layout_bytes)
            review = {
                "schema_version": "1.0",
                "review_status": "reviewed",
                "reviewer": "test-analyst",
                "reviewed_at": "2026-08-23T12:00:00+00:00",
                "source_vod_path": f"{source_digest}.mp4",
                "source_vod_sha256": source_digest,
                "crop_path": f"{template_digest}.png",
                "crop_sha256": template_digest,
                "layout_registry_path": f"{layout_digest}.json",
                "layout_registry_sha256": layout_digest,
                "layout_id": "reviewed-objective-layout",
                "layout_version": "1",
                "package_id": "vct-emea-2025-stage2",
                "patch_window_id": "vct-2025-stage2",
                "template_sha256": template_digest,
                "calibration": {
                    "state": "planted",
                    "threshold": 0.99,
                    "terminal": False,
                },
            }
            review_bytes = json.dumps(review, sort_keys=True).encode()
            review_digest = sha256(review_bytes).hexdigest()
            (cache / f"{review_digest}.json").write_bytes(review_bytes)
            manifest = {
                "schema_version": "1.0",
                "review_status": "reviewed",
                "assets": [
                    {
                        "kind": "ability_rules",
                        "name": "stage2-rules",
                        "relative_path": f"{rules_digest}.json",
                        "sha256": rules_digest,
                        "review_status": "reviewed",
                    },
                    {
                        "kind": "objective_template",
                        "name": "planted",
                        "relative_path": f"{template_digest}.png",
                        "sha256": template_digest,
                        "package_id": "vct-emea-2025-stage2",
                        "state": "planted",
                        "threshold": 0.99,
                        "terminal": False,
                        "review_record_path": f"{review_digest}.json",
                        "review_record_sha256": review_digest,
                    },
                ],
            }
            manifest_path = root / "runtime.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            manifest_digest = sha256(manifest_path.read_bytes()).hexdigest()

            adapters = load_production_vision_adapters(
                Path(__file__).resolve().parents[1],
                manifest_path=manifest_path,
                manifest_sha256=manifest_digest,
                cache_root=cache,
            )
            self.assertIn("killfeed_reader", adapters)
            self.assertEqual(adapters["ability_rules"].rule_version, "reviewed-test@1")
            self.assertIn("killfeed_reader", adapters["template_hashes"])
            self.assertEqual(
                adapters["template_hashes"]["runtime_manifest"], manifest_digest
            )
            self.assertEqual(adapters["template_hashes"]["ability_rules"], rules_digest)
            self.assertIn("objective_reader", adapters)
            self.assertIn("objective_reader", adapters["template_hashes"])
            self.assertNotIn("ability_classifier", adapters)
            layout_profile = load_layout_registry(
                cache / f"{layout_digest}.json"
            ).layouts[0]
            frame = Frame(
                source_digest,
                0,
                0,
                2,
                2,
                np.zeros((2, 2, 3), dtype=np.uint8),
            )
            mismatched = adapters["objective_reader"].for_patch("another-window")
            self.assertEqual(
                mismatched.read(frame, layout_profile, (), round_id="1").coverage,
                CoverageState.UNREADABLE,
            )

            store = WayfinderStore(root / "wayfinder.sqlite3")
            try:
                service = LocalWorkflowService.production(
                    store,
                    ArtifactStore(root / "artifacts"),
                    root=Path(__file__).resolve().parents[1],
                    manifest_path=manifest_path,
                    manifest_sha256=manifest_digest,
                    cache_root=cache,
                )
                self.assertIn("killfeed_reader", service.vision_adapters)
                self.assertIn("ability_rules", service.vision_adapters)
            finally:
                store.close()

    def test_production_construction_fails_closed_without_reviewed_assets(self):
        adapters = load_production_vision_adapters(Path(__file__).resolve().parents[1])
        self.assertIn("killfeed_reader", adapters)
        self.assertNotIn("ability_classifier", adapters)
        self.assertNotIn("ability_rules", adapters)
        self.assertNotIn("objective_reader", adapters)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "runtime.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "review_status": "reviewed",
                        "assets": [],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "manifest hash"):
                load_production_vision_adapters(
                    Path(__file__).resolve().parents[1],
                    manifest_path=manifest,
                    manifest_sha256="0" * 64,
                    cache_root=root / "cache",
                )


class ReviewDecisionTests(unittest.TestCase):
    def test_an_accepted_vision_fact_is_resolved_and_recomputes_the_report(self):
        from tests.test_end_to_end import _reviewed_manifest, _video

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "broadcast.mp4"
            _video(source)
            source_digest = sha256(source.read_bytes()).hexdigest()
            companion = root / "reviewed.json"
            companion.write_text(
                json.dumps(_reviewed_manifest(source_digest)), encoding="utf-8"
            )
            meta_window_id = next(
                row["id"]
                for row in default_recorded_context(Path(__file__).resolve().parents[1]).choices()
                if row["competition_phase_id"] == "vct-emea-2025-stage2-groups"
            )

            # The ability reader needs a real broadcast, so its result is given.
            scenario = VisionExtractionResult(
                (
                    DetectedFact(
                        "reviewed-scenario-fact",
                        source_digest,
                        2_300,
                        ObservationKind.ABILITY_STATE,
                        AbilityState(
                            TeamRole.TARGET,
                            "Boaster",
                            "Omen",
                            "Dark Cover",
                            available=True,
                        ),
                        DetectorVersion("reviewed-scenario", "1.0"),
                        0.99,
                        "side_rail",
                        layout_id="reviewed-scenario-layout",
                        layout_version="1.0",
                    ),
                ),
                (),
                (
                    {
                        "timestamp_ms": 2_300,
                        "end_ms": 2_301,
                        "lane": "side_rail",
                        "coverage": "visible",
                        "reason": "human-reviewed scenario",
                        "layout_id": "reviewed-scenario-layout",
                        "layout_version": "1.0",
                    },
                ),
                {
                    "source_sha256": source_digest,
                    "contract_version": "1.0",
                    "contract_hash": "a" * 64,
                    "layout_registry_hash": "b" * 64,
                    "detector_hashes": {"scenario": "c" * 64},
                    "template_hashes": {},
                    "model_hashes": {},
                    "temporal_rule_versions": {"scenario": "1.0"},
                },
            )
            reading = mock.patch("backend.workflow.extract_vision_candidate", return_value=scenario)
            reading.start()
            self.addCleanup(reading.stop)

            store = WayfinderStore(root / "wayfinder.sqlite3")
            self.addCleanup(store.close)
            service = LocalWorkflowService.production(
                store,
                ArtifactStore(root / "artifacts"),
                root=Path(__file__).resolve().parents[1],
                reviewed_companions={str(source.resolve()): companion},
            )
            batch = service.submit_batch(
                sources=[str(source)], target_team="Fnatic", meta_window_id=meta_window_id
            )
            service.run_batch(batch["id"])
            game_id = service.batch(batch["id"])["map_games"][0]["id"]

            def ability_item():
                items = ReviewService(store).review_items(map_game_id=game_id, include_resolved=True)
                item, = (
                    row for row in items if (row.kind, row.code) == ("vision_detection", "ability_state")
                )
                return item

            item = ability_item()
            self.assertFalse(item.resolved)
            correction = service.apply_correction(
                correction_kind=item.correction_kind,
                map_game_id=game_id,
                target_id=item.target_id,
                replacement={"decision": "accept"},
                reason="analyst verified the displayed state",
                author="analyst@example.test",
                review_item_key=item.key,
            )

            self.assertTrue(ability_item().resolved)
            with store.session() as session:
                recomputed = [
                    row.stage_key
                    for row in session.scalars(select(StageRun).where(StageRun.map_game_id == game_id))
                    if row.input_json.get("correction_id") == correction["id"]
                    and row.status == "completed"
                    and not row.stale
                ]
            self.assertTrue(recomputed)
            dossier = service.dossier(target_team="Fnatic", meta_window_id=meta_window_id)
            self.assertTrue(dossier["partial"])


if __name__ == "__main__":
    unittest.main()
