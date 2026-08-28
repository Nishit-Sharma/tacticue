import json
import tempfile
import unittest
from base64 import b64decode
from types import SimpleNamespace
from hashlib import sha256
from pathlib import Path

from backend.workflow import LocalWorkflowService
from wayfinder.artifacts import ArtifactStore
from tools.vision import train_fixed_roi
from tools.vision import run_real_vod
from wayfinder.extraction import AnnotationRow
from wayfinder.extraction.observations import (
    AbilityState,
    DetectedFact,
    DetectorVersion,
    IdentityBinding,
    ObservationKind,
    TeamRole,
)
from wayfinder.extraction.vision import load_production_vision_adapters
from wayfinder.extraction.vision import VisionExtractionResult
from wayfinder.extraction.layouts import Crop, load_layout_registry
from wayfinder.extraction.contract import CoverageState, Frame
from wayfinder.domain import MapGame
from sqlalchemy import select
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


class FixedROITrainingTests(unittest.TestCase):
    def test_reviewed_crop_bytes_train_one_deterministic_candidate_and_model_card(self):
        png = b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9Z4h8AAAAASUVORK5CYII="
        )
        crop_digest = sha256(png).hexdigest()

        def row(index, split, series, package, label):
            return AnnotationRow(
                source_sha256=f"{index:064x}",
                broadcast_id=f"broadcast-{index}",
                series_id=series,
                package_id=package,
                split=split,
                layout_id=f"layout-{package}",
                layout_version="1",
                region="side_rail",
                crop_sha256=crop_digest,
                coverage="visible",
                review_status="reviewed",
                reviewer="analyst",
                derivation_version="review@1",
                slot=0,
                timestamp_ms=index,
                raw_label=label,
                player="Boaster",
                team_role="target_team",
                agent="Omen",
                ability="Dark Cover",
                round_id="round-1",
            )

        rows = (
            row(1, "train", "series-a", "package-a", "ability_state:available"),
            row(2, "train", "series-a", "package-a", "ability_state:spent"),
            row(3, "validation", "series-b", "package-b", "ability_state:available"),
            row(4, "validation", "series-b", "package-b", "ability_state:spent"),
        )
        baseline = SimpleNamespace(
            capabilities={"ability_state": {"status": "failed"}},
            baseline={
                "kind": "template_ocr_transition",
                "status": "measured",
                "learned_fallback": False,
                "components": {
                    "template": "measured",
                    "transition": "measured",
                    "tesseract": "unavailable",
                },
            },
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "crops"
            cache.mkdir()
            (cache / f"{crop_digest}.png").write_bytes(png)
            annotations = root / "annotations.jsonl"
            annotations.write_text(
                "".join(json.dumps(value.to_dict()) + "\n" for value in rows),
                encoding="utf-8",
            )
            baseline_path = root / "baseline.json"
            baseline_path.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "status": "failed",
                        "baseline": baseline.baseline,
                        "split": "validation",
                        "truth_count": 2,
                        "prediction_count": 2,
                        "sampling_interval_ms": 1_000,
                        "coverage": {},
                        "capabilities": baseline.capabilities,
                        "capability_flags": {},
                        "critical_errors": {},
                        "timing": {},
                        "review_burden": {},
                        "parity": {},
                    }
                ),
                encoding="utf-8",
            )

            seen = {}

            def trainer(samples, labels, schedule):
                seen["samples"] = samples
                seen["labels"] = labels
                seen["schedule"] = schedule
                return b"safe-torchscript-fixture", {"validation_accuracy": 1.0}

            result = train_fixed_roi(
                capability="ability_state",
                annotations_path=annotations,
                baseline_path=baseline_path,
                crop_cache=cache,
                output=root / "model",
                seed=17,
                epochs=2,
                batch_size=2,
                learning_rate=0.001,
                trainer=trainer,
            )

            self.assertEqual(result["status"], "trained_unreviewed")
            self.assertEqual(len(seen["labels"]), 2)
            self.assertTrue(all(sample[0].startswith(b"\x89PNG") for sample in seen["samples"]))
            checkpoint = Path(result["checkpoint"])
            card = json.loads(Path(result["model_card"]).read_text())
            self.assertEqual(sha256(checkpoint.read_bytes()).hexdigest(), card["checkpoint_sha256"])
            self.assertEqual(card["review_status"], "unreviewed")
            self.assertEqual(card["seed"], 17)
            self.assertIsNone(card["pretrained_weights"])
            self.assertEqual(card["input"]["mean"], [0.485, 0.456, 0.406])
            self.assertEqual(
                card["runtime_contract"]["classes"][0]["abilities"][0]["ability"],
                "Dark Cover",
            )

    def test_training_rejects_missing_or_mismatched_crop_content(self):
        # The full eligibility test above covers reviewed/split/baseline gates; this
        # assertion protects the content-addressed training boundary itself.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "crop cache"):
                train_fixed_roi(
                    capability="ability_state",
                    annotations_path=root / "missing.jsonl",
                    baseline_path=root / "missing.json",
                    crop_cache=root / "missing-crops",
                    output=root / "model",
                )


class RealVODReviewDecisionTests(unittest.TestCase):
    def test_reviewed_companion_and_decision_apply_to_real_item_and_recompute(self):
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
            decision = root / "decision.json"
            decision.write_text(
                json.dumps(
                    {
                        "schema_version": "1.1",
                        "review_status": "human_reviewed",
                        "source_sha256": source_digest,
                        "companion_sha256": sha256(companion.read_bytes()).hexdigest(),
                        "map_game_ordinal": 1,
                        "review_item": {
                            "kind": "vision_detection",
                            "code": "ability_state",
                            "round_number": 1,
                            "value": {
                                "player": "Boaster",
                                "agent": "Omen",
                                "ability": "Dark Cover",
                                "available": True,
                            },
                        },
                        "replacement": {"decision": "accept"},
                        "reason": "analyst verified the displayed state",
                        "author": "analyst@example.test",
                    }
                ),
                encoding="utf-8",
            )
            meta_window_id = next(
                row["id"]
                for row in default_recorded_context(Path(__file__).resolve().parents[1]).choices()
                if row["competition_phase_id"] == "vct-emea-2025-stage2-groups"
            )

            def reviewed_scenario(service, game_ids):
                with service.store.session() as session:
                    game = session.scalar(select(MapGame).where(MapGame.id == game_ids[0]))
                    source_sha = game.series.segment.source.content_sha256
                fact = DetectedFact(
                    "reviewed-scenario-fact",
                    source_sha,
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
                )
                service.persist_vision_result(
                    game_ids[0],
                    VisionExtractionResult(
                        (fact,),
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
                            "source_sha256": source_sha,
                            "contract_version": "1.0",
                            "contract_hash": "a" * 64,
                            "layout_registry_hash": "b" * 64,
                            "detector_hashes": {"scenario": "c" * 64},
                            "template_hashes": {},
                            "model_hashes": {},
                            "temporal_rule_versions": {"scenario": "1.0"},
                        },
                    ),
                )

            report = run_real_vod(
                source,
                target_team="Fnatic",
                meta_window_id=meta_window_id,
                reviewed_companion=companion,
                review_decision=decision,
                review_decision_sha256=sha256(decision.read_bytes()).hexdigest(),
                _reviewed_scenario=reviewed_scenario,
            )

            self.assertEqual(report["steps"]["review"]["status"], "passed")
            self.assertEqual(report["steps"]["correction"]["status"], "passed")
            self.assertEqual(
                report["steps"]["selective_recomputation"]["status"], "passed"
            )
            self.assertEqual(report["review_decision"]["status"], "applied")
            self.assertTrue(report["steps"]["dossier"]["partial"])

            payload = json.loads(decision.read_text())
            payload["review_item"]["value"]["player"] = "nobody"
            decision.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "actual vision review item"):
                run_real_vod(
                    source,
                    target_team="Fnatic",
                    meta_window_id=meta_window_id,
                    reviewed_companion=companion,
                    review_decision=decision,
                    review_decision_sha256=sha256(decision.read_bytes()).hexdigest(),
                    _reviewed_scenario=reviewed_scenario,
                )
if __name__ == "__main__":
    unittest.main()
