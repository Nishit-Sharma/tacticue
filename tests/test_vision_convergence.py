import json
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from tools.benchmark_m5 import benchmark_source
from wayfinder.artifacts import file_sha256
from wayfinder.accel.coreml import write_coreml_classifier_artifact_manifest
from wayfinder.extraction import AnnotationRow
from wayfinder.extraction.contract import Frame
from wayfinder.extraction.layouts import Crop
from wayfinder.extraction.observations import IdentityBinding, TeamRole
from wayfinder.extraction.vision import (
    load_production_vision_adapters,
    preprocess_ability_slot,
)
from tools.vision import train_fixed_roi


def _write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return file_sha256(path)


def _annotation(index, *, series, package, ability, state, crop_sha256, split="test"):
    return AnnotationRow(
        source_sha256=f"{index:064x}",
        broadcast_id=f"broadcast-{index}",
        series_id=series,
        package_id=package,
        split=split,
        layout_id=f"layout-{package}",
        layout_version="1",
        region="side_rail",
        slot=0,
        crop_sha256=crop_sha256,
        coverage="visible",
        review_status="reviewed",
        reviewer="analyst",
        derivation_version="review@1",
        timestamp_ms=index,
        raw_label=f"ability_state:{state}",
        player="Boaster",
        team_role="target_team",
        agent="Omen",
        ability=ability,
        round_id="round-1",
    )


def _runtime_contract():
    return {
        "task": "fixed_roi_ability_slot_classifier",
        "region": "side_rail",
        "package_ids": ["package-a", "package-b"],
        "input": {
            "name": "images",
            "shape": [1, 3, 2, 2],
            "dtype": "float32",
            "channel_order": "RGB",
            "resize_rule": "stretch_bilinear",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "output": {"name": "logits"},
        "classes": [
            {
                "agent": "Omen",
                "life_state": "alive",
                "abilities": [
                    {
                        "ability": "Dark Cover",
                        "state": None,
                        "available": True,
                        "charges": 2,
                    },
                    {
                        "ability": "Paranoia",
                        "state": None,
                        "available": True,
                        "charges": 1,
                    },
                ],
            },
            {"agent": "Omen", "life_state": "dead", "abilities": []},
        ],
        "min_confidence": 0.9,
    }


def _parity_evidence(checkpoint_sha, coreml_sha, runtime):
    from wayfinder.vision_release import ability_runtime_contract_sha256

    return {
        "status": "passed",
        "cpu_fp32": "passed",
        "coreml_fp16": "passed",
        "onnx_runtime": "unavailable",
        "nvidia": "unavailable",
        "review_status": "reviewed",
        "model_id": "ability-state",
        "model_version": "1",
        "checkpoint_sha256": checkpoint_sha,
        "cpu_artifact_sha256": checkpoint_sha,
        "coreml_artifact_sha256": coreml_sha,
        "runtime_contract_sha256": ability_runtime_contract_sha256(runtime),
    }


def _promoted_bundle(root):
    import torch

    cache = root / "cache"
    cache.mkdir()

    class FixedAbilityClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scores", torch.tensor([[10.0, 0.0]]))

        def forward(self, value):
            return self.scores + value.sum() * 0

    checkpoint = cache / "ability.torchscript"
    torch.jit.save(
        torch.jit.trace(FixedAbilityClassifier().eval(), torch.zeros((1, 3, 2, 2))),
        checkpoint,
    )
    checkpoint_sha = file_sha256(checkpoint)
    rollback = cache / "ability-rollback.torchscript"
    rollback.write_bytes(b"previous reviewed checkpoint")
    rollback_sha = file_sha256(rollback)
    coreml = cache / "ability.mlpackage"
    coreml.write_bytes(b"reviewed coreml artifact")
    coreml_sha = file_sha256(coreml)

    corpus = cache / "corpus.jsonl"
    rows = (
        _annotation(
            1,
            series="series-a",
            package="package-a",
            ability="Dark Cover",
            state="available:2",
            crop_sha256="1" * 64,
        ),
        _annotation(
            2,
            series="series-b",
            package="package-b",
            ability="Paranoia",
            state="available:1",
            crop_sha256="2" * 64,
        ),
    )
    corpus.write_text(
        "".join(json.dumps(row.to_dict(), sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    corpus_sha = file_sha256(corpus)
    prediction = cache / "predictions.jsonl"
    prediction.write_text(corpus.read_text(encoding="utf-8"), encoding="utf-8")
    prediction_sha = file_sha256(prediction)
    split_lineage = {
        "train": {"broadcast_ids": [], "series_ids": [], "package_ids": []},
        "validation": {"broadcast_ids": [], "series_ids": [], "package_ids": []},
        "test": {
            "broadcast_ids": ["broadcast-1", "broadcast-2"],
            "series_ids": ["series-a", "series-b"],
            "package_ids": ["package-a", "package-b"],
        },
    }
    parity = cache / "parity.json"
    parity_value = _parity_evidence(checkpoint_sha, coreml_sha, _runtime_contract())
    parity_sha = _write_json(parity, parity_value)
    gate = cache / "gate.json"
    gate_value = {
        "schema_version": "1.0",
        "status": "passed",
        "split": "test",
        "capabilities": {"ability_state": {"status": "passed"}},
        "critical_errors": {
            "replay_leakage": 0,
            "cross_round_duplicates": 0,
            "wrong_player_critical_events": 0,
        },
        "timing": {"status": "passed"},
        "review_burden": {"status": "passed"},
        "parity": parity_value,
        "checkpoint_sha256": checkpoint_sha,
        "corpus_sha256": corpus_sha,
        "prediction_sha256": prediction_sha,
    }
    gate_sha = _write_json(gate, gate_value)
    card = cache / "model-card.json"
    card_value = {
        "schema_version": "1.0",
        "model_id": "ability-state",
        "model_version": "1",
        "architecture": "mobilenet_v3_small",
        "capability": "ability_state",
        "checkpoint_sha256": checkpoint_sha,
        "corpus_sha256": corpus_sha,
        "prediction_sha256": prediction_sha,
        "gate_report_sha256": gate_sha,
        "parity_report_sha256": parity_sha,
        "coreml_artifact_sha256": coreml_sha,
        "split_lineage": split_lineage,
        "cpu_oracle": "fp32",
        "coreml_parity": "passed",
        "rollback_model_id": "ability-state@0",
        "rollback_checkpoint_sha256": rollback_sha,
        "supported_agents": ["Omen"],
        "supported_abilities": ["Dark Cover", "Paranoia"],
        "runtime_contract": _runtime_contract(),
    }
    card_sha = _write_json(card, card_value)
    promotion = cache / "promotion.json"
    promotion_value = {
        "schema_version": "1.0",
        "status": "promoted",
        "model_id": "ability-state",
        "model_version": "1",
        "architecture": "mobilenet_v3_small",
        "capability": "ability_state",
        "checkpoint_sha256": checkpoint_sha,
        "corpus_sha256": corpus_sha,
        "prediction_sha256": prediction_sha,
        "gate_report_sha256": gate_sha,
        "parity_report_sha256": parity_sha,
        "coreml_artifact_sha256": coreml_sha,
        "model_card_sha256": card_sha,
        "rollback_model_id": "ability-state@0",
        "rollback_checkpoint_sha256": rollback_sha,
        "split_lineage": split_lineage,
        "capability_flags": {"full_core_vision": False},
    }
    promotion_sha = _write_json(promotion, promotion_value)
    asset = {
        "kind": "ability_classifier",
        "name": "side-rail-state",
        "relative_path": checkpoint.name,
        "sha256": checkpoint_sha,
        "promotion_record_path": promotion.name,
        "promotion_record_sha256": promotion_sha,
        "model_card_path": card.name,
        "model_card_sha256": card_sha,
        "gate_report_path": gate.name,
        "gate_report_sha256": gate_sha,
        "parity_report_path": parity.name,
        "parity_report_sha256": parity_sha,
        "corpus_path": corpus.name,
        "corpus_sha256": corpus_sha,
        "prediction_path": prediction.name,
        "prediction_sha256": prediction_sha,
        "rollback_path": rollback.name,
        "rollback_sha256": rollback_sha,
    }
    return cache, asset, parity


class PromotedAbilityRuntimeTests(unittest.TestCase):
    def test_production_classifier_requires_one_hash_bound_promotion_lineage(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache, asset, parity = _promoted_bundle(root)
            manifest = root / "runtime.json"
            manifest_sha = _write_json(
                manifest,
                {"schema_version": "1.0", "review_status": "reviewed", "assets": [asset]},
            )
            adapters = load_production_vision_adapters(
                Path(__file__).resolve().parents[1],
                manifest_path=manifest,
                manifest_sha256=manifest_sha,
                cache_root=cache,
            )
            reading = adapters["ability_classifier"](
                Crop("side_rail:0", (0, 0, 2, 2), np.zeros((2, 2, 3), dtype=np.uint8)),
                IdentityBinding(TeamRole.TARGET, "fnatic:boaster", 0, "Boaster", "Omen"),
            )
            self.assertEqual(
                [value.value.ability for value in reading.abilities],
                ["Dark Cover", "Paranoia"],
            )
            self.assertEqual(
                adapters["ability_package_ids"], {"package-a", "package-b"}
            )

            parity.write_text(
                json.dumps({**json.loads(parity.read_text()), "checkpoint_sha256": "0" * 64}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "parity.*hash"):
                load_production_vision_adapters(
                    Path(__file__).resolve().parents[1],
                    manifest_path=manifest,
                    manifest_sha256=manifest_sha,
                    cache_root=cache,
                )


class WholeSlotTrainingTests(unittest.TestCase):
    def test_two_ability_rows_become_one_whole_slot_training_sample(self):
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "crops"
            cache.mkdir()
            rows = []
            for index, split, series, package, states in (
                (10, "train", "series-a", "package-a", ("available:2", "available:1")),
                (11, "train", "series-a", "package-a", ("spent", "available:1")),
                (20, "validation", "series-b", "package-b", ("available:2", "available:1")),
                (21, "validation", "series-b", "package-b", ("spent", "available:1")),
                (30, "test", "series-c", "package-c", ("spent", "spent")),
            ):
                ok, encoded = cv2.imencode(
                    ".png", np.full((2, 3, 3), index, dtype=np.uint8)
                )
                self.assertTrue(ok)
                content = encoded.tobytes()
                digest = sha256(content).hexdigest()
                (cache / f"{digest}.png").write_bytes(content)
                rows.extend(
                    (
                        _annotation(
                            index,
                            series=series,
                            package=package,
                            ability="Dark Cover",
                            state=states[0],
                            crop_sha256=digest,
                            split=split,
                        ),
                        _annotation(
                            index,
                            series=series,
                            package=package,
                            ability="Paranoia",
                            state=states[1],
                            crop_sha256=digest,
                            split=split,
                        ),
                    )
                )
            annotations = root / "annotations.jsonl"
            annotations.write_text(
                "".join(json.dumps(row.to_dict(), sort_keys=True) + "\n" for row in rows),
                encoding="utf-8",
            )
            baseline = root / "baseline.json"
            _write_json(
                baseline,
                {
                    "schema_version": "1.0",
                    "status": "failed",
                    "baseline": {
                        "kind": "template_ocr_transition",
                        "status": "measured",
                        "learned_fallback": False,
                        "components": {
                            "template": "measured",
                            "transition": "measured",
                            "tesseract": "unavailable",
                        },
                    },
                    "split": "validation",
                    "truth_count": 4,
                    "prediction_count": 0,
                    "sampling_interval_ms": 1000,
                    "coverage": {},
                    "capabilities": {"ability_state": {"status": "failed"}},
                    "capability_flags": {},
                    "critical_errors": {},
                    "timing": {},
                    "review_burden": {},
                    "parity": {},
                },
            )
            captured = {}

            def trainer(samples, labels, _schedule):
                captured["samples"] = samples
                captured["labels"] = labels
                return b"safe-torchscript-fixture", {"validation_accuracy": 1.0}

            result = train_fixed_roi(
                capability="ability_state",
                annotations_path=annotations,
                baseline_path=baseline,
                crop_cache=cache,
                output=root / "candidate",
                trainer=trainer,
            )
            card = json.loads(Path(result["model_card"]).read_text())

            self.assertEqual(len(captured["samples"]), 4)
            self.assertEqual(len(captured["labels"]), 2)
            classes = card["runtime_contract"]["classes"]
            self.assertEqual(len(classes), 2)
            self.assertTrue(
                all(
                    [ability["ability"] for ability in row["abilities"]]
                    == ["Dark Cover", "Paranoia"]
                    for row in classes
                )
            )
            self.assertEqual(
                card["runtime_contract"]["package_ids"], ["package-a", "package-b"]
            )
            metadata = json.loads(Path(result["cpu_metadata"]).read_text())
            self.assertEqual(metadata["runtime_contract"], card["runtime_contract"])
            self.assertEqual(metadata["review_status"], "unreviewed")


class FixedROICoreMLBenchmarkTests(unittest.TestCase):
    def test_runtime_preprocessing_is_color_order_independent(self):
        import numpy as np

        bgr = np.array(
            [[[1, 2, 3], [10, 20, 30]], [[4, 5, 6], [40, 50, 60]]],
            dtype=np.uint8,
        )
        rgb = bgr[:, :, ::-1].copy()
        np.testing.assert_allclose(
            preprocess_ability_slot(bgr, _runtime_contract(), pixel_format="bgr24"),
            preprocess_ability_slot(rgb, _runtime_contract(), pixel_format="rgb24"),
        )

    def test_coreml_logits_metadata_benchmarks_the_reviewed_side_rail_crop(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "broadcast.mp4"
            source.write_bytes(b"reviewed source")
            source_sha = file_sha256(source)
            pixels = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
            frame = Frame(source_sha, 0, 0, 4, 4, pixels=pixels, pixel_format="bgr24")
            stats = SimpleNamespace(
                planned_frames=1,
                frames_read=1,
                decode_ms=10.0,
                backend="videotoolbox",
                optimized=True,
                hardware_decode=True,
                copies=1,
                seeks=1,
                fallback_reason=None,
            )
            decoded = SimpleNamespace(stats=stats, fps=30.0, frames=(frame,))
            registry = root / "layouts.json"
            registry_sha = _write_json(
                registry,
                {
                    "schema_version": "1.0",
                    "layouts": [
                        {
                            "layout_id": "reviewed-layout",
                            "layout_version": "1",
                            "package_id": "package-a",
                            "width": 4,
                            "height": 4,
                            "source_sha256": [source_sha],
                            "regions": {"side_rail:0": [0.5, 0, 0.5, 1]},
                        }
                    ],
                },
            )
            runtime = _runtime_contract()
            runtime["package_ids"] = ["package-a"]
            checkpoint = root / "model.torchscript"
            checkpoint.write_bytes(b"reviewed torchscript")
            checkpoint_sha = file_sha256(checkpoint)
            cpu_metadata = root / "cpu.json"
            _write_json(
                cpu_metadata,
                {
                    "schema_version": "1.0",
                    "review_status": "reviewed",
                    "artifact_format": "torchscript",
                    "artifact_sha256": checkpoint_sha,
                    "checkpoint_sha256": checkpoint_sha,
                    "model_id": "ability-state",
                    "model_version": "1",
                    "provider": "pytorch-cpu-fp32",
                    "precision": "fp32",
                    "runtime_contract": runtime,
                    "provenance": "reviewed test",
                },
            )
            coreml = root / "model.mlpackage"
            coreml.write_bytes(b"reviewed mlprogram")
            coreml_metadata = write_coreml_classifier_artifact_manifest(
                coreml,
                checkpoint_sha256=checkpoint_sha,
                model_id="ability-state",
                model_version="1",
                runtime_contract=runtime,
                provenance="reviewed test export",
                review_status="reviewed",
            )
            expected = preprocess_ability_slot(pixels[:, 2:4], runtime)

            def runner(sample):
                np.testing.assert_allclose(sample, expected)
                return [0.9, 0.1]

            report = benchmark_source(
                source,
                timestamps_ms=(0,),
                decode=lambda *_args, **_kwargs: decoded,
                host={
                    "system": "Darwin",
                    "release": "25",
                    "machine": "arm64",
                    "processor": "Apple M5 Pro",
                    "target_m5_pro": True,
                    "memory_bytes": 24 * 1024**3,
                },
                cpu_artifact=checkpoint,
                cpu_metadata=cpu_metadata,
                cpu_metadata_sha256=file_sha256(cpu_metadata),
                coreml_artifact=coreml,
                coreml_metadata=coreml_metadata,
                coreml_metadata_sha256=file_sha256(coreml_metadata),
                layout_registry=registry,
                layout_registry_sha256=registry_sha,
                layout_id="reviewed-layout",
                rail_slot=0,
                cpu_runner=runner,
                coreml_runner=runner,
            )

            self.assertEqual(report["inference_roi"]["region"], "side_rail:0")
            self.assertEqual(report["inference_roi"]["source_xywh"], [2, 0, 2, 4])
            self.assertEqual(report["parity"]["status"], "passed")
            self.assertEqual(report["parity"]["checkpoint_sha256"], checkpoint_sha)
            self.assertEqual(
                report["parity"]["coreml_artifact_sha256"], file_sha256(coreml)
            )


if __name__ == "__main__":
    unittest.main()
