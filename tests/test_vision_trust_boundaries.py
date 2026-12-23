import unittest

from tests.test_vision_convergence import _promoted_bundle, _write_json
from wayfinder.extraction.contract import Frame
from wayfinder.extraction.layouts import (
    LayoutProfile,
    LayoutRegion,
    NormalizedROI,
    crop_region,
)
from wayfinder.extraction.vision import load_production_vision_adapters
from wayfinder.extraction.ability_release import (
    load_promoted_ability_release,
    validate_ability_runtime_contract,
)


def _runtime_contract(**overrides):
    value = {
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
                    }
                ],
            },
            {"agent": "Omen", "life_state": "dead", "abilities": []},
        ],
        "min_confidence": 0.9,
    }
    value.update(overrides)
    return value


class VisionTrustBoundaryTests(unittest.TestCase):
    def test_runtime_rejects_case_insensitive_duplicate_text(self):
        with self.assertRaisesRegex(ValueError, "runtime contract"):
            validate_ability_runtime_contract(
                _runtime_contract(package_ids=["Package-A", "package-a"])
            )

        with self.assertRaisesRegex(ValueError, "runtime contract"):
            validate_ability_runtime_contract(
                _runtime_contract(package_ids=["package-a", " package-b"])
            )

    def test_shared_roi_crop_reshapes_strided_raw_rgb_frame(self):
        raw = memoryview(
            bytearray(
                [
                    1,
                    2,
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    9,
                    99,
                    98,
                    10,
                    11,
                    12,
                    13,
                    14,
                    15,
                    16,
                    17,
                    18,
                    97,
                    96,
                ]
            )
        )
        frame = Frame("source", 0, 0, 3, 2, raw, pixel_format="rgb24")
        layout = LayoutProfile(
            "layout",
            "1",
            "package",
            3,
            2,
            (),
            (LayoutRegion("objective", NormalizedROI(1 / 3, 0, 1 / 3, 1)),),
        )

        crop = crop_region(frame, layout, "objective")

        self.assertEqual(crop.pixel_format, "rgb24")
        self.assertEqual(crop.pixels.shape, (2, 1, 3))
        self.assertEqual(crop.pixels.tolist(), [[[4, 5, 6]], [[13, 14, 15]]])

    def test_runtime_rejects_a_hash_bound_gate_report_for_another_model(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            cache, asset, _parity = _promoted_bundle(Path(directory))
            gate_path = cache / asset["gate_report_path"]
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
            gate["checkpoint_sha256"] = "0" * 64
            asset["gate_report_sha256"] = _write_json(gate_path, gate)

            card_path = cache / asset["model_card_path"]
            card = json.loads(card_path.read_text(encoding="utf-8"))
            card["gate_report_sha256"] = asset["gate_report_sha256"]
            asset["model_card_sha256"] = _write_json(card_path, card)

            promotion_path = cache / asset["promotion_record_path"]
            promotion = json.loads(promotion_path.read_text(encoding="utf-8"))
            promotion["gate_report_sha256"] = asset["gate_report_sha256"]
            promotion["model_card_sha256"] = asset["model_card_sha256"]
            asset["promotion_record_sha256"] = _write_json(
                promotion_path, promotion
            )

            with self.assertRaisesRegex(ValueError, "evaluation artifact lineage"):
                load_promoted_ability_release(cache.resolve(), asset)

    def test_production_rejects_self_declared_objective_icon_without_crop_review(
        self,
    ):
        import hashlib
        import json
        import tempfile
        from pathlib import Path

        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            cache.mkdir()
            ok, encoded = cv2.imencode(
                ".png", np.array([[0, 255], [255, 0]], dtype=np.uint8)
            )
            self.assertTrue(ok)
            content = encoded.tobytes()
            digest = hashlib.sha256(content).hexdigest()
            (cache / f"{digest}.png").write_bytes(content)
            manifest = root / "runtime.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "review_status": "reviewed",
                        "assets": [
                            {
                                "kind": "objective_template",
                                "name": "candidate-online-icon",
                                "relative_path": f"{digest}.png",
                                "sha256": digest,
                                "review_status": "reviewed",
                                "package_id": "package-a",
                                "state": "planted",
                                "threshold": 0.99,
                                "terminal": False,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "review record"):
                load_production_vision_adapters(
                    Path(__file__).resolve().parents[1],
                    manifest_path=manifest,
                    manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    cache_root=cache,
                )


if __name__ == "__main__":
    unittest.main()
