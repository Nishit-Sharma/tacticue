import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from wayfinder.artifacts import file_sha256
from wayfinder.evaluation import (
    VISION_CAPABILITY_POLICY,
    VisionEvaluationError,
    evaluate_vision,
)
from wayfinder.extraction import (
    AnnotationRow,
    CoverageState,
    LayoutProfile,
    LayoutRegion,
    LayoutRegistry,
    NormalizedROI,
)
from tools.vision import promotion_eligibility, seed_vision_candidates, training_eligibility


class _Capture:
    def __init__(self, frames):
        self.frames = frames
        self.index = 0

    def isOpened(self):
        return True

    def release(self):
        pass

    def get(self, key):
        return {0: self.index * 1_000, 3: 4, 4: 4, 5: 1}.get(key, 0)

    def set(self, _key, value):
        self.index = int(value)
        return True

    def read(self):
        return True, self.frames[self.index].copy()


def _row(time_ms, label, *, coverage="visible", player="Boaster", **changes):
    values = {
        "source_sha256": "a" * 64,
        "broadcast_id": "broadcast-a",
        "series_id": "series-a",
        "package_id": "package-a",
        "split": "test",
        "layout_id": "layout-a",
        "layout_version": "1.0",
        "region": "killfeed" if label.startswith("kill:") else "side_rail",
        "timestamp_ms": time_ms,
        "crop_sha256": f"{time_ms:064x}",
        "raw_label": label,
        "coverage": coverage,
        "player": player,
        "team_role": "target_team",
        "agent": "Omen",
        "round_id": "round-1",
        "review_status": "reviewed",
        "reviewer": "analyst-a",
        "derivation_version": "review@1",
    }
    values.update(changes)
    return AnnotationRow(**values)


class VisionEvaluationTests(unittest.TestCase):
    def test_reviewed_facts_report_correctness_separately_from_coverage(self):
        truth = (
            _row(1_000, "identity:bound"),
            _row(2_000, "ability_state:available:2"),
            _row(3_000, "kill:boaster>natanK", region="killfeed"),
            _row(4_000, "kill:replay-row", coverage="replay", region="killfeed"),
            _row(5_000, "objective_terminal:defused", region="objective", player=None),
        )
        predictions = (
            _row(1_000, "identity:bound", review_status="unreviewed", reviewer=None),
            _row(
                2_000,
                "ability_state:available:1",
                review_status="unreviewed",
                reviewer=None,
            ),
            _row(
                3_000,
                "kill:boaster>natanK",
                player="wrong-player",
                region="killfeed",
                review_status="unreviewed",
                reviewer=None,
            ),
            _row(
                4_000,
                "kill:replay-row",
                region="killfeed",
                review_status="unreviewed",
                reviewer=None,
            ),
            _row(
                5_000,
                "objective_terminal:defused",
                region="objective",
                player=None,
                review_status="unreviewed",
                reviewer=None,
            ),
        )

        report = evaluate_vision(
            truth,
            predictions,
            sampling_interval_ms=1_000,
            review_summary={"otherwise_visible": 100, "requires_review": 4},
        )

        self.assertEqual(report.status, "failed")
        self.assertEqual(report.coverage["accuracy"], 0.8)
        self.assertEqual(report.capabilities["identity"]["status"], "passed")
        self.assertEqual(report.capabilities["ability_state"]["status"], "failed")
        self.assertEqual(report.capabilities["kill"]["status"], "failed")
        self.assertEqual(report.capabilities["ability_use"]["status"], "unavailable")
        self.assertEqual(report.critical_errors["replay_leakage"], 1)
        self.assertEqual(report.critical_errors["wrong_player_critical_events"], 1)
        self.assertEqual(report.review_burden["rate"], 0.04)
        self.assertEqual(report.review_burden["status"], "passed")
        self.assertFalse(report.capability_flags["full_core_vision"])

    def test_truth_and_split_boundaries_fail_closed(self):
        unreviewed = _row(1_000, "kill:a>b", review_status="unreviewed", reviewer=None)
        with self.assertRaisesRegex(VisionEvaluationError, "reviewed"):
            evaluate_vision((unreviewed,), ())

        truth = _row(1_000, "kill:a>b")
        leaked = _row(
            1_000,
            "kill:a>b",
            broadcast_id="broadcast-b",
            series_id="series-b",
            split="train",
            review_status="unreviewed",
            reviewer=None,
        )
        with self.assertRaisesRegex(VisionEvaluationError, "split leakage"):
            evaluate_vision((truth,), (leaked,))

    def test_interval_facts_measure_both_boundaries(self):
        truth = _row(
            1_000,
            "ability_use:dark_cover:2>1",
            timestamp_ms=None,
            start_ms=1_000,
            end_ms=2_000,
        )
        prediction = _row(
            1_000,
            "ability_use:dark_cover:2>1",
            timestamp_ms=None,
            start_ms=1_250,
            end_ms=2_500,
            review_status="unreviewed",
            reviewer=None,
        )

        report = evaluate_vision(
            (truth,),
            (prediction,),
            sampling_interval_ms=500,
            review_summary={"otherwise_visible": 100, "requires_review": 0},
        )

        self.assertEqual(report.timing["max_error_ms"], 500)
        self.assertEqual(report.capabilities["ability_use"]["status"], "passed")

    def test_training_and_promotion_require_measured_evidence(self):
        truth = (_row(1_000, "kill:a>b"),)
        failed = evaluate_vision(truth, (), sampling_interval_ms=1_000)
        decision = training_eligibility(truth, failed, capability="kill")
        self.assertFalse(decision["eligible"])
        self.assertIn("independent", " ".join(decision["reasons"]))

        promotion = promotion_eligibility(
            failed,
            model_card={"checkpoint_sha256": "b" * 64, "rollback_model_id": "prior"},
            parity={"cpu_fp32": "passed", "coreml_fp16": "unavailable"},
        )
        self.assertFalse(promotion["eligible"])
        self.assertIn("Core ML", " ".join(promotion["reasons"]))

    def test_full_capability_requires_runtime_parity_and_round_integrity(self):
        truth = tuple(
            _row(
                index * 1_000,
                label,
                region=region,
                player=None if label.startswith("objective_terminal:") else "Boaster",
            )
            for index, (label, region) in enumerate(
                (
                    ("identity:bound", "side_rail"),
                    ("ability_state:available:2", "side_rail"),
                    ("ability_use:dark_cover:2>1", "side_rail"),
                    ("kill:boaster>natanK", "killfeed"),
                    ("objective_terminal:defused", "objective"),
                ),
                start=1,
            )
        )
        predictions = tuple(
            replace(row, review_status="unreviewed", reviewer=None) for row in truth
        )
        review = {"otherwise_visible": 100, "requires_review": 0}

        unavailable = evaluate_vision(truth, predictions, review_summary=review)
        measured = evaluate_vision(
            truth,
            predictions,
            review_summary=review,
            parity={
                "cpu_fp32": "passed",
                "coreml_fp16": "passed",
                "onnx_runtime": "unavailable",
                "nvidia": "unavailable",
            },
            baseline={
                "kind": "template_ocr_transition",
                "status": "measured",
                "learned_fallback": False,
                "components": {
                    "template": "measured",
                    "transition": "measured",
                    "tesseract": "measured",
                },
            },
        )

        self.assertFalse(unavailable.capability_flags["full_core_vision"])
        self.assertEqual(unavailable.status, "gated")
        self.assertTrue(measured.capability_flags["full_core_vision"])
        self.assertEqual(measured.status, "passed")

        wrong_round = replace(predictions[3], round_id="round-2")
        broken = evaluate_vision(
            truth,
            (*predictions[:3], wrong_round, predictions[4]),
            review_summary=review,
        )
        self.assertEqual(broken.critical_errors["cross_round_duplicates"], 1)
        self.assertEqual(broken.status, "failed")

    def test_round_ownership_and_duplicate_integrity_follow_capability_policy(self):
        self.assertTrue(VISION_CAPABILITY_POLICY["ability_state"]["requires_round_id"])
        self.assertFalse(VISION_CAPABILITY_POLICY["ability_state"]["round_scoped"])
        self.assertTrue(VISION_CAPABILITY_POLICY["kill"]["round_scoped"])

        with self.assertRaisesRegex(VisionEvaluationError, "round_id"):
            evaluate_vision(
                (_row(1_000, "ability_state:available", round_id=None),), ()
            )

        ability_state = _row(2_000, "ability_state:available")
        kill = _row(3_000, "kill:boaster>natanK", region="killfeed")
        predictions = (
            replace(ability_state, review_status="unreviewed", reviewer=None),
            replace(
                ability_state,
                round_id="round-2",
                review_status="unreviewed",
                reviewer=None,
            ),
            replace(kill, review_status="unreviewed", reviewer=None),
            replace(
                kill,
                round_id="round-2",
                review_status="unreviewed",
                reviewer=None,
            ),
        )
        report = evaluate_vision((ability_state, kill), predictions)
        self.assertEqual(report.critical_errors["cross_round_duplicates"], 1)

    def test_same_time_rows_prefer_exact_semantic_match(self):
        truth = (
            _row(1_000, "ability_state:available:2", ability="Dark Cover"),
            _row(1_000, "ability_state:available:1", ability="Paranoia"),
        )
        predictions = tuple(
            replace(row, review_status="unreviewed", reviewer=None)
            for row in reversed(truth)
        )
        report = evaluate_vision(truth, predictions)
        self.assertEqual(
            report.capabilities["ability_state"]["metrics"]["true_positive"], 2
        )


class VisionSeedTests(unittest.TestCase):
    def test_selective_decoder_writes_deterministic_unreviewed_crop_evidence(self):
        frames = [
            np.arange(48, dtype=np.uint8).reshape(4, 4, 3),
            np.full((4, 4, 3), 17, dtype=np.uint8),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"reviewed-source")
            digest = file_sha256(source)
            registry = LayoutRegistry(
                (
                    LayoutProfile(
                        "layout-a",
                        "1.0",
                        "package-a",
                        4,
                        4,
                        (digest,),
                        (LayoutRegion("killfeed", NormalizedROI(0, 0, 1, 1)),),
                    ),
                )
            )
            plan = root / "plan.json"
            plan.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "broadcast_id": "broadcast-a",
                        "series_id": "series-a",
                        "package_id": "package-a",
                        "split": "train",
                        "layout_id": "layout-a",
                        "hard_negative_requirements": ["replay", "timeout"],
                        "samples": [
                            {
                                "timestamp_ms": 0,
                                "coverage": "visible",
                                "reason": "live_candidate",
                                "regions": ["killfeed"],
                                "round_id": "round-1",
                            },
                            {
                                "timestamp_ms": 1_000,
                                "coverage": "replay",
                                "reason": "replay",
                                "regions": ["killfeed"],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            first = root / "first.jsonl"
            second = root / "second.jsonl"
            first_cache = root / "first-crops"
            second_cache = root / "second-crops"
            kwargs = {
                "source": source,
                "seed_plan": plan,
                "registry": registry,
                "capture_factory": lambda _source: _Capture(frames),
            }

            first_report = seed_vision_candidates(
                output=first, crop_cache=first_cache, **kwargs
            )
            second_report = seed_vision_candidates(
                output=second, crop_cache=second_cache, **kwargs
            )

            self.assertEqual(first.read_bytes(), second.read_bytes())
            rows = [json.loads(line) for line in first.read_text().splitlines()]
            self.assertEqual([row["review_status"] for row in rows], ["unreviewed"] * 2)
            self.assertEqual([row["coverage"] for row in rows], ["visible", "replay"])
            self.assertEqual([row["round_id"] for row in rows], ["round-1", None])
            self.assertEqual(first_report["manifest_sha256"], second_report["manifest_sha256"])
            self.assertEqual(first_report["hard_negatives"]["replay"]["status"], "seeded")
            self.assertEqual(first_report["hard_negatives"]["timeout"]["status"], "gated")
            self.assertEqual(len(first_report["evidence"]), 2)
            self.assertTrue(all(row["crop_sha256"] in first_report["evidence"] for row in rows))
            for row in rows:
                content = (first_cache / f"{row['crop_sha256']}.png").read_bytes()
                self.assertEqual(file_sha256(first_cache / f"{row['crop_sha256']}.png"), row["crop_sha256"])
                self.assertTrue(content.startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
