import json
import os
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from tools.benchmark import _report_status
from tools.benchmark_m5 import benchmark_source
from tools.vision import acquire_assets, promotion_corpus_coverage, real_vod_report
from wayfinder.extraction import (
    AnnotationRow,
    LayoutProfile,
    LayoutRegion,
    LayoutRegistry,
    NormalizedROI,
)


ROOT = Path(__file__).resolve().parents[1]


class ReleaseToolTests(unittest.TestCase):
    def test_selective_asset_acquisition_is_hash_bound_and_unreviewed(self):
        content = b"candidate icon bytes"
        digest = sha256(content).hexdigest()
        manifest = {
            "schema_version": "1.0",
            "assets": [
                {
                    "asset_id": "agent:sova",
                    "kind": "agent_icon",
                    "agent": "Sova",
                    "source_url": "https://media.example.test/sova.png",
                    "metadata_source_url": "https://example.test/catalog",
                    "retrieved_at": "2026-08-23T12:00:00Z",
                    "sha256": digest,
                    "size_bytes": len(content),
                    "media_type": "image/png",
                    "license": "provenance-only test asset",
                    "provenance": "test catalog",
                    "package_applicability": ["candidate-only"],
                    "calibration_status": "uncalibrated",
                }
            ],
        }
        with TemporaryDirectory() as directory:
            receipt = acquire_assets(
                manifest,
                Path(directory),
                fetch=lambda _url: content,
            )
            self.assertEqual(receipt["status"], "acquired")
            self.assertFalse(receipt["broadcast_ground_truth"])
            self.assertEqual(receipt["assets"][0]["calibration_status"], "uncalibrated")
            self.assertEqual(receipt["assets"][0]["sha256"], digest)
            self.assertTrue(Path(receipt["assets"][0]["cache_path"]).is_file())

            manifest["assets"][0]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "hash"):
                acquire_assets(
                    manifest,
                    Path(directory) / "bad",
                    fetch=lambda _url: content,
                )

    def test_promotion_corpus_requires_two_resolutions_and_declared_agent_ability_coverage(self):
        def row(index, series, package, layout, agent, ability):
            return AnnotationRow(
                source_sha256=f"{index:064x}",
                broadcast_id=f"broadcast-{index}",
                series_id=series,
                package_id=package,
                split="test",
                layout_id=layout,
                layout_version="1.0",
                region="side_rail",
                crop_sha256=f"{index + 100:064x}",
                timestamp_ms=index * 1_000,
                raw_label="ability_state:available",
                coverage="visible",
                player=f"player-{index}",
                team_role="target_team",
                agent=agent,
                ability=ability,
                round_id="round-1",
                review_status="reviewed",
                reviewer="analyst",
                derivation_version="review@1",
            )

        region = (LayoutRegion("side_rail", NormalizedROI(0, 0, 1, 1)),)
        registry = LayoutRegistry(
            (
                LayoutProfile("layout-a", "1.0", "package-a", 1920, 1080, (), region),
                LayoutProfile("layout-b", "1.0", "package-b", 1280, 720, (), region),
            )
        )
        report = promotion_corpus_coverage(
            (
                row(1, "series-a", "package-a", "layout-a", "Sova", "Recon Bolt"),
                row(2, "series-b", "package-b", "layout-b", "Omen", "Dark Cover"),
            ),
            registry=registry,
            supported_agents=("Sova", "Omen"),
            supported_abilities=("Recon Bolt", "Dark Cover", "Paranoia"),
        )

        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["series_count"], 2)
        self.assertEqual(report["layout_count"], 2)
        self.assertEqual(report["resolution_count"], 2)
        self.assertEqual(report["missing_agents"], [])
        self.assertEqual(report["missing_abilities"], ["Paranoia"])

    def test_m5_benchmark_reports_cold_warm_decode_and_gated_model_paths(self):
        stats = SimpleNamespace(
            planned_frames=2,
            backend="opencv",
            optimized=False,
            decode_ms=20.0,
            copies=2,
            fallback_reason="VideoToolbox unavailable",
            hardware_decode=False,
            frames_read=2,
            seeks=2,
        )
        decoded = SimpleNamespace(stats=stats, fps=30.0)
        with TemporaryDirectory() as directory:
            source = Path(directory) / "sample.mp4"
            source.write_bytes(b"video")
            report = benchmark_source(
                source,
                timestamps_ms=(0, 1_000),
                backend="opencv",
                decode=lambda *_args, **_kwargs: decoded,
                host={
                    "system": "Darwin",
                    "release": "25.0",
                    "machine": "arm64",
                    "processor": "Apple M5 Pro",
                    "target_m5_pro": True,
                    "memory_bytes": 24 * 1024**3,
                },
            )

        self.assertEqual([row["temperature"] for row in report["runs"]], ["cold", "warm"])
        self.assertEqual(report["runs"][0]["planned_sample_throughput_fps"], 100.0)
        self.assertIn("OS cache", report["runs"][0]["cache_scope"])
        self.assertEqual(report["host"]["processor"], "Apple M5 Pro")
        self.assertEqual(report["inference"]["cpu_fp32"]["provider"], "pytorch-cpu-fp32")
        self.assertEqual(report["inference"]["cpu_fp32"]["status"], "gated")
        self.assertEqual(report["inference"]["coreml_fp16"]["status"], "gated")
        self.assertEqual(report["inference"]["int8"]["status"], "excluded")
        self.assertEqual(report["status"], "gated")

    def test_real_vod_report_does_not_turn_review_coverage_into_correction_evidence(self):
        report = real_vod_report(
            source_sha256="a" * 64,
            batch_status="completed",
            stage_statuses={
                "source_acquire": "completed",
                "vision_detections": "completed",
                "vision_observations": "completed",
                "dossier": "completed",
            },
            coverage=(
                {
                    "lane": "side_rail",
                    "coverage": "unreadable",
                    "reason": "canonical reviewed live Round ownership is unavailable",
                },
            ),
            fact_count=0,
            observation_count=0,
            review_item_count=0,
            coverage_item_count=1,
            correction_count=0,
            recomputation_count=0,
            dossier={"partial": True, "unknowns": ["Round ownership unavailable"]},
        )

        self.assertEqual(report["steps"]["ingest"]["status"], "passed")
        self.assertEqual(report["steps"]["vision_stage"]["status"], "passed")
        self.assertEqual(report["steps"]["pixel_extraction"]["status"], "gated")
        self.assertEqual(report["steps"]["pixel_extraction"]["coverage_rows"], 1)
        self.assertEqual(report["steps"]["pixel_extraction"]["decoded_sample_count"], 0)
        self.assertEqual(report["steps"]["review"]["status"], "gated")
        self.assertEqual(report["steps"]["review"]["coverage_item_count"], 1)
        self.assertEqual(report["steps"]["correction"]["status"], "gated")
        self.assertEqual(report["steps"]["selective_recomputation"]["status"], "gated")
        self.assertEqual(report["critical_integrity"]["status"], "gated")
        self.assertFalse(report["capability_flags"]["full_core_vision"])
        self.assertEqual(report["status"], "gated")

    def test_failed_measurements_are_not_downgraded_to_external_gates(self):
        gated = {"coreml_primary": {"status": "gated"}}
        passed = {"coreml_primary": {"status": "passed"}}
        self.assertEqual(_report_status([{"status": "failed"}], True, gated), "failed")
        self.assertEqual(_report_status([{"status": "passed"}], False, passed), "gated")
        self.assertEqual(_report_status([{"status": "passed"}], True, gated), "gated")
        self.assertEqual(_report_status([{"status": "passed"}], True, passed), "passed")

    def test_benchmark_is_gated_without_real_sources_and_labels_synthetic_scope(self):
        environment = os.environ.copy()
        environment.pop("WAYFINDER_BENCH_SINGLE_MAP", None)
        environment.pop("WAYFINDER_BENCH_LONG_BROADCAST", None)
        environment.pop("WAYFINDER_BENCH_META_WINDOW", None)
        completed = subprocess.run(
            [sys.executable, "tools/benchmark.py"],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 1, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertEqual(report["status"], "gated")
        self.assertEqual(
            [row["status"] for row in report["cases"]], ["gated", "gated"]
        )
        self.assertIn("not VOD", report["synthetic_index"]["measurement_scope"])

    def test_report_schema_and_local_launcher_are_available(self):
        schema = json.loads(
            (ROOT / "benchmarks" / "report.schema.json").read_text(encoding="utf-8")
        )
        self.assertIn("status", schema["required"])
        completed = subprocess.run(
            [sys.executable, "tools/dev.py", "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("local Wayfinder API and UI", completed.stdout)
        package = json.loads(
            (ROOT / "website" / "package.json").read_text(encoding="utf-8")
        )
        for script in ("dev", "start"):
            self.assertIn("--hostname 127.0.0.1", package["scripts"][script])
        launcher = (ROOT / "tools" / "dev.py").read_text(encoding="utf-8")
        self.assertIn('"--host",\n        "127.0.0.1"', launcher)


if __name__ == "__main__":
    unittest.main()
