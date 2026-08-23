import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from tools.benchmark import _report_status


ROOT = Path(__file__).resolve().parents[1]


class ReleaseToolTests(unittest.TestCase):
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
