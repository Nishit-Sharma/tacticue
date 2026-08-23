import tempfile
import unittest
from pathlib import Path

from wayfinder.artifacts import ArtifactStore
from wayfinder.jobs import JobRunner
from wayfinder.store import WayfinderStore


class JobRunnerTests(unittest.TestCase):
    def test_restart_skips_completed_stage_and_retries_failed_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = ArtifactStore(root / "artifacts")
            store = WayfinderStore(root / "wayfinder.sqlite3")
            runner = JobRunner(store)
            calls = {"download": 0, "index": 0}

            def download():
                calls["download"] += 1
                return artifacts.put_bytes(b"video")

            first = runner.run_stage(
                job_key="job-1",
                stage_key="download",
                idempotency_key="download:1",
                operation=download,
            )
            self.assertFalse(first.resumed)

            def interrupted_index():
                calls["index"] += 1
                raise RuntimeError("interrupted")

            with self.assertRaises(RuntimeError):
                runner.run_stage(
                    job_key="job-1",
                    stage_key="index",
                    idempotency_key="index:1",
                    operation=interrupted_index,
                )
            self.assertEqual(runner.progress("job-1", 2).status, "failed")

            resumed = runner.run_stage(
                job_key="job-1",
                stage_key="download",
                idempotency_key="download:1",
                operation=download,
            )
            runner.run_stage(
                job_key="job-1",
                stage_key="index",
                idempotency_key="index:1",
                operation=lambda: artifacts.put_bytes(b"index"),
            )
            self.assertTrue(resumed.resumed)
            self.assertEqual(calls, {"download": 1, "index": 1})
            progress = runner.progress("job-1", 2)
            self.assertEqual(
                (progress.status, progress.percent, progress.completed),
                ("completed", 100, 2),
            )
            store.close()


if __name__ == "__main__":
    unittest.main()
