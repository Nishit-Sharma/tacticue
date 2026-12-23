import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import update

from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import StageRun
from wayfinder.jobs import JobRunner, StageBusyError
from wayfinder.store import WayfinderStore


class JobRunnerTests(unittest.TestCase):
    def test_stale_owner_cannot_record_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WayfinderStore(Path(directory) / "wayfinder.sqlite3")
            try:
                stage, _ = store.get_or_create_stage_run(
                    job_key="job-stale",
                    stage_key="index",
                    idempotency_key="index:stale",
                )
                owner, acquired = store.claim_stage_run(
                    stage.id,
                    expected_updated_at_ms=stage.updated_at_ms,
                )
                self.assertTrue(acquired)
                with store.session() as session:
                    session.execute(
                        update(StageRun)
                        .where(StageRun.id == stage.id)
                        .values(stale=True, updated_at_ms=owner.updated_at_ms)
                    )

                with self.assertRaisesRegex(RuntimeError, "not owned"):
                    store.fail_stage_run(
                        stage.id,
                        "late failure",
                        owner_updated_at_ms=owner.updated_at_ms,
                    )
                current = store.stage_run(stage.id)
                self.assertEqual((current.status, current.stale), ("running", True))
            finally:
                store.close()

    def test_previous_owner_cannot_overwrite_a_completed_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = ArtifactStore(root / "artifacts")
            store = WayfinderStore(root / "wayfinder.sqlite3")
            try:
                stage, _ = store.get_or_create_stage_run(
                    job_key="job-owner",
                    stage_key="index",
                    idempotency_key="index:owner",
                )
                first_owner, acquired = store.claim_stage_run(
                    stage.id,
                    expected_updated_at_ms=stage.updated_at_ms,
                )
                self.assertTrue(acquired)
                store.reset_running_stage_runs("job-owner")
                pending = store.stage_run(stage.id)
                self.assertIsNotNone(pending)
                retry_owner, acquired = store.claim_stage_run(
                    stage.id,
                    expected_updated_at_ms=pending.updated_at_ms,
                )
                self.assertTrue(acquired)
                artifact = store.register_artifact(artifacts.put_bytes(b"retry output"))
                store.complete_stage_run(
                    stage.id,
                    artifact.id,
                    owner_updated_at_ms=retry_owner.updated_at_ms,
                )

                with self.assertRaisesRegex(RuntimeError, "not owned"):
                    store.fail_stage_run(
                        stage.id,
                        "late failure",
                        owner_updated_at_ms=first_owner.updated_at_ms,
                    )
                completed = store.stage_run(stage.id)
                self.assertEqual(
                    (completed.status, completed.output_artifact_id, completed.error),
                    ("completed", artifact.id, None),
                )
            finally:
                store.close()

    def test_concurrent_runners_execute_one_stage_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = ArtifactStore(root / "artifacts")
            stores = [
                WayfinderStore(root / "wayfinder.sqlite3"),
                WayfinderStore(root / "wayfinder.sqlite3"),
            ]
            ready = threading.Barrier(2)
            release = threading.Event()
            operation_started = threading.Event()
            calls = 0
            calls_lock = threading.Lock()

            for store in stores:
                original = store.get_or_create_stage_run

                def synchronized_get_or_create(*, _original=original, **kwargs):
                    result = _original(**kwargs)
                    ready.wait()
                    return result

                store.get_or_create_stage_run = synchronized_get_or_create

            def operation():
                nonlocal calls
                with calls_lock:
                    calls += 1
                operation_started.set()
                self.assertTrue(release.wait(5))
                return artifacts.put_bytes(b"one durable result")

            try:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [
                        executor.submit(
                            JobRunner(store).run_stage,
                            job_key="job-race",
                            stage_key="index",
                            idempotency_key="index:race",
                            operation=operation,
                        )
                        for store in stores
                    ]
                    self.assertTrue(operation_started.wait(5))
                    release.set()
                    results = [future.result(timeout=5) for future in futures]

                self.assertEqual(calls, 1)
                self.assertEqual({row.artifact.sha256 for row in results}, {results[0].artifact.sha256})
                run = stores[0].stage_runs_for_job("job-race")[0]
                self.assertEqual(run.status, "completed")
                self.assertFalse(run.stale)
            finally:
                for store in stores:
                    store.close()

    def test_concurrent_owner_failure_is_shared_and_can_be_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = ArtifactStore(root / "artifacts")
            stores = [
                WayfinderStore(root / "wayfinder.sqlite3"),
                WayfinderStore(root / "wayfinder.sqlite3"),
            ]
            ready = threading.Barrier(2)
            release = threading.Event()
            operation_started = threading.Event()
            originals = [store.get_or_create_stage_run for store in stores]
            calls = 0
            calls_lock = threading.Lock()

            for store, original in zip(stores, originals):
                def synchronized_get_or_create(*, _original=original, **kwargs):
                    result = _original(**kwargs)
                    ready.wait()
                    return result

                store.get_or_create_stage_run = synchronized_get_or_create

            def interrupted():
                nonlocal calls
                with calls_lock:
                    calls += 1
                operation_started.set()
                self.assertTrue(release.wait(5))
                raise RuntimeError("owner interrupted")

            try:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [
                        executor.submit(
                            JobRunner(store).run_stage,
                            job_key="job-failure-race",
                            stage_key="index",
                            idempotency_key="index:failure-race",
                            operation=interrupted,
                        )
                        for store in stores
                    ]
                    self.assertTrue(operation_started.wait(5))
                    release.set()
                    errors = [future.exception(timeout=5) for future in futures]

                self.assertEqual(calls, 1)
                self.assertTrue(all(isinstance(error, RuntimeError) for error in errors))
                self.assertTrue(all("owner interrupted" in str(error) for error in errors))
                failed = stores[0].stage_runs_for_job("job-failure-race")[0]
                self.assertEqual((failed.status, failed.error), ("failed", "owner interrupted"))

                for store, original in zip(stores, originals):
                    store.get_or_create_stage_run = original
                retried = JobRunner(stores[0]).run_stage(
                    job_key="job-failure-race",
                    stage_key="index",
                    idempotency_key="index:failure-race",
                    operation=lambda: artifacts.put_bytes(b"recovered"),
                )
                self.assertFalse(retried.resumed)
                self.assertEqual(retried.run.status, "completed")
                self.assertIsNone(retried.run.error)
            finally:
                for store in stores:
                    store.close()

    def test_concurrent_wait_timeout_does_not_mutate_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = ArtifactStore(root / "artifacts")
            stores = [
                WayfinderStore(root / "wayfinder.sqlite3"),
                WayfinderStore(root / "wayfinder.sqlite3"),
            ]
            operation_started = threading.Event()
            release = threading.Event()

            def held_operation():
                operation_started.set()
                self.assertTrue(release.wait(5))
                return artifacts.put_bytes(b"owner output")

            try:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    owner = executor.submit(
                        JobRunner(stores[0]).run_stage,
                        job_key="job-timeout",
                        stage_key="index",
                        idempotency_key="index:timeout",
                        operation=held_operation,
                    )
                    self.assertTrue(operation_started.wait(5))
                    with patch("wayfinder.jobs.STAGE_WAIT_TIMEOUT_SECONDS", 0):
                        with self.assertRaisesRegex(StageBusyError, "still running"):
                            JobRunner(stores[1]).run_stage(
                                job_key="job-timeout",
                                stage_key="index",
                                idempotency_key="index:timeout",
                                operation=lambda: artifacts.put_bytes(b"loser output"),
                            )
                    self.assertEqual(
                        stores[1].stage_runs_for_job("job-timeout")[0].status,
                        "running",
                    )
                    release.set()
                    self.assertEqual(owner.result(timeout=5).run.status, "completed")
            finally:
                release.set()
                for store in stores:
                    store.close()

    def test_a_lost_file_is_made_again_and_two_programs_end_with_the_same_one(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts, store = ArtifactStore(root / "artifacts"), WayfinderStore(root / "wayfinder.sqlite3")
            path_of = lambda artifact: artifacts.root / artifact.relative_path
            made = []

            def run(runner=None, wait=lambda: None, content=None):
                def operation():
                    made.append(content or f"reading {len(made)}".encode())
                    reference = artifacts.put_bytes(made[-1])
                    wait()
                    return reference
                return (runner or JobRunner(store, artifacts)).run_stage(
                    job_key="job", stage_key="readings", idempotency_key="readings:1", operation=operation)

            try:
                first = run()
                self.assertEqual((run().resumed, len(made)), (True, 1))
                path_of(first.artifact).unlink()
                self.assertEqual(run(content=b"reading 0").artifact.id, first.artifact.id)
                path_of(first.artifact).unlink()
                both = threading.Barrier(2)
                with ThreadPoolExecutor(2) as pool:
                    results = [row.result() for row in [pool.submit(run, wait=both.wait) for _ in range(2)]]
                self.assertEqual({row.run.id for row in results}, {first.run.id})
                saved, = {row.artifact.id for row in results}
                self.assertNotEqual(saved, first.artifact.id)
                self.assertTrue(path_of(store.artifact(saved)).is_file())
                self.assertIsNotNone(store.artifact(first.artifact.id), "no row is deleted")
                path_of(store.artifact(saved)).unlink()
                with self.assertRaisesRegex(OSError, "disk full"), patch.object(artifacts, "put_bytes", side_effect=OSError("disk full")):
                    run()
                self.assertEqual(store.stage_run(first.run.id).status, "completed")
                self.assertFalse(run().resumed)
            finally:
                store.close()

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
