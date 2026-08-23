import tempfile
import unittest
from pathlib import Path

from backend.workflow import LocalWorkflowService
from wayfinder.artifacts import ArtifactStore
from wayfinder.store import WayfinderStore


# Regression: ISSUE-002 — a retry hid the shared source-stage provenance it reused
# Found by /qa on 2026-08-23
# Report: .gstack/qa-reports/qa-report-wayfinder-local-2026-08-23.md
class SharedRetryProvenanceRegressionTests(unittest.TestCase):
    def test_new_batch_reports_shared_source_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = ArtifactStore(root / "artifacts")
            store = WayfinderStore(root / "wayfinder.sqlite3")
            service = LocalWorkflowService(store, artifacts)
            try:
                window = service.meta_windows()[0]["id"]
                first = service.submit_batch(
                    sources=["shared.mp4"],
                    target_team="Fnatic",
                    meta_window_id=window,
                )
                retry = service.submit_batch(
                    sources=["shared.mp4"],
                    target_team="Fnatic",
                    meta_window_id=window,
                )
                source_job = service._source_job_key(first["id"], 0)
                source_artifact = store.register_artifact(
                    artifacts.put_bytes(b"source", "video/mp4")
                )
                source, _ = store.get_or_create_source(
                    kind="local_file",
                    locator="shared.mp4",
                    content_sha256=source_artifact.sha256,
                )
                acquire, _ = store.get_or_create_stage_run(
                    job_key=source_job,
                    stage_key="source_acquire",
                    idempotency_key="shared-acquire",
                )
                store.complete_stage_run(acquire.id, source_artifact.id)
                manifest_artifact = store.register_artifact(
                    artifacts.put_bytes(b"{}", "application/json")
                )
                manifest, _ = store.get_or_create_stage_run(
                    job_key=source_job,
                    stage_key="reviewed_override_manifest",
                    idempotency_key="shared-manifest",
                    input_json={"source_id": source.id},
                )
                store.complete_stage_run(manifest.id, manifest_artifact.id)
                index, _ = store.get_or_create_stage_run(
                    job_key=source_job,
                    stage_key="broadcast_index",
                    idempotency_key="shared-index",
                )
                index, acquired = store.claim_stage_run(
                    index.id, expected_updated_at_ms=index.updated_at_ms
                )
                self.assertTrue(acquired)
                store.fail_stage_run(
                    index.id,
                    "decoder tail failed",
                    owner_updated_at_ms=index.updated_at_ms,
                )

                row = service.batch(retry["id"])["sources"][0]

                self.assertEqual(row["source_id"], source.id)
                self.assertEqual(
                    row["signal_manifest_artifact_id"], manifest_artifact.id
                )
                self.assertEqual(
                    [(stage["key"], stage["status"]) for stage in row["stages"]],
                    [
                        ("source_acquire", "completed"),
                        ("reviewed_override_manifest", "completed"),
                        ("broadcast_index", "failed"),
                    ],
                )
                self.assertEqual(row["progress"], 67)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
