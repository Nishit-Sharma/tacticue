import json
import tempfile
import unittest
from pathlib import Path

from backend.workflow import LocalWorkflowService
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import MapGame, Segment, Series, Source
from wayfinder.store import WayfinderStore


class WorkflowApiTests(unittest.TestCase):
    def test_batch_progressive_map_game_and_partial_dossier_contracts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vod = root / "fnatic.mp4"
            vod.write_bytes(b"local vod")
            store = WayfinderStore(root / "wayfinder.sqlite3")
            service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
            try:
                submitted = service.submit_batch(
                    sources=[str(vod), str(root / "missing.mp4")],
                    target_team="Fnatic",
                    meta_window_id="VCT 2026 Stage 1",
                )
                batch_id = submitted["id"]
                service.run_batch(batch_id)
                batch = service.batch(batch_id)
                self.assertEqual(batch["status"], "partial")
                self.assertEqual(
                    [row["status"] for row in batch["sources"]],
                    ["completed", "failed"],
                )

                source_id = batch["sources"][0]["result"]["source_id"]
                with store.session() as session:
                    source = session.get(Source, source_id)
                    segment = Segment(source=source, start_ms=0, end_ms=60_000)
                    series = Series(
                        segment=segment,
                        target_team="Fnatic",
                        opponent="GIANTX",
                    )
                    session.add(
                        MapGame(
                            series=series,
                            ordinal=1,
                            official_map="Ascent",
                            completed=True,
                        )
                    )
                progressive = service.batch(batch_id)
                self.assertEqual(progressive["map_games"][0]["official_map"], "Ascent")
                self.assertTrue(progressive["map_games"][0]["ready"])

                dossier = service.dossier(
                    target_team="Fnatic", meta_window_id="VCT 2026 Stage 1"
                )
                self.assertTrue(dossier["partial"])
                self.assertIn("unknowns", dossier["emergency_brief"])

                complete_payload = {
                    **dossier,
                    "unknowns": [],
                }
                service.runner.run_stage(
                    job_key="dossier:fnatic:stage-1",
                    stage_key="dossier",
                    idempotency_key="dossier:fnatic:stage-1:v1",
                    input_json={
                        "target_team": "Fnatic",
                        "meta_window_id": "VCT 2026 Stage 1",
                    },
                    operation=lambda: service.artifacts.put_bytes(
                        json.dumps(complete_payload).encode(), "application/json"
                    ),
                )
                complete = service.dossier(
                    target_team="fnatic", meta_window_id="VCT 2026 Stage 1"
                )
                self.assertFalse(complete["partial"])
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
