import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend.workflow import LocalWorkflowService
from wayfinder.artifacts import ArtifactStore, file_sha256
from wayfinder.indexer import SourceBinding
from wayfinder.store import WayfinderStore


# Regression: ISSUE-004 — a roundless automatic Map Game disappeared from its dossier
# Found by /qa on 2026-08-23
# Report: .gstack/qa-reports/qa-report-wayfinder-local-2026-08-23.md
class RoundlessMapGameDossierRegressionTests(unittest.TestCase):
    def test_truncated_map_game_remains_linked_without_official_rounds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "automatic.mp4"
            writer = cv2.VideoWriter(
                str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360)
            )
            self.assertTrue(writer.isOpened())
            try:
                frame = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.putText(
                    frame,
                    "ROUND 1 0:50",
                    (190, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
                for _ in range(20):
                    writer.write(frame)
            finally:
                writer.release()

            store = WayfinderStore(root / "wayfinder.sqlite3")
            service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
            try:
                service.recorded_context._source_bindings[file_sha256(source)] = (
                    SourceBinding(
                        series_key="vct-emea-2025-stage2-koi-fnatic",
                        map_ordinal=1,
                        provider="vlr",
                        provider_match_id="511554",
                        provider_game_id="226457",
                        source_url="https://www.vlr.gg/511554/?game=226457",
                    )
                )
                window = service.meta_windows()[0]["id"]
                batch = service.submit_batch(
                    sources=[str(source)],
                    target_team="Fnatic",
                    meta_window_id=window,
                )
                service.run_batch(batch["id"])
                result = service.batch(batch["id"])
                self.assertEqual(len(result["map_games"]), 1)
                game_id = result["map_games"][0]["id"]

                dossier = service.dossier(
                    target_team="Fnatic", meta_window_id=window
                )

                self.assertEqual(dossier["map_playbooks"][0]["map_games"], [str(game_id)])
                self.assertEqual(dossier["blocking_map_game_ids"], [game_id])
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
