"""Sentences of the app that were wrong or unclear to a coach. Each test names the one that it keeps right."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.workflow import LocalWorkflowService
from wayfinder.artifacts import ArtifactStore
from wayfinder.store import WayfinderStore


class EventNameTests(unittest.TestCase):
    def test_a_report_names_its_event_as_the_batch_page_does(self):
        with tempfile.TemporaryDirectory() as folder:
            service = LocalWorkflowService(WayfinderStore(Path(folder) / "db.sqlite3"), ArtifactStore(Path(folder) / "artifacts"))
            self.addCleanup(service.store.close)
            named = [(row["id"], row["name"]) for row in service.meta_windows()]
            self.assertIn("Valorant Champions 2025, VALORANT 11.05", [name for _id, name in named])
            for window, name in (*named, ("match-not-known", "Match not known yet"),
                                 ("patch-13.05&champions-paris-2026@2026-09-12T00:00:00+00:00:fnatic:71e3", "Champions paris 2026, Patch 13.05")):
                for team in ("Paper Rex", "KRÜ"):
                    report = service.dossier(target_team=team, meta_window_id=window)
                    self.assertEqual((report["meta_window_id"], report["meta_window_name"]), (window, name))


if __name__ == "__main__":
    unittest.main()
