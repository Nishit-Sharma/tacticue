"""Sentences of the app that were wrong or unclear to a coach. Each test names the one that it keeps right."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from sqlalchemy import select

from backend import unfinished
from backend.workflow import LocalWorkflowService
from tests.scoreboard_video import app
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import Artifact, SourcePublication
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


class KeptResultTests(unittest.TestCase):
    """What a run says that stopped while the report kept an earlier result, for each thing that result can lack."""

    def test_it_says_what_is_left_to_do(self):
        place = "from 0:01:02 to 0:01:34"
        bind, lotus = unfinished.MapPart(2, "Bind", place), unfinished.MapPart(3, "Lotus", place, reason=unfinished.DISK)
        read = [unfinished.MapPart(1, "Ascent", place)]
        error = lambda *missing: f"{unfinished.stopped(read, missing)['text']} {unfinished.KEPT}"
        report = lambda *ids, **more: {"baselines": dict.fromkeys(map(str, ids), {}), "machine_read_rounds": [
            {"context": {"map_game_id": str(game_id), "official_map": ("Ascent", "Bind", "Lotus")[game_id - 1]}} for game_id in ids], **more}
        start = "The report kept the earlier result, because it has more of this recording. "
        at_bind = f"This run stopped at Bind ({place}), because the video could not be read."
        for said, args, more in (
            (f"{at_bind} Nothing is left to do, because the report has Bind.", (error(bind), report(1, 2)), {}),
            (f"{at_bind} Nothing is left to do, because the report has Bind. Run the recording again only to have this newer "
             "version of the app read it.", (error(bind), report(1, 2)), {"older": True}),
            (f"{at_bind} This run stopped at Lotus ({place}), because the disk is full. Nothing is left to do, because the report "
             "has Bind and Lotus.", (error(bind, lotus), report(1, 2, 3)), {}),
            (f"{at_bind} This run stopped at Lotus ({place}), because the disk is full. The report still lacks Lotus ({place}). Free "
             "some disk space and run the recording again to read it.",
             (error(bind, lotus), report(1, 2, stopped=unfinished.stopped(read, [lotus]))), {}),
            (f"{at_bind} The report still lacks the kills of Bind. Run the recording again to read them.", (error(bind), report(1, 2), [2]), {}),
            (f"{at_bind} Run the recording again.", (error(bind), report(1)), {}),
            (at_bind, (error(bind), {}), {}),
            (f"This run did not read the kills of Bind ({place}), because the video could not be read. Nothing is left to do, because "
             "the report has Bind.", (error(bind._replace(rounds_shown=True)), report(1, 2)), {}),
        ):
            with self.subTest(said):
                self.assertEqual(unfinished.kept(*args, **more), start + said)


class MovedFolderTests(unittest.TestCase):
    """Every test starts from the data folder of one analyzed recording."""

    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        batch = cls.built.run()
        assert batch["status"] == "completed", batch
        cls.batch, cls.report = batch["id"], cls.built.dossier()
        assert cls.report["machine_read_rounds"]["rounds"], cls.report["unknowns"]
        cls.built.store.close()

    def moved(self, *, keep=False):
        """The app over the same data in another folder. The first one is gone, unless it is kept."""

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (shutil.copytree(self.built.root, folder / "KRÜ data"))
        built = object.__new__(type(self.built))
        built.__dict__.update(self.built.__dict__, root=folder / "KRÜ data", store=WayfinderStore(folder / "KRÜ data" / "wayfinder.sqlite3"),
                              artifacts=ArtifactStore(folder / "KRÜ data" / "artifacts"))
        self.addCleanup(built.store.close)
        if not keep:
            away = self.built.root / "away"
            self.built.artifacts.root.rename(away)
            self.addCleanup(away.rename, self.built.artifacts.root)
        return built

    def result_file(self, built):
        with built.store.session() as session:
            artifact = session.get(Artifact, session.scalar(select(SourcePublication.result_artifact_id)))
            return built.artifacts.root / artifact.relative_path

    def listed(self, built):
        return built.service().recent_batches(1)["items"][0]

    def test_a_moved_folder_opens_its_report(self):
        built = self.moved()
        self.assertEqual(built.dossier(), self.report)
        self.assertTrue(self.listed(built)["has_dossier"])

    def test_the_new_folder_is_read_while_the_old_one_still_exists(self):
        built = self.moved(keep=True)
        self.assertEqual(built.dossier(), self.report)
        path = self.result_file(built)
        path.write_bytes(path.read_bytes().replace(b"Ascent", b"Ascend"))
        report = built.dossier()
        self.assertEqual(report["machine_read_rounds"]["rounds"], [], "a file with another content is not trusted, wherever it is")
        self.assertNotIn("results_missing", report)

    def test_results_that_are_gone_are_named_in_one_sentence(self):
        built = self.moved(keep=True)
        said = ("The saved results of {} are missing from the app's data folder. "
                "They show again once the missing files are back.").format
        away = built.root / "away"
        for gone in (self.result_file(built), built.artifacts.root):
            with self.subTest(gone.name):
                gone.rename(away)
                report = built.dossier()
                self.assertEqual((report["results_missing"], report["unknowns"][0]), (said("map.mp4"),) * 2)
                self.assertFalse([text for text in report["unknowns"] if "is incomplete" in text], report["unknowns"])
                source, = built.service().batch(self.batch)["sources"]
                listed = self.listed(built)
                self.assertEqual((source["no_rounds"], listed["notes"], listed["recordings"]["no_rounds"], listed["has_dossier"]),
                                 (said("this recording"), [said("this recording")], 1, False))
                away.rename(gone)
                self.assertEqual(built.dossier(), self.report)
                self.assertTrue(self.listed(built)["has_dossier"])

    def test_a_run_after_the_move_reads_and_writes_the_new_folder(self):
        built = self.moved()
        batch = built.run()
        self.assertEqual((batch["status"], batch["error"]), ("completed", None))
        self.assertEqual(built.dossier()["machine_read_rounds"], self.report["machine_read_rounds"])
        with built.store.session() as session:
            self.assertEqual(session.scalar(select(SourcePublication.artifact_root)), str(built.artifacts.root))


if __name__ == "__main__":
    unittest.main()
