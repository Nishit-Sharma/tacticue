"""A coach whose data folder was emptied runs the recording again and gets the same report, or one plain sentence."""
import json
import os
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sqlalchemy import select

from backend import unfinished
from tests.report_desk import desk
from tests.scoreboard_video import app
from wayfinder import reader_version
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import Artifact, GroundTruthCorrection, MapGame, Round, Source, StageRun
from wayfinder.store import WayfinderStore

GONE = "The saved results of map.mp4 are missing from the app's data folder. They show again once the missing files are back."
RUN_AGAIN = " Running the recording again can also bring them back."


def rows(store):
    with store.session() as session:
        return {model: set(session.scalars(select(model.id))) for model in (
            Artifact, GroundTruthCorrection, MapGame, Round, Source, StageRun)}


def empty(folder, keep=lambda path: False):
    for path in sorted(folder.rglob("*")):
        if path.is_file() and not keep(path):
            path.unlink()


class ReadByTheAppTests(unittest.TestCase):
    """Every test starts from the data folder of one recording that the app read and a person corrected."""

    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        batch = cls.built.run()
        assert batch["status"] == "completed", batch
        row = cls.built.dossier()["machine_read_rounds"]["rounds"][0]
        cls.game = int(row["map_game_id"])
        cls.built.service().correct_reading(map_game_id=cls.game, key=row["key"], change={"winner": "opponent"}, author="Ana", reason="Seen.")
        cls.report = cls.built.dossier()
        assert cls.report["machine_read_rounds"]["rounds"][0]["winner"] == "opponent" != row["winner"], cls.report
        cls.built.store.close()

    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / "data"
        shutil.copytree(self.built.root, folder)
        self.app = built = object.__new__(type(self.built))
        built.__dict__.update(self.built.__dict__, root=folder, store=WayfinderStore(folder / "wayfinder.sqlite3"),
                              artifacts=ArtifactStore(folder / "artifacts"))
        self.addCleanup(built.store.close)

    def run_again(self):
        source, = self.app.run()["sources"]
        return source["status"], source["error"]

    def test_running_it_again_gives_the_same_report_with_the_correction(self):
        before = rows(self.app.store)
        for name, lose in (("every file", lambda folder: empty(folder)), ("the folder itself", shutil.rmtree),
                           ("some files", lambda folder: empty(folder, lambda _path, rng=random.Random(3): rng.random() < .5))):
            with self.subTest(name):
                lose(self.app.artifacts.root)
                self.assertEqual(self.run_again(), ("completed", None))
                self.assertEqual(self.app.dossier(), self.report)
                self.assertTrue(all(kept <= rows(self.app.store)[model] for model, kept in before.items()), "a row was deleted")

    def test_the_report_says_that_running_it_again_helps_only_when_the_recording_can_be_read(self):
        empty(self.app.artifacts.root)
        self.assertEqual(self.app.dossier()["results_missing"], GONE + RUN_AGAIN)
        self.assertIn(GONE + RUN_AGAIN, self.app.dossier()["recordings"][0]["text"])
        away = self.app.source.with_name("away.mp4")
        self.app.source.rename(away)
        self.addCleanup(away.rename, self.app.source)
        self.assertEqual(self.app.dossier()["results_missing"], GONE)
        self.assertNotIn(RUN_AGAIN, self.app.dossier()["recordings"][0]["text"])
        self.assertEqual(self.run_again(), (
            "failed", "There is no file map.mp4 at this place. If the recording was moved, add it again from its new place."))
        self.assertEqual(self.app.dossier()["results_missing"], GONE)

    def test_a_changed_recording_is_not_taken_for_the_old_one(self):
        empty(self.app.artifacts.root)
        content, times = self.app.source.read_bytes(), self.app.source.stat()

        def write(new):
            self.app.source.write_bytes(new)
            os.utime(self.app.source, ns=(times.st_atime_ns, times.st_mtime_ns))

        self.addCleanup(write, content)
        write(content[:-1] + bytes([content[-1] ^ 1]))
        before = rows(self.app.store)
        status, error = self.run_again()
        self.assertEqual(status, "failed")
        self.assertRegex(error, r"^This recording has changed since the app read it, and the app's own copy of it is missing\. Put the original")
        self.assertEqual([path for path in self.app.artifacts.root.rglob("*") if path.is_file() and path.stat().st_size == len(content)], [])
        self.assertEqual(rows(self.app.store)[Source], before[Source])
        write(content)
        self.assertEqual(self.run_again(), ("completed", None))
        self.assertEqual(self.app.dossier(), self.report)

    def test_a_corrected_map_is_found_again_by_a_newer_version_that_reads_the_same(self):
        service = self.app.service()
        service.apply_correction(correction_kind="map_revision", map_game_id=self.game, target_id=self.game,
                                 replacement={"map_revision": "revision-1"}, reason="checked", author="Ana")
        before = self.app.dossier()
        empty(self.app.artifacts.root)
        with mock.patch.object(reader_version, "READER_VERSION", reader_version.READER_VERSION + 1):
            self.assertEqual(self.run_again(), ("completed", None))
            after = self.app.dossier()
        for name in ("machine_read_rounds", "map_playbooks", "recordings", "unknowns"):
            self.assertEqual(after[name], before[name], name)

    def test_choosing_a_match_without_the_copy_says_to_run_the_recording_again(self):
        empty(self.app.artifacts.root)
        with self.assertRaisesRegex(ValueError, r"^The app's copy of this recording is missing from its data folder\. Run the recording again\.$"):
            self.app.service().find_match_again(self.app.digest, "Fnatic", self.app.window)


class ReviewedTests(unittest.TestCase):
    """The same for a recording with a file that a person reviewed."""

    def setUp(self):
        self.desk = self.enterContext(desk())
        self.desk.recording("map.mp4")
        self.assertEqual(self.desk.run("map.mp4")["status"], "completed")
        self.desk.correct("map.mp4", side="defense")
        self.report, self.folder = self.desk.report(), self.desk.artifacts.root
        self.companion = Path(f"{self.desk.root / 'map.mp4'}.wayfinder.json")

    def run_again(self):
        source, = self.desk.run("map.mp4")["sources"]
        return source["error"]

    def note(self, text):
        self.companion.write_text(json.dumps({**json.loads(self.companion.read_text()), "unknowns": [text]}))

    def test_the_corrected_report_comes_back_while_the_app_runs_and_after_a_start(self):
        for start in (False, True):
            with self.subTest(start=start):
                empty(self.folder)
                if start:
                    self.desk.history.close()
                    self.desk.history.open()
                self.assertIsNone(self.run_again())
                self.assertEqual(self.desk.report(), self.report)
                self.assertEqual(self.desk.stored_corrections(), 1)

    def test_a_lost_note_is_not_kept_quiet(self):
        first = self.companion.read_text()
        self.note("A note of the second run")
        self.assertIsNone(self.run_again())
        self.companion.write_text(first)
        self.assertIsNone(self.run_again())
        self.assertIn("A note of the second run", self.desk.report()["unknowns"])
        empty(self.folder)
        self.assertIsNone(self.run_again())
        self.assertIn("A saved source result is unavailable or altered; companion notes may be incomplete", self.desk.report()["unknowns"])

    def test_facts_that_cannot_be_made_again_are_named(self):
        self.note("Another note")
        empty(self.folder)
        before = rows(self.desk.store)
        self.assertEqual(self.run_again(), unfinished.FACTS_GONE)
        self.assertTrue(all(kept <= rows(self.desk.store)[model] for model, kept in before.items()))


if __name__ == "__main__":
    unittest.main()
