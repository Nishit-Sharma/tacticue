"""Older releases saved a team under the name a person typed. A report says so instead of hiding that work."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from sqlalchemy import select

from backend.workflow import LocalWorkflowService
from tests.test_end_to_end import _reviewed_manifest, _video
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import GroundTruthCorrection, MapGame, Round, SourcePublication
from wayfinder.recorded_context import RecordedContext
from wayfinder.store import WayfinderStore


@contextmanager
def older_release():
    """Take every team name as typed."""
    with mock.patch.object(RecordedContext, "report_team", lambda _self, typed: typed):
        yield


def note(name):
    return (f'Some work for this team and Meta Window is saved under another name of the team: "{name}". '
            "This version does not open it, and nothing in it was changed.")


class SavedTeamNameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.videos = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        for name in ("one", "two"):
            path = cls.videos / f"{name}.mp4"
            _video(path)
            with path.open("ab") as file:
                # Another recording of the same match: other bytes, same pictures.
                file.write(b"\0\0\0\x0bfree" + name.encode())
            cls.companion(path)

    @staticmethod
    def companion(path, **veto):
        manifest = _reviewed_manifest(hashlib.sha256(path.read_bytes()).hexdigest())
        manifest.pop("veto")
        path.with_name(f"{path.name}.wayfinder.json").write_text(json.dumps({**manifest, **veto}))

    def setUp(self):
        self.start()

    def start(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        store = WayfinderStore(root / "wayfinder.sqlite3")
        self.addCleanup(store.close)
        self.service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
        self.window, self.other_window = [row["id"] for row in self.service.meta_windows()[:2]]

    def run_batch(self, team, video="one"):
        """Analyze one recording and return its error."""
        batch = self.service.submit_batch(
            sources=[str(self.videos / f"{video}.mp4")], target_team=team, meta_window_id=self.window)
        self.service.run_batch(batch["id"])
        batch = self.service.batch(batch["id"])
        self.assertIsNone(batch["error"])
        return batch["sources"][0]["error"]

    def correct(self, official_map):
        game_id = self.saved(MapGame)[-1]["id"]
        self.service.apply_correction(
            correction_kind="map_revision", map_game_id=game_id, target_id=game_id,
            replacement={"official_map": official_map}, reason="checked", author="analyst")

    def saved(self, model):
        with self.service.store.session() as session:
            return [{key: value for key, value in vars(row).items() if key != "_sa_instance_state"}
                    for row in session.scalars(select(model).order_by(model.id))]

    def everything(self):
        return [self.saved(model) for model in (MapGame, Round, SourcePublication, GroundTruthCorrection)]

    def report(self, team, window=None):
        return self.service.dossier(target_team=team, meta_window_id=window or self.window)

    def maps(self, team):
        return [row["official_map"] for row in self.report(team)["round_explorer"]["rounds"]]

    def test_every_name_of_the_team_says_where_the_saved_work_is(self):
        for typed, names in (("FNC", ("FNC", "fnatic", "Fnatic")), ("GX", ("gx", "giantx"))):
            with self.subTest(typed=typed):
                self.start()
                with older_release():
                    self.assertIsNone(self.run_batch(typed))
                before = self.everything()
                for name in names:
                    self.assertEqual(self.report(name)["saved_elsewhere"], note(typed), name)
                    self.assertIsNone(self.report(name, self.other_window)["saved_elsewhere"])
                self.assertIsNone(self.report("KOI")["saved_elsewhere"])
                self.assertEqual(self.everything(), before)

    def test_work_saved_under_the_recorded_name_opens_without_a_note(self):
        with older_release():
            self.assertIsNone(self.run_batch("Fnatic"))
        self.assertEqual(self.maps("FNC"), ["Ascent", "Ascent"])
        self.assertIsNone(self.report("FNC")["saved_elsewhere"])

    def test_a_recording_corrected_under_another_name_is_not_analyzed_again(self):
        with older_release():
            self.assertIsNone(self.run_batch("FNC"))
            self.correct("Bind")
        before = self.everything()
        for name in ("FNC", "Fnatic"):
            self.assertEqual(self.run_batch(name), (
                "A person has already corrected this recording's map. That work is saved under another name of the team: "
                '"FNC". This version does not open it. The recording was not analyzed again, and nothing was changed.'))
            self.assertEqual(self.everything(), before)
            self.assertEqual(self.report(name)["saved_elsewhere"], note("FNC"))
        # Another recording of the same team has nothing to protect.
        self.assertIsNone(self.run_batch("FNC", "two"))
        self.assertEqual((self.maps("FNC"), self.report("FNC")["saved_elsewhere"]), (["Ascent", "Ascent"], note("FNC")))

    def test_a_recording_nobody_corrected_is_analyzed_as_new(self):
        with older_release():
            self.assertIsNone(self.run_batch("FNC"))
        games, rounds, publications, _ = self.everything()
        self.assertIsNone(self.run_batch("FNC"))
        self.assertEqual((self.maps("FNC"), self.report("FNC")["saved_elsewhere"]), (["Ascent", "Ascent"], note("FNC")))
        after = self.everything()
        self.assertEqual((after[0][:1], after[1][:2], after[2][:1]), (games, rounds, publications))
        self.assertEqual([len(rows) for rows in after], [2, 4, 2, 0])

    def test_a_reviewed_file_may_name_the_team_in_its_veto_as_people_write_it(self):
        path = self.videos / "one.mp4"
        self.companion(path, veto={
            "reviewed": True, "team_a": "FNC", "team_b": "GX", "best_of": 1, "map_pool": ["Ascent"], "profiles": []})
        self.addCleanup(self.companion, path)
        self.assertIsNone(self.run_batch("FNC"))
        self.assertIsNotNone(self.report("Fnatic")["veto_forecast"])


if __name__ == "__main__":
    unittest.main()
