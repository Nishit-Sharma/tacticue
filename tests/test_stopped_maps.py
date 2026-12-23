"""A run that stops in one map of a recording keeps the maps before it, and the next run reads only the rest."""
from __future__ import annotations

import errno
import functools
import json
import os
import shutil
import subprocess
import time
import unittest
from contextlib import ExitStack
from unittest import mock

from sqlalchemy import func, select, update

from backend import unfinished, workflow
from tests.scoreboard_video import KILL_ROWS, MAP_STEP, layout_file, maps_board, recognize
from tests.test_machine_read_report import correct
from tests.test_official_several_maps import NAMES, STARTS, recap, recording
from tests.test_official_workflow import second_recording
from wayfinder.domain import Artifact, MapGame, Source, SourcePublication, StageRun
from wayfinder.extraction import killfeed, vision
from wayfinder.extraction.killfeed import _UnreadableOCR
from wayfinder.extraction.scoreboard import _SHEET
from wayfinder.store import WayfinderStore
from wayfinder.unknown_match import NOT_READ_YET

KEPT = "The report kept the earlier result, because it has more of this recording."
# Rows of a result that only say in which order it was made.
_MADE = {"stored_observation_id", "supporting_detection_row_ids"}


def without_row_numbers(value):
    if isinstance(value, dict):
        return {key: without_row_numbers(row) for key, row in value.items() if key not in _MADE}
    return [without_row_numbers(row) for row in value] if isinstance(value, list) else value


class StoppedMaps:
    """Every test starts from the same data folder: the scoreboard is read and the match is found, but no map is read."""

    MAPS = 3

    @classmethod
    def setUpClass(cls):
        cls.built = built = cls.enterClassContext(recording(*STARTS[:cls.MAPS], listed=(STARTS[:cls.MAPS],)))
        built.dead_from = None
        built.recognize = cls.reader()
        extract = workflow.extract_vision_candidate
        built.read = []

        def noted(**options):
            built.place = options["candidate"].ordinal - 1
            built.calls = 0
            built.read.append(built.place)
            return extract(**options)

        cls.enterClassContext(mock.patch.object(workflow, "extract_vision_candidate", noted))
        cls.enterClassContext(mock.patch.object(killfeed, "prove_text_recognition", functools.partial(
            killfeed.prove_text_recognition, timeout_s=0)))
        with mock.patch.object(workflow.LocalWorkflowService, "_extract_candidate_vision", side_effect=RuntimeError("not yet")):
            batch = built.run()
        assert batch["status"] == "partial" and batch["sources"][0]["error"] == "not yet", batch
        built.window = batch["meta_window_id"]
        built.store.close()
        cls.saved = {"nothing": cls.copy("nothing")}
        built.store = WayfinderStore(built.root / "wayfinder.sqlite3")
        batch = built.run()
        assert batch["status"] == "completed", batch
        cls.whole = cls.result(batch), built.counted()
        built.store.close()
        cls.saved["whole"] = cls.copy("whole")

    @classmethod
    def copy(cls, name):
        folder = cls.built.root.with_name(f"{cls.built.root.name}-{name}")
        shutil.copytree(cls.built.root, folder)
        cls.addClassCleanup(shutil.rmtree, folder)
        return folder

    @classmethod
    def reader(cls):
        """Text recognition that never answers again from one map, and one call within it, on."""

        built, read = cls.built, recognize(KILL_ROWS, board=maps_board(*STARTS[:cls.MAPS], other=recap))

        def recognized(pixels, roster):
            if pixels.shape[:2] != _SHEET and built.dead_from is not None:
                built.calls += 1
                if (built.place, built.calls) >= built.dead_from:
                    raise _UnreadableOCR("out of image buffers")
            return read(pixels, roster)

        return recognized

    def setUp(self):
        self.start_from("nothing")

    def start_from(self, name):
        self.built.store.close()
        for path in self.built.root.iterdir():
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        shutil.copytree(self.saved[name], self.built.root, dirs_exist_ok=True)
        self.built.store = WayfinderStore(self.built.root / "wayfinder.sqlite3")
        self.built.dead_from, self.built.read[:] = None, []

    def stop_at(self, how, place):
        """Make the reading of the map at this place stop."""

        stack, built = ExitStack(), self.built
        if how in ("start", "middle"):
            # No map is being read yet. The first call in one only checks that text recognition works.
            built.place = -1
            built.dead_from = (place, 1 if how == "start" else 6)
            stack.callback(setattr, built, "dead_from", None)
            return stack
        cut = workflow.regenerate_clip

        def cut_one(spec, *args, **options):
            if spec.start_ms // (MAP_STEP * 1_000) == place:
                raise (OSError(errno.ENOSPC, "No space left on device") if how == "disk"
                       else subprocess.CalledProcessError(1, "ffmpeg"))
            return cut(spec, *args, **options)

        stack.enter_context(mock.patch.object(workflow, "regenerate_clip", cut_one))
        return stack

    @staticmethod
    def result(batch):
        source, = batch["sources"]
        assert source["result"], source["error"]
        analysis = {key: value for key, value in source["result"]["analysis"].items() if not key.endswith("artifact_id")}
        return without_row_numbers({**analysis, "baselines": sorted(analysis["baselines"])})

    def assert_whole(self, batch):
        """The result and the report are those of one run that was never stopped."""

        self.assertEqual((batch["status"], batch["error"], batch["sources"][0]["stopped"]), ("completed", None, None))
        self.assertEqual(self.result(batch), self.whole[0])
        self.assertEqual(self.built.counted(), self.whole[1])

    def assert_stopped(self, batch, place, why):
        """Every map before this place is in the report, and every place that shows the batch says what is missing."""

        read, missing = [[name.title() for name in NAMES[:self.MAPS][part]] for part in (slice(None, place), slice(place, None))]
        source, = batch["sources"]
        self.assertEqual((batch["status"], source["status"], source["error"], batch["error"]), ("partial", "completed", None, None))
        text = source["stopped"]["text"]
        self.assertTrue(text.startswith(" and ".join(read) + (" was read to its end. " if place == 1 else " were read to their end. ")), text)
        for name in missing:
            self.assertRegex(text, rf"{name} \(from 0:0\d:\d\d to 0:0\d:\d\d\)")
        self.assertIn(f"{'was' if len(missing) == 1 else 'were'} not read, because {why}. ", text)
        self.assertTrue(text.endswith(" and ".join(read) + (" is" if place == 1 else " are") + " not read a second time."), text)
        self.assertEqual({row["official_map"] for row in batch["map_games"]}, set(read))
        report = self.built.dossier()
        part = report["machine_read_rounds"]
        self.assertEqual([row for row in part["rounds"]],
                         [row for row in self.whole[1]["machine_read_rounds"]["rounds"] if row["official_map"] in read])
        self.assertEqual(part["maps_not_read"], [text])
        self.assertTrue(report["partial"])
        for shown in (part, report["emergency_brief"], report["pattern_library"]):
            self.assertIn(text, shown["unknowns"])
        self.assertEqual({row["official_map"] for row in report["map_playbooks"]}, set(read))
        self.assertNotIn("analysis is incomplete", json.dumps(report), "the text above says it better")
        for claim in part["claims"]:
            self.assertEqual(claim["official_map"] is None, claim["text"].endswith("Not every map was read."), claim["text"])
            self.assertNotIn("Over all maps", claim["text"])
        listed = self.built.service().recent_batches(1)["items"][0]
        self.assertEqual((listed["status"], listed["notes"], listed["recordings"], listed["has_dossier"]),
                         ("partial", [text], {"total": 1, "done": 1, "failed": 0, "partly_read": 1}, True))

    def notes(self):
        with self.built.store.session() as session:
            return session.scalar(select(func.count()).where(StageRun.stage_key == "map_reading"))

    def published(self):
        with self.built.store.session() as session:
            return session.scalar(select(SourcePublication.result_artifact_id))

    def check(self, how, place, why):
        with self.stop_at(how, place):
            batch = self.built.run()
        self.assert_stopped(batch, place, why)
        self.built.read[:] = []
        batch = self.built.run()
        self.assertEqual(self.built.read, list(range(place, self.MAPS)), "only the missing maps are read")
        self.assert_whole(batch)
        self.assertEqual(self.notes(), 0)


class ThreeMapsTests(StoppedMaps, unittest.TestCase):
    def test_text_recognition_fails_at_the_start_of_the_second_map(self):
        self.check("start", 1, "text recognition stopped")

    def test_text_recognition_fails_in_the_middle_of_the_second_map(self):
        self.check("middle", 1, "text recognition stopped")

    def test_the_clip_tool_fails_at_the_end_of_the_last_map(self):
        self.check("clip", 2, "a clip could not be made")

    def test_a_map_that_fails_every_time_does_not_keep_the_others_from_being_read(self):
        for place, read in ((1, "Ascent and Lotus were"), (0, "Bind and Lotus were")):
            with self.subTest(place):
                self.start_from("nothing")
                with self.stop_at("clip", place):
                    for again in (list(range(self.MAPS)), [place]):
                        self.built.read[:] = []
                        text = self.built.run()["sources"][0]["stopped"]["text"]
                        self.assertTrue(text.startswith(f"{read} read to their end. {NAMES[place].title()} (from "), text)
                        self.assertEqual(self.built.read, again)
                self.assert_whole(self.built.run())

    def test_the_disk_is_full_in_the_second_map(self):
        with self.stop_at("disk", 1):
            text = self.built.run()["sources"][0]["stopped"]["text"]
        self.assertIn("because the disk is full. Free some disk space and run the recording again; Ascent is not", text)


class TwoMapsTests(StoppedMaps, unittest.TestCase):
    MAPS = 2

    def test_text_recognition_fails_at_the_start_of_the_last_map(self):
        self.check("start", 1, "text recognition stopped")

    def test_text_recognition_fails_in_the_middle_of_the_last_map(self):
        self.check("middle", 1, "text recognition stopped")

    def test_the_clip_tool_fails_at_the_end_of_the_last_map(self):
        self.check("clip", 1, "a clip could not be made")

    def test_without_text_recognition_in_the_first_map_the_run_is_an_error_as_before(self):
        with self.stop_at("start", 0):
            batch = self.built.run()
        self.assertEqual((batch["status"], batch["sources"][0]["status"], self.published()), ("partial", "failed", None))
        self.assertIn("Text recognition", batch["sources"][0]["error"])

    def test_when_every_map_fails_the_first_reason_is_the_error(self):
        with mock.patch.object(workflow, "regenerate_clip", side_effect=subprocess.CalledProcessError(1, "ffmpeg")):
            batch = self.built.run()
        self.assertEqual((batch["sources"][0]["status"], self.published()), ("failed", None))
        self.assertIn("video tool", batch["sources"][0]["error"])

    def test_an_earlier_result_with_every_map_is_kept(self):
        for how in ("start", "clip"):
            with self.subTest(how):
                self.start_from("whole")
                before = self.published(), self.built.counted()
                with self.stop_at(how, 1):
                    batch = self.built.run()
                source, = batch["sources"]
                self.assertEqual((source["status"], self.published(), self.built.counted()), ("failed", *before))
                # The report has Bind, so nothing may say that it was not read, or ask for another run.
                why = "text recognition stopped" if how == "start" else "a clip could not be made"
                self.assertRegex(source["error"], rf"^{KEPT} This run stopped at Bind \(from [\d:]+ to [\d:]+\), because {why}\. "
                                                  r"Nothing is left to do, because the report has Bind\.$")
                listed = self.built.service().recent_batches(1)["items"][0]
                self.assertEqual((listed["id"], listed["notes"], listed["recordings"]["failed"]), (batch["id"], [source["error"]], 1))
        self.built.read[:] = []
        self.assert_whole(self.built.run())
        self.assertEqual(self.built.read, [1])

    def test_a_stopped_batch_says_when_a_later_run_read_the_rest(self):
        """Only while the report really has what this batch lacks."""

        def said():
            """What the page of the first batch and its line in the list say."""
            service = self.built.service()
            page = service.batch(first["id"], include_results=False)["sources"][0]["stopped"]["text"]
            listed, = [row for row in service.recent_batches(9)["items"] if row["id"] == first["id"]]
            self.assertEqual((listed["notes"], listed["status"]), ([page], "partial"))
            return page

        with self.stop_at("start", 1):
            first = self.built.run()
            text = first["sources"][0]["stopped"]["text"]
            self.assertTrue(text.endswith(" Run the recording again; Ascent is not read a second time."), text)
            self.built.run()
        self.assertEqual(said(), text, "the second run stopped as well")
        self.built.run()
        now = said()
        self.assertRegex(now, r"^Ascent was read to its end\. Bind \(from [\d:]+ to [\d:]+\) was not read, because text recognition "
                              r"stopped\. A later run of this recording read the rest, and the report has it\.$")
        with self.built.store.session() as session:
            row = session.scalars(select(SourcePublication)).one()
            kept = {name: getattr(row, name) for name in ("target_team", "meta_window_id", "status")}
        for changed in ({"target_team": "koi"}, {"meta_window_id": "another event"}, {"status": "pending"}):
            with self.subTest(changed), self.built.store.session() as session:
                session.execute(update(SourcePublication).values(**changed))
                session.commit()
                self.assertEqual(said(), text)
                session.execute(update(SourcePublication).values(**kept))
        self.assertEqual(said(), now)
        service = self.built.service()
        before = service.recent_batches(9)
        # The page asks every few seconds, so nothing that was read once is read again.
        with mock.patch.object(workflow, "_published_analysis", side_effect=AssertionError("read again")):
            self.assertEqual(service.recent_batches(9), before)
        with self.built.store.session() as session:
            path = self.built.artifacts.root / session.get(Artifact, self.published()).relative_path
        content = path.read_bytes()
        path.write_bytes(content.replace(b"Ascent", b"Ascend"))
        self.assertEqual(said(), text, "a damaged result proves nothing")
        listed = lambda: next(row["notes"] for row in service.recent_batches(9)["items"] if row["id"] == first["id"])
        self.assertEqual(listed(), [text], "a file that changes is noticed while the app runs, also with the same size")
        path.write_bytes(content)
        with mock.patch.object(workflow, "_published_analysis", return_value=None):
            self.assertEqual(listed(), [text])
        self.assertEqual(listed(), [now], "a read that failed once is tried again")

    def test_a_kept_result_without_kills_never_leaves_nothing_to_do(self):
        with mock.patch.object(vision, "visit_selective", side_effect=vision.ContractError("cut off")):
            self.assertIsNone(self.built.run()["sources"][0]["stopped"])
        for how in ("start", "clip"):
            with self.subTest(how), self.stop_at(how, 0):
                self.assertTrue(self.built.run()["sources"][0]["error"].endswith(
                    " The report still lacks the kills of Ascent and the kills of Bind. Run the recording again to read them."))
        self.assertEqual(self.built.run()["status"], "completed")
        self.assertEqual([len(row["kills"]) for row in self.built.dossier()["machine_read_rounds"]["rounds"]], [1] * 4)

    def test_a_kept_result_is_described_only_as_far_as_the_app_knows_it(self):
        self.start_from("whole")
        with self.stop_at("start", 1):
            batch = self.built.run()["id"]
        service = self.built.service()

        def ends(words):
            row, listed = service.batch(batch)["sources"][0], service.recent_batches(1)["items"][0]
            self.assertTrue(row["error"].endswith(words), row["error"])
            self.assertEqual(listed["notes"], [row["error"]])
            return row.get("report_has")

        self.assertEqual(ends(" Nothing is left to do, because the report has Bind."), ["Ascent", "Bind"])
        with self.built.store.session() as session:
            bind = session.scalars(select(MapGame).where(MapGame.ordinal == 2)).one()
            source, saved = bind.series.segment.source, bind.metadata_json
            bind.metadata_json = {**saved, NOT_READ_YET: True}
        ends(" The report still lacks the kills of Bind. Run the recording again to read them.")
        with self.built.store.session() as session:
            session.get(MapGame, bind.id).metadata_json = saved
            # Another file was at the same place later. Nothing says which of the two this run was about.
            session.add(Source(kind=source.kind, locator="/elsewhere.mp4", content_sha256="ab" * 32, metadata_json={
                "locators": [{"kind": source.kind, "locator": source.locator}]}))
        self.assertIsNone(ends(" because text recognition stopped."))
        with self.built.store.session() as session:
            session.delete(session.scalars(select(Source).where(Source.content_sha256 == "ab" * 32)).one())
            path = self.built.artifacts.root / session.get(Artifact, self.published()).relative_path
        content = path.read_bytes()
        path.write_bytes(content + b" ")
        ends(f"stopped. {unfinished.UNREADABLE}")
        path.unlink()
        ends(f"stopped. {unfinished.GONE}")
        path.write_bytes(content)
        ends(" Nothing is left to do, because the report has Bind.")

    def test_a_video_that_cannot_be_read_takes_no_kills_from_an_earlier_result(self):
        read = vision.visit_selective

        def cut_off(source, plan, *args, **options):
            if self.built.place == 1:
                raise vision.ContractError("cut off")
            return read(source, plan, *args, **options)

        with mock.patch.object(vision, "visit_selective", cut_off):
            batch = self.built.run()
            text = batch["sources"][0]["stopped"]["text"]
            self.assertRegex(text, r"The kills of Bind \(from .*\) were not read, because the video could not be read\. Run")
            self.assertEqual((batch["status"], len(batch["map_games"])), ("partial", 2))
            self.assertEqual([len(row["kills"]) for row in self.built.dossier()["machine_read_rounds"]["rounds"]], [1, 1, 0, 0])
        self.built.read[:] = []
        self.assertEqual(self.built.run()["status"], "completed")
        self.assertEqual(self.built.read, [1])
        self.start_from("whole")
        with mock.patch.object(vision, "visit_selective", cut_off):
            self.assertRegex(self.built.run()["sources"][0]["error"], rf"^{KEPT} This run did not read the kills of Bind \(.*\), because "
                             r"the video could not be read\. Nothing is left to do, because the report has Bind\.$")
        self.assertEqual(self.built.counted(), self.whole[1])

    def test_a_partial_result_that_arrives_after_a_complete_one_is_not_published(self):
        """Another process can publish every map between the stop of this run and its last step."""

        publish = WayfinderStore.set_source_publication

        def after_another_run(store, *args, **options):
            if "validate" in options and self.built.dead_from:
                self.built.dead_from = None
                self.built.run()
                self.whole_id = self.published()
            return publish(store, *args, **options)

        with self.stop_at("start", 1), mock.patch.object(WayfinderStore, "set_source_publication", after_another_run):
            batch = self.built.run()
        self.assertEqual((batch["status"], self.published()), ("failed", self.whole_id))
        self.assertRegex(batch["error"], rf"^{KEPT} This run stopped at Bind .* Nothing is left to do, because the report has Bind\.$")
        self.assertNotIn("Run the recording again", batch["sources"][0]["stopped"]["text"])
        self.assertNotIn("was not read", json.dumps(self.built.dossier()))

    def test_a_corrected_map_of_a_partial_result_keeps_its_correction(self):
        with self.stop_at("start", 1):
            self.built.run()
        with self.built.store.session() as session:
            ascent = session.scalar(select(MapGame.id).where(MapGame.ordinal == 1))
        correct(self.built, "identity", ascent, ascent, {"opponent": "KOI Reviewed"})
        self.built.read[:] = []
        batch = self.built.run()
        self.assertEqual((batch["status"], batch["error"], self.built.read), ("completed", None, [1]))
        self.assertEqual([(row["official_map"], row["opponent"]) for row in self.built.dossier()["machine_read_rounds"]["rounds"]],
                         [("Ascent", "KOI Reviewed")] * 2 + [("Bind", "Movistar KOI")] * 2)

    def test_a_report_of_two_recordings_names_the_one_that_was_stopped(self):
        self.built.run()
        second, _digest = second_recording(self.built)
        try:
            with self.stop_at("start", 1):
                batch = self.built.run(second)
        finally:
            layout_file(self.built.layouts, self.built.digest)
        self.assertEqual(batch["status"], "partial", batch["sources"][0]["error"])
        report = self.built.dossier()
        said, = report["machine_read_rounds"]["maps_not_read"]
        self.assertRegex(said, r"Bind \(in second\.mp4 from 0:01:\d\d to 0:01:\d\d\) was not read, because")
        self.assertIn(said, report["emergency_brief"]["unknowns"])
        over_all = lambda: [row["text"] for row in self.built.dossier()["machine_read_rounds"]["claims"] if row["official_map"] is None]
        self.assertTrue(over_all())
        self.assertNotIn("Not every map", " ".join(over_all()), "Bind stands in the report from the other recording")
        # The recording of one map often shows the start of the next one, which has a recording of its own.
        text = "Ascent: Another map starts in this recording, from 0:01:02 to 0:01:20. It was not read."
        with self.built.store.session() as session:
            second = session.scalars(select(SourcePublication).order_by(SourcePublication.id.desc())).first()
            artifact = session.get(Artifact, second.result_artifact_id)
            result = json.loads(self.built.artifacts.resolve(artifact).read_bytes())
            result["analysis"].pop("stopped")
            result["analysis"]["unknowns"] = [text]
            result["analysis"]["notices"] = {}
            saved = self.built.artifacts.put_bytes(json.dumps(result).encode(), "application/json")
        new = self.built.store.register_artifact(saved).id
        with self.built.store.session() as session:
            session.get(SourcePublication, second.id).result_artifact_id = new
        part = self.built.dossier()["machine_read_rounds"]
        self.assertNotIn("Not every map", " ".join(over_all()))
        self.assertNotIn("maps_not_read", part)
        self.assertTrue([row for row in part["unknowns"] if "Another map starts in this recording" in row], part["unknowns"])

    def test_kills_that_a_later_run_looked_for_and_did_not_find_are_not_said_to_be_read(self):
        read, recognized = vision.visit_selective, self.built.recognize

        def cut_off(source, plan, *args, **options):
            if self.built.place == 1:
                raise vision.ContractError("cut off")
            return read(source, plan, *args, **options)

        with mock.patch.object(vision, "visit_selective", cut_off):
            first = self.built.run()["id"]
        self.built.recognize = lambda pixels, roster: (
            () if roster and pixels.shape[:2] != _SHEET and self.built.place == 1 else recognized(pixels, roster))
        self.addCleanup(setattr, self.built, "recognize", recognized)
        self.assertEqual(self.built.run()["status"], "completed")
        self.assertEqual([len(row["kills"]) for row in self.built.dossier()["machine_read_rounds"]["rounds"]], [1, 1, 0, 0])
        text = self.built.service().batch(first)["sources"][0]["stopped"]["text"]
        self.assertTrue(text.endswith("could not be read. A later run read the video, but found no kills of Bind."), text)

    def test_the_counts_name_a_gap_that_no_recording_fills(self):
        """One recording has Bind without its kills. The other one does not have it, and then not its kills either."""

        read = vision.visit_selective

        def cut_off(source, plan, *args, **options):
            if self.built.place == 1:
                raise vision.ContractError("cut off")
            return read(source, plan, *args, **options)

        def assert_named():
            claims = [row["text"] for row in self.built.dossier()["machine_read_rounds"]["claims"] if row["official_map"] is None]
            self.assertTrue(claims)
            for text in claims:
                self.assertTrue(text.endswith("Not every map was read."), text)

        self.addCleanup(layout_file, self.built.layouts, self.built.digest)
        with mock.patch.object(vision, "visit_selective", cut_off):
            self.built.run()
            second, _digest = second_recording(self.built)
            with self.stop_at("start", 1):
                self.built.run(second)
            assert_named()
            batch = self.built.run(second)
        self.assertIn("The kills of Bind", batch["sources"][0]["stopped"]["text"])
        assert_named()

    def test_a_map_is_read_again_when_one_of_its_clips_is_gone(self):
        with self.stop_at("start", 1):
            self.built.run()
        kill = self.built.dossier()["machine_read_rounds"]["rounds"][0]["kills"][0]
        clip, = kill["evidence_ids"]
        self.built.service().evidence_artifact(clip)[0].unlink()
        self.built.read[:] = []
        self.assert_whole(self.built.run())
        self.assertEqual(self.built.read, [0, 1])


class SeveralProcessesTests(StoppedMaps, unittest.TestCase):
    MAPS = 2

    def child(self, work):
        """Run work in another process, which then ends at once."""

        self.built.store.close()
        pid = os.fork()
        if pid == 0:
            try:
                self.built.store = WayfinderStore(self.built.root / "wayfinder.sqlite3")
                work()
            finally:
                os._exit(1)
        self.built.store = WayfinderStore(self.built.root / "wayfinder.sqlite3")
        return pid

    def test_the_process_is_killed_between_two_maps_and_starts_again(self):
        batch_id = self.built.service().submit_batch(
            sources=[str(self.built.source)], target_team="Fnatic", meta_window_id=self.built.window)["id"]
        extract = workflow.extract_vision_candidate

        def killed(**options):
            return os._exit(9) if options["candidate"].ordinal == 2 else extract(**options)

        def work():
            with mock.patch.object(workflow, "extract_vision_candidate", killed):
                self.built.service().run_batch(batch_id)

        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(self.child(work), 0)[1]), 9)
        service = self.built.service()
        self.assertEqual((service.recoverable_batch_ids(), self.notes()), ([batch_id], 1))
        service.prepare_batch_recovery(batch_id)
        service.run_batch(batch_id)
        self.assertEqual(self.built.read, [1])
        self.assert_whole(service.batch(batch_id))

    def test_two_processes_read_one_recording(self):
        flag = self.built.root / "started"
        extract = workflow.extract_vision_candidate

        def stops_in_the_second_map(**options):
            if options["candidate"].ordinal == 2:
                raise killfeed.TextRecognitionUnavailable("out of image buffers")
            flag.touch()
            return extract(**options)

        def work():
            with mock.patch.object(workflow, "extract_vision_candidate", stops_in_the_second_map):
                self.built.run()
            os._exit(0)

        pid = self.child(work)
        deadline = time.monotonic() + 30
        while not flag.exists():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.02)
        batch = self.built.run()
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), 0)
        self.assertEqual(self.built.read, [1], "the map that the other process read is not read again")
        self.assertEqual(self.result(batch), self.whole[0])
        self.assertEqual(self.built.dossier()["machine_read_rounds"], self.whole[1]["machine_read_rounds"])
        with self.built.store.session() as session:
            self.assertEqual(session.scalar(select(func.count()).select_from(MapGame)), 2)


if __name__ == "__main__":
    unittest.main()
