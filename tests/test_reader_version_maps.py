"""A new version of the readers, a recording with two maps, and a person who corrected one of them."""
from __future__ import annotations

import json
import shutil
import sqlite3
import unittest
from contextlib import contextmanager
from dataclasses import replace
from unittest import mock

from sqlalchemy import func, select

from backend import workflow
from tests.scoreboard_video import KILL_ROWS, maps_board, recognize
from tests.test_machine_read_report import correct
from tests.test_official_several_maps import STARTS, add, choose, recap, recording
from wayfinder import reader_version, scoreboard_rounds
from wayfinder.domain import (
    Detection, GroundTruthCorrection, MapGame, Observation, RawSample, Round, SourcePublication, StageRun,
)
from wayfinder.extraction.vision import stable_digest
from wayfinder.review import ReviewService
from wayfinder.stage_input import StageInput
from wayfinder.store import WayfinderStore

BOARD = maps_board(*STARTS[:2], other=recap)
# A reader that no longer sees the kill of every second round, and where the first round of each map starts.
OTHER_READER = recognize(KILL_ROWS[:1], board=BOARD, hidden=((4, 7.5), (64, 67.5)))
NEWER_EXISTS = "A newer version of the reader exists."
UPDATE = "A newer version of the app has read this recording, so its result was kept. Update this app"


class TwoMaps(unittest.TestCase):
    """Every test starts from the same analysis, by version 1, of a recording that shows Ascent and Bind."""

    @classmethod
    def setUpClass(cls):
        cls.built = built = cls.enterClassContext(recording(*STARTS[:2], listed=(STARTS[:2],)))
        batch = built.run()
        assert batch["status"] == "completed", batch
        built.window = batch["meta_window_id"]
        built.store.close()
        cls.saved = built.root.with_name(f"{built.root.name}-saved")
        shutil.copytree(built.root, cls.saved)
        cls.addClassCleanup(shutil.rmtree, cls.saved)

    def setUp(self):
        self.built.store.close()
        for path in self.built.root.iterdir():
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        shutil.copytree(self.saved, self.built.root, dirs_exist_ok=True)
        self.built.store = WayfinderStore(self.built.root / "wayfinder.sqlite3")
        self.built.recognize = recognize(KILL_ROWS, board=BOARD)
        with self.built.store.session() as session:
            self.ascent, self.bind = session.scalars(select(MapGame.id).order_by(MapGame.ordinal))

    @contextmanager
    def version(self, number, reader=None):
        before = self.built.recognize
        self.built.recognize = reader or before
        try:
            with mock.patch.object(reader_version, "READER_VERSION", number):
                yield
        finally:
            self.built.recognize = before

    def analyze(self):
        source, = self.built.run()["sources"]
        return source

    def correct_ascent(self):
        correct(self.built, "identity", self.ascent, self.ascent, {"opponent": "KOI Reviewed"})

    def readings(self, game_id):
        """The saved Rounds of one map, and what the report shows of it."""
        with self.built.store.session() as session:
            saved = [(row.id, row.number, row.live_start_ms, row.winner, json.dumps(row.metadata_json)) for row in session.scalars(
                select(Round).where(Round.map_game_id == game_id).order_by(Round.number))]
        shown = [(row["round_number"], row["live_start_ms"], [kill["victim"] for kill in row["kills"]])
                 for row in self.report()["machine_read_rounds"]["rounds"] if row["map_game_id"] == str(game_id)]
        return saved, shown

    def report(self):
        return self.built.dossier()

    def notes(self):
        report = self.report()
        return [*report["unknowns"], *report["machine_read_rounds"]["unknowns"]]

    def rows(self):
        with self.built.store.session() as session:
            return [session.scalar(select(func.count()).select_from(model)) for model in (
                MapGame, Round, RawSample, Detection, Observation, GroundTruthCorrection)] + [
                session.scalar(select(func.count()).where(StageRun.map_game_id.is_not(None), StageRun.stage_key.in_(
                    ("canonical_game_state", "vision_detections", "vision_observations"))))]

    def published(self):
        with self.built.store.session() as session:
            row = session.scalar(select(SourcePublication))
            return row.result_artifact_id, dict(workflow._published_analysis(session, row))

    def publish(self, **changed):
        """Publish the saved result with other values, or without those that are None. Another app would do it this way."""
        artifact_id, _analysis = self.published()
        result = self.built.service()._artifact_json(artifact_id)
        analysis = {**result["analysis"], **changed}
        result["analysis"] = {key: value for key, value in analysis.items() if value is not None}
        stored = self.built.store.register_artifact(self.built.artifacts.put_bytes(
            json.dumps(result, sort_keys=True).encode(), "application/json"))
        with self.built.store.session() as session:
            session.scalar(select(SourcePublication)).result_artifact_id = stored.id
        return stored.id


    def save_as_a_release_without_versions(self, files):
        """Give the kill readings and the published result the form they had when source files named them."""
        with self.built.store.session() as session:
            inputs = {}
            for run in session.scalars(select(StageRun).where(StageRun.stage_key.like("vision_%"))):
                old = {key: value for key, value in run.input_json.items() if key != "reader_version"}
                old["contract_hash"] = files["contract"]
                old["detector_hashes"] = {name: files[name] for name in (
                    "abilities", "killfeed", "killfeed_onset", "killfeed_rounds", "objective", "observations")}
                old["template_hashes"] = {**old["template_hashes"], "killfeed_reader": files["killfeed"]}
                if run.stage_key == "vision_detections":
                    inputs[StageInput(run.input_json).sha256] = StageInput(old)
                    run.idempotency_key = f"{run.idempotency_key.rpartition(':')[0]}:{StageInput(old).sha256}"
                else:
                    run.idempotency_key = f"{run.idempotency_key.rpartition(':')[0]}:{stable_digest(old)}"
                run.input_json = old
            for model, column, field in ((RawSample, "payload_json", "provenance"), (Observation, "value_json", "vision_provenance")):
                for row in session.scalars(select(model)):
                    value = getattr(row, column)
                    setattr(row, column, {**value, field: inputs[value[field]["stage_input_sha256"]].reference})
        self.publish(reader_version=None)


class CorrectedMapTests(TwoMaps):
    def test_a_corrected_map_keeps_its_readings_and_the_other_one_gets_the_new_ones(self):
        self.correct_ascent()
        (rounds, kept), (_rounds, before) = self.readings(self.ascent), self.readings(self.bind)
        with self.version(2, OTHER_READER):
            for run in ("first", "second"):
                with self.subTest(run=run):
                    source = self.analyze()
                    self.assertEqual((source["status"], source["error"]), ("completed", None))
                    self.assertEqual(self.readings(self.ascent), (rounds, kept))
                    self.assertNotEqual(self.readings(self.bind)[1], before)
                    self.assertEqual(self.published()[1]["kept_maps"], {str(self.ascent): 1})
                    said = [text for text in self.notes() if NEWER_EXISTS in text]
                    self.assertEqual(len(said), 1, said)
                    self.assertTrue(said[0].startswith("Ascent: "), said)
                    self.assertNotIn("read it differently", " ".join(self.notes()))
                    truth = self.report()["effective_ground_truth"][str(self.ascent)]
                    self.assertEqual(truth["map_game"]["opponent"], "KOI Reviewed")
                    rows = self.rows() if run == "first" else rows
                    self.assertEqual(self.rows(), rows)

    def test_a_kept_map_keeps_its_notices_and_its_official_record(self):
        def saved():
            analysis, game_id = self.published()[1], str(self.ascent)
            return ([row for row in analysis["machine_read_rounds"] if row["context"]["map_game_id"] == game_id],
                    [row for row in analysis["official_record"] if row["map_game_id"] == game_id],
                    {text: row for text, row in analysis["notices"].items()
                     if row.get("map_game_id") == game_id and NEWER_EXISTS not in text})

        self.correct_ascent()
        before = saved()
        self.assertTrue(all(before), before)
        with self.version(2, OTHER_READER):
            for _run in range(2):
                self.assertIsNone(self.analyze()["error"])
                self.assertEqual(saved(), before)

    def test_a_corrected_map_with_an_unknown_old_hash_is_kept_too(self):
        self.save_as_a_release_without_versions({**reader_version.LAST_RELEASE, "killfeed": "e" * 64})
        self.correct_ascent()
        before, rows = self.readings(self.ascent), self.rows()
        source = self.analyze()
        self.assertEqual((source["status"], source["error"]), ("completed", None))
        self.assertEqual((self.readings(self.ascent), self.rows()), (before, rows))
        self.assertIn(NEWER_EXISTS, " ".join(self.notes()))

    def test_maps_of_the_last_release_are_used_as_they_are(self):
        self.save_as_a_release_without_versions(reader_version.LAST_RELEASE)
        self.correct_ascent()
        rows, before = self.rows(), (self.readings(self.ascent), self.readings(self.bind))
        baselines = self.published()[1]["baselines"]
        for _run in range(2):
            self.assertIsNone(self.analyze()["error"])
            self.assertEqual((self.rows(), (self.readings(self.ascent), self.readings(self.bind))), (rows, before))
            self.assertEqual(self.published()[1]["baselines"], baselines)
            self.assertNotIn(NEWER_EXISTS, " ".join(self.notes()))
            self.assertNotIn("kept_maps", self.published()[1])

    def test_a_reader_that_changed_without_a_new_version_still_replaces_no_corrected_map(self):
        self.correct_ascent()
        before = self.readings(self.ascent), self.readings(self.bind), self.published()
        with self.version(1, recognize(KILL_ROWS[:1], board=BOARD)), mock.patch.object(
                workflow, "SCOREBOARD_READER_VERSION", "other"):
            source = self.analyze()
        self.assertEqual(source["status"], "failed")
        self.assertIn("read it differently", source["error"])
        self.assertEqual((self.readings(self.ascent), self.readings(self.bind), self.published()), before)


    def test_a_recording_is_refused_when_the_corrected_map_is_not_found_again(self):
        self.correct_ascent()
        before = self.readings(self.ascent), self.readings(self.bind), self.published(), self.rows(), self.report()
        real = workflow.BroadcastIndexPipeline.run

        def found(change):
            def run(pipeline, **options):
                result = real(pipeline, **options)
                maps = change(*result.index.selected_map_games)
                index = mock.Mock(wraps=result.index, selected_map_games=maps, map_games=maps)
                for candidate in maps if options.get("on_deep_ready") else ():
                    options["on_deep_ready"](candidate)
                return replace(result, index=index)
            return mock.patch.object(workflow.BroadcastIndexPipeline, "run", run)

        for name, change in {
            "gone": lambda first, second: (second,),
            "another start": lambda first, second: (replace(first, start_ms=first.start_ms + 12_000), second),
            "joined with the next": lambda first, second: (replace(first, end_ms=second.end_ms),),
            "another map of the match": lambda first, second: (replace(first, ordinal=3), second),
            # The kept map ends where it did, so the next one would share its last seconds.
            "the next one begins too early": lambda first, second: (
                replace(first, end_ms=first.end_ms - 9_000), replace(second, start_ms=33_000)),
        }.items():
            with self.subTest(name=name), self.version(2, OTHER_READER), found(change):
                source = self.analyze()
                reason = ("finds another map in a part of it" if "too early" in name else
                          "does not find it as the same map in the same part of the recording")
                self.assertEqual((source["status"], source["error"]), ("failed", (
                    "Ascent: the result of the earlier run was kept, because a person corrected this map, and the newer version "
                    f"of the reader {reason}")))
                self.assertEqual((self.readings(self.ascent), self.readings(self.bind), self.published(), self.rows(),
                                  self.report()), before)
        for name, change in {
            "a little later": lambda first, second: (replace(first, start_ms=first.start_ms + 2_000), second),
            # Between two maps lies a part without play, and where it is divided can move.
            "divided a little earlier": lambda first, second: (
                replace(first, end_ms=first.end_ms - 300), replace(second, start_ms=second.start_ms - 300)),
        }.items():
            with self.subTest(name=name), self.version(2, OTHER_READER), found(change):
                self.assertIsNone(self.analyze()["error"])
                self.assertEqual(self.readings(self.ascent), before[0])


class SameReadingsTests(TwoMaps):
    def test_another_wording_of_a_notice_refuses_nothing_and_saves_nothing_twice(self):
        for corrected in (False, True):
            with self.subTest(corrected=corrected):
                if corrected:
                    self.correct_ascent()
                rows, before = self.rows(), (self.readings(self.ascent), self.readings(self.bind))
                with mock.patch.object(scoreboard_rounds, "KILLS_MISSING", f"Other words {corrected}."):
                    source = self.analyze()
                self.assertEqual((source["status"], source["error"]), ("completed", None))
                self.assertEqual((self.rows(), (self.readings(self.ascent), self.readings(self.bind))), (rows, before))
                shown = json.dumps(self.report()["machine_read_rounds"])
                self.assertIn(f"Other words {corrected}.", shown)

    def test_a_new_version_that_reads_the_same_saves_nothing_twice(self):
        rows = self.rows()
        with self.version(2):
            self.assertIsNone(self.analyze()["error"])
        self.assertEqual(self.rows(), rows)


class OlderAppTests(TwoMaps):
    def assert_refused(self, run, before):
        source = run["sources"][0]
        self.assertIn(UPDATE, f"{source['error']} {run['error']}")
        self.assertEqual(self.published(), before)

    def test_an_older_app_leaves_a_newer_result_alone(self):
        self.correct_ascent()
        with self.version(2, OTHER_READER):
            self.analyze()
        self.assertEqual(self.published()[1]["reader_version"], 2)
        with self.built.store.session() as session:
            newest = session.scalars(select(StageRun).where(
                StageRun.map_game_id == self.bind, StageRun.stage_key == "vision_detections").order_by(StageRun.id.desc())).first()
            self.assertEqual(newest.input_json["reader_version"], 2)
        before, state = self.published(), (self.readings(self.ascent), self.readings(self.bind), self.rows())
        self.assert_refused(self.built.run(), before)
        self.assertEqual((self.readings(self.ascent), self.readings(self.bind), self.rows()), state)

    def test_an_older_app_that_picks_another_match_leaves_a_newer_result_alone(self):
        twin = add(self.built, STARTS[0], (0, 0))
        shutil.rmtree(self.built.root / "official" / "answers")
        listed = self.built.run()
        self.assertEqual(listed["status"], "completed", listed["error"])
        with self.version(2, OTHER_READER):
            self.assertIsNone(self.analyze()["error"])
        before, saved = (self.published(), self.rows()), self.built.saved.read_bytes()
        with self.assertRaisesRegex(ValueError, UPDATE):
            choose(self.built, listed, 0, twin, 1)
        self.assertEqual((self.published(), self.rows()), before)
        self.assertEqual(self.built.saved.read_bytes(), saved)

    def test_a_newer_result_counts_even_when_nothing_else_in_it_can_be_read(self):
        def damage(_path, content):
            return content[: len(content) // 2]

        def another_format(_path, content):
            return json.dumps({"analysis": {"reader_version": "2027.1"}}).encode()

        with self.version(2):
            self.assertIsNone(self.analyze()["error"])
        artifact_id, _analysis = self.published()
        path = self.built.artifacts.root / self.built.store.artifact(artifact_id).relative_path
        content = path.read_bytes()
        for change in (damage, another_format):
            with self.subTest(change=change.__name__):
                path.write_bytes(change(path, content))
                if change is another_format:
                    # Without the number beside the maps, the one in the result is all there is.
                    with self.built.store.session() as session:
                        for game in session.scalars(select(MapGame)):
                            state = {**game.metadata_json["machine_state"], "reader_version": 1}
                            game.metadata_json = {**game.metadata_json, "machine_state": state}
                rows, source = self.rows(), self.analyze()
                self.assertIn(UPDATE, source["error"])
                self.assertEqual(self.rows(), rows)
                with self.built.store.session() as session:
                    self.assertEqual(session.scalar(select(SourcePublication.result_artifact_id)), artifact_id)

    def test_a_newer_result_that_arrives_during_the_run_of_an_older_app_stays(self):
        real, arrived = WayfinderStore.set_source_publication, []

        def publish_first(store, *args, **options):
            if args[3] == "complete" and not arrived:
                arrived.append(self.publish(reader_version=2))
            return real(store, *args, **options)

        with mock.patch.object(WayfinderStore, "set_source_publication", publish_first):
            run = self.built.run()
        self.assertEqual(self.published()[0], arrived[0])
        self.assert_refused(run, self.published())

    def test_no_other_app_can_write_between_the_check_and_the_new_result(self):
        real, answers = workflow._refuse_newer, []

        def write_from_another_app(saved):
            real(saved)
            other = sqlite3.connect(self.built.root / "wayfinder.sqlite3", timeout=0)
            try:
                other.execute("UPDATE source_publications SET status = 'complete'")
                other.rollback()
                answers.append("written")
            except sqlite3.OperationalError as error:
                answers.append(str(error))
            finally:
                other.close()

        with mock.patch.object(workflow, "_refuse_newer", write_from_another_app):
            self.assertEqual(self.built.run()["status"], "completed")
        # The first look, before the analysis, holds no lock. The one that publishes does.
        self.assertEqual((answers[0], answers[-1], set(answers)), (
            "written", "database is locked", {"written", "database is locked"}))

    def test_an_older_app_does_not_replace_rounds_whose_newer_analysis_is_not_published_yet(self):
        with self.version(2, OTHER_READER), mock.patch.object(
                WayfinderStore, "set_source_publication", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.built.run()
        before, state = self.published(), (self.readings(self.ascent)[0], self.readings(self.bind)[0], self.rows())
        self.assert_refused(self.built.run(), before)
        self.assertEqual((self.readings(self.ascent)[0], self.readings(self.bind)[0], self.rows()), state)


class PageTests(TwoMaps):
    def test_a_map_correction_is_refused_only_for_the_map_whose_result_was_replaced(self):
        self.correct_ascent()
        pages = {game_id: self.page(game_id) for game_id in (self.ascent, self.bind)}
        with self.version(2, OTHER_READER):
            self.assertIsNone(self.analyze()["error"])
        with self.assertRaisesRegex(ValueError, "analyzed again after you opened this page.*Copy what you wrote"):
            self.rename(self.bind, pages[self.bind])
        self.assertEqual(self.rows()[5], 1)
        # The corrected map kept its result, so a page that shows it is still right.
        self.rename(self.ascent, pages[self.ascent])
        self.rename(self.bind, self.page(self.bind))
        self.assertEqual(self.rows()[5], 3)

    def test_a_correction_of_a_map_that_is_gone_is_refused_in_the_same_words(self):
        page = self.page(self.bind)
        self.built.service()._remove_games([self.bind], self.built.digest)
        with self.assertRaisesRegex(ValueError, "analyzed again after you opened this page"):
            self.rename(self.bind, page)

    def page(self, game_id):
        return ReviewService(self.built.store, self.built.artifacts).review_list(map_game_id=game_id)[0].shown_result

    def rename(self, game_id, page):
        self.built.service().apply_correction(
            correction_kind="map_revision", map_game_id=game_id, target_id=game_id, replacement={"official_map": "Split"},
            reason="seen in the recording", author="analyst", shown_result=page)


if __name__ == "__main__":
    unittest.main()
