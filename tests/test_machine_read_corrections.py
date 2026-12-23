"""Corrections and recomputation never treat a round the app read itself as reviewed."""
from __future__ import annotations

import json
import unittest

from sqlalchemy import func, select

from backend.recompute import _latest_dossier
from tests.scoreboard_video import app
from tests.test_end_to_end import _reviewed_manifest
from wayfinder.domain import Detection, GroundTruthCorrection, MapGame, Observation, Round, StageRun, StateInterval
from wayfinder.review import ReviewService


class MachineReadCorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        cls.built.analysis()

    def ids(self, model):
        with self.built.store.session() as session:
            return list(session.scalars(select(model.id).order_by(model.id)))

    def saved(self):
        with self.built.store.session() as session:
            return (session.scalar(select(func.count()).select_from(GroundTruthCorrection)),
                    session.scalar(select(func.count()).where(StageRun.stale)))

    def correct(self, kind, target_id, replacement, reason="checked on the recording"):
        return self.built.service().apply_correction(
            correction_kind=kind, map_game_id=self.ids(MapGame)[0], target_id=target_id,
            replacement=replacement, reason=reason, author="analyst",
        )

    def test_a_target_inside_the_round_is_refused_and_nothing_is_saved(self):
        interval, second_round = self.ids(StateInterval)[0], self.ids(Round)[1]
        cases = (
            ("score", second_round, {"winner": "koi"}),
            ("round", second_round, {"live_start_ms": 22_100}),
            ("side", second_round, {"side": "attack"}),
            ("round_observations", second_round, {"observations": []}),
            ("interval", interval, {"end_ms": 6_000}),
            ("live_replay", interval, {"broadcast_state": "replay"}),
            ("detection", self.ids(Detection)[0], {"decision": "accept"}),
            ("observation", self.ids(Observation)[0], {"decision": "reject"}),
        )
        saved = self.saved()
        for kind, target_id, replacement in cases:
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, "The app read this round itself and nobody has reviewed it"):
                    self.correct(kind, target_id, replacement)
                self.assertEqual(self.saved(), saved)

    def test_the_review_page_is_told_which_items_cannot_be_corrected_and_why(self):
        items = [item.to_dict() for item in ReviewService(self.built.store, self.built.artifacts).review_items()]
        kills = [item for item in items if item["kind"] in {"vision_detection", "vision_observation"}]
        self.assertEqual(len(kills), len(self.ids(Detection)) + len(self.ids(Observation)))
        for item in kills:
            with self.subTest(kind=item["kind"], target=item["target_id"]):
                with self.assertRaises(ValueError) as refused:
                    self.correct(item["correction_kind"], item["target_id"], {"decision": "accept"})
                self.assertEqual(item["not_correctable"], str(refused.exception))

    def test_the_map_itself_can_be_corrected_and_its_report_is_rebuilt_without_the_unreviewed_rounds(self):
        game_id = self.ids(MapGame)[0]
        self.correct("map_revision", game_id, {"official_map": "Bind"})
        built = self.built
        report, _run_id = _latest_dossier(built.store, built.artifacts, "Fnatic", built.window, game_id)
        self.assertEqual(report["round_explorer"]["rounds"], [])
        truth = report["effective_ground_truth"][str(game_id)]
        self.assertEqual(truth["map_game"]["official_map"], "Bind")
        self.assertEqual((truth["rounds"], truth["state_intervals"]), ([], []))
        # Its kills cannot be reviewed, so they do not hold the rebuilt report back.
        self.assertIn(str(game_id), built.dossier().get("effective_ground_truth", {}))

    def test_a_corrected_reading_neither_hides_nor_rebuilds_the_report(self):
        built, before = self.built, self.built.dossier()
        self.assertTrue(before["machine_read_rounds"]["rounds"])
        with built.store.session() as session:
            reading = GroundTruthCorrection(
                correction_kind="reading", map_game_id=self.ids(MapGame)[0], target_type="rounds", target_id=self.ids(Round)[0],
                replacement_json={}, reason="checked on the recording", reviewer="analyst", stale_stage_keys=["dossier"])
            session.add(reading)
        self.addCleanup(self.forget, reading.id)
        self.assertEqual(built.dossier(), before)
        self.assertEqual(built.run()["status"], "completed")
        self.assertEqual(built.dossier(), before)
        with built.store.session() as session:
            rebuilt = [run.id for run in session.scalars(select(StageRun))
                       if (run.input_json or {}).get("correction_id") == reading.id]
        self.assertEqual(rebuilt, [])

    def forget(self, correction_id):
        with self.built.store.session() as session:
            session.delete(session.get(GroundTruthCorrection, correction_id))


class ReviewedFileAfterwardsTests(unittest.TestCase):
    def test_a_reviewed_file_added_later_is_refused_in_plain_words_and_changes_nothing(self):
        with app() as built:
            built.analysis()
            before = built.dossier()
            companion = built.source.with_name(f"{built.source.name}.wayfinder.json")
            companion.write_text(json.dumps(_reviewed_manifest(built.digest)))
            source, = built.run()["sources"]
            self.assertEqual((source["status"], source["error"]), (
                "failed", "The app analyzed this recording by itself before it had this reviewed file, and it cannot "
                "combine the two. The file was not used, and the earlier result was kept. To run this recording again, "
                "remove the file. To use the file, start the app with a new, empty data folder. The README says how."))
            self.assertEqual(built.dossier(), before)
            companion.unlink()
            source, = built.run()["sources"]
            self.assertEqual((source["status"], source["error"]), ("completed", None))
            self.assertEqual(built.dossier(), before)


class MissingReviewedBaselineTests(unittest.TestCase):
    def test_a_reviewed_round_without_its_baseline_is_still_an_error(self):
        with app() as built:
            built.analysis()
            with built.store.session() as session:
                game = session.scalar(select(MapGame))
                game_id = game.id
                session.add(Round(map_game=game, number=9, setup_start_ms=32_000, live_start_ms=33_000,
                                  resolution_ms=34_000, metadata_json={"end_ms": 35_000}))
            with self.assertRaisesRegex(ValueError, "reviewed tactical baseline is missing"):
                built.service().apply_correction(
                    correction_kind="map_revision", map_game_id=game_id, target_id=game_id,
                    replacement={"official_map": "Bind"}, reason="checked on the recording", author="analyst",
                )


if __name__ == "__main__":
    unittest.main()
