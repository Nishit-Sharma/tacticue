"""A recording without reviewed round data, taken through the app's batch path."""
from __future__ import annotations

import subprocess
import unittest
from unittest import mock

from sqlalchemy import select, update

from tests.killfeed_video import players
from tests.scoreboard_video import EDGE_ROWS, KILL_ROWS, app, board_at, layout_file, recognize, show_rows
from wayfinder.domain import (
    Detection,
    GroundTruthCorrection,
    MapGame,
    Observation,
    RawSample,
    Round,
    StageRun,
    StateInterval,
)
from wayfinder.extraction import decode, scoreboard, vision
from wayfinder.extraction.killfeed import TextRecognitionUnavailable, _UnreadableOCR
from wayfinder.extraction.scoreboard import _SHEET


NO_ROUND_NUMBER = "No round number could be read from the scoreboard in any frame, so no rounds or kills were read."
UNKNOWN_LAYOUT = (
    "This recording's scoreboard layout is not known yet, so no rounds or kills were read. The app knows the "
    "scoreboards of most official VCT broadcasts since 2023, and those of the Chinese league since 2025. If this is one "
    "of them, use the original full picture, without a stream overlay, black bars or cropping, then run it again."
)


class ScoreboardWorkflowTests(unittest.TestCase):
    def saved(self, built):
        with built.store.session() as session:
            rounds = [
                (row.number, row.setup_start_ms, row.live_start_ms, row.resolution_ms, row.winner, dict(row.metadata_json))
                for row in session.scalars(select(Round).order_by(Round.id))
            ]
            kills = session.execute(
                select(Round.number, Observation.value_json)
                .join(Detection, Observation.detection_id == Detection.id)
                .join(RawSample, Detection.raw_sample_id == RawSample.id)
                .join(StateInterval, RawSample.state_interval_id == StateInterval.id)
                .join(Round, StateInterval.round_id == Round.id)
                .order_by(Round.number)
            ).all()
            return rounds, [(number, value) for number, value in kills], len(session.scalars(select(MapGame)).all())

    def test_rounds_and_kills_are_found_and_saved_as_machine_read(self):
        with app() as built:
            analysis = built.analysis()
            rounds, kills, games = self.saved(built)
            rows = analysis["machine_read_rounds"]
            self.assertEqual([row["number"] for row in rows], [1, 2])
            for row, live, end, before, after, winner in zip(
                rows, (6_000, 22_000), (14_000, 30_000), ([0, 0], [0, 1]), ([0, 1], [1, 1]), ("fnatic", "koi"), strict=True
            ):
                self.assertTrue(row["machine_read"])
                self.assertAlmostEqual(row["live_start_ms"], live, delta=250)
                self.assertAlmostEqual(row["resolution_ms"], end, delta=250)
                self.assertEqual((row["score_before"], row["score_after"]), (before, after))
                self.assertEqual((row["side"], row["winner"]), ("defense", winner))
                self.assertEqual(row["context"]["round_number"], row["number"])
                self.assertEqual(row["context"]["official_map"], "Ascent")
                kill, = row["observations"]
                self.assertFalse(kill["reviewed"])
                self.assertEqual(kill["attributes"]["vision_kind"], "kill")
                path, media_type = built.service().evidence_artifact(kill["evidence_ids"][0])
                self.assertTrue(path.is_file())
                self.assertEqual(media_type, "video/mp4")
            for row, onset in zip(rows, (8_000, 25_000), strict=True):
                self.assertAlmostEqual(row["observations"][0]["timestamp_ms"], onset, delta=300)
            self.assertEqual(games, 1)
            self.assertEqual([row[0] for row in rounds], [1, 2])
            self.assertTrue(all(row[5]["machine_read"] for row in rounds))
            self.assertEqual([number for number, _value in kills], [1, 2])
            # Unreviewed rounds stay out of everything that counts as reviewed.
            for key in ("rounds", "observations"):
                self.assertEqual(analysis[key], [])
            # The scoreboard leaves about 4 s after each round, while kills still count.
            said = [text for text in analysis["unknowns"] if text.startswith("Ascent round ")]
            self.assertEqual(len(said), 2, said)
            for number, text in enumerate(said, 1):
                self.assertIn(f"round {number}: The scoreboard is not on screen right after this round", text)

    def test_an_overtime_round_and_its_kills_are_found(self):
        def late(second):
            shown = board_at(second)
            return shown and (shown[0] + 23, (shown[1][0] + 12, shown[1][1] + 11), shown[2])

        with app() as built:
            built.recognize = recognize(KILL_ROWS, board=late)
            rows = built.analysis()["machine_read_rounds"]
            self.assertEqual(
                [(24, [12, 11], [12, 12], 1), (25, [12, 12], [13, 12], 1)],
                [(row["number"], row["score_before"], row["score_after"], len(row["observations"])) for row in rows],
            )

    def test_a_recording_that_ends_before_the_final_score_is_said_to_be_unfinished(self):
        with app() as built:
            said, = (text for text in built.analysis()["unknowns"] if "final score" in text)
            self.assertTrue(said.startswith("Ascent: The last score read is FNATIC 1, Movistar KOI 1, at 0:00:3"), said)

    def test_two_maps_of_the_same_teams_give_no_rounds_and_a_reason(self):
        with app() as built, mock.patch("wayfinder.scoreboard_maps.MAP_SECONDS", 8):
            def twice(second):
                return board_at(second if second < 18.1 else second - 18.1)

            built.recognize = recognize(KILL_ROWS, board=twice)
            analysis = built.analysis()
            self.assertEqual([], analysis["machine_read_rounds"])
            said, = (text for text in analysis["unknowns"] if "maps" in text)
            self.assertTrue(said.startswith("Ascent: This recording shows 2 maps: 0:00:0"), said)
            self.assertIn("so no rounds or kills were read", said)
            self.assertIn(said, built.dossier()["machine_read_rounds"]["unknowns"])

    def test_two_maps_found_later_keep_the_saved_rounds_and_give_the_reason(self):
        with app() as built:
            with mock.patch("backend.workflow.SCOREBOARD_READER_VERSION", "scoreboard@earlier"):
                self.assertEqual(2, len(built.analysis()["machine_read_rounds"]))
            built.recognize = recognize(KILL_ROWS, board=lambda second: board_at(second if second < 18.1 else second - 18.1))
            with mock.patch("wayfinder.scoreboard_maps.MAP_SECONDS", 8):
                error = built.run()["sources"][0]["error"]
            self.assertIn("Ascent: the result of the earlier run was kept, because no rounds could be read this time. "
                          "This recording shows 2 maps: 0:00:0", error)
            self.assertIn("Cut the recording so that it holds only that map", error)

    def test_the_slow_identity_pass_is_skipped_when_the_scoreboard_was_read(self):
        """The hardware decoder fails here, so the analysis also has to say that rounds and kills were read in software."""
        real = subprocess.Popen

        def without_hardware(command, *args, **options):
            return real(("false",) if "-hwaccel" in command else command, *args, **options)

        with app() as built, mock.patch(
            "wayfinder.extraction.automatic_broadcast.BroadcastCandidateDetector.detect",
            side_effect=AssertionError("the one frame a second identity pass ran"),
        ), mock.patch.object(decode, "_videotoolbox_gate", return_value=(True, None)), mock.patch.object(
            decode, "_HARDWARE_CODECS", {"mpeg4"}
        ), mock.patch.object(decode.subprocess, "Popen", without_hardware), mock.patch.object(
            # The tests share the pictures of a recording, but these have to come from this decoder and stay here.
            scoreboard, "visit_selective", decode.visit_selective
        ), mock.patch.object(vision, "visit_selective", decode.visit_selective):
            analysis = built.analysis()
            self.assertEqual(len(analysis["machine_read_rounds"]), 2)
            self.assertGreaterEqual(analysis["decode"]["decoded_frames"], 36)
            for backends in (analysis["decode"]["backends"], analysis["decode"]["kill_backends"]):
                self.assertTrue(backends)
                for backend in backends:
                    self.assertRegex(backend, r"^ffmpeg-videotoolbox-corevideo, in software from 0:\d\d$")

    def test_what_the_scoreboard_did_not_show_is_said_in_plain_words(self):
        with app() as built:
            built.recognize = recognize(KILL_ROWS, hidden=((4, 7.5),))
            analysis = built.analysis()
            first, second = analysis["machine_read_rounds"]
            self.assertIsNone(first["live_start_ms"])
            self.assertIsNotNone(second["live_start_ms"])
            said = [
                text for text in analysis["unknowns"]
                if text.startswith("Ascent round ") and "right after this round" not in text
            ]
            self.assertEqual(len(said), 1, analysis["unknowns"])
            self.assertTrue(said[0].startswith("Ascent round 1: "))
            self.assertIn("so the moment this round went live is unknown.", said[0])

    # Two tests, so that they can run at the same time.
    def test_a_kill_beside_a_hidden_scoreboard_has_its_true_time_or_is_said_to_be_missing(self):
        self.check_edges(list(EDGE_ROWS)[::2])

    def test_a_kill_beside_another_hidden_part_has_its_true_time_or_is_said_to_be_missing(self):
        self.check_edges(list(EDGE_ROWS)[1::2])

    def check_edges(self, names):
        pairs = list(zip(*players()))
        for name in names:
            hidden, rows, listed = EDGE_ROWS[name]
            with self.subTest(name=name), app() as built:
                show_rows(built, rows, hidden=hidden)
                round_ = built.analysis()["machine_read_rounds"][0]
                texts = built.dossier()["machine_read_rounds"]["rounds"][0]["unknowns"]
                kills = {row["value"]: row["timestamp_ms"] for row in round_["observations"]}
                self.assertEqual(sorted(kills), sorted("->".join(pairs[index]) for index in listed))
                for index, (start, _end) in enumerate(rows):
                    if index in listed:
                        self.assertAlmostEqual(kills["->".join(pairs[index])], start * 1_000, delta=300)
                        continue
                    said = [text for text in texts if " killing ".join(pairs[index]) in text]
                    missing = [
                        gap for gap in round_["critical_ambiguities"]
                        if ("may be missing" in gap["message"] or "were not counted" in gap["message"])
                        and gap["start_ms"] - 1_000 <= start * 1_000 < gap["end_ms"]
                    ]
                    self.assertTrue(said or missing, (index, texts))

    def test_a_second_run_reuses_the_saved_scoreboard_readings(self):
        with app() as built:
            first = built.analysis()
            with mock.patch(
                "backend.workflow.read_scoreboard", side_effect=AssertionError("the scoreboard was read twice")
            ):
                second = built.analysis()
            self.assertEqual(first["machine_read_rounds"], second["machine_read_rounds"])
            self.assertEqual(self.saved(built)[2], 1)

    def test_readings_left_unfinished_by_a_dead_worker_are_read_again(self):
        with app() as built:
            first = built.analysis()
            with built.store.session() as session:
                session.execute(update(StageRun).where(StageRun.stage_key == "scoreboard_readings").values(
                    status="running", output_artifact_id=None
                ))
            with mock.patch("wayfinder.jobs.STAGE_WAIT_TIMEOUT_SECONDS", 1):
                self.assertEqual(built.analysis()["machine_read_rounds"], first["machine_read_rounds"])

    def test_machine_read_rounds_are_withheld_with_the_rest_of_a_corrected_baseline(self):
        with app() as built:
            batch = built.run()
            with built.store.session() as session:
                game = session.scalar(select(MapGame))
                session.add(GroundTruthCorrection(
                    map_game_id=game.id, target_type="map_game", target_id=game.id,
                    replacement_json={}, reason="test", reviewer="analyst",
                ))
            analysis = built.service().batch(batch["id"])["sources"][0]["result"]["analysis"]
            self.assertTrue(analysis["source_baseline_withheld"])
            self.assertEqual(analysis["machine_read_rounds"], [])

    def test_the_readings_stage_is_shown_with_the_other_stages(self):
        with app() as built:
            source = built.run()["sources"][0]
            self.assertIn({"key": "scoreboard_readings", "status": "completed", "error": None}, source["stages"])
            self.assertEqual(source["progress"], 100)


class UnreadableScoreboardTests(unittest.TestCase):
    def assert_unread(self, built, reason):
        batch = built.run()
        source = batch["sources"][0]
        self.assertEqual(source["status"], "completed", source["error"])
        self.assertEqual(source["progress"], 100)
        analysis = source["result"]["analysis"]
        self.assertIn(reason, analysis["unknowns"])
        self.assertEqual(analysis["machine_read_rounds"], [])
        self.assertEqual((analysis["rounds"], analysis["observations"]), ([], []))
        # Nobody may take this for a success: the batch, the list and the report say so, with the reason.
        self.assertEqual((batch["status"], source["stopped"]), ("completed", None))
        self.assertIn("no rounds or kills were ", source["no_rounds"].casefold())
        self.assertIn(source["no_rounds"], analysis["unknowns"])
        listed, = built.service().recent_batches(1)["items"]
        self.assertEqual((listed["recordings"]["no_rounds"], listed["notes"]), (1, [source["no_rounds"]]))
        report = built.dossier()
        self.assertTrue(report["partial"])
        self.assertEqual((report["machine_read_rounds"]["rounds"], report["round_explorer"]["rounds"]), ([], []))
        self.assertTrue(any(source["no_rounds"] in text for text in (*report["unknowns"], *report["machine_read_rounds"]["unknowns"])))
        # The reason covers the kills too, so the map gets no second one.
        self.assertFalse([text for text in analysis["unknowns"] if "no kills were read" in text])

    def test_unknown_layout(self):
        with app() as built:
            layout_file(built.layouts, "0" * 64)
            self.assert_unread(built, UNKNOWN_LAYOUT)

    def test_layout_without_scoreboard_cells(self):
        with app() as built:
            layout_file(built.layouts, built.digest, cells=False)
            self.assert_unread(built, (
                "The app does not know where the scoreboard is in this recording's screen layout, "
                "so no rounds or kills were read."
            ))

    def test_no_round_number_in_any_frame(self):
        with app() as built:
            built.recognize = recognize(KILL_ROWS, board=lambda _second: None)
            self.assert_unread(built, NO_ROUND_NUMBER)

    def test_computer_without_text_recognition(self):
        with app() as built, mock.patch(
            "wayfinder.extraction.scoreboard._apple_vision_ocr", return_value=None
        ):
            self.assert_unread(built, (
                "No rounds or kills were read: this computer has no text recognition that can read a scoreboard."
            ))

    def test_text_recognition_that_does_not_start(self):
        with app() as built, mock.patch(
            "wayfinder.extraction.scoreboard.prove_text_recognition",
            side_effect=TextRecognitionUnavailable("Text recognition is not working on this computer."),
        ):
            self.assert_unread(built, "No rounds or kills were read: Text recognition is not working on this computer.")

    def test_a_second_look_at_a_score_that_failed_is_counted_and_read_again(self):
        with app() as built:
            whole = recognize(KILL_ROWS)

            def read(pixels, roster):
                # The score's line alone is a part of the scoreboard sheet. Its first reading has lost the score.
                if pixels.shape[1] == _SHEET[1] and pixels.shape[0] < _SHEET[0]:
                    raise _UnreadableOCR("request failed")
                boxes = whole(pixels, roster)
                lost = pixels.shape[:2] == _SHEET and any(box.text == "1:36" for box in boxes)
                return tuple(box for box in boxes if not (lost and box.text.startswith("SCORE")))

            built.recognize = read
            batch = built.run()
            analysis = batch["sources"][0]["result"]["analysis"]
            said, = [text for text in analysis["unknowns"] if text.startswith("Text recognition failed")]
            self.assertRegex(said, r"failed in 2 frames of the scoreboard from 0:00:\d\d to 0:00:\d\d, so .* Run the analysis again")
            built.recognize = whole
            self.assertFalse([text for text in built.analysis()["unknowns"] if text.startswith("Text recognition failed")])

    def test_some_frames_that_text_recognition_failed_on(self):
        with app() as built:
            built.recognize = recognize(KILL_ROWS, failed=((9, 12),))
            analysis = built.analysis()
            self.assertEqual(len(analysis["machine_read_rounds"]), 2)
            said = [text for text in analysis["unknowns"] if text.startswith("Text recognition failed")]
            self.assertEqual(said, [
                "Text recognition failed in 3 frames of the scoreboard from 0:00:09 to 0:00:11, "
                "so rounds or kills there may be missing. Run the analysis again to read them."
            ])

    def test_two_maps_that_cannot_be_told_apart(self):
        def two_maps(second):
            return (12, (5, 6), 80 - int(second)) if second < 17 else (3, (1, 1), 97 - int(second)) if second >= 18 else None

        # The generated recording is too short for two maps of the usual length.
        with app() as built, mock.patch("wayfinder.scoreboard_maps.MAP_SECONDS", 5):
            built.recognize = recognize(KILL_ROWS, board=two_maps)
            self.assert_unread(built, (
                "Ascent: This recording shows 2 maps: 0:00:00 to 0:00:16, 0:00:18 to 0:00:35. The app cannot tell which of "
                "them is the one to read, so no rounds or kills were read. Cut the recording so that it holds only that map, "
                "and analyze it again."
            ))

    def test_a_readable_scoreboard_of_an_unknown_match(self):
        with app() as built:
            built.match_known = False
            self.assert_unread(built, (
                "The scoreboard was read, but the app does not know which match this recording shows, "
                "so no rounds or kills were saved."
            ))

    def test_a_readable_scoreboard_of_a_match_between_other_teams(self):
        with app() as built:
            analysis = built.run(team="NRG")["sources"][0]["result"]["analysis"]
            self.assertEqual(analysis["machine_read_rounds"], [])
            said = [text for text in analysis["unknowns"] if text.startswith("The scoreboard was read from ")]
            self.assertEqual(len(said), 1, analysis["unknowns"])
            self.assertIn("NRG does not play in the match shown there, so no rounds or kills were saved", said[0])

    def test_an_unknown_match_does_not_erase_the_rounds_of_an_earlier_run(self):
        with app() as built:
            built.analysis()
            before = built.dossier()
            built.match_known = False
            source = built.run()["sources"][0]
            self.assertEqual(source["status"], "failed")
            self.assertIn("this map was not found this time.", source["error"])
            self.assertEqual(built.dossier(), before)

    def test_a_recording_that_starts_late_names_the_rounds_before_it_once(self):
        def from_round_four(second):
            shown = board_at(second)
            return shown and (shown[0] + 3, (shown[1][0] + 2, shown[1][1] + 1), shown[2])

        # Movistar KOI is on the left of the scoreboard, where the first score is 2 to 1.
        for team, first, last in (("Fnatic", "FNATIC 1, Movistar KOI 2", "FNATIC 2, Movistar KOI 3"),
                                  ("Movistar KOI", "Movistar KOI 2, FNATIC 1", "Movistar KOI 3, FNATIC 2")):
            with self.subTest(team=team), app() as built:
                built.recognize = recognize(KILL_ROWS, board=from_round_four)
                window = built.run(team=team)["meta_window_id"]
                part = built.service().dossier(target_team=team, meta_window_id=window)["machine_read_rounds"]
                self.assertEqual([row["round_number"] for row in part["rounds"]], [4, 5])
                self.assertEqual([len(row["kills"]) for row in part["rounds"]], [1, 1])
                said = [text for text in part["unknowns"] if "Rounds 1 to 3" in text]
                self.assertEqual(said, [f"Ascent: The first score read is {first}, at 0:00:02. Rounds 1 to 3 were played before that, "
                                        "but not shown in this recording, or could not be read."])
                self.assertTrue(any(f"The last score read is {last}, at " in text for text in part["unknowns"]), part["unknowns"])

    def test_unknown_players(self):
        with app() as built, mock.patch("wayfinder.extraction.vision.roster", return_value=((), None)), mock.patch(
            "backend.workflow.roster", return_value=((), None)
        ):
            analysis = built.analysis()
            self.assertEqual([row["observations"] for row in analysis["machine_read_rounds"]], [[], []])
            self.assertIn(
                "Ascent: no kills were read, because the ten players of this map are not known. If no GRID key is saved, save "
                "one so that the app can look up the official match, then run it again.", analysis["unknowns"]
            )

    def test_an_earlier_result_keeps_serving_when_the_scoreboard_cannot_be_read_again(self):
        with app() as built:
            first = built.analysis()
            before = built.dossier()
            layout_file(built.layouts, "0" * 64)
            source = built.run()["sources"][0]
            self.assertEqual(source["status"], "failed")
            self.assertIn(UNKNOWN_LAYOUT, source["error"])
            self.assertIn("The rounds from the earlier run were kept.", source["error"])
            self.assertEqual(built.dossier(), before)
            self.assertEqual(len(first["machine_read_rounds"]), 2)


if __name__ == "__main__":
    unittest.main()
