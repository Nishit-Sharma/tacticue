"""The app recognises a scoreboard type from the picture, or refuses the recording."""
from __future__ import annotations

import random
import unittest
from dataclasses import replace
from unittest import mock

import cv2
import numpy as np
from sqlalchemy import select

from tests.killfeed_video import players
from tests.recognized_video import CHAMPIONS, CHINA_2025, CHINA_2026, CHINESE, LEAGUE, TYPES, Reader, draw, unlisted_app
from tests.scoreboard_video import app, board_at
from tests.test_scoreboard_workflow import UNKNOWN_LAYOUT
from wayfinder.domain import Artifact, MapGame, StageRun
from wayfinder.extraction.contract import Frame
from wayfinder.extraction.hud import HUDSignal
from wayfinder.extraction.killfeed import NO_CHINESE, TextRecognitionUnavailable, killfeed_pixels
from wayfinder.extraction.killfeed_onset import killfeed_picture
from wayfinder.extraction.layout_recognition import (
    LAYOUT_RULE_VERSION, SCOREBOARD_TYPES, count_pictures, decide, recognize_layout, scoreboard_in_place,
)
from wayfinder.extraction.layouts import load_layout_registry
from wayfinder.extraction.vision import UnnamedRows


ROWS = ((8, 12), (25, 29))
LAYOUTS = {row.layout_id: row for row in load_layout_registry(SCOREBOARD_TYPES).layouts}


def recorded(built):
    """Every saved layout decision, oldest first."""

    with built.store.session() as session:
        runs = list(session.scalars(
            select(StageRun).where(StageRun.stage_key == "scoreboard_layout", StageRun.status == "completed").order_by(StageRun.id)
        ))
        return [built.service()._artifact_json(row.output_artifact_id, verify=True) for row in runs]


class RecognizedRecordingTests(unittest.TestCase):
    # Two tests, so that they can run at the same time.
    def test_each_type_is_recognized_and_its_rounds_kills_crops_and_clips_are_saved(self):
        self.check_types([name for name in TYPES if TYPES[name] not in CHINESE])

    def test_each_chinese_type_is_recognized_and_its_rounds_kills_crops_and_clips_are_saved(self):
        self.check_types([name for name in TYPES if TYPES[name] in CHINESE])

    def check_types(self, names):
        pairs = list(zip(*players()))
        self.assertTrue(names)
        for name in names:
            with self.subTest(name=name), unlisted_app(rows=ROWS, regions=TYPES[name]) as built:
                analysis = built.analysis()
                rounds = analysis["machine_read_rounds"]
                self.assertEqual([row["number"] for row in rounds], [1, 2], analysis["unknowns"])
                self.assertEqual([row["score_after"] for row in rounds], [[0, 1], [1, 1]])
                for row, pair, (start, _end) in zip(rounds, pairs, ROWS):
                    kill, = row["observations"]
                    self.assertEqual(kill["value"], "->".join(pair))
                    self.assertAlmostEqual(kill["timestamp_ms"], start * 1_000, delta=300)
                    kinds = {built.service().evidence_artifact(value)[1] for value in kill["evidence_ids"]}
                    self.assertIn("video/mp4", kinds)
                saved, = recorded(built)
                self.assertEqual([row["layout_id"] for row in saved["layouts"]], [name])
                self.assertEqual(saved["layouts"][0]["source_sha256"], [built.digest])
                self.assertEqual(saved["recognition"]["rule"], "layout-recognition@1.2")
                counts = saved["recognition"]["counts"]
                self.assertGreaterEqual(counts[name]["counted"], 25)
                self.assertEqual({row["counted"] for key, row in counts.items() if key != name}, {0})
                self.assertEqual(bool(built.reader.in_chinese), TYPES[name] in CHINESE)

    def test_chinese_overtime_rounds_and_their_kills_are_read(self):
        """Its label goes on counting, where the other broadcasts say OVERTIME."""

        def overtime(second):
            shown = board_at(second)
            return shown and (shown[0] + 24, (shown[1][0] + 12, shown[1][1] + 12), shown[2])

        for name in (CHINA_2025, CHINA_2026):
            with self.subTest(name=name), unlisted_app(rows=ROWS, regions=TYPES[name], board=overtime) as built:
                analysis = built.analysis()
                self.assertEqual([(row["number"], row["score_after"], len(row["observations"])) for row in analysis["machine_read_rounds"]],
                                 [(25, [12, 13], 1), (26, [13, 13], 1)], analysis["unknowns"])

    def test_the_killfeed_is_enlarged_at_720p(self):
        with unlisted_app(rows=ROWS, regions=TYPES[CHAMPIONS]) as built:
            with mock.patch.object(UnnamedRows, "observe", autospec=True, side_effect=UnnamedRows.observe) as counted:
                built.analysis()
            self.assertTrue(built.reader.feeds)
            self.assertGreaterEqual(min(height for height, _width in built.reader.feeds), 1.45 * 0.212 * 720)
            # The notice about unreadable rows looks at the same picture as the reader.
            self.assertEqual({call.args[2].shape[:2] for call in counted.call_args_list}, set(built.reader.feeds))

    def test_a_saved_decision_is_used_again_until_the_rule_changes(self):
        with unlisted_app(rows=ROWS, regions=TYPES[LEAGUE]) as built:
            first = built.analysis()
            with mock.patch("backend.workflow.recognize_layout", side_effect=AssertionError("decided twice")):
                self.assertEqual(built.analysis()["machine_read_rounds"], first["machine_read_rounds"])
            self.assertEqual(len(recorded(built)), 1)
            with mock.patch("backend.workflow.LAYOUT_RULE_VERSION", "layout-recognition@next"):
                built.analysis()
            self.assertEqual(len(recorded(built)), 2)

    def test_a_new_rule_with_the_same_regions_keeps_a_corrected_map_working(self):
        with unlisted_app(rows=ROWS, regions=TYPES[LEAGUE]) as built:
            built.analysis()
            with built.store.session() as session:
                game_id = session.scalar(select(MapGame.id))
            built.service().apply_correction(
                correction_kind="map_revision", map_game_id=game_id, target_id=game_id,
                replacement={"official_map": "Bind"}, reason="seen", author="reviewer",
            )
            before = built.dossier()
            with (
                mock.patch("backend.workflow.LAYOUT_RULE_VERSION", "layout-recognition@next"),
                mock.patch("wayfinder.extraction.layout_recognition.LAYOUT_RULE_VERSION", "layout-recognition@next"),
            ):
                source = built.run()["sources"][0]
            self.assertEqual(source["status"], "completed", source["error"])
            self.assertEqual([row["recognition"]["rule"] for row in recorded(built)], [LAYOUT_RULE_VERSION, "layout-recognition@next"])
            self.assertEqual(built.dossier(), before)

    def test_an_altered_layout_file_stops_the_run(self):
        with unlisted_app(rows=ROWS, regions=TYPES[LEAGUE]) as built:
            built.analysis()
            with built.store.session() as session:
                artifact = session.scalar(select(Artifact).where(Artifact.media_type == "application/vnd.wayfinder.scoreboard-layout+json"))
            path = built.service()._artifact_path(artifact)
            path.write_bytes(path.read_bytes() + b" ")
            source = built.run()["sources"][0]
            self.assertEqual((source["status"], source["error"]), ("failed", "the saved scoreboard layout is unavailable or altered"))

    def test_no_kill_is_read_while_the_scoreboard_is_away(self):
        # The second row shows only between the two rounds, when the scoreboard is not on screen.
        with unlisted_app(rows=((8, 12), (18.3, 20.3)), regions=TYPES[LEAGUE]) as built:
            analysis = built.analysis()
            kills = [row["value"] for round_ in analysis["machine_read_rounds"] for row in round_["observations"]]
            self.assertEqual(kills, ["->".join(next(zip(*players())))])

    def test_a_listed_recording_is_never_judged_by_its_picture(self):
        with app() as built, mock.patch("backend.workflow.recognize_layout", side_effect=AssertionError("judged")):
            self.assertEqual(len(built.analysis()["machine_read_rounds"]), 2)


class RefusedRecordingTests(unittest.TestCase):
    def assert_refused(self, built, reason):
        source = built.run()["sources"][0]
        self.assertEqual(source["status"], "completed", source["error"])
        analysis = source["result"]["analysis"]
        self.assertIn(reason, analysis["unknowns"])
        self.assertEqual((analysis["machine_read_rounds"], analysis["observations"]), ([], []))
        self.assertEqual(built.reader.feeds, [], "the killfeed was read")
        self.assertFalse([text for text in analysis["unknowns"] if "no kills were read" in text])

    def test_a_moved_scoreboard_is_refused_and_the_report_says_so(self):
        for shift in ((0, 7), (0, -7), (14, 0)):
            with self.subTest(shift=shift), unlisted_app(rows=ROWS, regions=TYPES[LEAGUE], shift=shift) as built:
                self.assert_refused(built, UNKNOWN_LAYOUT)
                self.assertIn(UNKNOWN_LAYOUT, built.dossier()["machine_read_rounds"]["unknowns"])
                self.assertEqual([row["layouts"] for row in recorded(built)], [[]])

    def test_a_label_in_another_language_than_the_scoreboards_is_refused(self):
        for name, regions in TYPES.items():
            with self.subTest(name=name), unlisted_app(rows=ROWS, regions=regions, chinese=regions not in CHINESE) as built:
                self.assert_refused(built, UNKNOWN_LAYOUT)

    def test_a_known_scoreboard_with_too_little_play_is_refused_with_that_reason(self):
        for name in TYPES:
            with self.subTest(name=name), unlisted_app(
                rows=ROWS, regions=TYPES[name], board=lambda s: board_at(s) if 8 <= s < 16 else None
            ) as built:
                self.assert_refused(built, (
                    "Only 8 of the 36 pictures the app looked at clearly show a scoreboard it knows. That is too little play "
                    "to be certain, so no rounds or kills were read. Use a recording of the full map, in the original full "
                    "picture without a stream overlay, then run it again."
                ))

    def test_a_picture_of_another_size_is_refused_with_its_size(self):
        with unlisted_app(regions=TYPES[LEAGUE], size=(640, 360)) as built:
            self.assert_refused(built, (
                "This recording's picture is 640 by 360, so no rounds or kills were read. The app reads scoreboards at "
                "1920 by 1080 and 1280 by 720. Get the recording at one of these sizes, then run it again."
            ))

    def test_a_refusal_because_text_recognition_failed_is_not_kept(self):
        with unlisted_app(rows=ROWS, regions=TYPES[LEAGUE], failed=((0, 99),)) as built:
            source = built.run()["sources"][0]
            said = " ".join(source["result"]["analysis"]["unknowns"])
            self.assertIn("so no rounds or kills were read. Run the analysis again.", said)
            self.assertNotIn("no kills were read", said)
            self.assertEqual(recorded(built), [])
            built.reader.failed = ()
            self.assertEqual(len(built.analysis()["machine_read_rounds"]), 2)

    def test_a_mac_without_chinese_says_so_and_the_refusal_is_not_kept(self):
        with unlisted_app(rows=ROWS, regions=TYPES[CHINA_2025]) as built:
            able = built.reader

            def unable(pixels, roster, language="en-US"):
                if language != "en-US":
                    raise TextRecognitionUnavailable(NO_CHINESE)
                return able(pixels, roster)

            unable.feeds = able.feeds
            built.reader = unable
            self.assert_refused(built, f"No rounds or kills were read: {NO_CHINESE}")
            self.assertEqual(recorded(built), [])
            built.reader = able
            self.assertEqual(len(built.analysis()["machine_read_rounds"]), 2)


def broadcast(rng, *, rounds, step_ms=1_000, gap=0):
    """Readings of a live scoreboard. Each round keeps its score, then shows the new one for a moment."""

    readings, score, at = [], [0, 0], 0
    for number in range(1, rounds + 1):
        length = rng.randrange(30, 90)
        for second in range(0, length, max(1, step_ms // 1_000)):
            readings.append(HUDSignal(
                at + second * 1_000, True, left_score=score[0], right_score=score[1],
                timer_seconds=100 - second, round_number=number, left_team_name="FNC", right_team_name="MKOI",
                left_team_color="green", right_team_color="red", confidence=0.85,
            ))
        at += (length + gap) * 1_000
        score[rng.randrange(2)] += 1
    return readings


class RuleTests(unittest.TestCase):
    def judge(self, readings, pictures=None, other=()):
        counts = {"one": count_pictures(readings, 1_000), "two": count_pictures(other, 1_000)}
        return decide(counts, pictures or len(readings))

    def test_generated_broadcasts(self):
        for seed in range(200):
            rng = random.Random(seed)
            play = broadcast(rng, rounds=rng.randrange(3, 13))
            with self.subTest(seed=seed):
                self.assertEqual(self.judge(play), "one")
                # Every reading breaks one rule of the game.
                wrong = {
                    "score": [replace(row, left_score=row.left_score + rng.randrange(2, 9)) for row in play],
                    "colors": [replace(row, right_team_color="green") for row in play],
                    "clock": [replace(row, timer_seconds=rng.randrange(100)) for row in play[:: 40]] + play[:1],
                    "names": [replace(row, left_team_name=None) for row in play],
                    "teams": [replace(row, left_team_name="".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=5))) for row in play],
                }
                for name, readings in wrong.items():
                    self.assertIsNone(self.judge(readings), name)

    def test_a_highlight_at_the_desk_is_not_enough(self):
        play = broadcast(random.Random(1), rounds=14)
        shown = [row for row in play if row.round_number in {1, 9, 12}][:60]
        self.assertIsNone(self.judge(shown, pictures=600))

    def test_two_types_that_both_fit_are_refused(self):
        play = broadcast(random.Random(2), rounds=6)
        self.assertIsNone(self.judge(play, other=play[: len(play) // 4]))
        self.assertEqual(self.judge(play, other=play[: len(play) // 10]), "one")

    def test_the_scoreboard_must_sit_in_the_cells_of_its_own_type(self):
        for size in ((1280, 720), (1920, 1080)):
            for name in TYPES:
                for second in (3, 15, 31):
                    frame = Frame("generated", 0, 0, *size, draw(second, regions=TYPES[name], size=size))
                    fits = {
                        key: scoreboard_in_place(frame, replace(layout, width=size[0], height=size[1]))
                        for key, layout in LAYOUTS.items()
                    }
                    self.assertEqual(fits, {key: key == name for key in LAYOUTS}, (size, name, second))

    def test_a_moved_or_resized_picture_does_not_fit_any_type_with_its_label(self):
        """Its scoreboard can still be read, but its killfeed is somewhere else.

        A shrunken Chinese scoreboard has the size of the league's, but not a label that is read as one.
        """

        def shown(name, size, share, down):
            whole = draw(9, regions=TYPES[name], size=size)
            width, height = round(size[0] * share), round(size[1] * share)
            picture = np.full_like(whole, 40)
            left, down = (size[0] - width) // 2, round(down * size[1] / 1080)
            picture[down : down + height, left : left + width] = cv2.resize(
                whole, (width, height), interpolation=cv2.INTER_AREA)[: size[1] - down]
            frame = Frame("generated", 0, 0, *size, picture)
            return [key for key, layout in LAYOUTS.items()
                    if layout.label_language == LAYOUTS[name].label_language
                    and scoreboard_in_place(frame, replace(layout, width=size[0], height=size[1]))]

        for size in ((1280, 720), (1920, 1080)):
            for name in TYPES:
                self.assertEqual(shown(name, size, 1, 0), [name])
                for share, down in ((0.9, 0), (0.9, 4), (1, 10), (1, 12)):
                    self.assertEqual(shown(name, size, share, down), [], (name, size, share, down))

    def recognized(self, regions, *, chinese, size=(1920, 1080), share=1):
        """The type the app decides on, and how often it read anything in Chinese. The picture is shrunk to `share`."""

        reader = Reader(regions=regions, size=size, chinese=chinese)

        def visit(_source, times, look, _sha256):
            for time in times:
                picture = draw(time / 1_000, regions=regions, size=size)
                if share != 1:
                    width, height = round(size[0] * share), round(size[1] * share)
                    small = cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA)
                    picture = np.full_like(picture, 40)
                    left = (size[0] - width) // 2
                    picture[:height, left : left + width] = small
                    # The blocks in the round cell are smaller too, so the reader is told what the picture shows.
                    reader._shown = lambda *_line, second=time / 1_000: board_at(second)
                look(Frame("generated", time, 0, *size, picture))

        with mock.patch("wayfinder.extraction.layout_recognition._visit", visit):
            found = recognize_layout(
                "generated", source_sha256="0" * 64, end_ms=36_000, ocr=lambda pixels, *language: reader(pixels, (), *language)
            )
        return found.layout_id, reader.in_chinese

    def test_an_english_label_settles_a_scoreboard_whose_size_also_fits_a_chinese_one(self):
        # Score digits 35 lines high are within the tolerance of the league's 32 and of the 36 in China in 2025.
        regions = dict(TYPES[LEAGUE])
        for name in ("scoreboard_left_score", "scoreboard_right_score"):
            x, y, width, height = regions[name]
            regions[name] = [x, y - height * 0.05, width, height * 1.1]
        self.assertEqual(self.recognized(regions, chinese=False), (LEAGUE, 0))
        found, asked = self.recognized(regions, chinese=True)
        self.assertEqual(found, CHINA_2025)
        self.assertGreater(asked, 0)

    def test_a_shrunken_chinese_scoreboard_is_not_taken_for_the_leagues(self):
        # Only the label tells them apart: with an English one the same picture passes.
        self.assertEqual(self.recognized(TYPES[CHINA_2025], chinese=False, share=0.92)[0], LEAGUE)
        self.assertIsNone(self.recognized(TYPES[CHINA_2025], chinese=True, share=0.92)[0])

    def test_a_chinese_label_beside_an_unknown_scoreboard_is_refused(self):
        for name in (CHINA_2025, CHINA_2026):
            known = TYPES[name]
            self.assertEqual(self.recognized(known, chinese=True)[0], name)
            x, y, width, height = known["scoreboard_left_score"]
            left, top, wide, tall = known["scoreboard_round"]
            for change in (
                {"scoreboard_left_score": [x - 0.03, y, width, height]},
                {"scoreboard_left_score": [x, y + 0.012, width, height]},
                {"scoreboard_left_score": [x, y, width, height * 0.8]},
                {"scoreboard_round": [left, top + 0.01, wide, tall]},
            ):
                with self.subTest(name=name, change=change):
                    self.assertIsNone(self.recognized(known | change, chinese=True)[0])

    def test_both_looks_at_the_killfeed_use_the_same_size(self):
        frame = Frame("generated", 0, 0, 1280, 720, draw(9, regions=TYPES[LEAGUE], rows=ROWS))
        layout = replace(LAYOUTS[LEAGUE], width=1280, height=720)
        native = killfeed_pixels(frame, layout)
        large = killfeed_pixels(frame, replace(layout, killfeed_scale=1.5))
        self.assertEqual([round(value * 1.5) for value in native.shape[:2]], list(large.shape[:2]))
        self.assertEqual(killfeed_picture(frame, replace(layout, killfeed_scale=1.5)).shape, large.shape)


if __name__ == "__main__":
    unittest.main()
