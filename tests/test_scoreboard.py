"""The scoreboard reader on generated frames with stubbed text recognition."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from wayfinder.extraction.contract import Frame
from wayfinder.extraction.killfeed import OCRBox, _UnreadableOCR
from wayfinder.extraction.layouts import load_layout_registry
from wayfinder.scoreboard_maps import OVERTIME_LABEL
from wayfinder.extraction.scoreboard import ScoreboardReader, ScoreboardUnavailable, TEXT_FAILED, supports_scoreboard


LAYOUTS = load_layout_registry(Path(__file__).parents[1] / "data" / "vision" / "layouts.json").layouts
LAYOUT = next(row for row in LAYOUTS if supports_scoreboard(row))
ROWS = {"team": 0.18, "round": 0.51, "score": 0.86}


def box(text, x, row):
    return OCRBox(text, 0.9, x, ROWS[row] - 0.05, 0.1, 0.1)


def picture(left=(40, 40, 200), right=(60, 180, 60), pixels=None):
    if pixels is None:
        pixels = np.zeros((1080, 1920, 3), np.uint8)
        pixels[:, :960], pixels[:, 960:] = left, right
    return Frame("x", 5_000, 1, 1920, 1080, pixels)


def read(*boxes, **shown):
    return ScoreboardReader(LAYOUT, ocr=lambda _pixels: boxes).read(picture(**shown))


TEAMS = (box("MKOI", 0.06, "team"), box("FNC", 0.57, "team"))


class ScoreboardReaderTest(unittest.TestCase):
    def test_reads_every_value(self):
        row = read(*TEAMS, box("ROUND 18", 0.07, "round"), box("1:37", 0.56, "round"), box("SCORE 7 TO 10", 0.02, "score"))
        self.assertEqual((18, 97, (7, 10)), (row.round_number, row.timer_seconds, row.score))
        self.assertEqual(("MKOI", "FNC", "red", "green"),
                         (row.left_team_name, row.right_team_name, row.left_team_color, row.right_team_color))

    def test_reads_a_score_through_lookalikes_marks_and_split_words(self):
        for texts, expected in {
            ("SCORE", "\u0417 \u0422\u041e 4"): (3, 4),
            ("SCORE", "3", "5"): (3, 5),
            ("SCORE \u2022O TO 1",): (0, 1),
            ("SCORE 13 TO 7",): (13, 7),
            ("SCORE 10TO 5",): (10, 5),
            ("SCORE 10TO12",): (10, 12),
            ("SCORE", "13"): None,
            ("SCORE 3 TO",): None,
        }.items():
            with self.subTest(texts=texts):
                boxes = [box(text, 0.02 + index * 0.3, "score") for index, text in enumerate(texts)]
                self.assertEqual(expected, read(box("ROUND 7", 0.09, "round"), *boxes).score)

    def test_a_board_without_its_round_label_is_not_live(self):
        clock, score = box("1:20", 0.56, "round"), box("SCORE 3 TO 3", 0.02, "score")
        red, gray = (40, 40, 200), (50, 50, 50)
        for left, right in ((red, red), (red, gray), (gray, gray)):
            with self.subTest(left=left, right=right):
                self.assertIs(False, read(*TEAMS, clock, score, left=left, right=right).overlay_present)
        self.assertIs(False, read(*TEAMS, clock, box("SCORE", 0.02, "score")).overlay_present)
        self.assertIs(False, read(*TEAMS, box("REPLAY", 0.07, "round"), score).overlay_present)

    def test_a_lost_label_over_two_scores_on_their_side_colors_is_unread(self):
        row = read(*TEAMS, box("1:20", 0.56, "round"), box("SCORE 3 TO 3", 0.02, "score"))
        self.assertEqual((None, None, None, ()), (row.overlay_present, row.round_number, row.score, row.conflicts))

    def test_misread_letters_are_a_label_only_over_two_scores_on_their_side_colors(self):
        score, gray = box("SCORE 3 TO 8", 0.02, "score"), (50, 50, 50)
        for text, number in {
            "ROUNO 12": 12, "RQUND 9": 9, "ROUNG 10": 10, "ROUNO 1.1": 11, "ROUNO": None, "ROUNDO 13": 13,
            "ADUND 3": 3, "RDUUD 6": 6, "ROONG 19": 19, "ROD9D 3": 3, "ROYUD": None,
        }.items():
            with self.subTest(text=text):
                label = box(text, 0.07, "round")
                row = read(*TEAMS, label, box("0:45", 0.54, "round"), score)
                self.assertEqual(
                    (True, number, 45, (3, 8)), (row.overlay_present, row.round_number, row.timer_seconds, row.score)
                )
                for left, right in (((40, 40, 200), (40, 40, 200)), (gray, gray)):
                    self.assertIs(False, read(*TEAMS, label, score, left=left, right=right).overlay_present)

    def test_other_words_that_look_like_round_are_no_label(self):
        score, gray = box("SCORE 3 TO 8", 0.02, "score"), (50, 50, 50)
        for text in ("ROUNDS", "ROUNDS WON", "ROUNDUP"):
            with self.subTest(text=text):
                self.assertIs(False, read(*TEAMS, box(text, 0.07, "round"), score).overlay_present)
        for text in ("FOUND 3", "POUND 5", "SOUND"):
            with self.subTest(text=text):
                self.assertIs(False, read(*TEAMS, box(text, 0.07, "round"), score, left=gray, right=gray).overlay_present)

    def test_an_overtime_label_marks_the_frame_and_invents_no_number(self):
        for text in ("OVERTIME", "OVESTIME", "DVERTINE"):
            for score, expected in (("SCORE 13 TO 12", (13, 12)), ("SCORE", None)):
                with self.subTest(text=text, score=score):
                    row = read(*TEAMS, box(text, 0.07, "round"), box("0:28", 0.56, "round"), box(score, 0.02, "score"))
                    self.assertEqual((True, None, expected, 28), (row.overlay_present, row.round_number, row.score, row.timer_seconds))
                    self.assertIn(OVERTIME_LABEL, row.evidence)
        for text in ("HALFTIME", "TIMEOUT", "REPLAY"):
            self.assertIs(False, read(*TEAMS, box(text, 0.07, "round"), box("SCORE 6 TO 6", 0.02, "score")).overlay_present)

    def test_a_chinese_label_is_read_through_its_misreadings(self):
        score = box("SCORE 3 TO 8", 0.02, "score")

        def shown(text, *beside, left=(40, 40, 200)):
            asked = []

            def ocr(pixels, language="en-US"):
                asked.append((language, pixels.shape[:2] == (300, 640)))
                return (*TEAMS, box("\u20228 12", 0.07, "round"), *beside) if language == "en-US" else (
                    (OCRBox(text, 0.9, 0.2, 0.3, 0.5, 0.4),) if text else ())

            row = ScoreboardReader(replace(LAYOUT, label_language="zh-Hans"), ocr=ocr).read(picture(left=left))
            return row, asked

        for text, number in {
            "回合12": 12, "回合 7": 7, "四合11": 11, "图合L1": 11, "图合1I": 11, "回合27": 27,
            "图合L": None, "回合1Z": None, "回合": None, "回合1了": None, "回合1/": None, "回合1 2": None,
        }.items():
            with self.subTest(text=text):
                row, asked = shown(text, box("0:45", 0.54, "round"), score)
                self.assertEqual((True, number, 45, (3, 8), "MKOI"), (
                    row.overlay_present, row.round_number, row.timer_seconds, row.score, row.left_team_name))
                self.assertEqual([("en-US", True), ("zh-Hans", False)], asked[:2])
        # Another word is no label, a lost one is unread, and without both side colors nothing is asked in Chinese.
        for text in ("暂停", "ROUND 12", "OVERTIME"):
            self.assertIs(False, shown(text, score)[0].overlay_present)
        self.assertIsNone(shown("", score)[0].overlay_present)
        row, asked = shown("回合12", score, left=(50, 50, 50))
        self.assertIs(False, row.overlay_present)
        self.assertNotIn("zh-Hans", [language for language, _sheet in asked])

    def test_a_score_that_does_not_fit_a_chinese_label_is_read_again_alone(self):
        def shown(first, second, language="zh-Hans", label="回合14"):
            looked = []

            def ocr(pixels, asked="en-US"):
                if asked != "en-US":
                    return (OCRBox(label, 0.9, 0.2, 0.3, 0.5, 0.4),)
                looked.append(pixels.shape[:2])
                return (*TEAMS, box("ROUND 14", 0.09, "round"), box(first, 0.02, "score")) if len(looked) == 1 else (
                    OCRBox(second, 0.9, 0.0, 0.2, 0.9, 0.5),)

            row = ScoreboardReader(replace(LAYOUT, label_language=language), ocr=ocr).read(picture())
            return row.score, len(looked)

        self.assertEqual(((7, 6), 2), shown("SCORE 1 TO 6", "SCORE 7 TO 6"))
        # The second reading counts only when it fits, and a score that fits is not read again.
        self.assertEqual(((1, 6), 2), shown("SCORE 1 TO 6", "SCORE 1 TO 8"))
        for score in ("SCORE 7 TO 6", "SCORE 8 TO 6"):
            self.assertEqual(1, shown(score, "SCORE 1 TO 1")[1])
        self.assertEqual(((1, 6), 1), shown("SCORE 1 TO 6", "SCORE 7 TO 6", label="回合"))
        self.assertEqual(((1, 6), 1), shown("SCORE 1 TO 6", "SCORE 7 TO 6", language="en-US"))

    def test_an_english_label_is_never_read_in_chinese(self):
        asked = []
        ScoreboardReader(LAYOUT, ocr=lambda *given: asked.append(given[1:]) or ()).read(picture())
        self.assertEqual([()] * len(asked), asked)

    def test_a_lost_round_digit_keeps_the_board_on_screen(self):
        for text in ("ROUND", "ROUND h", "ROUND 1B"):
            with self.subTest(text=text):
                row = read(*TEAMS, box(text, 0.09, "round"), box("SCORE 3 TO 3", 0.02, "score"))
                self.assertEqual((True, None, (3, 3)), (row.overlay_present, row.round_number, row.score))

    def test_a_score_lost_beside_the_other_rows_is_read_again_alone(self):
        looked = []

        def ocr(pixels):
            looked.append(pixels.shape[:2])
            whole = len(looked) == 1
            return (box("ROUND 3", 0.09, "round"), box("SCORE", 0.02, "score"), box("TO", 0.5, "score")) if whole else (
                OCRBox("SCORE 2", 0.9, 0.0, 0.2, 0.4, 0.5), OCRBox("TO 0", 0.9, 0.5, 0.2, 0.3, 0.5))

        self.assertEqual((2, 0), ScoreboardReader(LAYOUT, ocr=ocr).read(picture()).score)
        self.assertEqual([(300, 640), (100, 640)], looked)

    def test_wide_white_digits_do_not_hide_the_side_color(self):
        pixels = np.zeros((1080, 1920, 3), np.uint8)
        for name, tint in (("scoreboard_left_score", (45, 40, 70)), ("scoreboard_right_score", (60, 75, 40))):
            x, y, width, height = LAYOUT.region(name).roi.to_pixels(1920, 1080)
            pixels[y : y + height, x : x + width] = tint
            pixels[y + 4 : y + height - 4, x + 2 : x + width - 2] = 250
        row = read(box("ROUND 16", 0.09, "round"), pixels=pixels)
        self.assertEqual(("red", "green"), (row.left_team_color, row.right_team_color))

    def test_reads_team_names_in_both_positions(self):
        """With a record under it a name fills the cell. Without one it is printed lower and the cell cuts it."""

        for lower in (0, 10):
            for size in ((1920, 1080), (1280, 720)):
                with self.subTest(lower=lower, size=size):
                    pixels = np.zeros((1080, 1920, 3), np.uint8)
                    for name in ("scoreboard_left_team", "scoreboard_right_team"):
                        x, y, width, _height = LAYOUT.region(name).roi.to_pixels(1920, 1080)
                        pixels[y + 6 + lower : y + 28 + lower, x + 10 : x + width - 10] = 250
                        if not lower:
                            pixels[y + 38 : y + 52, x + 10 : x + width - 10] = 150
                    seen = []
                    layout = replace(LAYOUT, width=size[0], height=size[1])
                    frame = Frame("x", 0, 0, *size, cv2.resize(pixels, size, interpolation=cv2.INTER_AREA))
                    ScoreboardReader(layout, ocr=lambda sheet: seen.append(sheet) or ()).read(frame)
                    for x in (90, 390):
                        letters = np.flatnonzero(seen[0][14:86, x, 0] > 200)
                        # Both ends of the letters are inside the cell, and the record is not.
                        self.assertGreater(letters[0], 4)
                        self.assertLess(letters[-1], 70)
                        self.assertGreater(len(letters), 40)

    def test_a_team_name_read_with_lookalike_letters_is_the_same_name(self):
        row = read(box("MKOI", 0.06, "team"), box("K\u0421", 0.57, "team"), box("ROUND 7", 0.09, "round"))
        self.assertEqual(("MKOI", "KC"), (row.left_team_name, row.right_team_name))

    def test_gray_cells_have_no_side_color(self):
        row = read(box("ROUND 7", 0.09, "round"), left=(90, 90, 90), right=(90, 90, 90))
        self.assertEqual((None, None), (row.left_team_color, row.right_team_color))

    def test_failed_text_recognition_is_unknown_and_missing_recognition_is_an_error(self):
        frame = Frame("x", 0, 0, 1920, 1080, np.zeros((1080, 1920, 3), np.uint8))

        def fail(_pixels):
            raise _UnreadableOCR("no answer")

        row = ScoreboardReader(LAYOUT, ocr=fail).read(frame)
        self.assertEqual((None, (TEXT_FAILED,)), (row.overlay_present, row.conflicts))
        with self.assertRaises(ScoreboardUnavailable):
            ScoreboardReader(LAYOUT, ocr=lambda _pixels: None).read(frame)


if __name__ == "__main__":
    unittest.main()
