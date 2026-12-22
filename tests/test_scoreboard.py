"""The scoreboard reader on generated frames with stubbed text recognition."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from wayfinder.extraction.contract import Frame
from wayfinder.extraction.killfeed import OCRBox, _UnreadableOCR
from wayfinder.extraction.layouts import load_layout_registry
from wayfinder.extraction.scoreboard import ScoreboardReader, ScoreboardUnavailable, TEXT_FAILED, supports_scoreboard


LAYOUTS = load_layout_registry(Path(__file__).parents[1] / "data" / "vision" / "layouts.json").layouts
LAYOUT = next(row for row in LAYOUTS if supports_scoreboard(row))
ROWS = {"team": 0.18, "round": 0.51, "score": 0.86}


def box(text, x, row):
    return OCRBox(text, 0.9, x, ROWS[row] - 0.05, 0.1, 0.1)


def read(*boxes, left=(40, 40, 200), right=(60, 180, 60)):
    pixels = np.zeros((1080, 1920, 3), np.uint8)
    pixels[:, :960], pixels[:, 960:] = left, right
    frame = Frame("x", 5_000, 1, 1920, 1080, pixels)
    return ScoreboardReader(LAYOUT, ocr=lambda _pixels: boxes).read(frame)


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
            ("SCORE", "13"): None,
            ("SCORE 3 TO",): None,
        }.items():
            with self.subTest(texts=texts):
                boxes = [box(text, 0.02 + index * 0.3, "score") for index, text in enumerate(texts)]
                self.assertEqual(expected, read(box("ROUND 7", 0.09, "round"), *boxes).score)

    def test_a_board_without_its_round_label_is_not_live(self):
        self.assertIs(False, read(*TEAMS, box("1:20", 0.56, "round"), box("SCORE 3 TO 3", 0.02, "score")).overlay_present)

    def test_a_lost_round_digit_keeps_the_board_on_screen(self):
        for text in ("ROUND", "ROUND h", "ROUND 1B"):
            with self.subTest(text=text):
                row = read(*TEAMS, box(text, 0.09, "round"), box("SCORE 3 TO 3", 0.02, "score"))
                self.assertEqual((True, None, (3, 3)), (row.overlay_present, row.round_number, row.score))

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
