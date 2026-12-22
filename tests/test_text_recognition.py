"""A computer that cannot read text must never look like a round without kills."""
import unittest
from unittest import mock

import pytesseract

from tests.killfeed_video import analyzed, players, text_reader
from wayfinder.extraction import killfeed
from wayfinder.extraction.killfeed import (
    OCRBox,
    TEXT_CHECK_WORD,
    TextRecognitionUnavailable,
    _UnreadableOCR,
    prove_text_recognition,
)


READ = (OCRBox(TEXT_CHECK_WORD, 1.0, 0.1, 0.1, 0.8, 0.8),)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def prove(answers, *, timeout_s=60.0):
    """Run the check against scripted answers; the last one repeats. Return (calls, seconds)."""

    clock, answers, calls = Clock(), list(answers), []

    def recognize(_pixels, _roster):
        calls.append(clock.now)
        answer = answers[min(len(calls), len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    with mock.patch.object(killfeed, "_apple_vision_ocr", recognize):
        prove_text_recognition(timeout_s=timeout_s, clock=clock, sleep=clock.sleep)
    return len(calls), clock.now


class TextRecognitionCheckTests(unittest.TestCase):
    def test_a_model_that_loads_late_is_waited_for(self):
        calls, waited = prove([_UnreadableOCR("loading"), (), READ])
        self.assertEqual(calls, 3)
        self.assertGreater(waited, 0)

    def test_a_working_computer_is_not_delayed(self):
        self.assertEqual(prove([READ]), (1, 0.0))

    def test_a_computer_without_a_text_reader_fails_at_once_and_says_what_to_install(self):
        missing_command = pytesseract.TesseractNotFoundError()
        for name, patch in {
            "no tesseract command": mock.patch("pytesseract.image_to_data", side_effect=missing_command),
            "no pytesseract package": mock.patch.dict("sys.modules", {"pytesseract": None}),
        }.items():
            clock = Clock()
            with (
                self.subTest(name=name), patch,
                mock.patch.object(killfeed, "_apple_vision_modules", return_value=None),
                self.assertRaises(TextRecognitionUnavailable) as raised,
            ):
                prove_text_recognition(timeout_s=60.0, clock=clock, sleep=clock.sleep)
            self.assertEqual(clock.now, 0.0)
            for part in ("install Tesseract", "backend/requirements.txt", "Nothing was analyzed"):
                self.assertIn(part, str(raised.exception))
            self.assertNotIn("reopen", str(raised.exception))

    def test_a_busy_tesseract_is_tried_again(self):
        clock = Clock()
        read = {"text": (TEXT_CHECK_WORD,), "conf": (99,)}
        with (
            mock.patch.object(killfeed, "_apple_vision_modules", return_value=None),
            mock.patch("pytesseract.image_to_data", side_effect=(RuntimeError("Tesseract process timeout"), read)),
        ):
            prove_text_recognition(timeout_s=60.0, clock=clock, sleep=clock.sleep)
        self.assertGreater(clock.now, 0.0)

    def test_a_model_that_never_loads_stops_within_the_time_limit(self):
        for answer in (_UnreadableOCR("no model"), (), (OCRBox("KITTEN", 1.0, 0, 0, 1, 1),)):
            with self.subTest(answer=answer):
                clock = Clock()
                with (
                    mock.patch.object(
                        killfeed, "_apple_vision_ocr",
                        mock.Mock(**({"side_effect": answer} if isinstance(answer, Exception) else {"return_value": answer})),
                    ),
                    self.assertRaises(TextRecognitionUnavailable),
                ):
                    prove_text_recognition(timeout_s=60.0, clock=clock, sleep=clock.sleep)
                self.assertLessEqual(clock.now, 60.0)


class TextRecognitionWorkflowTests(unittest.TestCase):
    def test_a_video_is_refused_when_text_is_never_readable(self):
        def never(_pixels, _roster):
            raise _UnreadableOCR("no model")

        def no_waiting(_root, _source):
            mock.patch.object(killfeed, "TEXT_CHECK_RETRY_S", 1_000.0).start()

        with analyzed(rows=((4, 8),), recognize=never, patches=(no_waiting,)) as (_service, batch, dossier):
            source = batch["sources"][0]
            self.assertNotEqual(batch["status"], "completed")
            self.assertIn("Text recognition is not working on this computer", source["error"])
            self.assertIsNone(source["result"])
            self.assertEqual(dossier["round_explorer"]["rounds"], [])

    def test_a_model_that_loads_late_still_yields_every_kill(self):
        target, opponent = players()
        working, checks = text_reader(((target[0], opponent[0]),)), []

        def late(pixels, roster):
            if not roster:
                checks.append(1)
                if len(checks) < 3:
                    raise _UnreadableOCR("loading")
            return working(pixels, roster)

        def no_waiting(_root, _source):
            mock.patch.object(killfeed.time, "sleep").start()

        with analyzed(rows=((4, 8),), recognize=late, patches=(no_waiting,)) as (_service, batch, _dossier):
            analysis = batch["sources"][0]["result"]["analysis"]
            self.assertEqual(len(checks), 3)
            self.assertEqual(
                [row["value"] for row in analysis["observations"] if row["kind"] == "combat"],
                [f"{target[0]}->{opponent[0]}"],
            )
            self.assertEqual(analysis["unknowns"], [])

    def test_frames_that_could_not_be_read_are_named_in_the_coach_report(self):
        with analyzed(rows=((4, 8), (20, 24)), failed=((9, 10),)) as (_service, batch, dossier):
            source = batch["sources"][0]
            self.assertIsNone(source.get("error"))
            for unknowns in (source["result"]["analysis"]["unknowns"], dossier["unknowns"]):
                notices = [row for row in unknowns if "text recognition failed" in row]
                self.assertEqual(len(notices), 1, unknowns)
                self.assertIn("Ascent round 1", notices[0])
                self.assertIn("0:00:09", notices[0])
                self.assertIn("kills there may be missing", notices[0])
            kills = [row for row in source["result"]["analysis"]["observations"] if row["kind"] == "combat"]
            self.assertEqual(len(kills), 2)
