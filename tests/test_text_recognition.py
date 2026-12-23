"""A computer that cannot read text must never look like a round without kills."""
import ctypes
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import cv2
import numpy as np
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


def image_buffers():
    """How many image buffers of macOS this process holds: its memory regions with the tag of IOSurface."""

    system = ctypes.CDLL(None)
    system.mach_task_self.restype = ctypes.c_uint
    # The numbers of vm_region_submap_info_64. The sixth is the tag, the thirteenth says that more regions are inside.
    address, size, depth, region = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint(), (ctypes.c_uint * 19)()
    found = 0
    while not system.mach_vm_region_recurse(
        system.mach_task_self(), ctypes.byref(address), ctypes.byref(size), ctypes.byref(depth), region,
        ctypes.byref(ctypes.c_uint(len(region)))
    ):
        if region[12]:
            depth.value += 1
        else:
            found += region[5] == 88
            address.value += size.value
    return found


class HeldBufferTests(unittest.TestCase):
    """macOS gives a process 16384 image buffers. When they are used up, every later request fails."""

    def setUp(self):
        if killfeed._apple_vision_modules() is None:
            self.skipTest("macOS text recognition is unavailable")

    def test_the_count_sees_buffers(self):
        import Quartz

        before = image_buffers()
        held = [Quartz.CVPixelBufferCreate(None, 64, 64, Quartz.kCVPixelFormatType_32BGRA,
                                           {Quartz.kCVPixelBufferIOSurfacePropertiesKey: {}}, None)[1] for _ in range(200)]
        # macOS can let go of a few older ones meanwhile.
        self.assertGreater(image_buffers() - before, len(held) // 2)

    def test_hundreds_of_requests_on_a_worker_thread_hold_no_more_buffers(self):
        picture = np.zeros((90, 420, 3), dtype=np.uint8)
        cv2.putText(picture, TEXT_CHECK_WORD, (24, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4, cv2.LINE_AA)

        def held_after(requests):
            for _ in range(requests):
                self.assertTrue(killfeed._apple_vision_ocr(picture, ()))
            return image_buffers()

        with ThreadPoolExecutor(1) as worker:
            worker.submit(prove_text_recognition).result()
            held = [worker.submit(held_after, requests).result() for requests in (20, 80, 80, 80)]
        # macOS keeps a few for itself. Without emptying the pool, each request adds one.
        self.assertLess(held[-1] - held[0], 30, f"buffers held after 20, 100, 180 and 260 requests: {held}")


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
