"""A long recording is decoded in parts, two at a time, and arrives as if it had been decoded in one pass."""
import hashlib
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from wayfinder.extraction import decode
from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.decode import DecodePlan, videotoolbox_available, visit_selective

SECONDS = 100


@unittest.skipUnless(videotoolbox_available() and shutil.which("ffmpeg"), "needs macOS FFmpeg with VideoToolbox")
class TwoPartDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.source = Path(directory.name) / "long.mp4"
        subprocess.run(
            ("ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size=320x180:rate=30000/1001:duration={SECONDS}",
             "-c:v", "libx264", "-preset", "ultrafast", "-g", "150", "-pix_fmt", "yuv420p",
             # Whole milliseconds in a finer clock, as in real recordings: many frames start just before index / rate.
             "-vf", "settb=1/16000,setpts=round(N*1001/30)*16", "-fps_mode", "passthrough", "-enc_time_base", "1/16000",
             "-video_track_timescale", "16000", str(cls.source)), check=True,
        )

    def setUp(self):
        self.processes, real = [], subprocess.Popen

        def start(command, *args, **options):
            process = real(command, *args, **options)
            if "rawvideo" in command:  # Leaves out the probes.
                self.processes.append(process)
            return process

        patch = mock.patch.object(decode.subprocess, "Popen", start)
        patch.start()
        self.addCleanup(patch.stop)

    def visit(self, step_ms, visitor, start_ms=0):
        return visit_selective(self.source, DecodePlan.requested(timestamps_ms=range(start_ms, (SECONDS - 1) * 1_000, step_ms)),
                               visitor, backend="videotoolbox")

    def seen(self, step_ms, start_ms=0):
        frames = []
        self.visit(step_ms, lambda frame: frames.append(
            (frame.frame_index, frame.timestamp_ms, hashlib.sha256(frame.pixels).hexdigest())), start_ms)
        return frames

    def test_frames_are_the_same_and_in_order_as_in_one_pass(self):
        for step_ms, start_ms in ((700, 0), (400, 0), (700, 34), (700, 67)):
            with self.subTest(step_ms=step_ms, start_ms=start_ms):
                parts = self.seen(step_ms, start_ms)
                started = len(self.processes)
                with mock.patch.object(decode, "_PART_MS", 10**9):
                    whole = self.seen(step_ms, start_ms)
                self.assertGreater(started, 1)
                self.assertEqual(len(whole), len(range(start_ms, (SECONDS - 1) * 1_000, step_ms)))
                self.assertEqual(parts, whole)
                self.processes.clear()

    def test_the_next_part_decodes_while_a_frame_is_being_read(self):
        running = []
        self.visit(1_000, lambda _frame: running.append(len(self.processes)))
        self.assertEqual(running[0], 2)
        self.assertGreater(len(self.processes), 2)

    def test_a_failing_visitor_stops_every_decoder(self):
        threads = threading.active_count()

        def fail(_frame):
            raise ContractError("visitor failed")

        with self.assertRaisesRegex(ContractError, "visitor failed"):
            self.visit(200, fail)
        self.assertEqual([process.poll() is None for process in self.processes], [False] * len(self.processes))
        self.assertEqual(threading.active_count(), threads)


if __name__ == "__main__":
    unittest.main()
