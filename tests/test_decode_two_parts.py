"""A long recording is decoded in parts, two at a time, and arrives as if it had been decoded in one pass."""
import functools
import hashlib
import itertools
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from tests.generated import hold_hardware_decoder
from wayfinder.extraction import decode
from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.decode import DecodePlan, videotoolbox_available, visit_selective

SECONDS = 100


@functools.cache
def recording():
    """One long recording for each test process. Its folder is removed when the process ends."""

    directory = tempfile.TemporaryDirectory()
    source = Path(directory.name) / "long.mp4"
    subprocess.run(
        ("ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size=320x180:rate=30000/1001:duration={SECONDS}",
         "-c:v", "libx264", "-preset", "ultrafast", "-g", "150", "-pix_fmt", "yuv420p",
         # Whole milliseconds in a finer clock, as in real recordings: many frames start just before index / rate.
         "-vf", "settb=1/16000,setpts=round(N*1001/30)*16", "-fps_mode", "passthrough", "-enc_time_base", "1/16000",
         "-video_track_timescale", "16000", str(source)), check=True,
    )
    return directory, source


@unittest.skipUnless(videotoolbox_available() and shutil.which("ffmpeg"), "needs macOS FFmpeg with VideoToolbox")
class TwoPartDecodeTests(unittest.TestCase):
    def setUp(self):
        _directory, self.source = recording()
        hold_hardware_decoder(self)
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

    def check_same_as_in_one_pass(self, step_ms, start_ms):
        parts = self.seen(step_ms, start_ms)
        started = len(self.processes)
        with mock.patch.object(decode, "_PART_MS", 10**9):
            whole = self.seen(step_ms, start_ms)
        self.assertGreater(started, 1)
        self.assertEqual(len(whole), len(range(start_ms, (SECONDS - 1) * 1_000, step_ms)))
        self.assertEqual(parts, whole)

    # Frames are the same and in order as in one pass. These take longest, so each is a test that any process can run.
    def test_every_700_ms(self):
        self.check_same_as_in_one_pass(700, 0)

    def test_every_400_ms(self):
        self.check_same_as_in_one_pass(400, 0)

    def test_every_700_ms_from_34_ms(self):
        self.check_same_as_in_one_pass(700, 34)

    def test_every_700_ms_from_67_ms(self):
        self.check_same_as_in_one_pass(700, 67)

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

    def outcome(self):
        """What the caller of a decode gets. A caller that is still waiting after 20 s counts as waiting forever."""
        result = ["still waiting"]

        def call():
            try:
                self.visit(1_000, lambda _frame: None)
                result[0] = "finished"
            except Exception as error:
                result[0] = error

        caller = threading.Thread(target=call, daemon=True)
        caller.start()
        caller.join(20)
        return result[0]

    def test_an_unexpected_error_on_a_decoder_thread_reaches_the_caller(self):
        for failing_read in (0, 5, 60):
            with self.subTest(failing_read=failing_read):
                self.processes.clear()
                threads, reads, real = threading.active_count(), itertools.count(), decode._read_exact

                def read(stream, size):
                    if next(reads) == failing_read:
                        raise MemoryError("no room for a frame")
                    return real(stream, size)

                with mock.patch.object(decode, "_read_exact", read):
                    self.assertIsInstance(self.outcome(), MemoryError)
                self.assertNotIn(None, [process.poll() for process in self.processes])
                self.assertEqual(threading.active_count(), threads)

    def test_a_decoder_whose_thread_cannot_start_leaves_no_process(self):
        with mock.patch.object(decode.threading, "Thread", side_effect=RuntimeError("can't start new thread")):
            with self.assertRaisesRegex(RuntimeError, "can't start new thread"):
                self.visit(1_000, lambda _frame: None)
        self.assertEqual(len(self.processes), 1)
        self.assertIsNotNone(self.processes[0].poll())


if __name__ == "__main__":
    unittest.main()
