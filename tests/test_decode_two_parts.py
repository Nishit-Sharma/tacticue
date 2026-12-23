"""A long recording is decoded in parts, two at a time, and arrives as if it had been decoded in one pass."""
import functools
import hashlib
import itertools
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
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

    def test_a_decoder_whose_thread_cannot_start_leaves_no_process(self):
        with mock.patch.object(decode.threading, "Thread", side_effect=RuntimeError("can't start new thread")):
            with self.assertRaisesRegex(RuntimeError, "can't start new thread"):
                self.visit(1_000, lambda _frame: None)
        self.assertEqual(len(self.processes), 1)
        self.assertIsNotNone(self.processes[0].poll())


# Stands in for ffmpeg: it runs the steps of a test, where picture() writes one picture.
STAND_IN = """
import os, sys, time
count = int(sys.argv[1])
def picture():
    sys.stdout.buffer.write(bytes(320 * 180 * 3))
    sys.stdout.flush()
"""

# Waits for one picture, with its own limits for silence and for being busy. The decoder gives it once a file exists.
PAUSED_JOB = """
import sys
from wayfinder.extraction import decode
decode._LOOK_EVERY_S, decode._SILENT_S, decode._BUSY_S = 0.1, float(sys.argv[1]), float(sys.argv[2])
steps = "import os, sys, time\\nwhile not os.path.exists(sys.argv[1]): time.sleep(0.02)\\nprint('p', end='')"
decoder = decode._PartDecoder((sys.executable, "-c", steps, sys.argv[3]), 1, 1, 0)
print("waiting", flush=True)
try:
    print(bytes(decoder.frame(0)))
except decode.ContractError as error:
    print(error)
decoder.stop()
sys.stdin.read()
"""


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
class TroubledDecoderTests(unittest.TestCase):
    """What a caller gets from an ffmpeg that is loud, silent, slow or does not end. No hardware decoder is used."""

    def outcome(self, steps, survives_kill=False, silent_s=3.0):
        """The pictures that were given and how the decode ended. After 20 s the caller counts as waiting forever."""
        _directory, source = recording()
        # Runs after the processes are killed: a thread that is still ending would be counted by the next test.
        before = set(threading.enumerate())
        self.addCleanup(lambda: [thread.join(5) for thread in set(threading.enumerate()) - before])
        self.processes, seen, result, real = [], [], ["still waiting"], subprocess.Popen

        def start(command, *args, **options):
            if "rawvideo" not in command:
                return real(command, *args, **options)
            count = command[command.index("-frames:v") + 1]
            process = real((sys.executable, "-c", STAND_IN + steps, count), *args, **options)
            self.processes.append(process)
            self.addCleanup(process.wait)
            self.addCleanup(process.kill)
            if survives_kill:
                patch = mock.patch.object(process, "kill")
                patch.start()
                self.addCleanup(patch.stop)
            return process

        def call():
            try:
                visit_selective(source, DecodePlan.requested(timestamps_ms=range(0, (SECONDS - 1) * 1_000, 1_000)),
                                lambda frame: seen.append(frame.timestamp_ms), backend="videotoolbox")
                result[0] = "finished"
            except Exception as error:
                result[0] = str(error)

        with (mock.patch.object(decode, "_videotoolbox_gate", return_value=(True, None)),
              mock.patch.object(decode.subprocess, "Popen", start),
              mock.patch.multiple(decode, _SILENT_S=silent_s, _LOOK_EVERY_S=0.1, _END_S=0.5)):
            caller = threading.Thread(target=call, daemon=True)
            caller.start()
            caller.join(20)
        return seen, result[0]

    def test_an_unexpected_error_on_a_decoder_thread_reaches_the_caller(self):
        for failing_read in (0, 5, 60):
            with self.subTest(failing_read=failing_read):
                threads, reads, real = threading.active_count(), itertools.count(), decode._read_exact

                def read(stream, size):
                    if next(reads) == failing_read:
                        raise MemoryError("no room for a frame")
                    return real(stream, size)

                with mock.patch.object(decode, "_read_exact", read):
                    _seen, result = self.outcome("for _ in range(count): picture()", silent_s=60)
                self.assertEqual(result, "no room for a frame")
                self.assertNotIn(None, [process.poll() for process in self.processes])
                self.assertEqual(threading.active_count(), threads)

    def test_more_errors_than_a_pipe_holds_do_not_stop_the_decode(self):
        seen, result = self.outcome("sys.stderr.write('a bad picture\\n' * 50_000)\nfor _ in range(count): picture()", silent_s=60)
        self.assertEqual((len(seen), result), (SECONDS - 1, "finished"))

    def test_a_decoder_that_fails_loudly_gives_its_first_errors(self):
        seen, result = self.outcome("sys.stderr.write('the cause\\n' + 'more\\n' * 200_000)\nsys.exit(1)", silent_s=60)
        self.assertEqual(seen, [])
        self.assertIn("at 0:00 of the recording: the cause", result)
        self.assertLess(len(result), 3_000)

    def test_a_silent_decoder_ends_in_an_error_that_names_the_moment(self):
        seen, result = self.outcome("for _ in range(5): picture()\ntime.sleep(600)")
        self.assertEqual(len(seen), 5)
        self.assertIn("stopped answering at 0:05 of the recording", result)
        self.assertNotIn(None, [process.poll() for process in self.processes])

    def test_a_decoder_that_does_not_end_after_its_last_picture_is_an_error(self):
        seen, result = self.outcome("for _ in range(count): picture()\nsys.stdout.close(); os.close(1)\ntime.sleep(600)")
        self.assertEqual(len(seen), 29)
        self.assertIn("stopped answering at 0:28 of the recording", result)

    def test_a_decoder_that_cannot_be_killed_does_not_hold_the_caller(self):
        seen, result = self.outcome("for _ in range(5): picture()\ntime.sleep(600)", survives_kill=True)
        self.assertEqual(len(seen), 5)
        self.assertIn("stopped answering at 0:05", result)
        self.assertIsNone(self.processes[0].poll())

    def test_a_slow_decoder_that_works_is_waited_for(self):
        with mock.patch.object(decode, "_processor_seconds", side_effect=itertools.count(1)):
            seen, result = self.outcome("time.sleep(2)\nfor _ in range(count): picture()", silent_s=0.5)
        self.assertEqual((len(seen), result), (SECONDS - 1, "finished"))

    def test_a_decoder_is_waited_for_when_its_processor_time_is_unknown(self):
        with mock.patch.object(decode, "_processor_seconds", return_value=None):
            seen, result = self.outcome("time.sleep(1)\nfor _ in range(count): picture()", silent_s=0.1)
        self.assertEqual((len(seen), result), (SECONDS - 1, "finished"))

    def test_a_long_part_may_take_ten_times_its_length(self):
        with mock.patch.object(decode, "_BUSY_S", 0.1):
            seen, result = self.outcome("time.sleep(1)\nfor _ in range(count): picture()", silent_s=60)
        self.assertEqual((len(seen), result), (SECONDS - 1, "finished"))

    def test_time_in_which_the_job_is_paused_does_not_count(self):
        with tempfile.TemporaryDirectory() as directory:
            jobs = []
            for silent_s, busy_s in ((1.5, 600), (600, 1.5)):
                job = subprocess.Popen(
                    (sys.executable, "-c", PAUSED_JOB, str(silent_s), str(busy_s), f"{directory}/ready"),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True)
                self.addCleanup(job.communicate)
                self.addCleanup(job.kill)
                jobs.append(job)
            for job in jobs:
                self.assertEqual(job.stdout.readline(), "waiting\n")
            for _pause in range(2):
                time.sleep(0.2)
                for job in jobs:
                    os.killpg(job.pid, signal.SIGSTOP)
                time.sleep(1.6)
                for job in jobs:
                    os.killpg(job.pid, signal.SIGCONT)
            time.sleep(0.2)
            Path(directory, "ready").touch()
            self.assertEqual([job.communicate(timeout=10)[0] for job in jobs], ["b'p'\n"] * 2)

    def test_a_decoder_that_gives_every_picture_and_then_fails_is_an_error(self):
        seen, result = self.outcome("for _ in range(count): picture()\nsys.exit(1)", silent_s=60)
        self.assertEqual(len(seen), 29)
        self.assertIn("at 0:28 of the recording: some pictures", result)

    def test_an_error_does_not_wait_for_a_decoder_that_cannot_be_killed(self):
        with mock.patch.object(decode, "_read_exact", side_effect=MemoryError("no room for a frame")):
            _seen, result = self.outcome("time.sleep(600)", survives_kill=True)
        self.assertEqual(result, "no room for a frame")

    def test_a_decode_goes_on_when_its_errors_cannot_be_kept(self):
        with mock.patch.object(decode.tempfile, "TemporaryFile", side_effect=OSError("No space left on device")):
            seen, result = self.outcome("sys.stderr.write('lost')\nfor _ in range(count): picture()", silent_s=60)
            _seen, failed = self.outcome("sys.stderr.write('lost')\nsys.exit(1)", silent_s=60)
        self.assertEqual((len(seen), result), (SECONDS - 1, "finished"))
        self.assertIn("at 0:00 of the recording: some pictures", failed)

    def test_minutes_and_hours_of_processor_time_are_read(self):
        for shown, seconds in (("  2:03.50\n", 123.5), ("01:02:03\n", 3_723)):
            with mock.patch.object(decode.subprocess, "run", return_value=mock.Mock(stdout=shown)):
                self.assertEqual(decode._processor_seconds(1), seconds)

    def test_the_processor_time_of_a_program_is_read(self):
        before = time.process_time()
        shown = decode._processor_seconds(os.getpid())
        self.assertGreater(shown, before - 1.1)  # Linux shows whole seconds.
        self.assertLess(shown, time.process_time() + 0.1)
        ended = subprocess.Popen((sys.executable, "-c", ""))
        ended.wait()
        self.assertEqual(decode._processor_seconds(ended.pid), 0)

    def test_a_decoder_that_is_busy_forever_ends_in_an_error(self):
        with mock.patch.object(decode, "_BUSY_S", 1):
            decoder = decode._PartDecoder((sys.executable, "-c", "while True: pass"), 1, 1, 0)
            self.addCleanup(decoder.stop)
            # The looks run out after about 5 s, so that a missing limit fails here instead of waiting forever.
            with (mock.patch.object(decode, "_LOOK_EVERY_S", 0.1),
                  mock.patch.object(decode, "_processor_seconds", side_effect=range(1, 50)),
                  self.assertRaisesRegex(ContractError, "at 62:05 of the recording")):
                decoder.frame(3_725_000)


if __name__ == "__main__":
    unittest.main()
