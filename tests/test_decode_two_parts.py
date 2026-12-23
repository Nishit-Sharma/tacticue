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


# Stands in for ffmpeg: it runs the steps of a test. picture() writes the next wanted picture, which holds its own time.
# lose() leaves it out as the hardware decoder does: with a report, and with the later ones moving up.
STAND_IN = """
import os, re, sys, time
wanted = [int(pts) for pts in re.findall(r"eq\\(pts\\\\,([0-9]+)\\)", sys.argv[1])]
count = len(wanted)
def picture():
    sys.stdout.buffer.write(wanted.pop(0).to_bytes(8, "big").ljust(320 * 180 * 3, b"."))
    sys.stdout.flush()
def lose(report="[h264 @ 0x1] hardware accelerator failed to decode picture"):
    wanted.pop(0)
    print(report, file=sys.stderr, flush=True)
"""
ALL = "for _ in range(count): picture()\n"

# Waits for one picture, with its own limit. The decoder gives it once a file exists.
PAUSED_JOB = """
import sys
from wayfinder.extraction import decode
decode._LOOK_EVERY_S, decode._NO_PICTURE_S = 0.1, 1.5
steps = "import os, sys, time\\nwhile not os.path.exists(sys.argv[1]): time.sleep(0.02)\\nprint('p', end='')"
decoder = decode._PartDecoder((sys.executable, "-c", steps, sys.argv[1]), 1, 1, 0, False)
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

    def outcome(self, hardware, software="sys.exit('no software')", survives_kill=False, limit_s=1.0, start_ms=0, check=True):
        """The times of the pictures that were given, and how the decode ended: its stats, or the text of its error.

        The hardware and the software decoder each run their own steps. After 20 s the caller counts as waiting forever."""
        _directory, source = recording()
        # Runs after the processes are killed: a thread that is still ending would be counted by the next test.
        before = set(threading.enumerate())
        self.addCleanup(lambda: [thread.join(5) for thread in set(threading.enumerate()) - before])
        self.processes, seen, result, real = [], [], ["still waiting"], subprocess.Popen

        def start(command, *args, **options):
            if "rawvideo" not in command:
                return real(command, *args, **options)
            steps = hardware if "-hwaccel" in command else software
            process = real((sys.executable, "-c", STAND_IN + steps, command[command.index("-vf") + 1]), *args, **options)
            self.processes.append(process)
            self.addCleanup(process.wait)
            self.addCleanup(process.kill)
            if survives_kill and "-hwaccel" in command:
                patch = mock.patch.object(process, "kill")
                patch.start()
                self.addCleanup(patch.stop)
            return process

        def look(frame):
            # The clock of the recording counts 16 to a millisecond.
            if check:
                self.assertEqual(int.from_bytes(frame.pixels[:8], "big") // 16, frame.timestamp_ms, "another picture was given")
            seen.append(frame.timestamp_ms)

        def call():
            try:
                result[0] = visit_selective(
                    source, DecodePlan.requested(timestamps_ms=range(start_ms, (SECONDS - 1) * 1_000, 1_000)), look,
                    backend="videotoolbox")[0]
            except Exception as error:
                result[0], self.error = str(error), error

        with (mock.patch.object(decode, "_videotoolbox_gate", return_value=(True, None)),
              mock.patch.object(decode.subprocess, "Popen", start),
              mock.patch.multiple(decode, _NO_PICTURE_S=limit_s, _LOOK_EVERY_S=0.1, _END_S=0.5)):
            caller = threading.Thread(target=call, daemon=True)
            caller.start()
            caller.join(20)
        self.assertEqual(seen, sorted(set(seen)))
        if not survives_kill:
            self.assertNotIn(None, [process.poll() for process in self.processes])
        return seen, result[0]

    def assert_software_took_over(self, outcome, moment, reason):
        seen, stats = outcome
        self.assertNotIsInstance(stats, str, stats)
        self.assertEqual((len(seen), stats.planned_frames, stats.frames_read), (SECONDS - 1,) * 3)
        self.assertRegex(stats.backend, f"^ffmpeg-videotoolbox-corevideo, in software from {moment}$")
        self.assertIn(reason, stats.fallback_reason)
        self.assertFalse(stats.hardware_decode or stats.optimized)

    def test_a_picture_the_hardware_lost_is_read_in_software_with_all_after_it(self):
        for report in ("[h264 @ 0x1] hardware accelerator failed to decode picture",
                       "[vist#0:0/h264 @ 0x1] Error submitting packet to decoder: Unknown error occurred",
                       "[vist#0:0/vp9 @ 0x1] Error submitting EOF to decoder: Unknown error occurred",
                       "[vist#0:0/vp9 @ 0x1] Decoding error: Unknown error occurred",
                       "[av1 @ 0x1] HW accel end frame fail.",
                       "Error while decoding stream #0:0: Unknown error occurred"):
            with self.subTest(report):
                self.assert_software_took_over(self.outcome(
                    f"for _ in range(3): picture()\nlose({report!r})\nwhile wanted: picture()", ALL, limit_s=60),
                    "0:0[0-3]", f" of the recording: {report}")  # The report can come while earlier ones are on their way.

    def test_a_reported_picture_is_not_waited_for(self):
        started = time.monotonic()
        self.assert_software_took_over(
            self.outcome("picture()\ntime.sleep(0.5)\nlose()\ntime.sleep(600)", ALL, limit_s=60), "0:0[01]", "hardware accelerator failed")
        self.assertLess(time.monotonic() - started, 15)

    def test_a_picture_lost_in_a_later_part_costs_none_of_the_parts_before(self):
        self.assert_software_took_over(
            self.outcome("if wanted[0] < 16 * 25_000:\n    " + ALL + "else: lose(); time.sleep(600)", ALL, limit_s=60),
            "0:29", "hardware accelerator failed")

    def test_a_hardware_decoder_that_stops_answering_is_replaced(self):
        self.assert_software_took_over(self.outcome("for _ in range(5): picture()\ntime.sleep(600)", ALL),
                                       "0:05", "stopped answering at 0:05 of the recording")

    def test_a_hardware_decoder_that_is_busy_without_a_picture_is_replaced(self):
        self.assert_software_took_over(self.outcome("while True: pass", ALL), "0:00", "stopped answering at 0:00")

    def test_a_hardware_decoder_that_does_not_end_after_its_last_picture_is_replaced(self):
        self.assert_software_took_over(self.outcome(ALL + "sys.stdout.close(); os.close(1)\ntime.sleep(600)", ALL),
                                       "0:28", "stopped answering at 0:28")

    def test_a_hardware_decoder_that_gives_every_picture_and_then_fails_is_replaced(self):
        self.assert_software_took_over(self.outcome(ALL + "sys.exit(1)", ALL, limit_s=60), "0:28", "some pictures")

    def test_a_hardware_decoder_that_cannot_be_killed_does_not_hold_the_caller(self):
        self.assert_software_took_over(
            self.outcome("for _ in range(5): picture()\ntime.sleep(600)", ALL, survives_kill=True), "0:05", "stopped answering")
        self.assertIsNone(self.processes[0].poll())

    def test_software_that_stops_answering_too_ends_in_an_error_that_names_the_moment(self):
        # Software begins with the one picture that the hardware gave, which is not given again.
        seen, result = self.outcome("picture()\nsys.exit(1)", "for _ in range(5): picture()\nwhile True: pass")
        self.assertEqual(len(seen), 5)
        self.assertIn("stopped answering at 0:05 of the recording", result)
        self.assertEqual(self.error.__cause__.backend, "ffmpeg-videotoolbox-corevideo, in software from 0:01")
        self.assertNotIn(None, [process.poll() for process in self.processes])

    def test_software_that_fails_too_gives_its_first_errors(self):
        seen, result = self.outcome(
            "sys.exit(1)", "sys.stderr.write('the cause\\n' + 'more\\n' * 200_000)\nsys.exit(1)", limit_s=60)
        self.assertEqual(seen, [])
        self.assertIn("at 0:00 of the recording: the cause", result)
        self.assertLess(len(result), 3_000)

    def test_a_missing_picture_that_nobody_reported_is_an_error(self):
        # Nothing says which one is missing, so the pictures already given may be the wrong ones.
        _seen, result = self.outcome("while len(wanted) > 1: picture()", ALL, limit_s=60)
        self.assertIn("at 0:28 of the recording: some pictures", result)

    def test_pictures_that_were_wrong_before_the_hardware_failed_end_in_an_error(self):
        # The fourth one goes missing without a report, so the ones after it are given in the wrong places.
        for then in ("sys.exit(1)", "time.sleep(600)"):
            with self.subTest(then):
                seen, result = self.outcome(
                    f"for _ in range(3): picture()\nwanted.pop(0)\nfor _ in range(5): picture()\n{then}", ALL, check=False)
                self.assertEqual(seen, [second * 1_001 for second in range(8)])
                self.assertIn("at 0:07 of the recording: some pictures", result)

    def test_software_gives_the_same_bytes_as_the_hardware_path(self):
        # The hardware gives NV12 in the range of the recording. Here ffmpeg makes that from the decoded planes.
        real = subprocess.Popen
        full = ("-vf", "scale=out_range=pc,format=yuvj420p", "-color_range", "pc")
        for name, color, turn in (("limited", (), 0), ("full", full, 0), ("on its side", (), 90), ("upside down", (), 180)):
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                source, planes = f"{directory}/{name}.mp4", "yuvj420p" if color else "yuv420p"
                subprocess.run(("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=10:duration=2",
                                "-pix_fmt", planes, *color, "-c:v", "libx264", f"{directory}/made.mp4"), check=True)
                # Players turn the picture. The hardware gives it as it is stored.
                subprocess.run(("ffmpeg", "-v", "error", "-display_rotation", str(turn), "-i", f"{directory}/made.mp4",
                                "-c", "copy", source), check=True)
                raw = subprocess.run(("ffmpeg", "-v", "error", "-noautorotate", "-i", source, "-f", "rawvideo", "-pix_fmt", planes, "-"),
                                     check=True, capture_output=True).stdout
                luma, size, nv12 = 320 * 180, 320 * 180 * 3 // 2, bytearray(raw)
                for start in range(0, len(raw), size):
                    blue, red = start + luma, start + luma + luma // 4
                    nv12[blue : start + size : 2], nv12[blue + 1 : start + size : 2] = raw[blue:red], raw[red : start + size]
                expected = subprocess.run(
                    ("ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "nv12", "-s", "320x180", "-i", "-", "-vf",
                     f"setparams=range={'pc' if color else 'tv'},format=nv12,format=rgb24", "-f", "rawvideo", "-"),
                    input=nv12, check=True, capture_output=True).stdout

                def start_without_hardware(command, *args, **options):
                    return real(("false",) if "-hwaccel" in command else command, *args, **options)

                pictures = []
                with (mock.patch.object(decode, "_videotoolbox_gate", return_value=(True, None)),
                      mock.patch.object(decode.subprocess, "Popen", start_without_hardware)):
                    visit_selective(source, DecodePlan.requested(timestamps_ms=range(0, 2_000, 100)),
                                    lambda frame: pictures.append(bytes(frame.pixels)), backend="videotoolbox")
                self.assertEqual(len(pictures), 20)
                self.assertTrue(b"".join(pictures) == expected, "the pictures differ")

    def test_a_codec_that_some_macs_refuse_is_left_to_opencv(self):
        with tempfile.TemporaryDirectory() as directory:
            source, commands, real = f"{directory}/old.mp4", [], subprocess.Popen
            subprocess.run(("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10:duration=2",
                            "-c:v", "mpeg4", source), check=True)

            def start(command, *args, **options):
                commands.append(command)
                return real(command, *args, **options)

            with (mock.patch.object(decode, "_videotoolbox_gate", return_value=(True, None)),
                  mock.patch.object(decode.subprocess, "Popen", start)):
                stats, _fps = visit_selective(source, DecodePlan.requested(timestamps_ms=range(0, 2_000, 100)), lambda _frame: None)
        self.assertEqual((stats.frames_read, stats.backend, stats.hardware_decode), (20, "opencv", False))
        self.assertIn("mpeg4", stats.fallback_reason)
        self.assertFalse([command for command in commands if "rawvideo" in command])

    def test_an_unexpected_error_on_a_decoder_thread_reaches_the_caller(self):
        for failing_read in (0, 5, 60):
            with self.subTest(failing_read=failing_read):
                threads, reads, real = threading.active_count(), itertools.count(), decode._read_exact

                def read(stream, size):
                    if next(reads) == failing_read:
                        raise MemoryError("no room for a frame")
                    return real(stream, size)

                with mock.patch.object(decode, "_read_exact", read):
                    _seen, result = self.outcome(ALL, limit_s=60)
                self.assertEqual(result, "no room for a frame")
                self.assertNotIn(None, [process.poll() for process in self.processes])
                self.assertEqual(threading.active_count(), threads)

    def test_an_error_does_not_wait_for_a_decoder_that_cannot_be_killed(self):
        with mock.patch.object(decode, "_read_exact", side_effect=MemoryError("no room for a frame")):
            _seen, result = self.outcome("time.sleep(600)", survives_kill=True)
        self.assertEqual(result, "no room for a frame")

    def test_more_errors_than_a_pipe_holds_do_not_stop_the_decode(self):
        seen, stats = self.outcome("sys.stderr.write('a bad picture\\n' * 50_000)\n" + ALL, limit_s=60)
        self.assertEqual((len(seen), stats.backend), (SECONDS - 1, "ffmpeg-videotoolbox-corevideo"))

    def test_a_decode_goes_on_when_its_errors_cannot_be_kept(self):
        with mock.patch.object(decode.tempfile, "TemporaryFile", side_effect=OSError("No space left on device")):
            seen, _stats = self.outcome("sys.stderr.write('lost')\n" + ALL, limit_s=60)
            _seen, failed = self.outcome("sys.exit(1)", "sys.stderr.write('lost')\nsys.exit(1)", limit_s=60)
        self.assertEqual(len(seen), SECONDS - 1)
        self.assertIn("at 0:00 of the recording: some pictures", failed)

    def decoder(self, steps, lead_s=0.0, hardware=False):
        decoder = decode._PartDecoder((sys.executable, "-c", steps), 1, 1, lead_s, hardware)
        self.addCleanup(decoder.stop)
        return decoder

    def test_the_way_from_the_key_picture_to_the_first_one_is_added_to_the_limit(self):
        with mock.patch.multiple(decode, _NO_PICTURE_S=0.2, _LOOK_EVERY_S=0.1):
            late = "import time; time.sleep(1); print('p', end='')"
            self.assertEqual(bytes(self.decoder(late, lead_s=10).frame(0)), b"p")
            with self.assertRaisesRegex(ContractError, "stopped answering at 62:05 of the recording"):
                self.decoder(late).frame(3_725_000)

    def test_the_recording_is_asked_how_long_that_way_is(self):
        # The first picture is 3 s after its key picture, which a limit of 0.1 s alone would not allow for.
        seen, stats = self.outcome("time.sleep(1)\n" + ALL, limit_s=0.1, start_ms=3_000)
        self.assertNotIsInstance(stats, str, stats)
        self.assertEqual((len(seen), stats.backend), (SECONDS - 4, "ffmpeg-videotoolbox-corevideo"))

    def test_a_report_that_is_written_in_two_pieces_is_found(self):
        decoder = self.decoder("import time; time.sleep(600)", hardware=True)
        os.write(decoder._errors.fileno(), b"[h264 @ 0x1] hardware acceler")
        self.assertFalse(decoder._lost_a_picture())
        os.write(decoder._errors.fileno(), b"ator failed to decode picture")
        self.assertTrue(decoder._lost_a_picture())
        decoder.stop()
        self.assertTrue(decoder._errors.closed)

    def test_both_threads_may_look_for_a_report_at_the_same_time(self):
        decoder, real, looks = self.decoder("import time; time.sleep(600)", hardware=True), os.fstat, []

        def meanwhile(number):
            size = real(number)
            looks.append(number)
            if len(looks) == 1:
                os.write(number, b"a harmless line" * 10)
                self.assertFalse(decoder._lost_a_picture())
            return size

        os.write(decoder._errors.fileno(), b"a harmless line")
        with mock.patch.object(decode.os, "fstat", meanwhile):
            self.assertFalse(decoder._lost_a_picture())
        self.assertEqual(len(looks), 2)

    def test_a_picture_that_comes_during_the_last_look_is_given(self):
        def arrives():
            decoder._ready.put(memoryview(b"p"))
            return False

        with mock.patch.multiple(decode, _NO_PICTURE_S=0.1, _LOOK_EVERY_S=0.1):
            decoder = self.decoder("import time; time.sleep(600)")
            with mock.patch.object(decoder, "_lost_a_picture", arrives):
                self.assertEqual(bytes(decoder.frame(0)), b"p")

    def test_time_in_which_the_job_is_paused_does_not_count(self):
        with tempfile.TemporaryDirectory() as directory:
            job = subprocess.Popen((sys.executable, "-c", PAUSED_JOB, f"{directory}/ready"),
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True)
            self.addCleanup(job.communicate)
            self.addCleanup(job.kill)
            self.assertEqual(job.stdout.readline(), "waiting\n")
            for _pause in range(2):
                time.sleep(0.2)
                os.killpg(job.pid, signal.SIGSTOP)
                time.sleep(1.6)
                os.killpg(job.pid, signal.SIGCONT)
            time.sleep(0.2)
            Path(directory, "ready").touch()
            self.assertEqual(job.communicate(timeout=10)[0], "b'p'\n")


if __name__ == "__main__":
    unittest.main()
