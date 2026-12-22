"""Random recordings with even, missing, stuttering and late pictures: every picture is labeled with the time it is shown.

Each picture has its own time drawn in it as black and white squares, so a wrong label cannot agree with it.
More seeds: python -m tests.test_picture_times --seconds 60
"""
import hashlib
import shutil
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

from tests.generated import check_seeds, hold_hardware_decoder, main
from tools.vision import _killfeed_sampling_problem
from wayfinder.extraction import decode
from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.decode import (
    DecodePlan,
    probe_duration_ms,
    probe_readable_end_ms,
    videotoolbox_available,
    visit_selective,
)
from wayfinder.extraction.vision import compress_coverage

KINDS = ("steady", "dropped", "stuttering", "late")
SQUARE = 32
SECONDS = 9


def drawn(times_ms):
    bits = (np.asarray(times_ms)[:, None] >> np.arange(16)) & 1
    return (bits.reshape(-1, 4, 4).repeat(SQUARE, 1).repeat(SQUARE, 2) * 255).astype(np.uint8).tobytes()


def read_time(frame):
    pixels = np.frombuffer(frame.pixels, np.uint8) if frame.pixel_format == "rgb24" else np.asarray(frame.pixels)
    squares = pixels.reshape(4, SQUARE, 4, SQUARE, 3).mean((1, 3, 4)) > 127
    return int((squares.reshape(16) << np.arange(16)).sum())


class Recording:
    """A video file, and the time each of its pictures is shown on the clock of that file."""

    def __init__(self, rng, log, kind, directory):
        rate = Fraction(rng.choice(("24000/1001", "25", "30000/1001", "30", "60")))
        slots = range(int(rate * SECONDS))
        keep, late_ms, sound = set(slots), 0, rng.random() < 0.5
        if kind == "dropped":
            for _ in range(rng.randint(1, 4)):
                first = rng.randrange(1, len(slots))
                keep -= set(range(first, first + rng.choice((1, 2, round(rate / 4), round(rate * rng.randint(1, 3))))))
        elif kind == "stuttering":
            every, missing = rng.randint(5, 50), rng.randint(1, 4)
            keep = {slot for slot in slots if slot % every >= missing}
        elif kind == "late":
            late_ms = rng.choice((21, 700, 1_400, 3_000))
        # Real recordings often store whole milliseconds, so many pictures start just before slot / rate.
        tick = rng.choice((1, 90))
        kept = sorted(keep)
        # Without sound the file starts with its first picture.
        zero = 0 if sound else kept[0] / rate * 1_000 + late_ms
        exact = [slot / rate * 1_000 + late_ms - zero for slot in kept]
        self.shown = [round(value) for value in exact]
        self.path = Path(directory) / f"{kind}.{rng.choice(('mp4', 'mkv'))}"
        log(f"{kind} {self.path.suffix} at {rate}: {len(kept)} of {len(slots)} pictures, {late_ms} ms late, "
            f"sound {sound}, a tick of {tick}/90 ms")
        gone = "+".join(f"between(n,{a},{b})" for a, b in _runs(sorted(set(slots) - keep))) or "0"
        script = Path(directory) / "filter.txt"
        script.write_text(f"select='not({gone})',settb=1/90000,setpts='round(PTS/{tick})*{tick}+{late_ms * 90}'")
        subprocess.run(
            ("ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{4 * SQUARE}x{4 * SQUARE}",
             "-r", str(rate), "-i", "pipe:0",
             *(("-f", "lavfi", "-i", f"sine=duration={SECONDS + 4}") if sound else ()),
             "-/filter:v" if _reads_option_files() else "-filter_script:v", str(script), "-fps_mode", "passthrough",
             "-enc_time_base:v", "1/90000", "-c:v", "libx264", "-preset", "veryfast",
             "-g", str(rng.choice((12, 50, 250))), "-pix_fmt", "yuv420p", str(self.path)),
            input=drawn(self._stamps(slots, kept)), check=True,
        )

    def _stamps(self, slots, kept):
        shown = dict(zip(kept, self.shown))
        return [shown.get(slot, 0) for slot in slots]

    def nearest(self, time_ms):
        """The pictures that may be read for this time. Two can be equally near."""
        away = min(abs(time_ms - shown) for shown in self.shown)
        return {shown for shown in self.shown if abs(time_ms - shown) <= away + 2}


def _runs(slots):
    runs = []
    for slot in slots:
        if runs and slot == runs[-1][1] + 1:
            runs[-1][1] = slot
        else:
            runs.append([slot, slot])
    return runs


def _reads_option_files():
    version = subprocess.run(("ffmpeg", "-version"), capture_output=True, text=True, check=True).stdout.split()[2]
    major = version.lstrip("n").split(".")[0]
    return not major.isdigit() or int(major) >= 7


def read(path, plan, backend):
    pictures = []
    visit_selective(path, DecodePlan.requested(plan), lambda frame: pictures.append(
        (frame.frame_index, frame.timestamp_ms, read_time(frame), hashlib.sha256(frame.pixels).hexdigest())), backend=backend)
    return pictures


def check_recording(rng, log, kind):
    with tempfile.TemporaryDirectory() as directory:
        recording = Recording(rng, log, kind, directory)
        end = probe_readable_end_ms(recording.path, duration_ms=probe_duration_ms(recording.path))
        assert abs(end - recording.shown[-1]) <= 1, f"last picture at {end}, not {recording.shown[-1]}"
        step, first = rng.choice((100, 200, 700, 1_000)), rng.choice((0, 34, 67, rng.randrange(2_000)))
        plan = range(first, end + 1, step)
        log(f"read every {step} ms from {first} to {end}")
        alone = [rng.randrange(end) for _ in range(4)]
        read_by = {}
        for backend in ("opencv", *(("videotoolbox",) if videotoolbox_available() else ())):
            with mock.patch.object(decode, "_PART_MS", 10**9):
                pictures = read_by[backend] = read(recording.path, plan, backend)
            labels = [label for _index, label, _true, _pixels in pictures]
            singles = [picture for time in alone for picture in read(recording.path, [time], backend)]
            sought = [picture for time in rng.sample(plan, 3) for picture in read(recording.path, [time], backend)]
            assert set(sought) <= set(pictures), f"{backend}: a picture read alone is not the one read in a row"
            wrong = [(label, true) for _index, label, true, _pixels in (*pictures, *singles) if abs(label - true) > 1]
            assert not wrong, f"{backend}: labels and the times in their pictures: {wrong[:5]}"
            assert labels == sorted(set(labels)), f"{backend}: pictures out of order or repeated"
            true = {true for _index, _label, true, _pixels in pictures}
            missed = [time for time in plan if not recording.nearest(time) & true]
            assert not missed, f"{backend}: the picture nearest to {missed[:5]} was not read"
            check_coverage(recording, plan, step, end, labels)
        if "videotoolbox" in read_by:
            part_ms = rng.choice((500, 1_300, 3_000))
            log(f"in parts of {part_ms} ms")
            with mock.patch.object(decode, "_PART_MS", part_ms):
                parts = read(recording.path, plan, "videotoolbox")
            assert parts == read_by["videotoolbox"], "decoding in parts gave other pictures or times"
            assert [row[:2] for row in parts] == [row[:2] for row in read_by["opencv"]], "the decoders chose other pictures"


def check_coverage(recording, plan, step, end, labels):
    """A planned time without a picture near it leaves the scan incomplete."""
    window = (plan[0], end + 1)
    rows = compress_coverage({"timestamp_ms": label, "end_ms": label + 1, "lane": "killfeed", "coverage": "visible"}
                             for label in labels)
    problem = _killfeed_sampling_problem(rows, {1: [window]}, {1}, {window: list(plan)})
    away = max(min(abs(time - shown) for shown in recording.shown) for time in plan)
    if away > 120:
        assert problem, f"complete, but one planned time is {away} ms from every picture"
    if away <= 21:
        assert problem is None, f"every planned time has a picture, but: {problem}"


def any_kind(rng, log):
    check_recording(rng, log, rng.choice(KINDS))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
class PictureTimeTests(unittest.TestCase):
    # Every picture is labeled with the time it is shown. Each kind of recording is a test that any process can run.
    def check_kind(self, kind):
        hold_hardware_decoder(self)
        check_seeds(lambda rng, log: check_recording(rng, log, kind), range(2))

    def test_steady_recordings(self):
        self.check_kind("steady")

    def test_recordings_with_dropped_pictures(self):
        self.check_kind("dropped")

    def test_stuttering_recordings(self):
        self.check_kind("stuttering")

    def test_recordings_that_start_late(self):
        self.check_kind("late")

    def test_opencv_seeks_once_for_each_key_picture_and_always_after_a_miss(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steady.mp4"
            subprocess.run(("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=128x128:rate=30:duration=9",
                            "-c:v", "libx264", "-g", "30", "-pix_fmt", "yuv420p", str(path)), check=True)

            def seeks(plan):
                return visit_selective(path, DecodePlan.requested(plan), lambda _frame: None, backend="opencv")[0].seeks

            self.assertEqual(seeks(range(0, 9_000, 200)), 9)
            self.assertEqual(seeks((0, 4_000, 8_000)), 3)
            grab, lost = decode._opencv_capture, []

            class LosesOnePicture:
                """As in a damaged file: one picture is not given out, so counting on lands one too far."""

                def __init__(self, source):
                    self.capture = grab(source)

                def __getattr__(self, name):
                    return getattr(self.capture, name)

                def grab(self):
                    if not lost:
                        lost.append(self.capture.grab())
                    return self.capture.grab()

            with mock.patch.object(decode, "_opencv_capture", LosesOnePicture):
                pictures = []
                stats, _fps = visit_selective(path, DecodePlan.requested((0, 200, 400)), pictures.append, backend="opencv")
            self.assertEqual((stats.seeks, [frame.timestamp_ms for frame in pictures]), (3, [0, 200, 400]))

    def test_opencv_refuses_a_recording_when_it_refuses_one_of_its_pictures(self):
        # After one seek to before the damaged key picture, reading on finds every later picture. A seek to each does not.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "damaged.mp4"
            subprocess.run(
                ("ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{4 * SQUARE}x{4 * SQUARE}",
                 "-r", "50", "-i", "pipe:0", "-vf", "select='mod(n+1,7)'", "-fps_mode", "passthrough", "-c:v", "libx264",
                 "-preset", "veryfast", "-x264-params", "keyint=600:open-gop=1:bframes=2:b-adapt=0",
                 "-pix_fmt", "yuv420p", str(path)),
                input=drawn(range(0, 8_000, 20)), check=True,
            )
            packets = subprocess.run(
                ("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=size,pos,flags", "-of",
                 "csv=p=0", str(path)), capture_output=True, text=True, check=True,
            ).stdout.splitlines()
            _first, (size, place) = [tuple(map(int, row.split(",")[:2])) for row in packets if "K" in row]
            data = bytearray(path.read_bytes())
            data[place + 4 : place + size] = bytes(size - 4)
            path.write_bytes(data)
            for plan in ([4_400], range(0, 8_000, 200)):
                with self.subTest(plan=plan), self.assertRaisesRegex(ContractError, "could not be read"):
                    read(path, plan, "opencv")

    def test_a_recording_whose_pictures_cannot_be_timed_is_refused_in_plain_words(self):
        with tempfile.TemporaryDirectory() as directory:
            source = ("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=128x128:rate=30:duration=3",
                      "-c:v", "libx264", "-pix_fmt", "yuv420p")
            untimed, once, twice = (Path(directory) / name for name in ("untimed.avi", "once.ts", "twice.ts"))
            for path in (untimed, once):
                subprocess.run((*source, str(path)), check=True)
            twice.write_bytes(once.read_bytes() * 2)
            for path, reason in ((untimed, "does not say when each of its pictures is shown"),
                                 (twice, "the clock inside this recording jumps back")):
                with self.subTest(path=path.name), self.assertRaisesRegex(ContractError, f"{reason}.*convert it to MP4"):
                    read(path, range(0, 2_000, 500), "auto")


if __name__ == "__main__":
    main(any_kind)
