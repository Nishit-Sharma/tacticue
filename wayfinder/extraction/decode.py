from __future__ import annotations

import json
import math
import os
import platform
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Sequence, Tuple

from .contract import ContractError, Frame


# OpenCV property IDs are stable and keep cv2 optional until real decode is requested.
_POS_MSEC = 0
_POS_FRAMES = 1
_FRAME_WIDTH = 3
_FRAME_HEIGHT = 4
_FPS = 5
_VIDEOTOOLBOX_MAX_LINEAR_GAP_MS = 2_000
# Some Macs refuse other codecs, so those are left to OpenCV on every Mac.
_HARDWARE_CODECS = {"h264", "hevc", "vp9", "av1"}
# Decoding is slower than reading the frames, and one decoder leaves half of the video hardware idle.
_DECODERS = 2
_PART_MS = 30_000
# A decoder that is ahead waits here. One 1080p frame is 6 MB.
_FRAMES_AHEAD = 32
# A decoder is stuck when it gives no new picture for this long, also while it uses the processor. Before a first picture
# it also decodes from the last key picture on, so that stretch of the recording is added. A machine that needs more than
# the playing time plus a minute would need longer for the whole recording than anybody waits.
_NO_PICTURE_S = 60
_LOOK_EVERY_S = 5
# A killed ffmpeg ends at once, unless the system itself does not let go of it.
_END_S = 10
# The first errors name the cause. A damaged recording can give megabytes of them.
_ERROR_BYTES = 2_000
# How ffmpeg reports a picture that the hardware did not decode. It goes on with the next one and leaves this one out.
# The words depend on its version, the codec, and whether it was still reading or already emptying the decoder.
_LOST_PICTURE = (
    b"hardware accelerator failed", b"HW accel", b"Error submitting packet to decoder", b"Error submitting EOF to decoder",
    b"Decoding error", b"Error while decoding stream",
)
# Codecs hold back at most 16 pictures to reorder them. A picture further out of place means that the clock was reset.
_MAX_REORDER = 32
# OpenCV gives a picture's time as a rounded fraction of a millisecond.
_SAME_TIME_MS = 0.5
# OpenCV starts looking for a key picture this many pictures before the wanted one.
_OPENCV_LEAD = 16
_UNREAD_PICTURES = (
    "some pictures of this recording could not be read at the times it says they are shown, so the file may be "
    "damaged; convert it to MP4 or download it again"
)


class _VisitorError(Exception):
    pass


class DecodeStopped(ContractError):
    """No decoder could read on. `backend` says how the pictures up to there were read."""

    def __init__(self, reason: str, backend: str):
        super().__init__(reason)
        self.backend = backend


class _HardwareFailed(ContractError):
    """Software can read the pictures that were not handed over yet."""


@dataclass(frozen=True)
class DecodeInterval:
    start_ms: int
    end_ms: int
    step_ms: int

    def __post_init__(self) -> None:
        if self.start_ms < 0 or self.end_ms < self.start_ms:
            raise ContractError("decode interval must have an ordered non-negative range")
        if self.step_ms <= 0:
            raise ContractError("decode interval step must be positive")

    def timestamps(self) -> Iterable[int]:
        return range(self.start_ms, self.end_ms + 1, self.step_ms)


@dataclass(frozen=True)
class DecodePlan:
    timestamps_ms: Tuple[int, ...]

    @classmethod
    def requested(
        cls,
        timestamps_ms: Sequence[int] = (),
        intervals: Sequence[DecodeInterval] = (),
    ) -> "DecodePlan":
        requested = list(timestamps_ms)
        for interval in intervals:
            requested.extend(interval.timestamps())
        if any(timestamp < 0 for timestamp in requested):
            raise ContractError("requested timestamps must be non-negative")
        return cls(tuple(sorted(set(requested))))

    def frame_indices(self, fps: float) -> Tuple[int, ...]:
        if not math.isfinite(fps) or fps <= 0:
            raise ContractError("source FPS must be positive")
        rate = Fraction(str(fps))
        indices = {
            int((Fraction(timestamp, 1000) * rate) + Fraction(1, 2))
            for timestamp in self.timestamps_ms
        }
        return tuple(sorted(indices))


@dataclass(frozen=True)
class DecodeStats:
    planned_frames: int
    seeks: int
    frames_read: int
    copies: int
    backend: str = "opencv"
    optimized: bool = False
    hardware_decode: bool = False
    decode_ms: float = 0.0
    fallback_reason: str | None = None


@dataclass(frozen=True)
class DecodeResult:
    frames: Tuple[Frame, ...]
    stats: DecodeStats
    fps: float


def _opencv_capture(source: str):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for video decode; install project requirements") from exc
    return cv2.VideoCapture(source)


def decode_selective(
    source: str | Path,
    plan: DecodePlan,
    *,
    source_id: str | None = None,
    capture_factory: Callable[[str], object] | None = None,
    backend: str = "auto",
) -> DecodeResult:
    """Decode the picture nearest each planned time, preferring verified VideoToolbox on Apple hosts."""

    frames: list[Frame] = []
    stats, fps = visit_selective(
        source,
        plan,
        frames.append,
        source_id=source_id,
        capture_factory=capture_factory,
        backend=backend,
    )
    return DecodeResult(tuple(frames), stats, fps)


def visit_selective(
    source: str | Path,
    plan: DecodePlan,
    visitor: Callable[[Frame], None],
    *,
    source_id: str | None = None,
    capture_factory: Callable[[str], object] | None = None,
    backend: str = "auto",
) -> tuple[DecodeStats, float]:
    """Visit the picture nearest each planned time once, labeled with the time the recording shows it.

    Where the recording has no picture near a planned time, the label says how far away the visited one is.
    """

    if backend not in {"auto", "opencv", "videotoolbox"}:
        raise ContractError(f"unknown decode backend: {backend}")
    if capture_factory is not None and backend == "videotoolbox":
        raise ContractError("capture_factory cannot provide the VideoToolbox backend")
    if capture_factory is None and backend in {"auto", "videotoolbox"}:
        available, reason = _videotoolbox_gate()
        if available:
            delivered_frames = 0

            def protected_visitor(frame: Frame) -> None:
                nonlocal delivered_frames
                try:
                    visitor(frame)
                except Exception as error:
                    raise _VisitorError from error
                delivered_frames += 1

            try:
                return _visit_videotoolbox(
                    source, plan, protected_visitor, source_id=source_id
                )
            except _VisitorError as error:
                if error.__cause__ is None:  # pragma: no cover - always raised above.
                    raise
                raise error.__cause__
            except (ContractError, OSError, subprocess.SubprocessError) as exc:
                if backend == "videotoolbox":
                    raise ContractError(f"VideoToolbox decode failed: {exc}") from exc
                if delivered_frames:
                    raise
                reason = str(exc)
        elif backend == "videotoolbox":
            raise ContractError(f"VideoToolbox decode is unavailable: {reason}")
        return _visit_opencv(
            source,
            plan,
            visitor,
            source_id=source_id,
            capture_factory=None,
            fallback_reason=reason,
        )
    return _visit_opencv(
        source,
        plan,
        visitor,
        source_id=source_id,
        capture_factory=capture_factory,
    )


def videotoolbox_available() -> bool:
    """Return whether this host can attempt FFmpeg's VideoToolbox decoder."""

    return _videotoolbox_gate()[0]


def probe_duration_ms(source: str | Path) -> int:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise ContractError("ffprobe is required to inspect video duration")
    result = subprocess.run(
        (
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(source),
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        duration_ms = round(float(result.stdout.strip()) * 1_000)
    except ValueError as error:
        raise ContractError(result.stderr.strip() or "ffprobe returned no video duration") from error
    if result.returncode or duration_ms < 1:
        raise ContractError(result.stderr.strip() or "ffprobe returned an invalid video duration")
    return duration_ms


def probe_readable_end_ms(source: str | Path, *, duration_ms: int) -> int:
    """Return the final decoded video-frame timestamp, not the container duration."""

    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise ContractError("ffprobe is required to inspect the readable video tail")
    start_seconds = max(0, duration_ms - 2_000) / 1_000
    result = subprocess.run(
        (
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-read_intervals",
            f"{start_seconds:.3f}%",
            "-show_entries",
            "frame=best_effort_timestamp_time:format=start_time",
            "-of",
            "json",
            str(source),
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        value = json.loads(result.stdout)
        start = float(value.get("format", {}).get("start_time", 0))
        end_ms = round(
            (max(float(frame["best_effort_timestamp_time"]) for frame in value["frames"]) - start) * 1_000
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ContractError(
            result.stderr.strip() or "ffprobe returned no readable video-tail frame"
        ) from error
    if result.returncode or end_ms < 0:
        raise ContractError(
            result.stderr.strip() or "ffprobe returned an invalid readable video tail"
        )
    return end_ms


def _visit_opencv(
    source: str | Path,
    plan: DecodePlan,
    visitor: Callable[[Frame], None],
    *,
    source_id: str | None,
    capture_factory: Callable[[str], object] | None,
    fallback_reason: str | None = None,
) -> tuple[DecodeStats, float]:
    started = time.perf_counter()

    factory = capture_factory or _opencv_capture
    capture = factory(str(source))
    if not capture.isOpened():
        capture.release()
        raise ContractError(f"could not open video source: {source}")
    try:
        fps = float(capture.get(_FPS))
        width = int(capture.get(_FRAME_WIDTH))
        height = int(capture.get(_FRAME_HEIGHT))
        # A capture that is not a file has only its frame rate.
        times = _picture_times(source) if capture_factory is None else _even_times(plan, fps)
        indices = times.nearest(plan)
        seeks = reads = copies = 0
        for frame_index in indices:
            pixels = _read_picture(capture, frame_index, times, fps)
            seeks += 1
            reads += 1
            frame = Frame(
                source_id=source_id or str(source),
                timestamp_ms=times.shown_ms(frame_index),
                frame_index=frame_index,
                width=width,
                height=height,
                pixels=pixels,
                pixel_format="bgr24",
                copy_count=0,
            )
            visitor(frame)
            copies += frame.copy_count
        return (
            DecodeStats(
                planned_frames=len(indices),
                seeks=seeks,
                frames_read=reads,
                copies=copies,
                backend="opencv",
                optimized=False,
                hardware_decode=False,
                decode_ms=(time.perf_counter() - started) * 1_000,
                fallback_reason=fallback_reason,
            ),
            fps,
        )
    finally:
        capture.release()


def _read_picture(capture, index: int, times: _PictureTimes, fps: float) -> object:
    """Read one picture with OpenCV, which seeks to a key picture and counts on from there at an even rate.

    Where pictures are missing it lands beside the wanted one. Start further back then, and read on.
    """

    def number(place: int) -> int:
        return round(times.after_first_ms(place) * fps / 1000)

    due_ms, back = times.after_first_ms(index), 0
    while True:
        start = max(0, number(index) - back)
        if not capture.set(_POS_FRAMES, start):
            raise ContractError(f"decoder could not seek to frame {start}")
        ok, pixels = capture.read()
        if back == 0 and not (ok and abs(capture.get(_POS_MSEC) - due_ms) <= _SAME_TIME_MS):
            # Without a gap since the key pictures it can start from, OpenCV only misses in a damaged file.
            if all(number(index) - number(key) == index - key for key in times.keys_before(index - _OPENCV_LEAD)):
                raise ContractError(_UNREAD_PICTURES)
        while ok and capture.get(_POS_MSEC) < due_ms - _SAME_TIME_MS:
            ok, pixels = capture.read()
        if ok and abs(capture.get(_POS_MSEC) - due_ms) <= _SAME_TIME_MS:
            return pixels
        if start == 0:
            raise ContractError(_UNREAD_PICTURES)
        back = back * 2 or _OPENCV_LEAD


def _videotoolbox_gate() -> tuple[bool, str | None]:
    if platform.system() != "Darwin":
        return False, "VideoToolbox is only available on macOS"
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        return False, "ffmpeg and ffprobe are required"
    result = subprocess.run(
        (ffmpeg, "-hide_banner", "-hwaccels"),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode or "videotoolbox" not in result.stdout.lower():
        return False, "this ffmpeg build does not expose VideoToolbox"
    return True, None


def _probe_video(source: str | Path) -> tuple[float, int, int, bool, str]:
    """The frame rate, width and height, whether the colors use the full range of values, and the codec."""

    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise ContractError("ffprobe is required for VideoToolbox decode")
    result = subprocess.run(
        (
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,avg_frame_rate,width,height,color_range",
            "-of",
            "json",
            str(source),
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise ContractError(result.stderr.strip() or f"could not probe video source: {source}")
    try:
        stream = json.loads(result.stdout)["streams"][0]
        numerator, denominator = stream["avg_frame_rate"].split("/", 1)
        fps = float(Fraction(int(numerator), int(denominator)))
        width, height = int(stream["width"]), int(stream["height"])
    except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise ContractError("ffprobe did not return valid CFR video metadata") from exc
    if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        raise ContractError("ffprobe returned invalid video geometry or FPS")
    return fps, width, height, stream.get("color_range") == "pc", str(stream.get("codec_name"))


def _any_of(ticks: Sequence[int]) -> str:
    """An ffmpeg expression that is true for these picture times. ffmpeg refuses a long flat sum, so halve it."""

    if len(ticks) == 1:
        return f"eq(pts\\,{ticks[0]})"
    middle = len(ticks) // 2
    return f"if(lt(pts\\,{ticks[middle]})\\,{_any_of(ticks[:middle])}\\,{_any_of(ticks[middle:])})"


def _seek_groups(indices: Sequence[int], fps: float) -> tuple[tuple[int, ...], ...]:
    """Keep dense samples in one decode, but seek over long broadcast gaps."""

    max_gap = max(1, round(fps * _VIDEOTOOLBOX_MAX_LINEAR_GAP_MS / 1_000))
    groups: list[list[int]] = []
    for index in indices:
        if not groups or index - groups[-1][-1] > max_gap:
            groups.append([index])
        else:
            groups[-1].append(index)
    return tuple(tuple(group) for group in groups)


def _parts(group: tuple[int, ...], fps: float) -> list[tuple[int, ...]]:
    """Cut a long run of samples into parts that can be decoded at the same time."""

    length = max(1, round(fps * _PART_MS / 1_000))
    parts: dict[int, list[int]] = {}
    for index in group:
        parts.setdefault((index - group[0]) // length, []).append(index)
    return [tuple(part) for part in parts.values()]


@dataclass(frozen=True)
class _PictureTimes:
    """When a recording shows each of its pictures, in ticks of its own clock."""

    shown: Sequence[int]
    # The pictures that a decoder can start from, and how many of them to go back to land before a picture.
    keys: tuple[int, ...]
    keys_back: int
    tick: Fraction
    # Players and evidence clips count from the start of the file, OpenCV from the first video picture.
    start: Fraction
    first: int

    def nearest(self, plan: DecodePlan) -> tuple[int, ...]:
        return tuple(sorted({self._nearest(timestamp) for timestamp in plan.timestamps_ms}))

    def _nearest(self, timestamp_ms: int) -> int:
        wanted = (Fraction(timestamp_ms, 1_000) + self.start) / self.tick
        after = min(bisect_left(self.shown, wanted), len(self.shown) - 1)
        return after - 1 if after and wanted - self.shown[after - 1] < self.shown[after] - wanted else after

    def shown_ms(self, index: int) -> int:
        return max(0, round((self.shown[index] * self.tick - self.start) * 1_000))

    def after_first_ms(self, index: int) -> float:
        return float((self.shown[index] - self.first) * self.tick * 1_000)

    def keys_before(self, index: int) -> list[int]:
        """The last two key pictures up to this one, or the first picture of the recording."""

        until = bisect_right(self.keys, self.shown[max(0, index)])
        return [bisect_left(self.shown, key) for key in self.keys[max(0, until - 2) : until]] or [0]

    def seek_us(self, index: int) -> int:
        """Where to start decoding, in the whole microseconds that ffmpeg reads."""

        key = bisect_right(self.keys, self.shown[index]) - self.keys_back
        return max(0, math.ceil((self.keys[key] * self.tick - self.start) * 1_000_000)) if key >= 0 else 0


def _even_times(plan: DecodePlan, fps: float) -> _PictureTimes:
    count = max(plan.frame_indices(fps), default=0) + 1
    return _PictureTimes(range(count), (0,), 1, 1 / Fraction(str(fps)), Fraction(0), 0)


def _picture_times(source: str | Path) -> _PictureTimes:
    stat = Path(source).stat()
    return _read_picture_times(str(source), (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


@lru_cache(maxsize=2)
def _read_picture_times(source: str, _file_state: tuple[int, ...]) -> _PictureTimes:
    if not shutil.which("ffprobe"):
        raise ContractError("ffprobe is required to read when each picture is shown")
    probe = subprocess.run(
        ("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "packet=pts,flags:stream=time_base,start_pts:format=format_name,start_time", "-of", "csv", source),
        capture_output=True, text=True, check=False,
    )
    rows: dict[str, list[list[str]]] = {"packet": [], "stream": [], "format": []}
    for line in probe.stdout.splitlines():
        name, *values = line.split(",")
        if name in rows:
            rows[name].append(values)
    packets = [(int(pts), flags) for pts, flags, *_rest in rows["packet"] if pts != "N/A"]
    keys = [pts for pts, flags in packets if "K" in flags]
    # Pictures before the first key picture cannot be decoded. Those marked D are cut off by the file itself.
    decoded = [pts for pts, flags in packets if "D" not in flags and pts >= (keys or [pts])[0]]
    if probe.returncode or not decoded or not rows["stream"] or not rows["format"]:
        raise ContractError(
            "this recording does not say when each of its pictures is shown, so nothing in it can be timed; "
            "convert it to MP4 and analyze that file"
        )
    order = sorted(range(len(decoded)), key=decoded.__getitem__)
    if any(abs(place - rank) > _MAX_REORDER for rank, place in enumerate(order)):
        raise ContractError(
            "the clock inside this recording jumps back, so one time in it can mean two moments; "
            "convert it to MP4 and analyze that file"
        )
    tick, first = rows["stream"][0][:2]
    *format_name, start = rows["format"][0]
    return _PictureTimes(
        shown=tuple(dict.fromkeys(decoded[place] for place in order)),
        keys=tuple(sorted(keys)),
        # A transport stream has no list of its key pictures, so a seek to one can land just after it.
        keys_back=2 if "mpegts" in format_name else 1,
        tick=Fraction(tick),
        start=Fraction(start) if start != "N/A" else Fraction(0),
        first=int(first),
    )


def _clock(shown_ms: int) -> str:
    return f"{shown_ms // 60_000}:{shown_ms // 1_000 % 60:02d}"


class _PartDecoder:
    """One ffmpeg process whose frames are collected on a thread until they are asked for."""

    def __init__(self, command: Sequence[str], count: int, frame_size: int, lead_s: float, hardware: bool):
        self._count, self._frame_size, self._hardware = count, frame_size, hardware
        self._searched = 0
        self._limit_s = _NO_PICTURE_S + lead_s
        self._ready: queue.Queue[memoryview | Exception] = queue.Queue(_FRAMES_AHEAD)
        self._stopped = threading.Event()
        # A file, because ffmpeg waits when a pipe is full, and this one would be read only after the last picture.
        try:
            self._errors = tempfile.TemporaryFile()
        except OSError:  # A full disk costs the cause of a failure, not the decode.
            self._errors = open(os.devnull, "r+b", buffering=0)
        try:
            # Without an input of its own, ffmpeg takes keys typed in the terminal, which stops it in a background job.
            self._process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=self._errors
            )
        except BaseException:
            self._errors.close()
            raise
        try:
            self._thread = threading.Thread(target=self._collect, daemon=True)
            self._thread.start()
        except BaseException:
            with self._errors, self._process:
                self._process.kill()
            raise

    def frame(self, shown_ms: int) -> memoryview:
        """The next picture. The caller is never left waiting for a decoder that will not give one."""

        moment = f"at {_clock(shown_ms)} of the recording"
        # Empty looks are added up, not read from a clock: a clock goes on while this job and its decoder are paused.
        waited = 0.0
        while True:
            stuck = waited >= self._limit_s
            try:
                value = self._ready.get(block=not stuck, timeout=_LOOK_EVERY_S)
            except queue.Empty:
                if stuck:
                    raise (_HardwareFailed if self._hardware else ContractError)(
                        f"the video decoder stopped answering {moment}: it gave no picture for {waited:.0f} s"
                    )
                waited += _LOOK_EVERY_S
                if not self._lost_a_picture():
                    continue
                value = self._failure()
            if isinstance(value, ContractError):
                raise type(value)(f"{moment}: {value}")
            if isinstance(value, Exception):
                raise value
            return value

    def stop(self) -> None:
        self._stopped.set()
        self._process.kill()
        self._thread.join(_END_S)
        self._errors.close()

    def _collect(self) -> None:
        with self._process as process:
            try:
                last = self._read(process)
            except Exception as error:  # Nobody else sees this thread, so the reader must get every error.
                process.kill()
                last = error
            # Given before the process is waited for, which can take forever.
            self._put(last)

    def _read(self, process: subprocess.Popen) -> memoryview | ContractError:
        """Hand over every frame but the last, which waits for the exit code so a failed decoder never looks complete."""
        read = 0
        while read < self._count and (pixels := _read_exact(process.stdout, self._frame_size)) is not None:
            if self._lost_a_picture():  # This one may already stand in the place of the lost one.
                process.kill()
                return self._failure()
            read += 1
            if read < self._count:
                self._put(pixels)
        if process.wait() or self._lost_a_picture():
            return self._failure()
        if read != self._count:  # Any of the pictures may be missing, so those handed over may be wrong too.
            return ContractError(self._first_errors())
        return pixels

    def _lost_a_picture(self) -> bool:
        """Whether ffmpeg has reported a picture that the hardware did not decode. It does so before it gives a later one."""

        # Read first, because the other thread may look at the same time and move it on.
        searched = self._searched
        size = os.fstat(self._errors.fileno()).st_size
        if not self._hardware or size == searched:
            return False
        start = max(0, searched - max(map(len, _LOST_PICTURE)))
        self._searched = size
        reported = os.pread(self._errors.fileno(), size - start, start)
        return any(words in reported for words in _LOST_PICTURE)

    def _failure(self) -> ContractError:
        return (_HardwareFailed if self._hardware else ContractError)(self._first_errors())

    def _first_errors(self) -> str:
        return os.pread(self._errors.fileno(), _ERROR_BYTES, 0).decode("utf-8", errors="replace").strip() or _UNREAD_PICTURES

    def _put(self, value: memoryview | Exception) -> None:
        while not self._stopped.is_set():
            try:
                return self._ready.put(value, timeout=0.1)
            except queue.Full:
                continue


def _visit_videotoolbox(
    source: str | Path,
    plan: DecodePlan,
    visitor: Callable[[Frame], None],
    *,
    source_id: str | None,
) -> tuple[DecodeStats, float]:
    """Use VideoToolbox-backed Core Video frames, then one explicit host download.

    When the hardware fails, ffmpeg's software decoder reads every picture that was not handed over yet. It also reads the
    last one that was: a lost picture that nobody reported makes all later ones of its part move up, so that one differs.
    """

    started = time.perf_counter()
    fps, width, height, full_range, codec = _probe_video(source)
    if not plan.timestamps_ms:
        return (
            DecodeStats(
                0,
                0,
                0,
                0,
                backend="ffmpeg-probe",
                optimized=False,
                decode_ms=(time.perf_counter() - started) * 1_000,
                fallback_reason="no frames were planned, so hardware decode was not exercised",
            ),
            fps,
        )
    if codec not in _HARDWARE_CODECS:
        raise ContractError(f"{codec} video is not read with the hardware decoder")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ContractError("ffmpeg is required for VideoToolbox decode")
    times = _picture_times(source)
    indices = times.nearest(plan)
    frame_size = width * height * 3
    frames_read = copies = seeks = 0
    # Why software is used, and from when. The backend is saved with what is read from the pictures.
    fallback_reason: str | None = None
    backend = "ffmpeg-videotoolbox-corevideo"
    # What the hardware gave for the picture that software reads first, to compare the two.
    given: memoryview | None = None

    def start(group: tuple[int, ...]) -> _PartDecoder:
        # Pictures are chosen by their stored time, and only the first of two that share one.
        seek_us = times.seek_us(group[0])
        wanted = _any_of([times.shown[index] for index in group])
        selector = f"(isnan(prev_selected_pts)+gt(pts\\,prev_selected_pts))*{wanted}"
        hardware = fallback_reason is None
        if hardware:
            options, download = ("-hwaccel", "videotoolbox", "-hwaccel_output_format", "videotoolbox_vld"), "hwdownload,"
        else:
            # The hardware gives a picture as it is stored. Software would turn it as a player does, and squeeze full-range
            # colors.
            options, download = ("-noautorotate",), "scale=in_range=pc:out_range=pc," if full_range else ""
        command = (
            ffmpeg,
            "-v",
            "error",
            *options,
            "-copyts",
            "-ss",
            f"{seek_us}us",
            "-i",
            str(source),
            "-vf",
            f"select='{selector}',{download}format=nv12,format=rgb24",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            str(len(group)),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        )
        lead_s = float(times.shown[group[0]] * times.tick - times.start) - seek_us / 1_000_000
        return _PartDecoder(command, len(group), frame_size, lead_s, hardware)

    waiting = deque(part for group in _seek_groups(indices, fps) for part in _parts(group, fps))
    running: deque[tuple[tuple[int, ...], _PartDecoder]] = deque()
    try:
        while waiting or running:
            while waiting and len(running) < _DECODERS:
                group = waiting.popleft()
                running.append((group, start(group)))
            group, decoder = running[0]
            for place, frame_index in enumerate(group):
                shown_ms = times.shown_ms(frame_index)
                try:
                    pixels = decoder.frame(shown_ms)
                except _HardwareFailed as error:
                    fallback_reason = str(error)
                    backend += f", in software from {_clock(shown_ms)}"
                    given = pixels if place else None
                    waiting.extendleft(reversed([group[max(0, place - 1):], *(later for later, _decoder in list(running)[1:])]))
                    for _group, failed in running:
                        failed.stop()
                    running.clear()
                    break
                if given is not None:
                    if given != pixels:
                        raise ContractError(f"at {_clock(shown_ms)} of the recording: {_UNREAD_PICTURES}")
                    given = None
                    continue
                frame = Frame(
                    source_id=source_id or str(source),
                    timestamp_ms=shown_ms,
                    frame_index=frame_index,
                    width=width,
                    height=height,
                    pixels=pixels,
                    pixel_format="rgb24",
                    copy_count=1,
                )
                visitor(frame)
                frames_read += 1
                copies += frame.copy_count
            else:
                seeks += int(group[0] > 0)
                decoder.stop()
                running.popleft()
    except ContractError as error:
        raise DecodeStopped(str(error), backend) from error
    finally:
        for _group, decoder in running:
            decoder.stop()
    return (
        DecodeStats(
            planned_frames=len(indices),
            seeks=seeks,
            frames_read=frames_read,
            copies=copies,
            backend=backend,
            optimized=not fallback_reason,
            hardware_decode=not fallback_reason,
            decode_ms=(time.perf_counter() - started) * 1_000,
            fallback_reason=fallback_reason,
        ),
        fps,
    )


def _read_exact(stream, size: int) -> memoryview | None:
    buffer = bytearray(size)
    view = memoryview(buffer)
    offset = 0
    while offset < size:
        read = stream.readinto(view[offset:])
        if not read:
            return None
        offset += read
    return view
