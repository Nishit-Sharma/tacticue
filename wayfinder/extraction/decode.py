from __future__ import annotations

import json
import math
import platform
import queue
import shutil
import subprocess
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
# Decoding is slower than reading the frames, and one decoder leaves half of the video hardware idle.
_DECODERS = 2
_PART_MS = 30_000
# A decoder that is ahead waits here. One 1080p frame is 6 MB.
_FRAMES_AHEAD = 32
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
        last = decoding_from = None
        # Only a file says where its key pictures are.
        may_read_on = capture_factory is None and fps > 0
        for frame_index in indices:
            pixels = None
            key = times.opencv_key(frame_index, fps) if may_read_on else None
            if may_read_on and key == decoding_from:
                pixels = _read_on(capture, range(last + 1, frame_index + 1), times)
                may_read_on = pixels is not None
            if pixels is None:
                pixels, straight = _read_picture(capture, frame_index, times, fps)
                decoding_from = key if straight else None
                seeks += 1
            last = frame_index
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


def _read_on(capture, places: Iterable[int], times: _PictureTimes) -> object | None:
    """Read on to the last of these pictures, or give None when one on the way is missing: the file is damaged then.

    What a decoder makes of a damaged file depends on the key picture it started from. So read on only from the one
    that a seek would start from, and never after a miss.
    """

    for place in places:
        if not (capture.grab() and _is_at(capture, times.after_first_ms(place))):
            return None
    ok, pixels = capture.retrieve()
    return pixels if ok else None


def _is_at(capture, due_ms: float) -> bool:
    return abs(capture.get(_POS_MSEC) - due_ms) <= _SAME_TIME_MS


def _read_picture(capture, index: int, times: _PictureTimes, fps: float) -> tuple[object, bool]:
    """Read one picture with OpenCV, which seeks to a key picture and counts on from there at an even rate.

    Where pictures are missing it lands beside the wanted one. Start further back then, and read on.
    Also say whether the first seek landed on it.
    """

    due_ms, back = times.after_first_ms(index), 0
    number = times.opencv_number(index, fps)
    while True:
        start = max(0, number - back)
        if not capture.set(_POS_FRAMES, start):
            raise ContractError(f"decoder could not seek to frame {start}")
        ok, pixels = capture.read()
        if back == 0 and not (ok and _is_at(capture, due_ms)):
            # Without a gap since the key pictures it can start from, OpenCV only misses in a damaged file.
            if all(number - times.opencv_number(key, fps) == index - key for key in times.keys_before(index - _OPENCV_LEAD)):
                raise ContractError(_UNREAD_PICTURES)
        while ok and capture.get(_POS_MSEC) < due_ms - _SAME_TIME_MS:
            ok, pixels = capture.read()
        if ok and _is_at(capture, due_ms):
            return pixels, back == 0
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


def _probe_video(source: str | Path) -> tuple[float, int, int]:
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
            "stream=avg_frame_rate,width,height",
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
    return fps, width, height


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

    def opencv_number(self, index: int, fps: float) -> int:
        """OpenCV's number for a picture: it counts as if the recording had no gaps."""

        return round(self.after_first_ms(index) * fps / 1000)

    def opencv_key(self, index: int, fps: float) -> int:
        """The key picture that OpenCV starts from to read this one."""

        start = self.first + round((self.opencv_number(index, fps) - _OPENCV_LEAD) / fps / float(self.tick))
        until = bisect_right(self.keys, start)
        return self.keys[until - 1] if until else self.first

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


class _PartDecoder:
    """One ffmpeg process whose frames are collected on a thread until they are asked for."""

    def __init__(self, command: Sequence[str], count: int, frame_size: int):
        self._count, self._frame_size = count, frame_size
        self._ready: queue.Queue[memoryview | Exception] = queue.Queue(_FRAMES_AHEAD)
        self._stopped = threading.Event()
        self._process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            self._thread = threading.Thread(target=self._collect, daemon=True)
            self._thread.start()
        except BaseException:
            with self._process:
                self._process.kill()
            raise

    def frame(self) -> memoryview:
        value = self._ready.get()
        if isinstance(value, Exception):
            raise value
        return value

    def stop(self) -> None:
        self._stopped.set()
        self._process.kill()
        self._thread.join()

    def _collect(self) -> None:
        with self._process as process:
            try:
                last = self._read(process)
            except Exception as error:  # Nobody else sees this thread, so the reader must get every error.
                process.kill()
                last = error
        self._put(last)

    def _read(self, process: subprocess.Popen) -> memoryview | ContractError:
        """Hand over every frame but the last, which waits for the exit code so a failed decoder never looks complete."""
        read = 0
        while read < self._count and (pixels := _read_exact(process.stdout, self._frame_size)) is not None:
            read += 1
            if read < self._count:
                self._put(pixels)
        stderr = process.stderr.read().decode("utf-8", errors="replace").strip()
        if process.wait() or read != self._count:
            return ContractError(stderr or _UNREAD_PICTURES)
        return pixels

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
    """Use VideoToolbox-backed Core Video frames, then one explicit host download."""

    started = time.perf_counter()
    fps, width, height = _probe_video(source)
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
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ContractError("ffmpeg is required for VideoToolbox decode")
    times = _picture_times(source)
    indices = times.nearest(plan)
    frame_size = width * height * 3
    frames_read = copies = seeks = 0

    def start(group: tuple[int, ...]) -> _PartDecoder:
        # Pictures are chosen by their stored time, and only the first of two that share one.
        wanted = _any_of([times.shown[index] for index in group])
        selector = f"(isnan(prev_selected_pts)+gt(pts\\,prev_selected_pts))*{wanted}"
        command = (
            ffmpeg,
            "-v",
            "error",
            "-hwaccel",
            "videotoolbox",
            "-hwaccel_output_format",
            "videotoolbox_vld",
            "-copyts",
            "-ss",
            f"{times.seek_us(group[0])}us",
            "-i",
            str(source),
            "-vf",
            f"select='{selector}',hwdownload,format=nv12,format=rgb24",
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
        return _PartDecoder(command, len(group), frame_size)

    waiting = deque(part for group in _seek_groups(indices, fps) for part in _parts(group, fps))
    running: deque[tuple[tuple[int, ...], _PartDecoder]] = deque()
    try:
        while waiting or running:
            while waiting and len(running) < _DECODERS:
                group = waiting.popleft()
                running.append((group, start(group)))
            group, decoder = running[0]
            for frame_index in group:
                frame = Frame(
                    source_id=source_id or str(source),
                    timestamp_ms=times.shown_ms(frame_index),
                    frame_index=frame_index,
                    width=width,
                    height=height,
                    pixels=decoder.frame(),
                    pixel_format="rgb24",
                    copy_count=1,
                )
                visitor(frame)
                frames_read += 1
                copies += frame.copy_count
            seeks += int(group[0] > 0)
            running.popleft()
    finally:
        for _group, decoder in running:
            decoder.stop()
    return (
        DecodeStats(
            planned_frames=len(indices),
            seeks=seeks,
            frames_read=frames_read,
            copies=copies,
            backend="ffmpeg-videotoolbox-corevideo",
            optimized=True,
            hardware_decode=True,
            decode_ms=(time.perf_counter() - started) * 1_000,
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
