from __future__ import annotations

import json
import math
import platform
import shutil
import subprocess
import time
from dataclasses import dataclass
from fractions import Fraction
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
    """Decode planned CFR frames, preferring verified VideoToolbox on Apple hosts."""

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
    """Visit planned CFR frames without retaining them in the decoder."""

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
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(source),
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        frames = json.loads(result.stdout)["frames"]
        end_ms = round(
            max(float(frame["best_effort_timestamp_time"]) for frame in frames) * 1_000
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
        indices = plan.frame_indices(fps)
        seeks = reads = copies = 0
        for frame_index in indices:
            if not capture.set(_POS_FRAMES, frame_index):
                raise ContractError(f"decoder could not seek to frame {frame_index}")
            seeks += 1
            ok, pixels = capture.read()
            reads += 1
            if not ok:
                raise ContractError(f"decoder could not read planned frame {frame_index}")
            planned_timestamp_ms = frame_index * 1000 / fps
            observed_timestamp_ms = float(capture.get(_POS_MSEC))
            if not math.isfinite(observed_timestamp_ms) or abs(
                observed_timestamp_ms - planned_timestamp_ms
            ) > 1000 / fps:
                raise ContractError(
                    f"decoder timestamp for frame {frame_index} is outside one source frame"
                )
            frame = Frame(
                source_id=source_id or str(source),
                timestamp_ms=round(observed_timestamp_ms),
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


def _ffmpeg_select_expression(indices: Sequence[int]) -> str:
    clauses = []
    offset = 0
    while offset < len(indices):
        start = indices[offset]
        if offset + 2 < len(indices):
            step = indices[offset + 1] - start
            end = offset + 2
            while end < len(indices) and indices[end] - indices[end - 1] == step:
                end += 1
            if step > 0 and end - offset >= 3:
                clauses.append(
                    f"between(n\\,{start}\\,{indices[end - 1]})"
                    f"*not(mod(n-{start}\\,{step}))"
                )
                offset = end
                continue
        clauses.append(f"eq(n\\,{start})")
        offset += 1
    return "+".join(clauses)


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
    indices = plan.frame_indices(fps)
    if not indices:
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
    frame_size = width * height * 3
    frames_read = copies = seeks = 0
    for group in _seek_groups(indices, fps):
        first_index = group[0]
        selector = _ffmpeg_select_expression(
            tuple(index - first_index for index in group)
        )
        command = (
            ffmpeg,
            "-v",
            "error",
            "-hwaccel",
            "videotoolbox",
            "-hwaccel_output_format",
            "videotoolbox_vld",
            "-ss",
            f"{first_index / fps:.9f}",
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
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if process.stdout is None or process.stderr is None:
            process.kill()
            raise ContractError("ffmpeg pipes were not created")
        group_read = 0
        try:
            for frame_index in group:
                pixels = _read_exact(process.stdout, frame_size)
                if pixels is None:
                    break
                frame = Frame(
                    source_id=source_id or str(source),
                    timestamp_ms=round(frame_index * 1_000 / fps),
                    frame_index=frame_index,
                    width=width,
                    height=height,
                    pixels=pixels,
                    pixel_format="rgb24",
                    copy_count=1,
                )
                visitor(frame)
                frames_read += 1
                group_read += 1
                copies += frame.copy_count
        except BaseException:
            process.kill()
            process.stdout.close()
            process.stderr.close()
            process.wait()
            raise
        stderr = process.stderr.read().decode("utf-8", errors="replace").strip()
        process.stdout.close()
        process.stderr.close()
        returncode = process.wait()
        if returncode or group_read != len(group):
            raise ContractError(
                stderr
                or f"VideoToolbox returned {group_read} of {len(group)} planned frames"
            )
        seeks += int(first_index > 0)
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
