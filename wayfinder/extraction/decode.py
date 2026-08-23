from __future__ import annotations

import math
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
) -> DecodeResult:
    """Seek directly to planned constant-frame-rate timestamps and decode only them."""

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
        frames = []
        seeks = reads = 0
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
            frames.append(
                Frame(
                    source_id=source_id or str(source),
                    timestamp_ms=round(observed_timestamp_ms),
                    frame_index=frame_index,
                    width=width,
                    height=height,
                    pixels=pixels,
                    pixel_format="bgr24",
                    copy_count=0,
                )
            )
        return DecodeResult(
            frames=tuple(frames),
            stats=DecodeStats(
                planned_frames=len(indices),
                seeks=seeks,
                frames_read=reads,
                copies=sum(frame.copy_count for frame in frames),
            ),
            fps=fps,
        )
    finally:
        capture.release()
