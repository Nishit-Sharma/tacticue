from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from dataclasses import dataclass
from statistics import median
from pathlib import Path
from typing import Callable, Sequence

from ..artifacts import ArtifactReference, ArtifactStore, file_sha256, is_sha256
from .contract import ContractError
from .decode import probe_duration_ms


CLIP_SPEC_VERSION = "1.0"
# Containers round audio and video to different packet sizes, so a file can end up to one
# audio packet (46 ms at 22.05 kHz) after its last video frame.
_EDGE_SLACK_MS = 50
_MAX_FRAME_GAP_MS = 250


class ClipRefused(ContractError):
    """The source has no complete picture for this interval, so it cannot serve as evidence."""


@dataclass(frozen=True)
class ClipSpec:
    """A reproducible request for one evidence clip, independent of its encoding."""

    source_id: str
    source_sha256: str
    start_ms: int
    end_ms: int
    version: str = CLIP_SPEC_VERSION

    def __post_init__(self) -> None:
        if self.version != CLIP_SPEC_VERSION:
            raise ContractError(f"unsupported clip spec: {self.version}")
        if not self.source_id.strip():
            raise ContractError("clip source_id is required")
        if not is_sha256(self.source_sha256):
            raise ContractError("clip source_sha256 must be a SHA-256 hex digest")
        if self.start_ms < 0 or self.end_ms <= self.start_ms:
            raise ContractError("clip interval must be non-empty and ordered")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "source_id": self.source_id,
            "source_sha256": self.source_sha256,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
        }

    def to_bytes(self) -> bytes:
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")


def evidence_clip(
    *,
    source_id: str,
    source_sha256: str,
    timestamp_ms: int,
    interval_start_ms: int,
    interval_end_ms: int,
    before_ms: int = 3_000,
    after_ms: int = 4_000,
) -> ClipSpec:
    if timestamp_ms < interval_start_ms or timestamp_ms >= interval_end_ms:
        raise ContractError("evidence timestamp is outside its canonical interval")
    if before_ms < 0 or after_ms < 0:
        raise ContractError("clip padding must be non-negative")
    start = max(interval_start_ms, timestamp_ms - before_ms)
    end = min(interval_end_ms, timestamp_ms + after_ms)
    return ClipSpec(source_id, source_sha256, start, max(start + 1, end))


def store_clip_spec(store: ArtifactStore, spec: ClipSpec) -> ArtifactReference:
    reference = store.put_bytes(spec.to_bytes(), "application/vnd.wayfinder.clip+json")
    if reference.sha256 != spec.sha256:
        raise RuntimeError("artifact store changed the clip specification")
    return reference


Runner = Callable[..., subprocess.CompletedProcess]


def regenerate_clip(
    spec: ClipSpec,
    source_path: Path | str,
    store: ArtifactStore,
    *,
    ffmpeg: str = "ffmpeg",
    runner: Runner = subprocess.run,
    verified_source_sha256: str | None = None,
) -> ArtifactReference:
    """Materialize and content-address a clip after verifying the source bytes."""

    source = Path(source_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    source_sha256 = verified_source_sha256 or file_sha256(source)
    if source_sha256 != spec.source_sha256:
        raise ContractError("clip source content does not match the recorded fingerprint")
    if spec.end_ms > probe_duration_ms(source):
        raise ClipRefused("clip interval exceeds source duration")

    # Cut on the source's own frame times. Relative output durations and frame-rate resampling
    # both round to whole frames, which can pull in a frame from outside the interval.
    seconds = "round(t*1000000)/1000000"
    start, end = f"{spec.start_ms / 1_000:.3f}", f"{spec.end_ms / 1_000:.3f}"
    video_filter = (
        f"select='gte({seconds},{start})*lt({seconds},{end})',"
        f"settb=1/90000,setpts=PTS-{spec.start_ms * 90}"
    )
    audio_filter = f"atrim=start={start}:end={end},asetpts=PTS-{start}/TB"
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "evidence.mp4"
        command: Sequence[str] = (
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-copyts",
            "-start_at_zero",
            "-ss",
            start,
            # Only bounds how much is read; the filters above decide what is kept.
            "-t",
            f"{(spec.end_ms - spec.start_ms) / 1_000 + 1:.3f}",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            video_filter,
            "-af",
            audio_filter,
            "-fps_mode",
            "passthrough",
            "-enc_time_base:v",
            "1/90000",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            "-y",
            str(output),
        )
        runner(command, check=True)
        if not output.is_file():
            raise RuntimeError("ffmpeg completed without producing a clip")
        _require_video_coverage(_decoded_frame_times_ms(output), spec.end_ms - spec.start_ms)
        return store.put_file(output, "video/mp4")


def _decoded_frame_times_ms(path: Path) -> list[float]:
    probe = subprocess.run(
        ("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=best_effort_timestamp_time", "-of", "json", str(path)),
        capture_output=True, text=True, check=False,
    )
    try:
        times = sorted(
            float(frame["best_effort_timestamp_time"]) * 1_000
            for frame in json.loads(probe.stdout)["frames"]
        )
    except (KeyError, TypeError, ValueError):
        times = []
    if probe.returncode or not times:
        raise ClipRefused("encoded evidence clip has no decodable video frames")
    return times


def _require_video_coverage(times_ms: Sequence[float], duration_ms: int) -> None:
    """Refuse a span the source shows no picture for, such as audio outlasting video."""

    gaps = [right - left for left, right in zip(times_ms, times_ms[1:])]
    if (
        not gaps
        or max(gaps) > _MAX_FRAME_GAP_MS
        or max(times_ms[0], duration_ms - times_ms[-1]) > median(gaps) + _EDGE_SLACK_MS
    ):
        raise ClipRefused("source video does not cover the requested clip interval")
