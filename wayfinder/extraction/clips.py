from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

from ..artifacts import ArtifactReference, ArtifactStore, file_sha256, is_sha256
from .contract import ContractError
from .decode import probe_duration_ms


CLIP_SPEC_VERSION = "1.0"
# A recording's stated end can be up to one audio packet (46 ms at 22.05 kHz) after its last picture,
# so a request may run that far past the video. The clip never claims this time.
_EDGE_SLACK_MS = 50
# A picture held longer than this is treated as missing footage.
_MAX_FRAME_GAP_MS = 250
# Pictures of a recording at the wanted rate can come this much early, because some files round their times.
_RATE_SLACK_S = 0.001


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


@dataclass(frozen=True)
class EvidenceClip(ArtifactReference):
    """A stored clip and the source time its pictures cover, which can be shorter than the request."""

    start_ms: int = 0
    end_ms: int = 0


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
    max_height: int | None = None,
    max_rate: int | None = None,
    timeout_s: float | None = None,
) -> EvidenceClip:
    """Materialize and content-address a clip after verifying the source bytes.

    The clip holds the source frames that start inside [start_ms, end_ms) on the millisecond clock every
    extractor uses. A picture already on screen at start_ms belongs to the footage before the request, which
    may be a replay or another Round, so it is left out and the clip starts with the next frame.

    max_height and max_rate make a clip smaller than its source, never larger. timeout_s limits each run of the video tools.
    """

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
    frame_ms = "round(t*1000)"
    start, end = f"{spec.start_ms / 1_000:.3f}", f"{spec.end_ms / 1_000:.3f}"
    fewer = "" if max_rate is None else (
        f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{1 / max_rate - _RATE_SLACK_S:.6f})',")
    smaller = "" if max_height is None else f"scale=-2:'min({max_height},trunc(ih/2)*2)',"
    video_filter = (
        f"select='gte({frame_ms},{spec.start_ms})*lt({frame_ms},{spec.end_ms})',{fewer}{smaller}"
        f"settb=1/90000,setpts='max(PTS-{spec.start_ms * 90},0)'"
    )
    audio_filter = f"atrim=start={start}:end={end},asetpts=PTS-{start}/TB"
    with tempfile.TemporaryDirectory() as directory:
        output, following = Path(directory) / "evidence.mp4", Path(directory) / "following.txt"
        command: Sequence[str] = (
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-copyts",
            "-start_at_zero",
            # A frame that rounds up to start_ms begins just before it.
            "-ss",
            f"{max(0, spec.start_ms - 1) / 1_000:.3f}",
            # Only bounds how much is read; the filters above decide what is kept.
            "-t",
            f"{(spec.end_ms - spec.start_ms) / 1_000 + 1:.3f}",
            "-i",
            str(source),
            # The same pass lists the first source picture after the request, if there is one.
            "-map",
            "0:v:0",
            "-vf",
            f"select='gte({frame_ms},{spec.end_ms})'",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "1",
            "-f",
            "framecrc",
            str(following),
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
        runner(command, check=True, **({} if timeout_s is None else {"timeout": timeout_s}))
        if not output.is_file():
            raise RuntimeError("ffmpeg completed without producing a clip")
        replaced = following.is_file() and any(not row.startswith("#") for row in following.read_text().splitlines())
        start_ms, end_ms = _picture_span_ms(output, spec, source, ffmpeg, replaced, timeout_s)
        return EvidenceClip(**asdict(store.put_file(output, "video/mp4")), start_ms=start_ms, end_ms=end_ms)


def _shown_until_ms(source: Path, picture_ms: float, ffmpeg: str, timeout_s: float | None) -> float:
    """When the source replaces the picture it shows from picture_ms, or stops showing it if that is its last one."""
    result = subprocess.run(
        (ffmpeg, "-v", "error", "-copyts", "-start_at_zero", "-ss", f"{max(0, picture_ms - 2) / 1_000:.3f}",
         "-i", str(source), "-map", "0:v:0", "-vf", f"select='gte(t*1000,{picture_ms - 1:.3f})',settb=1/90000",
         "-fps_mode", "passthrough", "-enc_time_base:v", "1/90000", "-frames:v", "2", "-f", "framecrc", "-"),
        capture_output=True, text=True, check=False, timeout=timeout_s,
    )
    # Each row holds stream, decode time, presentation time and duration.
    rows = [[int(value) for value in line.split(",")[2:4]] for line in result.stdout.splitlines() if not line.startswith("#")]
    if result.returncode or not rows:
        raise ContractError("source video could not be read at the end of its evidence clip")
    return (rows[1][0] if len(rows) > 1 else sum(rows[0])) / 90


def _picture_span_ms(
    path: Path, spec: ClipSpec, source: Path, ffmpeg: str, replaced: bool, timeout_s: float | None
) -> tuple[int, int]:
    """Source time the encoded pictures are on screen: the first frame until the last one stops being shown.

    replaced means the source shows a later picture, so the last one stays on screen for the whole request.
    Refuses a clip whose pictures leave part of the request blank, such as audio outlasting video.
    """
    probe = subprocess.run(
        ("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=best_effort_timestamp_time", "-of", "json", str(path)),
        capture_output=True, text=True, check=False, timeout=timeout_s,
    )
    try:
        times = sorted(spec.start_ms + float(frame["best_effort_timestamp_time"]) * 1_000
                       for frame in json.loads(probe.stdout)["frames"])
    except (KeyError, TypeError, ValueError):
        times = []
    if probe.returncode or not times:
        raise ClipRefused("encoded evidence clip has no decodable video frames")
    end = spec.end_ms
    # The clip cannot say how long its last picture is held: an encoder may repeat an earlier duration.
    shown_until = end if replaced else _shown_until_ms(source, times[-1], ffmpeg, timeout_s)
    end = min(end, round(min(shown_until, times[-1] + _MAX_FRAME_GAP_MS)))
    if (
        max(right - left for left, right in zip([spec.start_ms, *times], times)) > _MAX_FRAME_GAP_MS
        or spec.end_ms - end > _EDGE_SLACK_MS
    ):
        raise ClipRefused("source video does not cover the requested clip interval")
    start = round(times[0])
    return start, max(start + 1, end)
