from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from ..artifacts import ArtifactReference, ArtifactStore
from .contract import ContractError


CLIP_SPEC_VERSION = "1.0"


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
        if len(self.source_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in self.source_sha256.lower()
        ):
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
) -> ArtifactReference:
    """Materialize and content-address a clip after verifying the source bytes."""

    source = Path(source_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if _file_sha256(source) != spec.source_sha256:
        raise ContractError("clip source content does not match the recorded fingerprint")

    duration_seconds = (spec.end_ms - spec.start_ms) / 1_000
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "evidence.mkv"
        command: Sequence[str] = (
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{spec.start_ms / 1_000:.3f}",
            "-i",
            str(source),
            "-t",
            f"{duration_seconds:.3f}",
            "-map",
            "0:v:0?",
            "-map",
            "0:a:0?",
            "-c",
            "copy",
            "-y",
            str(output),
        )
        runner(command, check=True)
        if not output.is_file():
            raise RuntimeError("ffmpeg completed without producing a clip")
        return store.put_file(output, "video/x-matroska")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
