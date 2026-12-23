from __future__ import annotations

import errno
import hashlib
import json
import mimetypes
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy import select

from .artifacts import ArtifactReference, ArtifactStore, OtherContentError
from .domain import Artifact, Source
from .jobs import JobRunner
from .store import WayfinderStore


_REMOTE_HOSTS = ("youtube.com", "youtu.be", "twitch.tv")
_NOT_THERE = "There is no file {} at this place. If the recording was moved, add it again from its new place."
# What a run says when the app's own copy is gone and the same recording cannot be had again.
_CHANGED = ("This recording has changed since the app read it, and the app's own copy of it is missing. Put the original file back, "
            "or save the changed one under another name and add that.")
_OTHER_DOWNLOAD = ("The app's copy of this video is missing, and the video it downloaded again is not the same file, so nothing was "
                   "changed. Put the app's missing files back, or download the video yourself and add that file.")
_NOT_DOWNLOADED = ("The app's copy of this video is missing, and it could not be downloaded again. Check the internet connection and "
                   "that the video is still online, then run it again.")


class InputValidationError(ValueError):
    pass


@dataclass(frozen=True)
class IngestResult:
    input_value: str
    job_key: str
    total_stages: int
    source_id: int
    content_sha256: str
    artifact_relative_path: str
    target_team_hint: Optional[str]
    resumed: bool


@dataclass(frozen=True)
class InputError:
    input_value: str
    error: str


@dataclass(frozen=True)
class BulkIngestResult:
    results: list[IngestResult]
    errors: list[InputError]

    @property
    def total(self) -> int:
        return len(self.results) + len(self.errors)


Probe = Callable[[str], Mapping[str, Any]]
Download = Callable[[str, Path, Mapping[str, Any]], Path]


class Ingestor:
    def __init__(
        self,
        *,
        store: WayfinderStore,
        artifacts: ArtifactStore,
        probe: Optional[Probe] = None,
        download: Optional[Download] = None,
    ):
        self.store = store
        self.artifacts = artifacts
        self.runner = JobRunner(store, artifacts)
        self.probe = probe or _probe_remote
        self.download = download or _download_remote

    def ingest(
        self,
        input_value: str | Path,
        *,
        target_team_hint: Optional[str] = None,
        job_key: Optional[str] = None,
    ) -> IngestResult:
        kind, locator = validate_input(input_value)
        with self.store.process_lock("acquire", f"{kind}:{locator}"):
            acquire_key = _input_idempotency_key(kind, locator)
            self.store.reset_abandoned_acquisition(acquire_key, f"source-probe:{_digest(locator)}")
            return self._ingest_locked(input_value, target_team_hint=target_team_hint, job_key=job_key)

    def _ingest_locked(
        self,
        input_value: str | Path,
        *,
        target_team_hint: Optional[str] = None,
        job_key: Optional[str] = None,
    ) -> IngestResult:
        kind, locator = validate_input(input_value)
        hint = _clean_hint(target_team_hint)
        key = job_key or f"ingest:{_digest(locator)}"
        idempotency_key = _input_idempotency_key(kind, locator)
        probe_metadata: dict[str, Any] = {}

        if kind == "remote_url":
            save = lambda values: self.artifacts.put_bytes(json.dumps(dict(values), sort_keys=True).encode("utf-8"), "application/json")
            probe_stage = self.runner.run_stage(
                job_key=key,
                stage_key="source_probe",
                idempotency_key=f"source-probe:{_digest(locator)}",
                operation=lambda: save(self.probe(locator)),
                remake=lambda _saved: save(self._saved_probe(locator) or _had_again(lambda: self.probe(locator))),
                input_json={"locator": locator},
            )
            probe_reference = ArtifactReference(
                probe_stage.artifact.sha256,
                probe_stage.artifact.relative_path,
                probe_stage.artifact.size_bytes,
                probe_stage.artifact.media_type,
            )
            probe_metadata.update(
                json.loads(self.artifacts.resolve(probe_reference).read_text(encoding="utf-8"))
            )

        def acquire(expected: str | None = None) -> ArtifactReference:
            if kind == "local_file":
                path = Path(locator)
                return self.artifacts.put_file(path, mimetypes.guess_type(path.name)[0], expected=expected)

            with tempfile.TemporaryDirectory(dir=self.artifacts.root) as directory:
                staging = Path(directory).resolve()
                downloaded = self.download(locator, staging, probe_metadata).expanduser().resolve()
                if staging not in downloaded.parents or not downloaded.is_file():
                    raise InputValidationError(
                        "downloader returned a path outside its staging directory"
                    )
                return self.artifacts.put_file(
                    downloaded, mimetypes.guess_type(downloaded.name)[0] or "video/mp4", expected=expected
                )

        def acquire_again(saved: Artifact) -> ArtifactReference:
            try:
                return acquire(saved.sha256) if kind == "local_file" else _had_again(lambda: acquire(saved.sha256))
            except OtherContentError as error:
                raise InputValidationError(_CHANGED if kind == "local_file" else _OTHER_DOWNLOAD) from error

        stage = self.runner.run_stage(
            job_key=key,
            stage_key="source_acquire",
            idempotency_key=idempotency_key,
            operation=acquire,
            remake=acquire_again,
            input_json={"kind": kind, "locator": locator, "target_team_hint": hint},
        )
        duration_ms = _duration_ms(probe_metadata)
        with self.store.process_lock("source-metadata", stage.artifact.sha256):
            source, _created = self.store.get_or_create_source(
                kind=kind,
                locator=locator,
                content_sha256=stage.artifact.sha256,
                duration_ms=duration_ms,
                metadata_json={
                    "artifact_relative_path": stage.artifact.relative_path,
                    "probes": (
                        [{"locator": locator, "values": probe_metadata}]
                        if probe_metadata
                        else []
                    ),
                    "target_team_hints": [hint] if hint else [],
                },
            )
        return IngestResult(
            input_value=str(input_value),
            job_key=key,
            total_stages=2 if kind == "remote_url" else 1,
            source_id=source.id,
            content_sha256=stage.artifact.sha256,
            artifact_relative_path=stage.artifact.relative_path,
            target_team_hint=hint,
            resumed=stage.resumed,
        )

    def _saved_probe(self, locator: str) -> Mapping[str, Any] | None:
        """What was known of this video when it was downloaded."""

        with self.store.session() as session:
            return next((row["values"] for saved in session.scalars(select(Source.metadata_json))
                         for row in saved.get("probes") or () if row["locator"] == locator), None)

    def ingest_many(
        self,
        inputs: Iterable[str | Path],
        *,
        target_team_hint: Optional[str] = None,
    ) -> BulkIngestResult:
        results: list[IngestResult] = []
        errors: list[InputError] = []
        for value in inputs:
            text = str(value).strip()
            if not text:
                continue
            try:
                results.append(
                    self.ingest(
                        text,
                        target_team_hint=target_team_hint,
                    )
                )
            except (InputValidationError, OSError, RuntimeError, ValueError) as error:
                errors.append(InputError(text, str(error)))
        return BulkIngestResult(results, errors)

    def progress(self, result: IngestResult):
        return self.runner.progress(result.job_key, result.total_stages)


def _had_again(fetch: Callable[[], Any]) -> Any:
    try:
        return fetch()
    except (InputValidationError, OtherContentError):
        raise
    except Exception as error:  # The downloader has errors of its own, whose words name its options.
        if getattr(error, "errno", None) in (errno.ENOSPC, errno.EDQUOT):
            raise
        raise InputValidationError(_NOT_DOWNLOADED) from error


def recording_path(store: WayfinderStore, artifacts: ArtifactStore, source: str, sha256: str) -> str:
    """Where to read a recording that the app has read before: its own place, or the app's copy when it has left that."""

    if source.startswith(("http://", "https://")):
        return source
    with store.session() as session:
        saved = session.scalar(select(Artifact).where(Artifact.sha256 == sha256))
    copy = saved and artifacts.resolve(ArtifactReference(saved.sha256, saved.relative_path, saved.size_bytes, saved.media_type))
    # Another file can have taken its place.
    if Path(source).is_file() and (saved is None or Path(source).stat().st_size == saved.size_bytes):
        return source
    if copy is None or not copy.is_file():
        raise ValueError("The recording is no longer where it was, and the app has no copy of it. Add it again from its new place.")
    return str(copy)


def validate_input(input_value: str | Path) -> tuple[str, str]:
    value = str(input_value).strip()
    if not value or "\x00" in value:
        raise InputValidationError("source input is empty or contains a null byte")
    parsed = urlsplit(value)
    if parsed.scheme:
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise InputValidationError("only HTTP(S) YouTube and Twitch URLs are supported")
        if parsed.username or parsed.password:
            raise InputValidationError("source URLs cannot contain credentials")
        host = parsed.hostname.rstrip(".").lower()
        if not any(host == allowed or host.endswith(f".{allowed}") for allowed in _REMOTE_HOSTS):
            raise InputValidationError("only YouTube and Twitch URLs are supported")
        normalized = urlunsplit(
            (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path, parsed.query, "")
        )
        return "remote_url", normalized

    try:
        path = Path(value).expanduser().resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError) as error:
        raise InputValidationError(_NOT_THERE.format(Path(value).name)) from error
    if not path.is_file():
        raise InputValidationError("local source must be a regular file")
    return "local_file", str(path)


def _input_idempotency_key(kind: str, locator: str) -> str:
    if kind == "local_file":
        # ponytail: stat avoids rehashing huge cached VODs; add an explicit refresh mode if
        # callers start mutating files in place while preserving size and mtime.
        stat = Path(locator).stat()
        version = f"{locator}:{stat.st_size}:{stat.st_mtime_ns}"
    else:
        version = locator
    return f"source-acquire:{_digest(version)}"


def _clean_hint(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = " ".join(value.split())
    if not cleaned:
        return None
    if len(cleaned) > 128:
        raise InputValidationError("Target Team hint must be 128 characters or fewer")
    return cleaned


def _duration_ms(metadata: Mapping[str, Any]) -> Optional[int]:
    duration = metadata.get("duration")
    if isinstance(duration, (int, float)) and duration >= 0:
        return round(duration * 1000)
    return None


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _probe_remote(url: str) -> Mapping[str, Any]:
    import yt_dlp

    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    return {
        key: info.get(key)
        for key in ("id", "title", "duration", "extractor", "webpage_url")
        if info.get(key) is not None
    }


def _download_remote(url: str, staging: Path, _metadata: Mapping[str, Any]) -> Path:
    import yt_dlp

    options = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": str(staging / "%(id).100B.%(ext)s"),
        "restrictfilenames": True,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
        requested = info.get("requested_downloads") or []
        candidates = [entry.get("filepath") for entry in requested if entry.get("filepath")]
        candidates.append(ydl.prepare_filename(info))
    for candidate in candidates:
        path = Path(candidate)
        merged = path.with_suffix(".mp4")
        if merged.exists():
            return merged
        if path.exists():
            return path
    raise RuntimeError("yt-dlp did not produce a video file")
