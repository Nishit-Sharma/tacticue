"""Clips that are cut when somebody opens a moment of the report. A run cuts nothing for them.

Any stretch of a recording can be asked for. Its clip is kept, so only the first opening has to wait for it."""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any, Mapping

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from wayfinder.artifacts import ArtifactReference, ArtifactStore, VerifiedFile, file_sha256
from wayfinder.domain import Artifact, Source, SourceEvidence, StageRun
from wayfinder.extraction.clips import ClipRefused, ClipSpec, regenerate_clip
from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.decode import probe_duration_ms
from wayfinder.jobs import JobRunner
from wayfinder.store import WayfinderStore

logger = logging.getLogger(__name__)

LONGEST_MS = 15_000
STAGE_KEY = "opened_clip"
# Somebody waits for it, so the video tool gets less time than in a run.
_TIMEOUT_S = 30
# So many are cut at a time. The same stretch always waits in the same line, so it is cut once.
_LINES = 2


class NoClip(ValueError):
    """Why there is no clip, in words for the page."""


class OpenedClips:
    def __init__(self, store: WayfinderStore, artifacts: ArtifactStore, look: Mapping[str, Any]) -> None:
        """look is how large a clip is, and how many pictures a second it has."""

        self._store, self._artifacts, self._look = store, artifacts, dict(look)
        self._runner = JobRunner(store, artifacts)
        # Reading a whole recording takes seconds. Each one is read once, and again only when its file changed.
        self._recordings: dict[Path, VerifiedFile] = {}

    def clip(self, source_id: int, start_ms: int, end_ms: int) -> dict[str, Any]:
        """The clip of this stretch, with the time in the recording that its pictures show. Raises NoClip."""

        if start_ms < 0 or end_ms <= start_ms:
            raise NoClip("This is not a part of a recording.")
        if end_ms - start_ms > LONGEST_MS:
            raise NoClip(f"A clip can be at most {LONGEST_MS // 1_000} seconds long.")
        with self._store.session() as session:
            source = session.get(Source, source_id)
        if source is None or source.content_sha256 is None:
            raise NoClip("The app does not know this recording.")
        spec = ClipSpec(str(source_id), source.content_sha256, start_ms, end_ms)
        key = f"{STAGE_KEY}:{spec.sha256}:{self._look}"
        try:
            if saved := self._saved(key):
                return self._shown(source, spec, saved)
            with self._store.process_lock(STAGE_KEY, str(int(spec.sha256, 16) % _LINES)):
                saved = self._saved(key) or self._runner.run_stage(
                    job_key=f"{STAGE_KEY}s:{source.content_sha256}", stage_key=STAGE_KEY, idempotency_key=key,
                    input_json=spec.to_dict(), operation=lambda: self._cut(source, spec), recover_abandoned=True).artifact
            return self._shown(source, spec, saved)
        except NoClip:
            raise
        except ClipRefused as error:
            logger.warning("no clip from %s to %s ms of source %s: %s", start_ms, end_ms, source_id, error)
            raise NoClip("Pictures are missing in this part of the recording, so there is no clip of it.") from error
        except (ContractError, OSError, RuntimeError, subprocess.SubprocessError, SQLAlchemyError) as error:
            # Its own words name files.
            logger.exception("the clip from %s to %s ms of source %s could not be made", start_ms, end_ms, source_id)
            raise NoClip("The clip could not be made, because the video tool failed or took too long, or the disk is full.") from error

    def _saved(self, key: str) -> Artifact | None:
        """The clip that was made before, if its file is still whole. A damaged file is removed, so that it is made again."""

        with self._store.session() as session:
            saved = session.scalar(select(Artifact).join(StageRun, StageRun.output_artifact_id == Artifact.id).where(
                StageRun.stage_key == STAGE_KEY, StageRun.idempotency_key == key, StageRun.status == "completed"))
        return saved if saved is not None and self._is_whole(saved) else None

    def _is_whole(self, clip: Artifact | ArtifactReference) -> bool:
        path = self._artifacts.root / clip.relative_path
        try:
            if file_sha256(path) == clip.sha256:
                return True
            path.unlink()
        except FileNotFoundError:
            pass
        return False

    def _shown(self, source: Source, spec: ClipSpec, clip: Artifact) -> dict[str, Any]:
        with self._store.session() as session:
            start_ms, end_ms = session.execute(select(SourceEvidence.start_ms, SourceEvidence.end_ms).where(
                SourceEvidence.source_id == source.id, SourceEvidence.artifact_id == clip.id,
                SourceEvidence.start_ms >= spec.start_ms, SourceEvidence.end_ms <= spec.end_ms)
                .order_by(SourceEvidence.start_ms)).first() or (spec.start_ms, spec.end_ms)
        return {"sha256": clip.sha256, "start_ms": start_ms, "end_ms": end_ms}

    def _cut(self, source: Source, spec: ClipSpec) -> ArtifactReference:
        recording = self._recording(source)
        if spec.end_ms > probe_duration_ms(recording.path):
            raise NoClip("This part is outside the recording.")
        make = lambda: regenerate_clip(spec, recording.path, self._artifacts, verified_source_sha256=spec.source_sha256,
                                       **self._look, timeout_s=_TIMEOUT_S)
        clip = make()
        if not self._is_whole(clip):  # The store keeps a file that is there, also a damaged one.
            clip = make()
        if recording.sha256() != spec.source_sha256:
            raise NoClip(_CHANGED)
        self._store.register_artifact(clip)
        self._store._record_source_clip(clip, source_sha256=spec.source_sha256, start_ms=clip.start_ms, end_ms=clip.end_ms)
        return clip

    def _recording(self, source: Source) -> VerifiedFile:
        """The app's own copy of the recording, or the file it was made from. It has to be the one that was read."""

        with self._store.session() as session:
            copy = session.scalar(select(Artifact.relative_path).where(Artifact.sha256 == source.content_sha256))
        places = [self._artifacts.root / copy] if copy else []
        if source.kind == "local_file":
            places.append(Path(source.locator))
        found = [path for path in places if path.is_file()]
        for path in found:
            file = self._recordings.setdefault(path, VerifiedFile(path))
            if file.sha256() == source.content_sha256:
                return file
        raise NoClip(_CHANGED if found else _GONE)


_CHANGED = "The recording has changed since the app read it, so no clip can be made. Put the original file back."
_GONE = "The recording is no longer there, so no clip can be made. Put the file back where it was."
