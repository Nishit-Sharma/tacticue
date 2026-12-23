from __future__ import annotations

import hashlib
import io
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional


@dataclass(frozen=True)
class ArtifactReference:
    sha256: str
    relative_path: str
    size_bytes: int
    media_type: Optional[str] = None


class ArtifactStore:
    def __init__(self, root: Path | str):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def put_bytes(self, data: bytes, media_type: Optional[str] = None) -> ArtifactReference:
        return self._put_stream(io.BytesIO(data), media_type)

    def put_file(self, source: Path | str, media_type: Optional[str] = None) -> ArtifactReference:
        with Path(source).open("rb") as stream:
            return self._put_stream(stream, media_type)

    def resolve(self, reference: ArtifactReference) -> Path:
        path = (self.root / reference.relative_path).resolve()
        if self.root not in path.parents:
            raise ValueError("artifact path escapes the artifact root")
        return path

    def replace_damaged(self, data: bytes, media_type: Optional[str] = None) -> ArtifactReference:
        """Save this content, also where its file exists and was changed since. put_bytes trusts a file that is there."""

        reference = self.put_bytes(data, media_type)
        if file_sha256(self.resolve(reference)) != reference.sha256:
            # The whole file takes the place of the damaged one in one step, so another program never finds none.
            return self._put_stream(io.BytesIO(data), media_type, anew=True)
        return reference

    def _put_stream(self, stream: BinaryIO, media_type: Optional[str], *, anew: bool = False) -> ArtifactReference:
        digest = hashlib.sha256()
        size = 0
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as temporary:
                temp_path = Path(temporary.name)
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
                    temporary.write(chunk)
                    size += len(chunk)

            sha256 = digest.hexdigest()
            relative = Path(sha256[:2]) / sha256[2:4] / sha256
            destination = self.root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and not anew:
                temp_path.unlink()
            else:
                os.replace(temp_path, destination)
            temp_path = None
            return ArtifactReference(sha256, relative.as_posix(), size, media_type)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    update_file_sha256(digest, path)
    return digest.hexdigest()


class VerifiedFile:
    """The SHA-256 of a file that is asked for often. Make one for each stage that uses the file.

    The file is read in full the first time, and again whenever its size, inode or times differ from that read.
    """

    def __init__(self, path: Path | str):
        self.path = Path(path).resolve()
        self._lock = threading.Lock()
        self._read: tuple[tuple[int, ...], str] | None = None

    def sha256(self) -> str:
        with self._lock:
            # Taken before the read, so a write during it makes the next call read again.
            state = self._state()
            if self._read is None or self._read[0] != state:
                self._read = (state, file_sha256(self.path))
            return self._read[1]

    def _state(self) -> tuple[int, ...]:
        stat = self.path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def is_sha256(value: object) -> bool:
    """Return whether value is one exact lowercase SHA-256 hex digest."""

    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def resolve_hashed_cache_file(
    cache: Path | str,
    relative_path: object,
    sha256: object,
    *,
    label: str = "artifact",
) -> Path:
    """Resolve one existing cache file bound to its lowercase SHA-256 digest."""

    root = Path(cache).expanduser().resolve()
    if (
        not isinstance(relative_path, str)
        or not relative_path.strip()
        or Path(relative_path).is_absolute()
        or not is_sha256(sha256)
    ):
        raise ValueError(f"{label} path/hash is invalid")
    path = (root / relative_path).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f"{label} is unavailable")
    if file_sha256(path) != sha256:
        raise ValueError(f"{label} hash does not match")
    return path


def is_unique_text_list(value: object) -> bool:
    """Validate a JSON text list with nonblank, case-insensitively unique items."""

    return (
        isinstance(value, list)
        and all(
            isinstance(item, str) and item and item == item.strip()
            for item in value
        )
        and len({item.casefold() for item in value}) == len(value)
    )


def update_file_sha256(digest, path: Path | str) -> None:
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
