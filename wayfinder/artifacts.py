from __future__ import annotations

import ctypes
import errno
import hashlib
import io
import os
import stat
import sys
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional


@dataclass(frozen=True)
class ArtifactReference:
    sha256: str
    relative_path: str
    size_bytes: int
    media_type: Optional[str] = None


class OtherContentError(ValueError):
    """A file does not hold the content it was expected to hold."""


class ArtifactStore:
    def __init__(self, root: Path | str):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def put_bytes(self, data: bytes, media_type: Optional[str] = None) -> ArtifactReference:
        return self._put_stream(io.BytesIO(data), media_type)

    def put_file(self, source: Path | str, media_type: Optional[str] = None, *,
                 expected: Optional[str] = None) -> ArtifactReference:
        """Save this file. With the SHA-256 it is expected to have, a file with another one is refused and not kept.

        On macOS the saved file shares the space of the source until one of them changes, where the disk can do that.
        """

        self.root.mkdir(parents=True, exist_ok=True)
        # Opening it first refuses a folder, which could be cloned too.
        with Path(source).open("rb") as stream:
            return self._put_clone(source, media_type, expected) or self._put_stream(stream, media_type, expected=expected)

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

    def _put_clone(self, source: Path | str, media_type: Optional[str], expected: Optional[str]) -> ArtifactReference | None:
        """Save a clone of this file, or return None where none can be made."""

        # Files that only the system may change, or whose content is still in iCloud, are copied.
        if getattr(os.stat(source), "st_flags", 0) & _SYSTEM_FLAGS:
            return None
        clone: Path | None = self.root / f"tmp{uuid.uuid4().hex}"
        try:
            if _clone_file(source, clone):
                clone = None  # Nothing was made, and what is at that name is not ours.
                return None
            try:
                _make_own(clone)
            except OSError:
                return None
            # The source can change meanwhile, so only the clone says what is saved.
            with clone.open("rb") as stream:
                sha256, size = hashlib.file_digest(stream, "sha256").hexdigest(), stream.tell()
            reference = self._move_in(clone, sha256, size, media_type, expected=expected)
            clone = None
            return reference
        finally:
            if clone is not None:
                _discard(clone)

    def _put_stream(self, stream: BinaryIO, media_type: Optional[str], *, anew: bool = False,
                    expected: Optional[str] = None) -> ArtifactReference:
        # A person can have removed the folder while the app runs.
        self.root.mkdir(parents=True, exist_ok=True)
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

            reference = self._move_in(temp_path, digest.hexdigest(), size, media_type, anew=anew, expected=expected)
            temp_path = None
            return reference
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def _move_in(self, temp_path: Path, sha256: str, size: int, media_type: Optional[str], *, anew: bool = False,
                 expected: Optional[str] = None) -> ArtifactReference:
        if expected not in (None, sha256):
            raise OtherContentError("the file does not have the expected content")
        relative = Path(sha256[:2]) / sha256[2:4] / sha256
        destination = self.root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and not anew:
            temp_path.unlink()
        else:
            os.replace(temp_path, destination)
        return ArtifactReference(sha256, relative.as_posix(), size, media_type)


# The upper half of a file's flags on macOS: locked by the system, or only a placeholder for a file in iCloud.
_SYSTEM_FLAGS = 0xFFFF0000


def _clone_file(source: Path | str, target: Path) -> int:
    """Make target a clone of source, which takes no space of its own. Return 0, or the error number when nothing was made."""

    if sys.platform != "darwin":
        return errno.ENOTSUP
    try:
        clonefile = ctypes.CDLL(None, use_errno=True).clonefile
    except (AttributeError, OSError):
        return errno.ENOTSUP
    clonefile.argtypes, clonefile.restype = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32), ctypes.c_int
    return 0 if clonefile(os.fsencode(source), os.fsencode(target), 0) == 0 else ctypes.get_errno() or errno.EIO


def _make_own(clone: Path) -> None:
    """Give a clone what a copy has: not locked, for this user only, and the time of now. Its source can be locked or read-only."""

    flags = getattr(os.stat(clone), "st_flags", 0)
    if locked := flags & (stat.UF_IMMUTABLE | stat.UF_APPEND):
        os.chflags(clone, flags & ~locked)
    os.chmod(clone, 0o600)
    os.utime(clone)


def _discard(clone: Path) -> None:
    try:
        clone.unlink(missing_ok=True)
    except PermissionError:  # Stopped before the lock of its source was taken off.
        _make_own(clone)
        clone.unlink()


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
