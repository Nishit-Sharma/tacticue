import errno
import hashlib
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wayfinder import artifacts
from wayfinder.artifacts import ArtifactStore, OtherContentError, file_sha256, resolve_hashed_cache_file

CONTENT = b"recording" * 200_000


class Mac:
    """What macOS did with clones when it was measured: a clone keeps the mode, the times and the lock of its source, and a locked
    file can be neither moved, deleted nor given another mode."""

    def __init__(self, test):
        self.answer, self.locked, self.clones, self.after = 0, set(), [], lambda clone: None
        self.real = SimpleNamespace(stat=os.stat, replace=os.replace, unlink=os.unlink, chmod=os.chmod)
        for owner, name, new in ((artifacts, "_clone_file", self.clone), (os, "stat", self.stat), (os, "replace", self.moves("replace")),
                                 (os, "unlink", self.moves("unlink")), (os, "chmod", self.moves("chmod")), (os, "chflags", self.chflags)):
            test.enterContext(patch.object(owner, name, new, create=name == "chflags"))

    def clone(self, source, target):
        if self.answer:
            return self.answer
        source = Path(source).resolve()
        kept = self.real.stat(source)
        shutil.copyfile(source, target)
        self.real.chmod(target, stat.S_IMODE(kept.st_mode))
        os.utime(target, ns=(kept.st_atime_ns, kept.st_mtime_ns))
        self.clones.append(Path(target))
        if str(source) in self.locked:
            self.locked.add(str(target))
        self.after(source)
        return 0

    def stat(self, path, **options):
        found = self.real.stat(path, **options)
        if isinstance(path, int):
            return found
        names = [name for name in dir(found) if name.startswith("st_") and name != "st_flags"]
        return SimpleNamespace(**{name: getattr(found, name) for name in names},
                               st_flags=stat.UF_IMMUTABLE | stat.UF_HIDDEN if str(path) in self.locked else 0)

    def moves(self, name):
        def call(path, *args, **options):
            if str(path) in self.locked:
                raise PermissionError(errno.EPERM, "Operation not permitted", str(path))
            return getattr(self.real, name)(path, *args, **options)
        return call

    def chflags(self, path, flags):
        assert flags == stat.UF_HIDDEN, "only the lock is taken off"
        self.locked.discard(str(path))


class CloneTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source, self.store = folder / "map.mp4", ArtifactStore(folder / "artifacts")
        self.source.write_bytes(CONTENT)
        self.copied = ArtifactStore(folder / "copied").put_bytes(CONTENT, "video/mp4")

    def files(self):
        return [path for path in self.store.root.rglob("*") if not path.is_dir()]

    def assert_saved(self, reference):
        self.assertEqual(reference, self.copied)
        path = self.store.resolve(reference)
        self.assertEqual((self.files(), path.read_bytes()), ([path], CONTENT))
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        return path

    def test_a_clone_is_saved_as_a_copy_was(self):
        os.utime(self.source, (1, 1))
        mac = Mac(self)
        path = self.assert_saved(self.store.put_file(self.source, "video/mp4"))
        self.assertEqual(len(mac.clones), 1)
        self.assertGreater(path.stat().st_mtime, 1, "a saved file has the time at which it was saved")
        self.assert_saved(self.store.put_file(self.source, "video/mp4"))  # It is there already, so the second clone goes away.
        linked = self.source.with_name("link.mp4")
        linked.symlink_to(self.source)
        self.assert_saved(self.store.put_file(linked, "video/mp4"))

    def test_where_no_clone_can_be_made_the_file_is_copied(self):
        mac = Mac(self)
        for number in (errno.EXDEV, errno.ENOTSUP, errno.EEXIST, errno.EIO, 9_999):
            with self.subTest(number):
                shutil.rmtree(self.store.root)
                mac.answer = number
                self.assert_saved(self.store.put_file(self.source, "video/mp4"))
                self.assertEqual(mac.clones, [])

    def test_a_locked_or_read_only_recording_gives_a_file_that_the_app_can_move_and_delete(self):
        mac = Mac(self)
        for locked in (True, False):
            with self.subTest(locked=locked):
                shutil.rmtree(self.store.root)
                mac.locked.clear()
                self.source.chmod(0o400)
                if locked:
                    mac.locked.add(str(self.source))
                path = self.assert_saved(self.store.put_file(self.source, "video/mp4"))
                self.assertEqual(str(self.source) in mac.locked, locked, "the recording itself is left as it is")
                path.write_bytes(b"damaged")
                self.store.replace_damaged(CONTENT, "video/mp4")
                self.assert_saved(self.copied)
                path.unlink()

    def test_the_clone_is_what_is_hashed(self):
        mac = Mac(self)
        mac.after = lambda source: source.write_bytes(b"changed meanwhile")
        self.assert_saved(self.store.put_file(self.source, "video/mp4"))

    def test_an_error_leaves_nothing_behind(self):
        mac = Mac(self)
        for name, broken in (("hashing", patch.object(hashlib, "file_digest", side_effect=OSError("read error"))),
                             ("moving", patch.object(artifacts.os, "replace", side_effect=OSError("read error"))),
                             ("stopped before the lock is off", patch.object(artifacts, "_make_own", side_effect=[KeyboardInterrupt, None]))):
            with self.subTest(name), broken, self.assertRaises((OSError, KeyboardInterrupt)):
                mac.locked = {str(self.source)} if name != "stopped before the lock is off" else set()
                self.store.put_file(self.source)
            self.assertEqual(self.files(), [])
        with self.assertRaises(OtherContentError):
            self.store.put_file(self.source, expected="0" * 64)
        self.assertEqual(self.files(), [])

    def test_a_kill_between_clone_and_move_leaves_no_file_at_an_address(self):
        Mac(self)
        # Nothing runs after a kill, so nothing cleans up either.
        with patch.object(artifacts.os, "replace", side_effect=KeyboardInterrupt), patch.object(artifacts, "_discard"), \
                self.assertRaises(KeyboardInterrupt):
            self.store.put_file(self.source)
        left, = self.files()
        self.assertEqual(left.parent, self.store.root)
        self.assertFalse(self.store.resolve(self.copied).exists())
        self.assertEqual(self.store.put_file(self.source, "video/mp4"), self.copied)

    def test_a_folder_and_a_missing_file_are_refused(self):
        mac = Mac(self)
        for source, error in ((self.store.root, IsADirectoryError), (self.source.with_name("none.mp4"), FileNotFoundError)):
            with self.assertRaises(error):
                self.store.put_file(source)
        self.assertEqual((mac.clones, self.files()), ([], []))

    def test_a_placeholder_for_a_file_in_icloud_is_read_and_not_cloned(self):
        mac = Mac(self)
        dataless = lambda path, **options: SimpleNamespace(st_flags=0x40000000) if path == self.source else mac.stat(path, **options)
        with patch.object(artifacts.os, "stat", dataless):
            self.assert_saved(self.store.put_file(self.source, "video/mp4"))
        self.assertEqual(mac.clones, [])

    @unittest.skipUnless(sys.platform == "darwin", "only macOS makes clones")
    def test_macos_makes_a_real_clone_also_of_a_locked_file(self):
        probe = self.source.with_name("probe")
        if number := artifacts._clone_file(self.source, probe):
            self.skipTest(f"this disk makes no clones: {os.strerror(number)}")
        answers, real = [], artifacts._clone_file
        with patch.object(artifacts, "_clone_file", lambda *paths: answers.append(real(*paths)) or answers[-1]):
            self.source.chmod(0o400)
            os.chflags(self.source, stat.UF_IMMUTABLE)
            try:
                path = self.assert_saved(self.store.put_file(self.source, "video/mp4"))
            finally:
                os.chflags(self.source, 0)
        self.assertEqual((answers, path.stat().st_flags & stat.UF_IMMUTABLE), ([0], 0))
        self.source.chmod(0o600)
        self.source.write_bytes(b"changed afterwards")
        self.assertEqual(path.read_bytes(), CONTENT)
        self.assertNotEqual(real(self.source, probe), 0, "a file that is there is never replaced")


class HashedCacheFileTests(unittest.TestCase):
    def test_failed_artifact_move_removes_temporary_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = ArtifactStore(Path(temporary) / "artifacts")
            with patch("wayfinder.artifacts.os.replace", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    store.put_bytes(b"reviewed artifact")
            self.assertEqual([path for path in store.root.rglob("*") if path.is_file()], [])

    def test_a_damaged_file_is_repaired_and_never_missing_meanwhile(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = ArtifactStore(Path(temporary) / "artifacts")
            path = store.resolve(store.replace_damaged(b"result"))
            path.write_bytes(b"damaged")
            store.put_bytes(b"result")
            self.assertEqual(path.read_bytes(), b"damaged")
            with patch("wayfinder.artifacts.os.replace", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "disk full"):
                store.replace_damaged(b"result")
            self.assertEqual([one.read_bytes() for one in store.root.rglob("*") if one.is_file()], [b"damaged"])
            store.replace_damaged(b"result")
            self.assertEqual([one.read_bytes() for one in store.root.rglob("*") if one.is_file()], [b"result"])

    def test_resolves_existing_hash_bound_relative_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache"
            artifact = cache / "nested" / "artifact.bin"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(b"reviewed artifact")

            self.assertEqual(
                resolve_hashed_cache_file(
                    cache,
                    "nested/artifact.bin",
                    file_sha256(artifact),
                    label="test artifact",
                ),
                artifact.resolve(),
            )

    def test_rejects_paths_outside_cache_and_non_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "cache"
            cache.mkdir()
            outside = root / "outside.bin"
            outside.write_bytes(b"outside")
            digest = file_sha256(outside)

            with self.assertRaisesRegex(ValueError, "unavailable"):
                resolve_hashed_cache_file(
                    cache, "../outside.bin", digest, label="test artifact"
                )
            with self.assertRaisesRegex(ValueError, "path/hash is invalid"):
                resolve_hashed_cache_file(
                    cache, str(outside.resolve()), digest, label="test artifact"
                )

            with self.assertRaisesRegex(ValueError, "unavailable"):
                resolve_hashed_cache_file(
                    cache, ".", digest, label="test artifact"
                )

    def test_requires_exact_lowercase_sha_and_matching_content(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            artifact = cache / "artifact.bin"
            artifact.write_bytes(b"reviewed artifact")
            digest = file_sha256(artifact)

            with self.assertRaisesRegex(ValueError, "path/hash is invalid"):
                resolve_hashed_cache_file(
                    cache, artifact.name, digest.upper(), label="test artifact"
                )
            with self.assertRaisesRegex(ValueError, "hash does not match"):
                resolve_hashed_cache_file(
                    cache, artifact.name, "0" * 64, label="test artifact"
                )


if __name__ == "__main__":
    unittest.main()
