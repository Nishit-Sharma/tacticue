import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from wayfinder.artifacts import ArtifactStore, file_sha256, resolve_hashed_cache_file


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
