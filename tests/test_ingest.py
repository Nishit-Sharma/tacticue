import errno
import os
import tempfile
import unittest
from pathlib import Path

from sqlalchemy import select

from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import Source
from wayfinder.ingest import Ingestor, InputValidationError, validate_input
from wayfinder.store import WayfinderStore


class IngestTests(unittest.TestCase):
    def test_local_remote_dedup_bulk_and_path_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local = root / "fnatic.mp4"
            local.write_bytes(b"same broadcast bytes")
            probes = []
            downloads = []

            def probe(url):
                probes.append(url)
                return {"id": "vod-1", "duration": 12.5}

            def download(url, staging, metadata):
                downloads.append((url, metadata["id"]))
                output = staging / "vod.mp4"
                output.write_bytes(local.read_bytes())
                return output

            store = WayfinderStore(root / "wayfinder.sqlite3")
            ingestor = Ingestor(
                store=store,
                artifacts=ArtifactStore(root / "artifacts"),
                probe=probe,
                download=download,
            )
            local_result = ingestor.ingest(local, target_team_hint="  Fnatic  ")
            remote_result = ingestor.ingest("https://youtu.be/vod-1")
            self.assertEqual(local_result.source_id, remote_result.source_id)
            self.assertEqual(remote_result.content_sha256, local_result.content_sha256)
            self.assertEqual(remote_result.target_team_hint, None)
            self.assertEqual(ingestor.progress(remote_result).percent, 100)
            self.assertEqual(probes, ["https://youtu.be/vod-1"])
            self.assertEqual(len(downloads), 1)
            resumed_remote = ingestor.ingest("https://youtu.be/vod-1")
            self.assertTrue(resumed_remote.resumed)
            self.assertEqual(probes, ["https://youtu.be/vod-1"])
            self.assertEqual(len(downloads), 1)
            with store.session() as session:
                source = session.scalar(select(Source))
                self.assertEqual(source.duration_ms, 12_500)
                self.assertEqual(source.metadata_json["target_team_hints"], ["Fnatic"])
                self.assertEqual(len(source.metadata_json["locators"]), 2)

            bulk = ingestor.ingest_many(
                [
                    str(local),
                    "https://twitch.tv/videos/1",
                    "ftp://example.com/a",
                    str(root / "missing.mp4"),
                ],
                target_team_hint="GIANTX",
            )
            self.assertEqual(len(bulk.results), 2)
            self.assertEqual(len(bulk.errors), 2)
            self.assertEqual(bulk.total, 4)
            self.assertEqual([item.target_team_hint for item in bulk.results], ["GIANTX", "GIANTX"])

            def escaping_download(_url, _staging, _metadata):
                escaped = root / "escaped.mp4"
                escaped.write_bytes(b"escape")
                return escaped

            unsafe = Ingestor(
                store=store,
                artifacts=ArtifactStore(root / "safe-artifacts"),
                probe=probe,
                download=escaping_download,
            )
            with self.assertRaises(InputValidationError):
                unsafe.ingest("https://youtube.com/watch?v=escape")
            store.close()

    def test_a_lost_copy_is_had_again_only_with_the_same_content(self):
        url = "https://youtu.be/vod-1"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local = root / "map.mp4"
            local.write_bytes(b"local broadcast")
            online = {"probe": 0, "content": b"online broadcast"}

            def probe(_url):
                online["probe"] += 1
                return {"id": "vod-1", "title": "Finals", "duration": 12.5}

            def download(_url, staging, metadata):
                self.assertEqual(metadata["title"], "Finals")
                if isinstance(online["content"], Exception):
                    raise online["content"]
                (staging / "vod.mp4").write_bytes(online["content"])
                return staging / "vod.mp4"

            store, artifacts = WayfinderStore(root / "wayfinder.sqlite3"), ArtifactStore(root / "artifacts")
            self.addCleanup(store.close)
            ingest = Ingestor(store=store, artifacts=artifacts, probe=probe, download=download).ingest
            files = lambda: {path.name for path in artifacts.root.rglob("*") if path.is_file()}

            def empty():
                for path in artifacts.root.rglob("*"):
                    if path.is_file():
                        path.unlink()

            for source in (local, url):
                first, saved = ingest(source), files()
                empty()
                again = ingest(source)
                self.assertEqual((again.source_id, again.content_sha256, again.resumed), (first.source_id, first.content_sha256, False))
                self.assertEqual(files(), saved)
                empty()
            self.assertEqual(online["probe"], 1, "what is known of the video is in the database")

            online["content"] = b"other broadcast"
            with self.assertRaisesRegex(InputValidationError, "the video it downloaded again is not the same file"):
                ingest(url)
            online["content"] = RuntimeError("HTTP Error 403, see --cookies")
            with self.assertRaisesRegex(InputValidationError, r"^The app's copy of this video is missing, and it could not be downloaded again\."):
                ingest(url)
            online["content"] = OSError(errno.ENOSPC, "No space left on device")
            with self.assertRaisesRegex(OSError, "No space left"):
                ingest(url)
            times = local.stat()
            local.write_bytes(b"other broadcast")
            os.utime(local, ns=(times.st_atime_ns, times.st_mtime_ns))
            with self.assertRaisesRegex(InputValidationError, "^This recording has changed since the app read it"):
                ingest(local)
            self.assertEqual(len(files()), 1, "only what is known of the video, and nothing of the other recordings")
            local.unlink()
            with self.assertRaisesRegex(InputValidationError, "^There is no file map.mp4 at this place"):
                ingest(local)

    def test_validation_rejects_credentials_and_non_video_hosts(self):
        with self.assertRaises(InputValidationError):
            validate_input("https://user:secret@youtube.com/watch?v=1")
        with self.assertRaises(InputValidationError):
            validate_input("https://notyoutube.com/watch?v=1")


if __name__ == "__main__":
    unittest.main()
