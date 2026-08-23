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

    def test_validation_rejects_credentials_and_non_video_hosts(self):
        with self.assertRaises(InputValidationError):
            validate_input("https://user:secret@youtube.com/watch?v=1")
        with self.assertRaises(InputValidationError):
            validate_input("https://notyoutube.com/watch?v=1")


if __name__ == "__main__":
    unittest.main()
