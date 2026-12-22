import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient


class EvidenceHttpTests(unittest.TestCase):
    def test_single_ranges_and_legacy_content_type(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / "clip"
            sample.write_bytes(b"0123456789")
            with patch.dict(os.environ, {"WAYFINDER_DB_PATH": str(root / "db.sqlite"), "WAYFINDER_ARTIFACTS_PATH": str(root / "artifacts")}):
                main = importlib.import_module("backend.main")
            with patch.object(main.workflow, "evidence_artifact", return_value=(sample, "video/mp4")), TestClient(main.app, base_url="http://localhost") as client:
                url = "/workflow/evidence/" + "a" * 64
                full = client.get(url)
                self.assertEqual((full.status_code, full.content, full.headers["content-type"]), (200, b"0123456789", "video/mp4"))
                for value, expected, content_range in (("bytes=2-4", b"234", "bytes 2-4/10"), ("bytes=7-", b"789", "bytes 7-9/10"), ("bytes=-3", b"789", "bytes 7-9/10")):
                    response = client.get(url, headers={"Range": value})
                    self.assertEqual((response.status_code, response.content, response.headers["content-range"]), (206, expected, content_range))
                for value in ("bytes=10-", "bytes=4-3", "bytes=-0", "bytes=0-1,3-4", "bytes=" + "1" * 100 + "-"):
                    response = client.get(url, headers={"Range": value})
                    self.assertEqual((response.status_code, response.headers["content-range"]), (416, "bytes */10"))
            with patch.object(main.workflow, "evidence_artifact", return_value=(sample, "video/x-matroska")), TestClient(main.app, base_url="http://localhost") as client:
                legacy = client.get(url, headers={"Range": "bytes=0-1"})
                self.assertEqual((legacy.status_code, legacy.headers["content-type"], legacy.content), (206, "video/x-matroska", b"01"))
            main.store.close()
