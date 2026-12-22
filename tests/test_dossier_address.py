import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote

from fastapi.testclient import TestClient


class DossierAddressTests(unittest.TestCase):
    def test_every_team_name_reaches_the_dossier_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {"WAYFINDER_DB_PATH": str(root / "db.sqlite"), "WAYFINDER_ARTIFACTS_PATH": str(root / "artifacts")}):
                main = importlib.import_module("backend.main")
            with patch.object(main.workflow, "dossier", side_effect=lambda **asked: asked), TestClient(main.app, base_url="http://localhost") as client:
                for name in ("Sentinels", "Paper Rex", "KRÜ Visa", "天霸", "A/B", "100%"):
                    answer = client.get(f"/workflow/dossiers/{quote(name, safe='')}", params={"meta_window_id": "patch 1"})
                    self.assertEqual((answer.status_code, answer.json()), (200, {"target_team": name, "meta_window_id": "patch 1"}))
