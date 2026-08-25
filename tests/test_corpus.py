import unittest
from copy import deepcopy

from tools.corpus import validate_manifest


class VodCorpusTests(unittest.TestCase):
    def test_manifest_requires_all_declared_source_dimensions(self):
        source = {
            "id": "map-a", "kind": "complete_map", "relative_path": "maps/a.mp4",
            "source_url": "https://example.test/a", "provider": "official",
            "sha256": "a" * 64, "size_bytes": 1, "duration_ms": 1,
            "video": {"width": 1920, "height": 1080, "fps": "30/1", "codec": "vp9"},
            "teams": ["a", "b"], "maps": ["Ascent"], "layout_id": "layout-a",
            "patch_window_id": "patch-a", "competition_phase_id": "phase-a",
            "review_status": "acquired_unreviewed",
        }
        broadcast = {
            **source, "id": "broadcast-b", "kind": "full_broadcast",
            "relative_path": "broadcasts/b.mp4", "sha256": "b" * 64,
            "teams": ["c", "d"], "maps": ["Haven"], "layout_id": "layout-b",
            "patch_window_id": "patch-b", "video": {**source["video"], "height": 720},
        }
        manifest = {
            "schema_version": "1.0", "review_status": "source_acquisition_only",
            "requirements": {"required_kinds": ["complete_map", "full_broadcast"],
                "min_teams": 4, "min_maps": 2, "min_layouts": 2,
                "min_resolutions": 2, "min_patch_windows": 2},
            "sources": [source, broadcast],
        }

        report = validate_manifest(manifest)
        self.assertEqual(report["coverage"]["teams"], ["a", "b", "c", "d"])
        invalid = deepcopy(manifest)
        invalid["sources"][0]["relative_path"] = "../a.mp4"
        with self.assertRaisesRegex(ValueError, "source is invalid"):
            validate_manifest(invalid)
