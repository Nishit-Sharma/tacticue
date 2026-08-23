import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from wayfinder.maps import (
    EXPECTED_ASSETS,
    MapAssetsUnavailable,
    MapRegistryError,
    OfficialMapRegistry,
    UnknownMapRevision,
)


ROOT = Path(__file__).parents[1]
REGISTRY = ROOT / "data" / "maps" / "registry.json"
FIXTURES = ROOT / "tests" / "fixtures" / "competitive"


class OfficialMapRegistryTests(unittest.TestCase):
    def test_every_fixture_map_has_explicit_versioned_asset_state(self):
        fixture_maps = set()
        for path in FIXTURES.glob("*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload["capture"]["provider"] == "vlr":
                fixture_maps.update(game["map"].lower() for game in payload["match"]["maps"])
                fixture_maps.update(veto["map"].lower() for veto in payload["match"]["vetoes"])
            else:
                fixture_maps.update(game["map_name"].lower() for game in payload["series"]["games"])
                fixture_maps.update(veto["map_name"].lower() for veto in payload["series"]["veto"])

        registry = OfficialMapRegistry(REGISTRY)

        self.assertEqual(fixture_maps, {"ascent", "lotus"})
        self.assertTrue(fixture_maps <= registry.map_ids)
        for map_id in fixture_maps:
            revision = registry.resolve(
                map_id,
                source_date=date(2025, 7, 20),
                patch_window_id="vct-emea-stage2-patch-a",
            )
            self.assertEqual(set(revision.assets), EXPECTED_ASSETS)
            self.assertTrue(all(asset.state for asset in revision.assets.values()))

    def test_legacy_ascent_seed_is_migrated_but_unvalidated_geometry_is_blocked(self):
        registry = OfficialMapRegistry(REGISTRY)
        ascent = registry.resolve(
            "Ascent",
            source_date=date(2025, 7, 20),
            patch_window_id="vct-emea-stage2-patch-a",
        )
        migrated = json.loads(ascent.assets["masks"].path.read_text(encoding="utf-8"))

        self.assertEqual(ascent.provenance["source"], "data/site_masks/ascent.json")
        self.assertEqual(ascent.asset_state, "partial")
        self.assertIn("A Site", migrated)
        self.assertIn("B Main", migrated)
        with self.assertRaises(MapAssetsUnavailable):
            ascent.require_geometry()

    def test_missing_and_unknown_revisions_fail_closed(self):
        registry = OfficialMapRegistry(REGISTRY)
        lotus = registry.resolve(
            "Lotus",
            source_date=date(2025, 7, 20),
            patch_window_id="vct-emea-stage2-patch-a",
        )

        self.assertEqual(lotus.asset_state, "missing")
        self.assertIsNone(lotus.layout_revision)
        with self.assertRaises(MapAssetsUnavailable):
            lotus.require_geometry()
        with self.assertRaises(UnknownMapRevision):
            registry.resolve("Lotus", source_date=date(2025, 7, 20), revision_id="unknown")
        with self.assertRaises(UnknownMapRevision):
            registry.resolve("Ascent", source_date=date(2026, 1, 1))

    def test_asset_checksum_mismatch_is_rejected(self):
        payload = json.loads(REGISTRY.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            asset = root / "ascent" / "legacy-site-mask-v1" / "site-mask.json"
            asset.parent.mkdir(parents=True)
            asset.write_text("{}", encoding="utf-8")
            (root / "registry.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(MapRegistryError):
                OfficialMapRegistry(root / "registry.json")


if __name__ == "__main__":
    unittest.main()
