import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from wayfinder.extraction import BroadcastInterval, BroadcastState
from wayfinder.extraction.tracking import (
    MinimapDetection,
    TeamIdentity,
    track_minimap_detections,
)
from wayfinder.maps import MapAsset, MapRevision, OfficialMapRegistry
from wayfinder.rounds import (
    CompletionStatus,
    ConfidenceState,
    MapGameState,
    OfficialRound,
)


ROOT = Path(__file__).parents[1]


def round_(number, start, end, live_start):
    return OfficialRound(
        number,
        start,
        end,
        live_start,
        end - 1,
        None,
        None,
        None,
        None,
        None,
        ConfidenceState.CORROBORATED,
        (),
        (),
        (),
        (),
    )


def game_state():
    intervals = (
        BroadcastInterval(0, 5_000, BroadcastState.LIVE_OBSERVER_FEED, 1.0),
        BroadcastInterval(5_000, 6_000, BroadcastState.REPLAY, 1.0),
        BroadcastInterval(6_000, 12_000, BroadcastState.LIVE_OBSERVER_FEED, 1.0),
    )
    return MapGameState(
        0,
        12_000,
        CompletionStatus.COMPLETE,
        (round_(1, 0, 9_000, 2_000), round_(2, 9_000, 12_000, 10_000)),
        intervals,
        (),
        ConfidenceState.CORROBORATED,
        (),
        (),
        (),
        (),
    )


def revision(root, map_id, revision_id, transform_x=0):
    geometry = root / f"{map_id}-{revision_id}-geometry.json"
    transform = root / f"{map_id}-{revision_id}-transform.json"
    geometry.write_text(
        json.dumps({"regions": {"A Main": [[0, 0], [50, 0], [50, 50], [0, 50]]}}),
        encoding="utf-8",
    )
    transform.write_text(
        json.dumps({"matrix": [[1, 0, transform_x], [0, 1, 0]]}),
        encoding="utf-8",
    )
    return MapRevision(
        map_id,
        map_id.title(),
        map_id.title(),
        revision_id,
        date(2025, 1, 1),
        None,
        ("test-window",),
        revision_id,
        {
            "geometry": MapAsset("ready", geometry.name, geometry, None, None),
            "minimap_transform": MapAsset(
                "ready", transform.name, transform, None, None
            ),
        },
        {"source": "reviewed fixture"},
    )


def detection(evidence_id, timestamp_ms, point=(10, 10)):
    return MinimapDetection(
        evidence_id,
        "vod-1",
        timestamp_ms,
        TeamIdentity.TARGET_TEAM,
        point,
        "boaster",
    )


class TrackingTests(unittest.TestCase):
    def test_unidentified_players_keep_nearest_stable_tracks_through_occlusion(self):
        raw = tuple(
            MinimapDetection(
                evidence_id,
                "vod-1",
                timestamp_ms,
                TeamIdentity.TARGET_TEAM,
                point,
            )
            for evidence_id, timestamp_ms, point in (
                ("left-1", 1_000, (5, 5)),
                ("right-1", 1_000, (40, 40)),
                ("left-2", 2_500, (7, 5)),
                ("right-2", 2_500, (38, 40)),
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            result = track_minimap_detections(
                raw,
                game_state(),
                map_revision=revision(Path(directory), "ascent", "layout-a"),
            )

        self.assertEqual(len(result.tracks), 2)
        self.assertEqual(
            [[sample.detection.evidence_id for sample in track.samples] for track in result.tracks],
            [["left-1", "left-2"], ["right-1", "right-2"]],
        )

    def test_identity_survives_short_occlusion_but_not_replay_or_round_boundary(self):
        raw = (
            detection("setup-r1", 1_000),
            detection("live-r1-a", 3_000),
            detection("live-r1-b", 4_800),
            detection("replay", 5_500),
            detection("after-replay", 6_500),
            detection("setup-r2", 9_500),
        )
        with tempfile.TemporaryDirectory() as directory:
            for map_id, revision_id, transform_x in (
                ("ascent", "layout-a", 0),
                ("lotus", "layout-b", 5),
            ):
                with self.subTest(map_id=map_id, revision_id=revision_id):
                    result = track_minimap_detections(
                        raw,
                        game_state(),
                        map_revision=revision(
                            Path(directory), map_id, revision_id, transform_x
                        ),
                        max_occlusion_ms=2_000,
                    )

                    self.assertEqual(len(result.raw_detections), 6)
                    self.assertEqual([len(track.samples) for track in result.tracks], [3, 1, 1])
                    self.assertEqual(
                        [(row.round_number, row.evidence_id) for row in result.setup_positions],
                        [(1, "setup-r1"), (2, "setup-r2")],
                    )
                    self.assertEqual(result.excluded[0].evidence_id, "replay")
                    self.assertTrue(result.geometry_ready)
                    self.assertEqual(result.tracks[0].route, ("A Main",))

    def test_unknown_geometry_retains_raw_detections_without_location_or_route_claims(self):
        registry = OfficialMapRegistry(ROOT / "data" / "maps" / "registry.json")
        unknown = registry.resolve(
            "Ascent",
            source_date=date(2025, 7, 20),
            patch_window_id="vct-emea-stage2-patch-a",
        )
        result = track_minimap_detections(
            (detection("raw", 3_000),), game_state(), map_revision=unknown
        )

        self.assertEqual(result.raw_detections[0].evidence_id, "raw")
        self.assertFalse(result.geometry_ready)
        self.assertIsNone(result.tracks[0].samples[0].location)
        self.assertEqual(result.tracks[0].route, ())


if __name__ == "__main__":
    unittest.main()
