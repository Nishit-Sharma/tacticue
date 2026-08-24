import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from wayfinder.extraction import BroadcastInterval, BroadcastState
from wayfinder.extraction.pressure import derive_pressure_signals
from wayfinder.extraction.tracking import (
    MinimapDetection,
    TeamIdentity,
    track_minimap_detections,
)
from wayfinder.maps import MapAsset, MapRevision
from wayfinder.rounds import (
    CompletionStatus,
    ConfidenceState,
    MapGameState,
    OfficialRound,
)


def game_state():
    round_ = OfficialRound(
        1,
        0,
        10_000,
        1_000,
        9_000,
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
    interval = BroadcastInterval(0, 10_000, BroadcastState.LIVE_OBSERVER_FEED, 1.0)
    return MapGameState(
        0,
        10_000,
        CompletionStatus.COMPLETE,
        (round_,),
        (interval,),
        (),
        ConfidenceState.CORROBORATED,
        (),
        (),
        (),
        (),
    )


def revision(root):
    geometry = root / "geometry.json"
    transform = root / "transform.json"
    geometry.write_text(
        json.dumps(
            {
                "regions": {
                    "A Main": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    "Middle": [[10, 0], [20, 0], [20, 10], [10, 10]],
                    "B Main": [[20, 0], [30, 0], [30, 10], [20, 10]],
                    "B Site": [[30, 0], [40, 0], [40, 10], [30, 10]],
                }
            }
        ),
        encoding="utf-8",
    )
    transform.write_text(json.dumps({"matrix": [[1, 0, 0], [0, 1, 0]]}), encoding="utf-8")
    return MapRevision(
        "ascent",
        "Ascent",
        "Ascent",
        "reviewed-layout",
        date(2025, 1, 1),
        None,
        ("test-window",),
        "reviewed-layout",
        {
            "geometry": MapAsset("ready", geometry.name, geometry, None, None),
            "minimap_transform": MapAsset(
                "ready", transform.name, transform, None, None
            ),
        },
        {"source": "reviewed fixture"},
    )


def detection(evidence_id, timestamp_ms, player_id, point, **footprint):
    return MinimapDetection(
        evidence_id,
        "vod-1",
        timestamp_ms,
        TeamIdentity.TARGET_TEAM,
        point,
        player_id,
        **footprint,
    )


class PressureSignalTests(unittest.TestCase):
    def test_a_main_pressure_to_b_split_is_structured_from_observables(self):
        detections = (
            detection(
                "a-1",
                1_500,
                "alfa",
                (5, 5),
                revealed=True,
                running=True,
                utility_categories=("smoke",),
            ),
            detection(
                "a-2",
                1_600,
                "bravo",
                (6, 5),
                footsteps_visible=True,
                utility_categories=("flash",),
            ),
            detection("a-3", 2_500, "alfa", (7, 5), gunfire=True),
            detection("pivot-mid", 3_000, "alfa", (15, 5)),
            detection("pivot-b-main", 3_000, "bravo", (25, 5)),
            detection("commit-b", 4_000, "alfa", (35, 5)),
            MinimapDetection(
                "opponent-a",
                "vod-1",
                2_000,
                TeamIdentity.OPPONENT,
                (5, 5),
                "opponent",
                gunfire=True,
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            tracked = track_minimap_detections(
                detections,
                game_state(),
                map_revision=revision(Path(directory)),
            )
            signal = derive_pressure_signals(tracked)[0]

        self.assertEqual(signal.participating_player_count, 2)
        self.assertEqual(signal.utility_categories, ("flash", "smoke"))
        self.assertEqual(signal.revealed_players, ("alfa",))
        self.assertEqual(signal.running_players, ("alfa",))
        self.assertEqual(signal.footsteps_visible_players, ("bravo",))
        self.assertEqual(signal.gunfire_players, ("alfa",))
        self.assertEqual(signal.duration_ms, 1_000)
        self.assertEqual(signal.timing_from_live_start_ms, 500)
        self.assertEqual(signal.pivot.to_locations, ("B Main", "Middle"))
        self.assertEqual(signal.pivot.participating_players, ("alfa", "bravo"))
        self.assertEqual(signal.final_commitment.location, "B Site")
        self.assertEqual(signal.final_commitment.participating_players, ("alfa",))
        self.assertEqual(
            signal.evidence,
            ("a-1", "a-2", "a-3", "pivot-mid", "pivot-b-main", "commit-b"),
        )
        self.assertNotIn("opponent-a", signal.evidence)
        self.assertNotIn("audio", signal.to_dict())


if __name__ == "__main__":
    unittest.main()
