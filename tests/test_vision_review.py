import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sqlalchemy import select

from backend.recompute import _apply_vision_corrections
from wayfinder.analysis import AnalysisObservation, RoundContext
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import (
    Detection,
    MapGame,
    Observation,
    RawSample,
    Round,
    Segment,
    Series,
    Source,
    StageRun,
    StateInterval,
)
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


class VisionReviewTests(unittest.TestCase):
    def test_recompute_consumes_accept_edit_and_reject_without_mutating_source_fact(self):
        context = RoundContext(
            "window-a", "1", 1, 20_000, "Ascent", "Fnatic", "MKOI", "attack"
        )
        original = AnalysisObservation(
            "obs-1",
            context,
            5_000,
            "combat",
            "Boaster->flyuh",
            ("clip",),
            attributes={
                "stored_observation_id": 7,
                "supporting_detection_row_ids": [9],
            },
        )

        def correction(id, target_type, target_id, replacement):
            return SimpleNamespace(
                id=id,
                target_type=target_type,
                target_id=target_id,
                map_game_id=1,
                correction_kind=target_type.removesuffix("s"),
                review_item_key=None,
                replacement_json=replacement,
                supersedes_id=None,
            )

        accepted = _apply_vision_corrections(
            (original,), [correction(1, "observations", 7, {"decision": "accept"})]
        )
        self.assertTrue(accepted[0].reviewed)
        detector_accepted = _apply_vision_corrections(
            (original,), [correction(2, "detections", 9, {"decision": "accept"})]
        )
        self.assertFalse(detector_accepted[0].reviewed)
        edited = _apply_vision_corrections(
            (original,),
            [
                correction(
                    2,
                    "observations",
                    7,
                    {
                        "decision": "edit",
                        "kind": "ability_use",
                        "value_json": {"value": {"ability": "Recon Bolt"}},
                    },
                )
            ],
        )
        self.assertEqual((edited[0].kind, edited[0].value), ("utility", '{"ability": "Recon Bolt"}'))
        detector_edited = _apply_vision_corrections(
            (original,),
            [
                correction(
                    3,
                    "detections",
                    9,
                    {
                        "decision": "edit",
                        "label": "ability_use",
                        "output_json": {"value": {"ability": "Recon Bolt"}},
                    },
                )
            ],
        )
        self.assertEqual(detector_edited[0].kind, "utility")
        self.assertFalse(detector_edited[0].reviewed)
        self.assertEqual(original.value, "Boaster->flyuh")
        rejected = _apply_vision_corrections(
            (original,), [correction(3, "detections", 9, {"decision": "reject"})]
        )
        self.assertEqual(rejected, ())

    def test_detection_and_observation_decisions_are_append_only_and_map_scoped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            artifacts = ArtifactStore(root / "artifacts")
            clip, before, after = (
                artifacts.put_bytes(value, media_type)
                for value, media_type in (
                    (b"clip", "video/mp4"),
                    (b"before", "image/png"),
                    (b"after", "image/png"),
                )
            )
            for reference in (clip, before, after):
                store.register_artifact(reference)
            with store.session() as session:
                source = Source(
                    kind="local_file", locator="match.mp4", content_sha256="a" * 64
                )
                segment = Segment(source=source, start_ms=0, end_ms=30_000)
                series = Series(segment=segment, target_team="Fnatic", opponent="MKOI")
                game = MapGame(
                    series=series,
                    ordinal=1,
                    official_map="Ascent",
                    completed=True,
                    metadata_json={"meta_window_id": "window-a"},
                )
                round_ = Round(
                    map_game=game,
                    number=1,
                    setup_start_ms=0,
                    live_start_ms=1_000,
                    resolution_ms=20_000,
                )
                interval = StateInterval(
                    segment=segment,
                    round=round_,
                    start_ms=1_000,
                    end_ms=20_000,
                    broadcast_state="live_observer_feed",
                    game_state="official_round",
                )
                sample = RawSample(
                    state_interval=interval,
                    timestamp_ms=5_000,
                    payload_json={
                        "coverage": "visible",
                        "clip_sha256": clip.sha256,
                        "before_crop_sha256": before.sha256,
                        "after_crop_sha256": after.sha256,
                    },
                )
                detection = Detection(
                    raw_sample=sample,
                    detector_key="killfeed-roi@1.0",
                    label="kill",
                    output_json={
                        "fact_id": "fact-1",
                        "value": {"killer": "Boaster", "victim": "flyuh"},
                        "coverage": "visible",
                    },
                    detector_confidence=0.98,
                )
                observation = Observation(
                    detection=detection,
                    kind="kill",
                    value_json={
                        "extracted_observation_id": "obs-1",
                        "value": {"killer": "Boaster", "victim": "flyuh"},
                    },
                    source_timestamp_ms=5_000,
                )
                session.add(observation)
                session.flush()
                game_id, detection_id, observation_id = (
                    game.id,
                    detection.id,
                    observation.id,
                )

            service = ReviewService(store)
            items = service.review_items(map_game_id=game_id)
            detection_item = next(item for item in items if item.kind == "vision_detection")
            observation_item = next(item for item in items if item.kind == "vision_observation")
            self.assertEqual(detection_item.target_id, detection_id)
            self.assertEqual(observation_item.target_id, observation_id)
            self.assertEqual([item.not_correctable for item in items], [None] * len(items))
            self.assertEqual(detection_item.source_evidence[0]["clip_url"], f"/api/workflow/evidence/{clip.sha256}")
            self.assertEqual(
                [row["role"] for row in detection_item.source_evidence[1:]],
                ["before", "after"],
            )

            accepted = service.apply_correction(
                correction_kind="detection",
                map_game_id=game_id,
                target_id=detection_id,
                replacement={"decision": "accept"},
                reason="Verified in the source clip.",
                author="analyst@example.com",
                review_item_key=detection_item.key,
            )
            rejected = service.apply_correction(
                correction_kind="observation",
                map_game_id=game_id,
                target_id=observation_id,
                replacement={"decision": "reject"},
                reason="The row belongs to a replay.",
                author="analyst@example.com",
                review_item_key=observation_item.key,
            )

            self.assertEqual(accepted.target_type, "detections")
            self.assertEqual(rejected.target_type, "observations")
            self.assertIn("vision_observations", accepted.stale_stage_keys)
            with store.session() as session:
                self.assertEqual(session.get(Detection, detection_id).label, "kill")
                self.assertEqual(session.get(Observation, observation_id).kind, "kill")
                stale = {
                    row.stage_key
                    for row in session.scalars(select(StageRun))
                    if row.map_game_id == game_id and row.stale
                }
            self.assertEqual(stale, set())
            self.assertNotIn(
                detection_item.key,
                {
                    item.key
                    for item in service.review_items(map_game_id=game_id)
                },
            )
            store.close()


if __name__ == "__main__":
    unittest.main()
