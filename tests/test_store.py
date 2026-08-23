import tempfile
import unittest
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import DatabaseError

from backend.serializers import serialize_detection, serialize_inference
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import (
    Artifact,
    Detection,
    GroundTruthCorrection,
    Inference,
    MapGame,
    Observation,
    RawSample,
    Recommendation,
    Round,
    Segment,
    Series,
    Source,
    StageRun,
    StateInterval,
)
from wayfinder.store import WayfinderStore


class StoreTests(unittest.TestCase):
    def test_provenance_persistence_idempotency_and_corrections(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact_store = ArtifactStore(root / "artifacts")
            reference = artifact_store.put_bytes(b"reviewed frame", "image/png")
            store = WayfinderStore(root / "wayfinder.sqlite3")
            artifact = store.register_artifact(reference)

            with store.session() as session:
                source = Source(kind="local_file", locator="fnatic-vs-giantx.mp4", content_sha256="a" * 64)
                segment = Segment(source=source, start_ms=0, end_ms=90_000, broadcast_state="live_observer")
                series = Series(segment=segment, external_id="vlr:1", target_team="Fnatic", opponent="GIANTX")
                map_game = MapGame(series=series, ordinal=1, official_map="Ascent")
                round_obj = Round(map_game=map_game, number=1, setup_start_ms=1_000, live_start_ms=25_000)
                interval = StateInterval(
                    segment=segment,
                    round=round_obj,
                    start_ms=1_000,
                    end_ms=40_000,
                    broadcast_state="live_observer",
                    game_state="official_round",
                    round_stage="setup",
                    detector_confidence=0.98,
                )
                replay = StateInterval(
                    segment=segment,
                    start_ms=40_000,
                    end_ms=45_000,
                    broadcast_state="replay",
                    game_state="none",
                    detector_confidence=0.99,
                )
                raw_sample = RawSample(
                    state_interval=interval,
                    timestamp_ms=5_000,
                    artifact_id=artifact.id,
                    payload_json={"frame": 150},
                )
                detection = Detection(
                    raw_sample=raw_sample,
                    detector_key="hud:v1",
                    label="barrier_up",
                    output_json={"visible": True},
                    detector_confidence=0.91,
                )
                observation = Observation(
                    detection=detection,
                    kind="round_setup",
                    value_json={"site": "A"},
                    source_timestamp_ms=5_000,
                )
                inference = Inference(
                    kind="opening_tendency",
                    summary="Fnatic pressures A Main",
                    claim_confidence=0.7,
                    sample_size=1,
                    observations=[observation],
                )
                recommendation = Recommendation(
                    text="Retain mid and B flexibility",
                    claim_confidence=0.6,
                    inferences=[inference],
                )
                session.add_all([recommendation, replay])
                session.flush()
                detection_id = detection.id
                recommendation_id = recommendation.id

            stage, created = store.get_or_create_stage_run(
                job_key="fnatic-scout", stage_key="deep_hud", idempotency_key="source:a:deep_hud"
            )
            store.complete_stage_run(stage.id, artifact.id)
            duplicate, duplicate_created = store.get_or_create_stage_run(
                job_key="fnatic-scout", stage_key="deep_hud", idempotency_key="source:a:deep_hud"
            )
            self.assertTrue(created)
            self.assertFalse(duplicate_created)
            self.assertEqual(stage.id, duplicate.id)
            self.assertEqual(duplicate.output_artifact_id, artifact.id)
            other_artifact = store.register_artifact(artifact_store.put_bytes(b"different output"))
            with self.assertRaises(ValueError):
                store.complete_stage_run(stage.id, other_artifact.id)

            correction = store.apply_correction(
                target_type="detections",
                target_id=detection_id,
                replacement_json={"label": "barrier_down"},
                reason="Analyst reviewed the source frame",
                reviewer="analyst@example.com",
                stale_stage_keys=["dossier", "deep_hud", "dossier"],
            )
            revised_correction = store.apply_correction(
                target_type="detections",
                target_id=detection_id,
                replacement_json={"label": "barrier_down", "reviewed": True},
                reason="Second analyst confirmed the review",
                reviewer="second-analyst@example.com",
                stale_stage_keys=["deep_hud"],
                supersedes_id=correction.id,
            )
            store.close()

            reopened = WayfinderStore(root / "wayfinder.sqlite3")
            self.assertEqual(reopened.journal_mode(), "wal")
            with reopened.session() as session:
                recommendation = session.get(Recommendation, recommendation_id)
                observation = recommendation.inferences[0].observations[0]
                original = observation.detection
                self.assertEqual(
                    original.raw_sample.state_interval.round.map_game.series.segment.source.locator,
                    "fnatic-vs-giantx.mp4",
                )
                self.assertEqual(original.raw_sample.artifact.sha256, reference.sha256)
                self.assertIsNone(
                    session.scalar(
                        select(StateInterval).where(StateInterval.broadcast_state == "replay")
                    ).round
                )
                self.assertEqual(original.label, "barrier_up")
                stored_correction = session.get(GroundTruthCorrection, correction.id)
                self.assertEqual(stored_correction.target_id, original.id)
                self.assertEqual(stored_correction.stale_stage_keys, ["deep_hud", "dossier"])
                revised = session.get(GroundTruthCorrection, revised_correction.id)
                self.assertEqual(revised.supersedes.id, stored_correction.id)
                stored_stage = session.scalar(select(StageRun).where(StageRun.id == stage.id))
                self.assertTrue(stored_stage.stale)
                self.assertEqual(stored_stage.output_artifact.sha256, reference.sha256)
                self.assertEqual(serialize_detection(original)["detector_confidence"], 0.91)
                self.assertEqual(
                    serialize_inference(recommendation.inferences[0])["claim_confidence"], 0.7
                )

                original.label = "mutated"
                with self.assertRaises(DatabaseError):
                    session.flush()
                session.rollback()

                self.assertEqual(session.get(Detection, detection_id).label, "barrier_up")

            with reopened.session() as session:
                self.assertEqual(session.scalar(select(Artifact).where(Artifact.id == artifact.id)).size_bytes, 14)
                self.assertEqual(session.scalar(select(Source)).locator, "fnatic-vs-giantx.mp4")
                self.assertEqual(session.scalar(select(Segment)).broadcast_state, "live_observer")
                self.assertEqual(session.scalar(select(Series)).target_team, "Fnatic")
                self.assertEqual(session.scalar(select(MapGame)).official_map, "Ascent")
                self.assertEqual(session.scalar(select(Round)).number, 1)
                self.assertEqual(session.scalar(select(StateInterval)).round_stage, "setup")
                self.assertEqual(session.scalar(select(RawSample)).timestamp_ms, 5_000)
                self.assertEqual(session.scalar(select(Observation)).kind, "round_setup")
                self.assertEqual(session.scalar(select(Inference)).sample_size, 1)
                self.assertEqual(session.scalar(select(Recommendation)).claim_confidence, 0.6)

            reopened.close()


if __name__ == "__main__":
    unittest.main()
