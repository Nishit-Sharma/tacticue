import tempfile
import unittest
from pathlib import Path

from sqlalchemy import select

from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import (
    Detection,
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
from wayfinder.pipeline import downstream_stages_for_correction
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


class SelectiveInvalidationTests(unittest.TestCase):
    def test_one_replay_correction_stales_only_its_map_game_and_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            artifact_store = ArtifactStore(root / "artifacts")
            artifact = store.register_artifact(artifact_store.put_bytes(b"recomputed"))
            with store.session() as session:
                source = Source(kind="local_file", locator="series.mp4", content_sha256="b" * 64)
                segment = Segment(source=source, start_ms=0, end_ms=120_000)
                series = Series(segment=segment, target_team="Fnatic", opponent="GIANTX")
                affected = MapGame(
                    series=series,
                    ordinal=1,
                    official_map="Ascent",
                    completed=True,
                    metadata_json={
                        "critical_ambiguities": [
                            {
                                "code": "replay_boundary",
                                "message": "Replay boundary is unresolved.",
                                "start_ms": 20_000,
                                "end_ms": 22_000,
                            }
                        ]
                    },
                )
                unrelated = MapGame(
                    series=series,
                    ordinal=2,
                    official_map="Haven",
                    completed=True,
                )
                affected_round = Round(
                    map_game=affected,
                    number=1,
                    setup_start_ms=0,
                    live_start_ms=2_000,
                    resolution_ms=19_000,
                )
                unrelated_round = Round(
                    map_game=unrelated,
                    number=1,
                    setup_start_ms=60_000,
                    live_start_ms=62_000,
                    resolution_ms=79_000,
                )
                affected_interval = StateInterval(
                    segment=segment,
                    round=affected_round,
                    start_ms=0,
                    end_ms=20_000,
                    broadcast_state="live_observer_feed",
                    game_state="official_round",
                )
                replay = StateInterval(
                    segment=segment,
                    start_ms=20_000,
                    end_ms=22_000,
                    broadcast_state="replay",
                    game_state="none",
                )
                unrelated_interval = StateInterval(
                    segment=segment,
                    round=unrelated_round,
                    start_ms=60_000,
                    end_ms=80_000,
                    broadcast_state="live_observer_feed",
                    game_state="official_round",
                )
                affected_inference, affected_recommendation = _claim(affected_interval, 5_000)
                unrelated_inference, unrelated_recommendation = _claim(
                    unrelated_interval, 65_000
                )
                session.add_all(
                    [
                        affected_inference,
                        affected_recommendation,
                        unrelated_inference,
                        unrelated_recommendation,
                        replay,
                    ]
                )
                session.flush()
                affected_id, unrelated_id, replay_id = affected.id, unrelated.id, replay.id
                affected_inference_id = affected_inference.id
                affected_recommendation_id = affected_recommendation.id
                unrelated_inference_id = unrelated_inference.id
                unrelated_recommendation_id = unrelated_recommendation.id

            stages = downstream_stages_for_correction("live_replay")
            for map_game_id in (affected_id, unrelated_id):
                for stage in stages:
                    run, _ = store.get_or_create_stage_run(
                        map_game_id=map_game_id,
                        job_key=f"map-game:{map_game_id}",
                        stage_key=stage,
                        idempotency_key=f"map-game:{map_game_id}:{stage}:v1",
                    )
                    store.complete_stage_run(run.id, artifact.id)

            service = ReviewService(store)
            self.assertFalse(service.readiness(affected_id).ready)
            self.assertTrue(service.readiness(unrelated_id).ready)
            item = service.review_items(map_game_id=affected_id)[0]
            service.apply_correction(
                correction_kind="live_replay",
                map_game_id=affected_id,
                target_id=replay_id,
                replacement={"broadcast_state": "live_observer_feed"},
                reason="Reviewed replay transition.",
                author="analyst@example.com",
                review_item_key=item.key,
            )

            with store.session() as session:
                runs = list(session.scalars(select(StageRun).order_by(StageRun.id)))
                stale_by_map = {
                    map_game_id: {run.stage_key for run in runs if run.map_game_id == map_game_id and run.stale}
                    for map_game_id in (affected_id, unrelated_id)
                }
                self.assertEqual(stale_by_map[affected_id], set(stages))
                self.assertEqual(stale_by_map[unrelated_id], set())
                self.assertTrue(session.get(Inference, affected_inference_id).stale)
                self.assertTrue(session.get(Recommendation, affected_recommendation_id).stale)
                self.assertFalse(session.get(Inference, unrelated_inference_id).stale)
                self.assertFalse(session.get(Recommendation, unrelated_recommendation_id).stale)

            self.assertFalse(service.readiness(affected_id).ready)
            self.assertEqual(service.ready_map_games(), [unrelated_id])

            for stage in stages:
                run, _ = store.get_or_create_stage_run(
                    map_game_id=affected_id,
                    job_key=f"map-game:{affected_id}",
                    stage_key=stage,
                    idempotency_key=f"map-game:{affected_id}:{stage}:v2",
                )
                store.complete_stage_run(run.id, artifact.id)

            self.assertTrue(service.readiness(affected_id).ready)
            self.assertEqual(service.ready_map_games(), [affected_id, unrelated_id])
            store.close()


def _claim(interval: StateInterval, timestamp_ms: int) -> tuple[Inference, Recommendation]:
    sample = RawSample(state_interval=interval, timestamp_ms=timestamp_ms)
    detection = Detection(
        raw_sample=sample,
        detector_key="fixture:v1",
        label="setup",
        output_json={"site": "A"},
        detector_confidence=0.9,
    )
    observation = Observation(
        detection=detection,
        kind="setup",
        value_json={"site": "A"},
        source_timestamp_ms=timestamp_ms,
    )
    inference = Inference(
        kind="tendency",
        summary="A pressure",
        claim_confidence=0.8,
        sample_size=1,
        observations=[observation],
    )
    recommendation = Recommendation(
        text="Retain B support.",
        claim_confidence=0.7,
        inferences=[inference],
    )
    return inference, recommendation


if __name__ == "__main__":
    unittest.main()
