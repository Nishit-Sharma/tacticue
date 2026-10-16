import tempfile
import unittest
from pathlib import Path

from sqlalchemy import event

from wayfinder.domain import (
    Detection, GroundTruthCorrection, MapGame, Observation, RawSample, Round,
    Segment, Series, Source, StageRun, StateInterval,
)
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


def _games(store, count, *, with_vision=False):
    with store.session() as session:
        source = Source(kind="local_file", locator="fixture.mp4", content_sha256="a" * 64)
        segment = Segment(source=source, start_ms=0, end_ms=count * 30_000)
        series = Series(segment=segment, target_team="Fnatic", opponent="MKOI")
        games = []
        for index in range(count):
            game = MapGame(series=series, ordinal=index + 1, official_map="Ascent", completed=True)
            round_ = Round(map_game=game, number=1, setup_start_ms=index * 30_000)
            if with_vision:
                session.add(_kill(round_, segment, {"version": "active"}))
            session.add(game)
            games.append(game)
        session.flush()
        return [game.id for game in games]


def _kill(round_, segment, provenance):
    interval = StateInterval(
        round=round_, segment=segment, start_ms=round_.setup_start_ms,
        end_ms=round_.setup_start_ms + 20_000,
        broadcast_state="live_observer_feed", game_state="official_round",
    )
    sample = RawSample(
        state_interval=interval, timestamp_ms=round_.setup_start_ms + 5_000,
        payload_json={"coverage": "visible", "provenance": provenance},
    )
    detection = Detection(
        raw_sample=sample, detector_key="fixture@1", label="kill",
        output_json={}, detector_confidence=0.99,
    )
    return Observation(detection=detection, kind="kill", value_json={}, source_timestamp_ms=sample.timestamp_ms)


class BulkReadinessTests(unittest.TestCase):
    def test_bulk_readiness_keeps_map_scope_provenance_and_stale_stage_rules(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WayfinderStore(Path(directory) / "wayfinder.sqlite3")
            ids = _games(store, 5)
            with store.session() as session:
                ready, ambiguous, incomplete, stale, vision = [session.get(MapGame, id_) for id_ in ids]
                ambiguous.metadata_json = {"critical_ambiguities": ["ambiguous-boundary"]}
                incomplete.completed = False
                session.add(GroundTruthCorrection(
                    correction_kind="score", map_game_id=stale.id, target_type="rounds",
                    target_id=stale.rounds[0].id, replacement_json={"winner": "Fnatic"},
                    reason="fixture", reviewer="reviewer", stale_stage_keys=["dossier", "vision_detections"],
                ))
                for index, status in enumerate(("completed", "failed")):
                    session.add(StageRun(
                        map_game_id=stale.id, job_key="stale", stage_key="dossier",
                        idempotency_key=f"stale:{index}", status=status,
                    ))
                session.add(_kill(vision.rounds[0], vision.series.segment, {"version": "active"}))
                session.add(_kill(vision.rounds[0], vision.series.segment, {"version": "old"}))
                for index, (status, stale_run, version) in enumerate((
                    ("completed", False, "active"), ("completed", True, "old"), ("failed", False, "old"),
                )):
                    session.add(StageRun(
                        map_game_id=vision.id, job_key="vision", stage_key="vision_detections",
                        idempotency_key=f"vision:{index}", status=status, stale=stale_run,
                        input_json={"version": version},
                    ))

            service = ReviewService(store)
            result = service.readiness_many()
            self.assertEqual([row.map_game_id for row in result], ids)
            self.assertEqual([row.ready for row in result], [True, False, False, False, False])
            self.assertEqual([len(row.blocking_review_item_keys) for row in result], [0, 1, 0, 0, 1])
            self.assertEqual(result[3].stale_stage_keys, ("dossier", "vision_detections"))
            self.assertEqual(service.ready_map_games(), [ids[0]])
            self.assertEqual(service.readiness_many([ids[4], ids[0], ids[4]]), [result[0], result[4]])
            self.assertEqual(service.readiness_many([]), [])
            for row in result:
                self.assertEqual(service.readiness(row.map_game_id), row)
            with self.assertRaisesRegex(ValueError, "map game 999 does not exist"):
                service.readiness_many([ids[0], 999])
            store.close()

    def test_bulk_reads_do_not_repeat_queries_for_each_map_game(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WayfinderStore(Path(directory) / "wayfinder.sqlite3")
            ids = _games(store, 24, with_vision=True)
            statements = []

            def capture(_connection, _cursor, statement, _parameters, _context, _many):
                if statement.lstrip().upper().startswith("SELECT"):
                    statements.append(statement)

            event.listen(store.engine, "before_cursor_execute", capture)
            try:
                service = ReviewService(store)
                single = service.readiness_many(ids[:1])
                single_count = len(statements)
                statements.clear()
                bulk = service.readiness_many(ids)
                bulk_count = len(statements)
            finally:
                event.remove(store.engine, "before_cursor_execute", capture)
            self.assertFalse(single[0].ready)
            self.assertTrue(all(not row.ready and len(row.blocking_review_item_keys) == 1 for row in bulk))
            self.assertLessEqual(bulk_count, single_count + 2)
            self.assertLessEqual(bulk_count, 12)
            store.close()

    def test_an_empty_store_has_no_ready_map_games(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WayfinderStore(Path(directory) / "wayfinder.sqlite3")
            service = ReviewService(store)
            self.assertEqual(service.readiness_many(), [])
            self.assertEqual(service.ready_map_games(), [])
            store.close()
