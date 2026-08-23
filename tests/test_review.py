import tempfile
import unittest
from pathlib import Path

from sqlalchemy import select

from wayfinder.domain import MapGame, Round, Segment, Series, Source, StateInterval
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


class ReviewCorrectionTests(unittest.TestCase):
    def test_every_ground_truth_correction_is_validated_audited_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WayfinderStore(Path(directory) / "wayfinder.sqlite3")
            with store.session() as session:
                source = Source(kind="local_file", locator="match.mp4", content_sha256="a" * 64)
                segment = Segment(source=source, start_ms=0, end_ms=60_000)
                series = Series(
                    segment=segment,
                    target_team="Fnatic",
                    opponent="GIANTX",
                    metadata_json={},
                )
                game = MapGame(
                    series=series,
                    ordinal=1,
                    official_map="Ascent",
                    completed=True,
                    metadata_json={
                        "critical_ambiguities": [
                            {
                                "code": "replay_boundary",
                                "message": "Replay transition boundary is unresolved.",
                                "start_ms": 20_000,
                                "end_ms": 22_000,
                                "correction_kind": "live_replay",
                                "target_id": 1,
                                "source_evidence": [
                                    {
                                        "label": "Replay wipe",
                                        "timestamp_ms": 20_000,
                                        "clip_url": "/clips/replay-boundary.mp4",
                                    }
                                ],
                                "competing_facts": [
                                    {
                                        "label": "Live observer feed",
                                        "replacement": {
                                            "broadcast_state": "live_observer_feed"
                                        },
                                    }
                                ],
                                "effect": "Recomputes the canonical round timeline.",
                            }
                        ],
                        "ambiguities": ["target_team_identity_unresolved"],
                    },
                )
                round_obj = Round(
                    map_game=game,
                    number=1,
                    setup_start_ms=1_000,
                    live_start_ms=5_000,
                    resolution_ms=19_000,
                    metadata_json={
                        "critical_ambiguities": [
                            {
                                "code": "score_conflict",
                                "message": "Score sources disagree.",
                                "start_ms": 19_000,
                                "end_ms": 20_000,
                            }
                        ]
                    },
                )
                replay = StateInterval(
                    segment=segment,
                    start_ms=20_000,
                    end_ms=22_000,
                    broadcast_state="replay",
                    game_state="none",
                    evidence_json={"detector": "broadcast:v1", "label": "replay"},
                )
                session.add_all([round_obj, replay])
                session.flush()
                game_id, round_id, replay_id = game.id, round_obj.id, replay.id

            service = ReviewService(store)
            items = service.review_items(map_game_id=game_id)
            self.assertEqual(
                {item.kind for item in items}, {"critical_boundary", "identity_conflict"}
            )
            replay_item = next(item for item in items if item.code == "replay_boundary")
            replay_payload = replay_item.to_dict()
            self.assertEqual(replay_payload["correction_kind"], "live_replay")
            self.assertEqual(replay_payload["source_evidence"][0]["timestamp_ms"], 20_000)
            self.assertEqual(
                replay_payload["competing_facts"][0]["replacement"]["broadcast_state"],
                "live_observer_feed",
            )
            corrections = [
                service.apply_correction(
                    correction_kind="live_replay",
                    map_game_id=game_id,
                    target_id=replay_id,
                    replacement={"broadcast_state": "live_observer_feed"},
                    reason="Reviewed the transition frames.",
                    author="analyst@example.com",
                    review_item_key=replay_item.key,
                ),
                service.apply_correction(
                    correction_kind="interval",
                    map_game_id=game_id,
                    target_id=replay_id,
                    replacement={"start_ms": 20_100, "end_ms": 21_900},
                    reason="Aligned to the wipe boundaries.",
                    author="analyst@example.com",
                ),
                service.apply_correction(
                    correction_kind="identity",
                    map_game_id=game_id,
                    target_id=game_id,
                    replacement={"target_broadcast_slot": "left"},
                    reason="Confirmed from the roster slate.",
                    author="analyst@example.com",
                ),
                service.apply_correction(
                    correction_kind="map_revision",
                    map_game_id=game_id,
                    target_id=game_id,
                    replacement={"map_revision": "vct-2026-stage-2"},
                    reason="Matched the patch window.",
                    author="analyst@example.com",
                ),
                service.apply_correction(
                    correction_kind="score",
                    map_game_id=game_id,
                    target_id=round_id,
                    replacement={"score_before": [0, 0], "score_after": [1, 0]},
                    reason="Confirmed from the post-round HUD.",
                    author="analyst@example.com",
                ),
                service.apply_correction(
                    correction_kind="round",
                    map_game_id=game_id,
                    target_id=round_id,
                    replacement={"live_start_ms": 5_100},
                    reason="Barrier-down frame reviewed.",
                    author="analyst@example.com",
                ),
                service.apply_correction(
                    correction_kind="side",
                    map_game_id=game_id,
                    target_id=round_id,
                    replacement={"side": "attack"},
                    reason="Confirmed from team HUD orientation.",
                    author="analyst@example.com",
                ),
            ]
            duplicate = service.apply_correction(
                correction_kind="live_replay",
                map_game_id=game_id,
                target_id=replay_id,
                replacement={"broadcast_state": "live_observer_feed"},
                reason="Reviewed the transition frames.",
                author="analyst@example.com",
                review_item_key=replay_item.key,
            )

            self.assertEqual(duplicate.id, corrections[0].id)
            self.assertEqual(len(service.corrections(game_id)), 7)
            audit = service.correction_dict(corrections[0])
            self.assertEqual(audit["author"], "analyst@example.com")
            self.assertGreater(audit["created_at_ms"], 0)
            self.assertEqual(audit["original"]["broadcast_state"], "replay")
            self.assertEqual(audit["replacement"]["broadcast_state"], "live_observer_feed")
            self.assertTrue(audit["recompute_keys"])
            self.assertNotIn(
                replay_item.key,
                {item.key for item in service.review_items(map_game_id=game_id)},
            )

            with self.assertRaisesRegex(ValueError, "supported fact"):
                service.apply_correction(
                    correction_kind="live_replay",
                    map_game_id=game_id,
                    target_id=replay_id,
                    replacement={"broadcast_state": "replay_transition"},
                    reason="This valid state was not the reviewed fact.",
                    author="analyst@example.com",
                    review_item_key=replay_item.key,
                )

            with store.session() as session:
                original_replay = session.get(StateInterval, replay_id)
                original_round = session.get(Round, round_id)
                original_game = session.get(MapGame, game_id)
                self.assertEqual(original_replay.broadcast_state, "replay")
                self.assertEqual((original_replay.start_ms, original_replay.end_ms), (20_000, 22_000))
                self.assertEqual(original_round.live_start_ms, 5_000)
                self.assertEqual(original_game.official_map, "Ascent")
                self.assertEqual(len(list(session.scalars(select(type(corrections[0]))))), 7)

            with self.assertRaisesRegex(ValueError, "canonical broadcast_state"):
                service.apply_correction(
                    correction_kind="live_replay",
                    map_game_id=game_id,
                    target_id=replay_id,
                    replacement={"broadcast_state": "probably_live"},
                    reason="Invalid on purpose.",
                    author="analyst@example.com",
                )
            store.close()


if __name__ == "__main__":
    unittest.main()
