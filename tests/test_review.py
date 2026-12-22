import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlalchemy import select

from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import MapGame, Round, Segment, Series, Source, StateInterval
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


class ReviewCorrectionTests(unittest.TestCase):
    def test_interval_correction_cannot_overlap_replay_and_live(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WayfinderStore(Path(directory) / "wayfinder.sqlite3")
            with store.session() as session:
                source = Source(
                    kind="local_file", locator="match.mp4", content_sha256="e" * 64
                )
                segment = Segment(source=source, start_ms=0, end_ms=12_000)
                series = Series(segment=segment, target_team="NRG", opponent="GIANTX")
                game = MapGame(series=series, ordinal=1, official_map="Haven")
                round_obj = Round(
                    map_game=game,
                    number=1,
                    setup_start_ms=1_000,
                    live_start_ms=2_000,
                    resolution_ms=9_000,
                )
                round_two = Round(
                    map_game=game,
                    number=2,
                    setup_start_ms=9_000,
                    live_start_ms=10_000,
                    resolution_ms=11_000,
                )
                live = StateInterval(
                    segment=segment,
                    round=round_obj,
                    start_ms=1_000,
                    end_ms=9_000,
                    broadcast_state="live_observer_feed",
                    game_state="round_live",
                )
                replay = StateInterval(
                    segment=segment,
                    start_ms=9_000,
                    end_ms=11_000,
                    broadcast_state="replay",
                    game_state="none",
                )
                session.add_all((live, replay, round_two))
                session.flush()
                game_id, replay_id, round_id = game.id, replay.id, round_obj.id

            with self.assertRaisesRegex(ValueError, "must not overlap"):
                ReviewService(store).apply_correction(
                    correction_kind="interval",
                    map_game_id=game_id,
                    target_id=replay_id,
                    replacement={"start_ms": 8_000, "end_ms": 11_000},
                    reason="Invalid overlap.",
                    author="analyst@example.com",
                )
            with self.assertRaisesRegex(ValueError, "must be unique"):
                ReviewService(store).apply_correction(
                    correction_kind="round",
                    map_game_id=game_id,
                    target_id=round_id,
                    replacement={"number": 2},
                    reason="Invalid duplicate Round number.",
                    author="analyst@example.com",
                )
            store.close()

    def test_round_observations_are_reviewed_append_only_and_round_owned(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            artifacts = ArtifactStore(root / "artifacts")
            kill_evidence = artifacts.put_bytes(b"kill", "video/mp4")
            spike_evidence = artifacts.put_bytes(b"spike", "video/mp4")
            store.register_artifact(kill_evidence)
            store.register_artifact(spike_evidence)
            with store.session() as session:
                source = Source(
                    kind="local_file", locator="match.mp4", content_sha256="d" * 64
                )
                segment = Segment(source=source, start_ms=0, end_ms=20_000)
                series = Series(segment=segment, target_team="NRG", opponent="GIANTX")
                game = MapGame(series=series, ordinal=1, official_map="Haven", completed=True)
                round_obj = Round(
                    map_game=game,
                    number=1,
                    setup_start_ms=1_000,
                    live_start_ms=2_000,
                    resolution_ms=10_000,
                    metadata_json={"end_ms": 12_000},
                )
                intervals = (
                    StateInterval(
                        segment=segment,
                        round=round_obj,
                        start_ms=1_000,
                        end_ms=8_000,
                        broadcast_state="live_observer_feed",
                        game_state="round_live",
                    ),
                    StateInterval(
                        segment=segment,
                        start_ms=8_000,
                        end_ms=9_000,
                        broadcast_state="replay",
                        game_state="none",
                    ),
                    StateInterval(
                        segment=segment,
                        round=round_obj,
                        start_ms=9_000,
                        end_ms=12_000,
                        broadcast_state="live_observer_feed",
                        game_state="round_live",
                        round_stage="resolution",
                    ),
                )
                session.add_all(intervals)
                session.flush()
                game_id, round_id = game.id, round_obj.id

            # Synthetic provenance fixtures; these bytes are not real video.
            for evidence in (kill_evidence, spike_evidence):
                store._record_source_clip(evidence, source_sha256="d" * 64, start_ms=9_000, end_ms=12_000)

            observations = [
                {
                    "id": "reviewed:r1:kill",
                    "timestamp_ms": 10_500,
                    "kind": "kill",
                    "value": "brawk>Cloud",
                    "player": "brawk",
                    "team_role": "target_team",
                    "evidence_ids": [kill_evidence.sha256],
                    "attributes": {
                        "source_sha256": "d" * 64,
                        "killer": "brawk",
                        "killer_role": "target_team",
                        "victim": "Cloud",
                        "victim_role": "opponent",
                        "ordinary_kill": True,
                    },
                },
                {
                    "id": "reviewed:r1:spike-death",
                    "timestamp_ms": 11_000,
                    "kind": "spike_detonation_death",
                    "value": "Cloud",
                    "player": "Cloud",
                    "team_role": "opponent",
                    "evidence_ids": [spike_evidence.sha256],
                    "attributes": {
                        "source_sha256": "d" * 64,
                        "cause": "spike_detonation",
                        "ordinary_kill": False,
                    },
                },
            ]
            service = ReviewService(store, artifacts)
            with self.assertRaisesRegex(ValueError, "unless the reviewed killfeed is complete"):
                service.apply_correction(
                    correction_kind="round_observations",
                    map_game_id=game_id,
                    target_id=round_id,
                    replacement={"observations": []},
                    reason="Incomplete empty review.",
                    author="analyst@example.com",
                )
            correction = service.apply_correction(
                correction_kind="round_observations",
                map_game_id=game_id,
                target_id=round_id,
                replacement={"observations": observations},
                reason="Reviewed the round events.",
                author="analyst@example.com",
            )
            duplicate = service.apply_correction(
                correction_kind="round_observations",
                map_game_id=game_id,
                target_id=round_id,
                replacement={"observations": observations},
                reason="Reviewed the round events.",
                author="analyst@example.com",
            )
            self.assertEqual(duplicate.id, correction.id)
            self.assertEqual(
                service.correction_dict(correction)["replacement"]["observations"],
                observations,
            )

            unbound = [dict(observations[0], evidence_ids=["f" * 64])]
            with self.assertRaisesRegex(ValueError, "resolve to non-source artifacts"):
                service.apply_correction(
                    correction_kind="round_observations",
                    map_game_id=game_id,
                    target_id=round_id,
                    replacement={"observations": unbound},
                    reason="Unbound evidence.",
                    author="analyst@example.com",
                )

            replay_owned = [dict(observations[0], timestamp_ms=8_500)]
            with self.assertRaisesRegex(ValueError, "outside effective live"):
                service.apply_correction(
                    correction_kind="round_observations",
                    map_game_id=game_id,
                    target_id=round_id,
                    replacement={"observations": replay_owned},
                    reason="Replay is not reviewed live evidence.",
                    author="analyst@example.com",
                )

            invalid = [dict(observations[0], timestamp_ms=12_000)]
            with self.assertRaisesRegex(ValueError, "owning Round end"):
                service.apply_correction(
                    correction_kind="round_observations",
                    map_game_id=game_id,
                    target_id=round_id,
                    replacement={"observations": invalid},
                    reason="Outside the reviewed Round.",
                    author="analyst@example.com",
                )
            with self.assertRaisesRegex(ValueError, "map game 999999 does not exist"):
                service.corrections(999999)
            store.close()

    def test_supersession_is_same_scope_and_active_leaf_only(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WayfinderStore(Path(directory) / "wayfinder.sqlite3")
            with store.session() as session:
                source = Source(
                    kind="local_file", locator="match.mp4", content_sha256="b" * 64
                )
                segment = Segment(source=source, start_ms=0, end_ms=60_000)
                series = Series(segment=segment, target_team="Fnatic", opponent="GIANTX")
                games = [
                    MapGame(
                        series=series,
                        ordinal=ordinal,
                        official_map=name,
                        completed=True,
                    )
                    for ordinal, name in enumerate(("Ascent", "Haven"), 1)
                ]
                rounds = [
                    Round(
                        map_game=game,
                        number=1,
                        setup_start_ms=0,
                        live_start_ms=1_000,
                        resolution_ms=10_000,
                    )
                    for game in games
                ]
                session.add_all(rounds)
                session.flush()
                game_ids = [row.id for row in games]
                round_ids = [row.id for row in rounds]

            root = store.apply_correction(
                correction_kind="score",
                map_game_id=game_ids[0],
                target_type="rounds",
                target_id=round_ids[0],
                replacement_json={"score_before": [0, 0], "score_after": [1, 0]},
                reason="Initial score review.",
                reviewer="analyst@example.com",
                stale_stage_keys=(),
            )
            leaf = store.apply_correction(
                correction_kind="score",
                map_game_id=game_ids[0],
                target_type="rounds",
                target_id=round_ids[0],
                replacement_json={"score_after": [0, 1]},
                reason="Revised score review.",
                reviewer="analyst@example.com",
                stale_stage_keys=(),
                supersedes_id=root.id,
            )
            self.assertEqual(leaf.supersedes_id, root.id)

            invalid = (
                ({"supersedes_id": 999_999}, "does not exist"),
                ({"supersedes_id": root.id}, "active leaf"),
                (
                    {"supersedes_id": leaf.id, "correction_kind": "round"},
                    "match target, kind, Map Game, and review item",
                ),
                (
                    {"supersedes_id": leaf.id, "map_game_id": game_ids[1]},
                    "match target, kind, Map Game, and review item",
                ),
                (
                    {"supersedes_id": leaf.id, "review_item_key": "other-item"},
                    "match target, kind, Map Game, and review item",
                ),
                (
                    {"supersedes_id": leaf.id, "target_id": round_ids[1]},
                    "match target, kind, Map Game, and review item",
                ),
            )
            for index, (changes, message) in enumerate(invalid):
                values = {
                    "correction_kind": "score",
                    "map_game_id": game_ids[0],
                    "target_type": "rounds",
                    "target_id": round_ids[0],
                    "replacement_json": {"score_after": [1, 1]},
                    "reason": f"Invalid revision {index}.",
                    "reviewer": "analyst@example.com",
                    "stale_stage_keys": (),
                    **changes,
                }
                with self.subTest(index=index), self.assertRaisesRegex(ValueError, message):
                    store.apply_correction(**values)

            self.assertEqual(
                store.corrections_for_map_game(game_ids[0])[0].replacement_json,
                {"score_before": [0, 0], "score_after": [1, 0]},
            )

            timing = store.apply_correction(
                correction_kind="round",
                map_game_id=game_ids[0],
                target_type="rounds",
                target_id=round_ids[0],
                replacement_json={"setup_start_ms": 500},
                reason="Independent timing review.",
                reviewer="analyst@example.com",
                stale_stage_keys=(),
            )
            winner = store.apply_correction(
                correction_kind="round",
                map_game_id=game_ids[0],
                target_type="rounds",
                target_id=round_ids[0],
                replacement_json={"winner": "GIANTX"},
                reason="Independent winner review.",
                reviewer="analyst@example.com",
                stale_stage_keys=(),
            )
            self.assertNotEqual(timing.id, winner.id)
            with self.assertRaisesRegex(ValueError, "both own fields: winner"):
                store.apply_correction(
                    correction_kind="score",
                    map_game_id=game_ids[0],
                    target_type="rounds",
                    target_id=round_ids[0],
                    replacement_json={"winner": "Fnatic"},
                    reason="Conflicting score winner.",
                    reviewer="analyst@example.com",
                    stale_stage_keys=(),
                    supersedes_id=leaf.id,
                )
            with self.assertRaisesRegex(ValueError, "both own fields: score_after"):
                store.apply_correction(
                    correction_kind="score",
                    map_game_id=game_ids[0],
                    target_type="rounds",
                    target_id=round_ids[0],
                    replacement_json={"score_after": [2, 0]},
                    reason="Competing score root.",
                    reviewer="analyst@example.com",
                    stale_stage_keys=(),
                )
            with self.assertRaisesRegex(ValueError, "both own fields: score_after"):
                store.apply_correction(
                    correction_kind="score",
                    map_game_id=game_ids[0],
                    target_type="rounds",
                    target_id=round_ids[0],
                    replacement_json={"score_after": [2, 0]},
                    reason="Competing review-item score root.",
                    reviewer="analyst@example.com",
                    stale_stage_keys=(),
                    review_item_key="distinct-review-item",
                )

            other = WayfinderStore(store.database_path)
            barrier = threading.Barrier(2)

            def competing_root(owner_store, score):
                barrier.wait()
                return owner_store.apply_correction(
                    correction_kind="score",
                    map_game_id=game_ids[1],
                    target_type="rounds",
                    target_id=round_ids[1],
                    replacement_json={"score_after": score},
                    reason=f"Concurrent root {score}.",
                    reviewer="analyst@example.com",
                    stale_stage_keys=(),
                )

            try:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [
                        executor.submit(competing_root, owner_store, score)
                        for owner_store, score in zip(
                            (store, other), ([1, 0], [0, 1])
                        )
                    ]
                    outcomes = [future.exception(timeout=5) for future in futures]
                self.assertEqual(sum(outcome is None for outcome in outcomes), 1)
                self.assertTrue(
                    any(
                        isinstance(outcome, ValueError)
                        and "both own fields: score_after" in str(outcome)
                        for outcome in outcomes
                    )
                )
                concurrent_root = store.corrections_for_map_game(game_ids[1])[0]
                barrier = threading.Barrier(2)

                def competing_child(owner_store, score):
                    barrier.wait()
                    return owner_store.apply_correction(
                        correction_kind="score",
                        map_game_id=game_ids[1],
                        target_type="rounds",
                        target_id=round_ids[1],
                        replacement_json={"score_after": score},
                        reason=f"Concurrent child {score}.",
                        reviewer="analyst@example.com",
                        stale_stage_keys=(),
                        supersedes_id=concurrent_root.id,
                    )

                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [
                        executor.submit(competing_child, owner_store, score)
                        for owner_store, score in zip(
                            (store, other), ([2, 0], [0, 2])
                        )
                    ]
                    outcomes = [future.exception(timeout=5) for future in futures]
                self.assertEqual(sum(outcome is None for outcome in outcomes), 1)
                self.assertTrue(
                    any(
                        isinstance(outcome, ValueError)
                        and "active leaf" in str(outcome)
                        for outcome in outcomes
                    )
                )
                self.assertEqual(len(store.corrections_for_map_game(game_ids[1])), 2)
            finally:
                other.close()
            store.close()

    def test_review_resolution_uses_the_effective_leaf(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WayfinderStore(Path(directory) / "wayfinder.sqlite3")
            with store.session() as session:
                source = Source(
                    kind="local_file", locator="match.mp4", content_sha256="c" * 64
                )
                segment = Segment(source=source, start_ms=0, end_ms=60_000)
                series = Series(segment=segment, target_team="Fnatic", opponent="GIANTX")
                game = MapGame(
                    series=series, ordinal=1, official_map="Ascent", completed=True
                )
                round_obj = Round(
                    map_game=game,
                    number=1,
                    setup_start_ms=0,
                    live_start_ms=1_000,
                    resolution_ms=10_000,
                )
                session.add(round_obj)
                session.flush()
                game_id, round_id = game.id, round_obj.id
                game.metadata_json = {
                    "critical_ambiguities": [
                        {
                            "code": "score_conflict",
                            "message": "Score sources disagree.",
                            "correction_kind": "score",
                            "target_id": round_id,
                            "competing_facts": [
                                {
                                    "replacement": {
                                        "score_before": [0, 0],
                                        "score_after": [1, 0],
                                    }
                                },
                                {
                                    "replacement": {
                                        "score_before": [0, 0],
                                        "score_after": [0, 1],
                                    }
                                }
                            ],
                        }
                    ]
                }

            service = ReviewService(store)
            item = service.review_items(map_game_id=game_id)[0]
            root = service.apply_correction(
                correction_kind="score",
                map_game_id=game_id,
                target_id=round_id,
                replacement={"score_before": [0, 0], "score_after": [1, 0]},
                reason="Initial review.",
                author="analyst@example.com",
                review_item_key=item.key,
            )
            leaf = service.apply_correction(
                correction_kind="score",
                map_game_id=game_id,
                target_id=round_id,
                replacement={"score_after": [0, 1]},
                reason="Revised the supported post-round score.",
                author="analyst@example.com",
                review_item_key=item.key,
                supersedes_id=root.id,
            )
            self.assertEqual(leaf.replacement_json, {"score_after": [0, 1]})
            resolved = service.review_items(
                map_game_id=game_id, include_resolved=True
            )[0]
            self.assertEqual(resolved.resolved_by_correction_id, leaf.id)
            store.close()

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
            with self.assertRaisesRegex(ValueError, "start_ms < end_ms"):
                service.apply_correction(
                    correction_kind="interval",
                    map_game_id=game_id,
                    target_id=replay_id,
                    replacement={"end_ms": 20_050},
                    reason="Invalid partial interval revision.",
                    author="analyst@example.com",
                    supersedes_id=corrections[1].id,
                )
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
