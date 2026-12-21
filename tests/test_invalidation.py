import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sqlalchemy import select

from backend.recompute import _context, _source_stage_payload
from backend.workflow import LocalWorkflowService
from wayfinder.analysis import (
    AnalysisObservation,
    RoundContext,
    build_dossier,
    derive_round_tactics,
    derive_tactical_claims,
    rank_counterplay,
)
from wayfinder.artifacts import ArtifactReference, ArtifactStore
from wayfinder.corrections import effective_replacement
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
from wayfinder.pipeline import downstream_stages_for_correction
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


class SelectiveInvalidationTests(unittest.TestCase):
    def test_recomputed_outcomes_do_not_borrow_observation_evidence(self):
        game = {"id": 1, "official_map": "Ascent", "target_team": "Fnatic", "opponent": "GIANTX"}
        round_ = {"number": 1, "winner": "Fnatic", "resolution_ms": 9000}
        stored = {"end_ms": 9000, "observations": [{"evidence_ids": ["pressure"]}],
                  "outcome": {"id": "outcome:1:1", "value": "won", "timestamp_ms": 9000, "evidence_ids": ["outcome"]}}
        def context(data=round_, original=stored, **kwargs):
            return _context(original, data, game=game, target_team="Fnatic", meta_window_id="window", **kwargs)
        self.assertEqual(context().evidence_ids, ("outcome",))
        self.assertEqual(context(outcome_changed=True).evidence_ids, ())
        self.assertEqual(context(original={"end_ms": 9000, "observations": stored["observations"]}).evidence_ids, ())
        self.assertIsNone(context(data={**round_, "winner": "third team"}).won)
        self.assertIsNone(context(data={**round_, "winner": "FNC"}).won)
        self.assertFalse(context(data={**round_, "winner": "giantx"}).won)

    def test_recompute_uses_newest_uncorrected_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            artifacts = ArtifactStore(root / "artifacts")
            service = LocalWorkflowService(store, artifacts)
            with store.session() as session:
                source = Source(
                    kind="local_file", locator="fixture.mp4", content_sha256="f" * 64
                )
                segment = Segment(source=source, start_ms=0, end_ms=10_000)
                series = Series(segment=segment, target_team="Fnatic", opponent="GIANTX")
                game = MapGame(series=series, ordinal=1, official_map="Ascent")
                session.add(game)
                session.flush()
                game_id = game.id

            for name, payload, input_json in (
                ("old", {"version": "old"}, {}),
                ("corrected", {"version": "corrected"}, {"correction_id": 1}),
                ("new", {"version": "new"}, {}),
            ):
                service.runner.run_stage(
                    job_key=f"map-game:{game_id}",
                    stage_key="tactical_claims",
                    idempotency_key=f"baseline:{name}",
                    map_game_id=game_id,
                    input_json=input_json,
                    operation=lambda value=payload: artifacts.put_bytes(
                        json.dumps(value).encode(), "application/json"
                    ),
                )

            self.assertEqual(
                _source_stage_payload(
                    store, artifacts, game_id, "tactical_claims"
                ),
                {"version": "new"},
            )
            with store.session() as session:
                session.add(GroundTruthCorrection(map_game_id=game_id, target_type="map_games", target_id=game_id,
                    correction_kind="identity", replacement_json={}, reason="reviewed", reviewer="analyst"))
            with self.assertRaisesRegex(ValueError, "ambiguous uncorrected baselines"):
                _source_stage_payload(store, artifacts, game_id, "tactical_claims")
            store.close()

    def test_effective_replacement_merges_chains_and_fails_closed(self):
        def correction(
            id,
            replacement,
            *,
            kind="score",
            supersedes_id=None,
            map_game_id=1,
            review_item_key=None,
        ):
            return SimpleNamespace(
                id=id,
                target_type="rounds",
                target_id=7,
                correction_kind=kind,
                map_game_id=map_game_id,
                review_item_key=review_item_key,
                replacement_json=replacement,
                supersedes_id=supersedes_id,
            )

        root = correction(1, {"score_before": [0, 0], "score_after": [1, 0]})
        leaf = correction(2, {"score_after": [0, 1]}, supersedes_id=1)
        side = correction(3, {"side": "defense"}, kind="side")
        self.assertEqual(
            effective_replacement(
                [root, leaf, side], target_type="rounds", target_id=7
            ),
            {
                "score_before": [0, 0],
                "score_after": [0, 1],
                "side": "defense",
            },
        )

        historical_score = correction(8, {"winner": "Fnatic"})
        historical_round = correction(9, {"winner": "GIANTX"}, kind="round")
        historical_revision = correction(
            10,
            {"score_after": [0, 1]},
            supersedes_id=8,
        )
        self.assertEqual(
            effective_replacement(
                [historical_score, historical_round, historical_revision],
                target_type="rounds",
                target_id=7,
            ),
            {"winner": "GIANTX", "score_after": [0, 1]},
        )

        malformed = (
            ([correction(4, {}, supersedes_id=99)], "missing predecessor"),
            (
                [root, leaf, correction(4, {}, supersedes_id=1)],
                "branches",
            ),
            (
                [
                    correction(5, {}, supersedes_id=6),
                    correction(6, {}, supersedes_id=5),
                ],
                "cycle",
            ),
            (
                [root, correction(7, {}, kind="side", supersedes_id=1)],
                "outside its correction scope",
            ),
        )
        for rows, message in malformed:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                effective_replacement(rows, target_type="rounds", target_id=7)

    def test_recompute_filters_replay_evidence_and_preserves_unrelated_map(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            artifacts = ArtifactStore(root / "artifacts")
            service = LocalWorkflowService(store, artifacts)
            meta_window_id = service.meta_windows()[0]["id"]
            evidence = []
            for name in ("affected", "unrelated"):
                reference = artifacts.put_bytes(name.encode(), "video/mp4")
                store.register_artifact(reference)
                evidence.append(reference.sha256)
            outcome_evidence = []
            for name in ("outcome-affected", "outcome-unrelated"):
                reference = artifacts.put_bytes(name.encode(), "image/jpeg")
                store.register_artifact(reference)
                outcome_evidence.append(reference.sha256)

            with store.session() as session:
                source = Source(
                    kind="local_file", locator="fixture.mp4", content_sha256="c" * 64
                )
                segment = Segment(source=source, start_ms=0, end_ms=40_000)
                series = Series(segment=segment, target_team="Fnatic", opponent="GIANTX")
                games = [
                    MapGame(
                        series=series,
                        ordinal=index,
                        official_map=official_map,
                        completed=True,
                        metadata_json={"meta_window_id": meta_window_id},
                    )
                    for index, official_map in enumerate(("Ascent", "Haven"), 1)
                ]
                rounds = [
                    Round(
                        map_game=game,
                        number=1,
                        setup_start_ms=offset,
                        live_start_ms=offset + 1_000,
                        resolution_ms=offset + 9_000,
                        winner="Fnatic",
                        metadata_json={"side": "attack"},
                    )
                    for game, offset in zip(games, (0, 20_000))
                ]
                intervals = [
                    StateInterval(
                        segment=segment,
                        round=round_,
                        start_ms=offset + 1_000,
                        end_ms=offset + 9_000,
                        broadcast_state="live_observer_feed",
                        game_state="official_round",
                    )
                    for round_, offset in zip(rounds, (0, 20_000))
                ]
                session.add_all(intervals)
                session.flush()
                game_ids = [row.id for row in games]
                round_ids = [row.id for row in rounds]
                interval_ids = [row.id for row in intervals]

            # Synthetic provenance fixtures; these bytes are not real video.
            for sha, offset in zip(evidence, (0, 20_000)):
                with store.session() as session:
                    artifact = session.scalar(select(Artifact).where(Artifact.sha256 == sha))
                    reference = ArtifactReference(artifact.sha256, artifact.relative_path, artifact.size_bytes, artifact.media_type)
                store._record_source_clip(reference, source_sha256="c" * 64, start_ms=offset + 3_000, end_ms=offset + 5_000)
            # Synthetic label documents exercise provenance validation, not real match review.
            label_base = {
                "schema_version": "candidate-1.1", "source_sha256": "c" * 64,
                "map_game_ordinal": 1, "reviewer": "fixture analyst",
                "reviewed_round_scope": {"review_status": "human_reviewed", "round_count": 1, "round_ids": ["1"],
                                         "killfeed_event_counts": {"1": 1}},
                "killfeed_events": [{"round_id": "1", "timestamp_ms": 3500, "source_timestamp_ms": 3500,
                                     "evidence": "crop-sha256:" + "d" * 64, "killer": "Alfajer",
                                     "victim": "Cloud", "review_status": "human_reviewed"}],
                "spike_detonation_deaths": [{"round_id": "1", "start_ms": 4000, "end_ms": 4100,
                                             "source_start_ms": 4000, "source_end_ms": 4100,
                                             "tactical_interpretation": "fixture", "players": ["Cloud"],
                                             "cause": "spike_detonation", "ordinary_kills": False,
                                             "review_status": "human_reviewed"}],
            }
            labeled_ref = artifacts.put_bytes(json.dumps(label_base).encode(), "application/vnd.wayfinder.reviewed-labels+json")
            store.register_artifact(labeled_ref)
            empty_labels = {**label_base, "reviewed_round_scope": {**label_base["reviewed_round_scope"],
                            "killfeed_event_counts": {"1": 0}}, "killfeed_events": [], "spike_detonation_deaths": []}
            empty_ref = artifacts.put_bytes(json.dumps(empty_labels).encode(), "application/vnd.wayfinder.reviewed-labels+json")
            store.register_artifact(empty_ref)

            contexts = [
                RoundContext(
                    meta_window_id=meta_window_id,
                    map_game_id=str(game_id),
                    round_number=1,
                    observed_at_ms=offset + 9_000,
                    official_map=official_map,
                    target_team="Fnatic",
                    opponent="GIANTX",
                    side="attack",
                    won=True,
                    evidence_ids=(evidence_id,),
                )
                for game_id, official_map, offset, evidence_id in zip(
                    game_ids, ("Ascent", "Haven"), (0, 20_000), outcome_evidence
                )
            ]
            observations = [
                AnalysisObservation(
                    id=f"{label}-pressure",
                    context=context,
                    timestamp_ms=offset + 2_500,
                    kind="pressure_commitment",
                    value="A Main->B Site",
                    location="A Main",
                    attributes={
                        "pressure_location": "A Main",
                        "commitment_location": "B Site",
                        "pivot_locations": ["Middle"],
                    },
                    evidence_ids=(evidence_id,),
                    reviewed=True,
                )
                for label, context, offset, evidence_id in zip(
                    ("affected", "unrelated"), contexts, (0, 20_000), evidence
                )
            ]
            observations.append(
                AnalysisObservation(
                    id="baseline-kill",
                    context=contexts[0],
                    timestamp_ms=3_000,
                    kind="kill",
                    value="baseline>Cloud",
                    player="baseline",
                    team_role="target_team",
                    attributes={
                        "killer": "baseline",
                        "killer_role": "target_team",
                        "victim": "Cloud",
                        "victim_role": "opponent",
                        "ordinary_kill": True,
                    },
                    evidence_ids=(evidence[0],),
                    reviewed=True,
                )
            )
            tactical = [
                derive_round_tactics(
                    context,
                    [row for row in observations if row.context == context],
                    live_start_ms=offset + 1_000,
                    end_ms=offset + 9_000,
                )
                for context, offset in zip(contexts, (0, 20_000))
            ]
            claims = derive_tactical_claims(
                observations, contexts, meta_window_id=meta_window_id
            )
            dossier = build_dossier(
                target_team="Fnatic",
                meta_window_id=meta_window_id,
                rounds=tactical,
                claims=claims,
                recommendations=rank_counterplay(claims),
                official_maps=("Ascent", "Haven"),
            ).to_dict()

            for game_id, round_id, interval_id, observation, tactical_round in zip(
                game_ids, round_ids, interval_ids, observations, tactical
            ):
                payloads = {
                    "canonical_game_state": {
                        "map_game_id": game_id,
                        "rounds": [{"id": round_id}],
                        "state_intervals": [{"id": interval_id}],
                    },
                    "deep_observations": [observation.to_dict()],
                    "tactical_claims": [tactical_round.to_dict()],
                    "dossier": dossier,
                }
                for stage_key, payload in payloads.items():
                    service.runner.run_stage(
                        job_key=f"map-game:{game_id}",
                        stage_key=stage_key,
                        idempotency_key=f"fixture:{game_id}:{stage_key}",
                        map_game_id=game_id,
                        operation=lambda value=payload: artifacts.put_bytes(
                            json.dumps(value, sort_keys=True).encode(),
                            "application/json",
                        ),
                    )
            aggregate = artifacts.put_bytes(
                json.dumps(dossier, sort_keys=True).encode(),
                "application/vnd.wayfinder.dossier+json",
            )
            service.runner.run_stage(
                job_key="fixture:aggregate",
                stage_key="dossier",
                idempotency_key="fixture:aggregate:dossier",
                input_json={
                    "target_team": "Fnatic",
                    "meta_window_id": meta_window_id,
                    "map_game_ids": game_ids,
                },
                operation=lambda: aggregate,
            )
            with store.session() as session:
                unrelated_before = {
                    row.stage_key: row.id
                    for row in session.scalars(
                        select(StageRun).where(StageRun.map_game_id == game_ids[1])
                    )
                }

            reviewed = service.apply_correction(
                correction_kind="round_observations",
                map_game_id=game_ids[0],
                target_id=round_ids[0],
                replacement={
                    "observations": [
                        {
                            "id": "reviewed-ordinary-kill",
                            "timestamp_ms": 3_500,
                            "kind": "kill",
                            "value": "Alfajer>Cloud",
                            "player": "Alfajer",
                            "team_role": "target_team",
                            "evidence_ids": [evidence[0]],
                            "attributes": {
                                "source_sha256": "c" * 64,
                                "killer": "Alfajer",
                                "killer_role": "target_team",
                                "victim": "Cloud",
                                "victim_role": "opponent",
                                "ordinary_kill": True,
                            },
                        },
                        {
                            "id": "reviewed-spike-death",
                            "timestamp_ms": 4_000,
                            "kind": "spike_detonation_death",
                            "value": "Cloud",
                            "player": "Cloud",
                            "team_role": "opponent",
                            "evidence_ids": [evidence[0]],
                            "attributes": {
                                "source_sha256": "c" * 64,
                                "cause": "spike_detonation",
                                "ordinary_kill": False,
                            },
                        },
                    ],
                    "reviewed_scope_complete_round_killfeed": True,
                    "reviewed_labels_sha256": labeled_ref.sha256,
                },
                reason="Reviewed the killfeed and spike detonation.",
                author="analyst@example.com",
            )
            labeled = service.dossier(
                target_team="Fnatic", meta_window_id=meta_window_id
            )
            labeled_rounds = {row["map_game_id"]: row for row in labeled["round_explorer"]["rounds"]}
            self.assertEqual(labeled_rounds[str(game_ids[0])]["outcome"]["evidence_ids"], [outcome_evidence[0]])
            ascent = next(
                row for row in labeled["map_playbooks"] if row["official_map"] == "Ascent"
            )
            self.assertEqual(ascent["combat_summary"]["ordinary_kill_count"], 1)
            self.assertEqual(ascent["combat_summary"]["spike_detonation_death_count"], 1)
            self.assertEqual(
                ascent["combat_summary"]["teams"][0]["ordinary_kills"], 1
            )

            service.apply_correction(
                correction_kind="round_observations",
                map_game_id=game_ids[0],
                target_id=round_ids[0],
                replacement={
                    "observations": [],
                    "reviewed_scope_complete_round_killfeed": True,
                    "reviewed_labels_sha256": empty_ref.sha256,
                },
                reason="Reviewed the Round and confirmed no killfeed events.",
                author="analyst@example.com",
                supersedes_id=reviewed["id"],
            )
            cleared = service.dossier(
                target_team="Fnatic", meta_window_id=meta_window_id
            )
            ascent = next(
                row for row in cleared["map_playbooks"] if row["official_map"] == "Ascent"
            )
            self.assertEqual(ascent["combat_summary"]["ordinary_kill_count"], 0)
            self.assertEqual(
                ascent["combat_summary"]["spike_detonation_death_count"], 0
            )

            service.apply_correction(
                correction_kind="live_replay",
                map_game_id=game_ids[0],
                target_id=interval_ids[0],
                replacement={"broadcast_state": "replay"},
                reason="Reviewed replay interval.",
                author="analyst@example.com",
            )
            corrected = service.dossier(
                target_team="Fnatic", meta_window_id=meta_window_id
            )
            corrected_rounds = {row["map_game_id"]: row for row in corrected["round_explorer"]["rounds"]}
            self.assertIsNone(corrected_rounds[str(game_ids[0])]["outcome"])
            self.assertEqual(corrected_rounds[str(game_ids[1])]["outcome"]["evidence_ids"], [outcome_evidence[1]])
            encoded = json.dumps(corrected)
            self.assertNotIn("affected-pressure", encoded)
            self.assertIn("unrelated-pressure", encoded)
            self.assertTrue(ReviewService(store, artifacts).readiness(game_ids[0]).ready)
            with store.session() as session:
                self.assertEqual(
                    session.get(StateInterval, interval_ids[0]).broadcast_state,
                    "live_observer_feed",
                )
                unrelated_after = {
                    row.stage_key: row.id
                    for row in session.scalars(
                        select(StageRun).where(StageRun.map_game_id == game_ids[1])
                    )
                }
            self.assertEqual(unrelated_after, unrelated_before)

            score = service.apply_correction(
                correction_kind="score",
                map_game_id=game_ids[0],
                target_id=round_ids[0],
                replacement={"score_before": [0, 0], "score_after": [1, 0]},
                reason="Reviewed the score HUD.",
                author="analyst@example.com",
            )
            service.apply_correction(
                correction_kind="score",
                map_game_id=game_ids[0],
                target_id=round_ids[0],
                replacement={"score_after": [0, 1]},
                reason="Revised the post-round score only.",
                author="analyst@example.com",
                supersedes_id=score["id"],
            )
            service.apply_correction(
                correction_kind="side",
                map_game_id=game_ids[0],
                target_id=round_ids[0],
                replacement={"side": "defense"},
                reason="Reviewed the team side.",
                author="analyst@example.com",
            )
            revised = service.dossier(
                target_team="Fnatic", meta_window_id=meta_window_id
            )["effective_ground_truth"][str(game_ids[0])]["rounds"][0]
            self.assertEqual(revised["score_before"], [0, 0])
            self.assertEqual(revised["score_after"], [0, 1])
            self.assertEqual(revised["side"], "defense")
            with store.session() as session:
                unrelated_after_revision = {
                    row.stage_key: row.id
                    for row in session.scalars(
                        select(StageRun).where(StageRun.map_game_id == game_ids[1])
                    )
                }
            self.assertEqual(unrelated_after_revision, unrelated_before)

            service.apply_correction(
                correction_kind="live_replay",
                map_game_id=game_ids[1],
                target_id=interval_ids[1],
                replacement={"broadcast_state": "replay"},
                reason="Second reviewed replay interval.",
                author="analyst@example.com",
            )
            sequential = service.dossier(
                target_team="Fnatic", meta_window_id=meta_window_id
            )
            self.assertEqual(
                set(sequential["effective_ground_truth"]),
                {str(game_ids[0]), str(game_ids[1])},
            )
            self.assertTrue(
                all(
                    row["broadcast_state"] == "replay"
                    for value in sequential["effective_ground_truth"].values()
                    for row in value["state_intervals"]
                )
            )
            store.close()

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
                                "correction_kind": "live_replay",
                                "target_id": 0,
                                "competing_facts": [
                                    {
                                        "correction_kind": "live_replay",
                                        "target_id": 0,
                                        "replacement": {
                                            "broadcast_state": "live_observer_feed"
                                        },
                                    }
                                ],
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
                metadata = json.loads(json.dumps(affected.metadata_json))
                ambiguity = metadata["critical_ambiguities"][0]
                ambiguity["target_id"] = replay_id
                ambiguity["competing_facts"][0]["target_id"] = replay_id
                affected.metadata_json = {
                    **metadata,
                    "critical_ambiguities": [ambiguity],
                }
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
            self.assertEqual(item.target_id, replay_id, item.to_dict())
            self.assertEqual(item.correction_kind, "live_replay", item.to_dict())
            correction = service.apply_correction(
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
                    input_json={"correction_id": correction.id},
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
