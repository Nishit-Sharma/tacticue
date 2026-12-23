import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend.workflow import LocalWorkflowService
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import GroundTruthCorrection, MapGame, Segment, Series, Source
from wayfinder.store import WayfinderStore


def _video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    if not writer.isOpened():
        raise RuntimeError("could not create MP4 fixture")
    try:
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        for _ in range(20):
            writer.write(frame)
    finally:
        writer.release()


class WorkflowApiTests(unittest.TestCase):
    def test_startup_recovers_pending_and_abandoned_batches_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "wayfinder.sqlite3"
            artifacts = ArtifactStore(root / "artifacts")
            store = WayfinderStore(database)
            service = LocalWorkflowService(store, artifacts)
            window = service.meta_windows()[0]["id"]

            abandoned = service.submit_batch(
                sources=["already-completed.mp4", "abandoned-pending.mp4"],
                target_team="Fnatic",
                meta_window_id=window,
            )
            pending = service.submit_batch(
                sources=["pending.mp4"],
                target_team="Fnatic",
                meta_window_id=window,
            )
            failed = service.submit_batch(
                sources=["failed.mp4"],
                target_team="Fnatic",
                meta_window_id=window,
            )

            completed_source = next(
                row
                for row in store.stage_runs_for_job(f"batch:{abandoned['id']}")
                if row.stage_key == "source:0"
            )
            completed_artifact = store.register_artifact(
                artifacts.put_bytes(b"{}", "application/json")
            )
            store.complete_stage_run(completed_source.id, completed_artifact.id)

            source_artifact = store.register_artifact(
                artifacts.put_bytes(b"owned-source", "video/mp4")
            )
            owned_source, _ = store.get_or_create_source(
                kind="local_file",
                locator="abandoned-pending.mp4",
                content_sha256=source_artifact.sha256,
            )
            unrelated_source, _ = store.get_or_create_source(
                kind="local_file",
                locator="unrelated.mp4",
                content_sha256="f" * 64,
            )
            acquire, _ = store.get_or_create_stage_run(
                job_key=service._source_job_key(abandoned["id"], 1),
                stage_key="source_acquire",
                idempotency_key="owned-source-acquire",
            )
            store.complete_stage_run(acquire.id, source_artifact.id)
            pending_acquire, _ = store.get_or_create_stage_run(
                job_key=service._source_job_key(pending["id"], 0),
                stage_key="source_acquire",
                idempotency_key="pending-source-acquire",
            )
            pending_acquire, acquired = store.claim_stage_run(
                pending_acquire.id,
                expected_updated_at_ms=pending_acquire.updated_at_ms,
            )
            self.assertTrue(acquired)
            broadcast_index, _ = store.get_or_create_stage_run(
                job_key=service._source_job_key(abandoned["id"], 1),
                stage_key="broadcast_index",
                idempotency_key="owned-broadcast-index",
            )
            broadcast_index, acquired = store.claim_stage_run(
                broadcast_index.id,
                expected_updated_at_ms=broadcast_index.updated_at_ms,
            )
            self.assertTrue(acquired)

            with store.session() as session:
                def map_game(source, name):
                    segment = Segment(source=source, start_ms=0, end_ms=1_000)
                    series = Series(
                        segment=segment,
                        target_team="Fnatic",
                        opponent="GiantX",
                        metadata_json={"meta_window_id": window},
                    )
                    game = MapGame(
                        series=series,
                        ordinal=1,
                        official_map=name,
                        metadata_json={"meta_window_id": window},
                    )
                    session.add(game)
                    session.flush()
                    return game.id

                owned_game_id = map_game(owned_source, "Ascent")
                unrelated_game_id = map_game(unrelated_source, "Bind")

            owned_running, _ = store.get_or_create_stage_run(
                job_key=f"map-game:{owned_game_id}",
                stage_key="deep_observations",
                idempotency_key="owned-running",
                map_game_id=owned_game_id,
            )
            owned_running, acquired = store.claim_stage_run(
                owned_running.id, expected_updated_at_ms=owned_running.updated_at_ms
            )
            self.assertTrue(acquired)
            owned_failed, _ = store.get_or_create_stage_run(
                job_key=f"map-game:{owned_game_id}",
                stage_key="tactical_claims",
                idempotency_key="owned-failed",
                map_game_id=owned_game_id,
            )
            owned_failed, acquired = store.claim_stage_run(
                owned_failed.id, expected_updated_at_ms=owned_failed.updated_at_ms
            )
            self.assertTrue(acquired)
            store.fail_stage_run(
                owned_failed.id,
                "review required",
                owner_updated_at_ms=owned_failed.updated_at_ms,
            )
            owned_completed, _ = store.get_or_create_stage_run(
                job_key=f"map-game:{owned_game_id}",
                stage_key="dossier",
                idempotency_key="owned-completed",
                map_game_id=owned_game_id,
            )
            store.complete_stage_run(owned_completed.id, completed_artifact.id)
            unrelated_running, _ = store.get_or_create_stage_run(
                job_key=f"map-game:{unrelated_game_id}",
                stage_key="deep_observations",
                idempotency_key="unrelated-running",
                map_game_id=unrelated_game_id,
            )
            unrelated_running, acquired = store.claim_stage_run(
                unrelated_running.id,
                expected_updated_at_ms=unrelated_running.updated_at_ms,
            )
            self.assertTrue(acquired)

            abandoned_outer = next(
                row
                for row in store.stage_runs_for_job(f"batch:{abandoned['id']}")
                if row.stage_key == "batch"
            )
            abandoned_outer, acquired = store.claim_stage_run(
                abandoned_outer.id,
                expected_updated_at_ms=abandoned_outer.updated_at_ms,
            )
            self.assertTrue(acquired)

            failed_outer = next(
                row
                for row in store.stage_runs_for_job(f"batch:{failed['id']}")
                if row.stage_key == "batch"
            )
            failed_outer, acquired = store.claim_stage_run(
                failed_outer.id,
                expected_updated_at_ms=failed_outer.updated_at_ms,
            )
            self.assertTrue(acquired)
            store.fail_stage_run(
                failed_outer.id,
                "invalid source",
                owner_updated_at_ms=failed_outer.updated_at_ms,
            )
            store.close()

            recovered_store = WayfinderStore(database)
            recovered = LocalWorkflowService(recovered_store, artifacts)
            attempted = []

            def reject_unfinished(source, **_kwargs):
                attempted.append(str(source))
                raise RuntimeError("fixture source unavailable")

            recovered.ingestor.ingest = reject_unfinished
            try:
                batch_ids = recovered.recoverable_batch_ids()
                self.assertEqual(batch_ids, [abandoned["id"], pending["id"]])
                for batch_id in batch_ids:
                    recovered.prepare_batch_recovery(batch_id)
                    if batch_id == abandoned["id"]:
                        # Source-owned stages remain untouched until its process fence is acquired.
                        self.assertEqual(
                            recovered_store.stage_run(broadcast_index.id).status,
                            "running",
                        )
                        self.assertEqual(
                            recovered_store.stage_run(owned_running.id).status,
                            "running",
                        )
                        self.assertEqual(
                            recovered_store.stage_run(owned_failed.id).status,
                            "failed",
                        )
                        self.assertEqual(
                            recovered_store.stage_run(owned_completed.id).status,
                            "completed",
                        )
                        self.assertEqual(
                            recovered_store.stage_run(unrelated_running.id).status,
                            "running",
                        )
                    if batch_id == pending["id"]:
                        self.assertEqual(
                            recovered_store.stage_run(pending_acquire.id).status,
                            "running",
                        )
                    recovered.run_batch(batch_id)

                self.assertEqual(
                    attempted,
                    ["abandoned-pending.mp4", "pending.mp4"],
                )
                abandoned_result = recovered.batch(abandoned["id"])
                self.assertEqual(abandoned_result["status"], "partial")
                self.assertEqual(
                    abandoned_result["sources"][0]["result"],
                    {},
                )
                self.assertEqual(recovered.batch(pending["id"])["status"], "partial")
                failed_result = recovered.batch(failed["id"])
                self.assertEqual(
                    (failed_result["status"], failed_result["error"]),
                    ("failed", "invalid source"),
                )
            finally:
                recovered_store.close()

    def test_batch_requires_an_exact_recorded_meta_window(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vod = root / "fnatic.mp4"
            _video(vod)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
            try:
                *choices, scrim = service.meta_windows()
                self.assertEqual((len(choices), scrim["id"]), (2, "no-official-match"))
                self.assertTrue(all(choice["roster_revisions"] for choice in choices))
                self.assertEqual(
                    {choice["competition_phase_id"] for choice in choices},
                    {"vct-emea-2025-stage2-groups", "valorant-champions-2025"},
                )
                champions = next(
                    choice["id"]
                    for choice in choices
                    if choice["competition_phase_id"] == "valorant-champions-2025"
                )
                self.assertGreater(len(champions), 128)
                submitted = service.submit_batch(
                    sources=[str(vod)],
                    target_team="NRG",
                    meta_window_id=champions,
                )
                self.assertEqual(submitted["meta_window_id"], champions)
                with self.assertRaisesRegex(ValueError, "256 characters"):
                    service.submit_batch(
                        sources=[str(vod)],
                        target_team="NRG",
                        meta_window_id="x" * 257,
                    )
                started = service.recoverable_batch_ids()
                self.assertEqual(started, [submitted["id"]])
                with self.assertRaisesRegex(ValueError, r"^This event is not known\. Reload the page, and start a new batch"):
                    service.submit_batch(
                        sources=[str(vod)],
                        target_team="Fnatic",
                        meta_window_id="Stage 2-ish",
                    )
                self.assertEqual(service.recoverable_batch_ids(), started, "nothing was started")
            finally:
                store.close()

    def test_batch_progressive_map_game_and_partial_dossier_contracts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vod = root / "fnatic.mp4"
            _video(vod)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
            try:
                window = service.meta_windows()[0]["id"]
                submitted = service.submit_batch(
                    sources=[str(vod), str(root / "missing.mp4")],
                    target_team="Fnatic",
                    meta_window_id=window,
                )
                batch_id = submitted["id"]
                service.run_batch(batch_id)
                batch = service.batch(batch_id)
                self.assertEqual(batch["status"], "partial")
                self.assertTrue(batch["partial"])
                self.assertEqual(
                    [row["status"] for row in batch["sources"]],
                    ["completed", "failed"],
                )

                duplicate = service.submit_batch(
                    sources=[str(vod), str(vod)],
                    target_team="Fnatic",
                    meta_window_id=window,
                )
                service.run_batch(duplicate["id"])
                duplicate = service.batch(duplicate["id"])
                self.assertFalse(duplicate["partial"])
                self.assertEqual([row["progress"] for row in duplicate["sources"]], [100, 100])

                source_id = batch["sources"][0]["result"]["source_id"]
                manifest_artifact_id = batch["sources"][0]["result"]["analysis"][
                    "manifest_artifact_id"
                ]
                with store.session() as session:
                    source = session.get(Source, source_id)
                    segment = Segment(source=source, start_ms=0, end_ms=60_000)
                    series = Series(
                        segment=segment,
                        target_team="Fnatic",
                        opponent="GIANTX",
                    )
                    game = MapGame(
                        series=series,
                        ordinal=1,
                        official_map="Ascent",
                        completed=True,
                        metadata_json={
                            "meta_window_id": window,
                            "signal_manifest_artifact_id": manifest_artifact_id,
                        },
                    )
                    session.add(game)
                    session.flush()
                    game_id = game.id
                progressive = service.batch(batch_id)
                self.assertEqual(progressive["map_games"][0]["official_map"], "Ascent")
                self.assertEqual(
                    progressive["map_games"][0]["blocking_review_item_keys"],
                    ["source_publication_pending"],
                    "a Map Game the published result does not contain is never ready",
                )
                self.assertFalse(progressive["map_games"][0]["ready"])

                progress = service.batch(batch_id, include_results=False)
                self.assertEqual(progress["map_games"], progressive["map_games"])
                self.assertEqual(progress["status"], "partial")
                self.assertEqual(progress["progress"], 100)
                for compact, detailed in zip(progress["sources"], progressive["sources"]):
                    self.assertNotIn("result", compact)
                    self.assertEqual(
                        compact,
                        {key: value for key, value in detailed.items() if key != "result"},
                    )

                dossier = service.dossier(
                    target_team="Fnatic", meta_window_id=window
                )
                self.assertTrue(dossier["partial"])
                self.assertIn("unknowns", dossier["emergency_brief"])

                service.runner.run_stage(
                    job_key="dossier:fnatic:stage-1:unknown",
                    stage_key="dossier",
                    idempotency_key="dossier:fnatic:stage-1:unknown:v1",
                    input_json={
                        "target_team": "Fnatic",
                        "meta_window_id": window,
                    },
                    operation=lambda: service.artifacts.put_bytes(
                        json.dumps(dossier).encode(), "application/json"
                    ),
                )
                self.assertTrue(
                    service.dossier(
                        target_team="Fnatic", meta_window_id=window
                    )["partial"]
                )

                complete_payload = {
                    **dossier,
                    "emergency_brief": {
                        **dossier["emergency_brief"],
                        "unknowns": [],
                    },
                    "pattern_library": {
                        **dossier["pattern_library"],
                        "unknowns": [],
                    },
                    "round_explorer": {
                        **dossier["round_explorer"],
                        "unknowns": [],
                    },
                    "map_playbooks": [
                        {**row, "unknowns": []} for row in dossier["map_playbooks"]
                    ],
                    "unknowns": [],
                }
                service.runner.run_stage(
                    job_key="dossier:fnatic:stage-1",
                    stage_key="dossier",
                    idempotency_key="dossier:fnatic:stage-1:v1",
                    input_json={
                        "target_team": "Fnatic",
                        "meta_window_id": window,
                    },
                    operation=lambda: service.artifacts.put_bytes(
                        json.dumps(complete_payload).encode(), "application/json"
                    ),
                )
                complete = service.dossier(
                    target_team="fnatic", meta_window_id=window
                )
                self.assertTrue(complete["partial"])
                self.assertTrue(any("per-kind Round coverage" in row for row in complete["unknowns"]))

                malformed = {**complete_payload, "round_explorer": {"rounds": [None], "unknowns": []}}
                service.runner.run_stage(
                    job_key="dossier:fnatic:malformed", stage_key="dossier", idempotency_key="dossier:fnatic:malformed",
                    input_json={"target_team": "Fnatic", "meta_window_id": window},
                    operation=lambda: service.artifacts.put_bytes(json.dumps(malformed).encode(), "application/json"),
                )
                self.assertTrue(service.dossier(target_team="Fnatic", meta_window_id=window)["partial"])

                invalid_payload = {
                    **complete_payload,
                    "emergency_brief": {
                        **complete_payload["emergency_brief"],
                        "ranked_counterplay": [{"record_type": "inference"}],
                    },
                }
                service.runner.run_stage(
                    job_key="dossier:fnatic:stage-1:invalid",
                    stage_key="dossier",
                    idempotency_key="dossier:fnatic:stage-1:invalid:v1",
                    input_json={
                        "target_team": "Fnatic",
                        "meta_window_id": window,
                    },
                    operation=lambda: service.artifacts.put_bytes(
                        json.dumps(invalid_payload).encode(), "application/json"
                    ),
                )
                self.assertTrue(
                    service.dossier(
                        target_team="Fnatic", meta_window_id=window
                    )["partial"]
                )

                with store.session() as session:
                    game = session.get(MapGame, game_id)
                    game.metadata_json = {
                        "critical_ambiguities": [
                            {
                                "code": "round_boundary",
                                "message": "Round boundary is unresolved.",
                            }
                        ]
                    }
                complete_payload["map_playbooks"] = [
                    {
                        "official_map": "Ascent",
                        "map_games": [str(game_id), "999"],
                        "round_count": 0,
                        "setups": [],
                        "mid_round_pivots": [],
                        "utility_usage": [],
                        "site_pressure": [],
                        "reactions": [],
                        "combat_summary": {
                            "teams": [],
                            "players": [],
                            "ordinary_kills": [],
                            "spike_detonation_deaths": [],
                        },
                        "claims": [],
                        "ranked_counterplay": [],
                        "unknowns": [],
                    }
                ]
                service.runner.run_stage(
                    job_key="dossier:fnatic:stage-1:blocked",
                    stage_key="dossier",
                    idempotency_key="dossier:fnatic:stage-1:blocked:v1",
                    input_json={
                        "target_team": "Fnatic",
                        "meta_window_id": window,
                    },
                    operation=lambda: service.artifacts.put_bytes(
                        json.dumps(complete_payload).encode(), "application/json"
                    ),
                )
                blocked = service.dossier(
                    target_team="Fnatic", meta_window_id=window
                )
                self.assertTrue(blocked["partial"])
                self.assertEqual(blocked["blocking_map_game_ids"], [game_id, 999])

                # A damaged persisted history must keep the dossier blocked.
                with store.session() as session:
                    parent = GroundTruthCorrection(
                        map_game_id=game_id, target_type="map_games", target_id=game_id,
                        replacement_json={}, reason="fixture", reviewer="reviewer",
                    )
                    session.add(parent)
                    session.flush()
                    session.add(GroundTruthCorrection(
                        map_game_id=game_id, target_type="map_games", target_id=999,
                        supersedes_id=parent.id, replacement_json={},
                        reason="corrupted cross-scope fixture", reviewer="reviewer",
                    ))
                damaged = service.dossier(target_team="Fnatic", meta_window_id=window)
                self.assertTrue(damaged["partial"])
                self.assertEqual(damaged["blocking_map_game_ids"], [game_id, 999])
            finally:
                store.close()

    def test_map_games_are_visible_before_the_outer_source_stage_finishes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vod = root / "fnatic.mp4"
            _video(vod)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
            try:
                window = service.meta_windows()[0]["id"]
                submitted = service.submit_batch(
                    sources=[str(vod)],
                    target_team="Fnatic",
                    meta_window_id=window,
                )
                source = service.ingestor.ingest(
                    vod,
                    target_team_hint="Fnatic",
                    job_key=service._source_job_key(submitted["id"], 0),
                )
                manifest = service.runner.run_stage(
                    job_key=service._source_job_key(submitted["id"], 0),
                    stage_key="reviewed_override_manifest",
                    idempotency_key=f"progressive-manifest:{submitted['id']}",
                    operation=lambda: service.artifacts.put_bytes(
                        b"{}", "application/vnd.wayfinder.reviewed-signals+json"
                    ),
                )
                with store.session() as session:
                    source_row = session.get(Source, source.source_id)
                    segment = Segment(source=source_row, start_ms=0, end_ms=60_000)
                    series = Series(
                        segment=segment,
                        target_team="Fnatic",
                        opponent="GIANTX",
                    )
                    session.add(
                        MapGame(
                            series=series,
                            ordinal=1,
                            official_map="Ascent",
                            completed=True,
                            metadata_json={
                                "meta_window_id": window,
                                "signal_manifest_artifact_id": manifest.artifact.id,
                            },
                        )
                    )

                progress = service.batch(submitted["id"])
                self.assertEqual(progress["sources"][0]["status"], "pending")
                self.assertEqual(
                    [row["official_map"] for row in progress["map_games"]], ["Ascent"]
                )
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
