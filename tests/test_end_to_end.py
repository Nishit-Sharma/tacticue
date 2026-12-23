from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from sqlalchemy import select

from backend.report import Report, _project_dossier_evidence, _valid_dossier_payload
from backend.workflow import LocalWorkflowService
from tests.generated import made_once
from wayfinder.analysis import RoundContext
from wayfinder.artifacts import ArtifactReference, ArtifactStore
from wayfinder.extraction.contract import ContractError
from wayfinder.domain import (
    MapGame,
    Round,
    Segment,
    Series,
    Source,
    StageRun,
    StateInterval,
    VetoForecastRecord,
)
from wayfinder.ingest import Ingestor
from wayfinder.review import ReviewService
from wayfinder.reviewed_manifest import (
    collapse_repeated_observations,
    index_samples,
    prepare_observations,
    reviewed_observations,
    reviewed_veto,
    round_signals,
    validate_media_bounds,
    validate_observation_windows,
)
from wayfinder.store import WayfinderStore


def _sample(timestamp_ms, state, *, official_map=None):
    live = state == "live"
    return {
        "timestamp_ms": timestamp_ms,
        "official_map": official_map,
        "identity_confidence": 0.99,
        "confidence": 0.99,
        "observer_feed": live,
        "replay_bug": state == "replay",
        "post_map_slate": state == "end",
        "map_or_agent_select_slate": state == "pre",
        "evidence": [f"reviewed:{state}:{timestamp_ms}"],
        "hud": {
            "overlay_present": live or state == "replay",
            "left_team_name": "FNC",
            "right_team_name": "GX",
            "confidence": 0.99,
            "evidence": [f"reviewed:hud:{timestamp_ms}"],
        },
    }


def _signal(timestamp_ms, kind, round_number=None, **facts):
    return {
        "timestamp_ms": timestamp_ms,
        "kind": kind,
        "source_id": "reviewed-analyst",
        "round_number": round_number,
        "reviewed": True,
        "confidence": 1.0,
        "evidence": [f"reviewed:{kind}:{timestamp_ms}"],
        **facts,
    }


@made_once
def _video(
    path: Path,
    *,
    broadcast_text: bool = False,
    terminal: bool = True,
    terminal_text: str | None = None,
    terminal_overlay: bool = False,
) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1280, 720)
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the generated MP4 fixture")
    try:
        for index in range(240 if broadcast_text else 120):
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            if broadcast_text:
                second = index / 10
                if second < 3:
                    text = "MAP ASCENT"
                    origin = (430, 360)
                elif second < 6:
                    text = "ROUND 1 0:50"
                    origin = (360, 52)
                elif second < 8:
                    text = "ROUND 1 0:50"
                    origin = (360, 52)
                    cv2.putText(
                        frame, "REPLAY", (980, 650), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2,
                    )
                elif second < 9:
                    text = "ROUND 1 0:50"
                    origin = (360, 52)
                elif second < 11:
                    rows, columns = np.indices((720, 1280))
                    frame[:, :, 0] = (columns + rows * 2) % 255
                    frame[:, :, 1] = (columns * 2 + rows) % 255
                    frame[:, :, 2] = (columns * 3 + rows * 2) % 255
                    text = ""
                    origin = (0, 0)
                elif second < 14:
                    text = terminal_text or (
                        "MAP COMPLETE VICTORY" if terminal else "DESK 12 8"
                    )
                    origin = (330, 360)
                    if terminal_overlay:
                        cv2.putText(
                            frame, "ROUND 1 0:50", (360, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3,
                        )
                else:
                    text = ""
                if text:
                    cv2.putText(
                        frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.3,
                        (255, 255, 255), 3,
                    )
                    if 3 <= second < 9:
                        cv2.putText(
                            frame, "FNATIC MKOI", (430, 105),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                        )
            writer.write(frame)
    finally:
        writer.release()


def _generated_ocr(
    *, terminal=True, terminal_text: str | None = None, replay_text: str = "REPLAY"
):
    final_text = terminal_text or ("MAP COMPLETE VICTORY" if terminal else "DESK 12 8")
    context = iter(
        ["MAP ASCENT"] * 3
        + [replay_text] * 2
        + [final_text] * 3
    )

    def ocr(_pixels, config):
        if "whitelist" in config:
            return "ROUND 1 0:50 FNATIC MKOI"
        return next(context, "")

    return ocr


def _reviewed_manifest(source_sha256: str) -> dict:
    samples = [
        _sample(
            timestamp_ms,
            state,
            official_map="Ascent" if state == "pre" else None,
        )
        for timestamp_ms, state in (
            (0, "pre"),
            (1_000, "pre"),
            (2_000, "live"),
            (3_000, "live"),
            (4_000, "replay"),
            (5_000, "replay"),
            (6_000, "live"),
            (7_000, "live"),
            (8_000, "end"),
            (9_000, "end"),
        )
    ]
    return {
        "contract_version": "1.0",
        "review_status": "reviewed",
        "source_sha256": source_sha256,
        "end_ms": 10_000,
        "metadata": {
            "aliases": {
                "fnatic": ["fnatic"],
                "fnc": ["fnatic"],
                "giantx": ["giantx"],
                "gx": ["giantx"],
            },
            "series": [
                {
                    "key": "vct-emea-2025-stage2-fnatic-giantx",
                    "teams": ["fnatic", "giantx"],
                    "maps": ["Ascent"],
                }
            ],
        },
        "index_samples": samples,
        "round_signals": [
            _signal(2_100, "setup", 1, score=[0, 0], side="attack"),
            _signal(2_200, "live_start", 1, score=[0, 0], side="attack"),
            _signal(3_500, "round_outcome", 1, score=[1, 0], winner="Fnatic"),
            _signal(4_500, "round_outcome", 99, score=[9, 9], winner="GiantX"),
            _signal(6_100, "setup", 2, score=[1, 0], side="attack"),
            _signal(6_200, "live_start", 2, score=[1, 0], side="attack"),
            _signal(7_500, "final_round_outcome", 2, score=[2, 0], winner="Fnatic"),
            _signal(8_100, "terminal_score", score=[2, 0]),
        ],
        "observations": [
            {
                "id": "pressure-r1",
                "series_key": "vct-emea-2025-stage2-fnatic-giantx",
                "ordinal": 1,
                "round_number": 1,
                "timestamp_ms": 2_500,
                "kind": "pressure_commitment",
                "value": "A Main->B Site",
                "location": "A Main",
                "team_role": "target_team",
                "attributes": {
                    "pressure_location": "A Main",
                    "commitment_location": "B Site",
                    "pivot_locations": ["Middle", "B Main"],
                },
                "evidence_ids": ["reviewed:pressure:r1"],
                "reviewed": True,
            },
            {
                "id": "pressure-r2",
                "series_key": "vct-emea-2025-stage2-fnatic-giantx",
                "ordinal": 1,
                "round_number": 2,
                "timestamp_ms": 6_500,
                "kind": "pressure_commitment",
                "value": "A Main->B Site",
                "location": "A Main",
                "team_role": "target_team",
                "attributes": {
                    "pressure_location": "A Main",
                    "commitment_location": "B Site",
                    "pivot_locations": ["Middle", "B Main"],
                },
                "evidence_ids": ["reviewed:pressure:r2"],
                "reviewed": True,
            },
        ],
        "veto": {
            "reviewed": True,
            "team_a": "Fnatic",
            "team_b": "GiantX",
            "best_of": 1,
            "map_pool": ["Ascent", "Bind", "Haven"],
            "profiles": [],
        },
    }


class WayfinderEndToEndTests(unittest.TestCase):
    def test_reviewed_observation_identity_is_source_and_map_game_scoped(self):
        manifest = _reviewed_manifest("a" * 64)
        prepared = prepare_observations(manifest)[:1]

        def observations(source_sha256, map_game_id):
            context = RoundContext(
                meta_window_id="patch-a&stage-1",
                map_game_id=map_game_id,
                round_number=1,
                observed_at_ms=3_500,
                official_map="Ascent",
                target_team="Fnatic",
                opponent="GiantX",
                side="attack",
            )
            return reviewed_observations(
                prepared,
                {(prepared[0].round_key): context},
                source_sha256=source_sha256,
            )

        first = observations("a" * 64, "41")[0]
        rerun = observations("a" * 64, "41")[0]
        other_source = observations("b" * 64, "41")[0]
        other_game = observations("a" * 64, "42")[0]
        self.assertEqual(first.id, rerun.id)
        self.assertTrue(first.id.startswith("obs-v1:"))
        self.assertEqual(first.local_id, "pressure-r1")
        self.assertEqual(len({first.id, other_source.id, other_game.id}), 3)
        self.assertEqual(collapse_repeated_observations([first, rerun]), (first,))
        with self.assertRaisesRegex(ContractError, "conflicting reviewed observations"):
            collapse_repeated_observations([first, replace(first, value="B Main")])

    def test_two_reviewed_sources_can_reuse_local_observation_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.mp4"
            repeated_path = root / "first-copy.mp4"
            second = root / "second.mp4"
            _video(first)
            shutil.copyfile(first, repeated_path)
            shutil.copyfile(first, second)
            with second.open("ab") as stream:
                stream.write(b"source-two")
            for source in (first, repeated_path, second):
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                manifest = _reviewed_manifest(digest)
                manifest["tactical_coverage"] = [{
                    "series_key": "vct-emea-2025-stage2-fnatic-giantx", "ordinal": 1,
                    "round_number": 1, "kind": "pressure_commitment", "team_role": "target_team",
                    "start_ms": 2500, "end_ms": 2600, "observation_ids": ["pressure-r1"],
                    "review_references": ["reviewed:coverage:r1"], "reviewed": True, "status": "complete",
                }, {
                    "series_key": "vct-emea-2025-stage2-fnatic-giantx", "ordinal": 1,
                    "round_number": 1, "kind": "utility", "team_role": "target_team",
                    "start_ms": 2500, "end_ms": 2600, "observation_ids": [],
                    "review_references": ["reviewed:coverage:zero"], "reviewed": True, "status": "complete",
                }]
                Path(f"{source}.wayfinder.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )

            store = WayfinderStore(root / "wayfinder.sqlite3")
            service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
            try:
                meta_window_id = service.meta_windows()[0]["id"]
                repeated = service.submit_batch(
                    sources=[str(first), str(repeated_path)],
                    target_team="Fnatic",
                    meta_window_id=meta_window_id,
                )
                service.run_batch(repeated["id"])
                repeated = service.batch(repeated["id"])
                self.assertEqual(repeated["status"], "completed")
                self.assertEqual(repeated["sources"][0]["result"]["analysis"]["source_manifest_tactical_coverage"], manifest["tactical_coverage"])
                self.assertEqual(len(repeated["map_games"]), 1)
                self.assertEqual(
                    repeated["sources"][0]["result"]["analysis"]["observations"],
                    repeated["sources"][1]["result"]["analysis"]["observations"],
                )
                dossier = service.dossier(
                    target_team="Fnatic", meta_window_id=meta_window_id
                )
                self.assertEqual(len(dossier["round_explorer"]["rounds"]), 2)
                self.assertFalse(dossier["pattern_library"]["claims"])
                self.assertFalse(dossier["emergency_brief"]["ranked_counterplay"])
                outcome = dossier["round_explorer"]["rounds"][0]["outcome"]
                claim = dossier["emergency_brief"]["strengths"][0]
                self.assertIn(outcome["id"], claim["supporting_observation_ids"])
                self.assertIn(outcome["evidence_ids"][0], claim["evidence_ids"])
                clip, media_type = service.evidence_artifact(outcome["evidence_ids"][0])
                self.assertTrue(clip.is_file())
                self.assertTrue(media_type.startswith("video/"))
                legacy = json.loads(json.dumps(dossier))
                for round_ in legacy["round_explorer"]["rounds"]:
                    round_.pop("outcome")
                self.assertTrue(_valid_dossier_payload(legacy, "Fnatic", meta_window_id))
                projected = _project_dossier_evidence(legacy)
                self.assertFalse(projected["emergency_brief"]["strengths"])
                self.assertFalse(projected["pattern_library"]["claims"])
                self.assertEqual(len(projected["round_explorer"]["rounds"]), 2)
                self.assertTrue(any("reprocess" in row for row in projected["unknowns"]))
                service.runner.run_stage(
                    job_key="legacy-dossier-test", stage_key="dossier", idempotency_key="legacy-dossier-test",
                    input_json={"target_team": "Fnatic", "meta_window_id": meta_window_id},
                    operation=lambda: service.artifacts.put_bytes(json.dumps(legacy).encode(), "application/json"),
                )
                # A saved report is opened only where no published result can make a new one.
                with mock.patch.object(Report, "_grown", return_value=()):
                    latest = service.dossier(target_team="Fnatic", meta_window_id=meta_window_id)
                self.assertFalse(latest["emergency_brief"]["strengths"])
                self.assertFalse(latest["pattern_library"]["claims"])
                self.assertTrue(any("reprocess" in row for row in latest["unknowns"]))
                legacy_tactical = json.loads(json.dumps(dossier))
                old_claim = {**legacy_tactical["emergency_brief"]["strengths"][0], "id": "legacy-tell", "claim_type": "tell", "status": "confirmed_tell"}
                old_recommendation = {**old_claim, "record_type": "recommendation", "id": "legacy-rec", "inference_id": "legacy-tell", "trigger": "trigger", "proposed_response": "response", "expected_tradeoff": "tradeoff"}
                fake_strength = {**old_claim, "id": "legacy-fake-strength", "claim_type": "strength", "supporting_observation_ids": ["pressure"]}
                legacy_tactical["pattern_library"]["claims"] = [old_claim, legacy_tactical["emergency_brief"]["strengths"][0]]
                legacy_tactical["emergency_brief"]["tells"] = [old_claim, legacy_tactical["emergency_brief"]["strengths"][0]]
                legacy_tactical["emergency_brief"]["strengths"].append(fake_strength)
                legacy_tactical["map_playbooks"][0]["claims"].append(fake_strength)
                legacy_tactical["emergency_brief"]["ranked_counterplay"] = [old_recommendation]
                legacy_tactical["map_playbooks"][0]["unknowns"] = ["no repeated map pattern supports counterplay"]
                service.runner.run_stage(
                    job_key="legacy-tactical-test", stage_key="dossier", idempotency_key="legacy-tactical-test",
                    input_json={"target_team": "Fnatic", "meta_window_id": meta_window_id},
                    operation=lambda: service.artifacts.put_bytes(json.dumps(legacy_tactical).encode(), "application/json"),
                )
                # A saved report is opened only where no published result can make a new one.
                with mock.patch.object(Report, "_grown", return_value=()):
                    latest = service.dossier(target_team="Fnatic", meta_window_id=meta_window_id)
                self.assertTrue(latest["emergency_brief"]["strengths"])
                self.assertNotIn("legacy-fake-strength", {row["id"] for row in latest["emergency_brief"]["strengths"]})
                self.assertNotIn("legacy-fake-strength", {row["id"] for row in latest["map_playbooks"][0]["claims"]})
                self.assertNotIn("no repeated map pattern supports counterplay", latest["map_playbooks"][0]["unknowns"])
                self.assertFalse(latest["pattern_library"]["claims"])
                self.assertFalse(latest["emergency_brief"]["tells"])
                self.assertFalse(latest["emergency_brief"]["ranked_counterplay"])
                self.assertTrue(any("per-kind Round coverage" in row for row in latest["unknowns"]))
                tampered = json.loads(json.dumps(dossier))
                tampered["round_explorer"]["rounds"][0]["outcome"]["evidence_ids"] = ["a" * 64]
                self.assertFalse(_project_dossier_evidence(tampered)["emergency_brief"]["strengths"])
                tampered = json.loads(json.dumps(dossier))
                tampered["emergency_brief"]["strengths"][0]["denominator"] = 100
                tampered["emergency_brief"]["strengths"][0]["label"] = "tactical pressure"
                self.assertNotIn(tampered["emergency_brief"]["strengths"][0]["id"],
                                 {row["id"] for row in _project_dossier_evidence(tampered)["emergency_brief"]["strengths"]})
                tampered = json.loads(json.dumps(dossier))
                tampered["round_explorer"]["rounds"].append(tampered["round_explorer"]["rounds"][0].copy())
                self.assertFalse(_project_dossier_evidence(tampered)["emergency_brief"]["strengths"])
                tampered = json.loads(json.dumps(dossier))
                self.assertTrue(tampered["map_playbooks"][0]["claims"])
                self.assertTrue(_project_dossier_evidence(tampered)["map_playbooks"][0]["claims"])
                tampered["map_playbooks"][0]["official_map"] = "Wrong map"
                self.assertFalse(_project_dossier_evidence(tampered)["map_playbooks"][0]["claims"])
                tampered["map_playbooks"][0].pop("official_map")
                tampered["map_playbooks"][0]["claims"].append(tampered["emergency_brief"]["strengths"][0])
                self.assertFalse(_project_dossier_evidence(tampered)["map_playbooks"][0]["claims"])
                tampered = json.loads(json.dumps(dossier))
                tampered["emergency_brief"]["strengths"][0]["contradictory_evidence_ids"] = ["a" * 64]
                self.assertFalse(service._report._dossier_evidence_resolves(tampered))

                conflicting_manifest = _reviewed_manifest(
                    hashlib.sha256(repeated_path.read_bytes()).hexdigest()
                )
                conflicting_manifest["observations"][0]["value"] = "A Main->A Site"
                Path(f"{repeated_path}.wayfinder.json").write_text(
                    json.dumps(conflicting_manifest), encoding="utf-8"
                )
                conflicting = service.submit_batch(
                    sources=[str(repeated_path)],
                    target_team="Fnatic",
                    meta_window_id=meta_window_id,
                )
                service.run_batch(conflicting["id"])
                conflicting = service.batch(conflicting["id"])
                self.assertEqual(conflicting["status"], "partial")
                self.assertIn(
                    "correction-aware reconciliation: structural conflict",
                    conflicting["sources"][0]["error"],
                )
                self.assertEqual(len(conflicting["map_games"]), 0)
                self.assertNotIn(
                    "reviewed_override_manifest",
                    {
                        row.stage_key
                        for row in store.stage_runs_for_job(
                            service._source_job_key(conflicting["id"], 0)
                        )
                    },
                )
                with store.session() as session:
                    self.assertEqual(len(list(session.scalars(select(MapGame)))), 1)

                batch = service.submit_batch(
                    sources=[str(first), str(second)],
                    target_team="Fnatic",
                    meta_window_id=meta_window_id,
                )
                service.run_batch(batch["id"])
                completed = service.batch(batch["id"])
                self.assertEqual(completed["status"], "completed", completed)
                source_observations = [
                    row["result"]["analysis"]["observations"]
                    for row in completed["sources"]
                ]
                self.assertEqual(
                    [{row["local_id"] for row in rows} for rows in source_observations],
                    [{"pressure-r1", "pressure-r2"}] * 2,
                )
                self.assertTrue(
                    {row["id"] for row in source_observations[0]}.isdisjoint(
                        row["id"] for row in source_observations[1]
                    )
                )
                for rows in source_observations:
                    for row in rows:
                        for evidence_id in row["evidence_ids"]:
                            path, _ = service.evidence_artifact(evidence_id)
                            self.assertTrue(path.is_file())

            finally:
                store.close()

    def test_invalid_reviewed_companions_leave_no_reviewed_truth(self):
        cases = (
            (
                "duplicate observation id",
                lambda row: row["observations"][1].update(
                    id=row["observations"][0]["id"]
                ),
            ),
            ("empty observation id", lambda row: row["observations"][0].update(id="")),
            (
                "non-integer observation timestamp",
                lambda row: row["observations"][0].update(timestamp_ms="2500"),
            ),
            (
                "negative observation timestamp",
                lambda row: row["observations"][0].update(timestamp_ms=-1),
            ),
            (
                "observation beyond media",
                lambda row: row["observations"][0].update(timestamp_ms=11_000),
            ),
            ("end beyond media", lambda row: row.update(end_ms=13_000)),
            (
                "invalid observation sampling interval",
                lambda row: row.update(observation_sampling_interval_ms=0),
            ),
            (
                "index sample beyond reviewed end",
                lambda row: row["index_samples"][-1].update(timestamp_ms=10_500),
            ),
            (
                "Round signal beyond reviewed end",
                lambda row: row["round_signals"][-1].update(timestamp_ms=10_500),
            ),
            (
                "observation outside live window",
                lambda row: row["observations"][0].update(timestamp_ms=4_500),
            ),
            (
                "observation missing Round",
                lambda row: row["observations"][0].update(round_number=3),
            ),
            (
                "coverage in replay",
                lambda row: row.update(tactical_coverage=[{
                    "series_key": "vct-emea-2025-stage2-fnatic-giantx", "ordinal": 1,
                    "round_number": 1, "kind": "utility", "team_role": "target_team",
                    "start_ms": 4400, "end_ms": 4500, "observation_ids": [],
                    "review_references": ["review:coverage"], "reviewed": True, "status": "complete",
                }]),
            ),
            (
                "veto missing target team",
                lambda row: row["veto"].update(team_a="Sentinels"),
            ),
            (
                "invalid veto profile",
                lambda row: row["veto"].update(profiles=["invalid"]),
            ),
            ("invalid unknowns", lambda row: row.update(unknowns="not-an-array")),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "invalid-reviewed.mp4"
            _video(source)
            source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
            for index, (label, mutate) in enumerate(cases):
                with self.subTest(label):
                    manifest = _reviewed_manifest(source_sha256)
                    mutate(manifest)
                    Path(f"{source}.wayfinder.json").write_text(
                        json.dumps(manifest), encoding="utf-8"
                    )
                    case_root = root / str(index)
                    store = WayfinderStore(case_root / "wayfinder.sqlite3")
                    service = LocalWorkflowService(
                        store, ArtifactStore(case_root / "artifacts")
                    )
                    try:
                        batch = service.submit_batch(
                            sources=[str(source)],
                            target_team="Fnatic",
                            meta_window_id=service.meta_windows()[0]["id"],
                        )
                        service.run_batch(batch["id"])
                        rejected = service.batch(batch["id"])
                        self.assertEqual(rejected["status"], "partial", rejected)
                        self.assertEqual(rejected["map_games"], [])
                        with store.session() as session:
                            self.assertEqual(len(list(session.scalars(select(Source)))), 1)
                            acquired = list(
                                session.scalars(
                                    select(StageRun).where(
                                        StageRun.stage_key == "source_acquire"
                                    )
                                )
                            )
                            self.assertEqual(
                                [(row.status, row.stale) for row in acquired],
                                [("completed", False)],
                            )
                            for model in (Segment, Series, MapGame, Round, StateInterval):
                                self.assertEqual(list(session.scalars(select(model))), [])
                            self.assertEqual(
                                list(session.scalars(select(VetoForecastRecord))), []
                            )
                            forbidden = list(
                                session.scalars(
                                    select(StageRun).where(
                                        StageRun.stage_key.in_(
                                            (
                                                "reviewed_override_manifest",
                                                "broadcast_index",
                                                "automatic_broadcast_index",
                                                "canonical_game_state",
                                                "deep_observations",
                                                "tactical_claims",
                                                "dossier",
                                            )
                                        )
                                    )
                                )
                            )
                            self.assertEqual(forbidden, [])
                    finally:
                        store.close()

    def test_reviewed_source_runs_index_game_state_tactics_dossier_and_veto(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "compact-map.mp4"
            _video(source)
            source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
            manifest = _reviewed_manifest(source_sha256)
            manifest["tactical_coverage"] = [{
                "series_key": "vct-emea-2025-stage2-fnatic-giantx", "ordinal": 1,
                "round_number": 1, "kind": "utility", "team_role": "target_team",
                "start_ms": 2500, "end_ms": 2600, "observation_ids": [],
                "review_references": ["review:zero"], "reviewed": True, "status": "complete",
            }]
            Path(f"{source}.wayfinder.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            store = WayfinderStore(root / "wayfinder.sqlite3")
            artifacts = ArtifactStore(root / "artifacts")
            service = LocalWorkflowService(store, artifacts)
            try:
                meta_window_id = service.meta_windows()[0]["id"]
                batch = service.submit_batch(
                    sources=[str(source)],
                    target_team="Fnatic",
                    meta_window_id=meta_window_id,
                )
                service.run_batch(batch["id"])
                completed = service.batch(batch["id"])
                self.assertEqual(completed["status"], "completed")
                analysis = completed["sources"][0]["result"]["analysis"]
                self.assertEqual(analysis["source_manifest_tactical_coverage"][0]["observation_ids"], [])
                self.assertEqual(analysis["effective_tactical_coverage"], analysis["source_manifest_tactical_coverage"])
                self.assertEqual(analysis["tactical_coverage_revision"],
                                 {"status": "current", "basis_revision": 0, "current_revision": 0})
                source_run = next(row for row in store.stage_runs_for_job(f'batch:{batch["id"]}') if row.stage_key == "source:0")
                legacy = {"source_id": analysis["tactical_coverage_basis"]["source_id"],
                          "analysis": {"source_manifest_tactical_coverage": manifest["tactical_coverage"]}}
                with mock.patch.object(service, "_artifact_json", return_value=legacy):
                    legacy_analysis = service._source_payload(batch["id"], source_run)["result"]["analysis"]
                self.assertEqual(legacy_analysis["tactical_coverage_revision"]["status"], "unknown")
                self.assertEqual(legacy_analysis["effective_tactical_coverage"], [])
                saved_artifact = store.artifact(source_run.output_artifact_id)
                saved_path = artifacts.resolve(ArtifactReference(saved_artifact.sha256, saved_artifact.relative_path,
                                                                 saved_artifact.size_bytes, saved_artifact.media_type))
                saved_bytes = saved_path.read_bytes()
                try:
                    saved_path.write_bytes(saved_bytes + b" ")
                    self.assertIsNone(service._source_payload(batch["id"], source_run)["result"])
                finally:
                    saved_path.write_bytes(saved_bytes)
                reopened_store = WayfinderStore(root / "wayfinder.sqlite3")
                try:
                    reopened = LocalWorkflowService(reopened_store, artifacts).batch(batch["id"])
                    self.assertEqual(reopened["sources"][0]["result"]["analysis"]["tactical_coverage_revision"]["status"], "current")
                finally:
                    reopened_store.close()
                self.assertEqual(completed["progress"], 100)
                self.assertEqual(len(completed["map_games"]), 1)
                self.assertTrue(completed["map_games"][0]["completed"])
                self.assertTrue(completed["map_games"][0]["ready"])
                stages = [row["key"] for row in completed["sources"][0]["stages"]]
                self.assertIn("broadcast_index", stages)
                self.assertIn("automatic_broadcast_index", stages)

                dossier = service.dossier(
                    target_team="Fnatic", meta_window_id=meta_window_id
                )
                self.assertEqual(dossier["target_team"], "Fnatic")
                self.assertEqual(
                    [row["round_number"] for row in dossier["round_explorer"]["rounds"]],
                    [1, 2],
                )
                self.assertFalse(dossier["emergency_brief"]["tells"])
                self.assertFalse(dossier["emergency_brief"]["ranked_counterplay"])
                self.assertTrue(dossier["map_playbooks"][0]["site_pressure"])
                self.assertIsNotNone(dossier["veto_forecast"])
                displayed = [
                    *dossier["emergency_brief"]["tells"],
                    *dossier["emergency_brief"]["ranked_counterplay"],
                    *dossier["pattern_library"]["claims"],
                ]
                for record in displayed:
                    for evidence_id in record["evidence_ids"]:
                        path, media_type = service.evidence_artifact(evidence_id)
                        self.assertTrue(path.is_file())
                        self.assertEqual(len(evidence_id), 64)
                        self.assertIn(
                            media_type,
                            {"video/mp4", "video/x-matroska", "image/jpeg"},
                        )

                game_id = completed["map_games"][0]["id"]
                with store.session() as session:
                    second_round = session.scalar(select(Round).where(Round.map_game_id == game_id, Round.number == 2))
                    second_round_id = second_round.id
                    interval = session.scalar(
                        select(StateInterval)
                        .join(Round, StateInterval.round_id == Round.id)
                        .where(
                            Round.map_game_id == game_id,
                            StateInterval.start_ms <= 2_500,
                            StateInterval.end_ms > 2_500,
                        )
                    )
                    interval_id = interval.id
                    self.assertEqual(interval.broadcast_state, "live_observer_feed")
                replay_correction = service.apply_correction(
                    correction_kind="live_replay",
                    map_game_id=game_id,
                    target_id=interval_id,
                    replacement={"broadcast_state": "replay"},
                    reason="Reviewed replay contamination.",
                    author="analyst@example.com",
                )
                coverage = service.batch(batch["id"])["sources"][0]["result"]["analysis"]["tactical_coverage_revision"]
                self.assertEqual(coverage, {"status": "stale", "basis_revision": 0, "current_revision": replay_correction["id"]})
                reopened_store = WayfinderStore(root / "wayfinder.sqlite3")
                try:
                    reopened = LocalWorkflowService(reopened_store, artifacts).batch(batch["id"])
                    self.assertEqual(reopened["sources"][0]["result"]["analysis"]["tactical_coverage_revision"], coverage)
                finally:
                    reopened_store.close()
                corrected = service.dossier(
                    target_team="Fnatic", meta_window_id=meta_window_id
                )
                self.assertNotIn("pressure-r1", json.dumps(corrected))
                self.assertIn("pressure-r2", json.dumps(corrected))
                self.assertTrue(ReviewService(store).readiness(game_id).ready)
                with store.session() as session:
                    self.assertEqual(
                        session.get(StateInterval, interval_id).broadcast_state,
                        "live_observer_feed",
                    )

                # A new batch cannot publish a newer uncorrected aggregate dossier.
                rerun = service.submit_batch(
                    sources=[str(source)],
                    target_team="Fnatic",
                    meta_window_id=meta_window_id,
                )
                service.run_batch(rerun["id"])
                rerun_snapshot = service.batch(rerun["id"])
                self.assertEqual(rerun_snapshot["status"], "completed", rerun_snapshot)
                self.assertEqual(rerun_snapshot["sources"][0]["result"]["analysis"]["tactical_coverage_revision"]["status"], "stale")
                rerun_dossier = service.dossier(
                    target_team="Fnatic", meta_window_id=meta_window_id
                )
                self.assertNotIn("pressure-r1", json.dumps(rerun_dossier))
                self.assertIn("pressure-r2", json.dumps(rerun_dossier))

                # A cached rerun reuses every completed outer source stage.
                service.run_batch(batch["id"])
                self.assertEqual(service.batch(batch["id"])["status"], "completed")

                manifest["unknowns"] = ["Reviewed companion revision"]
                Path(f"{source}.wayfinder.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
                revised = service.submit_batch(
                    sources=[str(source)],
                    target_team="Fnatic",
                    meta_window_id=meta_window_id,
                )
                service.run_batch(revised["id"])
                revised = service.batch(revised["id"])
                self.assertEqual(revised["status"], "completed")
                self.assertIn("Reviewed companion revision", revised["sources"][0]["result"]["analysis"]["unknowns"])
                self.assertEqual(len(revised["map_games"]), 1)
                self.assertEqual(
                    revised["map_games"][0]["id"],
                    completed["map_games"][0]["id"],
                )
                with store.session() as session:
                    second_interval = session.scalar(select(StateInterval).where(
                        StateInterval.round_id == second_round_id,
                        StateInterval.end_ms - StateInterval.start_ms > 1).order_by(StateInterval.start_ms))
                    second_interval_id, new_start = second_interval.id, second_interval.start_ms + 1
                interval_correction = service.apply_correction(
                    correction_kind="interval", map_game_id=game_id, target_id=second_interval_id,
                    replacement={"start_ms": new_start}, reason="Reviewed interval boundary.", author="analyst@example.com")
                self.assertEqual(service.batch(batch["id"])["sources"][0]["result"]["analysis"]["tactical_coverage_revision"]["current_revision"], interval_correction["id"])
                second_observation = next(row for row in analysis["observations"] if row.get("local_id") == "pressure-r2")
                observation_correction = service.apply_correction(
                    correction_kind="round_observations", map_game_id=game_id, target_id=second_round_id,
                    replacement={"observations": [{"id": "updated-pressure", "timestamp_ms": 6500,
                        "kind": "pressure", "value": "reviewed update", "team_role": "target_team",
                        "evidence_ids": second_observation["evidence_ids"], "attributes": {"source_sha256": source_sha256}}]},
                    reason="Reviewed event update.", author="analyst@example.com")
                updated = service.batch(batch["id"])["sources"][0]["result"]["analysis"]
                self.assertEqual(updated["tactical_coverage_revision"]["current_revision"], observation_correction["id"])
                self.assertEqual(updated["tactical_coverage_revision"]["status"], "stale")
                self.assertEqual(updated["effective_tactical_coverage"], [])
                self.assertIn("updated-pressure", json.dumps(service.dossier(target_team="Fnatic", meta_window_id=meta_window_id)))
            finally:
                store.close()

    def test_generated_video_automatically_indexes_a_map_without_official_rounds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "automatic.mp4"
            _video(source, broadcast_text=True)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
            try:
                batch = service.submit_batch(
                    sources=[str(source)],
                    target_team="Fnatic",
                    meta_window_id=service.meta_windows()[0]["id"],
                )
                progressive = {}
                publish = service._publish_progressive_dossier

                def observe_progress(**values):
                    publish(**values)
                    snapshot = service.batch(batch["id"])
                    progressive["source_status"] = snapshot["sources"][0]["status"]
                    progressive["map_games"] = list(snapshot["map_games"])
                    progressive["dossier"] = service.dossier(
                        target_team="Fnatic",
                        meta_window_id=batch["meta_window_id"],
                    )

                service._publish_progressive_dossier = observe_progress
                with mock.patch(
                    "wayfinder.extraction.automatic_broadcast._tesseract",
                    _generated_ocr(),
                ):
                    service.run_batch(batch["id"])
                result = service.batch(batch["id"])
                self.assertEqual(result["status"], "completed")
                self.assertEqual([row["official_map"] for row in result["map_games"]], ["Ascent"])
                self.assertTrue(result["map_games"][0]["truncated"])
                self.assertFalse(result["map_games"][0]["completed"])
                analysis = result["sources"][0]["result"]["analysis"]
                self.assertEqual(analysis["review_status"], "unavailable")
                self.assertEqual(analysis["tactical_coverage_revision"]["status"], "unknown")
                self.assertEqual(analysis["effective_tactical_coverage"], [])
                self.assertEqual(analysis["rounds"], [])
                self.assertGreater(analysis["decode"]["decoded_frames"], 0)
                self.assertEqual(progressive["source_status"], "running")
                self.assertEqual(progressive["map_games"][0]["official_map"], "Ascent")
                self.assertTrue(progressive["dossier"]["partial"])
                index_progress = progressive["dossier"]["source_index_progress"]
                self.assertLess(
                    index_progress["decoded_frames"], index_progress["planned_frames"]
                )
            finally:
                store.close()

    def test_generated_negative_broadcast_never_gets_a_terminal_map_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "automatic-negative.mp4"
            _video(source, broadcast_text=True, terminal=False)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
            try:
                batch = service.submit_batch(
                    sources=[str(source)],
                    target_team="Fnatic",
                    meta_window_id=service.meta_windows()[0]["id"],
                )
                with mock.patch(
                    "wayfinder.extraction.automatic_broadcast._tesseract",
                    _generated_ocr(terminal=False),
                ):
                    service.run_batch(batch["id"])
                result = service.batch(batch["id"])
                self.assertEqual(result["status"], "completed")
                self.assertEqual(len(result["map_games"]), 1)
                self.assertTrue(result["map_games"][0]["truncated"])
                self.assertFalse(result["map_games"][0]["completed"])
                self.assertEqual(result["sources"][0]["result"]["analysis"]["rounds"], [])
            finally:
                store.close()

    def test_generated_victory_replay_and_live_overlay_banners_never_end_map(self):
        cases = (
            ("VICTORY", False, True, "REPLAY"),
            (None, False, False, "VICTORY REPLAY"),
            ("MAP COMPLETE", True, True, "REPLAY"),
        )
        for terminal_text, terminal_overlay, terminal, replay_text in cases:
            with (
                self.subTest(terminal_text=terminal_text, replay_text=replay_text),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                source = root / "automatic-false-terminal.mp4"
                _video(
                    source,
                    broadcast_text=True,
                    terminal=terminal,
                    terminal_text=terminal_text,
                    terminal_overlay=terminal_overlay,
                )
                store = WayfinderStore(root / "wayfinder.sqlite3")
                service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
                try:
                    batch = service.submit_batch(
                        sources=[str(source)],
                        target_team="Fnatic",
                        meta_window_id=service.meta_windows()[0]["id"],
                    )
                    with mock.patch(
                        "wayfinder.extraction.automatic_broadcast._tesseract",
                        _generated_ocr(
                            terminal=terminal,
                            terminal_text=terminal_text,
                            replay_text=replay_text,
                        ),
                    ):
                        service.run_batch(batch["id"])
                    result = service.batch(batch["id"])
                    self.assertEqual(result["status"], "completed")
                    self.assertEqual(len(result["map_games"]), 1)
                    self.assertTrue(result["map_games"][0]["truncated"])
                    self.assertFalse(result["map_games"][0]["completed"])
                    self.assertEqual(
                        result["sources"][0]["result"]["analysis"]["rounds"], []
                    )
                finally:
                    store.close()

    def test_remote_source_analyzes_the_downloaded_video_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            downloaded_fixture = root / "downloaded.mp4"
            _video(downloaded_fixture, broadcast_text=True)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            artifacts = ArtifactStore(root / "artifacts")
            service = LocalWorkflowService(store, artifacts)

            def download(_url, staging, _metadata):
                destination = staging / "remote.mp4"
                shutil.copyfile(downloaded_fixture, destination)
                return destination

            service.ingestor = Ingestor(
                store=store,
                artifacts=artifacts,
                probe=lambda _url: {"duration": 12},
                download=download,
            )
            try:
                batch = service.submit_batch(
                    sources=["https://youtu.be/recorded-vod"],
                    target_team="Fnatic",
                    meta_window_id=service.meta_windows()[0]["id"],
                )
                with mock.patch(
                    "wayfinder.extraction.automatic_broadcast._tesseract",
                    _generated_ocr(),
                ):
                    service.run_batch(batch["id"])
                result = service.batch(batch["id"])
                self.assertEqual(result["status"], "completed", result)
                self.assertEqual(
                    [row["official_map"] for row in result["map_games"]], ["Ascent"]
                )
                analysis = result["sources"][0]["result"]["analysis"]
                self.assertGreater(analysis["decode"]["decoded_frames"], 0)
                self.assertEqual(analysis["rounds"], [])
            finally:
                store.close()

    def test_evidence_media_is_sha_addressed_root_bound_and_never_serves_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"source media")
            store = WayfinderStore(root / "wayfinder.sqlite3")
            artifacts = ArtifactStore(root / "artifacts")
            service = LocalWorkflowService(store, artifacts)
            try:
                ingested = service.ingestor.ingest(source)
                with self.assertRaisesRegex(ValueError, "not found"):
                    service.evidence_artifact(ingested.content_sha256)

                frame = artifacts.put_bytes(b"jpeg frame", "image/jpeg")
                store.register_artifact(frame)
                path, media_type = service.evidence_artifact(frame.sha256)
                self.assertEqual(path.read_bytes(), b"jpeg frame")
                self.assertEqual(media_type, "image/jpeg")
                path.write_bytes(b"tampered frame")
                with self.assertRaisesRegex(ValueError, "not found"):
                    service.evidence_artifact(frame.sha256)

                unsafe = artifacts.put_bytes(b"json", "application/json")
                store.register_artifact(unsafe)
                with self.assertRaisesRegex(ValueError, "not found"):
                    service.evidence_artifact(unsafe.sha256)

                traversal = ArtifactReference("f" * 64, "../../outside", 1, "image/png")
                store.register_artifact(traversal)
                with self.assertRaisesRegex(ValueError, "escapes"):
                    service.evidence_artifact(traversal.sha256)
                with self.assertRaisesRegex(ValueError, "not found"):
                    service.evidence_artifact("../outside")
                with self.assertRaisesRegex(ValueError, "not found"):
                    service.evidence_artifact("A" * 64)

                outside = root / "outside.png"
                outside.write_bytes(b"outside")
                link = artifacts.root / "evidence-link"
                link.symlink_to(outside)
                linked = ArtifactReference("e" * 64, link.name, 7, "image/png")
                store.register_artifact(linked)
                with self.assertRaisesRegex(ValueError, "escapes"):
                    service.evidence_artifact(linked.sha256)
            finally:
                store.close()

    def test_reviewed_facts_stay_in_live_round_and_target_scope(self):
        observation = {
            "id": "reviewed-observation",
            "series_key": "fnatic-giantx",
            "ordinal": 1,
            "round_number": 1,
            "timestamp_ms": 2_500,
            "reviewed": True,
        }
        payload = {"observations": [observation]}
        windows = {("fnatic-giantx", 1, 1): ((2_000, 4_000),)}
        observation.update(
            kind="movement",
            value="A Main",
            team_role="target_team",
            attributes={},
            evidence_ids=["reviewed:test"],
        )
        validate_observation_windows(prepare_observations(payload), windows)
        payload["observations"][0]["timestamp_ms"] = 4_500
        with self.assertRaisesRegex(ContractError, "outside live canonical Round"):
            validate_observation_windows(prepare_observations(payload), windows)

        exact_end = _reviewed_manifest("a" * 64)
        exact_end["end_ms"] = 12_000
        validate_media_bounds(
            exact_end,
            duration_ms=12_000,
            samples=index_samples(exact_end),
            signals=round_signals(exact_end),
            observations=prepare_observations(exact_end),
        )

        with self.assertRaisesRegex(ContractError, "Target Team"):
            reviewed_veto(
                [
                    {
                        "veto": {
                            "reviewed": True,
                            "team_a": "Sentinels",
                            "team_b": "G2",
                            "best_of": 1,
                            "map_pool": ["Ascent"],
                            "profiles": [],
                        }
                    }
                ],
                meta_window_id="VCT 2026 Stage 1",
                target_team="Fnatic",
            )


if __name__ == "__main__":
    unittest.main()
