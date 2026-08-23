import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from backend.workflow import LocalWorkflowService
from wayfinder.artifacts import ArtifactReference, ArtifactStore
from wayfinder.extraction.contract import ContractError
from wayfinder.reviewed_manifest import reviewed_veto, validate_observation_windows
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


class WayfinderEndToEndTests(unittest.TestCase):
    def test_reviewed_source_runs_index_game_state_tactics_dossier_and_veto(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "compact-map.mp4"
            source.write_bytes(b"compact reviewed source fixture")
            source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
            samples = []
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
            ):
                samples.append(
                    _sample(
                        timestamp_ms,
                        state,
                        official_map="Ascent" if state == "pre" else None,
                    )
                )
            manifest = {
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
                            "key": "fnatic-giantx",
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
                        "series_key": "fnatic-giantx",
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
                        "series_key": "fnatic-giantx",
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
            Path(f"{source}.wayfinder.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            store = WayfinderStore(root / "wayfinder.sqlite3")
            artifacts = ArtifactStore(root / "artifacts")
            service = LocalWorkflowService(store, artifacts)
            try:
                batch = service.submit_batch(
                    sources=[str(source)],
                    target_team="Fnatic",
                    meta_window_id="VCT 2026 Stage 1",
                )
                service.run_batch(batch["id"])
                completed = service.batch(batch["id"])
                self.assertEqual(completed["status"], "completed")
                self.assertEqual(completed["progress"], 100)
                self.assertEqual(len(completed["map_games"]), 1)
                self.assertTrue(completed["map_games"][0]["completed"])
                self.assertTrue(completed["map_games"][0]["ready"])
                stages = [row["key"] for row in completed["sources"][0]["stages"]]
                self.assertIn("broadcast_index", stages)
                self.assertIn("canonical_game_state:0", stages)

                dossier = service.dossier(
                    target_team="Fnatic", meta_window_id="VCT 2026 Stage 1"
                )
                self.assertEqual(dossier["target_team"], "Fnatic")
                self.assertEqual(
                    [row["round_number"] for row in dossier["round_explorer"]["rounds"]],
                    [1, 2],
                )
                self.assertTrue(dossier["emergency_brief"]["tells"])
                self.assertTrue(dossier["emergency_brief"]["ranked_counterplay"])
                self.assertIsNotNone(dossier["veto_forecast"])
                self.assertNotIn("99", json.dumps(dossier))

                # A cached rerun reuses every completed outer source stage.
                service.run_batch(batch["id"])
                self.assertEqual(service.batch(batch["id"])["status"], "completed")

                second_window = service.submit_batch(
                    sources=[str(source)],
                    target_team="Fnatic",
                    meta_window_id="VCT 2026 Stage 2",
                )
                service.run_batch(second_window["id"])
                second_window = service.batch(second_window["id"])
                self.assertEqual(len(second_window["map_games"]), 1)
                self.assertNotEqual(
                    second_window["map_games"][0]["id"],
                    completed["map_games"][0]["id"],
                )

                manifest["unknowns"] = ["Reviewed companion revision"]
                Path(f"{source}.wayfinder.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
                revised = service.submit_batch(
                    sources=[str(source)],
                    target_team="Fnatic",
                    meta_window_id="VCT 2026 Stage 2",
                )
                service.run_batch(revised["id"])
                revised = service.batch(revised["id"])
                self.assertEqual(len(revised["map_games"]), 1)
                self.assertNotEqual(
                    revised["map_games"][0]["id"],
                    second_window["map_games"][0]["id"],
                )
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
        validate_observation_windows(payload, windows)
        payload["observations"][0]["timestamp_ms"] = 4_500
        with self.assertRaisesRegex(ContractError, "outside live canonical Round"):
            validate_observation_windows(payload, windows)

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
