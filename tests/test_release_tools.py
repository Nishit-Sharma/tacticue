import json
import os
import subprocess
import sys
import unittest
from base64 import b64decode
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from tools.benchmark import _report_status
from tools.benchmark_m5 import benchmark_source
from tools.vision import (
    _apply_reviewed_labels,
    _load_reviewed_labels,
    _reviewed_kill_evaluation,
    _stage_coverage_for_games,
    acquire_assets,
    promotion_corpus_coverage,
    promotion_eligibility,
    real_vod_report,
)
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import MapGame, Round, Segment, Series, Source, StateInterval
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore
from wayfinder.extraction import (
    AnnotationRow,
    Frame,
    LayoutProfile,
    LayoutRegion,
    LayoutRegistry,
    NormalizedROI,
)


ROOT = Path(__file__).resolve().parents[1]


class ReleaseToolTests(unittest.TestCase):
    def test_real_vod_coverage_aggregates_every_map_game(self):
        stages = [
            SimpleNamespace(
                map_game_id=game_id,
                stage_key="vision_detections",
                status="completed",
                stale=False,
                input_json={"coverage": ({"map_game_id": game_id},)},
            )
            for game_id in (1, 2)
        ]
        stages.append(
            SimpleNamespace(
                map_game_id=3,
                stage_key="vision_detections",
                status="completed",
                stale=False,
                input_json={"coverage": ({"map_game_id": 3},)},
            )
        )

        self.assertEqual(
            _stage_coverage_for_games(stages, [1, 2]),
            ({"map_game_id": 1}, {"map_game_id": 2}),
        )
        stages.append(SimpleNamespace(map_game_id=1, stage_key="vision_detections", status="completed", stale=False, input_json={"coverage": ({"latest": True},)}))
        self.assertEqual(_stage_coverage_for_games(stages, [1, 2]), ({"latest": True}, {"map_game_id": 2}))
        stages.append(SimpleNamespace(map_game_id=1, stage_key="vision_detections", status="failed", stale=False, input_json={}))
        self.assertEqual(_stage_coverage_for_games(stages, [1, 2]), ({"map_game_id": 2},))

    def test_reviewed_round_labels_are_hash_source_and_semantics_bound(self):
        candidate = ROOT / "data/vision/nrg-giantx-haven-review-candidate.json"
        digest = sha256(candidate.read_bytes()).hexdigest()
        loaded = _load_reviewed_labels(
            candidate,
            expected_sha256=digest,
            source_sha256="2de6bf1c56ccae908c55d2fb388ca378e5f2d5344faef7a40197f9ebae8706fc",
        )
        self.assertEqual(len(loaded["killfeed_events"]), 8)
        self.assertEqual(len(loaded["spike_detonation_deaths"]), 1)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            payload = json.loads(candidate.read_text())
            payload["reviewed_round_scope"]["round_count"] = 3
            payload["reviewed_round_scope"]["round_ids"].append("3")
            payload["reviewed_round_scope"]["killfeed_event_counts"]["3"] = 0
            labels_path = root / "labels.json"
            labels_path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = _load_reviewed_labels(
                labels_path,
                expected_sha256=sha256(labels_path.read_bytes()).hexdigest(),
                source_sha256=payload["source_sha256"],
            )
            store = WayfinderStore(root / "wayfinder.sqlite3")
            artifacts = ArtifactStore(root / "artifacts")
            source_path = root / "nrg.mp4"
            source_path.write_bytes(b"source")
            with store.session() as session:
                source = Source(
                    kind="local_file",
                    locator="nrg.mp4",
                    content_sha256=loaded["source_sha256"],
                )
                segment = Segment(source=source, start_ms=0, end_ms=300_000)
                series = Series(segment=segment, target_team="NRG", opponent="GIANTX")
                game = MapGame(
                    series=series,
                    ordinal=1,
                    official_map="Haven",
                    completed=False,
                    metadata_json={
                        "competitive_context": {
                            "compositions": {
                                "nrg": {
                                    "brawk": "Sova",
                                    "mada": "Neon",
                                    "s0m": "Viper",
                                    "Ethan": "Omen",
                                    "skuba": "Killjoy",
                                },
                                "giantx": {
                                    "Cloud": "Sova",
                                    "westside": "Cypher",
                                    "grubinho": "Omen",
                                    "Flickless": "Breach",
                                    "ara": "Neon",
                                },
                            }
                        }
                    },
                )
                rounds = (
                    Round(
                        map_game=game,
                        number=1,
                        setup_start_ms=0,
                        live_start_ms=10_000,
                        resolution_ms=110_000,
                        metadata_json={"end_ms": 120_000},
                    ),
                    Round(
                        map_game=game,
                        number=2,
                        setup_start_ms=120_000,
                        live_start_ms=140_000,
                        resolution_ms=250_000,
                        metadata_json={"end_ms": 260_000},
                    ),
                    Round(
                        map_game=game,
                        number=3,
                        setup_start_ms=260_000,
                        live_start_ms=270_000,
                        resolution_ms=295_000,
                        metadata_json={"end_ms": 300_000},
                    ),
                )
                intervals = (
                    StateInterval(
                        segment=segment,
                        round=rounds[0],
                        start_ms=0,
                        end_ms=120_000,
                        broadcast_state="live_observer_feed",
                        game_state="official_round",
                    ),
                    StateInterval(
                        segment=segment,
                        round=rounds[1],
                        start_ms=120_000,
                        end_ms=260_000,
                        broadcast_state="live_observer_feed",
                        game_state="official_round",
                    ),
                    StateInterval(
                        segment=segment,
                        round=rounds[2],
                        start_ms=260_000,
                        end_ms=300_000,
                        broadcast_state="live_observer_feed",
                        game_state="official_round",
                    ),
                )
                session.add_all(intervals)
                session.flush()
                game_id = game.id

            review = ReviewService(store, artifacts)
            def materialize_evidence_clip(spec, _path):
                reference = artifacts.put_bytes(spec.to_bytes(), "video/mp4")
                store.register_artifact(reference)
                # Synthetic provenance fixture; these bytes are not real video.
                store._record_source_clip(reference, source_sha256=spec.source_sha256, start_ms=spec.start_ms, end_ms=spec.end_ms)
                return reference

            service = SimpleNamespace(
                store=store,
                artifacts=artifacts,
                _source_artifact_path=lambda _sha256: source_path,
                _materialize_evidence_clip=materialize_evidence_clip,
                apply_correction=lambda **payload: review.correction_dict(
                    review.apply_correction(**payload)
                ),
            )
            applied = _apply_reviewed_labels(service, [game_id], loaded)
            self.assertEqual(applied["label_count"], 13)
            self.assertEqual(applied["round_numbers"], [1, 2, 3])
            self.assertEqual(len(applied["correction_ids"]), 3)
            corrections = review.corrections(game_id)
            self.assertEqual(len(corrections), 3)
            self.assertEqual(corrections[2]["replacement"]["observations"], [])
            self.assertTrue(
                corrections[2]["replacement"]["reviewed_scope_complete_round_killfeed"]
            )
            self.assertEqual(
                corrections[2]["replacement"]["reviewed_labels_sha256"],
                loaded["reviewed_labels_sha256"],
            )
            store.close()

        with TemporaryDirectory() as directory:
            tampered = Path(directory) / "labels.json"
            payload = json.loads(candidate.read_text())
            payload["spike_detonation_deaths"][0]["ordinary_kills"] = True
            tampered.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source-bound human-reviewed"):
                _load_reviewed_labels(
                    tampered,
                    expected_sha256=sha256(tampered.read_bytes()).hexdigest(),
                    source_sha256=payload["source_sha256"],
                )

    def test_reviewed_kill_evaluation_measures_misses_and_timing(self):
        observations = [
            {
                "kind": "kill",
                "series_key": "series", "ordinal": 1,
                "round_number": 3,
                "timestamp_ms": 1_000,
                "attributes": {"killer": "Filu", "victim": "crashies"},
            },
            {
                "kind": "kill",
                "series_key": "series", "ordinal": 1,
                "round_number": 3,
                "timestamp_ms": 2_000,
                "attributes": {"killer": "Filu", "victim": "Alfajer"},
            },
        ]
        predictions = [
            {
                "code": "kill",
                "round_number": 3,
                "start_ms": 1_050,
                "output": {"value": {"killer": "filu", "victim": "Crashies"}},
            }
        ]

        quality, critical = _reviewed_kill_evaluation(
            predictions, observations, coverage=[{"lane": "killfeed", "coverage": "visible", "timestamp_ms": 900, "end_ms": 2100}], selected_map=("series", 1), round_windows={3: [(900, 2100)]}, sampling_interval_ms=100
        )

        self.assertEqual(quality["status"], "failed")
        self.assertEqual(quality["true_positive"], 1)
        self.assertEqual(quality["false_positive"], 0)
        self.assertEqual(quality["false_negative"], 1)
        self.assertEqual(quality["recall"], 0.5)
        self.assertEqual(quality["timing"]["max_error_ms"], 50)
        self.assertEqual(critical["status"], "gated")

    def test_unreadable_killfeed_is_not_measured_as_missed_kills(self):
        truth = [{"kind": "kill", "series_key": "series", "ordinal": 1, "round_number": 1, "timestamp_ms": 1000,
                  "attributes": {"killer": "A", "victim": "B"}}]
        windows = {1: [(0, 2000)]}
        for coverage in ([], [{"lane": "killfeed", "coverage": "unreadable"}],
                         [{"lane": "killfeed", "coverage": "visible", "timestamp_ms": 0, "end_ms": 10}, {"lane": "killfeed", "coverage": "unknown_layout"}],
                         [{"lane": "killfeed", "coverage": "visible", "timestamp_ms": 10000, "end_ms": 10001}]):
            quality, critical = _reviewed_kill_evaluation([], truth, coverage=coverage, selected_map=("series", 1), round_windows=windows)
            self.assertEqual(quality["status"], "gated")
            self.assertNotIn("false_negative", quality)
            self.assertEqual(critical["status"], "gated")
            self.assertIsNone(critical["replay_leakage"])
        coverage = [{"lane": "killfeed", "coverage": "visible", "timestamp_ms": 0, "end_ms": 2000}]
        quality, critical = _reviewed_kill_evaluation([], truth, coverage=coverage, selected_map=("series", 1), round_windows=windows)
        self.assertEqual((quality["status"], quality["false_negative"]), ("failed", 1))
        self.assertEqual(quality["timing"]["status"], "gated")
        self.assertIsNone(quality["timing"]["max_error_ms"])
        self.assertIsNone(quality["precision"])
        self.assertEqual(critical["status"], "gated")
        self.assertEqual(_reviewed_kill_evaluation([], truth, coverage=coverage, selected_map=("series", 1), round_windows=windows, map_game_count=2)[0]["status"], "gated")
        self.assertEqual(_reviewed_kill_evaluation([], truth, coverage=coverage, selected_map=("other", 1), round_windows=windows)[0]["status"], "gated")
        replay_prediction = [{"code": "kill", "round_number": 1, "start_ms": 99000, "output": {"value": {"killer": "A", "victim": "B"}}}]
        self.assertEqual(_reviewed_kill_evaluation(replay_prediction, truth, coverage=coverage, selected_map=("series", 1), round_windows=windows)[0]["status"], "gated")
        replay_prediction[0]["start_ms"] = 1500
        coverage.append({"lane": "killfeed", "coverage": "replay", "timestamp_ms": 1400, "end_ms": 2000})
        self.assertEqual(_reviewed_kill_evaluation(replay_prediction, truth, coverage=coverage, selected_map=("series", 1), round_windows=windows)[0]["status"], "gated")
        late = [{"code": "kill", "round_number": 1, "start_ms": 5000, "output": {"value": {"killer": "A", "victim": "B"}}}]
        coverage = [{"lane": "killfeed", "coverage": "visible", "timestamp_ms": 0, "end_ms": 6000}]
        windows = {1: [(0, 6000)]}
        quality, _ = _reviewed_kill_evaluation(late, truth, coverage=coverage, selected_map=("series", 1), round_windows=windows, sampling_interval_ms=100)
        self.assertEqual((quality["true_positive"], quality["false_positive"], quality["false_negative"]), (0, 1, 1))

    def test_selective_asset_acquisition_is_hash_bound_and_unreviewed(self):
        content = b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9Z4h8AAAAASUVORK5CYII="
        )
        digest = sha256(content).hexdigest()
        manifest = {
            "$schema": "https://wayfinder.local/schemas/vision-assets-1.0.json",
            "schema_version": "1.0",
            "primary_catalog": {
                "manifest_id": "test-catalog",
                "provider": "Riot Games Public Content Catalog",
                "reason": "selective test fixture",
                "size_bytes": 1,
                "source_url": "https://example.test/catalog.zip",
                "version": "13.04",
                "status": "not_downloaded",
            },
            "fallback_metadata": {
                "branch": "release-13.04",
                "provider": "test mirror",
                "scope": "unit test",
                "source_url": "https://example.test/catalog",
                "version": "13.04",
                "version_source_url": "https://example.test/version",
                "retrieved_at": "2026-08-23T12:00:00Z",
            },
            "assets": [
                {
                    "asset_id": "agent:sova",
                    "kind": "agent_icon",
                    "agent": "Sova",
                    "source_url": "https://media.example.test/sova.png",
                    "metadata_source_url": "https://example.test/catalog",
                    "retrieved_at": "2026-08-23T12:00:00Z",
                    "sha256": digest,
                    "size_bytes": len(content),
                    "media_type": "image/png",
                    "license": "provenance-only test asset",
                    "provenance": "test catalog",
                    "package_applicability": ["candidate-only"],
                    "calibration_status": "uncalibrated",
                }
            ],
        }
        with TemporaryDirectory() as directory:
            receipt = acquire_assets(
                manifest,
                Path(directory),
                fetch=lambda _url: content,
            )
            self.assertEqual(receipt["status"], "acquired")
            self.assertFalse(receipt["broadcast_ground_truth"])
            self.assertEqual(receipt["assets"][0]["calibration_status"], "uncalibrated")
            self.assertEqual(receipt["assets"][0]["sha256"], digest)
            self.assertTrue(Path(receipt["assets"][0]["cache_path"]).is_file())

            manifest["assets"][0]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "hash"):
                acquire_assets(
                    manifest,
                    Path(directory) / "bad",
                    fetch=lambda _url: content,
                )

            incomplete = dict(manifest)
            incomplete.pop("fallback_metadata")
            with self.assertRaisesRegex(ValueError, "manifest provenance"):
                acquire_assets(incomplete, Path(directory) / "incomplete")

            non_png = dict(manifest)
            non_png["assets"] = [
                {
                    **manifest["assets"][0],
                    "sha256": sha256(b"not png").hexdigest(),
                    "size_bytes": 7,
                }
            ]
            with self.assertRaisesRegex(ValueError, "PNG"):
                acquire_assets(
                    non_png,
                    Path(directory) / "not-png",
                    fetch=lambda _url: b"not png",
                )

        self.assertEqual(receipt["primary_catalog"]["version"], "13.04")
        self.assertEqual(receipt["fallback_metadata"]["version"], "13.04")
        with self.assertRaisesRegex(ValueError, "outside the repository"):
            acquire_assets(
                manifest,
                ROOT / "data" / "vision" / "downloaded-assets",
                fetch=lambda _url: content,
            )

    def test_promotion_corpus_requires_two_resolutions_and_declared_agent_ability_coverage(self):
        def row(index, series, package, layout, agent, ability, capability="ability_state"):
            return AnnotationRow(
                source_sha256=f"{index:064x}",
                broadcast_id=f"broadcast-{index}",
                series_id=series,
                package_id=package,
                split="test",
                layout_id=layout,
                layout_version="1.0",
                region="side_rail",
                crop_sha256=f"{index + 100:064x}",
                timestamp_ms=index * 1_000,
                raw_label=f"{capability}:available",
                coverage="visible",
                player=f"player-{index}",
                team_role="target_team",
                agent=agent,
                ability=ability,
                round_id="round-1",
                review_status="reviewed",
                reviewer="analyst",
                derivation_version="review@1",
            )

        region = (LayoutRegion("side_rail", NormalizedROI(0, 0, 1, 1)),)
        registry = LayoutRegistry(
            (
                LayoutProfile("layout-a", "1.0", "package-a", 1920, 1080, (f"{1:064x}",), region),
                LayoutProfile("layout-b", "1.0", "package-b", 1280, 720, (f"{2:064x}",), region),
            )
        )
        report = promotion_corpus_coverage(
            (
                row(1, "series-a", "package-a", "layout-a", "Sova", "Recon Bolt"),
                row(2, "series-b", "package-b", "layout-b", "Omen", "Dark Cover"),
            ),
            registry=registry,
            capability="ability_state",
            supported_agents=("Sova", "Omen"),
            supported_abilities=("Recon Bolt", "Dark Cover", "Paranoia"),
        )

        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["series_count"], 2)
        self.assertEqual(report["layout_count"], 2)
        self.assertEqual(report["resolution_count"], 2)
        self.assertEqual(report["missing_agents"], [])
        self.assertEqual(report["missing_abilities"], ["Paranoia"])

        wrong_lane = promotion_corpus_coverage(
            (
                row(1, "series-a", "package-a", "layout-a", "Sova", "Recon Bolt", "kill"),
                row(2, "series-b", "package-b", "layout-b", "Omen", "Dark Cover", "kill"),
            ),
            registry=registry,
            capability="ability_state",
            supported_agents=("Sova",),
            supported_abilities=("Recon Bolt",),
        )
        self.assertEqual(wrong_lane["status"], "failed")
        self.assertEqual(wrong_lane["series_count"], 0)

    def test_model_card_cannot_promote_the_aggregate_full_core_flag(self):
        report = SimpleNamespace(
            status="passed",
            capabilities={},
            critical_errors={},
            timing={"status": "passed"},
            review_burden={"status": "passed"},
            baseline={
                "kind": "template_ocr_transition",
                "status": "measured",
                "learned_fallback": False,
                "components": {"tesseract": "measured"},
            },
            parity={"cpu_fp32": "passed", "coreml_fp16": "passed"},
        )
        card = {
            "schema_version": "1.0",
            "model_id": "monolith",
            "model_version": "1",
            "architecture": "mobilenet_v3_small",
            "capability": "full_core_vision",
            "checkpoint_sha256": "a" * 64,
            "corpus_sha256": "b" * 64,
            "gate_report_sha256": "c" * 64,
            "split_lineage": {},
            "cpu_oracle": "fp32",
            "coreml_parity": "passed",
            "rollback_model_id": "previous",
        }
        decision = promotion_eligibility(
            report,
            model_card=card,
            parity={"cpu_fp32": "passed", "coreml_fp16": "passed"},
        )
        self.assertFalse(decision["eligible"])
        self.assertIn("specialized lane", " ".join(decision["reasons"]))

    def test_m5_benchmark_reports_cold_warm_decode_and_gated_model_paths(self):
        stats = SimpleNamespace(
            planned_frames=2,
            backend="opencv",
            optimized=False,
            decode_ms=20.0,
            copies=2,
            fallback_reason="VideoToolbox unavailable",
            hardware_decode=False,
            frames_read=2,
            seeks=2,
        )
        import numpy as np

        decoded = SimpleNamespace(
            stats=stats,
            fps=30.0,
            frames=(
                Frame(
                    "source",
                    0,
                    0,
                    2,
                    2,
                    pixels=np.array(
                        [
                            [[0, 0, 255], [0, 255, 0]],
                            [[255, 0, 0], [255, 255, 255]],
                        ],
                        dtype=np.uint8,
                    ),
                    pixel_format="bgr24",
                ),
            ),
        )
        with TemporaryDirectory() as directory:
            source = Path(directory) / "sample.mp4"
            source.write_bytes(b"video")
            report = benchmark_source(
                source,
                timestamps_ms=(0, 1_000),
                backend="opencv",
                decode=lambda *_args, **_kwargs: decoded,
                host={
                    "system": "Darwin",
                    "release": "25.0",
                    "machine": "arm64",
                    "processor": "Apple M5 Pro",
                    "target_m5_pro": True,
                    "memory_bytes": 24 * 1024**3,
                },
            )

        self.assertEqual([row["run_scope"] for row in report["runs"]], ["first", "warm"])
        self.assertEqual(report["runs"][0]["requested_sample_throughput_fps"], 100.0)
        self.assertEqual(
            [row["cache_state"] for row in report["runs"]],
            ["uncontrolled", "uncontrolled"],
        )
        self.assertEqual(report["decode"]["warm_cache_status"], "gated")
        self.assertEqual(report["host"]["processor"], "Apple M5 Pro")
        self.assertEqual(report["hardware_gate"]["status"], "passed")
        self.assertEqual(report["inference"]["cpu_fp32"]["provider"], "pytorch-cpu-fp32")
        self.assertEqual(report["inference"]["cpu_fp32"]["semantic_role"], "oracle")
        self.assertEqual(report["inference"]["cpu_fp32"]["status"], "gated")
        self.assertEqual(report["inference"]["coreml_fp16"]["status"], "gated")
        self.assertEqual(report["inference"]["int8"]["status"], "excluded")
        self.assertEqual(report["status"], "gated")

        stats.frames_read = 1
        with TemporaryDirectory() as directory:
            failed_source = Path(directory) / "sample.mp4"
            failed_source.write_bytes(b"video")
            failed = benchmark_source(
                failed_source,
                timestamps_ms=(0, 1_000),
                backend="opencv",
                decode=lambda *_args, **_kwargs: decoded,
                host={
                    "system": "Darwin",
                    "release": "25.0",
                    "machine": "arm64",
                    "processor": "Apple M5 Pro",
                    "target_m5_pro": True,
                    "memory_bytes": 24 * 1024**3,
                },
            )
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["runs"][0]["status"], "failed")

    def test_m5_benchmark_measures_reviewed_cpu_and_coreml_artifacts_and_parity(self):
        stats = SimpleNamespace(
            planned_frames=2,
            backend="videotoolbox",
            optimized=True,
            decode_ms=10.0,
            copies=1,
            fallback_reason=None,
            hardware_decode=True,
            frames_read=2,
            seeks=1,
        )
        import numpy as np

        decoded = SimpleNamespace(
            stats=stats,
            fps=30.0,
            frames=(
                Frame(
                    "source",
                    0,
                    0,
                    2,
                    2,
                    pixels=np.array(
                        [
                            [[0, 0, 255], [0, 255, 0]],
                            [[255, 0, 0], [255, 255, 255]],
                        ],
                        dtype=np.uint8,
                    ),
                    pixel_format="bgr24",
                ),
            ),
        )
        host = {
            "system": "Darwin",
            "release": "25.0",
            "machine": "arm64",
            "processor": "Apple M5 Pro",
            "target_m5_pro": True,
            "memory_bytes": 24 * 1024**3,
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample.mp4"
            source.write_bytes(b"video")
            checkpoint = root / "model.torchscript"
            checkpoint.write_bytes(b"reviewed torchscript")
            coreml = root / "model.mlpackage"
            coreml.write_bytes(b"reviewed coreml mlprogram")
            checkpoint_hash = sha256(checkpoint.read_bytes()).hexdigest()
            source_hash = sha256(source.read_bytes()).hexdigest()
            registry = root / "layouts.json"
            registry.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "layouts": [
                            {
                                "layout_id": "reviewed-layout",
                                "layout_version": "1",
                                "package_id": "package-a",
                                "width": 2,
                                "height": 2,
                                "source_sha256": [source_hash],
                                "regions": {"side_rail:0": [0, 0, 0.5, 1]},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            registry_hash = sha256(registry.read_bytes()).hexdigest()
            runtime_contract = {
                "task": "fixed_roi_ability_slot_classifier",
                "region": "side_rail",
                "package_ids": ["package-a"],
                "input": {
                    "name": "images",
                    "shape": [1, 3, 2, 2],
                    "dtype": "float32",
                    "channel_order": "RGB",
                    "resize_rule": "stretch_bilinear",
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225],
                },
                "output": {"name": "logits"},
                "classes": [
                    {
                        "agent": "Omen",
                        "life_state": "alive",
                        "abilities": [
                            {
                                "ability": "Dark Cover",
                                "state": None,
                                "available": True,
                                "charges": 2,
                            }
                        ],
                    },
                    {"agent": "Omen", "life_state": "dead", "abilities": []},
                ],
                "min_confidence": 0.9,
            }

            def metadata(path, artifact, provider, precision):
                payload = {
                    "schema_version": "1.0",
                    "review_status": "reviewed",
                    "artifact_format": "torchscript" if provider == "pytorch-cpu-fp32" else "mlprogram",
                    "artifact_sha256": sha256(artifact.read_bytes()).hexdigest(),
                    "checkpoint_sha256": checkpoint_hash,
                    "model_id": "ability-state",
                    "model_version": "1",
                    "provider": provider,
                    "precision": precision,
                    "runtime_contract": runtime_contract,
                    "provenance": "reviewed test artifact",
                }
                path.write_text(json.dumps(payload), encoding="utf-8")

            cpu_meta = root / "cpu.json"
            coreml_meta = root / "coreml.json"
            metadata(cpu_meta, checkpoint, "pytorch-cpu-fp32", "fp32")
            metadata(coreml_meta, coreml, "coreml-mlprogram", "fp16")
            report = benchmark_source(
                source,
                timestamps_ms=(0, 1_000),
                backend="videotoolbox",
                decode=lambda *_args, **_kwargs: decoded,
                host=host,
                cpu_artifact=checkpoint,
                cpu_metadata=cpu_meta,
                cpu_metadata_sha256=sha256(cpu_meta.read_bytes()).hexdigest(),
                coreml_artifact=coreml,
                coreml_metadata=coreml_meta,
                coreml_metadata_sha256=sha256(coreml_meta.read_bytes()).hexdigest(),
                layout_registry=registry,
                layout_registry_sha256=registry_hash,
                layout_id="reviewed-layout",
                rail_slot=0,
                cpu_runner=lambda sample: (
                    self.assertEqual(sample.shape, (1, 3, 2, 2)) or [0.9, 0.1]
                ),
                coreml_runner=lambda sample: (
                    self.assertEqual(sample.shape, (1, 3, 2, 2)) or [0.8999, 0.1001]
                ),
            )

            self.assertEqual(report["inference"]["cpu_fp32"]["status"], "measured")
            self.assertEqual(report["inference"]["coreml_fp16"]["status"], "measured")
            self.assertEqual(report["parity"]["status"], "passed")
            self.assertEqual(
                report["inference"]["coreml_fp16"]["checkpoint_sha256"],
                checkpoint_hash,
            )
            self.assertIsNotNone(report["inference"]["cpu_fp32"]["first_latency_ms"])
            self.assertIsNotNone(report["inference"]["cpu_fp32"]["warm_latency_ms"])
            self.assertGreater(report["inference"]["cpu_fp32"]["throughput_fps"], 0)
            self.assertEqual(report["status"], "passed")

            coreml_payload = json.loads(coreml_meta.read_text())
            coreml_payload["model_version"] = "different"
            coreml_meta.write_text(json.dumps(coreml_payload), encoding="utf-8")
            mismatched = benchmark_source(
                source,
                timestamps_ms=(0,),
                decode=lambda *_args, **_kwargs: decoded,
                host=host,
                cpu_artifact=checkpoint,
                cpu_metadata=cpu_meta,
                cpu_metadata_sha256=sha256(cpu_meta.read_bytes()).hexdigest(),
                coreml_artifact=coreml,
                coreml_metadata=coreml_meta,
                coreml_metadata_sha256=sha256(coreml_meta.read_bytes()).hexdigest(),
                layout_registry=registry,
                layout_registry_sha256=registry_hash,
                layout_id="reviewed-layout",
                rail_slot=0,
                cpu_runner=lambda _sample: [0.9, 0.1],
                coreml_runner=lambda _sample: [0.8999, 0.1001],
            )
            self.assertEqual(mismatched["parity"]["status"], "failed")
            self.assertIn("lineage", mismatched["parity"]["reason"])
            self.assertEqual(mismatched["status"], "failed")

            cpu_meta.unlink()
            with self.assertRaisesRegex(ValueError, "metadata"):
                benchmark_source(
                    source,
                    timestamps_ms=(0,),
                    decode=lambda *_args, **_kwargs: decoded,
                    host=host,
                    cpu_artifact=checkpoint,
                    layout_registry=registry,
                    layout_registry_sha256=registry_hash,
                    layout_id="reviewed-layout",
                    rail_slot=0,
                    cpu_runner=lambda _sample: [1.0],
                )

    def test_real_vod_report_does_not_turn_review_coverage_into_correction_evidence(self):
        report = real_vod_report(
            source_sha256="a" * 64,
            batch_status="completed",
            stage_statuses={
                "source_acquire": "completed",
                "vision_detections": "completed",
                "vision_observations": "completed",
                "dossier": "completed",
            },
            coverage=(
                {
                    "lane": "side_rail",
                    "coverage": "unreadable",
                    "reason": "canonical reviewed live Round ownership is unavailable",
                },
            ),
            fact_count=0,
            observation_count=0,
            reviewable_item_count=0,
            reviewed_item_count=0,
            coverage_item_count=1,
            vision_correction_count=0,
            recomputation_stage_count=0,
            dossier={"partial": True, "unknowns": ["Round ownership unavailable"]},
        )

        self.assertEqual(report["steps"]["ingest"]["status"], "passed")
        self.assertEqual(report["steps"]["vision_stage"]["status"], "passed")
        self.assertEqual(report["steps"]["pixel_extraction"]["status"], "gated")
        self.assertEqual(report["steps"]["pixel_extraction"]["coverage_rows"], 1)
        self.assertEqual(
            report["steps"]["pixel_extraction"][
                "layout_bound_coverage_interval_count"
            ],
            0,
        )
        self.assertIsNone(report["steps"]["pixel_extraction"]["decoded_frame_count"])
        self.assertEqual(report["steps"]["review"]["status"], "gated")
        self.assertEqual(report["steps"]["review"]["coverage_item_count"], 1)
        self.assertEqual(report["steps"]["correction"]["status"], "gated")
        self.assertEqual(report["steps"]["selective_recomputation"]["status"], "gated")
        self.assertEqual(report["critical_integrity"]["status"], "gated")
        self.assertFalse(report["capability_flags"]["full_core_vision"])
        self.assertEqual(report["status"], "gated")

        candidate = real_vod_report(
            source_sha256="a" * 64,
            batch_status="completed",
            stage_statuses={
                "vision_detections": "completed",
                "vision_observations": "completed",
                "dossier": "completed",
            },
            coverage=(
                {
                    "timestamp_ms": 0,
                    "lane": "round_ownership",
                    "coverage": "visible",
                    "layout_id": "layout-a",
                    "review_candidate": True,
                },
                {
                    "timestamp_ms": 5_000,
                    "lane": "round_ownership",
                    "coverage": "visible",
                    "layout_id": "layout-a",
                    "review_candidate": True,
                },
            ),
            fact_count=0,
            observation_count=0,
            reviewable_item_count=0,
            reviewed_item_count=0,
            coverage_item_count=2,
            vision_correction_count=0,
            recomputation_stage_count=0,
            dossier={"partial": True, "unknowns": ["Round review required"]},
        )
        self.assertEqual(candidate["steps"]["pixel_extraction"]["status"], "passed")
        self.assertEqual(candidate["steps"]["pixel_extraction"]["decoded_frame_count"], 2)
        self.assertEqual(candidate["steps"]["review"]["status"], "gated")
        self.assertEqual(candidate["steps"]["correction"]["status"], "gated")
        self.assertEqual(
            candidate["steps"]["correction"]["reason"],
            "no reviewable gameplay fact exists without canonical reviewed Round ownership",
        )

        candidate_with_fact = real_vod_report(
            source_sha256="a" * 64,
            batch_status="completed",
            stage_statuses={
                "vision_detections": "completed",
                "vision_observations": "completed",
                "dossier": "completed",
            },
            coverage=(),
            fact_count=1,
            observation_count=1,
            reviewable_item_count=1,
            reviewed_item_count=0,
            coverage_item_count=0,
            vision_correction_count=0,
            recomputation_stage_count=0,
            dossier={"partial": True, "unknowns": ["Fact review required"]},
        )
        self.assertEqual(
            candidate_with_fact["steps"]["correction"]["reason"],
            "no human-reviewed gameplay fact correction was supplied",
        )

        failed = real_vod_report(
            source_sha256="a" * 64,
            batch_status="failed",
            batch_errors=("production stage failed",),
            stage_statuses={},
            coverage=(),
            fact_count=0,
            observation_count=0,
            reviewable_item_count=0,
            reviewed_item_count=0,
            coverage_item_count=0,
            vision_correction_count=0,
            recomputation_stage_count=0,
            dossier={},
        )
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["steps"]["ingest"]["reason"], "production stage failed")

    def test_failed_measurements_are_not_downgraded_to_external_gates(self):
        gated = {"coreml_primary": {"status": "gated"}}
        passed = {"coreml_primary": {"status": "passed"}}
        self.assertEqual(_report_status([{"status": "failed"}], True, gated), "failed")
        self.assertEqual(_report_status([{"status": "passed"}], False, passed), "gated")
        self.assertEqual(_report_status([{"status": "passed"}], True, gated), "gated")
        self.assertEqual(_report_status([{"status": "passed"}], True, passed), "passed")

    def test_benchmark_is_gated_without_real_sources_and_labels_synthetic_scope(self):
        environment = os.environ.copy()
        environment.pop("WAYFINDER_BENCH_SINGLE_MAP", None)
        environment.pop("WAYFINDER_BENCH_LONG_BROADCAST", None)
        environment.pop("WAYFINDER_BENCH_META_WINDOW", None)
        completed = subprocess.run(
            [sys.executable, "tools/benchmark.py"],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 1, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertEqual(report["status"], "gated")
        self.assertEqual(
            [row["status"] for row in report["cases"]], ["gated", "gated"]
        )
        self.assertIn("not VOD", report["synthetic_index"]["measurement_scope"])

    def test_report_schema_and_local_launcher_are_available(self):
        schema = json.loads(
            (ROOT / "benchmarks" / "report.schema.json").read_text(encoding="utf-8")
        )
        self.assertIn("status", schema["required"])

        m5_schema = json.loads(
            (ROOT / "benchmarks" / "m5-report.schema.json").read_text(encoding="utf-8")
        )
        self.assertIn("inference_roi", m5_schema["properties"])
        inference_lane = m5_schema["$defs"]["inferenceLane"]
        self.assertIn("review_status", inference_lane["required"])
        parity = m5_schema["$defs"]["parityStage"]["properties"]
        self.assertTrue(
            {
                "checkpoint_sha256",
                "cpu_artifact_sha256",
                "coreml_artifact_sha256",
                "runtime_contract_sha256",
            }.issubset(parity)
        )
        completed = subprocess.run(
            [sys.executable, "tools/dev.py", "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("local Wayfinder API and UI", completed.stdout)
        package = json.loads(
            (ROOT / "website" / "package.json").read_text(encoding="utf-8")
        )
        for script in ("dev", "start"):
            self.assertIn("--hostname 127.0.0.1", package["scripts"][script])
        launcher = (ROOT / "tools" / "dev.py").read_text(encoding="utf-8")
        self.assertIn('"--host",\n        "127.0.0.1"', launcher)


if __name__ == "__main__":
    unittest.main()
