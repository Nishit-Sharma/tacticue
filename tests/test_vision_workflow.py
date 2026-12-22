import json
import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sqlalchemy import select

from backend.workflow import LocalWorkflowService, VisionExtractionResult, _fact_interval
from tests.test_observations import _game_state
from wayfinder.artifacts import ArtifactStore, file_sha256
from wayfinder.domain import (
    Detection,
    MapGame,
    Observation,
    RawSample,
    Round,
    Segment,
    Series,
    Source,
    StageRun,
    StateInterval,
)
from wayfinder.extraction.clips import ClipSpec
from wayfinder.extraction.broadcast_signals import extract_broadcast_intervals
from wayfinder.extraction.contract import CoverageState, Frame
from wayfinder.extraction.killfeed import KillfeedSample
from wayfinder.extraction.layouts import load_layout_registry
from wayfinder.extraction.observations import (
    AbilityUse,
    CombatEvent,
    DetectedFact,
    DetectorVersion,
    ExtractedObservation,
    ObservationKind,
    TeamRole,
    ObservationContext,
)
from wayfinder.extraction.vision import (
    compress_coverage,
    extract_visual_facts,
    review_coverage,
    review_timestamps,
    timestamps,
)
from wayfinder.review import ReviewService
from wayfinder.game_state import reconstruct_game_state
from wayfinder.reviewed_manifest import (
    index_samples,
    load_companion_file,
    prepare_observations,
    round_signals,
)
from wayfinder.store import WayfinderStore


NOT_READ = {"abilities_not_read", "spike_not_read"}


def _coverage_row(timestamp_ms, lane, coverage, reason, **extra):
    return {"timestamp_ms": timestamp_ms, "end_ms": timestamp_ms + 1, "lane": lane,
            "coverage": coverage, "reason": reason, **extra}


@contextmanager
def _map_with_coverage(rows, metadata=None, round_metadata=None):
    """Save a map whose detector found nothing and left these coverage rows. It has a Round if round_metadata is given."""
    provenance = {
        "source_sha256": "a" * 64, "contract_version": "1.0", "contract_hash": "c" * 64,
        "layout_registry_hash": "d" * 64, "detector_hashes": {}, "template_hashes": {},
        "model_hashes": {}, "temporal_rule_versions": {},
    }
    with tempfile.TemporaryDirectory() as directory:
        store = WayfinderStore(Path(directory) / "wayfinder.sqlite3")
        with store.session() as session:
            segment = Segment(source=Source(kind="local_file", locator="source.mp4", content_sha256="a" * 64),
                              start_ms=0, end_ms=10_000)
            game = MapGame(series=Series(segment=segment, target_team="Fnatic", opponent="MKOI"),
                           ordinal=1, official_map="Ascent", metadata_json=metadata or {})
            if round_metadata is not None:
                game.rounds.append(Round(number=1, setup_start_ms=0, metadata_json=round_metadata))
            session.add(game)
            session.flush()
            game_id = game.id
        LocalWorkflowService(store, ArtifactStore(Path(directory) / "artifacts")).persist_vision_result(
            game_id, VisionExtractionResult((), (), tuple(rows), provenance))
        try:
            yield store, game_id
        finally:
            store.close()


class VisionWorkflowTests(unittest.TestCase):
    def test_fact_interval_spans_only_contiguous_live_segments_of_one_round(self):
        first = SimpleNamespace(
            round_id=1,
            start_ms=100,
            end_ms=200,
            broadcast_state="live_observer_feed",
        )
        rows = (
            first,
            SimpleNamespace(
                round_id=1,
                start_ms=200,
                end_ms=300,
                broadcast_state="live_observer_feed",
            ),
            SimpleNamespace(
                round_id=1,
                start_ms=300,
                end_ms=400,
                broadcast_state="replay",
            ),
            SimpleNamespace(
                round_id=2,
                start_ms=400,
                end_ms=500,
                broadcast_state="live_observer_feed",
            ),
        )

        self.assertIs(_fact_interval(rows, 150, 250), first)
        self.assertIsNone(_fact_interval(rows, 250, 350))
        self.assertIsNone(_fact_interval(rows, 250, 450))

    def test_checked_in_partial_vod_companion_owns_three_reviewed_rounds(self):
        source_sha256 = "f94e75da851303216d40be486882984742dd29ee05501836cd4ca7b46e900f64"
        payload = load_companion_file(
            Path(__file__).resolve().parents[1]
            / "data/vision/five-minute-reviewed-companion.json",
            source_sha256,
        )
        samples = index_samples(payload)
        state = reconstruct_game_state(
            extract_broadcast_intervals(
                [row.broadcast for row in samples], end_ms=payload["end_ms"]
            ),
            round_signals(payload),
        )

        self.assertEqual(
            [(row.number, row.start_ms) for row in state.ready_rounds],
            [(1, 0), (2, 98_000), (3, 170_500)],
        )
        self.assertEqual(state.completion.value, "truncated")
        observations = prepare_observations(payload)
        self.assertEqual(payload["observation_sampling_interval_ms"], 100)
        self.assertEqual(len(observations), 24)
        self.assertEqual(
            {
                round_number: sum(
                    row.round_key[2] == round_number for row in observations
                )
                for round_number in (1, 2, 3)
            },
            {1: 5, 2: 7, 3: 12},
        )
        self.assertEqual(
            [
                row.value
                for row in observations
                if row.round_key[2] == 1
                and row.value
                in {
                    "Alfajer>flyuh",
                    "Chronicle>MONSTEERR",
                    "Alfajer>nataNk",
                }
            ],
            ["Alfajer>flyuh", "Chronicle>MONSTEERR", "Alfajer>nataNk"],
        )
        self.assertEqual(
            [
                row.value
                for row in observations
                if row.round_key[2] == 3
                and row.value in {"Boaster>baddyG", "kaajak>MONSTEERR"}
            ],
            ["Boaster>baddyG", "kaajak>MONSTEERR"],
        )
        self.assertEqual(
            [
                row.value
                for row in observations
                if row.round_key[2] == 3 and row.player == "Filu"
            ],
            ["Filu>crashies", "Filu>Alfajer"],
        )
        self.assertEqual(
            [row.value for row in observations if row.kind in {"ability_use", "spike_plant"}],
            ["Chronicle:Arc Rose", "kaajak:GATECRASH", "planted"],
        )
        self.assertIn(
            "Alfajer>baddyG",
            [row.value for row in observations if row.round_key[2] == 2],
        )
        self.assertIn(
            "kaajak>nataNk",
            [row.value for row in observations if row.round_key[2] == 3],
        )

    def test_nrg_companion_owns_the_two_user_approved_rounds(self):
        source_sha256 = "2de6bf1c56ccae908c55d2fb388ca378e5f2d5344faef7a40197f9ebae8706fc"
        payload = load_companion_file(
            Path(__file__).resolve().parents[1]
            / "data/vision/nrg-giantx-haven-reviewed-companion.json",
            source_sha256,
        )
        state = reconstruct_game_state(
            extract_broadcast_intervals(
                [row.broadcast for row in index_samples(payload)], end_ms=payload["end_ms"]
            ),
            round_signals(payload),
        )

        self.assertEqual(
            [
                (row.number, row.start_ms, row.live_start_ms, row.resolution_ms, row.end_ms)
                for row in state.ready_rounds
            ],
            [
                (1, 0, 17_200, 110_000, 119_000),
                (2, 137_000, 146_800, 249_716, 259_000),
            ],
        )

    def test_kill_timing_candidate_is_bound_to_all_reviewed_kills(self):
        root = Path(__file__).resolve().parents[1]
        companion_path = root / "data/vision/five-minute-reviewed-companion.json"
        companion = json.loads(companion_path.read_text(encoding="utf-8"))
        candidate = json.loads(
            (root / "data/vision/fnatic-koi-kill-timing-review-candidate.json")
            .read_text(encoding="utf-8")
        )

        self.assertEqual(candidate["companion_sha256"], file_sha256(companion_path))
        self.assertEqual(
            {row["id"] for row in candidate["events"]},
            {row["id"] for row in companion["observations"] if row["kind"] == "kill"},
        )
        self.assertEqual(candidate["review_status"], "human_reviewed")
        self.assertEqual(candidate["diagnostic_result_if_accepted"]["truth_count"], 21)
        self.assertLessEqual(
            candidate["diagnostic_result_if_accepted"]["max_timing_error_ms"],
            candidate["diagnostic_result_if_accepted"]["timing_gate_ms"],
        )

    def test_round_review_sampling_is_bounded_and_never_compressed_away(self):
        source_sha256 = "f94e75da851303216d40be486882984742dd29ee05501836cd4ca7b46e900f64"
        timestamps = review_timestamps(0, 312_020)
        self.assertEqual(len(timestamps), 63)
        self.assertEqual(timestamps[:2], (0, 5_000))
        frame = Frame(
            source_sha256,
            timestamps[0],
            0,
            1920,
            1080,
            np.zeros((1080, 1920, 3), dtype=np.uint8),
        )
        first = review_coverage(frame, load_layout_registry())
        second = review_coverage(
            replace(frame, timestamp_ms=timestamps[1]), load_layout_registry()
        )

        self.assertEqual(first["lane"], "round_ownership")
        self.assertTrue(first["review_candidate"])
        self.assertEqual(first["coverage"], "visible")
        self.assertEqual(len(compress_coverage((first, second))), 2)

    def test_live_vision_sampling_matches_reviewed_killfeed_resolution(self):
        values = timestamps(_game_state())

        self.assertEqual(values[:3], (2_000, 2_100, 2_200))

    def test_coverage_compression_preserves_gaps_and_ownership(self):
        def row(time, scope):
            return {"timestamp_ms": time, "end_ms": time + 1, "lane": "killfeed", "coverage": "visible", "reason": "sampled", "_scope": scope}
        rows = compress_coverage((row(1000, "a"), row(1101, "a"), row(1201, "b"), row(1401, "b"), row(100000, "b")))
        self.assertEqual([(item["timestamp_ms"], item["end_ms"]) for item in rows], [(1000, 1102), (1201, 1202), (1401, 1402), (100000, 100001)])
        self.assertTrue(all("_scope" not in item for item in rows))

    def test_missing_reviewed_lane_assets_emit_coverage_without_fabricating_facts(self):
        source_sha256 = "f94e75da851303216d40be486882984742dd29ee05501836cd4ca7b46e900f64"
        provenance = {
            "source_sha256": source_sha256,
            "contract_version": "1.0",
            "contract_hash": "c" * 64,
            "layout_registry_hash": "d" * 64,
            "detector_hashes": {},
            "template_hashes": {},
            "model_hashes": {},
            "temporal_rule_versions": {},
        }
        result = extract_visual_facts(
            [Frame(source_sha256, 5_000, 150, 1920, 1080, None)],
            context=ObservationContext(
                source_sha256,
                source_sha256,
                "1",
                "Ascent",
                "ascent-2025-01",
                "Fnatic",
                "MKOI",
            ),
            game_state=_game_state(),
            roster=(),
            layout_registry=load_layout_registry(),
            provenance=provenance,
        )
        self.assertEqual(result.facts, ())
        self.assertEqual(result.observations, ())
        self.assertEqual(
            [(row["lane"], row["coverage"]) for row in result.coverage],
            [("killfeed", "unreadable"), ("objective", "unreadable"), ("side_rail", "unreadable")],
        )
        reader = SimpleNamespace(read=lambda frame, layout, roster, round_id: KillfeedSample(
            frame.source_id, frame.timestamp_ms, round_id, CoverageState.UNREADABLE,
            layout.layout_id, layout.layout_version, ()))
        result = extract_visual_facts(
            [Frame(source_sha256, 5_000, 150, 1920, 1080, None)],
            context=ObservationContext(source_sha256, source_sha256, "1", "Ascent", "ascent-2025-01", "Fnatic", "MKOI"),
            game_state=_game_state(), roster=(), layout_registry=load_layout_registry(),
            provenance=provenance, killfeed_reader=reader,
        )
        kill = next(row for row in result.coverage if row["lane"] == "killfeed")
        self.assertEqual((kill["coverage"], kill["reason"]), ("unreadable", "killfeed ROI or OCR unreadable"))

    def test_versioned_result_persists_once_through_existing_fact_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            artifacts = ArtifactStore(root / "artifacts")
            with store.session() as session:
                source = Source(
                    kind="local_file", locator="match.mp4", content_sha256="a" * 64
                )
                segment = Segment(source=source, start_ms=0, end_ms=30_000)
                series = Series(segment=segment, target_team="Fnatic", opponent="MKOI")
                game = MapGame(
                    series=series,
                    ordinal=1,
                    official_map="Ascent",
                    completed=True,
                    metadata_json={"meta_window_id": "window-a"},
                )
                round_ = Round(
                    map_game=game,
                    number=1,
                    setup_start_ms=0,
                    live_start_ms=1_000,
                    resolution_ms=20_000,
                )
                session.add_all((
                    StateInterval(
                        segment=segment,
                        round=round_,
                        start_ms=1_000,
                        end_ms=6_000,
                        broadcast_state="live_observer_feed",
                        game_state="official_round",
                    ),
                    StateInterval(
                        segment=segment,
                        round=round_,
                        start_ms=6_000,
                        end_ms=20_000,
                        broadcast_state="live_observer_feed",
                        game_state="official_round",
                    ),
                ))
                session.flush()
                game_id = game.id

            fact = DetectedFact(
                "fact-1",
                "a" * 64,
                5_000,
                ObservationKind.KILL,
                CombatEvent(
                    "Boaster",
                    "flyuh",
                    TeamRole.TARGET,
                    TeamRole.OPPONENT,
                    weapon="Vandal",
                ),
                DetectorVersion("killfeed-roi", "1.0"),
                0.98,
                "killfeed",
                evidence=("crop-sha256:" + "b" * 64,),
                end_ms=6_501,
                layout_id="layout-a",
                layout_version="1.0",
                rule_version="killfeed-row@1.0",
                region="killfeed",
            )
            extracted = ExtractedObservation(
                "obs-1",
                "a" * 64,
                str(game_id),
                1,
                "Ascent",
                "map-revision-a",
                ObservationKind.KILL,
                fact.value,
                5_000,
                6_501,
                ClipSpec("1", "a" * 64, 2_000, 9_000),
                ("fact-1",),
                ("killfeed-roi@1.0",),
                0.98,
                fact.evidence,
                (),
            )
            provenance = {
                "source_sha256": "a" * 64,
                "contract_version": "1.0",
                "contract_hash": "c" * 64,
                "layout_registry_hash": "d" * 64,
                "detector_hashes": {"killfeed": "e" * 64},
                "template_hashes": {},
                "model_hashes": {},
                "temporal_rule_versions": {"killfeed": "killfeed-row@1.0"},
            }
            result = VisionExtractionResult(
                (fact,),
                (extracted,),
                (
                    {
                        "timestamp_ms": 5_000,
                        "end_ms": 6_501,
                        "lane": "killfeed",
                        "coverage": "visible",
                    },
                    {
                        "timestamp_ms": 6_000,
                        "end_ms": 6_501,
                        "lane": "side_rail",
                        "coverage": "unreadable",
                        "reason": "reviewed ability assets unavailable",
                    },
                ),
                provenance,
            )
            service = LocalWorkflowService(store, artifacts)
            first = service.persist_vision_result(game_id, result)
            second = service.persist_vision_result(game_id, result)

            self.assertEqual(first, second)
            self.assertEqual(
                [row.kind for row in ReviewService(store).review_items(map_game_id=game_id)],
                ["vision_detection", "vision_observation"],
            )
            next_provenance = {
                **provenance,
                "model_hashes": {"killfeed": "f" * 64},
            }
            service.persist_vision_result(
                game_id, replace(result, provenance=next_provenance)
            )
            with store.session() as session:
                self.assertEqual(len(list(session.scalars(select(RawSample)))), 4)
                detections = list(session.scalars(select(Detection).order_by(Detection.id)))
                observations = list(
                    session.scalars(select(Observation).order_by(Observation.id))
                )
                detection = detections[-1]
                observation = observations[-1]
                self.assertEqual(len(detections), 2)
                self.assertEqual(len(observations), 2)
                self.assertEqual(detection.output_json["fact_id"], "fact-1")
                self.assertEqual(
                    observation.value_json["extracted_observation_id"], "obs-1"
                )
                self.assertEqual(
                    observation.value_json["vision_provenance"]["model_hashes"],
                    {"killfeed": "f" * 64},
                )
                self.assertFalse(observation.reviewed)
                runs = list(
                    session.scalars(
                        select(StageRun)
                        .where(StageRun.map_game_id == game_id)
                        .order_by(StageRun.id)
                    )
                )
            self.assertEqual(
                [(row.stage_key, row.status) for row in runs],
                [
                    ("vision_detections", "completed"),
                    ("vision_observations", "completed"),
                    ("vision_detections", "completed"),
                    ("vision_observations", "completed"),
                ],
            )
            for run in runs:
                self.assertEqual(run.input_json["source_sha256"], "a" * 64)
                self.assertEqual(run.input_json["contract_hash"], "c" * 64)
                self.assertEqual(run.input_json["layout_registry_hash"], "d" * 64)
                self.assertIn("detector_hashes", run.input_json)
                self.assertIn("template_hashes", run.input_json)
                self.assertIn("model_hashes", run.input_json)
                self.assertIn("temporal_rule_versions", run.input_json)
            active = ReviewService(store).review_items(map_game_id=game_id)
            # Nothing says which of the two extractions the report uses, so neither is offered for review.
            self.assertEqual([(row.kind, row.critical) for row in active], [("vision_extraction", True)])
            self.assertIn("rerun it", active[0].message)
            store.close()

    def test_the_review_list_leaves_out_frames_that_only_say_nothing_was_found(self):
        left_out = (
            _coverage_row(1_000, "killfeed", "visible", "reviewed killfeed ROI sampled"),
            _coverage_row(1_000, "objective", "unreadable", "reviewed objective region unavailable"),
            _coverage_row(2_000, "objective", "unreadable", "reviewed objective assets unavailable"),
            _coverage_row(1_000, "side_rail", "unreadable", "reviewed ability assets unavailable"),
        )
        listed = (
            _coverage_row(3_000, "killfeed", "unreadable", "killfeed ROI or OCR unreadable"),
            _coverage_row(4_000, "killfeed", "unreadable", "one or more localized killfeed rows could not be resolved"),
            _coverage_row(5_000, "killfeed", "unreadable", "roster OCR unavailable"),
            _coverage_row(6_000, "side_rail", "unknown_layout", "no unique reviewed layout match"),
            _coverage_row(7_000, "objective", "unreadable", "reviewed objective ROI sampled"),
            _coverage_row(8_000, "round_ownership", "visible", "review only", review_candidate=True),
            {"timestamp_ms": 9_000, "end_ms": 9_001, "lane": "killfeed"},
        )
        with _map_with_coverage((*left_out, *listed)) as (store, game_id):
            items = [item for item in ReviewService(store).review_items(map_game_id=game_id)
                     if item.code not in NOT_READ]
            self.assertEqual([(item.start_ms, item.code) for item in items],
                             [(item["timestamp_ms"], item["lane"]) for item in listed])
            with store.session() as session:
                saved = next(row.input_json["coverage"] for row in session.scalars(select(StageRun))
                             if "coverage" in row.input_json)
            self.assertEqual(len(saved), len(left_out) + len(listed))

    def test_each_lane_without_a_reader_is_named_once_and_holds_nothing_back(self):
        for region_reason in ("reviewed objective region unavailable", "reviewed objective assets unavailable"):
            rows = [row for start_ms in (1_000, 2_000, 3_000) for row in (
                _coverage_row(start_ms, "killfeed", "visible", "reviewed killfeed ROI sampled"),
                _coverage_row(start_ms, "objective", "unreadable", region_reason),
                _coverage_row(start_ms, "side_rail", "unreadable", "reviewed ability assets unavailable"),
            )]
            with self.subTest(region_reason), _map_with_coverage(rows) as (store, game_id):
                service = ReviewService(store)
                items = service.review_items(map_game_id=game_id)
                self.assertEqual([item.message for item in items], [
                    "Abilities were not read on this map, so the app can't say which were used.",
                    "The spike was not read on this map."])
                self.assertEqual([(item.start_ms, item.end_ms) for item in items], [(1_000, 3_001)] * 2)
                self.assertEqual(service.readiness(game_id).blocking_review_item_keys, ())
                for item in items:
                    self.assertFalse(item.critical)
                    self.assertTrue(item.not_correctable)
                    with self.assertRaisesRegex(ValueError, "does not match a supported fact"):
                        service.apply_correction(
                            correction_kind="map_revision", map_game_id=game_id, target_id=game_id,
                            replacement={"official_map": "Bind"}, reason="r", author="a", review_item_key=item.key)

    def test_a_lane_read_on_some_frames_is_not_said_to_be_unread_on_the_whole_map(self):
        rows = (
            _coverage_row(1_000, "side_rail", "visible", "reviewed side-rail ROI sampled"),
            _coverage_row(2_000, "side_rail", "unreadable", "reviewed ability assets unavailable"),
            _coverage_row(1_000, "objective", "unreadable", "reviewed objective region unavailable"),
            _coverage_row(2_000, "objective", "visible", "reviewed objective ROI sampled"),
        )
        with _map_with_coverage(rows) as (store, game_id):
            self.assertEqual([item.message for item in ReviewService(store).review_items(map_game_id=game_id)], [
                "Abilities were read on only part of this map, so some that were used may be missing.",
                "The spike was read on only part of this map, so plants and defuses may be missing."])

    def test_a_reviewed_map_is_not_said_to_lack_what_a_person_may_have_entered(self):
        rows = (_coverage_row(1_000, "side_rail", "unreadable", "reviewed ability assets unavailable"),)
        cases = (
            ("the app read it", {}, {"machine_read": True}, 1),
            ("reviewed file", {"reviewed_override_artifact_id": 1}, {"machine_read": True}, 0),
            ("reviewed round", {}, {}, 0),
        )
        for name, metadata, round_metadata, expected in cases:
            with self.subTest(name), _map_with_coverage(rows, metadata, round_metadata) as (store, game_id):
                self.assertEqual(len(ReviewService(store).review_items(map_game_id=game_id)), expected)

    def test_a_coverage_row_whose_reason_is_not_text_stays_listed(self):
        rows = tuple(_coverage_row(1_000 * number, "killfeed", "unreadable", reason)
                     for number, reason in enumerate((["x"], {"x": 1}, 7, None), 1))
        with _map_with_coverage(rows) as (store, game_id):
            items = ReviewService(store).review_items(map_game_id=game_id)
            self.assertEqual([item.message for item in items], ["The app could not read the killfeed here, so kills may be missing."] * len(rows))

    def test_review_crops_materialize_before_and_after_ability_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"review crop source")
            source_sha256 = file_sha256(source)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
            fact = DetectedFact(
                "ability-use-1",
                source_sha256,
                1_000,
                ObservationKind.ABILITY_USE,
                AbilityUse(
                    TeamRole.TARGET,
                    "Boaster",
                    "Sova",
                    "Recon Bolt",
                    "available:1",
                    "available:0",
                ),
                DetectorVersion("ability-transition", "1.0"),
                0.99,
                "side_rail_temporal",
                end_ms=2_000,
                layout_id="vct-emea-2025-stage2-mapfeed-1080p",
                layout_version="1.2",
                region="side_rail:0",
            )
            result = VisionExtractionResult(
                (fact,),
                (),
                (),
                {
                    "source_sha256": source_sha256,
                    "contract_version": "1.0",
                    "contract_hash": "c" * 64,
                    "layout_registry_hash": file_sha256(Path(__file__).resolve().parents[1] / "data/vision/layouts.json"),
                    "detector_hashes": {},
                    "template_hashes": {},
                    "model_hashes": {},
                    "temporal_rule_versions": {},
                },
            )

            def visit(_source, plan, visitor, **_kwargs):
                for index, timestamp_ms in enumerate(plan.timestamps_ms):
                    visitor(
                        Frame(
                            source_sha256,
                            timestamp_ms + 17,
                            index,
                            1920,
                            1080,
                            np.full((1080, 1920, 3), index, dtype=np.uint8),
                        )
                    )

            with patch("backend.workflow.visit_selective", side_effect=visit):
                materialized = service._materialize_vision_crops(result, source)

            evidence = materialized.facts[0].evidence
            self.assertEqual(
                [row.split(":", 1)[0] for row in evidence],
                ["before-crop-sha256", "after-crop-sha256"],
            )
            for row in evidence:
                path, media_type = service.evidence_artifact(row.rsplit(":", 1)[-1])
                self.assertTrue(path.is_file())
                self.assertEqual(media_type, "image/png")
            store.close()

    def test_round_review_frame_is_content_addressed_without_a_round_or_fact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"round review source")
            source_sha256 = file_sha256(source)
            store = WayfinderStore(root / "wayfinder.sqlite3")
            service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
            result = VisionExtractionResult(
                (),
                (),
                (
                    {
                        "timestamp_ms": 1_000,
                        "end_ms": 1_001,
                        "lane": "round_ownership",
                        "coverage": "visible",
                        "reason": "review only",
                        "layout_id": "reviewed-layout",
                        "layout_version": "1.0",
                        "review_candidate": True,
                    },
                ),
                {
                    "source_sha256": source_sha256,
                    "contract_version": "1.0",
                    "contract_hash": "c" * 64,
                    "layout_registry_hash": file_sha256(Path(__file__).resolve().parents[1] / "data/vision/layouts.json"),
                    "detector_hashes": {},
                    "template_hashes": {},
                    "model_hashes": {},
                    "temporal_rule_versions": {},
                },
            )

            def visit(_source, _plan, visitor, **_kwargs):
                raw = memoryview(bytearray(4 * 16)).cast("B", shape=(4, 16))
                visitor(
                    Frame(
                        source_sha256,
                        1_000,
                        0,
                        4,
                        4,
                        raw,
                        pixel_format="rgb24",
                    )
                )

            with patch("backend.workflow.visit_selective", side_effect=visit):
                materialized = service._materialize_vision_crops(result, source)
            digest = materialized.coverage[0]["frame_sha256"]
            self.assertEqual(service.evidence_artifact(digest)[1], "image/jpeg")

            with store.session() as session:
                source_row = Source(
                    kind="local_file", locator=str(source), content_sha256=source_sha256
                )
                segment = Segment(source=source_row, start_ms=0, end_ms=2_000)
                game = MapGame(
                    series=Series(segment=segment, target_team="Fnatic", opponent="MKOI"),
                    ordinal=1,
                    official_map="Ascent",
                )
                session.add(game)
                session.flush()
                game_id = game.id
            service.persist_vision_result(game_id, materialized)
            item = ReviewService(store).review_items(map_game_id=game_id)[0]
            self.assertEqual(item.kind, "vision_coverage")
            self.assertIsNone(item.correction_kind)
            self.assertEqual(
                item.source_evidence[0]["frame_url"],
                f"/api/workflow/evidence/{digest}",
            )
            with store.session() as session:
                self.assertEqual(len(list(session.scalars(select(Detection)))), 0)
                self.assertEqual(len(list(session.scalars(select(Observation)))), 0)
            store.close()


if __name__ == "__main__":
    unittest.main()
