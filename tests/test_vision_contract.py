import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from wayfinder.extraction import (
    AbilityState,
    AbilityUse,
    AnnotationRow,
    BroadcastInterval,
    BroadcastState,
    CombatEvent,
    ContractError,
    CoverageState,
    DetectedFact,
    DetectorVersion,
    Frame,
    IdentityBinding,
    ObjectiveEvent,
    ObjectiveState,
    ObservationContext,
    ObservationKind,
    TeamRole,
    crop_region,
    extract_observations,
    identify_layout,
    load_annotations,
    load_layout_registry,
    validate_split_groups,
    write_annotations,
)
from wayfinder.rounds import SpikeState
from tests.test_observations import _game_state


ROOT = Path(__file__).parents[1]
LAYOUTS = ROOT / "data" / "vision" / "layouts.json"


class VisionFactContractTests(unittest.TestCase):
    def test_fact_keeps_positional_api_and_supports_bounded_intervals(self):
        detector = DetectorVersion("rail-template", "1")
        old_style = DetectedFact(
            "state-1",
            "source",
            1_000,
            ObservationKind.ABILITY_STATE,
            AbilityState(TeamRole.TARGET, "Boaster", "Omen", "Dark Cover", charges=2),
            detector,
            0.99,
            "side_rail",
        )
        interval = DetectedFact(
            "use-1",
            "source",
            3_000,
            ObservationKind.ABILITY_USE,
            AbilityUse(
                TeamRole.TARGET,
                "Boaster",
                "Omen",
                "Dark Cover",
                before_state="2",
                after_state="1",
            ),
            detector,
            0.98,
            "side_rail",
            end_ms=3_500,
            coverage=CoverageState.VISIBLE,
            layout_id="vct-emea-2025-stage2-mapfeed-1080p",
            layout_version="1.0",
            rule_version="ability-transitions@1.0",
            identity=IdentityBinding(
                TeamRole.TARGET, "fnatic-stage2", 2, "Boaster", "Omen"
            ),
        )

        self.assertEqual(old_style.end_ms, None)
        self.assertEqual(interval.end_ms, 3_500)
        self.assertIsNone(interval.value.target)
        self.assertIsNone(interval.value.location)

        observations = extract_observations(
            (
                interval,
                replace(
                    interval,
                    detection_id="unreadable",
                    coverage=CoverageState.UNREADABLE,
                ),
                replace(
                    interval,
                    detection_id="crosses-replay",
                    timestamp_ms=11_000,
                    end_ms=16_001,
                ),
            ),
            context=ObservationContext(
                "source", "a" * 64, "map-game", "Ascent", "ascent-r1", "FNC", "MKOI"
            ),
            game_state=_game_state(),
        )
        self.assertEqual(len(observations), 1)
        observation = observations[0]
        self.assertEqual((observation.start_ms, observation.end_ms), (3_000, 3_500))

        with self.assertRaisesRegex(ContractError, "selected source"):
            extract_observations(
                (
                    replace(
                        interval,
                        source_id="other-source",
                        coverage=CoverageState.UNREADABLE,
                    ),
                ),
                context=ObservationContext(
                    "source", "a" * 64, "map-game", "Ascent", "ascent-r1", "FNC", "MKOI"
                ),
                game_state=_game_state(),
            )

        state = _game_state()
        replay_gap = replace(
            state,
            broadcast_intervals=(
                BroadcastInterval(0, 2_000, BroadcastState.PRE_MAP, 1.0),
                BroadcastInterval(2_000, 4_000, BroadcastState.LIVE_OBSERVER_FEED, 1.0),
                BroadcastInterval(4_000, 5_000, BroadcastState.REPLAY, 1.0),
                BroadcastInterval(5_000, 12_000, BroadcastState.LIVE_OBSERVER_FEED, 1.0),
                *state.broadcast_intervals[2:],
            ),
        )
        self.assertEqual(
            extract_observations(
                (replace(interval, end_ms=6_000),),
                context=ObservationContext(
                    "source", "a" * 64, "map-game", "Ascent", "ascent-r1", "FNC", "MKOI"
                ),
                game_state=replay_gap,
            ),
            (),
        )

        with self.assertRaisesRegex(ContractError, "end"):
            DetectedFact(
                "bad",
                "source",
                3_000,
                ObservationKind.ABILITY_USE,
                interval.value,
                detector,
                1.0,
                "side_rail",
                end_ms=2_999,
            )

    def test_combat_and_objective_fields_are_explicit_and_immutable(self):
        combat = CombatEvent(
            "kaajak",
            "natanK",
            TeamRole.OPPONENT,
            TeamRole.TARGET,
            "Vandal",
            ("crashies",),
            killer_agent="Jett",
            victim_agent="Sova",
            headshot=True,
            wallbang=False,
            environmental=False,
            first_seen_ms=10_000,
            last_visible_ms=10_600,
        )
        objective = ObjectiveState(
            SpikeState.PLANTED,
            TeamRole.OPPONENT,
            "Boaster",
            None,
            event=ObjectiveEvent.PLANT,
            terminal=False,
        )

        self.assertTrue(combat.headshot)
        self.assertEqual(objective.event, ObjectiveEvent.PLANT)
        with self.assertRaisesRegex((AttributeError, TypeError), ""):
            combat.killer = "other"


class VisionLayoutContractTests(unittest.TestCase):
    def test_reviewed_layout_matches_bound_source_and_crops_inside_frame(self):
        registry = load_layout_registry(LAYOUTS)
        pixels = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame = Frame(
            "f94e75da851303216d40be486882984742dd29ee05501836cd4ca7b46e900f64",
            60_000,
            1_800,
            1920,
            1080,
            pixels,
        )

        match = identify_layout(
            frame, registry=registry, coverage=CoverageState.VISIBLE
        )
        self.assertEqual(match.coverage, CoverageState.VISIBLE)
        self.assertIsNotNone(match.layout)
        crop = crop_region(frame, match.layout, "side_rail", slot=9)
        x, y, width, height = crop.source_xywh
        self.assertGreater(width, 0)
        self.assertGreater(height, 0)
        self.assertGreaterEqual(x, 0)
        self.assertGreaterEqual(y, 0)
        self.assertLessEqual(x + width, frame.width)
        self.assertLessEqual(y + height, frame.height)
        self.assertEqual(crop.pixels.shape[:2], (height, width))

    def test_unknown_source_and_non_live_state_fail_closed(self):
        registry = load_layout_registry(LAYOUTS)
        frame = Frame("unknown", 0, 0, 1920, 1080, np.zeros((1080, 1920, 3)))

        unknown = identify_layout(frame, registry=registry)
        replay = identify_layout(
            frame,
            registry=registry,
            package_id="vct-emea-2025-stage2",
            coverage=CoverageState.REPLAY,
        )

        self.assertIsNone(unknown.layout)
        self.assertEqual(unknown.coverage, CoverageState.UNKNOWN_LAYOUT)
        self.assertIsNone(replay.layout)
        self.assertEqual(replay.coverage, CoverageState.REPLAY)

        reviewed_source_without_broadcast_state = replace(
            frame,
            source_id="f94e75da851303216d40be486882984742dd29ee05501836cd4ca7b46e900f64",
        )
        self.assertEqual(
            identify_layout(reviewed_source_without_broadcast_state, registry=registry).coverage,
            CoverageState.UNKNOWN_LAYOUT,
        )

    def test_layout_registry_rejects_bad_version_and_coordinates(self):
        payload = json.loads(LAYOUTS.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "layouts.json"
            payload["schema_version"] = "99"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "layout registry"):
                load_layout_registry(path)

            payload["schema_version"] = "1.0"
            payload["layouts"][0]["regions"]["killfeed"] = [0.9, 0.0, 0.2, 0.2]
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "normalized ROI"):
                load_layout_registry(path)

    def test_crop_requires_reviewed_geometry_and_matching_pixels(self):
        layout = load_layout_registry(LAYOUTS).layouts[0]
        with self.assertRaisesRegex(ContractError, "reviewed layout"):
            crop_region(
                Frame("source", 0, 0, 1280, 720, np.zeros((720, 1280, 3))),
                layout,
                "killfeed",
            )
        with self.assertRaisesRegex(ContractError, "frame metadata"):
            crop_region(
                Frame("source", 0, 0, 1920, 1080, np.zeros((2160, 3840, 3))),
                layout,
                "killfeed",
            )


class VisionAnnotationContractTests(unittest.TestCase):
    def _row(self, **changes):
        values = {
            "source_sha256": "a" * 64,
            "broadcast_id": "broadcast-a",
            "series_id": "series-a",
            "package_id": "package-a",
            "split": "train",
            "layout_id": "layout-a",
            "layout_version": "1.0",
            "region": "side_rail",
            "slot": 0,
            "timestamp_ms": 1_000,
            "crop_sha256": "b" * 64,
            "raw_label": "available:2",
            "coverage": CoverageState.VISIBLE,
            "player": "Boaster",
            "team_role": TeamRole.TARGET,
            "agent": "Omen",
            "ability": "Dark Cover",
            "review_status": "unreviewed",
            "derivation_version": "seed@1",
        }
        values.update(changes)
        return AnnotationRow(**values)

    def test_jsonl_round_trip_is_deterministic_and_strict(self):
        rows = (self._row(), self._row(timestamp_ms=2_000, crop_sha256="c" * 64))
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.jsonl"
            second = Path(directory) / "second.jsonl"
            write_annotations(first, rows)
            loaded = load_annotations(first)
            write_annotations(second, loaded)

            self.assertEqual(loaded, rows)
            self.assertEqual(first.read_bytes(), second.read_bytes())

            payload = json.loads(first.read_text(encoding="utf-8").splitlines()[0])
            payload["schema_version"] = "99"
            first.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "annotation schema"):
                load_annotations(first)

            payload.pop("schema_version")
            first.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "schema_version"):
                load_annotations(first)

        with self.assertRaisesRegex(ContractError, "SHA-256"):
            self._row(source_sha256="A" * 64)

    def test_reviewed_rows_require_reviewer_and_split_groups_cannot_leak(self):
        with self.assertRaisesRegex(ContractError, "reviewer"):
            self._row(review_status="reviewed")

        for changes in (
            {"split": "test", "timestamp_ms": 2_000, "crop_sha256": "c" * 64},
            {
                "broadcast_id": "broadcast-b",
                "split": "test",
                "timestamp_ms": 2_000,
                "crop_sha256": "c" * 64,
            },
            {
                "broadcast_id": "broadcast-b",
                "series_id": "series-b",
                "split": "test",
                "timestamp_ms": 2_000,
                "crop_sha256": "c" * 64,
            },
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(
                ContractError, "split leakage"
            ):
                validate_split_groups((self._row(), self._row(**changes)))


if __name__ == "__main__":
    unittest.main()
