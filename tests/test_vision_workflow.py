import tempfile
import unittest
from pathlib import Path

from sqlalchemy import select

from backend.workflow import LocalWorkflowService, VisionExtractionResult
from tests.test_observations import _game_state
from wayfinder.artifacts import ArtifactStore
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
from wayfinder.extraction.contract import Frame
from wayfinder.extraction.layouts import load_layout_registry
from wayfinder.extraction.observations import (
    CombatEvent,
    DetectedFact,
    DetectorVersion,
    ExtractedObservation,
    ObservationKind,
    TeamRole,
    ObservationContext,
)
from wayfinder.extraction.vision import extract_visual_facts
from wayfinder.store import WayfinderStore


class VisionWorkflowTests(unittest.TestCase):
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
                session.add(
                    StateInterval(
                        segment=segment,
                        round=round_,
                        start_ms=1_000,
                        end_ms=20_000,
                        broadcast_state="live_observer_feed",
                        game_state="official_round",
                    )
                )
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
                end_ms=5_501,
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
                5_501,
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
                ({"timestamp_ms": 5_000, "end_ms": 5_501, "lane": "killfeed", "coverage": "visible"},),
                provenance,
            )
            service = LocalWorkflowService(store, artifacts)
            first = service.persist_vision_result(game_id, result)
            second = service.persist_vision_result(game_id, result)

            self.assertEqual(first, second)
            with store.session() as session:
                self.assertEqual(len(list(session.scalars(select(RawSample)))), 1)
                detection = session.scalar(select(Detection))
                observation = session.scalar(select(Observation))
                self.assertEqual(detection.output_json["fact_id"], "fact-1")
                self.assertEqual(
                    observation.value_json["extracted_observation_id"], "obs-1"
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
                [("vision_detections", "completed"), ("vision_observations", "completed")],
            )
            for run in runs:
                self.assertEqual(run.input_json["source_sha256"], "a" * 64)
                self.assertEqual(run.input_json["contract_hash"], "c" * 64)
                self.assertEqual(run.input_json["layout_registry_hash"], "d" * 64)
                self.assertIn("detector_hashes", run.input_json)
                self.assertIn("template_hashes", run.input_json)
                self.assertIn("model_hashes", run.input_json)
                self.assertIn("temporal_rule_versions", run.input_json)
            store.close()


if __name__ == "__main__":
    unittest.main()
