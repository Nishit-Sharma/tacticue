"""A saved sample or observation names the stage input it came from. Rows saved by older versions hold a copy of it."""
import importlib
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import replace
from unittest import mock

from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.workflow import LocalWorkflowService
from tests.killfeed_video import analyzed
from wayfinder.domain import Detection, Observation, RawSample, StageRun
from wayfinder.extraction.vision import load_production_vision_adapters
from wayfinder.review import ReviewService

KILL_ROWS = ((4, 8), (17, 21))


def saved_rows(service):
    with service.store.session() as session:
        return (
            [dict(value) for value in session.scalars(select(RawSample.payload_json).order_by(RawSample.id))],
            [dict(value) for value in session.scalars(select(Observation.value_json).order_by(Observation.id))],
        )


def store_as_an_older_version_did(service):
    """Put the full stage input, coverage list included, back into every row."""

    with service.store.session() as session:
        run = session.scalar(select(StageRun).where(StageRun.stage_key == "vision_detections"))
        full = dict(run.input_json)
        for row in session.scalars(select(RawSample)):
            if "provenance" in row.payload_json:
                row.payload_json = {**row.payload_json, "provenance": full}
        for row in session.scalars(select(Observation)):
            if "vision_provenance" in row.value_json:
                row.value_json = {**row.value_json, "vision_provenance": full}


def vision_items(service, game_id):
    """What a reviewer sees, without the saved stage reference inside the original fact."""

    items = []
    for item in ReviewService(service.store, service.artifacts).review_items(map_game_id=game_id, include_resolved=True):
        facts = json.loads(json.dumps(item.competing_facts))
        for fact in facts:
            fact.get("original", {}).get("value_json", {}).pop("vision_provenance", None)
        items.append(replace(item, competing_facts=tuple(facts)))
    return items


class SavedVisionRowTests(unittest.TestCase):
    @contextmanager
    def saved(self, older):
        with self.subTest(older=older), analyzed(rows=KILL_ROWS) as (service, batch, dossier):
            self.assertEqual(batch["status"], "completed", batch)
            game_id = batch["map_games"][0]["id"]
            before = vision_items(service, game_id)
            self.assertLessEqual({"vision_detection", "vision_observation"}, {item.kind for item in before})
            if older:
                store_as_an_older_version_did(service)
            yield service, batch, dossier, game_id, before

    def rerun(self, service, batch):
        again = service.submit_batch(sources=[batch["sources"][0]["source"]], target_team="Fnatic",
                                     meta_window_id=batch["meta_window_id"])
        service.run_batch(again["id"])
        return service.batch(again["id"])

    def last_result(self, service, batch):
        persist, results = service._persist_vision_result_locked, []

        def record(game_id, result):
            results.append(result)
            return persist(game_id, result)

        with mock.patch.object(service, "_persist_vision_result_locked", side_effect=record):
            self.rerun(service, batch)
        result, = results
        return result

    def test_a_row_is_no_larger_when_the_map_has_more_coverage(self):
        with self.saved(older=False) as (service, batch, _dossier, game_id, _before):
            result = self.last_result(service, batch)
            coverage = tuple({"timestamp_ms": 2_300 + row, "end_ms": 2_301 + row, "lane": "minimap", "coverage": "visible"}
                             for row in range(2_000))
            service.persist_vision_result(game_id, replace(result, coverage=coverage))
            samples, observations = saved_rows(service)
        sizes = [len(json.dumps(value["provenance"])) for value in samples if "provenance" in value]
        sizes += [len(json.dumps(value["vision_provenance"])) for value in observations]
        self.assertGreater(len(sizes), 2_000)
        self.assertLess(max(sizes), 2_500)

    def test_review_items_and_report_are_the_same_for_rows_of_either_version(self):
        for older in (False, True):
            with self.saved(older) as (service, batch, dossier, game_id, before):
                self.assertEqual(vision_items(service, game_id), before)
                reader = LocalWorkflowService(service.store, service.artifacts)
                served = reader.dossier(target_team="Fnatic", meta_window_id=batch["meta_window_id"])
                self.assertEqual(served["round_explorer"], dossier["round_explorer"])

    def test_a_saved_run_that_names_a_model_still_opens(self):
        """Such a run stays readable in an app that no longer has the model, or any code for its kind."""

        def with_models(root):
            adapters = load_production_vision_adapters(root)
            return {**adapters, "model_hashes": {"ability_classifier": "e" * 64, "minimap_detector": "f" * 64}}

        with (
            mock.patch("tests.killfeed_video.load_production_vision_adapters", with_models),
            analyzed(rows=KILL_ROWS) as (service, batch, dossier),
            tempfile.TemporaryDirectory() as directory,
        ):
            with service.store.session() as session:
                saved = session.scalar(select(StageRun.input_json).where(StageRun.stage_key == "vision_detections"))
            self.assertEqual(set(saved["model_hashes"]), {"ability_classifier", "minimap_detector"})
            if "backend.main" not in sys.modules:
                with mock.patch.dict(os.environ, {"WAYFINDER_DB_PATH": f"{directory}/http.sqlite3",
                                                  "WAYFINDER_ARTIFACTS_PATH": f"{directory}/http-artifacts"}):
                    importlib.import_module("backend.main")
            main = sys.modules["backend.main"]
            app = LocalWorkflowService(service.store, service.artifacts)
            with (
                mock.patch.multiple(main, store=service.store, artifact_store=service.artifacts, workflow=app),
                TestClient(main.app, base_url="http://localhost") as client,
            ):
                def opened(path, **query):
                    answer = client.get(path, params=query)
                    self.assertEqual(answer.status_code, 200, answer.text)
                    return answer

                again = opened(f"/workflow/batches/{batch['id']}").json()
                self.assertEqual((again["status"], len(again["map_games"])), ("completed", 1))
                kinds = {row["kind"] for row in opened("/workflow/review").json()["items"]}
                self.assertIn("vision_observation", kinds)
                report = opened("/workflow/dossiers/Fnatic", meta_window_id=batch["meta_window_id"]).json()
                self.assertEqual(report["round_explorer"], json.loads(json.dumps(dossier["round_explorer"])))

    def test_saving_again_after_an_interrupted_stage_adds_no_rows(self):
        for older in (False, True):
            with self.saved(older) as (service, batch, _dossier, _game_id, _before):
                saved = saved_rows(service)
                with service.store.session() as session:
                    for run in session.scalars(select(StageRun).where(StageRun.stage_key.like("vision_%"))):
                        run.status, run.output_artifact_id = "failed", None
                self.assertEqual(self.rerun(service, batch)["status"], "completed")
                self.assertEqual(saved_rows(service), saved)

    def test_a_corrected_map_reruns_and_refuses_a_changed_extraction(self):
        for older in (False, True):
            with self.saved(older) as (service, batch, _dossier, game_id, before):
                item = next(row for row in before if row.kind == "vision_observation")
                correction = service.apply_correction(
                    correction_kind="observation", map_game_id=game_id, target_id=item.target_id,
                    replacement={"decision": "reject"}, reason="Reviewed", author="analyst", review_item_key=item.key,
                )
                resolved = {row.key: row.resolved_by_correction_id for row in vision_items(service, game_id)}
                self.assertEqual(resolved[item.key], correction["id"])
                self.assertEqual(self.rerun(service, batch)["status"], "completed")
                saved, persist = saved_rows(service), service.persist_vision_result

                def changed(map_game_id, result):
                    return persist(map_game_id, replace(result, coverage=result.coverage[:-1]))

                with mock.patch.object(service, "persist_vision_result", side_effect=changed):
                    refused = self.rerun(service, batch)
                self.assertIn("its report keeps the analysis they were made on", refused["sources"][0]["error"])
                self.assertEqual(saved_rows(service), saved)

    def test_the_review_items_change_only_when_a_new_extraction_is_published(self):
        for older in (False, True):
            with self.saved(older) as (service, batch, _dossier, game_id, before):
                def shown():
                    return {row.target_id for row in vision_items(service, game_id) if row.kind == "vision_detection"}

                first, persist, saved = shown(), service.persist_vision_result, []

                def changed(map_game_id, result):
                    saved.append(persist(map_game_id, replace(
                        result, provenance={**result.provenance, "model_hashes": {"killfeed": "f" * 64}})))
                    self.assertEqual(shown(), first)
                    return saved[-1]

                with mock.patch.object(service, "persist_vision_result", side_effect=changed):
                    self.assertEqual(self.rerun(service, batch)["status"], "completed")
                with service.store.session() as session:
                    newest = set(session.scalars(
                        select(Detection.id).order_by(Detection.id.desc()).limit(saved[-1]["fact_count"])))
                self.assertEqual(shown(), newest)
                self.assertTrue(newest.isdisjoint(first))
                self.assertEqual(len(vision_items(service, game_id)), len(before))


if __name__ == "__main__":
    unittest.main()
