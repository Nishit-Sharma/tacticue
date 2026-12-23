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

from backend.workflow import LocalWorkflowService, _empty_stretches
from tests.killfeed_video import analyzed
from wayfinder import reader_version
from wayfinder.domain import Detection, Observation, RawSample, Round, StageRun, StateInterval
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


@contextmanager
def browser(service, directory):
    """The app over this service, as a page asks it."""

    if "backend.main" not in sys.modules:
        with mock.patch.dict(os.environ, {"WAYFINDER_DB_PATH": f"{directory}/http.sqlite3",
                                          "WAYFINDER_ARTIFACTS_PATH": f"{directory}/http-artifacts"}):
            importlib.import_module("backend.main")
    main, app = sys.modules["backend.main"], LocalWorkflowService(service.store, service.artifacts)
    with (
        mock.patch.multiple(main, store=service.store, artifact_store=service.artifacts, workflow=app),
        TestClient(main.app, base_url="http://localhost") as client,
    ):
        yield client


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
            coverage = tuple({"timestamp_ms": 2_300 + row, "end_ms": 2_301 + row, "lane": "minimap",
                              "coverage": ("visible", "unreadable")[row % 2]} for row in range(2_000))
            service.persist_vision_result(game_id, replace(result, coverage=coverage))
            samples, observations = saved_rows(service)
        sizes = [len(json.dumps(value["provenance"])) for value in samples if "provenance" in value]
        sizes += [len(json.dumps(value["vision_provenance"])) for value in observations]
        self.assertGreater(len(sizes), 2_000)
        self.assertLess(max(sizes), 2_500)

    def test_a_stretch_ends_with_its_round_and_with_its_layout(self):
        intervals = [StateInterval(id=number, start_ms=start, end_ms=start + 1_000, round_id=number,
                                   broadcast_state="live_observer_feed") for number, start in ((1, 0), (2, 1_000))]
        coverage = [{"timestamp_ms": time, "end_ms": time + 1, "lane": "killfeed", "coverage": "visible", "reason": "sampled",
                     "layout_id": "second" if time >= 1_500 else "first"} for time in range(0, 2_000, 100)]
        found = [(owner.id, row["timestamp_ms"], row["end_ms"], row["layout_id"])
                 for owner, row in _empty_stretches(coverage, set(), intervals)]
        self.assertEqual(found, [(1, 0, 901, "first"), (2, 1_000, 1_401, "first"), (2, 1_500, 1_901, "second")])

    def test_neighbouring_samples_where_nothing_was_found_are_one_row(self):
        step = 500
        times = [*range(2_500, 11_500, step), *range(15_500, 23_500, step)]
        coverage = tuple({"timestamp_ms": time, "end_ms": time + 1, "lane": "minimap", "layout_id": "generated-720p",
                          "coverage": "unreadable" if time == 6_500 else "visible"} for time in times)

        def spans(service):
            rows = [row for row in saved_rows(service)[0] if row.get("lane") == "minimap"]
            self.assertTrue(all(row["layout_id"] == "generated-720p" for row in rows))
            return sorted((row["timestamp_ms"], row["end_ms"], row["coverage"]) for row in rows)

        # One stretch for each part of a Round, and none over a sample that says something else.
        expected = [(2_500, 6_001, "visible"), (6_500, 6_501, "unreadable"), (7_000, 11_001, "visible"),
                    (15_500, 23_001, "visible")]
        with self.saved(older=False) as (service, batch, _dossier, game_id, _before):
            result = replace(self.last_result(service, batch), coverage=coverage)
            service.persist_vision_result(game_id, result)
            self.assertEqual(spans(service), expected)
            with service.store.session() as session:
                run = list(session.scalars(select(StageRun).where(StageRun.stage_key == "vision_detections")))[-1]
                self.assertEqual(len(run.input_json["coverage"]), len(coverage), "the stage still names every sample")
                # An app that stopped right after it saved the rows saves them again only if they are missing.
                run.status = "failed"
            service.persist_vision_result(game_id, result)
            self.assertEqual(spans(service), expected)
            # An older version saved a row for each sample.
            with service.store.session() as session:
                kept = {}
                for row in list(session.scalars(select(RawSample))):
                    if row.payload_json.get("lane") == "minimap":
                        kept.setdefault(row.payload_json["coverage"], (row.state_interval_id, dict(row.payload_json)))
                        session.delete(row)
                for sample in coverage:
                    interval, payload = kept[sample["coverage"]]
                    session.add(RawSample(state_interval_id=interval, timestamp_ms=sample["timestamp_ms"],
                                          payload_json={**payload, **sample}))
            before, items = saved_rows(service), vision_items(service, game_id)
            with service.store.session() as session:
                list(session.scalars(select(StageRun).where(StageRun.stage_key == "vision_detections")))[-1].status = "failed"
            service.persist_vision_result(game_id, result)
            self.assertEqual((saved_rows(service), vision_items(service, game_id)), (before, items))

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
            with browser(service, directory) as client:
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

    def test_a_correction_with_a_value_of_the_wrong_kind_is_refused_and_saves_nothing(self):
        with self.saved(older=False) as (service, _batch, _dossier, game_id, _before), tempfile.TemporaryDirectory() as directory:
            with service.store.session() as session:
                round_id = session.scalar(select(Round.id).where(Round.map_game_id == game_id).order_by(Round.number))
                facts = {"observation": session.scalar(select(Observation.id)), "detection": session.scalar(select(Detection.id))}
            with browser(service, directory) as client:
                for kind, target_id, replacement in (
                        ("side", round_id, {"side": []}), ("round_observations", round_id, {"observations": 1}),
                        ("round_observations", round_id, {"observations": [{"evidence_ids": 3}]}),
                        ("observation", facts["observation"], {"decision": {}}),
                        ("observation", facts["observation"], {"decision": "edit", "value_json": {"kind": []}}),
                        ("detection", facts["detection"], {"decision": "edit", "output_json": {"label": {}}})):
                    with self.subTest(kind=kind, replacement=replacement):
                        answer = client.post("/workflow/review/corrections", json={
                            "correction_kind": kind, "map_game_id": game_id, "target_id": target_id, "replacement": replacement,
                            "reason": "Seen", "author": "analyst"})
                        self.assertEqual(answer.status_code, 400, answer.text)
            self.assertEqual(service.store.corrections_for_map_game(game_id), [])

    def test_a_round_correction_from_a_page_with_a_replaced_result_is_refused(self):
        with self.saved(older=False) as (service, batch, _dossier, game_id, _before), tempfile.TemporaryDirectory() as directory:
            with service.store.session() as session:
                round_id = session.scalar(select(Round.id).where(Round.map_game_id == game_id).order_by(Round.number))
            persist = service.persist_vision_result
            changed = lambda map_game_id, result: persist(map_game_id, replace(result, coverage=result.coverage[:-1]))
            with browser(service, directory) as client:
                shown = lambda: client.get("/workflow/review").json()["items"][0]
                correction = lambda **page: client.post("/workflow/review/corrections", json={
                    "correction_kind": "side", "map_game_id": game_id, "target_id": round_id,
                    "replacement": {"side": "defense"}, "reason": "Seen in the recording", "author": "analyst", **page})
                opened = shown()
                self.assertEqual(self.rerun(service, batch)["status"], "completed")
                self.assertEqual(shown()["shown_result"], opened["shown_result"], "the same readings are the same result")
                with mock.patch.object(service, "persist_vision_result", side_effect=changed):
                    self.assertEqual(self.rerun(service, batch)["status"], "completed")
                for page, said in (
                    ({"shown_result": opened["shown_result"]},
                     "This map was analyzed again after you opened this page, so your correction was not saved. "
                     "Copy what you wrote, reload the page and check the new result."),
                    # A page from before the app sent a name for what it shows. Nothing says whether the map changed since.
                    ({"review_item_key": opened["key"]},
                     "This page was opened before the app was updated, so your correction was not saved. "
                     "Copy what you wrote and reload the page."),
                ):
                    answer = correction(**page)
                    self.assertEqual((answer.status_code, answer.json()["detail"]), (400, said))
                self.assertEqual(service.store.corrections_for_map_game(game_id), [])
                self.assertEqual(correction(shown_result=shown()["shown_result"]).status_code, 200)

    def test_a_reviewed_map_with_a_corrected_kill_keeps_it_when_the_reader_is_newer(self):
        with self.saved(older=False) as (service, batch, _dossier, game_id, before):
            for item in before:
                if item.kind == "vision_observation":
                    service.apply_correction(
                        correction_kind="observation", map_game_id=game_id, target_id=item.target_id,
                        replacement={"decision": "accept"}, reason="Reviewed", author="analyst", review_item_key=item.key)
            report = lambda: service.dossier(target_team="Fnatic", meta_window_id=batch["meta_window_id"])
            first, saved, items = report(), saved_rows(service), vision_items(service, game_id)
            with (mock.patch.object(reader_version, "READER_VERSION", 2),
                  mock.patch.object(service, "persist_vision_result", side_effect=AssertionError("the map was read again"))):
                for _run in range(2):
                    again = self.rerun(service, batch)
                    self.assertEqual((again["status"], again["sources"][0]["error"]), ("completed", None))
                    second = report()
                    self.assertEqual(second["round_explorer"], first["round_explorer"])
                    self.assertEqual((saved_rows(service), vision_items(service, game_id)), (saved, items))
                    said, = set(second["unknowns"]) - set(first["unknowns"])
                    self.assertEqual(said, "Ascent: a person corrected this map, so it keeps the readings that the corrections "
                                           "were made on. A newer version of the reader exists.")
                    self.assertLessEqual(set(first["unknowns"]), set(second["unknowns"]))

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
