import hashlib
import importlib
import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.workflow import LocalWorkflowService
from tests.scoreboard_video import app
from tests.test_end_to_end import _reviewed_manifest, _video
from tests.test_machine_read_report import SERIES, add_reviewed_recording
from tests.test_official_workflow import setup as official_app
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import MapGame, Segment, Series, SourcePublication, StageRun
from wayfinder.store import WayfinderStore


SAME = ("status", "target_team", "target_team_name", "meta_window_id", "meta_window_name")


class RecentBatchesTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        if "backend.main" not in sys.modules:
            with mock.patch.dict(os.environ, {"WAYFINDER_DB_PATH": str(self.root / "http.sqlite3"),
                                              "WAYFINDER_ARTIFACTS_PATH": str(self.root / "http-artifacts")}):
                importlib.import_module("backend.main")
        self.main = sys.modules["backend.main"]
        self.open()
        self.addCleanup(lambda: self.store.close())
        self.window = self.service.meta_windows()[0]["id"]

    def open(self):
        self.store = WayfinderStore(self.root / "db.sqlite3")
        self.service = LocalWorkflowService(self.store, ArtifactStore(self.root / "artifacts"))

    def answer(self, **asked):
        """What the route says without starting the app, so that no saved batch is run again."""
        with mock.patch.object(self.main, "workflow", self.service):
            return TestClient(self.main.app, base_url="http://localhost").get("/workflow/batches", params=asked)

    def listed(self, **asked):
        answer = self.answer(**asked)
        self.assertEqual(answer.status_code, 200, answer.text)
        for row in answer.json()["items"]:
            if row["readable"]:
                page = self.service.batch(row["id"], include_results=False)
                self.assertEqual({key: row[key] for key in SAME},
                                 {key: page[key] for key in SAME})
        return answer.json()

    def submit(self, *sources, team="Fnatic"):
        return self.service.submit_batch(sources=sources or ("one.mp4",), target_team=team, meta_window_id=self.window)["id"]

    def runs(self, batch):
        return {row.stage_key: row for row in self.store.stage_runs_for_job(f"batch:{batch}")}

    def put(self, status, batch, *stages):
        with self.store.session() as session:
            for stage in stages:
                session.get(StageRun, self.runs(batch)[stage].id).status = status

    def recording(self, batch, index=0, *, status="complete"):
        """Save one map found in a recording of the batch, and the result that publishes it. Return the map's id."""
        name = f"{batch}:{index}"
        source, _ = self.store.get_or_create_source(
            kind="local_file", locator=name, content_sha256=hashlib.sha256(name.encode()).hexdigest())
        with self.store.session() as session:
            game = MapGame(ordinal=1, official_map="Ascent", metadata_json={"meta_window_id": self.window}, series=Series(
                target_team="Fnatic", opponent="KOI", segment=Segment(source_id=source.id, start_ms=0, end_ms=1_000)))
            session.add(game)
            session.flush()
            game_id = game.id
        result = self.store.register_artifact(self.service.artifacts.put_bytes(json.dumps({
            "source_id": source.id, "meta_window_id": self.window,
            "analysis": {"companion_revision_artifact_id": 1, "baselines": {str(game_id): {}}}}).encode(), "application/json"))
        with self.store.session() as session:
            session.get(StageRun, self.runs(batch)[f"source:{index}"].id).output_artifact_id = result.id
            session.add(SourcePublication(source_id=source.id, target_team="fnatic", meta_window_id=self.window, status=status,
                                          result_artifact_id=result.id, artifact_root=str(self.service.artifacts.root)))
        return game_id

    def report(self, name, *, game=None, **inputs):
        inputs = {"target_team": "Fnatic", "meta_window_id": self.window, **inputs}
        maps = inputs.get("map_game_ids", [game] if game else [])
        lists = lambda *names: {key: [] for key in names}
        payload = {
            **inputs, "veto_forecast": None, **lists("veto_trends", "unknowns"),
            "emergency_brief": lists("strengths", "weaknesses", "tells", "ranked_counterplay", "unknowns"),
            "pattern_library": lists("claims", "unknowns"), "round_explorer": lists("rounds", "unknowns"),
            "map_playbooks": [{
                "official_map": "Ascent", "round_count": 0, "map_games": [str(row) for row in maps],
                "combat_summary": lists("teams", "players", "ordinary_kills", "spike_detonation_deaths"),
                **lists("setups", "mid_round_pivots", "utility_usage", "site_pressure", "reactions", "claims",
                        "ranked_counterplay", "unknowns")}] if maps else []}
        self.service.runner.run_stage(
            job_key=name, stage_key="dossier", idempotency_key=name, map_game_id=game, input_json=inputs,
            operation=lambda: self.service.artifacts.put_bytes(json.dumps(payload).encode(), "application/json"))

    def linked(self):
        return {row["id"]: row["has_dossier"] for row in self.listed()["items"] if row["readable"]}

    def test_none(self):
        self.assertEqual(self.listed(), {"items": [], "total": 0})

    def test_newest_first_with_the_older_ones_in_reach(self):
        batches = [self.submit(f"{number}.mp4") for number in range(4)]
        first = self.listed(limit=2)
        self.assertEqual(([row["id"] for row in first["items"]], first["total"]), (batches[:1:-1], 4))
        self.assertEqual([row["id"] for row in self.listed(limit=100)["items"]], batches[::-1])
        self.assertLess(abs(first["items"][0]["started_at_ms"] - time.time() * 1000), 60_000)
        for refused in (0, -1, 10_001, "all"):
            self.assertEqual(self.answer(limit=refused).status_code, 422)

    def test_a_batch_is_followed_from_waiting_to_done_also_over_a_restart(self):
        batch = self.submit("one.mp4", "two.mp4")

        def state():
            row = self.listed()["items"][0]
            return row["status"], row["recordings"]["done"], row["recordings"]["failed"], row["recordings"]["total"]

        self.assertEqual(state(), ("pending", 0, 0, 2))
        self.put("running", batch, "batch", "source:0")
        self.assertEqual(state(), ("processing", 0, 0, 2))
        self.put("completed", batch, "source:0")
        self.put("running", batch, "source:1")
        self.assertEqual(state(), ("processing", 1, 0, 2))
        self.store.close()
        self.open()
        self.assertEqual(state(), ("processing", 1, 0, 2))
        # The app does this for every unfinished batch when it starts.
        self.assertEqual(self.service.recoverable_batch_ids(), [batch])
        self.service.prepare_batch_recovery(batch)
        self.assertEqual(state(), ("pending", 1, 0, 2))
        self.put("failed", batch, "source:1")
        self.assertEqual(state(), ("processing", 1, 1, 2), "the report is still to be made")
        self.put("running", batch, "batch")
        self.assertEqual(state(), ("processing", 1, 1, 2))
        self.put("failed", batch, "batch")
        self.assertEqual(state(), ("failed", 1, 1, 2), "the report can fail after the last recording")
        self.put("completed", batch, "batch")
        self.assertEqual(state(), ("partial", 1, 1, 2))

    def test_a_failed_batch_says_so_and_hides_no_other(self):
        failed, other = self.submit(str(self.root / "missing.mp4")), self.submit()
        self.service.run_batch(failed)
        self.put("completed", other, "source:0", "batch")
        rows = self.listed()["items"]
        self.assertEqual([(row["id"], row["status"]) for row in rows],
                         [(other, "completed"), (failed, "partial")])
        self.assertEqual(rows[1]["recordings"], {"total": 1, "done": 0, "failed": 1})
        self.put("failed", other, "batch")
        self.assertEqual(self.listed()["items"][0]["status"], "failed")

    def test_a_damaged_row_hides_no_other_batch(self):
        inputs = ("{not json", "[]", "null", "", "5", b"{\xff}", "[" * 100_000)
        damaged, recording, search, state, name, whole = (
            [self.submit() for _ in inputs], self.submit("a.mp4", "b.mp4"), *(self.submit() for _ in range(4)))
        game = self.recording(whole)
        self.put("completed", whole, "source:0", "batch")
        self.store.get_or_create_stage_run(job_key=f"batch:{search}", stage_key="official_match:0", idempotency_key="search")
        with sqlite3.connect(self.root / "db.sqlite3") as database:
            change = "UPDATE stage_runs SET input_json = CAST(? AS TEXT) WHERE stage_key = ? AND job_key = ?"
            for batch, saved in zip(damaged, inputs):
                database.execute(change, (saved, "batch", f"batch:{batch}"))
            database.execute(change, (b"{\xff}", "source:1", f"batch:{recording}"))
            database.execute(change, ("[]", "official_match:0", f"batch:{search}"))
            database.execute("UPDATE stage_runs SET status = CAST(? AS TEXT) WHERE stage_key = 'batch' AND job_key = ?",
                             (b"done\xff", f"batch:{state}"))
            database.execute(change, (json.dumps({"target_team": "\ud83d", "meta_window_id": self.window}), "batch", f"batch:{name}"))
            database.execute("INSERT INTO stage_runs (job_key, stage_key, idempotency_key, status, input_json, stale, created_at_ms,"
                             " updated_at_ms) VALUES (CAST(? AS TEXT), 'batch', 'bad-key', 'pending', '{}', 0, 1, 1)", (b"batch:\xff",))
            database.execute("INSERT INTO stage_runs (job_key, stage_key, idempotency_key, status, input_json, stale, created_at_ms,"
                             " updated_at_ms) VALUES ('batch:no-id', 'batch', 'no-id', 'pending', '{}', 0, 'no time', 1)")
        self.report("whole", map_game_ids=[game])
        self.assertTrue(self.linked()[whole])
        for number, saved in enumerate((*inputs, '{"target_team": [], "map_game_ids": 5}', '{"map_game_ids": [[], null, "1"]}')):
            self.report(f"damaged {number}")
            with sqlite3.connect(self.root / "db.sqlite3") as database:
                # A bare number stays a number here, as SQLite keeps one that was saved as such.
                database.execute("UPDATE stage_runs SET input_json = ?, updated_at_ms = 'no time' WHERE job_key = ?",
                                 (5 if saved == "5" else saved.decode("latin-1") if isinstance(saved, bytes) else saved, f"damaged {number}"))
                if isinstance(saved, bytes):
                    database.execute(change, (saved, "dossier", f"damaged {number}"))
        rows = self.listed()["items"]
        self.assertEqual([(row["id"], row["readable"]) for row in rows],
                         [("no-id", False), ("\ufffd", False), (whole, True), (name, False), (state, False), (search, False), (recording, False), *((batch, False) for batch in damaged[::-1])])
        self.assertIsNone(rows[0]["started_at_ms"])
        # One damaged report row keeps every dossier from opening.
        self.assertFalse(rows[2]["has_dossier"])
        with self.assertRaises(Exception):
            self.service.dossier(target_team="Fnatic", meta_window_id=self.window)

    def test_a_dossier_is_offered_only_when_it_holds_something_of_the_batch(self):
        typo, first = self.submit("typo.mp4"), self.submit("first.mp4")
        self.put("failed", typo, "source:0")
        self.put("completed", typo, "batch")
        self.assertEqual(self.linked(), {typo: False, first: False})
        game = self.recording(first, status="pending")
        self.report("no-map", map_game_ids=[])
        self.report("other-team", target_team="KOI", map_game_ids=[game])
        self.report("other-window", meta_window_id="other", map_game_ids=[game])
        run, _ = self.store.get_or_create_stage_run(
            job_key="unfinished", stage_key="dossier", idempotency_key="unfinished",
            input_json={"target_team": "Fnatic", "meta_window_id": self.window, "map_game_ids": [game]})
        self.assertEqual((run.status, self.linked()), ("pending", {typo: False, first: False}))
        self.report("first", target_team="fnatic", map_game_ids=[game])
        self.assertEqual(self.linked(), {typo: False, first: False})
        self.put("completed", first, "source:0")
        self.assertEqual(self.linked(), {typo: False, first: True}, "its first recording is done while the batch still runs")

        with self.store.session() as session:
            session.query(SourcePublication).update({"status": "complete"})
        second = self.submit("second.mp4")
        later = self.recording(second, status="pending")
        self.put("completed", second, "source:0")
        self.report("second", map_game_ids=[later])
        self.assertEqual(self.linked(), {typo: False, first: True, second: False}, "an unpublished map does not replace the report")
        with self.store.session() as session:
            session.query(SourcePublication).update({"status": "complete"})
        self.assertEqual(self.linked(), {typo: False, first: True, second: True}, "the report grows with every batch")
        again = self.submit("first.mp4")
        self.assertFalse(self.linked()[again])
        with mock.patch.object(self.service, "_artifact_json", side_effect=AssertionError("a result or a report was opened again")):
            self.assertEqual([row["has_dossier"] for row in self.answer().json()["items"]], [False, True, True, False])
        self.put("failed", second, "source:0")
        self.assertFalse(self.linked()[second], "a failed recording does not count")
        self.put("completed", second, "source:0")
        with sqlite3.connect(self.root / "db.sqlite3") as database:
            database.execute("UPDATE stage_runs SET stale = 1 WHERE stage_key = 'dossier'")
        self.assertTrue(self.linked()[first], "the report is made from the published results, not from a saved copy")
        with self.store.session() as session:
            session.query(SourcePublication).delete()
        self.assertFalse(any(self.linked().values()))

    def test_the_official_match_gives_the_window_that_was_not_chosen(self):
        batch = self.submit()
        with sqlite3.connect(self.root / "db.sqlite3") as database:
            database.execute("UPDATE stage_runs SET input_json = json_set(input_json, '$.meta_window_id', '')")
        self.assertEqual(self.listed()["items"][0]["meta_window_id"], "")
        found = {"source_sha256": "a" * 64, "meta_window_id": self.window, "unused": None, "maps": [], "reason": None,
                 "closest": [], "refused": None}
        self.service.runner.run_stage(
            job_key=f"batch:{batch}", stage_key="official_match:0", idempotency_key="match", input_json={},
            operation=lambda: self.service.artifacts.put_bytes(json.dumps(found).encode(), "application/json"))
        row = self.listed()["items"][0]
        self.assertEqual((row["meta_window_id"], row["status"]), (self.window, "processing"))

    def test_a_database_of_an_older_version_opens_and_keeps_its_rows(self):
        batch = self.submit()
        self.put("completed", batch, "source:0", "batch")
        self.report("old", game=self.recording(batch))
        self.store.close()
        with sqlite3.connect(self.root / "db.sqlite3") as database:
            # The first version had neither of these tables, and its report of a batch did not name its maps.
            database.execute("DROP TABLE source_publications")
            database.execute("DROP TABLE source_evidence")
            before = database.execute("SELECT * FROM stage_runs ORDER BY id").fetchall()
        self.open()
        row = self.listed()["items"][0]
        self.assertEqual((row["id"], row["status"], row["has_dossier"]), (batch, "completed", True))
        with sqlite3.connect(self.root / "db.sqlite3") as database:
            self.assertEqual(database.execute("SELECT * FROM stage_runs ORDER BY id").fetchall(), before)

    def test_two_hundred_batches_are_listed_quickly_and_without_their_results(self):
        now = int(time.time() * 1000)
        with sqlite3.connect(self.root / "db.sqlite3") as database:
            add = ("INSERT INTO stage_runs (job_key, stage_key, idempotency_key, status, input_json, stale, created_at_ms, updated_at_ms)"
                   " VALUES (?, ?, ?, 'completed', ?, 0, ?, ?)")
            for number in range(200):
                key = f"batch:00000000-0000-0000-0000-{number:012}"
                inputs = json.dumps({"target_team": f"Team {number}", "meta_window_id": self.window})
                database.execute(add, (key, "batch", key, inputs, now, now))
                database.executemany(add, [(key, f"source:{index}", f"{key}:{index}", inputs, now, now) for index in range(5)])
                database.executemany(add, [(f"{key}:{index}", "dossier", f"{key}:{index}", inputs, now, now) for index in range(5)])
        took = []
        with mock.patch.object(self.service, "_artifact_json", side_effect=AssertionError("a result was loaded")):
            for _ in range(3):
                started = time.monotonic()
                answer = self.answer(limit=200).json()
                took.append(time.monotonic() - started)
        self.assertEqual((len(answer["items"]), answer["total"]), (200, 200))
        self.assertLess(min(took), 2, "the list of 200 batches takes too long")
        if os.environ.get("SHOW_TIMES"):
            print(f"200 batches: {min(took) * 1000:.0f} ms")


class RealReportTests(unittest.TestCase):
    """The app's own analysis: every link agrees with the report that opens."""

    def links(self, built):
        """Which batches link to the dossier, oldest first, after comparing each with the maps of the report it opens."""
        service, links = built.service(), []
        for row in service.recent_batches(20)["items"][::-1]:
            report = {"map_playbooks": [], "round_explorer": {"rounds": []}, "machine_read_rounds": {"rounds": []}}
            if row["meta_window_id"]:
                report = service.dossier(target_team=row["target_team_name"], meta_window_id=row["meta_window_id"])
            shown = {int(game) for playbook in report["map_playbooks"] for game in playbook["map_games"]}
            shown |= {int(kept["map_game_id"]) for part in ("round_explorer", "machine_read_rounds") for kept in report[part]["rounds"]}
            with built.store.session() as session:
                # Every recording that shows one of these maps, also when the map counts under another one.
                maps = {(game.series.external_id, game.ordinal, game.metadata_json["meta_window_id"], game.series.target_team.casefold())
                        for game in map(lambda one: session.get(MapGame, one), shown)}
                held = {game.series.segment.source_id for game in session.scalars(select(MapGame)) if (
                    game.series.external_id, game.ordinal, game.metadata_json["meta_window_id"], game.series.target_team.casefold()) in maps}
            own = {source["source_id"] for source in service.batch(row["id"])["sources"] if source["status"] == "completed"}
            self.assertEqual(row["has_dossier"], bool(own & held), row)
            links.append(row["has_dossier"])
        return links

    def run_batch(self, built, *sources, team="Fnatic", window=None):
        service = built.service()
        batch = service.submit_batch(sources=[str(source) for source in sources], target_team=team,
                                     meta_window_id=built.window if window is None else window)
        service.run_batch(batch["id"])
        return service.batch(batch["id"])

    def test_one_file_for_several_teams(self):
        built = self.enterContext(app())
        away = built.source.rename(built.root / "away.mp4")
        built.run()
        self.assertEqual(self.links(built), [False])
        away.rename(built.source)
        built.run(team="Team Liquid")
        self.assertEqual(self.links(built), [False, False], "a team that does not play")
        built.run()
        built.run(team="KOI")
        self.assertEqual(self.links(built), [False, False, True, True], "the file that was missing is not a result of the first batch")
        self.run_batch(built, built.source, window=built.service().meta_windows()[1]["id"])
        self.assertEqual(self.links(built), [False, False, True, True, True], "another event")
        add_reviewed_recording(built, series=SERIES, opponent="koi")
        self.assertEqual(self.links(built), [False, False, True, True, True, True], "a person reviewed the same map")

    def test_an_event_that_is_found_and_then_chosen(self):
        with official_app() as built:
            found = self.run_batch(built, built.source, window="")
            self.assertTrue(found["meta_window_id"])
            self.run_batch(built, built.source, window=found["meta_window_id"])
            self.run_batch(built, built.source, team="KOI", window="")
            self.assertEqual(self.links(built), [True, True, True])

    def test_a_failed_rerun_a_second_reviewed_recording_and_a_replaced_file(self):
        built = self.enterContext(app())
        built.match_known = False
        built.run()
        add_reviewed_recording(built)
        self.assertEqual(self.links(built), [True, True], "a recording without a known match has its rounds in the report")
        built.match_known, during = True, []

        def fail(*_args, **_kwargs):
            during.append(self.links(built))
            raise RuntimeError("the killfeed cannot be read")

        with mock.patch.object(LocalWorkflowService, "_extract_candidate_vision", fail):
            built.run()
        self.assertEqual(during, [[True, True, False]], "the map just found is not in the published result")
        self.assertEqual(self.links(built), [True, True, False], "and the failed rerun did not add it")
        self.run_batch(built, built.root / "missing.mp4", built.source, built.root / "reviewed.mp4")
        self.assertEqual(self.links(built), [True, True, False, True])
        reviewed = built.root / "reviewed.mp4"
        _video(reviewed, broadcast_text=True)
        reviewed.with_name("reviewed.mp4.wayfinder.json").write_text(
            json.dumps(_reviewed_manifest(hashlib.sha256(reviewed.read_bytes()).hexdigest())))
        built.run(reviewed)
        self.assertEqual(self.links(built), [True, True, False, True, True], "the report holds both files that had this name")


if __name__ == "__main__":
    unittest.main()
