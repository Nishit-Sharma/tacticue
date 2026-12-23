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

from backend.workflow import LocalWorkflowService
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import StageRun
from wayfinder.store import WayfinderStore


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
                self.assertEqual({key: row[key] for key in ("status", "target_team", "target_team_name", "meta_window_id")},
                                 {key: page[key] for key in ("status", "target_team", "target_team_name", "meta_window_id")})
        return answer.json()

    def submit(self, *sources, team="Fnatic"):
        return self.service.submit_batch(sources=sources or ("one.mp4",), target_team=team, meta_window_id=self.window)["id"]

    def runs(self, batch):
        return {row.stage_key: row for row in self.store.stage_runs_for_job(f"batch:{batch}")}

    def put(self, status, batch, *stages):
        with self.store.session() as session:
            for stage in stages:
                session.get(StageRun, self.runs(batch)[stage].id).status = status

    def report(self, name, **inputs):
        self.service.runner.run_stage(
            job_key=name, stage_key="dossier", idempotency_key=name,
            input_json={"target_team": "Fnatic", "meta_window_id": self.window, **inputs},
            operation=lambda: self.service.artifacts.put_bytes(name.encode(), "application/json"))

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

    def test_a_damaged_batch_hides_no_other(self):
        batches = [self.submit() for _ in range(5)]
        with sqlite3.connect(self.root / "db.sqlite3") as database:
            for batch, inputs in zip(batches, ("{not json", "[]", "null", "")):
                database.execute("UPDATE stage_runs SET input_json = ? WHERE stage_key = 'batch' AND job_key = ?",
                                 (inputs, f"batch:{batch}"))
            database.execute("INSERT INTO stage_runs (job_key, stage_key, idempotency_key, status, input_json, stale, created_at_ms,"
                             " updated_at_ms) VALUES ('batch:no-id', 'batch', 'no-id', 'pending', '{}', 0, 1, 1)")
        self.assertEqual([(row["id"], row["readable"]) for row in self.listed()["items"]],
                         [("no-id", False), (batches[4], True), *((batch, False) for batch in batches[3::-1])])

    def test_a_dossier_is_offered_once_it_covers_a_map(self):
        batch = self.submit()

        def offered():
            return self.listed()["items"][0]["has_dossier"]

        self.assertFalse(offered())
        self.report("no-map", map_game_ids=[])
        self.report("other-team", target_team="KOI", map_game_ids=[1])
        self.report("other-window", meta_window_id="other", map_game_ids=[1])
        self.assertFalse(offered())
        self.report("fnatic", target_team="fnatic", map_game_ids=[1])
        self.assertTrue(offered(), "the first map is readable while the batch still runs")

        time.sleep(0.002)
        self.submit("later.mp4")
        self.assertFalse(offered(), "the report of an earlier batch is not a result of this one")
        self.put("completed", self.listed()["items"][0]["id"], "source:0")
        self.assertTrue(offered())
        with sqlite3.connect(self.root / "db.sqlite3") as database:
            database.execute("UPDATE stage_runs SET input_json = '{' WHERE stage_key = 'dossier' AND job_key != 'fnatic'")
            self.assertEqual(len(self.listed()["items"]), 2)
            database.execute("UPDATE stage_runs SET stale = 1 WHERE stage_key = 'dossier'")
        self.assertFalse(offered())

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
        self.report("old")
        self.store.close()
        with sqlite3.connect(self.root / "db.sqlite3") as database:
            # The first version had neither of these tables, and its reports do not name their maps.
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


if __name__ == "__main__":
    unittest.main()
