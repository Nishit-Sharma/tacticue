"""The official match service: every answer is kept, every failure has a plain reason, and the key never leaks."""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import random
import subprocess
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from tests.official_matches import KEY, Service, game, team
from wayfinder import official_data
from wayfinder.official_data import OfficialData, OfficialDataUnavailable, read_key, save_key


class ServiceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.service, rng = Path(folder.name), Service(), random.Random(1)
        self.pair = [team(rng, 1), team(rng, 2)]
        self.series = self.service.add(self.pair, [game(rng, self.pair, 1)])

    def test_a_finished_match_is_asked_for_once_and_opens_offline(self):
        data = self.service.data(self.folder)
        first = data.rounds(self.series)
        asked = self.service.asked
        self.assertEqual(data.rounds(self.series), first)
        self.service.fault = "offline"
        self.assertEqual(self.service.data(self.folder, key=None).rounds(self.series), first)
        self.assertEqual(self.service.asked, asked)

    def test_a_match_still_being_played_is_asked_for_again(self):
        self.service.states[self.series]["finished"] = False
        data = self.service.data(self.folder)
        with mock.patch.object(official_data, "LIST_AGE_S", 0):
            data.rounds(self.series)
            data.rounds(self.series)
            self.assertEqual(self.service.asked, 2)
            self.service.fault = "timeout"
            self.assertIsNotNone(data.rounds(self.series), "the saved answer is still there")

    def test_every_failure_has_a_plain_reason_without_the_key(self):
        busy = json.dumps({"errors": [{"extensions": {"errorType": "UNAVAILABLE", "rateLimitPerMinute": 20}}]}).encode()
        for fault, key, reason in (
            (None, None, "No GRID key has been entered"), (None, "", "No GRID key has been entered"),
            ("refused", KEY, "GRID refused the key"), ((401, b""), KEY, "GRID refused the key"),
            ((403, b"<html>"), KEY, "GRID refused the key"), ("timeout", KEY, "did not answer in time"),
            ("offline", KEY, "could not be reached"), ((503, b""), KEY, "busy or not working"),
            ((429, b""), KEY, "busy or not working"), ((200, busy), KEY, "busy or not working"),
            ((200, b"<html>"), KEY, "an answer the app cannot read"), ((200, b"[]"), KEY, "an answer the app cannot read"),
            ((200, b"{}"), KEY, "an answer the app cannot read"), ((302, b""), KEY, "an answer the app cannot read"),
        ):
            with self.subTest(fault=fault, key=bool(key)), tempfile.TemporaryDirectory() as folder:
                self.service.fault = fault
                with self.assertRaises(OfficialDataUnavailable) as caught:
                    self.service.data(folder, key=key).rounds(self.series)
                self.assertIn(reason, str(caught.exception))
                self.assertNotIn(KEY, str(caught.exception))
                self.assertTrue(caught.exception.__suppress_context__ or caught.exception.__context__ is None)
                self.assertEqual(list(Path(folder).rglob("*.json")), [], "a failure must not be saved")

    def test_requests_keep_their_distance_and_a_busy_service_gets_longer_pauses(self):
        pauses, now = [], [1_000.0]

        def sleep(seconds):
            pauses.append(seconds)
            now[0] += seconds

        data = OfficialData(self.folder, key=lambda: KEY, post=self.service.post, sleep=sleep)
        with mock.patch.object(official_data.time, "monotonic", lambda: now[0]):
            data.teams("a")
            data.teams("b")
            self.assertGreaterEqual(sum(pauses), 3 * 3)
            pauses.clear()
            self.service.fault = (503, b"")
            with self.assertRaises(OfficialDataUnavailable):
                data.rounds(self.series)
        self.assertEqual([row for row in pauses if row >= 5], [5, 20, 40])

    def test_saved_files_are_private_and_hold_no_key(self):
        data = self.service.data(self.folder)
        data.teams("Team")
        data.rounds(self.series)
        files = list((self.folder / "answers").iterdir())
        self.assertEqual(len(files), 3)
        self.assertEqual((self.folder / "answers").stat().st_mode & 0o077, 0)
        for path in files:
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            self.assertNotIn(KEY, path.read_text())

    def test_a_damaged_saved_answer_is_asked_for_again(self):
        data = self.service.data(self.folder)
        first = data.rounds(self.series)
        next((self.folder / "answers").iterdir()).write_text('{"seriesState": ')
        self.assertEqual(data.rounds(self.series), first)

    def test_the_key_is_never_sent_to_another_address(self):
        request = official_data.urllib.request.Request("https://api-op.grid.gg/x", headers={"x-api-key": KEY})
        self.assertIsNone(official_data._NoRedirect().redirect_request(request, None, 302, "", {}, "https://elsewhere.example"))

    def test_a_network_timeout_is_told_apart_from_no_network(self):
        for reason, expected in ((TimeoutError(), TimeoutError), (OSError("no route"), urllib.error.URLError)):
            with mock.patch.object(official_data.urllib.request.OpenerDirector, "open", side_effect=urllib.error.URLError(reason)):
                with self.assertRaises(expected):
                    official_data._post(official_data.MATCHES_URL, KEY, b"{}")


class KeyTests(unittest.TestCase):
    def test_the_keychain_gets_the_key_through_its_input_and_not_its_arguments(self):
        saved = {}

        def security(command, *, input=None, **_options):
            self.assertNotIn(KEY, " ".join(command))
            if input:
                saved["key"] = input.split('-w "')[1].split('"')[0]
            return subprocess.CompletedProcess(command, 0, stdout=f"{saved['key']}\n", stderr="")

        with mock.patch.object(official_data.sys, "platform", "darwin"), \
                mock.patch.object(official_data.subprocess, "run", security), mock.patch.dict(os.environ):
            os.environ.pop("GRID_KEY_FILE", None)
            save_key(f"  {KEY}\n")
            self.assertEqual(read_key(), KEY)

    def test_a_keychain_that_does_not_answer_is_reported_without_the_key(self):
        failure = subprocess.CompletedProcess(["security"], 1, stdout="", stderr=KEY)
        for result in ({"return_value": failure}, {"side_effect": subprocess.TimeoutExpired(["security"], 30, KEY)}):
            with mock.patch.object(official_data.sys, "platform", "darwin"), \
                    mock.patch.object(official_data.subprocess, "run", **result):
                with self.assertRaisesRegex(ValueError, "Unlock the Keychain") as caught:
                    save_key(KEY)
                self.assertNotIn(KEY, str(caught.exception))

    def test_text_that_cannot_be_a_key_is_refused_without_repeating_it(self):
        for text in ("", "short", 'x" -T /bin/sh "0123456789', "two lines\nof key 0123456789", "x" * 300):
            with mock.patch.object(official_data.subprocess, "run", side_effect=AssertionError("nothing may run")):
                with self.assertRaises(ValueError) as caught:
                    save_key(text)
            self.assertNotIn(text or "-", str(caught.exception))

    def test_elsewhere_the_key_is_in_a_private_file(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(official_data.sys, "platform", "linux"), \
                mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": folder}):
            os.environ.pop("GRID_KEY_FILE", None)
            self.assertIsNone(read_key())
            save_key(KEY)
            self.assertEqual(read_key(), KEY)
            path, = (row for row in Path(folder).rglob("*") if row.is_file())
            self.assertEqual(path.stat().st_mode & 0o077, 0)


class KeyRouteTests(unittest.TestCase):
    def test_a_refused_or_misplaced_key_is_never_repeated(self):
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, {
                "WAYFINDER_DB_PATH": f"{root}/db.sqlite3", "WAYFINDER_ARTIFACTS_PATH": f"{root}/artifacts"}):
            main = importlib.import_module("backend.main")
        service = Service()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(main.workflow, "official", service.data(folder, key=None)):
            client, out = TestClient(main.app), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), \
                    mock.patch("backend.workflow.save_key") as save, self.assertNoLogs(level="WARNING"):
                self.assertEqual(client.get("/workflow/official-data").json(), {"key_saved": False})
                service.fault = "refused"
                bodies = [json.dumps({"key": KEY}), json.dumps({"key": [KEY]}), json.dumps({"kee": KEY}), f'{{"key": {KEY}']
                for body in bodies:
                    answer = client.post("/workflow/official-data/key", content=body)
                    self.assertEqual(answer.status_code, 400, body)
                    self.assertNotIn(KEY, answer.text)
                save.assert_not_called()
                service.fault = None
                answer = client.post("/workflow/official-data/key", json={"key": KEY})
                self.assertEqual((answer.status_code, answer.json()), (200, {"key_saved": True}))
                save.assert_called_once_with(KEY)
            self.assertNotIn(KEY, out.getvalue())


if __name__ == "__main__":
    unittest.main()
