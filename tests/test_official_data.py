"""The official match service: every answer is kept, every failure has a plain reason, and the key never leaks."""
from __future__ import annotations

import contextlib
import http.client
import importlib
import io
import json
import os
import random
import socket
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from tests.official_matches import KEY, Service, game, team
from wayfinder import official_data
from wayfinder.official_data import OfficialData, OfficialDataUnavailable, read_key, remove_key, save_key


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
            ((200, b"<html>"), KEY, "could not be used"), ((200, b"[]"), KEY, "could not be used"),
            ((200, b"{}"), KEY, "could not be used"), ((200, b"[" * 100_000), KEY, "could not be used"), ((302, b""), KEY, "could not be used"),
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

    def test_an_answer_with_another_shape_is_not_saved_and_is_asked_for_again(self):
        good_state = self.service.states[self.series]
        asks = {
            "teams": lambda data: data.teams("Team"), "series": lambda data: data.series_of(["1"]),
            "dates": lambda data: data.event_dates("VCT"), "rounds": lambda data: data.rounds(self.series),
        }
        page = {"hasNextPage": False, "endCursor": None}
        damages = {
            "teams": [{"teams": None}, {"teams": {"edges": None}}, {"teams": {"edges": ["x"]}},
                      {"teams": {"edges": [{"node": {"id": "1"}}]}}, []],
            "series": [{"allSeries": None}, {"allSeries": {"edges": [], "pageInfo": None}},
                       {"allSeries": {"edges": [], "pageInfo": {"hasNextPage": True, "endCursor": None}}},
                       {"allSeries": {"edges": [{"node": None}], "pageInfo": page}},
                       {"allSeries": {"edges": [{"node": {**self.service.series[self.series], "startTimeScheduled": "soon"}}],
                                      "pageInfo": page}}],
            "dates": [{"allSeries": {"edges": [{"node": {"startTimeScheduled": 5}}]}}],
            "rounds": [{"teams": []}, {"seriesState": []}, {"seriesState": {**good_state, "finished": "yes"}},
                       {"seriesState": {**good_state, "games": {}}}],
        }
        for name, rows in damages.items():
            for number, damage in enumerate(rows):
                with self.subTest(question=name, damage=number), tempfile.TemporaryDirectory() as folder:
                    data = self.service.data(folder)
                    self.service.fault = 200, json.dumps({"data": damage}).encode()
                    with self.assertRaisesRegex(OfficialDataUnavailable, "could not be used"):
                        asks[name](data)
                    self.assertEqual(list(Path(folder).rglob("*.json")), [])
                    self.service.fault = None
                    self.assertTrue(asks[name](data))

    def test_a_saved_answer_with_another_shape_is_asked_for_again(self):
        data = self.service.data(self.folder)
        first = data.rounds(self.series)
        path, = (self.folder / "answers").glob("*.json")
        for damage in ({"seriesState": {"finished": True, "games": 5}}, {"teams": None}, []):
            path.write_text(json.dumps(damage))
            self.assertEqual(data.rounds(self.series), first)

    def test_a_finished_match_with_an_unreadable_map_is_asked_for_again_later(self):
        name = self.service.states[self.series]["games"][0]["map"].pop("name")
        data = self.service.data(self.folder)
        with mock.patch.object(official_data, "LIST_AGE_S", 0):
            self.assertIsNotNone(data.rounds(self.series))
            self.service.states[self.series]["games"][0]["map"]["name"] = name
            self.assertEqual(data.rounds(self.series)["games"][0]["map"]["name"], name)
            asked = self.service.asked
            data.rounds(self.series)
            self.assertEqual(self.service.asked, asked)

    def test_one_odd_team_or_match_in_a_list_is_left_out(self):
        self.service.teams["9"] = {"id": 9, "name": "Team Odd", "nameShortened": "ODD"}
        odd = {**self.service.series[self.series], "id": "odd", "tournament": None}
        self.service.series["odd"] = odd
        data = self.service.data(self.folder)
        self.assertEqual({row["id"] for row in data.teams("Team")}, {"1", "2"})
        self.assertEqual([row["id"] for row in data.series_of(["1"])], [self.series])

    def test_a_key_check_is_tried_once(self):
        self.service.fault = 503, b""
        with self.assertRaisesRegex(OfficialDataUnavailable, "busy"):
            self.service.data(self.folder).check_key(KEY)
        self.assertEqual(self.service.asked, 1)

    def test_it_says_what_it_waits_for(self):
        said = []

        def post(*question):
            said.append(data.waiting)
            return self.service.post(*question)

        data = OfficialData(self.folder, key=lambda: KEY, post=post, sleep=lambda seconds: said.append((seconds, data.waiting)))
        self.service.fault = 503, b""
        with self.assertRaises(OfficialDataUnavailable):
            data.rounds(self.series)
        self.assertIn("Waiting for GRID", said)
        self.assertIn((5, "GRID is busy. The app asks again in 5 seconds"), said)
        self.assertIsNone(data.waiting)

    def test_git_ignores_the_folder_wherever_it_lies(self):
        subprocess.run(["git", "init", "-q", str(self.folder)], check=True)
        self.service.data(self.folder / "some" / "official").rounds(self.series)
        shown = subprocess.run(["git", "status", "--porcelain", "-uall"], cwd=self.folder, capture_output=True, text=True, check=True)
        self.assertEqual(shown.stdout, "")

    def test_the_key_is_never_sent_to_another_address(self):
        request = official_data.urllib.request.Request("https://api-op.grid.gg/x", headers={"x-api-key": KEY})
        self.assertIsNone(official_data._NoRedirect().redirect_request(request, None, 302, "", {}, "https://elsewhere.example"))

    def test_a_network_timeout_is_told_apart_from_no_network(self):
        for reason, expected in ((TimeoutError(), TimeoutError), (OSError("no route"), urllib.error.URLError)):
            with mock.patch.object(official_data.urllib.request.OpenerDirector, "open", side_effect=urllib.error.URLError(reason)):
                with self.assertRaises(expected):
                    official_data._post(official_data.MATCHES_URL, KEY, b"{}")


class ReplyTests(unittest.TestCase):
    """Real replies from a server on this computer that behaves badly."""

    def reply(self, *parts, pause=0.0):
        server = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(server.close)

        def serve():
            connection, _address = server.accept()
            with connection:
                try:
                    # Closing with a part of the request unread would reset the connection, and the reply could be lost.
                    with connection.makefile("rb") as request:
                        request.readline()
                        request.read(int(http.client.parse_headers(request)["Content-Length"]))
                    for part in parts:
                        connection.sendall(part)
                        time.sleep(pause)
                except OSError:
                    pass

        threading.Thread(target=serve, daemon=True).start()
        return f"http://127.0.0.1:{server.getsockname()[1]}/"

    def ask(self, url):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(official_data, "MATCHES_URL", url), \
                mock.patch.dict(official_data.MIN_GAP_S, {url: 0}):
            started = time.monotonic()
            with self.assertRaises(OfficialDataUnavailable) as caught:
                OfficialData(folder, key=lambda: KEY).check_key(KEY)
            return str(caught.exception), time.monotonic() - started

    def test_a_whole_reply_is_read(self):
        body = json.dumps({"data": {"teams": {"edges": []}}}).encode()
        for parts in (
            (b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body), body[:9], body[9:]),
            (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n", b"%x\r\n" % len(body), body, b"\r\n0\r\n\r\n"),
        ):
            self.assertEqual(official_data._post(self.reply(*parts), KEY, b"{}"), (200, body))

    def test_a_cut_off_or_garbled_reply_cannot_be_used(self):
        for name, part in (("cut off", b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{\"data\""),
                           ("cut off in a chunk", b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nff\r\n{\"da"),
                           ("garbled", b"what is this\r\n\r\n")):
            with self.subTest(reply=name):
                self.assertEqual(self.ask(self.reply(part))[0], official_data.UNUSABLE)

    def test_one_limit_covers_a_reply_that_never_ends(self):
        head = b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n"
        for name, parts, reason in (
            ("body", (head, *[b" "] * 200), official_data.UNUSABLE),
            ("headers", (b"HTTP/1.1 200 OK\r\n", *[b"X"] * 200), "GRID did not answer in time"),
        ):
            with self.subTest(slow=name), mock.patch.object(official_data, "TIMEOUT_S", 0.5):
                said, seconds = self.ask(self.reply(*parts, pause=0.1))
                self.assertEqual(said, reason)
                self.assertLess(seconds, 5)

    def test_a_reply_that_is_far_too_long_cannot_be_used(self):
        head = b"HTTP/1.1 200 OK\r\nContent-Length: 5000\r\n\r\n"
        with mock.patch.object(official_data, "MAX_ANSWER_BYTES", 1_000):
            self.assertEqual(self.ask(self.reply(head, b" " * 5_000))[0], official_data.UNUSABLE)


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

    def test_the_keychain_entry_counts_as_removed_only_when_it_is_gone(self):
        gone, locked = 44, 36
        for delete, find, expected in ((0, gone, True), (gone, gone, False), (locked, 0, None), (0, 0, None), (locked, locked, None),
                                       (locked, None, None), (None, 0, None)):
            asked = []

            def security(command, **_options):
                asked.append(command[1])
                code = delete if command[1].startswith("delete") else find
                if code is None:
                    raise subprocess.TimeoutExpired(command, 30, KEY)
                return subprocess.CompletedProcess(command, code, stdout=KEY, stderr=KEY)

            with self.subTest(delete=delete, find=find), mock.patch.object(official_data.sys, "platform", "darwin"), \
                    mock.patch.object(official_data.subprocess, "run", security), mock.patch.dict(os.environ):
                os.environ.pop("GRID_KEY_FILE", None)
                if expected is None:
                    with self.assertRaisesRegex(ValueError, "may still be saved. Unlock the Keychain") as caught:
                        remove_key()
                    self.assertNotIn(KEY, str(caught.exception))
                else:
                    self.assertIs(remove_key(), expected)
                    self.assertEqual(asked, ["delete-generic-password", "find-generic-password"])

    def test_a_locked_keychain_still_shows_that_a_key_is_saved(self):
        def security(command, **_options):
            # Without -w, macOS finds the entry of a locked Keychain and asks the person nothing.
            code = 36 if "-w" in command else entry
            return subprocess.CompletedProcess(command, code, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(official_data.sys, "platform", "darwin"), \
                mock.patch.object(official_data.subprocess, "run", security), mock.patch.dict(os.environ):
            os.environ.pop("GRID_KEY_FILE", None)
            data = OfficialData(folder)
            for entry, saved in ((0, True), (44, False)):
                self.assertIs(data.key_saved(), saved)
                self.assertFalse(data.has_key(), "a search still needs the key itself")

    def test_a_key_file_of_the_person_is_not_removed(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"GRID_KEY_FILE": f"{folder}/key"}), \
                mock.patch.object(official_data.subprocess, "run", side_effect=AssertionError("nothing may run")):
            path = Path(folder) / "key"
            path.write_text(KEY)
            for platform in ("darwin", "linux"):
                with mock.patch.object(official_data.sys, "platform", platform), self.assertRaisesRegex(ValueError, "GRID_KEY_FILE"):
                    remove_key()
            self.assertEqual(path.read_text(), KEY)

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
            with mock.patch.object(Path, "unlink", side_effect=PermissionError), self.assertRaisesRegex(ValueError, "still saved"):
                remove_key()
            self.assertEqual(read_key(), KEY)
            self.assertIs(remove_key(), True)
            self.assertIsNone(read_key())
            self.assertIs(remove_key(), False)


class KeyRouteTests(unittest.TestCase):
    @staticmethod
    def app():
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, {
                "WAYFINDER_DB_PATH": f"{root}/db.sqlite3", "WAYFINDER_ARTIFACTS_PATH": f"{root}/artifacts"}):
            return importlib.import_module("backend.main")

    def test_a_request_that_a_foreign_page_can_send_is_refused(self):
        from fastapi.testclient import TestClient

        main, service, body = self.app(), Service(), json.dumps({"key": KEY})
        with tempfile.TemporaryDirectory() as folder, mock.patch("backend.workflow.save_key") as save, \
                mock.patch("backend.workflow.remove_key") as remove, \
                mock.patch.object(main.workflow, "official", service.data(folder, key=None)):
            client = TestClient(main.app, base_url="http://localhost")
            changes = [(method, route.path) for route in main.app.routes for method in getattr(route, "methods", None) or ()
                       if method not in {"GET", "HEAD", "OPTIONS"}]
            self.assertLessEqual({("POST", "/workflow/official-data/key"), ("DELETE", "/workflow/official-data/key")}, set(changes))
            for method, path in changes:
                for kind in ("text/plain", "text/plain; charset=application/json", "application/x-www-form-urlencoded",
                             "multipart/form-data; boundary=x", "", None):
                    with self.subTest(method=method, path=path, kind=kind):
                        answer = client.request(method, path.replace("{batch_id}", "1"), content=body,
                                                headers={} if kind is None else {"Content-Type": kind})
                        self.assertEqual(answer.status_code, 415)
                        self.assertNotIn(KEY, answer.text)
            save.assert_not_called()
            remove.assert_not_called()
            self.assertEqual(service.asked, 0)
            answer = client.post("/workflow/official-data/key", content=body, headers={"Content-Type": "application/json; charset=utf-8"})
            self.assertEqual(answer.status_code, 200)

    def test_only_this_computers_own_names_are_answered(self):
        from fastapi.testclient import TestClient

        main, service, ask = self.app(), Service(), {"json": {"key": KEY}}
        with tempfile.TemporaryDirectory() as folder, mock.patch("backend.workflow.save_key") as save, \
                mock.patch.object(main.workflow, "official", service.data(folder, key=None)):
            client = TestClient(main.app)
            for host in ("evil.example", "evil.example:8000", "localhost.evil.example", "127.0.0.1.evil.example:8000",
                         "evil.example@localhost", "localhost:8000.evil.example", "192.168.0.7:8000", ""):
                with self.subTest(host=host):
                    self.assertEqual(client.post("/workflow/official-data/key", headers={"Host": host}, **ask).status_code, 403)
                    self.assertEqual(client.get("/workflow/official-data", headers={"Host": host}).status_code, 403)
            save.assert_not_called()
            self.assertEqual(service.asked, 0)
            # Any port, because a person can start the app on another one.
            for host in ("localhost", "localhost:8000", "127.0.0.1:8000", "127.0.0.1:8123", "[::1]:8000", "LocalHost:3000"):
                with self.subTest(host=host):
                    self.assertEqual(client.post("/workflow/official-data/key", headers={"Host": host}, **ask).status_code, 200)

    def test_the_reply_says_what_happened_to_the_key(self):
        from fastapi.testclient import TestClient

        main = self.app()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(official_data.sys, "platform", "linux"), \
                mock.patch.object(main.workflow, "official", official_data.OfficialData(folder)), \
                mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": folder}):
            os.environ.pop("GRID_KEY_FILE", None)
            save_key(KEY)
            client, path = TestClient(main.app, base_url="http://localhost"), "/workflow/official-data/key"
            remove = lambda **headers: client.request("DELETE", path, headers={"Content-Type": "application/json", **headers})
            self.assertEqual(remove(Host="evil.example").status_code, 403)
            self.assertEqual(client.get("/workflow/official-data").json(), {"key_saved": True, "key_file": False})
            with mock.patch.object(Path, "unlink", side_effect=PermissionError):
                refused = remove()
            self.assertEqual(refused.status_code, 409)
            self.assertIn("still saved", refused.json()["detail"])
            for removed in (True, False):
                answer = remove()
                self.assertEqual((answer.status_code, answer.json()), (200, {"key_saved": False, "removed": removed}))
            self.assertEqual(client.get("/workflow/official-data").json(), {"key_saved": False, "key_file": False})
            os.environ["GRID_KEY_FILE"] = f"{folder}/own"
            Path(folder, "own").write_text(KEY)
            self.assertEqual(client.get("/workflow/official-data").json(), {"key_saved": True, "key_file": True})
            self.assertEqual(remove().status_code, 409)

    def test_text_that_cannot_be_a_key_is_refused_before_anything_is_sent(self):
        main, service = self.app(), Service()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(main.workflow, "official", service.data(folder)):
            for text in (f"{KEY}\n{KEY}", f"\u201c{KEY}\u201d"):
                with self.assertRaisesRegex(ValueError, "does not look like a GRID key"):
                    main.workflow.enter_key(text)
        self.assertEqual(service.asked, 0)

    def test_a_refused_or_misplaced_key_is_never_repeated(self):
        from fastapi.testclient import TestClient

        main = self.app()
        service = Service()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(main.workflow, "official", service.data(folder, key=None)):
            client, out = TestClient(main.app, base_url="http://localhost"), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), \
                    mock.patch("backend.workflow.save_key") as save, self.assertNoLogs(level="WARNING"):
                self.assertEqual(client.get("/workflow/official-data").json()["key_saved"], False)
                service.fault = "refused"
                bodies = [json.dumps({"key": KEY}), json.dumps({"key": [KEY]}), json.dumps({"kee": KEY}), f'{{"key": {KEY}']
                for body in bodies:
                    answer = client.post("/workflow/official-data/key", content=body, headers={"Content-Type": "application/json"})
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
