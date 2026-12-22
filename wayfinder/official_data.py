"""Ask GRID's Open Access service for official matches, and keep every answer on this computer.

The key is never written here, to a log, to an error or to another program's arguments.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


MATCHES_URL = "https://api-op.grid.gg/central-data/graphql"
ROUNDS_URL = "https://api-op.grid.gg/live-data-feed/series-state/graphql"
VALORANT = "6"
# At most two requests a second, and fewer where the service asks for that. The list of matches allows 20 a minute.
MIN_GAP_S = {MATCHES_URL: 3.1, ROUNDS_URL: 0.5}
TIMEOUT_S = 20
# A busy or failing service is asked again after these pauses.
RETRY_AFTER_S = (5, 20, 40)
# Lists of matches grow, so an older one is asked for again.
LIST_AGE_S = 3_600
PAGE = 50

NO_KEY = "No GRID key has been entered"
REFUSED_KEY = "GRID refused the key. Enter it again"
_KEY = re.compile(r"[A-Za-z0-9_.=+/-]{16,200}")
_SERVICE = "tacticue-grid-open-access"
_REFUSALS = {"UNAUTHENTICATED", "PERMISSION_DENIED", "UNAUTHORIZED", "FORBIDDEN"}

_TEAMS = """query($filter: TeamFilter) { teams(first: 50, filter: $filter) {
  edges { node { id name nameShortened } } } }"""
_SERIES = """id startTimeScheduled teams { baseInfo { id name nameShortened } } tournament { id name }"""
_TEAM_SERIES = """query($title: ID, $teams: [ID!], $after: Cursor) {
  allSeries(first: %d, after: $after, filter: { titleId: $title, type: ESPORTS, teamIds: { in: $teams } },
            orderBy: StartTimeScheduled, orderDirection: DESC) {
    pageInfo { hasNextPage endCursor } edges { node { %s } } } }""" % (PAGE, _SERIES)
_EVENT_EDGE = """query($title: ID, $event: String, $direction: OrderDirection!) {
  allSeries(first: 1, filter: { titleId: $title, type: ESPORTS, tournament: { name: { contains: $event } } },
            orderBy: StartTimeScheduled, orderDirection: $direction) { edges { node { startTimeScheduled } } } }"""
_ROUNDS = """query($id: ID!) { seriesState(id: $id) { id finished games { sequenceNumber finished map { name }
  teams { id name score won players { name character { name } } }
  segments { type sequenceNumber finished
    teams { id side won players { name kills deaths } } } } } }"""

# Older series do not have this, and a question with an unknown field gets no answer at all.
_PATCH = """query($id: ID!) { seriesState(id: $id) { finished games { titleVersion { name } } } }"""


class OfficialDataUnavailable(RuntimeError):
    """The official record cannot be used now. The text is a plain reason without a full stop."""


Post = Callable[[str, str, bytes], "tuple[int, bytes]"]


class OfficialData:
    """GRID's matches and rounds. An answer that cannot change any more is asked for once."""

    def __init__(self, folder: Path | str, *, key: Callable[[], str | None] | None = None, post: Post | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.folder = Path(folder)
        # The matches that the app found, by recording.
        self.matches = self.folder / "matches"
        self._key = key or read_key
        self._post = post or _post
        self._sleep = sleep
        self._lock = threading.Lock()
        self._gaps = dict(MIN_GAP_S)
        self._last_request: dict[str, float] = {}

    def has_key(self) -> bool:
        return bool(self._key())

    def check_key(self, key: str) -> None:
        """Ask one small question with this key. Raises when it is refused or GRID cannot be reached."""

        self._ask(MATCHES_URL, _TEAMS, {"filter": {"titleId": VALORANT, "nameShortened": {"equals": "-"}}}, key)

    def teams(self, name: str) -> list[dict[str, Any]]:
        """Teams whose name contains this text, or whose short name is it."""

        found: dict[str, dict[str, Any]] = {}
        for field, how in (("name", "contains"), ("nameShortened", "equals")):
            data = self._answer(MATCHES_URL, _TEAMS, {"filter": {"titleId": VALORANT, field: {how: name}}})
            found.update({row["node"]["id"]: row["node"] for row in data["teams"]["edges"]})
        return list(found.values())

    def series_of(self, team_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Every series that one of these teams played, newest first."""

        rows, after = [], None
        while True:
            page = self._answer(MATCHES_URL, _TEAM_SERIES, {
                "title": VALORANT, "teams": sorted(team_ids), "after": after})["allSeries"]
            rows.extend(row["node"] for row in page["edges"])
            if not page["pageInfo"]["hasNextPage"]:
                return rows
            after = page["pageInfo"]["endCursor"]

    def event_dates(self, event: str) -> tuple[str, str] | None:
        """When the first and the last series of an event were planned."""

        edges = [self._answer(MATCHES_URL, _EVENT_EDGE, {
            "title": VALORANT, "event": event, "direction": direction})["allSeries"]["edges"] for direction in ("ASC", "DESC")]
        return (edges[0][0]["node"]["startTimeScheduled"], edges[1][0]["node"]["startTimeScheduled"]) if all(edges) else None

    def rounds(self, series_id: str) -> dict[str, Any] | None:
        """The maps, players and rounds of one series, or None when GRID has none."""

        return self._answer(ROUNDS_URL, _ROUNDS, {"id": series_id}, final=_finished)["seriesState"]

    def patch(self, series_id: str) -> str | None:
        """The version of the game this series was played on, when GRID knows it."""

        try:
            state = self._answer(ROUNDS_URL, _PATCH, {"id": series_id}, final=_finished)["seriesState"]
        except OfficialDataUnavailable:
            return None
        return next((game["titleVersion"]["name"] for game in (state or {}).get("games") or () if game.get("titleVersion")), None)

    def _answer(self, url: str, query: str, variables: Mapping[str, Any],
                final: Callable[[Mapping[str, Any]], bool] = lambda data: False) -> dict[str, Any]:
        path = self._path(url, query, variables)
        saved = read_json(path)
        if saved is not None and (final(saved) or time.time() - path.stat().st_mtime < LIST_AGE_S):
            return saved
        try:
            key = self._key()
            if not key:
                raise OfficialDataUnavailable(NO_KEY)
            data = self._ask(url, query, variables, key)
        except OfficialDataUnavailable:
            if saved is None:
                raise
            return saved
        write_json(path, data)
        return data

    def _path(self, url: str, query: str, variables: Mapping[str, Any]) -> Path:
        name = hashlib.sha256(json.dumps([url, query, variables], sort_keys=True).encode()).hexdigest()
        return self.folder / "answers" / f"{name}.json"

    def _ask(self, url: str, query: str, variables: Mapping[str, Any], key: str) -> dict[str, Any]:
        body = json.dumps({"query": query, "variables": variables}).encode()
        for pause in (*RETRY_AFTER_S, None):
            with self._lock:
                self._sleep(max(0.0, self._last_request.get(url, float("-inf")) + self._gaps[url] - time.monotonic()))
                try:
                    status, content = self._post(url, key, body)
                except TimeoutError:
                    raise OfficialDataUnavailable("GRID did not answer in time") from None
                except (OSError, ValueError):
                    raise OfficialDataUnavailable("GRID could not be reached") from None
                finally:
                    self._last_request[url] = time.monotonic()
            if status in {401, 403}:
                raise OfficialDataUnavailable(REFUSED_KEY)
            try:
                answer = json.loads(content)
                errors, data = answer.get("errors") or (), answer.get("data")
                details = [row.get("extensions") or {} for row in errors]
            except (ValueError, AttributeError):
                errors, data, details = (), None, []
            if any(row.get("errorType") in _REFUSALS for row in details):
                raise OfficialDataUnavailable(REFUSED_KEY)
            for limit in (row.get("rateLimitPerMinute") for row in details):
                if isinstance(limit, int) and limit > 0:
                    self._gaps[url] = max(self._gaps[url], 62 / limit)
            if status == 429 or status >= 500 or any(row.get("errorType") == "UNAVAILABLE" for row in details):
                if pause is None:
                    raise OfficialDataUnavailable("GRID is busy or not working at the moment")
                self._sleep(pause)
                continue
            if status != 200 or errors or not data:
                raise OfficialDataUnavailable("GRID gave an answer the app cannot read")
            return data
        raise AssertionError("unreachable")


def _finished(data: Mapping[str, Any]) -> bool:
    return bool((data["seriesState"] or {}).get("finished"))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would send the key to another address."""

    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _post(url: str, key: str, body: bytes) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json", "User-Agent": "match-data-client", "x-api-key": key})
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=TIMEOUT_S) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        with error:
            return error.code, b""
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise TimeoutError from None
        raise


def read_json(path: Path) -> Any:
    """What a file holds, or None when it is missing or damaged."""

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path: Path, value: Any) -> None:
    write_private(path, json.dumps(value, sort_keys=True).encode())


def write_private(path: Path, content: bytes) -> None:
    """Replace a file in one step. Only this user can read it."""

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    handle, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(content)
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def read_key() -> str | None:
    """The key from GRID_KEY_FILE, or else from the macOS Keychain or this user's private settings."""

    if path := os.getenv("GRID_KEY_FILE"):
        return _key_in(Path(path))
    return _keychain_key() if sys.platform == "darwin" else _key_in(_key_path())


def _keychain_key() -> str | None:
    try:
        found = subprocess.run(["security", "find-generic-password", "-s", _SERVICE, "-w"],
                               capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return found.stdout.strip() or None if found.returncode == 0 else None


def save_key(key: str) -> None:
    key = key.strip()
    if not _KEY.fullmatch(key):
        raise ValueError("This does not look like a GRID key. Copy the whole key and enter it again.")
    if sys.platform != "darwin":
        write_private(_key_path(), key.encode())
        return
    # The command goes in through standard input, because other programs can see a process's arguments.
    command = f'add-generic-password -U -s {_SERVICE} -a {_SERVICE} -w "{key}"\n'
    try:
        saved = subprocess.run(["security", "-i"], input=command, capture_output=True, text=True, timeout=30)
        ok = saved.returncode == 0 and _keychain_key() == key
    except (OSError, subprocess.SubprocessError):
        ok = False
    if not ok:
        raise ValueError("The key could not be saved in the macOS Keychain. Unlock the Keychain and enter it again.")


def _key_in(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _key_path() -> Path:
    return Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "tacticue" / "grid-key"
