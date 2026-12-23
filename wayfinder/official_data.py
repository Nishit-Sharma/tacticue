"""Ask GRID's Open Access service for official matches, and keep every answer on this computer.

The key is never written here, to a log, to an error or to another program's arguments.
"""

from __future__ import annotations

import hashlib
import http.client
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
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


MATCHES_URL = "https://api-op.grid.gg/central-data/graphql"
ROUNDS_URL = "https://api-op.grid.gg/live-data-feed/series-state/graphql"
VALORANT = "6"
# At most two requests a second, and fewer where the service asks for that. The list of matches allows 20 a minute.
MIN_GAP_S = {MATCHES_URL: 3.1, ROUNDS_URL: 0.5}
# For one whole question, from the connection to the last byte of the answer.
TIMEOUT_S = 20
MAX_ANSWER_BYTES = 64 * 1024 * 1024
# A busy or failing service is asked again after these pauses.
RETRY_AFTER_S = (5, 20, 40)
# Lists of matches grow, so an older one is asked for again.
LIST_AGE_S = 3_600
PAGE = 50

NO_KEY = "No GRID key has been entered"
REFUSED_KEY = "GRID refused the key. Enter it again"
UNUSABLE = "GRID's answer could not be used"
_KEY = re.compile(r"[A-Za-z0-9_.=+/-]{16,200}")
_SERVICE = "tacticue-grid-open-access"
# How the security program ends when the Keychain has no such entry.
_NOT_IN_KEYCHAIN = 44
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


def fits(value: Any, shape: Any) -> bool:
    """Whether a value has this shape: a type, a set of types, [what every item has], {what each field has}, or a test.

    A field whose name ends in "?" may be missing.
    """

    if isinstance(shape, dict):
        return isinstance(value, dict) and all(
            fits(value[field], wanted) if (field := name.removesuffix("?")) in value else name.endswith("?")
            for name, wanted in shape.items())
    if isinstance(shape, list):
        return isinstance(value, list) and all(fits(row, shape[0]) for row in value)
    if isinstance(shape, set):
        return type(value) in shape
    return type(value) is shape if isinstance(shape, type) else shape(value)


def _is_moment(value: Any) -> bool:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).tzinfo is not None
    except (AttributeError, TypeError, ValueError):
        return False


_MAYBE_TEXT = {str, type(None)}
_TEAM_ROW = {"id": str, "name": str, "nameShortened": _MAYBE_TEXT}
_SERIES_ROW = {"id": str, "startTimeScheduled": _is_moment, "tournament": {"name": str}, "teams": [{"baseInfo": _TEAM_ROW}]}
_DATE_ROW = {"startTimeScheduled": _is_moment}
# The parts of a map that the app uses. A map without them is left out, and the rest of its series still counts.
_MAP = {
    "sequenceNumber": int, "finished": bool, "map": {"name": str},
    "teams": [{"id": str, "name": str, "score": int, "players": [
        {"name": str, "character?": lambda value: value is None or fits(value, {"name": _MAYBE_TEXT})}]}],
    "segments": [lambda row: fits(row, {"type": str}) and (row["type"] != "round" or fits(row, _ROUND))],
}
_ROUND = {"sequenceNumber": int, "teams": [
    {"id": str, "side": _MAYBE_TEXT, "won": bool, "players": [{"name": str, "kills": int, "deaths": int}]}]}
_STATE = {"seriesState": lambda value: value is None or fits(value, {"finished": bool, "games": {list, type(None)}})}
_PATCHES = {"seriesState": lambda value: value is None or fits(value, {"finished": bool, "games": lambda games: games is None or fits(
    games, [{"titleVersion": lambda version: version is None or fits(version, {"name": str})}])})}


def readable_map(game: Any) -> bool:
    return fits(game, _MAP)


def _rows(name: str, row: Mapping[str, Any], page: Any = None) -> dict[str, Any]:
    """The shape of a list. One odd row is left out later, but a list with only odd rows cannot be used."""

    def edges(value: Any) -> bool:
        return fits(value, [dict]) and (not value or any(fits(edge.get("node"), row) for edge in value))

    return {name: {"edges": edges, **({"pageInfo": page} if page else {})}}


def _nodes(answer: Mapping[str, Any], row: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [edge["node"] for edge in answer["edges"] if fits(edge.get("node"), row)]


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
        # What the app is waiting for now, in plain words, or None.
        self.waiting: str | None = None
        self._key = key or read_key
        self._post = post or _post
        self._sleep = sleep
        self._lock = threading.Lock()
        self._gaps = dict(MIN_GAP_S)
        self._last_request: dict[str, float] = {}
        # A person asked to look again, so lists from before are asked for once more.
        self.newer_than = 0.0

    def has_key(self) -> bool:
        return bool(self._key())

    def key_saved(self) -> bool:
        """Whether a key is saved, also one that a locked Keychain does not hand over now."""

        if self._key is read_key and sys.platform == "darwin" and not key_file():
            return _ask_keychain("find-generic-password") == 0
        return self.has_key()

    def check_key(self, key: str) -> None:
        """Ask one small question with this key. Raises when it is refused or GRID cannot be reached.

        A person waits for this, so it is tried once."""

        self._ask(MATCHES_URL, _TEAMS, {"filter": {"titleId": VALORANT, "nameShortened": {"equals": "-"}}}, key,
                  _rows("teams", _TEAM_ROW), retry_after_s=())

    def teams(self, name: str) -> list[dict[str, Any]]:
        """Teams whose name contains this text, or whose short name is it."""

        found: dict[str, dict[str, Any]] = {}
        for field, how in (("name", "contains"), ("nameShortened", "equals")):
            data = self._answer(MATCHES_URL, _TEAMS, {"filter": {"titleId": VALORANT, field: {how: name}}},
                                _rows("teams", _TEAM_ROW))
            found.update({row["id"]: row for row in _nodes(data["teams"], _TEAM_ROW)})
        return list(found.values())

    def series_of(self, team_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Every series that one of these teams played, newest first."""

        rows, after = [], None
        while True:
            def leads_on(page: Any, here: str | None = after) -> bool:
                return fits(page, {"hasNextPage": bool}) and (
                    not page["hasNextPage"] or fits(page.get("endCursor"), str) and page["endCursor"] != here)

            page = self._answer(MATCHES_URL, _TEAM_SERIES, {
                "title": VALORANT, "teams": sorted(team_ids), "after": after},
                _rows("allSeries", _SERIES_ROW, leads_on))["allSeries"]
            rows.extend(_nodes(page, _SERIES_ROW))
            if not page["pageInfo"]["hasNextPage"]:
                return rows
            after = page["pageInfo"]["endCursor"]

    def event_dates(self, event: str) -> tuple[str, str] | None:
        """When the first and the last series of an event were planned."""

        rows = [_nodes(self._answer(MATCHES_URL, _EVENT_EDGE, {"title": VALORANT, "event": event, "direction": direction},
                                    _rows("allSeries", _DATE_ROW))["allSeries"], _DATE_ROW) for direction in ("ASC", "DESC")]
        return (rows[0][0]["startTimeScheduled"], rows[1][0]["startTimeScheduled"]) if all(rows) else None

    def rounds(self, series_id: str) -> dict[str, Any] | None:
        """The maps, players and rounds of one series, or None when GRID has none."""

        return self._answer(ROUNDS_URL, _ROUNDS, {"id": series_id}, _STATE, final=_settled)["seriesState"]

    def patch(self, series_id: str) -> str | None:
        """The version of the game this series was played on, when GRID knows it."""

        try:
            state = self._answer(ROUNDS_URL, _PATCH, {"id": series_id}, _PATCHES, final=_finished)["seriesState"]
        except OfficialDataUnavailable:
            return None
        return next((game["titleVersion"]["name"] for game in (state or {}).get("games") or () if game.get("titleVersion")), None)

    def _answer(self, url: str, query: str, variables: Mapping[str, Any], shape: Mapping[str, Any],
                final: Callable[[Mapping[str, Any]], bool] = lambda data: False) -> dict[str, Any]:
        path = self._path(url, query, variables)
        saved = read_json(path)
        if not fits(saved, shape):
            saved = None
        if saved is not None and (final(saved) or path.stat().st_mtime > max(time.time() - LIST_AGE_S, self.newer_than)):
            return saved
        try:
            key = self._key()
            if not key:
                raise OfficialDataUnavailable(NO_KEY)
            data = self._ask(url, query, variables, key, shape)
        except OfficialDataUnavailable:
            if saved is None:
                raise
            return saved
        self.save(path, data)
        return data

    def save(self, path: Path, value: Any) -> None:
        """Save something from GRID in this folder. Git ignores the folder, also inside another project."""

        if not (ignore := self.folder / ".gitignore").exists():
            write_private(ignore, b"*\n")
        write_private(path, json.dumps(value, sort_keys=True).encode())

    def _path(self, url: str, query: str, variables: Mapping[str, Any]) -> Path:
        name = hashlib.sha256(json.dumps([url, query, variables], sort_keys=True).encode()).hexdigest()
        return self.folder / "answers" / f"{name}.json"

    def _ask(self, url: str, query: str, variables: Mapping[str, Any], key: str, shape: Mapping[str, Any],
             retry_after_s: Sequence[int] = RETRY_AFTER_S) -> dict[str, Any]:
        body = json.dumps({"query": query, "variables": variables}).encode()
        try:
            for pause in (*retry_after_s, None):
                with self._lock:
                    self.waiting = "Waiting for GRID"
                    self._sleep(max(0.0, self._last_request.get(url, float("-inf")) + self._gaps[url] - time.monotonic()))
                    try:
                        status, content = self._post(url, key, body)
                    except TimeoutError:
                        raise OfficialDataUnavailable("GRID did not answer in time") from None
                    except http.client.HTTPException:
                        raise OfficialDataUnavailable(UNUSABLE) from None
                    except (OSError, ValueError):
                        raise OfficialDataUnavailable("GRID could not be reached") from None
                    finally:
                        self._last_request[url] = time.monotonic()
                if status in {401, 403}:
                    raise OfficialDataUnavailable(REFUSED_KEY)
                try:
                    answer = json.loads(content)
                except (ValueError, RecursionError):
                    answer = None
                answer = answer if isinstance(answer, dict) else {}
                errors, data = answer.get("errors") or [], answer.get("data")
                details = [row.get("extensions") for row in errors if isinstance(row, dict)] if isinstance(errors, list) else []
                details = [row for row in details if isinstance(row, dict)]
                kinds = {row["errorType"] for row in details if isinstance(row.get("errorType"), str)}
                if kinds & _REFUSALS:
                    raise OfficialDataUnavailable(REFUSED_KEY)
                for limit in (row.get("rateLimitPerMinute") for row in details):
                    if type(limit) is int and limit > 0:
                        self._gaps[url] = max(self._gaps[url], 62 / limit)
                if status == 429 or status >= 500 or "UNAVAILABLE" in kinds:
                    if pause is None:
                        raise OfficialDataUnavailable("GRID is busy or not working at the moment")
                    self.waiting = f"GRID is busy. The app asks again in {pause} seconds"
                    self._sleep(pause)
                    continue
                if status != 200 or errors or not fits(data, shape):
                    raise OfficialDataUnavailable(UNUSABLE)
                return data
        finally:
            self.waiting = None
        raise AssertionError("unreachable")


def _finished(data: Mapping[str, Any]) -> bool:
    return (data["seriesState"] or {}).get("finished") is True


def _settled(data: Mapping[str, Any]) -> bool:
    """Nothing in this series can still change. GRID may yet complete a map that cannot be read."""

    return _finished(data) and all(map(readable_map, data["seriesState"].get("games") or ()))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would send the key to another address."""

    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _post(url: str, key: str, body: bytes) -> tuple[int, bytes]:
    """Send one question. A reply that began but did not end within TIMEOUT_S cannot be used."""

    result: list[tuple[int, bytes] | BaseException] = []
    began = threading.Event()

    def send() -> None:
        try:
            result.append(_send(url, key, body, began))
        except Exception as error:
            result.append(error)

    # The network limit in urllib starts again with every byte, so only a clock outside it can end a slow reply.
    thread = threading.Thread(target=send, daemon=True)
    thread.start()
    thread.join(TIMEOUT_S)
    if not result:
        raise http.client.IncompleteRead(b"") if began.is_set() else TimeoutError
    if isinstance(result[0], BaseException):
        raise result[0]
    return result[0]


def _send(url: str, key: str, body: bytes, began: threading.Event) -> tuple[int, bytes]:
    end = time.monotonic() + TIMEOUT_S
    request = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json", "User-Agent": "match-data-client", "x-api-key": key})
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=TIMEOUT_S) as response:
            began.set()
            content = bytearray()
            try:
                while (part := response.read1(65_536)) and len(content) <= MAX_ANSWER_BYTES and time.monotonic() < end:
                    content += part
            except OSError:
                raise http.client.IncompleteRead(b"") from None
            # Something was left to read, or the connection ended before the promised length.
            if part or response.length:
                raise http.client.IncompleteRead(b"")
            return response.status, bytes(content)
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


def tidy_key(key: str) -> str:
    """The key as it is sent and saved. Raises when this text cannot be one."""

    key = key.strip()
    if not _KEY.fullmatch(key):
        raise ValueError("This does not look like a GRID key. Copy the whole key and enter it again.")
    return key


def save_key(key: str) -> None:
    key = tidy_key(key)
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


def key_file() -> bool:
    """Whether the key comes from a file the person names. The app only reads that file."""

    return bool(os.getenv("GRID_KEY_FILE"))


def remove_key() -> bool:
    """Remove the key the app saved. False when none was saved. Raises when it may still be there."""

    if key_file():
        raise ValueError("The key comes from the file that GRID_KEY_FILE names, so the app does not remove it. To stop using "
                         "it, start the app without GRID_KEY_FILE.")
    if sys.platform != "darwin":
        try:
            _key_path().unlink()
        except FileNotFoundError:
            return False
        except OSError:
            raise ValueError("The key could not be removed and is still saved. Delete the file tacticue/grid-key in your "
                             "settings folder yourself.") from None
        return True
    removed = _ask_keychain("delete-generic-password")
    # Ask again, to be sure that the entry is really gone.
    if _ask_keychain("find-generic-password") != _NOT_IN_KEYCHAIN:
        raise ValueError("The key could not be removed and may still be saved. Unlock the Keychain and try again, or delete "
                         f"{_SERVICE} in the Keychain Access app.")
    return removed == 0


def _ask_keychain(command: str) -> int | None:
    """How the security program ends for the app's entry, without reading the key. None when it does not answer."""

    try:
        return subprocess.run(["security", command, "-s", _SERVICE], capture_output=True, timeout=30).returncode
    except (OSError, subprocess.SubprocessError):
        return None


def _key_in(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _key_path() -> Path:
    return Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "tacticue" / "grid-key"
