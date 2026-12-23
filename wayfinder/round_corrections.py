"""What a person corrects in the rounds that the app read itself.

A correction is a row of ground_truth_corrections of its own kind. It names a moment of the recording and says what a
person saw there. The app's reading stays as it was saved: every time a report opens, corrected() lays the changes over it,
so an analysis can be replaced and the corrections stay.

What is saved for a key holds the change itself (winner, side, complete, first, killer, victim, killer_role, victim_role, rejected)
and what is needed to find it again: around, what the app read there; read, the values it changed; clip, of a kill that the
app missed; and shown, what a person saw who confirmed a round. first holds the kill that a person called the first one of the
round, and the others that were read close enough to have been it.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

from sqlalchemy import select

from .domain import GroundTruthCorrection, MapGame, SourcePublication
from .extraction.killfeed_onset import LOOK_BACK_MS
from .extraction.vision import clock_text
from .reading_moments import SAME_KILL_MS, Moment, Unclear, find, kills_of, moment, newcomers, surroundings
from .review import _published_analysis
from .round_facts import OPPONENT, SIDES, TARGET, kill_key, round_key
from .store import WayfinderStore

READING_CORRECTION = "reading"
UNCLEAR = "correction_unclear"
ROLES = (TARGET, OPPONENT)
_ROUND_FIELDS = ("winner", "side", "complete", "first")
_KILL_VALUES = ("killer", "victim", "killer_role", "victim_role")
_FIELDS = {"round": _ROUND_FIELDS, "kill": (*_KILL_VALUES, "rejected")}
_CHANGED = "This round has changed since the page was opened. Reload the page and look at it again."
_NOT_FIRST = "This kill cannot have been the first one of the round. Reload the page and look at it again."
_WITH_SIDE = "."
_KEY_LENGTH = 256
_NAME_LENGTH, _AUTHOR_LENGTH, _REASON_LENGTH = 64, 200, 4_000
Row = Mapping[str, Any]
Changes = Mapping[str, Mapping[str, Any]]


class Corrected(NamedTuple):
    # The saved rounds with every change laid over them, in the same order.
    rows: list[dict[str, Any]]
    # Each correction that is not used, or not as a whole, with what to tell the person.
    lost: dict[str, str]
    # Each one that is used, but on a kill that is gone or can be another one, with the same.
    doubtful: dict[str, str]


def changes_for(session: Any, map_game_id: int) -> dict[str, dict[str, Any]]:
    """What people changed on this map and did not take back, by key, each with the id of its correction."""

    changes: dict[str, dict[str, Any]] = {}
    for row in _history(session, map_game_id):
        for key, change in row.replacement_json.items():
            changes.pop(key, None)
            if change is not None:
                changes[key] = {**change, "id": row.id}
    return changes


def change_teams(session: Any, map_game_id: int) -> None:
    """Keep what people said about this map when the other one of its two teams is the scouted one from now on.

    Corrections name the teams by their role and the side of the scouted team, so both turn around."""

    turned = {TARGET: OPPONENT, OPPONENT: TARGET, **dict(zip(SIDES, reversed(SIDES)))}

    def turn(value: Any, name: str = "") -> Any:
        if isinstance(value, Mapping):
            return {key: turn(one, key) for key, one in value.items()}
        if isinstance(value, (list, tuple)):  # A kill of a confirmed round: its moment, both players and both roles.
            return [turn(one, "killer" if name == "kill" and place < 3 else "kill") for place, one in enumerate(value)]
        return turned.get(value, value) if isinstance(value, str) and name not in ("killer", "victim", "others") else value

    if changes := changes_for(session, map_game_id):
        last = _history(session, map_game_id)[-1]
        session.add(GroundTruthCorrection(
            correction_kind=READING_CORRECTION, map_game_id=map_game_id, target_type=last.target_type, target_id=last.target_id,
            reason="The other team is the scouted one now.", reviewer=last.reviewer, stale_stage_keys=[], supersedes_id=last.id,
            replacement_json={key: turn({name: one for name, one in change.items() if name != "id"}) for key, change in changes.items()}))


def _history(session: Any, map_game_id: int) -> list[GroundTruthCorrection]:
    return list(session.scalars(select(GroundTruthCorrection).where(
        GroundTruthCorrection.map_game_id == map_game_id, GroundTruthCorrection.correction_kind == READING_CORRECTION)
        .order_by(GroundTruthCorrection.id)))


def corrected(rows: Sequence[Row], changes: Changes, *, target_key: str, opponent_key: str | None,
              record_shown: bool = True) -> Corrected:
    """The saved rounds of one map as people corrected them. What fits nothing, or two things, is in lost and not used.

    record_shown is False for a map whose comparison with the official record the report leaves out."""

    result = [{**row, "record_shown": record_shown, "observations": list(row["observations"]), "critical_ambiguities": list(row["critical_ambiguities"])}
              for row in rows]
    place = {id(row): copy for row, copy in zip(rows, result)}
    keys = {TARGET: target_key, OPPONENT: opponent_key or OPPONENT}
    lost: dict[str, str] = {}
    doubtful: dict[str, str] = {}
    found: dict[str, tuple[Row | None, Row | None]] = {}
    in_doubt: dict[str, list[Row]] = {}
    for key, change in changes.items():
        try:
            found[key] = find(key, rows, around=change.get("around"), victim=change.get("victim"))
        except Unclear as error:
            in_doubt[key] = error.rows
    # Two corrections that now name one round or kill: nothing says which of them is about it.
    owners: dict[int, list[str]] = {}
    for key, (row, kill) in found.items():
        if (one := row if moment(key).kind == "round" else kill) is not None:
            owners.setdefault(id(one), []).append(key)
    for same in owners.values():
        if len(same) > 1:
            in_doubt.update({key: [found.pop(key)[0]] for key in same})

    for key, unclear in in_doubt.items():
        kind, ms = moment(key)[:2]
        lost[key] = f"Your correction at {clock_text(ms)} no longer fits one {kind}. Check it again."
        for row in unclear:
            _doubt(place[id(row)], kind, changes[key], lost[key])
    for key, (row, kill) in found.items():
        change, (kind, ms) = changes[key], moment(key)[:2]
        if row is None:
            lost[key] = (f"Your correction at {clock_text(ms)} is not used, because the app no longer reads a round there. "
                         "Check it again.")
        elif kind == "round":
            _change_round(place[id(row)], key, change, keys)
        else:
            _change_kill(place[id(row)], key, change, kill)
            if kill is None and change.get("read"):
                doubtful[key] = (f"The app no longer reads the kill at {clock_text(ms)}, so only your correction says it. "
                                 "Check it again.")
            elif kill is None and not change.get("rejected") and (twice := _maybe_the_same(place[id(row)], change)):
                doubtful[key] = (f"You added a kill at {clock_text(ms)}, and the report has another one at "
                                 f"{clock_text(twice['timestamp_ms'])} that can be the same kill. If both are right, save your "
                                 "correction once more.")
            elif kill is not None and _another(kill, change, rows):
                doubtful[key] = (f"Your correction at {clock_text(ms)} is on the kill at {clock_text(kill['timestamp_ms'])} "
                                 "now, but the app reads other names there than before. Check it again.")
    for key, (row, _kill) in found.items():
        if row is None or not (said := changes[key].get("first")):
            continue
        copy = place[id(row)]
        if (first := _still_first(copy, said)) is not None:
            copy["first"] = first["id"]
        else:
            lost[key] = first_in_doubt(key)
    # Last, because a person confirmed the round with every other correction in it.
    for key, (row, _kill) in found.items():
        if row is None or not changes[key].get("complete"):
            continue
        copy = place[id(row)]
        if _same(changes[key]["shown"], _shown(copy, target_key)) and not _doubted(copy):
            copy["person"] = {**copy.get("person", {}), "complete": True}
            # Whoever says that the round is right also says this of the winner and the side shown.
            copy["confirmed"] = {"winner": _winner(copy), "side": copy["side"]}
        else:
            lost[key] = both_in_doubt(key) if key in lost else (
                f"Your correction at {clock_text(moment(key).ms)}, that the round is right and no kill is missing, is "
                "no longer used, because the round now shows something else. Check it again.")
    return Corrected(result, lost, doubtful)


def first_in_doubt(key: str) -> str:
    """What to tell a person when only their word about the first kill of this round is not used."""

    return (f"Your correction at {clock_text(moment(key).ms)}, which kill came first, is no longer used, because the round now "
            "shows something else. Check it again.")


def both_in_doubt(key: str) -> str:
    """The same when their word that the round is right is not used either."""

    return (f"Your correction at {clock_text(moment(key).ms)}, that the round is right and no kill is missing, and which kill came "
            "first, is no longer used, because the round now shows something else. Check it again.")


def _near_the_first(row: Row) -> list[Row]:
    """The kills of a round that can have been its first one, if their times are as late as a time can be."""

    kills = kills_of(row)
    return [kill for kill in kills if kill["timestamp_ms"] - LOOK_BACK_MS <= kills[0]["timestamp_ms"]]


def _still_first(row: Row, said: Row) -> Row | None:
    """The kill that a person called the first one, while the round shows the same kills to choose from."""

    name = lambda kill: json.dumps([kill[1:], kill[0]])
    before = sorted([said["kill"], *said["others"]], key=name)
    now = sorted(((_line(kill), kill) for kill in _near_the_first(row)), key=lambda item: name(item[0]))
    if len(before) != len(now) or any(
            old[1:] != new[1:] or abs(old[0] - new[0]) > SAME_KILL_MS for old, (new, _kill) in zip(before, now)):
        return None
    return now[before.index(said["kill"])][1]


def _line(kill: Row) -> list[Any]:
    return [kill["timestamp_ms"], *_values(kill).values()]


def _maybe_the_same(row: Row, change: Row) -> Row | None:
    """Another kill of this round that can be the one a person added: with the same victim, as few players are brought back,
    or read now within a few seconds and not when the person looked. Who saves it again (sure) has seen the ones of then."""

    victim, ms = (change.get("victim") or "").casefold(), change["around"]["ms"]
    before = [(at, (name or "").casefold()) for at, name in change["around"]["others"]]
    for kill in kills_of(row):
        name, at = (_values(kill)["victim"] or "").casefold(), kill["timestamp_ms"]
        known = any(name == other and abs(at - when) <= SAME_KILL_MS for when, other in before)
        if "correction_id" not in kill and (
                victim and name == victim and not (known and change.get("sure")) or abs(at - ms) <= LOOK_BACK_MS and not known):
            return kill
    return None


def _another(kill: Row, change: Row, rows: Sequence[Row]) -> bool:
    """Whether the kill that a correction was found for can be another one, whose victim got the same name."""

    values, plain = _values(kill), lambda name: (name or "").casefold()
    if all(plain(change[name]) == plain(values[name]) for name in _KILL_VALUES if name in change) and not change.get("rejected"):
        return False  # The app reads it as the person said, so there is nothing to ask.
    before, now = plain((change.get("read") or {}).get("killer")), plain(values["killer"])
    return bool(before and now and before != now) or newcomers(kill, rows, change["around"])


def state_of(row: Row) -> str:
    """Names what is shown for a round, with its corrections. A page sends it back to say what the person saw."""

    seen = [_winner(row), row["side"], row.get("correction_id"), bool((row.get("person") or {}).get("complete")),
            [[kill["timestamp_ms"], *_values(kill).values(), kill.get("correction_id")] for kill in kills_of(row)],
            [kill["correction_id"] for kill in row.get("rejected_kills", ())],
            (row["record_shown"] and row.get("official") or {}).get("differences") or []]
    return hashlib.sha256(json.dumps(seen).encode()).hexdigest()[:16]


def with_side(state: str, side: str) -> str:
    """The state of a round that shows a side which is not in its own row: from its half or the record."""

    return f"{state}{_WITH_SIDE}{side}"


def side_in(state: str) -> str:
    return state.partition(_WITH_SIDE)[2]


def _change_round(row: dict[str, Any], key: str, change: Row, keys: Mapping[str, str]) -> None:
    values = {"winner": keys.get(change.get("winner")), "side": change.get("side")}
    said = {name: row[name] for name, value in values.items() if value is not None}
    row.update({name: values[name] for name in said}, key=key, correction_id=change["id"])
    if said:
        row["person"] = said


def _change_kill(row: dict[str, Any], key: str, change: Row, kill: Row | None) -> None:
    if change.get("rejected"):
        gone = _values(kill) if kill else change.get("read") or change
        row.setdefault("rejected_kills", []).append({
            "key": key, "correction_id": change["id"], "time_ms": kill["timestamp_ms"] if kill else change["around"]["ms"],
            "killer": gone.get("killer"), "victim": gone.get("victim")})
        row["observations"] = [item for item in row["observations"] if item is not kill]
        return
    said = {name: change[name] for name in _KILL_VALUES if name in change}
    if kill is None:
        # The app never read this kill, or does not read it anymore. What the person saw stays.
        read = change.get("read") or {}
        kill = {
            "id": hashlib.sha256(f"{READING_CORRECTION}:{row['context']['map_game_id']}:{key}".encode()).hexdigest(),
            "timestamp_ms": change["around"]["ms"], "map_game_id": row["context"]["map_game_id"],
            "evidence_ids": [change["clip"]] if "clip" in change else list(change["evidence_ids"]),
            "attributes": {"vision_kind": "kill", "vision_value": read},
            # No reading has it, so its clip is only named here.
            "only_said": True,
        }
        row["observations"].append(kill)
    values = kill["attributes"]["vision_value"]
    changed = {**kill, "key": key, "person": True, "correction_id": change["id"], "read": _values(kill),
               "round_number": row["number"], "attributes": {**kill["attributes"], "vision_value": {**values, **said}}}
    if "player" in kill or "clip" in change:
        changed["player"] = changed["attributes"]["vision_value"].get("killer")
    row["observations"] = [changed if item is kill else item for item in row["observations"]]


def _doubt(row: dict[str, Any], kind: str, change: Row, text: str) -> None:
    """Leave unknown what the correction was about, because the reading and the person may both be wrong here."""

    # Kills are in doubt from the start of the round. For a round, only what the person had changed is.
    since_ms = row["start_ms"] if kind == "kill" else row["end_ms"]
    row["critical_ambiguities"].append({"code": UNCLEAR, "message": text, "start_ms": since_ms,
                                        "end_ms": max(since_ms + 1, row["end_ms"]), "round_number": row["number"]})
    for name in ("winner", "side"):
        if kind == "round" and name in change:
            row[name] = None


def _doubted(row: Row) -> bool:
    return any(gap["code"] == UNCLEAR for gap in row["critical_ambiguities"])


def _values(kill: Row) -> dict[str, Any]:
    value = kill["attributes"]["vision_value"]
    return {name: value.get(name) for name in _KILL_VALUES}


def _winner(row: Row) -> str | None:
    """The one that a report shows. Where the app read none, it is from the official record."""

    return row["winner"] or (row["record_shown"] and (row.get("official") or {}).get("winner") or None)


def _shown(row: Row, target_key: str) -> dict[str, Any]:
    winner = _winner(row)
    return {"winner": winner and (TARGET if winner.casefold() == target_key.casefold() else OPPONENT), "side": row["side"],
            "kills": [_line(kill) for kill in kills_of(row)]}


def _same(before: Row, now: Row) -> bool:
    """Whether a round shows what the person confirmed. A kill may have moved a little."""

    return (before["winner"], before["side"], [kill[1:] for kill in before["kills"]]) == (
        now["winner"], now["side"], [kill[1:] for kill in now["kills"]]) and all(
        abs(old[0] - new[0]) <= SAME_KILL_MS for old, new in zip(before["kills"], now["kills"]))


def correct_reading(
    store: WayfinderStore, *, map_game_id: int, key: str, change: Mapping[str, Any] | None, author: str, reason: str,
    teams_of: Callable[[Any, MapGame], tuple[str, str | None, Mapping[str, str], bool]], cut_clip: Callable[[MapGame, int, int, int], str],
    saw: str | None = None, from_page: bool = False,
    round_shown: Callable[[MapGame], Mapping[str, Any]],
) -> int | None:
    """Save what a person changed about one round or kill that the app read, or take that back with None.

    Returns the id of the correction, or None when there was nothing to take back. teams_of gives the keys of the Target
    Team and its opponent, and their names by role. cut_clip makes a clip of a moment within a round. A page also sends what it showed of the round
    (state_of), so that nobody replaces or confirms what they have not seen. round_shown gives the round as the report shows it
    now, or nothing: with a side that it got from somewhere else (with_side), and with the kills that can have been first.
    """
    author, reason, named = author.strip(), reason.strip(), moment(key)
    saw, _mark, side_seen = (saw or "").partition(_WITH_SIDE)
    saw = saw or None
    if not author or not reason:
        raise ValueError("Say who you are and why you change this.")
    if len(author) > _AUTHOR_LENGTH or len(reason) > _REASON_LENGTH:
        raise ValueError(f"Your name can have {_AUTHOR_LENGTH} characters and the reason {_REASON_LENGTH:,}.")
    if not author.isprintable() or any("\ud800" <= sign <= "\udfff" or sign == "\0" for sign in reason):
        raise ValueError("Your name or the reason has a character that cannot be shown.")
    for _attempt in range(5):
        with store.session() as session:
            game = session.get(MapGame, map_game_id)
            if game is None:
                raise ValueError("This map is no longer saved. Reload the page.")
            rows, published = _published_rows(session, game)
            changes, latest = changes_for(session, map_game_id), _latest(session, map_game_id)
            leaf = next((row for row in reversed(_history(session, map_game_id)) if key in row.replacement_json), None)
            target_key, opponent_key, names, record_shown = teams_of(session, game)
            change = None if change is None else _checked(named, change, names)
            source_id = game.series.segment.source_id
            lay = lambda all_changes: corrected(
                rows, all_changes, target_key=target_key, opponent_key=opponent_key, record_shown=record_shown)
            if from_page:
                about_the_round = any((change or {}).get(name) for name in ("complete", "first"))
                _refuse_unseen(lay(changes).rows, changes, named, key, saw, about_the_round, session, names)
                if (change or {}).get("complete"):
                    if side_seen != side_in(round_shown(game).get("state", "")):
                        raise ValueError(_CHANGED)
                    # Whoever confirms the round says this side too, also when the page did not send it.
                    change = {**({"side": side_seen} if side_seen else {}), **change}
            if (change or {}).get("first"):
                now = round_shown(game)
                if change["first"] not in now.get("can_be_first", ()):
                    # A round that the report does not show any more says nothing about its kills.
                    raise ValueError(_NOT_FIRST if now else _CHANGED)
            if change is None or not any(value is not None for value in change.values()):
                # Taking back what nobody said leaves everything as it is.
                if not (set(changes.get(key, ())) & set(_FIELDS[named.kind] if change is None else change)):
                    return None
            if change is None:
                saved = None
            else:
                clip_of = lambda row: cut_clip(game, named.ms, row["start_ms"], row["end_ms"])
                saved = _to_save(rows, changes, key, named, change, lay, target_key, clip_of)

        def validate(session: Any) -> None:
            if (_latest(session, map_game_id), _published_rows(session, session.get(MapGame, map_game_id))[1]) != (
                    latest, published):
                raise _Outdated

        try:
            return store.apply_correction(
                correction_kind=READING_CORRECTION, map_game_id=map_game_id, target_type="sources", target_id=source_id,
                replacement_json={key: saved}, reason=reason, reviewer=author, stale_stage_keys=(),
                supersedes_id=leaf.id if leaf else None, validate=validate).id
        except _Outdated:
            continue
    raise ValueError("This map is changing right now. Try again in a moment.")


class _Outdated(Exception):
    """Something was saved about the map after it was read here."""


def _latest(session: Any, map_game_id: int) -> int:
    return max((row.id for row in _history(session, map_game_id)), default=0)


def _published_rows(session: Any, game: MapGame) -> tuple[list[Row], int | None]:
    """The rounds that the app read on this map, in the analysis that reports show, and the id of its file."""

    publication = session.scalar(select(SourcePublication).where(
        SourcePublication.source_id == game.series.segment.source_id,
        SourcePublication.target_team == game.series.target_team.casefold(),
        SourcePublication.meta_window_id == str(game.metadata_json.get("meta_window_id", ""))))
    analysis = _published_analysis(session, publication) if publication else None
    rows = (analysis or {}).get("machine_read_rounds")
    return ([row for row in rows if str(row["context"]["map_game_id"]) == str(game.id)] if isinstance(rows, list) else [],
            publication and publication.result_artifact_id)


def _refuse_unseen(rows: Sequence[Row], changes: Changes, named: Moment, key: str, saw: str | None, complete: bool,
                   session: Any, names: Mapping[str, str]) -> None:
    """Refuse a change by somebody whose page did not show what is there now. complete: it is about the round as a whole."""

    row = next((row for row in rows if key in (
        round_key(row), *map(kill_key, kills_of(row)), *(kill["key"] for kill in row.get("rejected_kills", ())))), None) or next(
        (row for row in rows if row["start_ms"] <= named.ms < row["end_ms"]), None)
    # A correction that has no round anymore is shown by itself, with its id.
    shown = {state_of(row)} if row else set()
    if key in changes and not complete:
        shown.add(str(changes[key]["id"]))
    if saw in shown or not shown or saw is None and key not in changes and not complete:
        return
    if key in changes and (saved := session.get(GroundTruthCorrection, changes[key]["id"])):
        raise ValueError(f"{saved.reviewer} already corrected this: {_in_words(changes[key], names)}. Reload the page to change it.")
    raise ValueError(_CHANGED)


def _in_words(change: Row, teams: Mapping[str, str]) -> str:
    if change.get("rejected"):
        return "this kill did not happen"
    fields = {"winner": "winner", "side": "side", "killer": "killer", "victim": "victim", "killer_role": "killer's team",
             "victim_role": "victim's team"}
    parts = [f"{name} {teams.get(change[field], change[field])}" for field, name in fields.items() if field in change]
    if first := change.get("first"):
        parts.append(f"first kill by {first['kill'][1] or 'an unknown player'}")
    return ", ".join([*parts, *(["the round is right and complete"] if change.get("complete") else [])])


def _checked(named: Moment, change: Mapping[str, Any], teams: Mapping[str, str]) -> dict[str, Any]:
    allowed = _FIELDS[named.kind]
    if not isinstance(change, Mapping) or not change or not set(change) <= set(allowed):
        raise ValueError("For a round, you can change the winner or the side, or say that it is complete or which kill came first." if named.kind == "round"
                         else "For a kill, you can change the two names and their teams, or say that it did not happen.")
    for name, value in change.items():
        if value is None:
            continue
        if name in ("winner", "killer_role", "victim_role") and value not in ROLES:
            raise ValueError(f"The team must be {teams[TARGET]} or {teams[OPPONENT]}.")
        if name == "side" and value not in SIDES:
            raise ValueError("The side must be attack or defense.")
        if name in ("killer", "victim") and not (isinstance(value, str) and 0 < len(value.strip()) <= _NAME_LENGTH):
            raise ValueError(f"A player's name must have 1 to {_NAME_LENGTH} characters.")
        if name in ("killer", "victim") and not value.strip().isprintable():
            raise ValueError("A player's name can only have letters, digits and signs that can be shown.")
        if name == "first" and not (isinstance(value, str) and 0 < len(value) <= _KEY_LENGTH):
            raise ValueError("Say which kill of the round came first.")
        if name in ("complete", "rejected") and value is not True:
            raise ValueError("This can only be said or taken back.")
    return {name: value.strip() if name in ("killer", "victim") and value else value for name, value in change.items()}


def _to_save(rows: Sequence[Row], changes: Changes, key: str, named: Moment, change: Mapping[str, Any],
             lay: Callable[[Changes], Corrected], target_key: str, clip_of: Callable[[Row], str]) -> dict[str, Any] | None:
    """What to save for this key: the new values over the ones a person gave before, with what finds them again."""

    before = changes.get(key, {})
    values = {name: before[name] for name in _FIELDS[named.kind] if name in before}
    if set(change) & {"killer", "victim"} and "rejected" not in change:
        values.pop("rejected", None)
    values = {name: value for name, value in {**values, **change}.items() if value is not None}
    if not values:
        return None
    try:
        row, kill = find(key, rows, around=before.get("around"), victim=before.get("victim"))
    except Unclear:
        raise ValueError(f"This fits more than one {named.kind} at {clock_text(named.ms)}. Take the old correction back if there "
                         "is one, and correct what the report shows now." ) from None
    if row is None:
        raise ValueError(f"The app reads no round at {clock_text(named.ms)}.")
    kept = {name: before[name] for name in ("around", "read", "evidence_ids", "clip", "shown") if name in before}
    others = {name: value for name, value in changes.items() if name != key}
    if named.kind == "round":
        saved = {**kept, **values, "around": surroundings(key, rows, row)}
        laid = lay({**others, key: {**saved, "complete": False, "first": None, "id": 0}})
        now = laid.rows[next(index for index, each in enumerate(rows) if each is row)]
        if key in laid.lost or _doubted(now) and change.get("complete"):
            raise ValueError("Another correction of this round has to be checked first. The report says which.")
        if change.get("complete"):
            saved["shown"] = _shown(now, target_key)
        if change.get("first"):
            saved["first"] = _called_first(now, change["first"])
        return saved
    if kill is not None:
        saved = {**kept, **values, "around": surroundings(key, rows, row, kill), "read": dict(kill["attributes"]["vision_value"]),
                 "evidence_ids": list(kill["evidence_ids"])}
    elif before and not values.get("rejected"):
        # The app does not read it anymore, so from now on this kill is the person's own.
        kept["around"] = surroundings(key, rows, row)
        saved = {**{name: value for name, value in kept.pop("read", {}).items() if name in _KILL_VALUES}, **kept, **values,
                 "sure": True}
    elif before:
        saved = {**kept, **values}
    else:
        saved = _missed_kill(rows, key, named, values, row, lay(others).rows)
    if key in lay({**others, key: {**saved, "id": 0}}).lost:
        raise ValueError("This kill already has another correction. Reload the page and change that one.")
    if kill is None and not before:
        saved["clip"] = clip_of(row)
    return saved


def _called_first(row: Row, key: str) -> dict[str, Any]:
    kills = _near_the_first(row)
    first = [kill for kill in kills if kill_key(kill) == key]
    if len(first) != 1:
        raise ValueError(_NOT_FIRST)
    return {"kill": _line(first[0]), "others": [_line(kill) for kill in kills if kill is not first[0]]}


def _missed_kill(rows: Sequence[Row], key: str, named: Moment, values: dict[str, Any], row: Row,
                 shown: Iterable[Row]) -> dict[str, Any]:
    if named.victim or values.get("rejected"):
        raise ValueError(f"The app reads no such kill at {clock_text(named.ms)}. Reload the page.")
    if not {"killer", "victim", "killer_role", "victim_role"} <= set(values):
        raise ValueError("For a kill that the app missed, give both names and both teams.")
    victim = values["victim"].casefold()
    if any(abs(kill["timestamp_ms"] - named.ms) <= SAME_KILL_MS and (_values(kill)["victim"] or "").casefold() == victim
           for each in shown for kill in kills_of(each)):
        raise ValueError(f"The report already has this kill of {values['victim']}. Correct that one.")
    return {**values, "around": surroundings(key, rows, row), "clip": ""}
