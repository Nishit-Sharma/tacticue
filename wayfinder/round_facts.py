"""What is known about each Round that the app read, and what is not.

The rows of a saved analysis go in, one RoundFact for each comes out. Nothing here reads a database, a file or a page.
Every fact comes from its best source: a person, then the official record, then the app's own reading.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Protocol, Sequence

from .extraction.killfeed_onset import LOOK_BACK_MS
from .extraction.vision import moment_text
from .notices import NoticeKind
from .official_match import _HIDDEN_PLAY, _plain
from .scoreboard_rounds import KILLS_MISSING

TARGET, OPPONENT = "target_team", "opponent"
SIDES = ("attack", "defense")
# What KILLS_MISSING says: kills in the two seconds before a gap may be missing too.
BEFORE_GAP_MS = 2_000
# In the notice for a whole map whose kill times are only those of the first picture that could be read.
LESS_EXACT = "kill times are less exact"

NO_WINNER = "its winner is unknown"
NO_SIDE = "its side is unknown"
CORRECTION_IN_DOUBT = "a correction of it is in doubt"
NO_KILL = "no kill was read"
NO_NAME = "the first killer's name could not be read"
NO_TEAM = "the first killer's team is unknown"
NOT_A_KILL = "the first death was not a kill by the other team"
NOT_CERTAIN = "it is not certain that the first kill was one"
SAME_MOMENT = "two kills came at the same moment"
AFTER_THE_END = "the first kill that was read came after the round was decided"
LATE_TIME = "the time of a kill is not exact, so another one may have been first"
LATE_CONFIRMED = "a person confirmed the kills, but one of them may be late, so the order is not certain"
KILLS_DIFFER = "its kills differ from the official record"
KILL_MISSING = "a kill may be missing"
DIFFERS = "it differs from the official record"
RECORDINGS_DIFFER = "two recordings of it disagree"
PLANTS_DIFFER = "two recordings of it disagree about the Spike"
NEVER_SHOWN = "the scoreboard never shows it"
OTHER_MATCH = "its winner came from a match that no longer counts for this map"
HIDDEN_START = "its start is hidden"
HIDDEN_PLAY = "part of the play is hidden"
NOT_READ = "part of it could not be read"

# Where the side of a round comes from.
PERSON, RECORD, READING, HALF = "person", "record", "reading", "half"
HALF_ROUNDS = 12
# So many other rounds of a half must have been read on one side to know the side of the whole half. One alone can be a
# misreading. Two are enough when the other half was read on the other side. Without that, two misreadings could agree, so
# one more is needed. What a person or the record says is enough by itself.
AGREEING_ROUNDS = 2
AGREEING_ROUNDS_ALONE = 3
_UNCLEAR = "correction_unclear"

# Notices that say nothing about a missing kill. Every other one, and one of a kind that is not known here, does.
_NO_KILL_MISSING = {kind.value for kind in (
    NoticeKind.ROUND_RESTARTED, NoticeKind.WINNER_UNKNOWN, NoticeKind.SIDE_UNKNOWN, NoticeKind.SCORE_WITHOUT_TEAMS,
    NoticeKind.MAY_HAVE_COME_BACK, NoticeKind.KILL_TIME_LATE, NoticeKind.OFFICIAL_WINNER, NoticeKind.OFFICIAL_SCORE,
)} | {"round_without_clip"}
_REASONS = {
    NoticeKind.ROW_UNREAD.value: "a kill line could not be read",
    NoticeKind.ROW_LEFT_OUT.value: "a kill line was left out",
    NoticeKind.WITHOUT_CLIP.value: "a kill line was left out",
    NoticeKind.TEAMMATES_IN_ROW.value: "a kill line shows two teammates",
    NoticeKind.TEXT_FAILED.value: "text recognition failed on part of the killfeed",
    NoticeKind.START_UNKNOWN.value: HIDDEN_START,
    **{kind.value: HIDDEN_PLAY for kind in (
        NoticeKind.ROUND_NOT_SHOWN, NoticeKind.PLAY_NOT_SHOWN, NoticeKind.END_UNKNOWN, NoticeKind.AFTER_END,
        NoticeKind.VIEW_INTERRUPTED)},
    _UNCLEAR: "a correction of it fits more than one kill",
}


class Said(Protocol):
    """A saved notice of the map. The times are None when it does not say when."""

    kind: str | None
    round_number: int | None
    body: str
    since_ms: int | None
    until_ms: int | None


@dataclass(frozen=True)
class Kill:
    key: str
    id: str
    time_ms: int
    killer: str | None
    victim: str | None
    killer_role: str | None
    victim_role: str | None
    # False while somebody still has to check whether it was a kill.
    certain: bool = True
    cause: str = "kill"  # or "spike" or "other"
    evidence_ids: tuple[str, ...] = ()
    # False when it can have happened some seconds earlier. Nobody can correct a time, so it stays that way.
    exact: bool = True


@dataclass(frozen=True)
class Spike:
    """What the pictures show about the Spike in one round. Nobody corrects it, and no record is held against it."""

    planted: bool | None
    # In the recording, as the times of the kills.
    plant_ms: int | None = None
    site: str | None = None
    ending: str | None = None  # "elimination", "defuse", "detonation" or "time"
    # Why planted, time, site or ending is not known, where it is not that the app could not tell.
    unknown: Mapping[str, str] = field(default_factory=dict, hash=False)


@dataclass(frozen=True)
class RoundFact:
    key: str
    map_game_id: str
    # The same map in every recording of its series.
    map_key: Any
    official_map: str
    number: int
    # Whether the Target Team won.
    won: bool | None
    side: str | None
    live_start_ms: int | None
    # When the round was decided.
    end_ms: int | None
    # In order of time.
    kills: tuple[Kill, ...]
    # Every kill before this moment is in kills. None: no kill is missing.
    kills_known_until_ms: int | None
    # Why the winner, the side or the first_kill is not known.
    unknown: Mapping[str, str] = field(default_factory=dict)
    # A clip of the round, or None. A round without one is never counted.
    clip: str | None = None
    # Where the best source and another one differ, in words, for the winner, the side and the first_kill.
    notes: Mapping[str, str] = field(default_factory=dict)
    # A person said that this round is right and complete.
    reviewed: bool = False
    # Whether winner, side and kills are those of the official record. None: not compared, or not all of it.
    agrees: bool | None = None
    # What a person said: winner, side or kills.
    by_person: frozenset[str] = frozenset()
    # PERSON, RECORD, READING or HALF, or None without a side.
    side_from: str | None = None
    # The side that was read, where the round is not believed because it differs from a record that is gone.
    side_not_believed: str | None = None
    # The id of the kill that a person called the first one. Its time can still be later than that of another kill.
    first_said: str | None = None
    # A person called a kill the first one that cannot have been it, by the times that are read now. It is not used.
    first_in_doubt: bool = False
    # The keys of the kills that can have been first, and whether only a person can say which one was.
    can_be_first: tuple[str, ...] = ()
    asks_first: bool = False
    # None: this round was never read for the Spike.
    spike: Spike | None = None

    @property
    def first_kill(self) -> Kill | None:
        if "first_kill" in self.unknown:
            return None
        return next((kill for kill in self.kills if kill.id == self.first_said), self.kills[0])


def round_key(row: Mapping[str, Any]) -> str:
    """What a correction calls this round: a moment in the middle of it, so that it is found after another reading."""

    return row.get("key") or f"round:{(row['start_ms'] + row['end_ms']) // 2}"


def kill_key(observation: Mapping[str, Any]) -> str:
    victim = observation["attributes"]["vision_value"].get("victim") or ""
    return observation.get("key") or f"kill:{observation['timestamp_ms']}:{victim}"


def round_facts(rows: Iterable[Mapping[str, Any]], *, said: Iterable[Said], record: Mapping[str, Any] | None, target_key: str,
                opponent_key: str | None, map_key: Any = None, official_map: str | None = None) -> list[RoundFact]:
    """The facts of one map's rounds, from the rows saved as machine_read_rounds.

    record is the official map with its rounds, and says in kills_compared whether its kills can be held against these.
    Without it, a comparison that is saved with a row can only leave the round out: its match no longer counts for this map.
    A row that a person corrected has the new values, and in person what the app had read: {"winner": ..., "side": ...}
    for what was changed, and "complete" when the person said that the round is right. Then confirmed has the winner and the
    side that they were shown. A kill that a person changed or
    added has a true person in its observation, and first is the id of the kill that they called the first one. A key in the row or the observation stays what it is.
    """

    about = defaultdict(list)
    for notice in said:
        about[notice.round_number].append(notice)
    vague = [notice.body for notice in about[None] if LESS_EXACT in notice.body]
    return [_fact(row, about[row["number"]], vague, record, target_key.casefold(), opponent_key and opponent_key.casefold(),
                  map_key, official_map) for row in rows]


def _fact(row: Mapping[str, Any], said: Sequence[Said], vague: Sequence[str], record: Mapping[str, Any] | None, target: str,
          opponent: str | None, map_key: Any, official_map: str | None) -> RoundFact:
    number, context, person = row["number"], row["context"], row.get("person") or {}
    # What a person was shown and called right, beside what they changed.
    confirmed = {name: value for name, value in (row.get("confirmed") or {}).items() if value}
    said_by_person = {*person, *confirmed} - {"complete"}
    played = _recorded(record, number, target)
    compared_before = row.get("official") or {}
    # Why neither the app nor the record can be believed about this round.
    refused = ""
    if any(gap["code"] == NoticeKind.ROUND_NOT_SHOWN.value for gap in row["critical_ambiguities"]):
        refused = NEVER_SHOWN
    elif record is not None and played is None:
        refused = f"the official record has only {len(record['rounds'])} rounds"
    elif record is None and not _settled(compared_before.get("differences") or (), {*person, *confirmed}):
        refused = DIFFERS  # Without the record itself, nothing says what the difference means.
    unknown: dict[str, str] = {}
    notes: dict[str, str] = {}

    read = (row["winner"] or confirmed.get("winner") or "").casefold() or None
    recorded = played and played["winner"]
    winner = read if "winner" in said_by_person else None if refused else recorded or read
    won = True if winner == target else False if winner and opponent in (None, winner) else None
    if won is None:
        filled = record is None and not read and compared_before.get("winner")
        unknown["winner"] = refused or (OTHER_MATCH if filled else NO_WINNER)
    if read and recorded and read != recorded:
        notes["winner"] = _winner_note("winner" in said_by_person, number, _names(record), read, recorded)

    read = row["side"] if row["side"] in SIDES else None
    recorded = played and played["side"]
    side = read if "side" in said_by_person else None if refused else recorded or read
    if side is None:
        # Only a doubtful correction of the round itself, which is saved from the end of the round on. One of a kill says
        # nothing about the side.
        in_doubt = any(gap["code"] == _UNCLEAR and gap["start_ms"] >= row["end_ms"] for gap in row["critical_ambiguities"])
        unknown["side"] = refused or (CORRECTION_IN_DOUBT if in_doubt else NO_SIDE)
    side_from = None if side is None else PERSON if "side" in said_by_person else RECORD if recorded else READING
    if read and recorded and read != recorded:
        notes["side"] = _side_note("side" in said_by_person, number, read, recorded)

    seen = [item for item in row["observations"] if item["attributes"].get("vision_kind") == "kill"]
    corrected = {item["id"] for item in seen if item.get("person")}
    kills = _kills(seen, _bodies(said, NoticeKind.MAY_HAVE_COME_BACK), corrected)
    not_exact = [*_bodies(said, NoticeKind.KILL_TIME_LATE), *vague]
    late_ids = {kill.id for text in not_exact for kill in _named_late(kills, text)}
    kills = tuple(replace(kill, exact=kill.id not in late_ids) for kill in kills)
    complete = bool(person.get("complete"))
    compared = played is not None and record.get("kills_compared", True) and bool(kills)
    same = compared and _same_kills(kills, corrected, played)
    only_hidden = compared and _only_hidden(kills, row, played)
    # A name that could not be read looks like a missing kill too. Without the record, only the names can tell.
    fewer = (only_hidden and len(kills) < _official(played, "deaths").total() if compared else
             bool(compared_before.get("unread")) and all(kill.killer and kill.victim for kill in kills))
    exact = same and not _uneven(kills, played)
    # From when on a kill can be missing, and from when on the order is not certain. Each with the reason.
    missing: list[tuple[int, str]] = []
    if same or complete:
        # Whoever says that no kill is missing also says that each of these is one.
        kills = tuple(replace(kill, certain=True) for kill in kills)
    if not complete:
        if refused or compared and not same or record is None and compared_before.get("unread"):
            missing, late = [(0, refused or (KILL_MISSING if fewer else KILLS_DIFFER))], []
        else:
            missing, late = [] if same else _missing(row, said), _late(kills)
    else:  # A person says that every kill is there, not when each one happened: nobody can correct a time.
        late = _out_of_order(kills, row["resolution_ms"])
    possible = _can_be_first(kills)
    called_first = next((kill for kill in kills if kill.id == row.get("first")), None)
    first_said = called_first if called_first in possible else None
    earliest = lambda found: min(found, key=lambda item: item[0], default=(None, ""))
    until, why = earliest([*missing, *late])
    # Whoever says which kill came first settles the order of that one. A kill that is missing before it stays missing.
    why_not = lambda first: not complete and refused or _first_kill_unknown(
        kills, *(earliest(missing) if first else (until, why)), row["resolution_ms"], first)
    asks_first = False
    if reason := why_not(first_said):
        unknown["first_kill"] = reason
        asks_first = first_said is None and reason in (LATE_TIME, LATE_CONFIRMED) and not all(map(why_not, possible))
    if compared and not exact and (complete or same):
        notes["first_kill"] = (f"A person {'confirmed' if complete else 'corrected'} the kills of round {number}. They differ "
                               "from the official record, and the person's are counted.")
    differs = refused not in ("", NEVER_SHOWN) or "winner" in notes or "side" in notes or (
        compared and not exact and not only_hidden)
    return RoundFact(
        key=round_key(row), map_game_id=str(context["map_game_id"]),
        map_key=str(context["map_game_id"]) if map_key is None else map_key,
        official_map=official_map or context["official_map"], number=number, won=won, side=side,
        live_start_ms=row["live_start_ms"], end_ms=row["resolution_ms"], kills=kills, kills_known_until_ms=until,
        unknown=unknown, clip=row.get("clip") or next((sha for kill in reversed(kills) for sha in kill.evidence_ids), None),
        notes=notes, reviewed=complete, agrees=False if differs else True if exact else None,
        side_not_believed=row["side"] if refused == DIFFERS and side is None and row["side"] in SIDES else None,
        by_person=frozenset(said_by_person) | ({"kills"} if corrected or complete else set()) | ({"first_kill"} if first_said else set()),
        side_from=side_from, first_said=first_said and first_said.id, first_in_doubt=called_first is not first_said,
        can_be_first=tuple(kill.key for kill in possible), asks_first=asks_first,
    )


def with_sides_of_halves(facts: Iterable[RoundFact]) -> list[RoundFact]:
    """The facts, in the same order, where a round whose side could not be read has the side of the rest of its half.

    A team stays on one side for rounds 1 to 12, and on the other one for rounds 13 to 24. In overtime it changes after every
    round. The recordings of one map are held together, so what one of them shows also counts for the others. A round that a
    person confirmed while its side was unknown gets none, because that was not what they confirmed.
    """

    facts = list(facts)
    numbers = Counter((fact.map_game_id, fact.number) for fact in facts)
    # Two rounds of one recording with one number: nothing says which of them has the wrong one.
    has_number = lambda fact: _half(fact.number) is not None and numbers[fact.map_game_id, fact.number] == 1
    known: dict[tuple[Any, str, int | None], list[RoundFact]] = defaultdict(list)
    for fact in facts:
        if (fact.side or fact.side_not_believed) and has_number(fact):
            known[fact.map_key, fact.official_map, _half(fact.number)].append(fact)
    result = []
    for fact in facts:
        side = None
        if fact.unknown.get("side") == NO_SIDE and not fact.reviewed and has_number(fact):
            half = _half(fact.number)
            side = _side_of_half(fact.number, *(known[fact.map_key, fact.official_map, each] for each in (half, 1 - half)))
        result.append(fact if side is None else replace(
            fact, side=side, side_from=HALF, unknown={name: why for name, why in fact.unknown.items() if name != "side"}))
    return result


def _half(number: int) -> int | None:
    """0 for the first half, 1 for the second one, None for overtime."""

    half = (number - 1) // HALF_ROUNDS
    return half if half in (0, 1) else None


def _side_of_half(number: int, own: Sequence[RoundFact], other: Sequence[RoundFact]) -> str | None:
    """The side of this round, when the known rounds of its half agree and those of the other half do not contradict them."""

    # A reading that is not believed still says that the half is in doubt, and nothing more.
    if len({fact.side or fact.side_not_believed for fact in own}) != 1:
        return None
    own, other = ([fact for fact in half if fact.side] for half in (own, other))
    others = [fact for fact in own if fact.number != number]
    if not others:
        return None
    side = others[0].side
    is_sure = lambda fact: fact.side_from in (PERSON, RECORD)
    # The teams change sides at half time. A single misreading there must not outweigh the rest of that half.
    against = list(filter(is_sure, other)) or other
    sides = Counter(shown for _number, shown in {(fact.number, fact.side) for fact in against})
    same, opposite = sides[side], sides.total() - sides[side]
    enough = AGREEING_ROUNDS if opposite > same else AGREEING_ROUNDS_ALONE
    return side if same <= opposite and (
        any(map(is_sure, others)) or len({fact.number for fact in others}) >= enough) else None


def _settled(differences: Iterable[str], by_person: set[str]) -> bool:
    """Whether a person has said something about all that differs. The words are those of official_match.check_rounds.

    A wrong winner makes the score after the round wrong too, so who gives the winner settles both.
    """

    said = {"winner": "winner" in by_person, "side": "side" in by_person, "kills": "complete" in by_person}
    return all(said["winner" if re.search(r" as the winner, but in | this round, but in ", text) else
                    "side" if text.endswith((" on attack", " on defense")) else "kills"] for text in differences)


def _bodies(said: Iterable[Said], kind: NoticeKind) -> list[str]:
    return [notice.body for notice in said if notice.kind == kind.value]


def _kills(seen: Iterable[Mapping[str, Any]], doubts: Sequence[str], corrected: set[str]) -> tuple[Kill, ...]:
    seen = sorted(seen, key=lambda item: (item["timestamp_ms"], item["id"]))
    doubted = [_named_in(doubt, seen) or {item["id"] for item in seen} for doubt in doubts]
    kills = []
    for item in seen:
        value = item["attributes"]["vision_value"]
        kills.append(Kill(
            key=kill_key(item), id=item["id"], time_ms=item["timestamp_ms"], killer=value.get("killer") or None,
            victim=value.get("victim") or None,
            killer_role=role if (role := value.get("killer_role")) in (TARGET, OPPONENT) else None,
            victim_role=role if (role := value.get("victim_role")) in (TARGET, OPPONENT) else None,
            certain=item["id"] in corrected or not any(item["id"] in ids for ids in doubted),
            cause="spike" if item["attributes"].get("cause") == "spike_detonation" else "other" if value.get("environmental") else "kill",
            evidence_ids=tuple(item["evidence_ids"]),
        ))
    return tuple(kills)


def _named_in(text: str, seen: Iterable[Mapping[str, Any]]) -> set[str]:
    """The kills that a notice gives by their time."""

    return {item["id"] for item in seen if moment_text(item["timestamp_ms"]) in text}


def _missing(row: Mapping[str, Any], said: Sequence[Said]) -> list[tuple[int, str]]:
    """From when on a kill can be missing, and why. A notice that does not say when can be about the first moment."""

    timed = {notice.body: notice.since_ms for notice in said if notice.since_ms is not None}
    gaps = {gap["message"] for gap in row["critical_ambiguities"]}
    codes = {gap["code"] for gap in row["critical_ambiguities"]}
    found = [(gap["code"], timed.get(gap["message"], gap["start_ms"] - BEFORE_GAP_MS * (KILLS_MISSING in gap["message"])))
             for gap in row["critical_ambiguities"]]
    # The gaps are saved as notices too.
    found += [(notice.kind, notice.since_ms or 0) for notice in said if notice.kind not in codes and notice.body not in gaps]
    return [(max(since_ms, 0), _REASONS.get(kind, NOT_READ)) for kind, since_ms in found if kind not in _NO_KILL_MISSING]


def _named_late(kills: Sequence[Kill], text: str) -> Sequence[Kill]:
    """The kills whose time this notice doubts: all of them, when it names none of this round."""

    return [kill for kill in kills if moment_text(kill.time_ms) in text] or kills


def _late(kills: Sequence[Kill]) -> list[tuple[int, str]]:
    """From when on another kill than the first one may have happened, when its time is too late.

    That a person corrected its names does not make its time exact.
    """

    return [(max(kill.time_ms - LOOK_BACK_MS, 0), LATE_TIME) for kill in kills[1:] if not kill.exact]


def _out_of_order(kills: Sequence[Kill], end_ms: int | None) -> list[tuple[int, str]]:
    """From when on the order of kills that are all there is not certain.

    A late kill changes nothing when no other one, and not the end of the round, lies in the time it can have happened in.
    """

    found = []
    for place, kill in enumerate(kills[1:], 1):
        earliest = kill.time_ms - LOOK_BACK_MS
        others = [other.time_ms for at, other in enumerate(kills) if at != place]
        if not kill.exact and (any(earliest <= time <= kill.time_ms for time in others)
                               or end_ms is not None and earliest <= end_ms < kill.time_ms):
            found.append((max(earliest, 0), LATE_CONFIRMED))
    return found


def _can_be_first(kills: Sequence[Kill]) -> list[Kill]:
    """The kills that no other one surely came before, given how late each time can be."""

    found = []
    for place, kill in enumerate(kills):
        earliest = kill.time_ms if kill.exact else kill.time_ms - LOOK_BACK_MS
        if all(earliest <= other.time_ms for at, other in enumerate(kills) if at != place):
            found.append(kill)
    return found


def _first_kill_unknown(kills: Sequence[Kill], until: int | None, why: str, end_ms: int | None,
                        said: Kill | None = None) -> str | None:
    """Why the first kill is not known, or None. said is the one that a person called the first, whatever its time is."""

    if not kills:
        return NO_KILL
    # The one that a person means came no later than this one.
    if until is not None and kills[0].time_ms >= until:
        return why
    first = said or kills[0]
    if said is None and any(kill.time_ms == first.time_ms and _name(kill.killer) != _name(first.killer) for kill in kills):
        return SAME_MOMENT
    if not first.certain:
        return NOT_CERTAIN
    if first.cause != "kill" or first.killer_role is not None and first.killer_role == first.victim_role:
        return NOT_A_KILL
    if not first.killer:
        return NO_NAME
    if first.killer_role is None:
        return NO_TEAM
    # A late kill that a person calls the first one can have happened before the end.
    earliest = first.time_ms - LOOK_BACK_MS if said and not said.exact else first.time_ms
    return AFTER_THE_END if end_ms is not None and earliest > end_ms else None


def _recorded(record: Mapping[str, Any] | None, number: int, target: str) -> dict[str, Any] | None:
    """One round of the official record, with its teams by name."""

    if record is None or not 1 <= number <= len(record["rounds"]):
        return None
    played, keys = record["rounds"][number - 1], [key.casefold() for key in record["team_keys"]]
    side = dict(zip(keys, played["sides"])).get(target)
    return {**played, "winner": keys[played["winner"]], "side": side if side in SIDES else None}


def _names(record: Mapping[str, Any]) -> dict[str, str]:
    return {key.casefold(): name for key, name in zip(record["team_keys"], record["teams"])}


def _winner_note(by_person: bool, number: int, names: Mapping[str, str], read: str, recorded: str) -> str:
    read, recorded = names.get(read, read), names[recorded]
    if by_person:
        return f"A person says that {read} won round {number}. The official record says {recorded}, and {read} is counted."
    return f"The app read {read} as the winner of round {number}. The official record says {recorded}, and that is counted."


def _side_note(by_person: bool, number: int, read: str, recorded: str) -> str:
    if by_person:
        return f"A person puts them on {read} in round {number}. The official record says {recorded}, and {read} is counted."
    return f"The app read them on {read} in round {number}. The official record says {recorded}, and that is counted."


def _counts(kills: Iterable[Kill]) -> dict[str, Counter[str]]:
    kills = list(kills)
    return {"kills": Counter(_plain(kill.killer) for kill in kills if kill.killer),
            "deaths": Counter(_plain(kill.victim) for kill in kills if kill.victim)}


def _uneven(kills: Iterable[Kill], played: Mapping[str, Any]) -> bool:
    """Whether a player has more or fewer kills or deaths than in the official record."""

    return any(count != _official(played, name) for name, count in _counts(kills).items())


def _same_kills(kills: Sequence[Kill], corrected: set[str], played: Mapping[str, Any]) -> bool:
    """Whether as many kills were read as the record has, and only a person's own ones are of other players."""

    all_kills, own = _counts(kills), _counts(kill for kill in kills if kill.id not in corrected)
    return all(all_kills[name].total() == _official(played, name).total() and own[name] <= _official(played, name)
               for name in all_kills)


def _only_hidden(kills: Iterable[Kill], row: Mapping[str, Any], played: Mapping[str, Any]) -> bool:
    """Whether the record has only more kills than were read, in a round that is partly hidden."""

    return any(gap["code"] in _HIDDEN_PLAY for gap in row["critical_ambiguities"]) and all(
        count <= _official(played, name) for name, count in _counts(kills).items())


def _official(played: Mapping[str, Any], name: str) -> Counter[str]:
    return Counter({_plain(player): count for player, count in played[name].items() if count})


def _name(player: str | None) -> str | None:
    return player and player.casefold()


# The start of a round is read to about a second in each recording, so two times of one plant can be this far apart.
_SAME_PLANT_MS = 3_000


def with_spikes(facts: Iterable[RoundFact], shown: Iterable[Mapping[str, Any]]) -> list[RoundFact]:
    """The facts with what was read about the Spike, which stands beside the rounds that a report shows."""

    spikes = {(row["map_game_id"], row["round_number"], row["key"]): row["spike"] for row in shown if row.get("spike")}
    return [replace(fact, spike=_spike(saved)) if (saved := spikes.get((fact.map_game_id, fact.number, fact.key))) else fact
            for fact in facts]


def _spike(saved: Mapping[str, Any]) -> Spike:
    value = lambda name: (saved.get(name) or {}).get("value")
    return Spike(value("planted"), value("plant_ms"), value("site"), value("ending"))


def _merged_spike(base: RoundFact, rows: Sequence[RoundFact]) -> Spike | None:
    """The Spike of a round that several recordings show, with its time as the recording of base has it.

    What only one of them shows is taken from that one. Where they disagree about the plant itself, nothing about it is
    known. Else only what they disagree about is not known.
    """

    read = [row for row in rows if row.spike]
    if not read or read == [base]:
        return base.spike
    values: dict[str, Any] = {}
    unknown: dict[str, str] = {}
    for name in ("planted", "site", "ending"):
        found = {value for row in read if (value := getattr(row.spike, name)) is not None}
        values[name] = next(iter(found)) if len(found) == 1 else None
        if len(found) > 1:
            unknown[name] = PLANTS_DIFFER
    if "planted" in unknown:
        return Spike(None, unknown=unknown)
    # Each recording has times of its own, so a plant is compared by how long after the start of the round it came.
    after = {row.map_game_id: row.spike.plant_ms - row.live_start_ms for row in read
             if row.spike.plant_ms is not None and row.live_start_ms is not None}
    time = base.spike.plant_ms if base.spike else None
    if after and max(after.values()) - min(after.values()) > _SAME_PLANT_MS:
        time, unknown["time"] = None, PLANTS_DIFFER
    elif time is None and after and base.live_start_ms is not None:
        time = base.live_start_ms + min(after.values())
    return Spike(values["planted"], time, values["site"], values["ending"], unknown)


def one_per_round(facts: Iterable[RoundFact]) -> list[RoundFact]:
    """Each round of each map once, also when several recordings show it.

    What only one recording shows is taken from that one. Where two disagree and no person settled it, it is unknown.
    """

    same: dict[tuple[Any, int], list[RoundFact]] = {}
    for fact in facts:
        same.setdefault((fact.map_key, fact.number), []).append(fact)
    return [rows[0] if len(rows) == 1 else _merged(rows) for rows in same.values()]


def _known_until(base: RoundFact, rows: Sequence[RoundFact]) -> int | None:
    """Until when the kills of one recording are known, now that the others have been held against them.

    The recordings have different times, so only the order of the names can be compared.
    """

    until = base.kills_known_until_ms
    if base.reviewed or base.agrees:
        return until
    names = lambda row: [(_name(kill.killer), _name(kill.victim)) for kill in row.kills
                         if row.kills_known_until_ms is None or kill.time_ms < row.kills_known_until_ms]
    own = names(base)
    for row in rows:
        other = names(row)
        # A name that one of them could not read says nothing against the other.
        same = next((place for place, pair in enumerate(zip(own, other)) if any(mine and theirs and mine != theirs for mine, theirs in zip(*pair))),
                    min(len(own), len(other)))
        # Another recording may only stop earlier than this one, and then it does not say that it has every kill.
        if same < len(other) or same < len(own) and row.kills_known_until_ms is None:
            limit = base.kills[same].time_ms if same < len(base.kills) else base.kills[-1].time_ms + 1 if base.kills else 0
            until = limit if until is None else min(until, limit)
    return until


def _merged(rows: Sequence[RoundFact]) -> RoundFact:
    # The kills belong to one recording, as their times do.
    # Those that a person confirmed come first, since the merged round says that it is reviewed.
    base = min(rows, key=lambda row: (row.clip is None, not row.reviewed, "first_kill" in row.unknown, not {"kills", "first_kill"} & row.by_person, row.agrees is not True))
    unknown, notes, values = {}, {}, {}
    for name, by_person, value_of in (
            ("winner", "winner", lambda row: row.won), ("side", "side", lambda row: row.side),
            ("first_kill", "kills", lambda row: (_name(row.first_kill.killer), row.first_kill.killer_role))):
        known = [row for row in rows if name not in row.unknown]
        known = [row for row in known if row.reviewed or {by_person, name} & row.by_person] or known
        if name == "first_kill" and known and base not in known:
            known.append(base)
        found = {value_of(row) for row in known if name not in row.unknown}
        if len(found) == 1 and not (name == "first_kill" and name in base.unknown):
            values[name], = found
            notes.update({name: row.notes[name] for row in known if name in row.notes})
        else:
            unknown[name] = RECORDINGS_DIFFER if len(found) > 1 else base.unknown[name]
    agrees = {row.agrees for row in rows}
    return replace(
        base, won=values.get("winner"), side=values.get("side"), unknown=unknown, notes=notes,
        kills_known_until_ms=0 if unknown.get("first_kill") == RECORDINGS_DIFFER else _known_until(base, rows),
        reviewed=base.reviewed, agrees=False if False in agrees else base.agrees,
        by_person=frozenset().union(*(row.by_person for row in rows)), spike=_merged_spike(base, rows),
    )
