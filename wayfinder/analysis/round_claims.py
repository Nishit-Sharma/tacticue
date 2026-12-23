"""What a report counts from Rounds: rounds won by side and first kills by player, for each map and for all of them.

The words grow with the evidence, and every round that could not be counted is named with its reason.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

from ..round_facts import SIDES, TARGET, RoundFact

COUNT_FROM, COUNT_OUT_OF = 3, 4  # From here on "4 of 6". Below, the rounds are named.
SHARE_OUT_OF = 15  # From here on also a percentage.
NO_CLIP = "it has no clip. Run the recording again"
NAMED_AT_MOST = 6  # With more rounds, a sentence gives their number. The lists beside it have every one.
MOST_UNKNOWN = "Most rounds are unknown."
NOT_EVERY_MAP = "Not every map was read."
OTHER_EVENT = "A map from another event is not counted."


def round_claims(facts: Iterable[RoundFact], *, every_map: bool = True, all_here: bool = True,
                 other_event: bool = False) -> list[dict[str, Any]]:
    """The claims over facts that have each round once: first over all maps, then for each map by its name.

    Without every_map, a recording has maps that were not read, and the claims over all maps say so. Without
    all_here, a map that was read is missing from the facts, and the report says why in another place. With
    other_event, a recording also shows a map that belongs to the report of another event."""

    facts = list(facts)
    names = sorted({fact.official_map for fact in facts})
    claims = []
    for name in ([None] if len(names) > 1 else []) + names:
        rows = [fact for fact in facts if name in (None, fact.official_map)]
        known = {fact.side for fact in rows}
        # Without any side, both could have been played.
        sides = [side for side in SIDES if side in known] or SIDES
        claims += [_rounds_won(rows, name, side) for side in sides]
        claims += [claim for side in sides for claim in _first_kills(rows, name, side)]
    if not (every_map and all_here) or other_event:
        which, notes = "that were read" if all_here and not every_map else "in this report", [NOT_EVERY_MAP] * (not every_map) + [OTHER_EVENT] * other_event
        for claim in claims:
            if claim["official_map"] is None:
                claim["text"] = " ".join([claim["text"].replace("Over all maps", f"Over the maps {which}", 1), *notes])
    return claims


def rounds_text(numbers: Sequence[int]) -> str:
    runs: list[list[int]] = []
    for number in numbers:
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    parts = [text for run in runs for text in (map(str, run) if len(run) < 3 else [f"{run[0]} to {run[-1]}"])]
    if len(numbers) == 1:
        return f"Round {parts[0]}"
    return "Rounds " + " and ".join(filter(None, [", ".join(parts[:-1]), parts[-1]]))


def _rounds_won(rows: Sequence[RoundFact], name: str | None, side: str) -> dict[str, Any]:
    counted, left_out = _split(rows, side, "winner")
    won, lost = [fact for fact in counted if fact.won], [fact for fact in counted if not fact.won]
    if not counted:
        text = f"{_place(name)}, it is unknown how many rounds they won on {side}."
    elif _countable(won, counted, left_out):
        text = f"{_place(name)}, they won {_count(won, counted)} rounds on {side}{_share(won, counted)}."
    elif won:
        text = f"In {_named(won)}, they won on {side}." + (f" They lost {_named(lost)}." if lost else "")
    else:
        text = f"In {_named(lost)}, they lost on {side}."
    return _claim("rounds_won", None, name, side, won, lost, left_out, text, ("winner", "side"))


def _first_kills(rows: Sequence[RoundFact], name: str | None, side: str) -> list[dict[str, Any]]:
    counted, left_out = _split(rows, side, "first_kill")
    by_player: dict[str, list[RoundFact]] = {}
    for fact in counted:
        if fact.first_kill.killer_role == TARGET:
            by_player.setdefault(fact.first_kill.killer.casefold(), []).append(fact)
    about = ("first_kill", "side")
    if not by_player:
        text = (f"In {_named(counted)}, they were on {side} and the other team had the first kill." if counted else
                f"{_place(name)}, the first kills on {side} are unknown.")
        return [_claim("first_kills", None, name, side, [], counted, left_out, text, about)]
    claims = []
    for own in sorted(by_player.values(), key=lambda own: (-len(own), own[0].first_kill.killer.casefold())):
        player, others = own[0].first_kill.killer, [fact for fact in counted if fact not in own]
        if _countable(own, counted, left_out):
            text = f"{_place(name)}, {player} had the first kill in {_count(own, counted)} rounds on {side}{_share(own, counted)}."
        else:
            text = f"In {_named(own)}, {player} had the first kill on {side}." + (
                f" Somebody else had it in {_named(others)}." if others else "")
        claims.append(_claim("first_kills", player, name, side, own, others, left_out, text, about))
    return claims


def _split(rows: Sequence[RoundFact], side: str, asked: str) -> tuple[list[RoundFact], list[tuple[RoundFact, str]]]:
    """The rounds on this side where the answer is known, and those that are left out, each with its reason."""

    counted, left_out = [], []
    for fact in rows:
        if fact.side not in (None, side):
            continue
        # A round without any kill often has no clip either, and the kill is what a person can look for.
        reason = fact.unknown.get(asked) or fact.unknown.get("side") or (None if fact.clip else NO_CLIP)
        if reason:
            left_out.append((fact, reason))
        else:
            counted.append(fact)
    return counted, left_out


def _claim(kind: str, player: str | None, name: str | None, side: str, rounds: Sequence[RoundFact], against: Sequence[RoundFact],
           left_out: Sequence[tuple[RoundFact, str]], text: str, about: Sequence[str]) -> dict[str, Any]:
    counted = [*rounds, *against]
    words = [text]
    if counted and _mostly_unknown(counted, left_out):
        words.append(MOST_UNKNOWN)
    if left_out:
        words.append("1 round is left out." if len(left_out) == 1 else f"{len(left_out)} rounds are left out.")
    if note := _note(counted, about, with_map=name is None):
        words.append(note)
    return {
        "kind": kind, "player": player, "official_map": name, "side": side, "maps": len({fact.map_key for fact in counted}),
        "count": len(rounds), "out_of": len(counted),
        "text": " ".join(words),
        "rounds": [_ref(fact, kind) for fact in rounds], "against": [_ref(fact, kind) for fact in against],
        "left_out": [{**_ref(fact, kind), "reason": reason} for fact, reason in left_out],
    }


def _note(counted: Sequence[RoundFact], about: Sequence[str], *, with_map: bool) -> str:
    """What the sources disagree about in the counted rounds, in one sentence or two."""

    notes = [(fact, [fact.notes[topic] for topic in about if topic in fact.notes]) for fact in counted]
    notes = [(fact, texts) for fact, texts in notes if texts]
    if len(notes) == 1 and len(notes[0][1]) == 1:
        (fact, (text,)), = notes
        return f"{fact.official_map}: {text}" if with_map else text
    if not notes:
        return ""
    return (f"The sources disagree about {len(notes) if len(notes) > 1 else 'one'} of these rounds. A person counts first, then the official record, "
            "then what the app read.")


def _ref(fact: RoundFact, kind: str) -> dict[str, Any]:
    clip = fact.clip
    if clip and kind == "first_kills" and fact.first_kill and fact.first_kill.evidence_ids:
        clip = fact.first_kill.evidence_ids[0]
    return {"map_game_id": fact.map_game_id, "official_map": fact.official_map, "round_number": fact.number, "clip": clip}


def _mostly_unknown(counted: Sequence[RoundFact], left_out: Sequence[Any]) -> bool:
    return len(left_out) > len(counted)


def _countable(rounds: Sequence[RoundFact], counted: Sequence[RoundFact], left_out: Sequence[Any]) -> bool:
    return len(rounds) >= COUNT_FROM and len(counted) >= COUNT_OUT_OF and not _mostly_unknown(counted, left_out)


def _count(rounds: Sequence[RoundFact], counted: Sequence[RoundFact]) -> str:
    return f"{len(rounds)} of {len(counted)}"


def _share(rounds: Sequence[RoundFact], counted: Sequence[RoundFact]) -> str:
    return f" ({len(rounds) / len(counted):.0%})" if len(counted) >= SHARE_OUT_OF else ""


def _place(name: str | None) -> str:
    return "Over all maps" if name is None else f"On {name}"


def _named(facts: Sequence[RoundFact]) -> str:
    """The rounds by their numbers, map by map: "rounds 1 and 2 on Ascent and round 3 on Bind". Many of them: "9 rounds on 2 maps"."""

    maps: dict[Any, list[RoundFact]] = {}
    for fact in facts:
        maps.setdefault(fact.map_key, []).append(fact)
    if len(facts) > NAMED_AT_MOST:
        return f"{len(facts)} rounds on {facts[0].official_map if len(maps) == 1 else f'{len(maps)} maps'}"
    parts, used = [], set()
    for rows in maps.values():
        name = rows[0].official_map
        numbers = rounds_text(sorted(fact.number for fact in rows))
        parts.append(f"{numbers[0].lower()}{numbers[1:]} on {f'another {name} map' if name in used else name}")
        used.add(name)
    return " and ".join(filter(None, [", ".join(parts[:-1]), parts[-1]]))
