"""What a report finds in the Rounds the app read: habits of the Target Team, for wayfinder/analysis/habits.py to count.

Nothing here decides what is known about a Round. That is in its RoundFact, and what is unknown there is unknown here.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from wayfinder.analysis.aggregate import RoundContext, RoundRef
from wayfinder.analysis.habits import (
    KIND_ASKS, NO_SIDE, NO_WINNER, NOT_COMPLETE, PLANT_SITE, SPIKE_NOT_READ, Finding, HabitKill, HabitRound, find_habits,
)
from wayfinder.analysis.round_claims import NO_CLIP
from wayfinder.round_facts import AFTER_THE_END, LATE_CONFIRMED, NO_KILL, RoundFact, Spike

# Said by round_claims already, with the score that adds them up.
SAID_IN_CLAIMS = frozenset({"rounds_won", "first_kill_by"})
NAMES_DIFFER = "two recordings name different maps"
ORDER_NOT_CERTAIN = "the time of a kill is not exact, so the order of the kills is not certain"
NOT_COUNTED = "the round is not counted, so its Spike is not either"  # In a report the reason of the round stands here.
NOTHING_COUNTS = "Nothing is highlighted. No round of these maps can be counted. The list of rounds says what is missing in each."


def round_findings(facts: Iterable[RoundFact], *, target_team: str, opponents: Mapping[str, str], meta_window_id: str) -> dict[str, Any]:
    """The findings over facts that have each round once. opponents has the other team's name for each Map Game."""

    facts = sorted(facts, key=lambda fact: (str(fact.map_key), fact.number))
    names: dict[Any, set[str]] = {}
    for fact in facts:
        names.setdefault(fact.map_key, set()).add(fact.official_map)
    # Several recordings of one map are one Map Game here. A number, since the key of a map can be anything.
    games = {key: f"{place:04}" for place, key in enumerate(names)}
    refs = {RoundRef(games[fact.map_key], fact.number): place for place, fact in enumerate(facts)}
    unusable = {place: reason for place, fact in enumerate(facts)
                if (reason := NAMES_DIFFER if len(names[fact.map_key]) > 1 else None if fact.clip else NO_CLIP)}
    rows = [_habit_round(fact, RoundContext(
        meta_window_id, games[fact.map_key], fact.number, 0, min(names[fact.map_key]), target_team,
        _opponent(opponents.get(fact.map_game_id)), fact.side or "unknown",
        won=None if place in unusable else fact.won), unusable.get(place)) for place, fact in enumerate(facts)]
    result: dict[str, Any] = {
        "rounds": [{"map_game_id": fact.map_game_id, "official_map": fact.official_map, "round_number": fact.number,
                    "clip": fact.clip, "reviewed": fact.reviewed, "agrees": fact.agrees} for fact in facts],
        "highlights": [], "others": [], "unanswered": [], "why_none": NOTHING_COUNTS, "rule": "",
        "counted": len(facts) - len(unusable),
        "maps": len({fact.map_key for place, fact in enumerate(facts) if place not in unusable}), "compared": 0,
    }
    if len(unusable) == len(facts):
        return result
    report = find_habits(rows, said_elsewhere=SAID_IN_CLAIMS)
    saved = lambda row: _saved(row, refs, facts, unusable)
    return {**result, "highlights": [saved(row) for row in report.highlights], "others": [saved(row) for row in report.findings],
            "unanswered": _unanswered(report.unanswered, refs, facts, unusable), "why_none": report.why_none, "rule": report.rule, "compared": report.compared}


def _opponent(name: str | None) -> str:
    return name if name and name.casefold() != "unknown" else "The opponents"


def _habit_round(fact: RoundFact, context: RoundContext, unusable: str | None) -> HabitRound:
    first = unusable or fact.unknown.get("first_kill")
    # Somebody died in nearly every round. So where no kill was read, and nobody confirmed that, nothing is known.
    nothing_known = unusable or not fact.reviewed and first == NO_KILL or _only_after_the_end(fact)
    return HabitRound(
        context,
        () if unusable else tuple(HabitKill(
            kill.id, kill.time_ms, kill.killer, kill.victim, kill.killer_role, kill.victim_role, kill.certain, kill.cause,
            kill.evidence_ids, kill.exact) for kill in fact.kills),
        0 if nothing_known else fact.kills_known_until_ms, fact.live_start_ms, fact.end_ms, fact.reviewed,
        _against_the_record(fact), first, None if first else fact.first_said,
        Spike(None, unknown={"planted": NOT_COUNTED}) if fact.spike and unusable else fact.spike)


def _only_after_the_end(fact: RoundFact) -> bool:
    return bool(fact.kills) and fact.end_ms is not None and fact.kills[0].time_ms > fact.end_ms


def _against_the_record(fact: RoundFact) -> str:
    if fact.agrees is None:
        return "not_compared"
    if fact.agrees:
        return "agrees"
    # Where a person said something else than the record, the app may have read what the record says.
    by_person = {topic: name in fact.by_person for topic, name in (("winner", "winner"), ("side", "side"), ("first_kill", "kills"))}
    return "person_differs" if fact.notes and all(by_person[topic] for topic in fact.notes) else "app_differs"


def _saved(row: Finding, refs: Mapping[RoundRef, int], facts: Sequence[RoundFact], unusable: Mapping[int, str]) -> dict[str, Any]:
    places = lambda rounds: [refs[ref] for ref in rounds]
    return {
        "id": row.id, "kind": row.kind, "topic": row.topic, "official_map": row.scope.official_map, "side": row.scope.side,
        "player": row.scope.player, "sentence": row.sentence, "comparison": row.comparison, "sureness": row.sureness,
        "checked": row.checked, "label": row.label, "suggestion": row.suggestion, "tell": row.tell,
        "stands_out": row.stands_out, "fragile": row.fragile, "reviewed_only": row.reviewed_only, "count": row.count, "out_of": row.total,
        "unit": row.unit, "maps": row.maps, "reviewed": row.reviewed, "agrees": row.agrees,
        "rounds": places(row.rounds), "against": places(row.other_rounds), "to_confirm": places(row.to_confirm),
        "left_out": _left_out(row.left_out_rounds, refs, facts, unusable),
    }


def _left_out(rounds: Iterable[tuple[str, Sequence[RoundRef]]], refs: Mapping[RoundRef, int], facts: Sequence[RoundFact],
              unusable: Mapping[int, str]) -> list[dict[str, Any]]:
    """The reasons with their rounds, the most common one first."""

    found: dict[str, list[int]] = {}
    for reason, those in rounds:
        for place in (refs[ref] for ref in those):
            found.setdefault(_in_words(reason, facts[place], unusable.get(place)), []).append(place)
    return [{"reason": reason, "rounds": sorted(places)} for reason, places in
            sorted(found.items(), key=lambda item: (-len(item[1]), item[0]))]


def _unanswered(asked: Iterable[tuple[str, Sequence[tuple[str, Sequence[RoundRef]]]]], refs: Mapping[RoundRef, int],
                facts: Sequence[RoundFact], unusable: Mapping[int, str]) -> list[dict[str, Any]]:
    """What no round answers. Questions that the same rounds leave open for the same reasons are said together."""

    together: dict[str, tuple[list[str], list[dict[str, Any]]]] = {}
    for kind, rounds in asked:
        left_out = _left_out(rounds, refs, facts, unusable)
        together.setdefault(repr(left_out), ([], left_out))[0].append(kind)
    result = []
    for kinds, left_out in together.values():
        main = left_out[0]
        size = "1 round" if len(main["rounds"]) == 1 else f"{len(main['rounds'])} rounds"
        why = f"The reason: {main['reason']} ({size})." if len(left_out) == 1 else f"The main reason: {main['reason']} ({size})."
        # On which site they plant is asked of each map.
        maps = " and ".join(sorted({facts[at].official_map for row in left_out for at in row["rounds"]}))
        asks = ", ".join(KIND_ASKS[kind] + (f" on {maps}" if kind == PLANT_SITE else "") for kind in kinds)
        result.append({"kinds": kinds, "text": f"No round answers this: {asks}. {why}",
                       "left_out": left_out})
    return result


def _in_words(reason: str, fact: RoundFact, unusable: str | None) -> str:
    """The reason of the round itself, where it has one for what the finding asked."""

    if reason in (NOT_COUNTED, SPIKE_NOT_READ) and unusable:
        return unusable
    if unusable:  # In the order of round_claims: what a person can look for comes before the missing clip.
        topic = {NO_WINNER: "winner", NO_SIDE: "side"}.get(reason, "first_kill")
        return unusable if unusable == NAMES_DIFFER else fact.unknown.get(topic, unusable)
    if reason == NOT_COMPLETE and _only_after_the_end(fact):
        return AFTER_THE_END
    until = fact.kills_known_until_ms
    if reason == NOT_COMPLETE and (fact.reviewed or fact.agrees or fact.first_said):
        # Every kill is there, only not when each one happened.
        return LATE_CONFIRMED if fact.reviewed else ORDER_NOT_CERTAIN
    # Only when nothing is known up to the first kill is its reason also that of the later ones.
    from_the_start = not fact.kills or until is not None and fact.kills[0].time_ms >= until
    topic = {NO_WINNER: "winner", NO_SIDE: "side", NOT_COMPLETE: "first_kill" if from_the_start else None}.get(reason)
    return fact.unknown.get(topic, reason) if topic else reason
