"""What a report finds in the Rounds the app read: habits of the Target Team, for wayfinder/analysis/habits.py to count.

Nothing here decides what is known about a Round. That is in its RoundFact, and what is unknown there is unknown here.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from wayfinder.analysis.aggregate import RoundContext, RoundRef
from wayfinder.analysis.habits import NO_SIDE, NO_WINNER, NOT_COMPLETE, Finding, HabitKill, HabitRound, find_habits
from wayfinder.analysis.round_claims import NO_CLIP
from wayfinder.round_facts import AFTER_THE_END, NO_KILL, RoundFact

# Said by round_claims already, with the score that adds them up.
SAID_IN_CLAIMS = frozenset({"rounds_won", "first_kill_by"})
NAMES_DIFFER = "two recordings name different maps"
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
        "highlights": [], "others": [], "why_none": NOTHING_COUNTS, "rule": "",
        "counted": len(facts) - len(unusable),
        "maps": len({fact.map_key for place, fact in enumerate(facts) if place not in unusable}), "compared": 0,
    }
    if len(unusable) == len(facts):
        return result
    report = find_habits(rows, said_elsewhere=SAID_IN_CLAIMS)
    saved = lambda row: _saved(row, refs, facts, unusable)
    return {**result, "highlights": [saved(row) for row in report.highlights], "others": [saved(row) for row in report.findings],
            "why_none": report.why_none, "rule": report.rule, "compared": report.compared}


def _opponent(name: str | None) -> str:
    return name if name and name.casefold() != "unknown" else "The opponents"


def _habit_round(fact: RoundFact, context: RoundContext, unusable: str | None) -> HabitRound:
    first = unusable or fact.unknown.get("first_kill")
    # Somebody died in nearly every round. So where no kill was read, and nobody confirmed that, nothing is known.
    nothing_known = unusable or not fact.reviewed and first in (NO_KILL, AFTER_THE_END)
    return HabitRound(
        context,
        () if unusable else tuple(HabitKill(
            kill.id, kill.time_ms, kill.killer, kill.victim, kill.killer_role, kill.victim_role, kill.certain, kill.cause,
            kill.evidence_ids, kill.exact) for kill in fact.kills),
        0 if nothing_known else fact.kills_known_until_ms, fact.live_start_ms, fact.end_ms, fact.reviewed,
        {True: "agrees", False: "disagrees", None: "not_compared"}[fact.agrees], first)


def _saved(row: Finding, refs: Mapping[RoundRef, int], facts: Sequence[RoundFact], unusable: Mapping[int, str]) -> dict[str, Any]:
    places = lambda rounds: [refs[ref] for ref in rounds]
    left_out: dict[str, list[int]] = {}
    for reason, rounds in row.left_out_rounds:
        for place in places(rounds):
            left_out.setdefault(_in_words(reason, facts[place], unusable.get(place)), []).append(place)
    return {
        "id": row.id, "kind": row.kind, "topic": row.topic, "official_map": row.scope.official_map, "side": row.scope.side,
        "player": row.scope.player, "sentence": row.sentence, "comparison": row.comparison, "sureness": row.sureness,
        "checked": row.checked, "label": row.label, "suggestion": row.suggestion, "tell": row.tell,
        "stands_out": row.stands_out, "reviewed_only": row.reviewed_only, "count": row.count, "out_of": row.total,
        "unit": row.unit, "maps": row.maps, "reviewed": row.reviewed, "agrees": row.agrees,
        "rounds": places(row.rounds), "against": places(row.other_rounds), "to_confirm": places(row.to_confirm),
        "left_out": [{"reason": reason, "rounds": sorted(rounds)} for reason, rounds in
                     sorted(left_out.items(), key=lambda item: (-len(item[1]), item[0]))],
    }


def _in_words(reason: str, fact: RoundFact, unusable: str | None) -> str:
    """The reason of the round itself, where it has one for what the finding asked."""

    if unusable:  # In the order of round_claims: what a person can look for comes before the missing clip.
        topic = {NO_WINNER: "winner", NO_SIDE: "side"}.get(reason, "first_kill")
        return unusable if unusable == NAMES_DIFFER else fact.unknown.get(topic, unusable)
    until = fact.kills_known_until_ms
    # Only when nothing is known up to the first kill is its reason also that of the later ones.
    from_the_start = not fact.kills or until is not None and fact.kills[0].time_ms >= until
    topic = {NO_WINNER: "winner", NO_SIDE: "side", NOT_COMPLETE: "first_kill" if from_the_start else None}.get(reason)
    return fact.unknown.get(topic, reason) if topic else reason
