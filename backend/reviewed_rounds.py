"""The reviewed Rounds of one report, from the published result of every recording in it.

A round of an official map counts once, also when several recordings of that map were reviewed. Times and clips belong to
one recording, so a round is never mixed from two: it is taken whole from one of them, and the report says which.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

from wayfinder.analysis import AnalysisObservation, RoundContext
from wayfinder.analysis.round_claims import rounds_text
from wayfinder.extraction.contract import ContractError
from wayfinder.reviewed_manifest import collapse_repeated_observations
from wayfinder.round_facts import SIDES


@dataclass(frozen=True)
class ReviewedRound:
    context: RoundContext
    live_start_ms: int
    end_ms: int
    observations: tuple[AnalysisObservation, ...]
    # What a person corrected here: the names of the values of this round, and "map" when they corrected anything on its map.
    corrected: frozenset[str] = frozenset()

    def of(self, context: RoundContext) -> ReviewedRound:
        """The same round with other facts."""

        return replace(self, context=context, observations=tuple(replace(row, context=context) for row in self.observations))


class ReviewedMap(NamedTuple):
    game_id: int
    # The same map in every recording of its series, or None when its match is not known.
    key: Any
    official_map: str
    recording: str
    rounds: Sequence[ReviewedRound]


class CountedOnce(NamedTuple):
    rounds: list[ReviewedRound]
    # The Map Game that stands for each official map, by every Map Game that shows it.
    stands_for: dict[int, int]
    # Where a round is from, when its map is counted under another recording: (Map Game, number) to its own Map Game.
    taken_from: dict[tuple[str, int], int]
    # The recording whose reviewed rounds are counted instead of the ones of this Map Game.
    instead: dict[int, str]
    said: list[str]


def rounds_of(analyses: Iterable[Mapping[str, Any]]) -> list[ReviewedRound]:
    """The reviewed Rounds that these saved analyses list."""

    contexts: dict[tuple[str, int], RoundContext] = {}
    bounds: dict[tuple[str, int], tuple[int, int]] = {}
    seen: list[AnalysisObservation] = []
    for analysis in analyses:
        own: dict[tuple[str, int], RoundContext] = {}
        for row in analysis.get("rounds", []):
            if not isinstance(row, Mapping) or not isinstance(row.get("context"), Mapping):
                continue
            context = RoundContext(**{**row["context"], **{
                name: tuple(row["context"].get(name, [])) for name in ("composition", "evidence_ids", "players")}})
            key, span = (context.map_game_id, context.round_number), (int(row["live_start_ms"]), int(row["end_ms"]))
            if key in contexts and (contexts[key] != context or bounds[key] != span):
                raise ContractError("repeated canonical Round context disagrees across sources")
            own[key] = contexts.setdefault(key, context)
            bounds[key] = span
        for row in analysis.get("observations", []):
            if not isinstance(row, Mapping):
                continue
            context = own.get((str(row.get("map_game_id", "")), int(row.get("round_number", 0))))
            if context is not None:
                seen.append(AnalysisObservation(
                    id=str(row["id"]), local_id=row.get("local_id"), context=context, timestamp_ms=int(row["timestamp_ms"]),
                    kind=str(row["kind"]), value=str(row["value"]), evidence_ids=tuple(row["evidence_ids"]),
                    location=row.get("location"), player=row.get("player"), team_role=str(row["team_role"]),
                    attributes=dict(row.get("attributes", {})), reviewed=bool(row.get("reviewed"))))
    by_round: dict[tuple[str, int], list[AnalysisObservation]] = defaultdict(list)
    for row in collapse_repeated_observations(seen):
        if row.reviewed:
            by_round[row.context.map_game_id, row.context.round_number].append(row)
    return [ReviewedRound(context, *bounds[key], tuple(by_round[key])) for key, context in contexts.items()]


def once_per_map(maps: Iterable[ReviewedMap]) -> CountedOnce:
    """Each round of each official map once. What two recordings say differently, and no person settled, is unknown."""

    same: dict[Any, list[ReviewedMap]] = {}
    for row in maps:
        same.setdefault(("alone", row.game_id) if row.key is None else row.key, []).append(row)
    found = CountedOnce([], {}, {}, {}, [])
    for shown in same.values():
        # The recording that a person worked on most comes first, then the one with the most rounds.
        first, *others = shown = sorted(shown, key=lambda row: (
            -sum(bool(round_.corrected) for round_ in row.rounds), -len(row.rounds), row.game_id))
        found.stands_for.update((row.game_id, first.game_id) for row in shown)
        if not any(row.rounds for row in others):
            found.rounds.extend(first.rounds)
            found.instead.update((row.game_id, first.recording) for row in others if first.rounds)
            continue
        by_number: dict[int, list[tuple[ReviewedMap, ReviewedRound]]] = defaultdict(list)
        for row in shown:
            for round_ in row.rounds:
                by_number[round_.context.round_number].append((row, round_))
        used: dict[str, list[int]] = defaultdict(list)
        differ: dict[str, list[int]] = defaultdict(list)
        for number, rows in sorted(by_number.items()):
            source, chosen = min(rows, key=lambda row: (
                -len(row[1].corrected), row[1].context.won is None, row[1].context.side not in SIDES))
            context = chosen.context
            if _disagree(rows, "winner", lambda row: row.won):
                differ["winner"].append(number)
                context = replace(context, won=None, evidence_ids=())
            if _disagree(rows, "side", lambda row: row.side if row.side in SIDES else None):
                differ["side"].append(number)
                context = replace(context, side="unknown")
            if source is not first:
                found.taken_from[str(first.game_id), number] = source.game_id
                # One map has one id, or everything that counts maps would count it twice.
                context = replace(context, map_game_id=str(first.game_id))
            found.rounds.append(chosen if context is chosen.context else chosen.of(context))
            used[source.recording].append(number)
        found.instead.update((row.game_id, " and ".join(used)) for row in shown if row.recording not in used)
        names = [row.recording for row in sorted(shown, key=lambda row: row.game_id) if row.rounds]
        where = " and ".join(f"{rounds_text(numbers).lower()} from {name}" for name, numbers in used.items())
        found.said.append(f"{first.official_map}: {', '.join(names[:-1])} and {names[-1]} show the same map. "
                          f"Each of its rounds counts once: {where}.")
        found.said.extend(f"{first.official_map}: the recordings disagree about the {name} of {rounds_text(numbers).lower()}, "
                          "so it is unknown." for name, numbers in differ.items())
    return found


def _disagree(rows: Iterable[tuple[ReviewedMap, ReviewedRound]], name: str, value_of: Any) -> bool:
    known = [(name in round_.corrected, value) for _map, round_ in rows if (value := value_of(round_.context)) is not None]
    by_person = [value for corrected, value in known if corrected]
    return len(set(by_person or [value for _corrected, value in known])) > 1
