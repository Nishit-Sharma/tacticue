"""The reviewed Rounds of one report, from the published result of every recording in it.

A round of an official map counts once, also when several recordings of that map were reviewed. Its winner and side are
settled by one_per_round, as those of the rounds that the app read. Times, clips and kills belong to one recording, so what is
seen in a round is taken whole from one of them, and the report says which.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

from backend.said_by_people import fact
from wayfinder.analysis import AnalysisObservation, RoundContext
from wayfinder.analysis.round_claims import rounds_text
from wayfinder.extraction.contract import ContractError
from wayfinder.reviewed_manifest import collapse_repeated_observations
from wayfinder.round_facts import RECORDINGS_DIFFER, RoundFact, one_per_round


@dataclass(frozen=True)
class ReviewedRound:
    context: RoundContext
    live_start_ms: int
    end_ms: int
    observations: tuple[AnalysisObservation, ...]
    # The last correction of what is seen in it, such as its kills or a replay, or 0.
    touched: int = 0

    def of(self, context: RoundContext) -> ReviewedRound:
        """The same round with other facts."""

        return replace(self, context=context, observations=tuple(replace(row, context=context) for row in self.observations))


class ReviewedMap(NamedTuple):
    game_id: int
    # The same map in every recording of its series.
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


def once_per_map(maps: Iterable[ReviewedMap], said: Iterable[RoundFact]) -> CountedOnce:
    """Each round of each official map once. said is what people said about winners and sides, in any recording."""

    maps, same = list(maps), defaultdict(list)
    for row in maps:
        same[row.key].append(row)
    settled = {(row.map_key, row.number): row for row in one_per_round([*said, *(
        fact(row.key, row.game_id, row.official_map, one.context.round_number, one.context.won, one.context.side)
        for row in maps for one in row.rounds)])}
    found = CountedOnce([], {}, {}, {}, [])
    for key, shown in same.items():
        # The recording in which people corrected the most comes first, then the one with the most rounds.
        first = min(shown, key=lambda row: (-sum(bool(one.touched) for one in row.rounds), -len(row.rounds), row.game_id))
        shown.sort(key=lambda row: (row is not first, row.game_id))
        found.stands_for.update((row.game_id, first.game_id) for row in shown)
        by_number: dict[int, list[tuple[ReviewedMap, ReviewedRound]]] = defaultdict(list)
        for row in shown:
            for one in row.rounds:
                by_number[one.context.round_number].append((row, one))
        used, differ, both = defaultdict(list), defaultdict(list), defaultdict(list)
        for number, rows in sorted(by_number.items()):
            truth = settled[key, number]
            won, side = truth.won, truth.side or "unknown"
            source, chosen = min(rows, key=lambda row: (
                -row[1].touched, row[1].context.won != won or not row[1].context.evidence_ids, row[1].context.side != side))
            context = chosen.context
            for name in ("winner", "side"):
                if truth.unknown.get(name) == RECORDINGS_DIFFER:
                    differ[name].append(number)
            if context.won != won:
                context = replace(context, won=won, evidence_ids=())  # The clip shows something else.
            if context.side != side:
                context = replace(context, side=side)
            if source is not first:
                found.taken_from[str(first.game_id), number] = source.game_id
                # One map has one id, or everything that counts maps would count it twice.
                context = replace(context, map_game_id=str(first.game_id))
            found.rounds.append(chosen if context is chosen.context else chosen.of(context))
            used[source.recording].append(number)
            if sum(bool(one.touched) for _map, one in rows) > 1:
                both[source.recording].append(number)
        if used:
            found.instead.update((row.game_id, " and ".join(used)) for row in shown if row.recording not in used)
        names = [row.recording for row in sorted(shown, key=lambda row: row.game_id) if row.rounds]
        if len(names) > 1:
            where = " and ".join(f"{rounds_text(numbers).lower()} from {name}" for name, numbers in used.items())
            found.said.append(f"{first.official_map}: {', '.join(names[:-1])} and {names[-1]} show the same map. "
                              f"Each of its rounds counts once: {where}.")
        found.said.extend(f"{first.official_map}: the recordings disagree about the {name} of {rounds_text(numbers).lower()}, "
                          "so it is unknown." for name, numbers in differ.items())
        found.said.extend(f"{first.official_map}: people corrected what is seen in {rounds_text(numbers).lower()} in more than one "
                          f"recording. The kills of two recordings are not mixed, so {name} counts there, which was corrected last."
                          for name, numbers in both.items())
    return found
