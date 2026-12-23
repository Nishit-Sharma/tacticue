"""Finds the round or kill that a person corrected, after the recording was analyzed again.

An analysis gives its rounds and kills new ids, and can give them other numbers, names and times. What stays is the moment
in the recording, so a correction names that. It is found again only when exactly one round or kill can be the one, and the
caller tells the person about every other case.

Rows are the app's saved rounds of one map ("machine_read_rounds"). Kills are the observations of a row.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

from .round_facts import round_key

# Another analysis times the same kill at most this much earlier or later.
SAME_KILL_MS = 1_500
# It ends the same round at most this much earlier or later. Another round in between takes longer.
SAME_END_MS = 20_000
# Two ways to lay one reading over another are about as good when they differ by less than this.
_DOUBT = 1.75
_KEY = re.compile(r"(?:(round):([0-9]{1,12})|(kill):([0-9]{1,12}):(.*))", re.DOTALL)
Row = Mapping[str, Any]


class Unclear(Exception):
    """More than one round or kill can be the corrected one. rows are the rounds in doubt."""

    def __init__(self, rows: Iterable[Row]) -> None:
        super().__init__("more than one round or kill fits this correction")
        self.rows = list(rows)


class Moment(NamedTuple):
    kind: str
    ms: int
    # As the app read it, or empty.
    victim: str = ""


def moment(key: str) -> Moment:
    found = _KEY.fullmatch(key)
    if found is None:
        raise ValueError("The correction names neither a round nor a kill.")
    return Moment("round", int(found[2])) if found[1] else Moment("kill", int(found[4]), found[5])


def kills_of(row: Row) -> list[Row]:
    """The kills of a round in order. The killfeed gives other observations too, such as trades."""

    return sorted((item for item in row["observations"] if item["attributes"].get("vision_kind") == "kill"),
                  key=lambda item: (item["timestamp_ms"], item["id"]))


def surroundings(key: str, rows: Sequence[Row], row: Row, kill: Row | None = None) -> dict[str, Any]:
    """What the app read around the round or kill that a person corrects. It is saved with the correction, because it tells
    the corrected one from its neighbors when they are read differently later. Without a kill, the app missed that one."""

    if moment(key).kind == "round":
        return {"ms": _middle(row), "start_ms": row["start_ms"], "end_ms": row["end_ms"],
                "others": [_middle(other) for other in rows if other is not row]}
    return {"ms": kill["timestamp_ms"] if kill else moment(key).ms, "victim": _victim(kill) if kill else None,
            "others": [[other["timestamp_ms"], _victim(other)] for each in rows for other in kills_of(each) if other is not kill]}


def find(key: str, rows: Sequence[Row], *, around: Mapping[str, Any] | None = None,
         victim: str | None = None) -> tuple[Row | None, Row | None]:
    """The round and the kill that a key names. The kill is None for a round, and when the kill is not read anymore.

    around is what surroundings() gave when the correction was saved, and victim the name that the person gave.
    Raises Unclear when more than one can be meant.
    """
    named, around = moment(key), around or {}
    ms = around.get("ms", named.ms)
    if named.kind == "round":
        return _round(ms, rows, around), None
    others = [(at, _fold(name)) for at, name in around.get("others", ())]
    kills = [(row, kill) for row in rows for kill in kills_of(row)]
    exact = [(row, kill) for row, kill in kills
             if kill["timestamp_ms"] == ms and _fold(_victim(kill)) == _fold(around.get("victim") if around else named.victim)]
    near = lambda items: sorted(item for item in items if abs(item[0] - ms) <= 2 * SAME_KILL_MS)
    unchanged = not around or near([*others, *((ms, _fold(_victim(kill))) for _row, kill in exact)]) == near(
        (kill["timestamp_ms"], _fold(_victim(kill))) for _row, kill in kills)
    if len(exact) == 1 and unchanged:
        return exact[0]
    if not around and not exact and not named.victim:  # A kill that the app did not read has no victim in its key.
        return next((row for row in rows if row["start_ms"] <= ms < row["end_ms"]), None), None
    return _kill(ms, rows, {_fold(name) for name in (named.victim, around.get("victim"), victim) if name},
                 others)


def newcomers(kill: Row, rows: Sequence[Row], around: Mapping[str, Any]) -> bool:
    """Whether another kill is read at the time of this corrected one that was not read there before.

    Then the app may have mixed up two names, and the person has to be told where the correction went.
    """
    others = [(at, _fold(name)) for at, name in around.get("others", ())]
    return bool(_changed(kill["timestamp_ms"], others, [each for row in rows for each in kills_of(row) if each is not kill])[1])


def _changed(ms: int, before: list[tuple[int, str]], now: Sequence[Row]) -> tuple[set[str], set[str]]:
    """The victims around this time that are read less often than before, and those that are read more often."""

    now = [(kill["timestamp_ms"], _fold(_victim(kill))) for kill in now]

    def missing(ones: list[tuple[int, str]], others: list[tuple[int, str]]) -> set[str]:
        near = Counter(name for at, name in ones if abs(at - ms) <= SAME_KILL_MS)
        return {name for name, count in near.items() if count > sum(
            each == name and any(one == name and abs(at - when) <= SAME_KILL_MS for when, one in ones
                                 if abs(when - ms) <= SAME_KILL_MS) for at, each in others)}

    return missing(before, now), missing(now, before)


def _round(ms: int, rows: Sequence[Row], around: Mapping[str, Any]) -> Row | None:
    within = lambda span, at: span["start_ms"] <= at < span["end_ms"]
    holds = [row for row in rows if within(row, ms)]
    if not around:
        # Rounds that the scoreboard never shows can be saved with one span.
        if len(holds) > 1:
            raise Unclear(holds)
        return holds[0] if holds else None
    fits = [row for row in rows if row in holds or within(around, _middle(row))]
    if not fits:
        return None
    # Two rounds where one was, one round where two were, or another end. Who won is known only at the end.
    if (len(fits) > 1 or any(within(fits[0], other) for other in around["others"])
            or abs(fits[0]["end_ms"] - around["end_ms"]) > SAME_END_MS):
        raise Unclear(fits)
    return fits[0]


def _kill(ms: int, rows: Sequence[Row], victims: set[str], others: list[tuple[int, str]]) -> tuple[Row | None, Row | None]:
    """others are the times and victims of the kills that the app had read beside it.

    The kills read before are laid over the ones read now, in the order of time, so that as much as possible fits. The
    corrected kill is found when every way that fits about as well gives it the same one.
    """
    read = [(row, kill) for row in rows for kill in kills_of(row)]
    name = lambda index: _fold(_victim(read[index][1]))
    at = lambda index: read[index][1]["timestamp_ms"]
    before = sorted([(ms, victims, True), *((when, {victim} - {""}, False) for when, victim in others
                                            if abs(when - ms) <= 4 * SAME_KILL_MS)], key=lambda item: item[0])
    now = [index for index in range(len(read)) if abs(at(index) - ms) <= 5 * SAME_KILL_MS]

    def fits(old: tuple[int, set[str], bool], index: int) -> float:
        """How well this kill can be that one, or 0. The same victim says most, and then the time."""
        when, names, _ours = old
        late = abs(at(index) - when)
        if late > SAME_KILL_MS:
            return 0
        return (6 if name(index) in names else 2) - late / SAME_KILL_MS

    def sure(index: int) -> tuple[Row, Row]:
        """The kill, unless the ones beside it changed so that the app may have given its victim to another one."""
        row, kill = read[index]
        gone, new = _changed(ms, others, [each for _row, each in read if each is not kill])
        if gone or "" in new:
            raise Unclear([row])
        return row, kill

    # Names that only one kill has, before and now, settle it, also where two kills changed places.
    for old in list(before):
        same = [index for index in now if name(index) in old[1]]
        if len(same) == 1 and fits(old, same[0]) and sum(bool(old[1] & other[1]) for other in before) == 1:
            if old[2]:
                return sure(same[0])
            before.remove(old)
            now.remove(same[0])
    now.sort(key=at)
    place = next(index for index, old in enumerate(before) if old[2])

    def best(given: list[tuple[int, set[str], bool]], left: list[int]) -> float:
        """The most that fits, with every kill used once and none out of order."""
        line = [0.0] * (len(left) + 1)
        for old in given:
            above, line = line, [0.0]
            for column, index in enumerate(left):
                fit = fits(old, index)
                line.append(max(above[column + 1], line[column], above[column] + fit if fit else 0))
        return line[-1]

    worth: dict[int | None, float] = {None: best(before[:place] + before[place + 1:], now)}
    for column, index in enumerate(now):
        if fit := fits(before[place], index):
            worth[index] = best(before[:place], now[:column]) + fit + best(before[place + 1:], now[column + 1:])
    most = max(worth.values())
    chosen = [index for index, value in worth.items() if value > most - _DOUBT]
    own = next((row for row in rows if row["start_ms"] <= ms < row["end_ms"]), None)
    if chosen == [None]:
        # Nobody dies twice, so the same victim elsewhere in the round is probably this kill at another time.
        if own is not None and any(name(index) in victims and not any(
                name(index) == victim and abs(at(index) - when) <= SAME_KILL_MS for when, victim in others)
                for index in range(len(read)) if read[index][0] is own):
            raise Unclear([own])
        return own, None
    # Without the same victim, it can also be another kill, which was not read before.
    if len(chosen) > 1 or name(chosen[0]) not in victims:
        doubtful = [own, *(read[index][0] for index in chosen if index is not None)]
        raise Unclear({id(row): row for row in doubtful if row is not None}.values())
    return sure(chosen[0])


def _middle(row: Row) -> int:
    return moment(round_key({**row, "key": None})).ms


def _victim(kill: Row) -> str | None:
    return kill["attributes"]["vision_value"].get("victim")


def _fold(name: str | None) -> str:
    return (name or "").casefold()
