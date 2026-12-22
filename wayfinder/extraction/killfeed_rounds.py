"""Decide which killfeed rows are kills of their round, by the time each row first appeared.

Broadcasts replay kills after a round, and a replay shows the same killfeed rows again.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Container, Iterable

from .killfeed import RosterPlayer
from .observations import CombatEvent, DetectedFact, ObservationKind


KILLFEED_WINDOW_RULE_VERSION = "killfeed-window@1.3"
# The game keeps counting kills for the seven seconds between the outcome and the next buy phase.
KILLFEED_POST_OUTCOME_GRACE_MS = 7_000
# Nobody can be killed before the barriers drop; the allowance covers an imprecise live start.
KILLFEED_PRE_LIVE_GRACE_MS = 2_000
# Rows stay up for 4.8 to 5.0 seconds on both reviewed broadcasts.
MAX_ROW_MS = 5_100
# Two sightings of one pair this close together are one row: nobody returns that fast.
SAME_ROW_MS = 200
# The broadcast first shows the outcome, then cuts to replays. Over the 20 rounds of a reviewed full
# map, the earliest replayed row appeared 5.0 seconds after the outcome and the next ones 6.6 and
# 7.0. Two seconds of that are left for an imprecise outcome mark.
REPLAY_MARGIN_MS = 3_000
# Agents who can bring a teammate, or themselves, back into the round after a kill.
_REVIVES_OTHERS = frozenset({"sage"})
_REVIVES_SELF = frozenset({"clove", "phoenix"})


@dataclass(frozen=True)
class LeftOutRow:
    """A row that names a kill but is not counted, and that a counted kill does not explain."""

    fact: DetectedFact
    round_number: int
    reason: str
    # The kill happened between this moment and the time of the fact, if its own time is unknown.
    since_ms: int | None = None


def in_kill_window(owner: Any, timestamp_ms: int) -> bool:
    return not _outside(owner, timestamp_ms)


def settle_kills(
    facts: Iterable[DetectedFact],
    *,
    owner_at: Callable[[int], Any],
    roster: tuple[RosterPlayer, ...],
    unproven: Container[str] = frozenset(),
    already_shown: Container[str] = frozenset(),
) -> tuple[tuple[DetectedFact, ...], tuple[LeftOutRow, ...]]:
    """Return the facts without replayed kills, and the left-out rows a reader should know about.

    `unproven` holds rows that may be an earlier row with the same names, still on screen.
    `already_shown` holds rows that were there when the live footage around them began. In a Round
    the app read itself, that is where the scoreboard was hidden, so their kills have no known time.
    """

    kept, left_out = [], []
    counted: dict[int, set[tuple[str, str]]] = {}
    last_onset: dict[tuple[str, str], int] = {}
    last_rows: dict[tuple[int, tuple[str, str]], DetectedFact] = {}
    named: set[tuple[int, tuple[str, str]]] = set()
    for fact in sorted(facts, key=lambda row: (row.timestamp_ms, row.detection_id)):
        value = fact.value
        owner = owner_at(fact.timestamp_ms) if fact.kind == ObservationKind.KILL else None
        if owner is None or not isinstance(value, CombatEvent):
            kept.append(fact)
            continue
        pair = (value.killer.casefold(), value.victim.casefold())
        if fact.timestamp_ms - last_onset.get(pair, -SAME_ROW_MS - 1) <= SAME_ROW_MS:
            continue
        previous_ms = last_onset.get(pair)
        last_onset[pair] = fact.timestamp_ms
        since_ms = None
        here = counted.setdefault(owner.number, set())
        reason = _outside(owner, fact.timestamp_ms)
        if reason:
            explained = pair in here or pair in counted.get(owner.number - 1, ())
        elif owner.machine_read and fact.detection_id in already_shown:
            reason = "it was already on screen when the scoreboard came into view"
            since_ms = max(0, fact.timestamp_ms - MAX_ROW_MS)
            explained = (
                previous_ms is not None and previous_ms >= since_ms or pair in here and not can_return(value, roster)
            )
        elif fact.detection_id in unproven:
            reason = "an earlier row with the same names may still have been on screen, so it may be the same row"
            before = pair in here or pair in counted.get(owner.number - 1, ())
            explained = (owner.number, pair) in named or before and not can_return(value, roster)
        elif (
            pair in here
            and owner.resolution_ms is not None
            and fact.timestamp_ms >= owner.resolution_ms + REPLAY_MARGIN_MS
        ):
            reason = "that kill was already counted and the round was over, so it is probably a replay"
            explained = not can_return(value, roster)
        else:
            here.add(pair)
            kept.append(_while_live(fact, value, owner, owner_at))
            last_rows[owner.number, pair] = kept[-1]
            continue
        if not explained:
            named.add((owner.number, pair))
            left_out.append(LeftOutRow(fact, owner.number, reason, since_ms))
    for (number, pair), fact in last_rows.items():
        seen_ms = fact.end_ms - 1
        if (
            seen_ms - fact.timestamp_ms > MAX_ROW_MS
            and (number, pair) not in named
            and can_return(fact.value, roster)
        ):
            reason = "the row of their earlier kill should have been gone by then, so it may be a second kill"
            left_out.append(LeftOutRow(replace(fact, timestamp_ms=seen_ms), number, reason))
    return tuple(kept), tuple(left_out)


def _while_live(
    fact: DetectedFact,
    value: CombatEvent,
    owner: Any,
    owner_at: Callable[[int], Any],
) -> DetectedFact:
    """End a row where its live footage ends: the next round or a cutaway can begin while it shows."""

    last_ms = fact.timestamp_ms
    for timestamp_ms in (*range(last_ms, fact.end_ms - 1, 100), fact.end_ms - 1):
        now = owner_at(timestamp_ms)
        if now is None or now.number != owner.number:
            return replace(fact, end_ms=last_ms + 1, value=replace(value, last_visible_ms=last_ms))
        last_ms = timestamp_ms
    return fact


def _outside(owner: Any, timestamp_ms: int) -> str:
    if owner.restarted and owner.live_start_ms is not None and timestamp_ms < owner.live_start_ms:
        return "it came before the last start of the restarted round"
    if (
        owner.live_start_ms is not None
        and timestamp_ms < owner.live_start_ms - KILLFEED_PRE_LIVE_GRACE_MS
    ):
        return "the round was not live yet, so it is probably a replay"
    if (
        owner.live_start_ms is None
        and owner.live_play_ms is not None
        and timestamp_ms < owner.live_play_ms
    ):
        return "the start of the round was not shown and the scoreboard did not show live play yet, so it may be a replay"
    if (
        owner.resolution_ms is not None
        and timestamp_ms > owner.resolution_ms + KILLFEED_POST_OUTCOME_GRACE_MS
    ):
        return "the next buy phase was due, so it is probably a replay"
    return ""


def can_return(value: CombatEvent, roster: tuple[RosterPlayer, ...]) -> bool:
    """Say whether the victim could be killed twice in one round; unknown agents could."""

    victim = next((row for row in roster if row.player.casefold() == value.victim.casefold()), None)
    if victim is None:
        return True
    team = {row.agent and row.agent.casefold() for row in roster if row.team_role == victim.team_role}
    return (
        None in team
        or sum(row.team_role == victim.team_role for row in roster) < 5
        or not team.isdisjoint(_REVIVES_OTHERS)
        or victim.agent.casefold() in _REVIVES_SELF
    )
