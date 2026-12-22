"""Decide which killfeed rows are kills of their round, by the time each row first appeared.

Broadcasts replay kills after a round, and a replay shows the same killfeed rows again.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Container, Iterable

from .killfeed import RosterPlayer
from .observations import CombatEvent, DetectedFact, ObservationKind


KILLFEED_WINDOW_RULE_VERSION = "killfeed-window@1.0"
# The game keeps counting kills for the seven seconds between the outcome and the next buy phase.
KILLFEED_POST_OUTCOME_GRACE_MS = 7_000
# Nobody can be killed before the barriers drop; the allowance covers an imprecise live start.
KILLFEED_PRE_LIVE_GRACE_MS = 2_000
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


def in_kill_window(owner: Any, timestamp_ms: int) -> bool:
    return not _outside(owner, timestamp_ms)


def settle_kills(
    facts: Iterable[DetectedFact],
    *,
    owner_at: Callable[[int], Any],
    roster: tuple[RosterPlayer, ...],
    unproven: Container[str] = frozenset(),
) -> tuple[tuple[DetectedFact, ...], tuple[LeftOutRow, ...]]:
    """Return the facts without replayed kills, and the left-out rows a reader should know about.

    `unproven` holds rows that may be an earlier row with the same names, still on screen.
    """

    kept, left_out = [], []
    counted: dict[int, set[tuple[str, str]]] = {}
    named: set[tuple[int, tuple[str, str]]] = set()
    for fact in sorted(facts, key=lambda row: (row.timestamp_ms, row.detection_id)):
        value = fact.value
        owner = owner_at(fact.timestamp_ms) if fact.kind == ObservationKind.KILL else None
        if owner is None or not isinstance(value, CombatEvent):
            kept.append(fact)
            continue
        pair = (value.killer.casefold(), value.victim.casefold())
        here = counted.setdefault(owner.number, set())
        reason = _outside(owner, fact.timestamp_ms)
        if reason:
            explained = pair in here or pair in counted.get(owner.number - 1, ())
        elif fact.detection_id in unproven:
            reason = "an earlier row with the same names had not left the screen, so it may be the same kill"
            explained = not can_return(value, roster) or (owner.number, pair) in named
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
            continue
        if not explained:
            named.add((owner.number, pair))
            left_out.append(LeftOutRow(fact, owner.number, reason))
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
    if (
        owner.live_start_ms is not None
        and timestamp_ms < owner.live_start_ms - KILLFEED_PRE_LIVE_GRACE_MS
    ):
        return "the round was not live yet, so it is probably a replay"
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
