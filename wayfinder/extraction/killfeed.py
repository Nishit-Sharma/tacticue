from __future__ import annotations

from dataclasses import replace
from typing import Callable, Iterable

from .contract import ContractError
from .observations import (
    CombatEvent,
    DetectedFact,
    ObservationKind,
    TeamRole,
    TradeEvent,
)


def add_trade_candidates(
    facts: Iterable[DetectedFact],
    *,
    max_trade_ms: int = 5_000,
    group_key: Callable[[DetectedFact], object] | None = None,
) -> tuple[DetectedFact, ...]:
    """Append deterministic trades when a victim's teammate promptly kills the killer."""

    if max_trade_ms <= 0:
        raise ContractError("max_trade_ms must be positive")
    ordered = tuple(sorted(facts, key=lambda row: row.timestamp_ms))
    kills = [
        row
        for row in ordered
        if row.kind == ObservationKind.KILL and isinstance(row.value, CombatEvent)
    ]
    trades = []
    for first in kills:
        first_value = first.value
        if (
            first_value.killer is None
            or first_value.victim is None
            or first_value.killer_role == TeamRole.UNKNOWN
            or first_value.victim_role == TeamRole.UNKNOWN
        ):
            continue
        second = next(
            (
                row
                for row in kills
                if 0 < row.timestamp_ms - first.timestamp_ms <= max_trade_ms
                and (group_key is None or group_key(row) == group_key(first))
                and isinstance(row.value, CombatEvent)
                and row.value.victim == first_value.killer
                and row.value.killer_role == first_value.victim_role
            ),
            None,
        )
        if second is None:
            continue
        second_value = second.value
        trades.append(
            replace(
                second,
                detection_id=f"trade:{first.detection_id}:{second.detection_id}",
                kind=ObservationKind.TRADE,
                value=TradeEvent(
                    traded_victim=first_value.victim,
                    traded_player=first_value.killer,
                    trader=second_value.killer,
                    team_role=first_value.victim_role,
                ),
                confidence=min(first.confidence, second.confidence),
                evidence=tuple(dict.fromkeys(first.evidence + second.evidence)),
                conflicts=tuple(dict.fromkeys(first.conflicts + second.conflicts)),
                supporting_detection_ids=(first.detection_id, second.detection_id),
            )
        )
    return ordered + tuple(trades)
