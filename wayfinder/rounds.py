from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Tuple

from .extraction.broadcast_signals import BroadcastInterval
from .extraction.contract import ContractError


# Code of the gap that says a Round the app read itself was started again.
ROUND_RESTARTED = "round_restarted"


class ConfidenceState(str, Enum):
    CORROBORATED = "corroborated"
    OBSERVED = "observed"
    INFERRED = "inferred"
    UNRESOLVED = "unresolved"


class RoundSide(str, Enum):
    ATTACK = "attack"
    DEFENSE = "defense"


class SpikeState(str, Enum):
    CARRIED = "carried"
    DROPPED = "dropped"
    PLANTED = "planted"
    DEFUSED = "defused"
    DETONATED = "detonated"
    NOT_PLANTED = "not_planted"


class RoundSignalKind(str, Enum):
    SETUP = "setup"
    LIVE_START = "live_start"
    ROUND_OUTCOME = "round_outcome"
    FINAL_ROUND_OUTCOME = "final_round_outcome"
    TERMINAL_SCORE = "terminal_score"
    # Only the scoreboard reader states these. A reviewed companion states edges instead.
    IN_VIEW = "in_view"
    LIVE_PLAY = "live_play"
    LAST_VIEW = "last_view"


class CompletionStatus(str, Enum):
    COMPLETE = "complete"
    TRUNCATED = "truncated"


class TruncationReason(str, Enum):
    LATE_START = "late_start"
    EARLY_EOF = "early_eof"
    LOST_GAME_STATE = "lost_game_state"


class RoundIntervalKind(str, Enum):
    SETUP = "setup"
    LIVE = "live"
    PAUSE = "pause"
    RESOLUTION = "resolution"


@dataclass(frozen=True)
class RoundSignal:
    """One normalized evidence event. It is not official truth by itself."""

    timestamp_ms: int
    kind: RoundSignalKind
    source_id: str
    round_number: int | None = None
    score: tuple[int, int] | None = None
    side: RoundSide | None = None
    winner: str | None = None
    spike_state: SpikeState | None = None
    confidence: float = 1.0
    reviewed: bool = False
    evidence: Tuple[str, ...] = ()
    conflicts: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.timestamp_ms, bool) or self.timestamp_ms < 0:
            raise ContractError("round signal timestamp must be non-negative")
        if not self.source_id.strip():
            raise ContractError("round signal source_id is required")
        try:
            object.__setattr__(self, "kind", RoundSignalKind(self.kind))
        except (TypeError, ValueError) as exc:
            raise ContractError(f"unknown round signal kind: {self.kind}") from exc
        if self.kind != RoundSignalKind.TERMINAL_SCORE and (
            isinstance(self.round_number, bool)
            or not isinstance(self.round_number, int)
            or self.round_number < 1
        ):
            raise ContractError("round boundary signals require a positive round_number")
        if self.round_number is not None and (
            isinstance(self.round_number, bool)
            or not isinstance(self.round_number, int)
            or self.round_number < 1
        ):
            raise ContractError("round_number must be a positive integer or None")
        if self.score is not None and (
            len(self.score) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in self.score
            )
        ):
            raise ContractError("score must contain two non-negative integers")
        if self.side is not None:
            try:
                object.__setattr__(self, "side", RoundSide(self.side))
            except (TypeError, ValueError) as exc:
                raise ContractError(f"unknown Round side: {self.side}") from exc
        if self.spike_state is not None:
            try:
                object.__setattr__(self, "spike_state", SpikeState(self.spike_state))
            except (TypeError, ValueError) as exc:
                raise ContractError(f"unknown spike state: {self.spike_state}") from exc
        if not 0.0 <= self.confidence <= 1.0:
            raise ContractError("round signal confidence must be in [0, 1]")


@dataclass(frozen=True)
class Boundary:
    timestamp_ms: int
    confidence: ConfidenceState
    detector_confidence: float
    evidence: Tuple[str, ...]
    conflicts: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CriticalAmbiguity:
    code: str
    message: str
    start_ms: int
    end_ms: int
    round_number: int | None = None

    @property
    def permits_live_ownership(self) -> bool:
        return self.code == "missing_setup"

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "message": self.message,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "round_number": self.round_number,
        }


@dataclass(frozen=True)
class RoundStateInterval:
    start_ms: int
    end_ms: int
    kind: RoundIntervalKind
    tactical_start_ms: int
    tactical_end_ms: int

    @property
    def tactical_duration_ms(self) -> int:
        return self.tactical_end_ms - self.tactical_start_ms

    def to_dict(self) -> dict[str, object]:
        return {
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "state": self.kind.value,
            "tactical_start_ms": self.tactical_start_ms,
            "tactical_end_ms": self.tactical_end_ms,
        }


@dataclass(frozen=True)
class OfficialRound:
    number: int
    start_ms: int
    end_ms: int
    live_start_ms: int | None
    resolution_ms: int | None
    score_before: tuple[int, int] | None
    score_after: tuple[int, int] | None
    side: RoundSide | None
    winner: str | None
    spike_state: SpikeState | None
    confidence: ConfidenceState
    evidence: Tuple[str, ...]
    conflicts: Tuple[str, ...]
    ambiguities: Tuple[CriticalAmbiguity, ...]
    intervals: Tuple[RoundStateInterval, ...]
    source_truncated_start: bool = False
    truncated: bool = False
    # The app read this Round itself, so nobody has reviewed it.
    machine_read: bool = False
    # First moment the picture proves live play. Only the scoreboard reader states it.
    live_play_ms: int | None = None

    @property
    def overtime(self) -> bool:
        return self.number >= 25

    @property
    def ready(self) -> bool:
        return (
            not self.machine_read
            and not self.ambiguities
            and self.live_start_ms is not None
            and self.resolution_ms is not None
        )

    @property
    def live_owned(self) -> bool:
        """Whether corroborated live bounds own facts despite missing Setup footage."""

        return (
            not self.machine_read
            and self.live_start_ms is not None
            and self.resolution_ms is not None
            and all(row.permits_live_ownership for row in self.ambiguities)
        )

    @property
    def restarted(self) -> bool:
        return any(row.code == ROUND_RESTARTED for row in self.ambiguities)

    @property
    def machine_play_seen(self) -> bool:
        """Whether this unreviewed Round was shown live, so what is seen in it belongs to it."""

        return self.machine_read and self.live_play_ms is not None

    @property
    def tactical_duration_ms(self) -> int:
        return sum(interval.tactical_duration_ms for interval in self.intervals)

    def to_dict(self) -> dict[str, object]:
        stages = []
        for interval in self.intervals:
            if interval.kind == RoundIntervalKind.SETUP:
                name = "Setup"
            elif interval.kind == RoundIntervalKind.RESOLUTION:
                name = "Resolution"
            else:
                continue
            stages.append(
                {
                    "round_id": f"round-{self.number}",
                    "name": name,
                    "start_ms": interval.start_ms,
                    "end_ms": interval.end_ms,
                }
            )
        return {
            "id": f"round-{self.number}",
            "number": self.number,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "live_start_ms": self.live_start_ms,
            "resolution_ms": self.resolution_ms,
            "score_before": list(self.score_before) if self.score_before else None,
            "score_after": list(self.score_after) if self.score_after else None,
            "side": self.side.value if self.side else None,
            "winner": self.winner,
            "spike_state": self.spike_state.value if self.spike_state else None,
            "confidence": self.confidence.value,
            "source_truncated_start": self.source_truncated_start,
            "truncated": self.truncated,
            "overtime": self.overtime,
            "stages": stages,
            "state_intervals": [interval.to_dict() for interval in self.intervals],
            "evidence": list(self.evidence),
            "conflicts": list(self.conflicts),
            "critical_ambiguities": [ambiguity.to_dict() for ambiguity in self.ambiguities],
            **({"machine_read": True, "live_play_ms": self.live_play_ms} if self.machine_read else {}),
        }


@dataclass(frozen=True)
class MapGameState:
    start_ms: int
    end_ms: int
    completion: CompletionStatus
    rounds: Tuple[OfficialRound, ...]
    broadcast_intervals: Tuple[BroadcastInterval, ...]
    terminal_evidence: Tuple[Mapping[str, object], ...]
    confidence: ConfidenceState
    evidence: Tuple[str, ...]
    conflicts: Tuple[str, ...]
    ambiguities: Tuple[CriticalAmbiguity, ...]
    truncation_reasons: Tuple[TruncationReason, ...]

    @property
    def ready_rounds(self) -> tuple[OfficialRound, ...]:
        return tuple(round_ for round_ in self.rounds if round_.ready)

    @property
    def live_owned_rounds(self) -> tuple[OfficialRound, ...]:
        return tuple(round_ for round_ in self.rounds if round_.live_owned)

    @property
    def machine_read_rounds(self) -> tuple[OfficialRound, ...]:
        return tuple(round_ for round_ in self.rounds if round_.machine_read)

    @property
    def sampled_rounds(self) -> tuple[OfficialRound, ...]:
        """Rounds whose live footage is searched for gameplay facts."""

        return tuple(round_ for round_ in self.rounds if round_.live_owned or round_.machine_play_seen)

    def to_dict(self) -> dict[str, object]:
        return {
            "map_game": {
                "completion": self.completion.value,
                "start_ms": self.start_ms,
                "end_ms": self.end_ms,
                "broadcast_intervals": [
                    interval.to_dict() for interval in self.broadcast_intervals
                ],
                "rounds": [round_.to_dict() for round_ in self.rounds],
                "terminal_evidence": [dict(row) for row in self.terminal_evidence],
                "evidence": list(self.evidence),
                "conflicts": list(self.conflicts),
                "critical_ambiguities": [
                    ambiguity.to_dict() for ambiguity in self.ambiguities
                ],
                "truncation_reasons": [reason.value for reason in self.truncation_reasons],
                "confidence": self.confidence.value,
            }
        }
