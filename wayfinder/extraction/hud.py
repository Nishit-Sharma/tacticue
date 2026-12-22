from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Mapping, Sequence, Tuple

from .contract import ContractError


class TimerMode(str, Enum):
    SETUP = "setup"
    LIVE = "live"
    PLANTED = "planted"
    PAUSED = "paused"
    EXPIRED = "expired"


@dataclass(frozen=True)
class HUDSignal:
    """One timestamped, untrusted HUD observation; missing values stay missing."""

    timestamp_ms: int
    overlay_present: bool | None = None
    overlay_layout: str | None = None
    left_score: int | None = None
    right_score: int | None = None
    timer_seconds: int | None = None
    timer_mode: TimerMode | None = None
    left_team_name: str | None = None
    right_team_name: str | None = None
    left_team_color: str | None = None
    right_team_color: str | None = None
    slate: str | None = None
    round_number: int | None = None
    confidence: float = 0.0
    evidence: Tuple[str, ...] = ()
    conflicts: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.timestamp_ms, bool) or self.timestamp_ms < 0:
            raise ContractError("HUD timestamp must be non-negative")
        if self.overlay_present is not None and not isinstance(self.overlay_present, bool):
            raise ContractError("overlay_present must be boolean or None")
        if not 0.0 <= self.confidence <= 1.0:
            raise ContractError("HUD confidence must be in [0, 1]")
        for value in (self.left_score, self.right_score, self.timer_seconds):
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value < 0
            ):
                raise ContractError("HUD numeric candidates must be non-negative integers or None")
        if self.round_number is not None and (
            isinstance(self.round_number, bool)
            or not isinstance(self.round_number, int)
            or self.round_number < 1
        ):
            raise ContractError("HUD round number must be a positive integer or None")
        if self.timer_mode is not None and not isinstance(self.timer_mode, TimerMode):
            try:
                object.__setattr__(self, "timer_mode", TimerMode(self.timer_mode))
            except ValueError as exc:
                raise ContractError(f"unknown timer mode: {self.timer_mode}") from exc

    @property
    def score(self) -> tuple[int, int] | None:
        if self.left_score is None or self.right_score is None:
            return None
        return self.left_score, self.right_score

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp_ms": self.timestamp_ms,
            "overlay_present": self.overlay_present,
            "overlay_layout": self.overlay_layout,
            "left_score": self.left_score,
            "right_score": self.right_score,
            "timer_seconds": self.timer_seconds,
            "timer_mode": self.timer_mode.value if self.timer_mode else None,
            "left_team_name": self.left_team_name,
            "right_team_name": self.right_team_name,
            "left_team_color": self.left_team_color,
            "right_team_color": self.right_team_color,
            "slate": self.slate,
            "round_number": self.round_number,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
            "conflicts": list(self.conflicts),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> HUDSignal:
        return cls(
            **{
                **value,
                "evidence": tuple(value.get("evidence", ())),
                "conflicts": tuple(value.get("conflicts", ())),
            }
        )


def annotate_hud_sequence(signals: Sequence[HUDSignal]) -> tuple[HUDSignal, ...]:
    """Attach candidate score-change evidence without filling any missing OCR values."""

    ordered = sorted(signals, key=lambda signal: signal.timestamp_ms)
    if len({signal.timestamp_ms for signal in ordered}) != len(ordered):
        raise ContractError("HUD observations must have unique timestamps")

    annotated = []
    previous_score: tuple[int, int] | None = None
    for signal in ordered:
        evidence = list(signal.evidence)
        conflicts = list(signal.conflicts)
        if signal.overlay_present is False:
            evidence.append("hud_overlay_absent")
            if any(
                value is not None
                for value in (
                    signal.left_score,
                    signal.right_score,
                    signal.timer_seconds,
                    signal.left_team_name,
                    signal.right_team_name,
                )
            ):
                conflicts.append("hud_values_without_overlay")
        elif signal.overlay_present is True:
            evidence.append("hud_overlay_present")
        if signal.overlay_layout is not None:
            evidence.append(f"hud_layout:{signal.overlay_layout}")
        if signal.timer_mode is not None:
            evidence.append(f"timer_mode:{signal.timer_mode.value}")
        if signal.left_team_name is not None or signal.right_team_name is not None:
            evidence.append("team_name_candidate")
        if signal.left_team_color is not None or signal.right_team_color is not None:
            evidence.append("team_color_candidate")
        if signal.slate is not None:
            evidence.append(f"hud_slate:{signal.slate}")

        score = signal.score
        plausible_score = score is not None and signal.overlay_present is True
        if plausible_score and previous_score is not None and score != previous_score:
            left_change = score[0] - previous_score[0]
            right_change = score[1] - previous_score[1]
            if (left_change, right_change) in {(1, 0), (0, 1)}:
                evidence.append(
                    "left_score_increment" if left_change else "right_score_increment"
                )
            else:
                conflicts.append("implausible_score_transition")
                plausible_score = False
        if plausible_score:
            previous_score = score

        annotated.append(
            replace(
                signal,
                evidence=tuple(dict.fromkeys(evidence)),
                conflicts=tuple(dict.fromkeys(conflicts)),
            )
        )
    return tuple(annotated)
