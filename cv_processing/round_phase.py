from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple


class RoundPhase(str, Enum):
    EARLY = "early"
    MID = "mid"
    LATE = "late"
    END = "end"


@dataclass(frozen=True)
class SampleSignal:
    timestamp_ms: int
    round_number_ocr: Optional[int] = None
    round_timer_seconds: Optional[int] = None
    bomb_planted: bool = False
    is_replay: bool = False
    is_scoreboard_trusted: bool = True


@dataclass
class RoundPhaseConfig:
    dedupe_window_ms: int = 5_000
    min_timer_jump_s_for_new_round: int = 25
    min_gap_ms_for_new_round: int = 20_000
    max_round_increment: int = 2
    insert_initial_round_if_late_ms: int = 10_000
    timer_early_threshold_s: int = 80
    timer_mid_threshold_s: int = 40
    timer_end_threshold_s: int = 20
    fallback_early_share: float = 0.30
    fallback_mid_share: float = 0.65
    fallback_end_share: float = 0.92
    post_plant_promote_to_late: bool = True
    reason_priority: Tuple[str, ...] = (
        "round_ocr_increase",
        "timer_reset",
        "gap_detected",
        "initial",
        "auto_initial",
    )


@dataclass(frozen=True)
class PhaseInterval:
    round_number: int
    phase: RoundPhase
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class RoundRecord:
    number: int
    start_ts: int
    end_ts: int
    start_reason: str
    ocr_round_label: Optional[int] = None
    confidence: float = 1.0
    warnings: Tuple[str, ...] = ()


@dataclass
class RoundSegmentationResult:
    rounds: List[RoundRecord] = field(default_factory=list)
    phase_intervals: List[PhaseInterval] = field(default_factory=list)
    phase_by_ts: Dict[int, RoundPhase] = field(default_factory=dict)
    round_by_ts: Dict[int, int] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def phase_at(self, timestamp_ms: int) -> Optional[RoundPhase]:
        exact = self.phase_by_ts.get(timestamp_ms)
        if exact is not None:
            return exact
        for interval in self.phase_intervals:
            if interval.start_ms <= timestamp_ms <= interval.end_ms:
                return interval.phase
        return None

    def round_at(self, timestamp_ms: int) -> Optional[int]:
        exact = self.round_by_ts.get(timestamp_ms)
        if exact is not None:
            return exact
        for rec in self.rounds:
            if rec.start_ts <= timestamp_ms <= rec.end_ts:
                return rec.number
        return None


def _coerce_round_number(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        num = int(value)
    else:
        try:
            num = int(str(value).strip())
        except Exception:
            return None
    if 1 <= num <= 30:
        return num
    return None


def _reason_priority_map(config: RoundPhaseConfig) -> Dict[str, int]:
    return {reason: idx for idx, reason in enumerate(config.reason_priority)}


def _dedupe_candidates(
    candidates: List[Tuple[int, Optional[int], str]], config: RoundPhaseConfig
) -> List[Tuple[int, Optional[int], str]]:
    if not candidates:
        return []
    priority_map = _reason_priority_map(config)
    deduped: List[Tuple[int, Optional[int], str]] = []

    for ts, rn, reason in sorted(candidates, key=lambda c: c[0]):
        if not deduped:
            deduped.append((ts, rn, reason))
            continue
        last_ts, last_rn, last_reason = deduped[-1]
        if ts - last_ts > config.dedupe_window_ms:
            deduped.append((ts, rn, reason))
            continue

        current_priority = priority_map.get(reason, len(priority_map))
        previous_priority = priority_map.get(last_reason, len(priority_map))

        replace = False
        if current_priority < previous_priority:
            replace = True
        elif current_priority == previous_priority:
            if rn is not None and last_rn is None:
                replace = True
            elif rn is not None and last_rn is not None and rn > last_rn:
                replace = True

        if replace:
            deduped[-1] = (ts, rn, reason)

    return deduped


def _phase_from_timer(timer_s: Optional[int], config: RoundPhaseConfig) -> Optional[RoundPhase]:
    if timer_s is None:
        return None
    if timer_s >= config.timer_early_threshold_s:
        return RoundPhase.EARLY
    if timer_s >= config.timer_mid_threshold_s:
        return RoundPhase.MID
    if timer_s > config.timer_end_threshold_s:
        return RoundPhase.LATE
    return RoundPhase.END


def _phase_from_relative_position(
    timestamp_ms: int, start_ms: int, end_ms: int, config: RoundPhaseConfig
) -> RoundPhase:
    duration = max(1, end_ms - start_ms)
    rel = max(0.0, min(1.0, (timestamp_ms - start_ms) / duration))
    if rel < config.fallback_early_share:
        return RoundPhase.EARLY
    if rel < config.fallback_mid_share:
        return RoundPhase.MID
    if rel < config.fallback_end_share:
        return RoundPhase.LATE
    return RoundPhase.END


def segment_match_rounds(
    samples: Sequence[SampleSignal], config: Optional[RoundPhaseConfig] = None
) -> RoundSegmentationResult:
    cfg = config or RoundPhaseConfig()
    if not samples:
        return RoundSegmentationResult(
            diagnostics={
                "candidate_count": 0,
                "notes": ["No samples provided"],
            }
        )

    sorted_samples = sorted(samples, key=lambda s: int(s.timestamp_ms))
    first_ts = int(sorted_samples[0].timestamp_ms)
    last_ts = int(sorted_samples[-1].timestamp_ms)
    live_samples = [s for s in sorted_samples if not s.is_replay]
    if not live_samples:
        live_samples = sorted_samples

    candidates: List[Tuple[int, Optional[int], str]] = []
    first_live = live_samples[0]
    first_rn = _coerce_round_number(first_live.round_number_ocr)
    candidates.append((int(first_live.timestamp_ms), first_rn or 1, "initial"))

    for prev, current in zip(live_samples[:-1], live_samples[1:]):
        prev_ts = int(prev.timestamp_ms)
        curr_ts = int(current.timestamp_ms)
        prev_rn = _coerce_round_number(prev.round_number_ocr)
        curr_rn = _coerce_round_number(current.round_number_ocr)

        if curr_ts - prev_ts >= cfg.min_gap_ms_for_new_round:
            candidates.append((curr_ts, curr_rn, "gap_detected"))

        if (
            prev_rn is not None
            and curr_rn is not None
            and curr_rn > prev_rn
            and (curr_rn - prev_rn) <= cfg.max_round_increment
        ):
            candidates.append((curr_ts, curr_rn, "round_ocr_increase"))

        prev_timer = prev.round_timer_seconds
        curr_timer = current.round_timer_seconds
        if (
            prev_timer is not None
            and curr_timer is not None
            and (curr_timer - prev_timer) >= cfg.min_timer_jump_s_for_new_round
        ):
            candidates.append((curr_ts, curr_rn, "timer_reset"))

    deduped = _dedupe_candidates(candidates, cfg)

    if deduped and (deduped[0][0] - first_ts) > cfg.insert_initial_round_if_late_ms:
        deduped.insert(0, (first_ts, 1, "auto_initial"))

    corrected: List[Tuple[int, int, str, Optional[int]]] = []
    last_round_number = 0
    for ts, rn, reason in deduped:
        resolved_rn = _coerce_round_number(rn)
        if resolved_rn is None:
            resolved_rn = last_round_number + 1 if last_round_number > 0 else 1
        elif resolved_rn <= last_round_number:
            resolved_rn = last_round_number + 1
        last_round_number = resolved_rn
        corrected.append((int(ts), resolved_rn, reason, _coerce_round_number(rn)))

    rounds: List[RoundRecord] = []
    for idx, (start_ts, rn, reason, ocr_rn) in enumerate(corrected):
        next_start = corrected[idx + 1][0] if idx + 1 < len(corrected) else None
        end_ts = (next_start - 1) if next_start is not None else last_ts
        end_ts = max(start_ts, end_ts)
        confidence = 1.0 if reason in {"round_ocr_increase", "initial"} else 0.75
        rounds.append(
            RoundRecord(
                number=rn,
                start_ts=start_ts,
                end_ts=end_ts,
                start_reason=reason,
                ocr_round_label=ocr_rn,
                confidence=confidence,
            )
        )

    phase_by_ts: Dict[int, RoundPhase] = {}
    round_by_ts: Dict[int, int] = {}
    intervals: List[PhaseInterval] = []

    for rec in rounds:
        round_samples = [
            s for s in sorted_samples if rec.start_ts <= int(s.timestamp_ms) <= rec.end_ts
        ]
        if not round_samples:
            fallback_phase = RoundPhase.EARLY
            phase_by_ts[rec.start_ts] = fallback_phase
            round_by_ts[rec.start_ts] = rec.number
            intervals.append(
                PhaseInterval(
                    round_number=rec.number,
                    phase=fallback_phase,
                    start_ms=rec.start_ts,
                    end_ms=rec.end_ts,
                )
            )
            continue

        current_interval_phase: Optional[RoundPhase] = None
        current_interval_start: Optional[int] = None
        previous_ts: Optional[int] = None

        for sample in round_samples:
            ts = int(sample.timestamp_ms)
            phase = _phase_from_timer(sample.round_timer_seconds, cfg)
            if phase is None:
                phase = _phase_from_relative_position(ts, rec.start_ts, rec.end_ts, cfg)

            if sample.bomb_planted and cfg.post_plant_promote_to_late:
                if phase in {RoundPhase.EARLY, RoundPhase.MID}:
                    phase = RoundPhase.LATE

            phase_by_ts[ts] = phase
            round_by_ts[ts] = rec.number

            if current_interval_phase is None:
                current_interval_phase = phase
                current_interval_start = ts
            elif phase != current_interval_phase:
                intervals.append(
                    PhaseInterval(
                        round_number=rec.number,
                        phase=current_interval_phase,
                        start_ms=current_interval_start if current_interval_start is not None else ts,
                        end_ms=previous_ts if previous_ts is not None else ts,
                    )
                )
                current_interval_phase = phase
                current_interval_start = ts
            previous_ts = ts

        intervals.append(
            PhaseInterval(
                round_number=rec.number,
                phase=current_interval_phase or RoundPhase.EARLY,
                start_ms=current_interval_start if current_interval_start is not None else rec.start_ts,
                end_ms=previous_ts if previous_ts is not None else rec.end_ts,
            )
        )

    return RoundSegmentationResult(
        rounds=rounds,
        phase_intervals=intervals,
        phase_by_ts=phase_by_ts,
        round_by_ts=round_by_ts,
        diagnostics={
            "candidate_count": len(candidates),
            "deduped_count": len(deduped),
            "round_count": len(rounds),
            "sample_count": len(sorted_samples),
            "live_sample_count": len(live_samples),
        },
    )


def legacy_phase_bin(phase: Optional[RoundPhase]) -> str:
    if phase == RoundPhase.EARLY:
        return "early_round"
    if phase == RoundPhase.MID:
        return "mid_round"
    # Keep compatibility: end is grouped under late unless callers opt in.
    return "late_round"


def attach_round_phase_metadata(
    events: List[Dict[str, Any]], segmentation: RoundSegmentationResult
) -> List[Dict[str, Any]]:
    if not events:
        return events

    sorted_rounds = sorted(segmentation.rounds, key=lambda r: r.start_ts)

    for event in events:
        ts = int(event.get("timestamp_ms", 0))
        round_number = segmentation.round_at(ts)
        if round_number is None:
            for rec in sorted_rounds:
                if rec.start_ts <= ts <= rec.end_ts:
                    round_number = rec.number
                    break
        phase = segmentation.phase_at(ts)

        details = event.get("details")
        if not isinstance(details, dict):
            details = {}

        if round_number is not None:
            details["round_number"] = round_number
        if phase is not None:
            details["round_phase"] = phase.value
            details["round_phase_bin"] = legacy_phase_bin(phase)
        event["details"] = details

    return events

