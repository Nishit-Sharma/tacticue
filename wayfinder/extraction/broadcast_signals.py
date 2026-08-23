from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from statistics import median
from typing import Sequence, Tuple

from .contract import ContractError
from .hud import HUDSignal, TimerMode, annotate_hud_sequence


class BroadcastState(str, Enum):
    UNKNOWN = "unknown"
    PRE_MAP = "pre_map"
    LIVE_OBSERVER_FEED = "live_observer_feed"
    REPLAY = "replay"
    REPLAY_TRANSITION = "replay_transition"
    PAUSE_TIMEOUT = "pause_timeout"
    DESK_INTERMISSION = "desk_intermission"
    HALFTIME = "halftime"
    MAP_END = "map_end"


@dataclass(frozen=True)
class BroadcastSample:
    """Cheap per-frame candidates. They are evidence, never Broadcast State truth."""

    timestamp_ms: int
    hud: HUDSignal | None = None
    observer_feed: bool | None = None
    replay_bug: bool | None = None
    wipe_transition: bool | None = None
    pause_slate: bool | None = None
    desk_layout: bool | None = None
    halftime_slate: bool | None = None
    post_map_slate: bool | None = None
    map_or_agent_select_slate: bool | None = None
    confidence: float = 0.0
    evidence: Tuple[str, ...] = ()
    conflicts: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.timestamp_ms, bool) or self.timestamp_ms < 0:
            raise ContractError("broadcast sample timestamp must be non-negative")
        if self.hud is not None and self.hud.timestamp_ms != self.timestamp_ms:
            raise ContractError("HUD and broadcast sample timestamps must match")
        if not 0.0 <= self.confidence <= 1.0:
            raise ContractError("broadcast sample confidence must be in [0, 1]")
        for value in (
            self.observer_feed,
            self.replay_bug,
            self.wipe_transition,
            self.pause_slate,
            self.desk_layout,
            self.halftime_slate,
            self.post_map_slate,
            self.map_or_agent_select_slate,
        ):
            if value is not None and not isinstance(value, bool):
                raise ContractError("broadcast candidate markers must be boolean or None")


@dataclass(frozen=True)
class BroadcastInterval:
    start_ms: int
    end_ms: int
    state: BroadcastState
    confidence: float
    evidence: Tuple[str, ...] = ()
    conflicts: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.start_ms < 0 or self.end_ms <= self.start_ms:
            raise ContractError("broadcast intervals must be non-empty and ordered")
        if not 0.0 <= self.confidence <= 1.0:
            raise ContractError("broadcast interval confidence must be in [0, 1]")

    def to_dict(self) -> dict[str, object]:
        return {
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "state": self.state.value,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
            "conflicts": list(self.conflicts),
        }


@dataclass(frozen=True)
class _ClassifiedSample:
    sample: BroadcastSample
    state: BroadcastState
    evidence: Tuple[str, ...]
    conflicts: Tuple[str, ...]


def _classify(sample: BroadcastSample) -> _ClassifiedSample:
    evidence = list(sample.evidence)
    conflicts = list(sample.conflicts)
    hud = sample.hud
    if hud is not None:
        evidence.extend(hud.evidence)
        conflicts.extend(hud.conflicts)
    slate = hud.slate if hud is not None else None

    if sample.wipe_transition:
        state, marker = BroadcastState.REPLAY_TRANSITION, "wipe_transition"
    elif sample.post_map_slate or slate == "post_map":
        state, marker = BroadcastState.MAP_END, "post_map_slate"
    elif sample.halftime_slate or slate == "halftime":
        state, marker = BroadcastState.HALFTIME, "halftime_slate"
    elif sample.pause_slate or slate == "pause_timeout" or (
        hud is not None and hud.timer_mode == TimerMode.PAUSED
    ):
        state, marker = BroadcastState.PAUSE_TIMEOUT, "pause_slate"
    elif sample.desk_layout or slate == "desk_intermission":
        state, marker = BroadcastState.DESK_INTERMISSION, "desk_layout"
    elif sample.replay_bug:
        state, marker = BroadcastState.REPLAY, "replay_bug"
    elif sample.map_or_agent_select_slate or slate in {"map_slate", "agent_select"}:
        state, marker = BroadcastState.PRE_MAP, "map_or_agent_select_slate"
    elif sample.observer_feed is True and hud is not None and hud.overlay_present is True:
        state, marker = BroadcastState.LIVE_OBSERVER_FEED, "observer_feed_with_hud"
    else:
        state, marker = BroadcastState.UNKNOWN, "insufficient_broadcast_evidence"
        if sample.observer_feed is True and hud is not None and hud.overlay_present is False:
            conflicts.append("observer_feed_without_hud_overlay")

    evidence.append(marker)
    return _ClassifiedSample(
        sample,
        state,
        tuple(dict.fromkeys(evidence)),
        tuple(dict.fromkeys(conflicts)),
    )


def _smooth(
    classified: Sequence[_ClassifiedSample], min_run_samples: int
) -> tuple[_ClassifiedSample, ...]:
    runs: list[tuple[int, int, BroadcastState]] = []
    start = 0
    for index in range(1, len(classified) + 1):
        if index == len(classified) or classified[index].state != classified[start].state:
            runs.append((start, index, classified[start].state))
            start = index

    states = [item.state for item in classified]
    for run_index, (start, end, state) in enumerate(runs):
        if end - start >= min_run_samples:
            continue
        previous = runs[run_index - 1] if run_index else None
        following = runs[run_index + 1] if run_index + 1 < len(runs) else None
        if (
            previous is not None
            and following is not None
            and previous[2] == following[2]
            and previous[1] - previous[0] >= min_run_samples
            and following[1] - following[0] >= min_run_samples
        ):
            replacement = previous[2]
        else:
            replacement = BroadcastState.UNKNOWN
        states[start:end] = [replacement] * (end - start)

    return tuple(
        _ClassifiedSample(
            item.sample,
            state,
            item.evidence,
            item.conflicts
            + (("temporal_support_below_minimum",) if state != item.state else ()),
        )
        for item, state in zip(classified, states)
    )


def extract_broadcast_intervals(
    samples: Sequence[BroadcastSample],
    *,
    end_ms: int | None = None,
    min_run_samples: int = 2,
) -> tuple[BroadcastInterval, ...]:
    """Fuse point candidates into half-open intervals; no lone frame can create a state."""

    if min_run_samples < 2:
        raise ContractError("temporal smoothing requires at least two supporting samples")
    if not samples:
        return ()

    ordered = sorted(samples, key=lambda sample: sample.timestamp_ms)
    timestamps = [sample.timestamp_ms for sample in ordered]
    if len(set(timestamps)) != len(timestamps):
        raise ContractError("broadcast samples must have unique timestamps")

    hud_by_timestamp = {
        hud.timestamp_ms: hud
        for hud in annotate_hud_sequence([sample.hud for sample in ordered if sample.hud])
    }
    normalized = [
        replace(sample, hud=hud_by_timestamp.get(sample.timestamp_ms)) for sample in ordered
    ]
    classified = _smooth([_classify(sample) for sample in normalized], min_run_samples)

    if end_ms is None:
        step = int(median(b - a for a, b in zip(timestamps, timestamps[1:]))) if len(timestamps) > 1 else 1
        end_ms = timestamps[-1] + max(step, 1)
    if end_ms <= timestamps[-1]:
        raise ContractError("end_ms must be after the final broadcast sample")

    intervals = []
    start = 0
    for index in range(1, len(classified) + 1):
        if index == len(classified) or classified[index].state != classified[start].state:
            rows = classified[start:index]
            interval_end = timestamps[index] if index < len(timestamps) else end_ms
            evidence = tuple(dict.fromkeys(item for row in rows for item in row.evidence))
            conflicts = tuple(dict.fromkeys(item for row in rows for item in row.conflicts))
            intervals.append(
                BroadcastInterval(
                    start_ms=timestamps[start],
                    end_ms=interval_end,
                    state=rows[0].state,
                    confidence=sum(row.sample.confidence for row in rows) / len(rows),
                    evidence=evidence,
                    conflicts=conflicts,
                )
            )
            start = index
    return tuple(intervals)
