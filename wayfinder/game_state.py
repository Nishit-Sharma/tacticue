from __future__ import annotations

from dataclasses import dataclass, replace
from statistics import median
from typing import Iterable, Sequence, Tuple

from .extraction.broadcast_signals import BroadcastInterval, BroadcastState
from .extraction.contract import ContractError
from .rounds import (
    Boundary,
    CompletionStatus,
    ConfidenceState,
    CriticalAmbiguity,
    MapGameState,
    OfficialRound,
    RoundIntervalKind,
    RoundSide,
    RoundSignal,
    RoundSignalKind,
    SpikeState,
    RoundStateInterval,
    TruncationReason,
)


_ROUND_EVIDENCE_STATE = BroadcastState.LIVE_OBSERVER_FEED
_LOST_STATES = {
    BroadcastState.UNKNOWN,
    BroadcastState.REPLAY,
    BroadcastState.REPLAY_TRANSITION,
    BroadcastState.DESK_INTERMISSION,
    BroadcastState.HALFTIME,
    BroadcastState.MAP_END,
}
_READER_ONLY_KINDS = {RoundSignalKind.IN_VIEW, RoundSignalKind.LIVE_PLAY, RoundSignalKind.LAST_VIEW}


@dataclass(frozen=True)
class _FusedSignal:
    kind: RoundSignalKind
    round_number: int | None
    boundary: Boundary
    score: tuple[int, int] | None
    side: RoundSide | None
    winner: str | None
    spike_state: SpikeState | None
    reviewed: bool

    @property
    def accepted(self) -> bool:
        return self.boundary.confidence == ConfidenceState.CORROBORATED


def reconstruct_game_state(
    broadcast_intervals: Sequence[BroadcastInterval],
    signals: Iterable[RoundSignal],
    *,
    gaps: Sequence[CriticalAmbiguity] | None = None,
    corroboration_window_ms: int = 1_000,
    min_signal_confidence: float = 0.70,
) -> MapGameState:
    """Build official truth only from corroborated semantic evidence events.

    With `gaps`, the signals are the scoreboard reader's own. Its Rounds are kept as unreviewed,
    and each gap says why a fact about one of them is unknown.

    Timer resets, timestamp gaps, the first source frame, and EOF are deliberately
    absent from this contract, so none can create a Round or complete a Map Game.
    """

    intervals = tuple(sorted(broadcast_intervals, key=lambda row: row.start_ms))
    _validate_intervals(intervals)
    signals = tuple(signals)
    if gaps is not None and (signals or gaps):
        return _machine_read_state(intervals, signals, gaps)
    if any(row.kind in _READER_ONLY_KINDS for row in signals):
        raise ContractError("only the scoreboard reader can state when a Round was in view")
    if corroboration_window_ms < 0:
        raise ContractError("corroboration_window_ms must be non-negative")
    if not 0.0 <= min_signal_confidence <= 1.0:
        raise ContractError("min_signal_confidence must be in [0, 1]")

    eligible: list[RoundSignal] = []
    map_conflicts: list[str] = [
        conflict for interval in intervals for conflict in interval.conflicts
    ]
    for signal in sorted(signals, key=lambda row: row.timestamp_ms):
        state = _state_at(intervals, signal.timestamp_ms)
        allowed = state == _ROUND_EVIDENCE_STATE or (
            signal.kind == RoundSignalKind.TERMINAL_SCORE
            and state in {_ROUND_EVIDENCE_STATE, BroadcastState.MAP_END}
        )
        if not allowed:
            map_conflicts.append(
                f"excluded_{state.value if state else 'outside'}:{signal.kind.value}:"
                f"{signal.source_id}@{signal.timestamp_ms}"
            )
            continue
        eligible.append(signal)

    fused = _fuse_signals(
        eligible,
        window_ms=corroboration_window_ms,
        min_confidence=min_signal_confidence,
    )
    by_round: dict[int, dict[RoundSignalKind, list[_FusedSignal]]] = {}
    terminal_candidates: list[_FusedSignal] = []
    for row in fused:
        if row.kind == RoundSignalKind.TERMINAL_SCORE:
            terminal_candidates.append(row)
        elif row.round_number is not None:
            by_round.setdefault(row.round_number, {}).setdefault(row.kind, []).append(row)

    map_ambiguities: list[CriticalAmbiguity] = []
    official_rounds: list[OfficialRound] = []
    accepted_numbers = sorted(
        number
        for number, groups in by_round.items()
        if any(row.accepted for rows in groups.values() for row in rows)
    )
    for number in accepted_numbers:
        groups = by_round[number]
        setup, setup_conflicts = _choose(groups.get(RoundSignalKind.SETUP, ()), first=True)
        live, live_conflicts = _choose(groups.get(RoundSignalKind.LIVE_START, ()), first=True)
        final, final_conflicts = _choose(
            groups.get(RoundSignalKind.FINAL_ROUND_OUTCOME, ()), first=False
        )
        outcome, outcome_conflicts = _choose(
            groups.get(RoundSignalKind.ROUND_OUTCOME, ()), first=False
        )
        outcome = final or outcome
        conflicts = setup_conflicts + live_conflicts + final_conflicts + outcome_conflicts

        start_boundary = setup or live
        if start_boundary is None:
            map_ambiguities.append(
                _ambiguity(
                    "outcome_without_round_start",
                    "A corroborated outcome has no corroborated Setup or live start.",
                    (outcome.boundary.timestamp_ms if outcome else intervals[0].start_ms),
                    number,
                )
            )
            continue
        source_truncated_start = setup is None
        start_ms = start_boundary.boundary.timestamp_ms
        live_start_ms = live.boundary.timestamp_ms if live else None
        resolution_ms = outcome.boundary.timestamp_ms if outcome else None
        round_ambiguities: list[CriticalAmbiguity] = []

        if setup is None:
            round_ambiguities.append(
                _ambiguity(
                    "missing_setup",
                    "The source begins after this Round's Setup boundary.",
                    start_ms,
                    number,
                )
            )
        if live is None:
            round_ambiguities.append(
                _ambiguity(
                    "missing_live_start",
                    "Live start is not corroborated.",
                    start_ms,
                    number,
                )
            )
        if outcome is None:
            round_ambiguities.append(
                _ambiguity(
                    "missing_round_outcome",
                    "Official Round resolution is not corroborated.",
                    live_start_ms or start_ms,
                    number,
                )
            )

        boundary_end = resolution_ms if resolution_ms is not None else _last_signal_ms(groups)
        lost = (
            _first_lost_interval(intervals, live_start_ms, boundary_end)
            if live_start_ms is not None and boundary_end is not None
            else None
        )
        if lost is not None:
            round_ambiguities.append(
                CriticalAmbiguity(
                    "lost_game_state",
                    f"{lost.state.value} interrupts official live-play evidence.",
                    lost.start_ms,
                    lost.end_ms,
                    number,
                )
            )
            conflicts.append(f"lost_game_state:{lost.state.value}@{lost.start_ms}")
            resolution_ms = None
            outcome = None

        if resolution_ms is not None:
            live_interval = _state_interval_at(intervals, resolution_ms, _ROUND_EVIDENCE_STATE)
            end_ms = live_interval.end_ms if live_interval is not None else resolution_ms + 1
            next_setup = _next_accepted_setup(by_round, number)
            if next_setup is not None:
                end_ms = min(end_ms, next_setup)
        else:
            last_corrob = max(
                start_ms,
                live_start_ms or start_ms,
                _last_accepted_signal_ms(groups, default=start_ms),
            )
            end_ms = min(lost.start_ms, last_corrob + 1) if lost else last_corrob + 1
        end_ms = max(start_ms + 1, end_ms)

        facts = [row for row in (setup, live, outcome) if row is not None]
        score_before = (setup.score if setup else None) or (live.score if live else None)
        score_after = outcome.score if outcome else None
        side = _first_value(facts, "side")
        winner = outcome.winner if outcome else None
        spike_state = outcome.spike_state if outcome else _last_value(facts, "spike_state")
        if setup is not None:
            score_before = setup.score or score_before
        if score_before is not None and score_after is not None:
            change = score_after[0] - score_before[0], score_after[1] - score_before[1]
            if change not in {(1, 0), (0, 1)}:
                conflicts.append(f"implausible_score_transition:{score_before}->{score_after}")
                round_ambiguities.append(
                    _ambiguity(
                        "score_transition_conflict",
                        "The corroborated scores do not advance by one official Round.",
                        resolution_ms or end_ms - 1,
                        number,
                    )
                )

        for conflict in conflicts + [
            item for row in facts for item in row.boundary.conflicts
        ]:
            if conflict.startswith(("conflicting_", "multiple_")):
                round_ambiguities.append(
                    _ambiguity(
                        "boundary_evidence_conflict",
                        f"Official boundary evidence conflicts: {conflict}.",
                        start_ms,
                        number,
                    )
                )

        evidence = tuple(
            dict.fromkeys(item for row in facts for item in row.boundary.evidence)
        )
        conflicts.extend(item for row in facts for item in row.boundary.conflicts)
        confidence = (
            ConfidenceState.UNRESOLVED
            if round_ambiguities
            else ConfidenceState.CORROBORATED
        )
        round_intervals = _round_intervals(
            intervals,
            start_ms=start_ms,
            end_ms=end_ms,
            live_start_ms=live_start_ms,
            resolution_ms=resolution_ms,
        )
        official_rounds.append(
            OfficialRound(
                number=number,
                start_ms=start_ms,
                end_ms=end_ms,
                live_start_ms=live_start_ms,
                resolution_ms=resolution_ms,
                score_before=score_before,
                score_after=score_after,
                side=side,
                winner=winner,
                spike_state=spike_state,
                confidence=confidence,
                evidence=evidence,
                conflicts=tuple(dict.fromkeys(conflicts)),
                ambiguities=tuple(round_ambiguities),
                intervals=round_intervals,
                source_truncated_start=source_truncated_start,
                truncated=source_truncated_start or any(
                    ambiguity.code
                    in {
                        "missing_live_start",
                        "missing_round_outcome",
                        "lost_game_state",
                        "score_transition_conflict",
                        "boundary_evidence_conflict",
                    }
                    for ambiguity in round_ambiguities
                ),
            )
        )

    official_rounds = _check_round_order_and_sides(official_rounds)

    if not official_rounds:
        start = intervals[0].start_ms if intervals else 0
        end = intervals[-1].end_ms if intervals else start + 1
        map_ambiguities.append(
            CriticalAmbiguity(
                "no_corroborated_round_truth",
                "No reviewed or independently corroborated Round boundary evidence is available.",
                start,
                end,
            )
        )

    for row in fused:
        if row.accepted:
            continue
        timestamp = row.boundary.timestamp_ms
        ambiguity = _ambiguity(
            "uncorroborated_round_boundary",
            f"{row.kind.value} has only one independent evidence source.",
            timestamp,
            row.round_number,
        )
        if row.round_number is None or not _attach_ambiguity(official_rounds, ambiguity):
            map_ambiguities.append(ambiguity)

    terminal, terminal_conflicts = _choose(terminal_candidates, first=False)
    map_conflicts.extend(terminal_conflicts)
    final_rows = [
        row
        for row in fused
        if row.kind == RoundSignalKind.FINAL_ROUND_OUTCOME and row.accepted
    ]
    final = max(final_rows, key=lambda row: row.boundary.timestamp_ms) if final_rows else None
    post_map = next(
        (row for row in intervals if row.state == BroadcastState.MAP_END), None
    )
    terminal_evidence: list[dict[str, object]] = []
    if final is not None:
        terminal_evidence.append(
            {"kind": "final_round_outcome", "timestamp_ms": final.boundary.timestamp_ms}
        )
    if terminal is not None:
        terminal_evidence.append(
            {"kind": "terminal_score", "timestamp_ms": terminal.boundary.timestamp_ms}
        )
    if post_map is not None:
        terminal_evidence.append(
            {"kind": "post_map_slate", "timestamp_ms": post_map.start_ms}
        )

    truncation_reasons: list[TruncationReason] = []
    if official_rounds and (
        official_rounds[0].number > 1 or official_rounds[0].source_truncated_start
    ):
        truncation_reasons.append(TruncationReason.LATE_START)
    if any(
        any(
            ambiguity.code in {"lost_game_state", "round_order_gap"}
            for ambiguity in round_.ambiguities
        )
        for round_ in official_rounds
    ):
        truncation_reasons.append(TruncationReason.LOST_GAME_STATE)
    terminal_confirmed = terminal is not None or post_map is not None
    final_round = (
        next((round_ for round_ in official_rounds if round_.number == final.round_number), None)
        if final is not None
        else None
    )
    if (
        final_round is None
        or final_round.resolution_ms is None
        or not terminal_confirmed
    ):
        truncation_reasons.append(TruncationReason.EARLY_EOF)

    truncation_reasons = list(dict.fromkeys(truncation_reasons))
    completion = (
        CompletionStatus.COMPLETE
        if not truncation_reasons
        else CompletionStatus.TRUNCATED
    )
    if completion == CompletionStatus.COMPLETE and post_map is not None:
        end_ms = post_map.end_ms
    elif completion == CompletionStatus.COMPLETE and terminal is not None:
        end_ms = max(
            terminal.boundary.timestamp_ms + 1,
            official_rounds[-1].end_ms if official_rounds else 0,
        )
    elif official_rounds:
        end_ms = official_rounds[-1].end_ms
    else:
        end_ms = intervals[0].start_ms + 1 if intervals else 1
    start_ms = official_rounds[0].start_ms if official_rounds else (
        intervals[0].start_ms if intervals else 0
    )

    all_round_ambiguities = [
        ambiguity for round_ in official_rounds for ambiguity in round_.ambiguities
    ]
    confidence = (
        ConfidenceState.UNRESOLVED
        if map_ambiguities or all_round_ambiguities
        else ConfidenceState.CORROBORATED
    )
    map_evidence = tuple(
        dict.fromkeys(
            item
            for row in fused
            if row.accepted
            for item in row.boundary.evidence
        )
    )
    return MapGameState(
        start_ms=start_ms,
        end_ms=max(start_ms + 1, end_ms),
        completion=completion,
        rounds=tuple(official_rounds),
        broadcast_intervals=intervals,
        terminal_evidence=tuple(terminal_evidence),
        confidence=confidence,
        evidence=map_evidence,
        conflicts=tuple(dict.fromkeys(map_conflicts)),
        ambiguities=tuple(map_ambiguities),
        truncation_reasons=tuple(truncation_reasons),
    )


def _machine_read_state(
    intervals: tuple[BroadcastInterval, ...],
    signals: Sequence[RoundSignal],
    gaps: Sequence[CriticalAmbiguity],
) -> MapGameState:
    """Keep the scoreboard reader's Rounds with every gap, and mark all of them unreviewed."""

    shown: dict[int, dict[RoundSignalKind, RoundSignal]] = {}
    for signal in signals:
        if signal.round_number is not None:
            shown.setdefault(signal.round_number, {})[signal.kind] = signal
    reasons: dict[int, list[CriticalAmbiguity]] = {}
    for gap in gaps:
        reasons.setdefault(gap.round_number, []).append(gap)
    terminal = next((row for row in signals if row.kind == RoundSignalKind.TERMINAL_SCORE), None)
    rounds = [
        _machine_read_round(number, shown.get(number, {}), tuple(reasons.get(number, ())), intervals)
        for number in sorted({*shown, *reasons})
    ]
    truncation = []
    if rounds[0].number > 1:
        truncation.append(TruncationReason.LATE_START)
    if any(row.number not in shown for row in rounds):
        truncation.append(TruncationReason.LOST_GAME_STATE)
    if terminal is None:
        truncation.append(TruncationReason.EARLY_EOF)
    start_ms, end_ms = rounds[0].start_ms, max(row.end_ms for row in rounds)
    return MapGameState(
        start_ms=start_ms,
        end_ms=end_ms,
        completion=CompletionStatus.TRUNCATED if truncation else CompletionStatus.COMPLETE,
        rounds=tuple(rounds),
        broadcast_intervals=intervals,
        terminal_evidence=(
            ({"kind": terminal.kind.value, "timestamp_ms": terminal.timestamp_ms},) if terminal else ()
        ),
        confidence=ConfidenceState.UNRESOLVED,
        evidence=tuple(dict.fromkeys(item for row in rounds for item in row.evidence)),
        conflicts=(),
        ambiguities=(
            CriticalAmbiguity(
                "machine_read_rounds",
                "The app read these rounds from the scoreboard. Nobody has reviewed them.",
                start_ms,
                end_ms,
            ),
        ),
        truncation_reasons=tuple(truncation),
    )


def _machine_read_round(
    number: int,
    facts: dict[RoundSignalKind, RoundSignal],
    reasons: tuple[CriticalAmbiguity, ...],
    intervals: tuple[BroadcastInterval, ...],
) -> OfficialRound:
    first, last = facts.get(RoundSignalKind.IN_VIEW), facts.get(RoundSignalKind.LAST_VIEW)
    start = facts.get(RoundSignalKind.LIVE_START)
    play = start or facts.get(RoundSignalKind.LIVE_PLAY)
    end = facts.get(RoundSignalKind.FINAL_ROUND_OUTCOME) or facts.get(RoundSignalKind.ROUND_OUTCOME)
    start_ms = first.timestamp_ms if first else reasons[0].start_ms
    end_ms = last.timestamp_ms + 1 if last else reasons[0].end_ms
    play_ms = play.timestamp_ms if play else None
    resolution_ms = end.timestamp_ms if end else None
    return OfficialRound(
        number=number,
        start_ms=start_ms,
        end_ms=end_ms,
        live_start_ms=start.timestamp_ms if start else None,
        resolution_ms=resolution_ms,
        score_before=first.score if first else None,
        score_after=last.score if last else None,
        side=first.side if first else None,
        winner=last.winner if last else None,
        spike_state=None,
        confidence=ConfidenceState.OBSERVED if facts else ConfidenceState.UNRESOLVED,
        evidence=tuple(f"{row.kind.value}:{row.source_id}@{row.timestamp_ms}" for row in facts.values()),
        conflicts=(),
        ambiguities=reasons,
        intervals=(
            _round_intervals(
                intervals, start_ms=start_ms, end_ms=end_ms, live_start_ms=play_ms, resolution_ms=resolution_ms
            )
            if facts
            else ()
        ),
        truncated=bool(reasons),
        machine_read=True,
        live_play_ms=play_ms,
    )


def _validate_intervals(intervals: Sequence[BroadcastInterval]) -> None:
    previous_end = -1
    for interval in intervals:
        if interval.start_ms < previous_end:
            raise ContractError("broadcast intervals must not overlap")
        previous_end = interval.end_ms


def _state_at(
    intervals: Sequence[BroadcastInterval], timestamp_ms: int
) -> BroadcastState | None:
    row = next(
        (
            interval
            for interval in intervals
            if interval.start_ms <= timestamp_ms < interval.end_ms
        ),
        None,
    )
    return row.state if row is not None else None


def _state_interval_at(
    intervals: Sequence[BroadcastInterval],
    timestamp_ms: int,
    state: BroadcastState,
) -> BroadcastInterval | None:
    return next(
        (
            interval
            for interval in intervals
            if interval.state == state
            and interval.start_ms <= timestamp_ms < interval.end_ms
        ),
        None,
    )


def _fuse_signals(
    signals: Sequence[RoundSignal], *, window_ms: int, min_confidence: float
) -> tuple[_FusedSignal, ...]:
    groups: dict[tuple[RoundSignalKind, int | None], list[RoundSignal]] = {}
    for signal in signals:
        groups.setdefault((signal.kind, signal.round_number), []).append(signal)

    fused: list[_FusedSignal] = []
    for (kind, round_number), rows in groups.items():
        cluster: list[RoundSignal] = []
        previous_ms: int | None = None
        for row in sorted(rows, key=lambda item: item.timestamp_ms):
            if cluster and previous_ms is not None and row.timestamp_ms - previous_ms > window_ms:
                fused.append(_fuse_cluster(kind, round_number, cluster, min_confidence))
                cluster = []
            cluster.append(row)
            previous_ms = row.timestamp_ms
        if cluster:
            fused.append(_fuse_cluster(kind, round_number, cluster, min_confidence))
    return tuple(sorted(fused, key=lambda row: row.boundary.timestamp_ms))


def _fuse_cluster(
    kind: RoundSignalKind,
    round_number: int | None,
    rows: Sequence[RoundSignal],
    min_confidence: float,
) -> _FusedSignal:
    reviewed = [row for row in rows if row.reviewed]
    credible = [row for row in rows if row.confidence >= min_confidence]
    support = reviewed or credible
    sources = {row.source_id for row in credible}
    if reviewed or len(sources) >= 2:
        state = ConfidenceState.CORROBORATED
    elif support:
        state = ConfidenceState.OBSERVED
    else:
        state = ConfidenceState.UNRESOLVED
    timestamp_rows = reviewed or credible or list(rows)
    conflicts = [item for row in rows for item in row.conflicts]
    facts = {}
    for name in ("score", "side", "winner", "spike_state"):
        reviewed_values = {
            getattr(row, name)
            for row in reviewed
            if getattr(row, name) is not None
        }
        values = {
            getattr(row, name)
            for row in credible
            if getattr(row, name) is not None
        }
        chosen = reviewed_values or values
        facts[name] = next(iter(chosen)) if len(chosen) == 1 else None
        if len(reviewed_values) > 1 or (not reviewed and len(values) > 1):
            conflicts.append(f"conflicting_{name}")
        elif reviewed_values and values - reviewed_values:
            conflicts.append(f"ground_truth_supersedes_{name}")
    evidence = []
    for row in rows:
        evidence.append(f"{kind.value}:{row.source_id}@{row.timestamp_ms}")
        evidence.extend(row.evidence)
    return _FusedSignal(
        kind=kind,
        round_number=round_number,
        boundary=Boundary(
            timestamp_ms=int(median(row.timestamp_ms for row in timestamp_rows)),
            confidence=state,
            detector_confidence=(
                sum(row.confidence for row in support) / len(support) if support else 0.0
            ),
            evidence=tuple(dict.fromkeys(evidence)),
            conflicts=tuple(dict.fromkeys(conflicts)),
        ),
        score=facts["score"],
        side=facts["side"],
        winner=facts["winner"],
        spike_state=facts["spike_state"],
        reviewed=bool(reviewed),
    )


def _choose(
    rows: Sequence[_FusedSignal], *, first: bool
) -> tuple[_FusedSignal | None, list[str]]:
    accepted = [row for row in rows if row.accepted]
    if not accepted:
        return None, []
    accepted.sort(key=lambda row: row.boundary.timestamp_ms, reverse=not first)
    conflicts = []
    if len(accepted) > 1:
        conflicts.append(f"multiple_{accepted[0].kind.value}_boundaries")
    return accepted[0], conflicts


def _last_signal_ms(groups: dict[RoundSignalKind, list[_FusedSignal]]) -> int | None:
    timestamps = [row.boundary.timestamp_ms for rows in groups.values() for row in rows]
    return max(timestamps) if timestamps else None


def _last_accepted_signal_ms(
    groups: dict[RoundSignalKind, list[_FusedSignal]], *, default: int
) -> int:
    timestamps = [
        row.boundary.timestamp_ms
        for rows in groups.values()
        for row in rows
        if row.accepted
    ]
    return max(timestamps, default=default)


def _next_accepted_setup(
    by_round: dict[int, dict[RoundSignalKind, list[_FusedSignal]]], number: int
) -> int | None:
    timestamps = [
        row.boundary.timestamp_ms
        for next_number, groups in by_round.items()
        if next_number > number
        for row in groups.get(RoundSignalKind.SETUP, ())
        if row.accepted
    ]
    return min(timestamps) if timestamps else None


def _first_lost_interval(
    intervals: Sequence[BroadcastInterval],
    live_start_ms: int | None,
    resolution_ms: int | None,
) -> BroadcastInterval | None:
    if live_start_ms is None or resolution_ms is None or resolution_ms <= live_start_ms:
        return None
    cursor = live_start_ms
    for row in intervals:
        if row.end_ms <= live_start_ms or row.start_ms >= resolution_ms:
            continue
        if row.start_ms > cursor:
            return BroadcastInterval(
                cursor,
                min(row.start_ms, resolution_ms),
                BroadcastState.UNKNOWN,
                0.0,
                evidence=("missing_broadcast_interval",),
            )
        if row.state in _LOST_STATES:
            return row
        cursor = max(cursor, row.end_ms)
    if cursor < resolution_ms:
        return BroadcastInterval(
            cursor,
            resolution_ms,
            BroadcastState.UNKNOWN,
            0.0,
            evidence=("missing_broadcast_interval",),
        )
    return None


def _round_intervals(
    broadcast: Sequence[BroadcastInterval],
    *,
    start_ms: int,
    end_ms: int,
    live_start_ms: int | None,
    resolution_ms: int | None,
) -> tuple[RoundStateInterval, ...]:
    rows: list[RoundStateInterval] = []
    tactical_ms = 0
    for interval in broadcast:
        start = max(start_ms, interval.start_ms)
        end = min(end_ms, interval.end_ms)
        if end <= start:
            continue
        if interval.state == BroadcastState.PAUSE_TIMEOUT:
            rows.append(
                RoundStateInterval(
                    start, end, RoundIntervalKind.PAUSE, tactical_ms, tactical_ms
                )
            )
            continue
        if interval.state != BroadcastState.LIVE_OBSERVER_FEED:
            continue
        cuts = sorted(
            {
                start,
                end,
                *(
                    [live_start_ms]
                    if live_start_ms is not None and start < live_start_ms < end
                    else []
                ),
                *(
                    [resolution_ms]
                    if resolution_ms is not None and start < resolution_ms < end
                    else []
                ),
            }
        )
        for part_start, part_end in zip(cuts, cuts[1:]):
            if live_start_ms is None or part_end <= live_start_ms:
                kind = RoundIntervalKind.SETUP
            elif resolution_ms is not None and part_start >= resolution_ms:
                kind = RoundIntervalKind.RESOLUTION
            else:
                kind = RoundIntervalKind.LIVE
            tactical_end = (
                tactical_ms + part_end - part_start
                if kind == RoundIntervalKind.LIVE
                else tactical_ms
            )
            rows.append(
                RoundStateInterval(
                    part_start, part_end, kind, tactical_ms, tactical_end
                )
            )
            tactical_ms = tactical_end
    return tuple(rows)


def _first_value(rows: Sequence[_FusedSignal], name: str):
    return next((getattr(row, name) for row in rows if getattr(row, name) is not None), None)


def _last_value(rows: Sequence[_FusedSignal], name: str):
    return next(
        (getattr(row, name) for row in reversed(rows) if getattr(row, name) is not None),
        None,
    )


def _ambiguity(
    code: str, message: str, timestamp_ms: int, round_number: int | None
) -> CriticalAmbiguity:
    return CriticalAmbiguity(code, message, timestamp_ms, timestamp_ms + 1, round_number)


def _attach_ambiguity(
    rounds: list[OfficialRound], ambiguity: CriticalAmbiguity
) -> bool:
    for index, round_ in enumerate(rounds):
        if round_.number == ambiguity.round_number:
            rounds[index] = replace(
                round_,
                confidence=ConfidenceState.UNRESOLVED,
                ambiguities=round_.ambiguities + (ambiguity,),
                truncated=True,
            )
            return True
    return False


def _check_round_order_and_sides(rounds: list[OfficialRound]) -> list[OfficialRound]:
    updated = list(rounds)
    for index, (previous, current) in enumerate(zip(updated, updated[1:]), start=1):
        ambiguities = list(current.ambiguities)
        conflicts = list(current.conflicts)
        evidence = list(current.evidence)
        reviewed_gap = any("@" in item and "ground_truth" in item for item in current.evidence)
        if current.number != previous.number + 1 and not reviewed_gap:
            ambiguities.append(
                _ambiguity(
                    "round_order_gap",
                    f"Round order jumps from {previous.number} to {current.number}.",
                    current.start_ms,
                    current.number,
                )
            )
            current_truncated = True
        else:
            current_truncated = current.truncated
        swap_required = (previous.number == 12 and current.number == 13) or (
            previous.number >= 25 and current.number == previous.number + 1
        )
        if swap_required and previous.side is not None and current.side == previous.side:
            code = "halftime_side_conflict" if current.number == 13 else "overtime_side_conflict"
            conflicts.append(code)
            ambiguities.append(
                _ambiguity(
                    code,
                    "Observed sides did not swap at the required boundary.",
                    current.start_ms,
                    current.number,
                )
            )
        elif swap_required and previous.side is not None and current.side is not None:
            evidence.append(
                "halftime_side_swap" if current.number == 13 else "overtime_side_swap"
            )
        updated[index] = replace(
            current,
            confidence=(
                ConfidenceState.UNRESOLVED if ambiguities else current.confidence
            ),
            conflicts=tuple(dict.fromkeys(conflicts)),
            evidence=tuple(dict.fromkeys(evidence)),
            ambiguities=tuple(ambiguities),
            truncated=current_truncated,
        )
    return updated
