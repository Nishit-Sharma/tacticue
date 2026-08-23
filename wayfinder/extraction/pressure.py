from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from .contract import ContractError
from .tracking import TeamIdentity, TrackSample, TrackingResult


@dataclass(frozen=True)
class PressureCase:
    case_id: str
    pressure_location: str
    split_locations: Tuple[str, ...]
    commitment_location: str

    def __post_init__(self) -> None:
        values = (self.case_id, self.pressure_location, self.commitment_location)
        if any(not value.strip() for value in values) or not self.split_locations:
            raise ContractError("pressure cases require named locations")
        if any(not location.strip() for location in self.split_locations):
            raise ContractError("pressure split locations must be non-empty")


A_MAIN_TO_B_SPLIT = PressureCase(
    "a-main-pressure-to-b-split",
    "A Main",
    ("Middle", "Mid", "B Main"),
    "B Site",
)


@dataclass(frozen=True)
class ObservedPivot:
    timestamp_ms: int
    from_location: str
    to_locations: Tuple[str, ...]
    participating_players: Tuple[str, ...]
    evidence: Tuple[str, ...]


@dataclass(frozen=True)
class ObservedCommitment:
    timestamp_ms: int
    location: str
    participating_players: Tuple[str, ...]
    evidence: Tuple[str, ...]


@dataclass(frozen=True)
class PressureSignal:
    case_id: str
    round_number: int
    team: TeamIdentity
    location: str
    start_ms: int
    end_ms: int
    duration_ms: int
    timing_from_live_start_ms: Optional[int]
    participating_players: Tuple[str, ...]
    utility_categories: Tuple[str, ...]
    revealed_players: Tuple[str, ...]
    running_players: Tuple[str, ...]
    footsteps_visible_players: Tuple[str, ...]
    gunfire_players: Tuple[str, ...]
    pivot: Optional[ObservedPivot]
    final_commitment: Optional[ObservedCommitment]
    evidence: Tuple[str, ...]

    @property
    def participating_player_count(self) -> int:
        return len(self.participating_players)

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "round_number": self.round_number,
            "team": self.team.value,
            "location": self.location,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "duration_ms": self.duration_ms,
            "timing_from_live_start_ms": self.timing_from_live_start_ms,
            "participating_player_count": self.participating_player_count,
            "participating_players": list(self.participating_players),
            "utility_categories": list(self.utility_categories),
            "revealed_players": list(self.revealed_players),
            "running_players": list(self.running_players),
            "footsteps_visible_players": list(self.footsteps_visible_players),
            "gunfire_players": list(self.gunfire_players),
            "pivot": _pivot_dict(self.pivot),
            "final_commitment": _commitment_dict(self.final_commitment),
            "evidence": list(self.evidence),
        }


def derive_pressure_signals(
    result: TrackingResult,
    *,
    team: TeamIdentity = TeamIdentity.TARGET_TEAM,
    case: PressureCase = A_MAIN_TO_B_SPLIT,
) -> Tuple[PressureSignal, ...]:
    """Describe visible tactical footprints; no audio, intent, or causation is inferred."""

    if not result.geometry_ready:
        return ()
    identity_by_evidence = {
        sample.detection.evidence_id: track.identity
        for track in result.tracks
        for sample in track.samples
    }
    rows = sorted(
        (
            (sample, identity_by_evidence[sample.detection.evidence_id])
            for sample in result.samples
            if sample.detection.team == team and sample.stage == "live"
        ),
        key=lambda row: (row[0].round_number, row[0].detection.timestamp_ms),
    )
    signals = []
    for round_number in sorted({sample.round_number for sample, _ in rows}):
        round_rows = [row for row in rows if row[0].round_number == round_number]
        pressure_rows = [
            row for row in round_rows if row[0].location == case.pressure_location
        ]
        if not pressure_rows:
            continue
        start_ms = pressure_rows[0][0].detection.timestamp_ms
        end_ms = pressure_rows[-1][0].detection.timestamp_ms
        after_pressure = [
            row for row in round_rows if row[0].detection.timestamp_ms > end_ms
        ]
        split_rows = [row for row in after_pressure if row[0].location in case.split_locations]
        pivot = None
        pivot_ms = None
        pivot_rows = []
        if split_rows:
            pivot_ms = split_rows[0][0].detection.timestamp_ms
            pivot_rows = [
                row for row in split_rows if row[0].detection.timestamp_ms == pivot_ms
            ]
            pivot = ObservedPivot(
                pivot_ms,
                case.pressure_location,
                _locations(pivot_rows),
                _players(pivot_rows),
                _evidence(pivot_rows),
            )

        commitment = None
        commitment_rows = []
        if pivot_ms is not None:
            candidates = [
                row
                for row in round_rows
                if row[0].detection.timestamp_ms >= pivot_ms
                and row[0].location == case.commitment_location
            ]
            if candidates:
                commitment_ms = candidates[0][0].detection.timestamp_ms
                commitment_rows = [
                    row
                    for row in candidates
                    if row[0].detection.timestamp_ms == commitment_ms
                ]
                commitment = ObservedCommitment(
                    commitment_ms,
                    case.commitment_location,
                    _players(commitment_rows),
                    _evidence(commitment_rows),
                )

        signals.append(
            PressureSignal(
                case.case_id,
                round_number,
                team,
                case.pressure_location,
                start_ms,
                end_ms,
                end_ms - start_ms,
                pressure_rows[0][0].timing_from_live_start_ms,
                _players(pressure_rows),
                tuple(
                    sorted(
                        {
                            category
                            for sample, _ in pressure_rows
                            for category in sample.detection.utility_categories
                        }
                    )
                ),
                _flagged_players(pressure_rows, "revealed"),
                _flagged_players(pressure_rows, "running"),
                _flagged_players(pressure_rows, "footsteps_visible"),
                _flagged_players(pressure_rows, "gunfire"),
                pivot,
                commitment,
                _evidence(pressure_rows + pivot_rows + commitment_rows),
            )
        )
    return tuple(signals)


def _players(rows: list[tuple[TrackSample, str]]) -> Tuple[str, ...]:
    return tuple(sorted({identity for _, identity in rows}))


def _locations(rows: list[tuple[TrackSample, str]]) -> Tuple[str, ...]:
    return tuple(sorted({sample.location for sample, _ in rows if sample.location is not None}))


def _evidence(rows: list[tuple[TrackSample, str]]) -> Tuple[str, ...]:
    return tuple(
        dict.fromkeys(sample.detection.evidence_id for sample, _ in rows)
    )


def _flagged_players(
    rows: list[tuple[TrackSample, str]], attribute: str
) -> Tuple[str, ...]:
    return tuple(
        sorted(
            {
                identity
                for sample, identity in rows
                if getattr(sample.detection, attribute)
            }
        )
    )


def _pivot_dict(pivot: Optional[ObservedPivot]) -> Optional[dict[str, object]]:
    if pivot is None:
        return None
    return {
        "timestamp_ms": pivot.timestamp_ms,
        "from_location": pivot.from_location,
        "to_locations": list(pivot.to_locations),
        "participating_players": list(pivot.participating_players),
        "evidence": list(pivot.evidence),
    }


def _commitment_dict(
    commitment: Optional[ObservedCommitment],
) -> Optional[dict[str, object]]:
    if commitment is None:
        return None
    return {
        "timestamp_ms": commitment.timestamp_ms,
        "location": commitment.location,
        "participating_players": list(commitment.participating_players),
        "evidence": list(commitment.evidence),
    }
