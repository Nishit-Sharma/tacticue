from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from itertools import groupby
from typing import Iterable, Optional, Sequence, Tuple

from ..maps import MapAssetsUnavailable, MapGeometry, MapRevision
from ..rounds import MapGameState, OfficialRound
from .broadcast_signals import BroadcastInterval, BroadcastState
from .contract import ContractError


class TeamIdentity(str, Enum):
    TARGET_TEAM = "target_team"
    OPPONENT = "opponent"


@dataclass(frozen=True)
class MinimapDetection:
    """One immutable visual detection; it remains available even when analysis is gated."""

    evidence_id: str
    source_id: str
    timestamp_ms: int
    team: TeamIdentity
    minimap_point: Tuple[float, float]
    player_id: Optional[str] = None
    revealed: bool = False
    running: bool = False
    footsteps_visible: bool = False
    gunfire: bool = False
    utility_categories: Tuple[str, ...] = ()
    detector_confidence: float = 1.0

    def __post_init__(self) -> None:
        if not self.evidence_id.strip() or not self.source_id.strip():
            raise ContractError("minimap detection evidence_id and source_id are required")
        if isinstance(self.timestamp_ms, bool) or self.timestamp_ms < 0:
            raise ContractError("minimap detection timestamp must be non-negative")
        try:
            object.__setattr__(self, "team", TeamIdentity(self.team))
        except (TypeError, ValueError) as exc:
            raise ContractError(f"unknown team identity: {self.team}") from exc
        if len(self.minimap_point) != 2 or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in self.minimap_point
        ):
            raise ContractError("minimap_point must contain two finite numbers")
        if self.player_id is not None and not self.player_id.strip():
            raise ContractError("player_id must be non-empty when provided")
        if any(
            not isinstance(value, bool)
            for value in (
                self.revealed,
                self.running,
                self.footsteps_visible,
                self.gunfire,
            )
        ):
            raise ContractError("visual footprint markers must be boolean")
        if (
            isinstance(self.detector_confidence, bool)
            or not math.isfinite(self.detector_confidence)
            or not 0.0 <= self.detector_confidence <= 1.0
        ):
            raise ContractError("detector confidence must be in [0, 1]")
        if not isinstance(self.utility_categories, tuple) or any(
            not isinstance(item, str) or not item.strip()
            for item in self.utility_categories
        ):
            raise ContractError("utility categories must be non-empty")
        object.__setattr__(
            self, "utility_categories", tuple(dict.fromkeys(self.utility_categories))
        )


@dataclass(frozen=True)
class TrackSample:
    detection: MinimapDetection
    round_number: int
    live_start_ms: Optional[int]
    location: Optional[str]

    @property
    def stage(self) -> str:
        if self.live_start_ms is not None and self.detection.timestamp_ms < self.live_start_ms:
            return "setup"
        return "live"

    @property
    def timing_from_live_start_ms(self) -> Optional[int]:
        if self.live_start_ms is None:
            return None
        return self.detection.timestamp_ms - self.live_start_ms


@dataclass(frozen=True)
class PlayerTrack:
    track_id: str
    round_number: int
    team: TeamIdentity
    player_id: Optional[str]
    samples: Tuple[TrackSample, ...]

    @property
    def identity(self) -> str:
        return self.player_id or self.track_id

    @property
    def route(self) -> Tuple[str, ...]:
        route = []
        for sample in self.samples:
            if sample.location is not None and (not route or route[-1] != sample.location):
                route.append(sample.location)
        return tuple(route)


@dataclass(frozen=True)
class SetupPosition:
    round_number: int
    team: TeamIdentity
    player_id: str
    timestamp_ms: int
    minimap_point: Tuple[float, float]
    location: Optional[str]
    evidence_id: str


@dataclass(frozen=True)
class ExcludedDetection:
    evidence_id: str
    reason: str


@dataclass(frozen=True)
class TrackingResult:
    raw_detections: Tuple[MinimapDetection, ...]
    tracks: Tuple[PlayerTrack, ...]
    setup_positions: Tuple[SetupPosition, ...]
    excluded: Tuple[ExcludedDetection, ...]
    map_id: Optional[str]
    revision_id: Optional[str]
    geometry_ready: bool

    @property
    def samples(self) -> Tuple[TrackSample, ...]:
        return tuple(sample for track in self.tracks for sample in track.samples)


@dataclass
class _TrackBuilder:
    track_id: str
    round_number: int
    team: TeamIdentity
    player_id: Optional[str]
    samples: list[TrackSample]


def track_minimap_detections(
    detections: Iterable[MinimapDetection],
    game_state: MapGameState,
    *,
    map_revision: Optional[MapRevision],
    max_occlusion_ms: int = 1_500,
    max_distance: float = 80.0,
) -> TrackingResult:
    """Track only canonical live-feed detections and retain every raw input."""

    if max_occlusion_ms < 0 or max_distance < 0:
        raise ContractError("tracking limits must be non-negative")
    raw = tuple(sorted(detections, key=lambda row: (row.timestamp_ms, row.evidence_id)))
    evidence_ids = [row.evidence_id for row in raw]
    if len(set(evidence_ids)) != len(evidence_ids):
        raise ContractError("minimap detection evidence_ids must be unique")
    geometry = None
    if map_revision is not None:
        try:
            geometry = MapGeometry.from_revision(map_revision)
        except MapAssetsUnavailable:
            geometry = None

    accepted: list[TrackSample] = []
    excluded: list[ExcludedDetection] = []
    for detection in raw:
        round_ = _round_at(game_state.rounds, detection.timestamp_ms)
        if round_ is None:
            excluded.append(ExcludedDetection(detection.evidence_id, "outside_canonical_round"))
            continue
        state = _broadcast_state_at(game_state.broadcast_intervals, detection.timestamp_ms)
        if state != BroadcastState.LIVE_OBSERVER_FEED:
            excluded.append(
                ExcludedDetection(
                    detection.evidence_id,
                    f"broadcast_state:{state.value if state else 'unknown'}",
                )
            )
            continue
        accepted.append(
            TrackSample(
                detection,
                round_.number,
                round_.live_start_ms,
                geometry.locate(detection.minimap_point) if geometry else None,
            )
        )

    builders: list[_TrackBuilder] = []
    serial = 0
    key = lambda sample: (
        sample.detection.timestamp_ms,
        sample.round_number,
        sample.detection.team.value,
    )
    for _, batch_iter in groupby(sorted(accepted, key=key), key=key):
        batch = tuple(batch_iter)
        used: set[str] = set()
        for sample in batch:
            detection = sample.detection
            candidates = [
                track
                for track in builders
                if track.track_id not in used
                and track.round_number == sample.round_number
                and track.team == detection.team
                and track.player_id == detection.player_id
                and _can_continue(
                    track.samples[-1],
                    sample,
                    game_state.broadcast_intervals,
                    max_occlusion_ms,
                    max_distance,
                )
            ]
            if candidates:
                track = min(
                    candidates,
                    key=lambda row: (
                        _distance(row.samples[-1], sample),
                        row.track_id,
                    ),
                )
            else:
                serial += 1
                identity = detection.player_id or "unidentified"
                track = _TrackBuilder(
                    f"round-{sample.round_number}:{detection.team.value}:{identity}:{serial}",
                    sample.round_number,
                    detection.team,
                    detection.player_id,
                    [],
                )
                builders.append(track)
            track.samples.append(sample)
            used.add(track.track_id)

    tracks = tuple(
        PlayerTrack(
            row.track_id,
            row.round_number,
            row.team,
            row.player_id,
            tuple(row.samples),
        )
        for row in builders
    )
    setups = []
    for track in tracks:
        candidates = [sample for sample in track.samples if sample.stage == "setup"]
        if candidates:
            sample = candidates[-1]
            setups.append(
                SetupPosition(
                    track.round_number,
                    track.team,
                    track.identity,
                    sample.detection.timestamp_ms,
                    sample.detection.minimap_point,
                    sample.location,
                    sample.detection.evidence_id,
                )
            )
    return TrackingResult(
        raw,
        tracks,
        tuple(setups),
        tuple(excluded),
        map_revision.map_id if map_revision else None,
        map_revision.revision_id if map_revision else None,
        geometry is not None,
    )


def _round_at(rounds: Sequence[OfficialRound], timestamp_ms: int) -> Optional[OfficialRound]:
    return next(
        (round_ for round_ in rounds if round_.start_ms <= timestamp_ms < round_.end_ms),
        None,
    )


def _broadcast_state_at(
    intervals: Sequence[BroadcastInterval], timestamp_ms: int
) -> Optional[BroadcastState]:
    interval = next(
        (row for row in intervals if row.start_ms <= timestamp_ms < row.end_ms), None
    )
    return interval.state if interval else None


def _can_continue(
    previous: TrackSample,
    current: TrackSample,
    intervals: Sequence[BroadcastInterval],
    max_occlusion_ms: int,
    max_distance: float,
) -> bool:
    elapsed = current.detection.timestamp_ms - previous.detection.timestamp_ms
    return (
        0 < elapsed <= max_occlusion_ms
        and _distance(previous, current) <= max_distance
        and _all_live(
            intervals,
            previous.detection.timestamp_ms,
            current.detection.timestamp_ms + 1,
        )
    )


def _distance(left: TrackSample, right: TrackSample) -> float:
    return math.dist(left.detection.minimap_point, right.detection.minimap_point)


def _all_live(
    intervals: Sequence[BroadcastInterval], start_ms: int, end_ms: int
) -> bool:
    cursor = start_ms
    for interval in intervals:
        if interval.end_ms <= cursor:
            continue
        if interval.start_ms > cursor or interval.state != BroadcastState.LIVE_OBSERVER_FEED:
            return False
        cursor = min(end_ms, interval.end_ms)
        if cursor == end_ms:
            return True
    return False
