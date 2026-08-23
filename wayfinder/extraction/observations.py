from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Iterable, Mapping, Tuple, Union

from ..rounds import MapGameState, OfficialRound, RoundIntervalKind, RoundSide, SpikeState
from .broadcast_signals import BroadcastState
from .clips import ClipSpec, evidence_clip
from .contract import ContractError


OBSERVATION_SCHEMA_VERSION = "1.0"


class TeamRole(str, Enum):
    TARGET = "target_team"
    OPPONENT = "opponent"
    UNKNOWN = "unknown"


class ObservationKind(str, Enum):
    TEAM_IDENTITY = "team_identity"
    PLAYER_AGENT = "player_agent"
    COMPOSITION = "composition"
    SIDE = "side"
    ECONOMY = "economy"
    OBJECTIVE = "objective"
    KILL = "kill"
    TRADE = "trade"
    UTILITY_USE = "utility_use"


@dataclass(frozen=True)
class TeamIdentity:
    team_role: TeamRole
    team_name: str | None


@dataclass(frozen=True)
class PlayerAgentAssignment:
    team_role: TeamRole
    player: str | None
    agent: str | None


@dataclass(frozen=True)
class Composition:
    team_role: TeamRole
    agents: Tuple[str, ...] | None


@dataclass(frozen=True)
class SideAssignment:
    team_role: TeamRole
    side: RoundSide | None


@dataclass(frozen=True)
class EconomyState:
    team_role: TeamRole
    buy: str | None = None
    credits: int | None = None
    loadout_value: int | None = None

    def __post_init__(self) -> None:
        for value in (self.credits, self.loadout_value):
            if value is not None and (isinstance(value, bool) or value < 0):
                raise ContractError("economy values must be non-negative or None")


@dataclass(frozen=True)
class ObjectiveState:
    spike_state: SpikeState | None
    team_role: TeamRole = TeamRole.UNKNOWN
    player: str | None = None
    site: str | None = None


@dataclass(frozen=True)
class CombatEvent:
    killer: str | None
    victim: str | None
    killer_role: TeamRole = TeamRole.UNKNOWN
    victim_role: TeamRole = TeamRole.UNKNOWN
    weapon: str | None = None
    assists: Tuple[str, ...] | None = None


@dataclass(frozen=True)
class TradeEvent:
    traded_victim: str | None
    traded_player: str | None
    trader: str | None
    team_role: TeamRole = TeamRole.UNKNOWN


@dataclass(frozen=True)
class UtilityUse:
    team_role: TeamRole
    player: str | None
    agent: str | None
    utility: str | None
    target: str | None = None


ObservationValue = Union[
    TeamIdentity,
    PlayerAgentAssignment,
    Composition,
    SideAssignment,
    EconomyState,
    ObjectiveState,
    CombatEvent,
    TradeEvent,
    UtilityUse,
]


_VALUE_TYPES = {
    ObservationKind.TEAM_IDENTITY: TeamIdentity,
    ObservationKind.PLAYER_AGENT: PlayerAgentAssignment,
    ObservationKind.COMPOSITION: Composition,
    ObservationKind.SIDE: SideAssignment,
    ObservationKind.ECONOMY: EconomyState,
    ObservationKind.OBJECTIVE: ObjectiveState,
    ObservationKind.KILL: CombatEvent,
    ObservationKind.TRADE: TradeEvent,
    ObservationKind.UTILITY_USE: UtilityUse,
}


@dataclass(frozen=True)
class DetectorVersion:
    detector_id: str
    detector_version: str
    model_id: str | None = None
    model_version: str | None = None

    def __post_init__(self) -> None:
        if not self.detector_id.strip() or not self.detector_version.strip():
            raise ContractError("detector id and version are required")
        if (self.model_id is None) != (self.model_version is None):
            raise ContractError("model id and version must be supplied together")

    @property
    def key(self) -> str:
        model = f":{self.model_id}@{self.model_version}" if self.model_id else ""
        return f"{self.detector_id}@{self.detector_version}{model}"


@dataclass(frozen=True)
class DetectedFact:
    """A normalized detector output; canonical ownership is assigned later."""

    detection_id: str
    source_id: str
    timestamp_ms: int
    kind: ObservationKind
    value: ObservationValue
    detector: DetectorVersion
    confidence: float
    channel: str
    evidence: Tuple[str, ...] = ()
    conflicts: Tuple[str, ...] = ()
    supporting_detection_ids: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.detection_id.strip() or not self.source_id.strip():
            raise ContractError("detection and source ids are required")
        if self.timestamp_ms < 0:
            raise ContractError("detection timestamp must be non-negative")
        try:
            object.__setattr__(self, "kind", ObservationKind(self.kind))
        except ValueError as error:
            raise ContractError(f"unknown observation kind: {self.kind}") from error
        if not isinstance(self.value, _VALUE_TYPES[self.kind]):
            raise ContractError(f"{self.kind.value} has the wrong value type")
        if not 0.0 <= self.confidence <= 1.0:
            raise ContractError("detector confidence must be in [0, 1]")
        if not self.channel.strip():
            raise ContractError("detection channel is required")


@dataclass(frozen=True)
class ObservationContext:
    source_id: str
    source_sha256: str
    map_game_id: str
    official_map: str
    map_revision_id: str
    target_team: str
    opponent: str

    def __post_init__(self) -> None:
        if not all(
            value.strip()
            for value in (
                self.source_id,
                self.map_game_id,
                self.official_map,
                self.map_revision_id,
                self.target_team,
                self.opponent,
            )
        ):
            raise ContractError("observation context fields are required")
        if len(self.source_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in self.source_sha256.lower()
        ):
            raise ContractError("source_sha256 must be a SHA-256 hex digest")


@dataclass(frozen=True)
class ExtractedObservation:
    id: str
    source_id: str
    map_game_id: str
    round_number: int
    official_map: str
    map_revision_id: str
    kind: ObservationKind
    value: ObservationValue
    start_ms: int
    end_ms: int
    clip: ClipSpec
    supporting_detection_ids: Tuple[str, ...]
    detector_versions: Tuple[str, ...]
    detector_confidence: float
    evidence: Tuple[str, ...]
    conflicts: Tuple[str, ...]
    schema_version: str = OBSERVATION_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "source_id": self.source_id,
            "map_game_id": self.map_game_id,
            "round_number": self.round_number,
            "official_map": self.official_map,
            "map_revision_id": self.map_revision_id,
            "kind": self.kind.value,
            "value": _jsonable(asdict(self.value)),
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "clip": {**self.clip.to_dict(), "sha256": self.clip.sha256},
            "supporting_detection_ids": list(self.supporting_detection_ids),
            "detector_versions": list(self.detector_versions),
            "detector_confidence": self.detector_confidence,
            "evidence": list(self.evidence),
            "conflicts": list(self.conflicts),
        }


@dataclass
class _Pending:
    round: OfficialRound
    interval_start_ms: int
    interval_end_ms: int
    kind: ObservationKind
    value: ObservationValue
    start_ms: int
    end_ms: int
    detections: list[DetectedFact]
    conflicts: list[str]


def extract_observations(
    facts: Iterable[DetectedFact],
    *,
    context: ObservationContext,
    game_state: MapGameState,
    dedupe_window_ms: int = 1_500,
) -> tuple[ExtractedObservation, ...]:
    """Create live-only, round-owned Observations from deterministic detections."""

    if dedupe_window_ms < 0:
        raise ContractError("dedupe_window_ms must be non-negative")
    rows = tuple(sorted(facts, key=lambda row: (row.timestamp_ms, row.detection_id)))
    if any(row.source_id != context.source_id for row in rows):
        raise ContractError("all detections must belong to the selected source")

    from .killfeed import add_trade_candidates

    rows = tuple(
        sorted(
            add_trade_candidates(
                rows,
                group_key=lambda fact: (
                    owner[0].number
                    if (owner := _canonical_owner(game_state, fact.timestamp_ms))
                    else None
                ),
            ),
            key=lambda row: (row.timestamp_ms, row.detection_id),
        )
    )

    # Agent-select facts may corroborate live HUD values but never become evidence
    # on their own because they do not have canonical Round ownership.
    supports = _assignment_support(rows, game_state)
    pending: list[_Pending] = []
    for row in rows:
        ownership = _canonical_owner(game_state, row.timestamp_ms)
        if ownership is None:
            continue
        round_, interval_start, interval_end = ownership
        value, conflicts, extra_support = _reconcile(
            row, supports, context, round_, game_state
        )
        key = (round_.number, row.kind, _stable_value(value))
        previous = next(
            (
                candidate
                for candidate in reversed(pending)
                if (candidate.round.number, candidate.kind, _stable_value(candidate.value))
                == key
            ),
            None,
        )
        if previous is not None and row.timestamp_ms - previous.end_ms <= dedupe_window_ms:
            previous.end_ms = max(previous.end_ms, row.timestamp_ms + 1)
            previous.detections.append(row)
            previous.detections.extend(extra_support)
            previous.conflicts.extend(conflicts)
            continue
        pending.append(
            _Pending(
                round_,
                interval_start,
                interval_end,
                row.kind,
                value,
                row.timestamp_ms,
                row.timestamp_ms + 1,
                [row, *extra_support],
                list(conflicts),
            )
        )

    return tuple(_finalize(row, context) for row in pending)


def _canonical_owner(
    game_state: MapGameState, timestamp_ms: int
) -> tuple[OfficialRound, int, int] | None:
    broadcast_live = any(
        row.start_ms <= timestamp_ms < row.end_ms
        and row.state == BroadcastState.LIVE_OBSERVER_FEED
        for row in game_state.broadcast_intervals
    )
    if not broadcast_live:
        return None
    for round_ in game_state.ready_rounds:
        for interval in round_.intervals:
            if (
                interval.kind != RoundIntervalKind.PAUSE
                and interval.start_ms <= timestamp_ms < interval.end_ms
            ):
                return round_, round_.start_ms, round_.end_ms
    return None


def _assignment_support(
    rows: tuple[DetectedFact, ...], game_state: MapGameState
) -> Mapping[tuple[ObservationKind, TeamRole, str], tuple[DetectedFact, ...]]:
    grouped: dict[tuple[ObservationKind, TeamRole, str], list[DetectedFact]] = {}
    for row in rows:
        if row.channel != "agent_select" and _canonical_owner(
            game_state, row.timestamp_ms
        ) is None:
            continue
        if isinstance(row.value, PlayerAgentAssignment) and row.value.player:
            key = (row.kind, row.value.team_role, row.value.player.casefold())
        elif isinstance(row.value, Composition):
            key = (row.kind, row.value.team_role, "composition")
        else:
            continue
        grouped.setdefault(key, []).append(row)
    return {key: tuple(values) for key, values in grouped.items()}


def _reconcile(
    row: DetectedFact,
    supports: Mapping[tuple[ObservationKind, TeamRole, str], tuple[DetectedFact, ...]],
    context: ObservationContext,
    round_: OfficialRound,
    game_state: MapGameState,
) -> tuple[ObservationValue, tuple[str, ...], tuple[DetectedFact, ...]]:
    conflicts = list(row.conflicts)
    if isinstance(row.value, TeamIdentity):
        expected = {
            TeamRole.TARGET: context.target_team,
            TeamRole.OPPONENT: context.opponent,
        }.get(row.value.team_role)
        if row.value.team_name is not None and expected is not None and (
            row.value.team_name.casefold() != expected.casefold()
        ):
            conflicts.append(f"team_identity_conflict:{row.value.team_name}|{expected}")
            return TeamIdentity(row.value.team_role, None), tuple(conflicts), ()
        return row.value, tuple(conflicts), ()

    if (
        isinstance(row.value, SideAssignment)
        and row.value.side is not None
        and round_.side is not None
        and row.value.side != round_.side
    ):
        conflicts.append(
            f"side_conflict:{row.value.side.value}|{round_.side.value}"
        )
        return SideAssignment(row.value.team_role, None), tuple(conflicts), ()

    if isinstance(row.value, PlayerAgentAssignment) and row.value.player:
        key = (row.kind, row.value.team_role, row.value.player.casefold())
        candidates = _round_support(supports.get(key, ()), game_state, round_.number)
        agents = {item.value.agent for item in candidates if item.value.agent is not None}
        channels = {item.channel for item in candidates if item.value.agent is not None}
        if len(agents) > 1:
            conflicts.append("player_agent_conflict:" + "|".join(sorted(agents)))
            value = PlayerAgentAssignment(row.value.team_role, row.value.player, None)
        elif len(agents) == 1 and len(channels) >= 2:
            value = PlayerAgentAssignment(
                row.value.team_role, row.value.player, next(iter(agents))
            )
        else:
            conflicts.append("player_agent_uncorroborated")
            value = PlayerAgentAssignment(row.value.team_role, row.value.player, None)
        return value, tuple(conflicts), tuple(item for item in candidates if item is not row)

    if isinstance(row.value, Composition):
        key = (row.kind, row.value.team_role, "composition")
        candidates = _round_support(supports.get(key, ()), game_state, round_.number)
        compositions = {
            tuple(sorted(item.value.agents))
            for item in candidates
            if item.value.agents is not None
        }
        channels = {item.channel for item in candidates if item.value.agents is not None}
        if len(compositions) > 1:
            conflicts.append("composition_conflict")
            value = Composition(row.value.team_role, None)
        elif len(compositions) == 1 and len(channels) >= 2:
            value = Composition(row.value.team_role, next(iter(compositions)))
        else:
            conflicts.append("composition_uncorroborated")
            value = Composition(row.value.team_role, None)
        return value, tuple(conflicts), tuple(item for item in candidates if item is not row)
    return row.value, tuple(conflicts), ()


def _round_support(
    candidates: tuple[DetectedFact, ...], game_state: MapGameState, round_number: int
) -> tuple[DetectedFact, ...]:
    return tuple(
        row
        for row in candidates
        if row.channel == "agent_select"
        or (
            (owner := _canonical_owner(game_state, row.timestamp_ms)) is not None
            and owner[0].number == round_number
        )
    )


def _finalize(row: _Pending, context: ObservationContext) -> ExtractedObservation:
    detections = tuple(
        {item.detection_id: item for item in row.detections}.values()
    )
    detection_ids = tuple(
        dict.fromkeys(
            item
            for detection in detections
            for item in (
                detection.supporting_detection_ids
                if detection.supporting_detection_ids
                else (detection.detection_id,)
            )
        )
    )
    detector_versions = tuple(dict.fromkeys(item.detector.key for item in detections))
    evidence = tuple(
        dict.fromkeys(item for detection in detections for item in detection.evidence)
    )
    conflicts = tuple(
        dict.fromkeys(
            [*row.conflicts]
            + [item for detection in detections for item in detection.conflicts]
        )
    )
    clip = evidence_clip(
        source_id=context.source_id,
        source_sha256=context.source_sha256,
        timestamp_ms=row.start_ms,
        interval_start_ms=row.interval_start_ms,
        interval_end_ms=row.interval_end_ms,
    )
    identity = {
        "source_id": context.source_id,
        "map_game_id": context.map_game_id,
        "round_number": row.round.number,
        "kind": row.kind.value,
        "value": _jsonable(asdict(row.value)),
        "start_ms": row.start_ms,
        "end_ms": row.end_ms,
        "detections": detection_ids,
    }
    observation_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return ExtractedObservation(
        observation_id,
        context.source_id,
        context.map_game_id,
        row.round.number,
        context.official_map,
        context.map_revision_id,
        row.kind,
        row.value,
        row.start_ms,
        row.end_ms,
        clip,
        detection_ids,
        detector_versions,
        max(item.confidence for item in detections),
        evidence,
        conflicts,
    )


def _stable_value(value: ObservationValue) -> str:
    return json.dumps(_jsonable(asdict(value)), sort_keys=True, separators=(",", ":"))


def _jsonable(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value
