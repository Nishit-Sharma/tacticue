from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple


def round_won(winner: Optional[str], target: str, opponent: str) -> Optional[bool]:
    if not isinstance(winner, str) or not winner.strip():
        return None
    name = winner.strip().casefold()
    target_name, opponent_name = target.strip().casefold(), opponent.strip().casefold()
    if not target_name or not opponent_name or target_name == opponent_name or opponent_name == "unknown":
        return None
    if name == target_name:
        return True
    if name == opponent_name:
        return False
    return None


@dataclass(frozen=True, order=True)
class RoundRef:
    map_game_id: str
    round_number: int

    def __post_init__(self) -> None:
        if not self.map_game_id or self.round_number < 1:
            raise ValueError(
                "round references need a Map Game and positive round number"
            )

    def to_dict(self) -> dict[str, object]:
        return {"map_game_id": self.map_game_id, "round_number": self.round_number}


@dataclass(frozen=True)
class RoundContext:
    """One opportunity denominator inside an exact Meta Window."""

    meta_window_id: str
    map_game_id: str
    round_number: int
    observed_at_ms: int
    official_map: str
    target_team: str
    opponent: str
    side: str
    composition: Tuple[str, ...] = ()
    roster_revision: str = "unknown"
    won: Optional[bool] = None
    evidence_ids: Tuple[str, ...] = ()
    players: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        required = (
            self.meta_window_id,
            self.map_game_id,
            self.official_map,
            self.target_team,
            self.opponent,
            self.side,
            self.roster_revision,
        )
        if any(not value for value in required) or self.round_number < 1:
            raise ValueError("round context fields are required")
        if self.observed_at_ms < 0:
            raise ValueError("observed_at_ms must be non-negative")
        if len(set(self.composition)) != len(self.composition):
            raise ValueError("composition agents must be unique")
        if len(set(self.players)) != len(self.players) or any(
            not item for item in self.players
        ):
            raise ValueError("Round players must be unique non-empty names")
        if self.won is not None and not isinstance(self.won, bool):
            raise ValueError("won must be a boolean or None")
        if any(not item for item in self.evidence_ids):
            raise ValueError("evidence identifiers must be non-empty")
        object.__setattr__(self, "composition", tuple(sorted(self.composition)))
        object.__setattr__(self, "players", tuple(sorted(self.players)))

    @property
    def ref(self) -> RoundRef:
        return RoundRef(self.map_game_id, self.round_number)


@dataclass(frozen=True)
class AnalysisObservation:
    """An evidence-linked observable used by deterministic scouting analysis."""

    id: str
    context: RoundContext
    timestamp_ms: int
    kind: str
    value: str
    evidence_ids: Tuple[str, ...]
    location: Optional[str] = None
    player: Optional[str] = None
    team_role: str = "target_team"
    attributes: Mapping[str, Any] = field(default_factory=dict)
    reviewed: bool = False
    local_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.id or not self.kind or not self.value or not self.evidence_ids:
            raise ValueError("observations require identity, kind, value, and evidence")
        if self.timestamp_ms < 0:
            raise ValueError("observation timestamps must be non-negative")
        if self.team_role not in {"target_team", "opponent"} and not (
            self.team_role == "unknown" and self.kind == "spike_plant"
            and self.player is None and self.location is None
            and self.attributes.get("cause") != "spike_detonation"
            and self.attributes.get("ordinary_kill") is not False
            and self.attributes.get("vision_kind") != "kill"
            and not isinstance(self.attributes.get("vision_value"), Mapping)
        ):
            raise ValueError("team_role must identify a team, except for a neutral spike plant")
        if any(not item for item in self.evidence_ids):
            raise ValueError("evidence identifiers must be non-empty")

    @property
    def round_ref(self) -> RoundRef:
        return self.context.ref

    def to_dict(self) -> dict[str, object]:
        return {
            "record_type": "observation",
            "id": self.id,
            "local_id": self.local_id,
            "meta_window_id": self.context.meta_window_id,
            "map_game_id": self.context.map_game_id,
            "round_number": self.context.round_number,
            "timestamp_ms": self.timestamp_ms,
            "kind": self.kind,
            "value": self.value,
            "location": self.location,
            "player": self.player,
            "team_role": self.team_role,
            "attributes": dict(self.attributes),
            "evidence_ids": list(self.evidence_ids),
            "reviewed": self.reviewed,
        }


@dataclass(frozen=True)
class Scope:
    official_map: Optional[str] = None
    opponent: Optional[str] = None
    side: Optional[str] = None
    composition: Tuple[str, ...] = ()
    player: Optional[str] = None
    roster_revision: Optional[str] = None

    @property
    def name(self) -> str:
        fields = self.to_dict()
        parts = [
            f"{key}={value}" for key, value in fields.items() if value not in (None, [])
        ]
        return "general" if not parts else "/".join(parts)

    def to_dict(self) -> dict[str, object]:
        return {
            "official_map": self.official_map,
            "opponent": self.opponent,
            "side": self.side,
            "composition": list(self.composition),
            "player": self.player,
            "roster_revision": self.roster_revision,
        }


@dataclass(frozen=True)
class Claim:
    id: str
    claim_type: str
    label: str
    meta_window_id: str
    scope: Scope
    numerator: int
    denominator: int
    confidence: float
    supporting_observation_ids: Tuple[str, ...]
    evidence_ids: Tuple[str, ...]
    supporting_rounds: Tuple[RoundRef, ...]
    contradictory_observation_ids: Tuple[str, ...] = ()
    contradictory_evidence_ids: Tuple[str, ...] = ()
    contradictory_rounds: Tuple[RoundRef, ...] = ()
    unknowns: Tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)
    status: str = "inference"
    recency_weight: float = 1.0

    def __post_init__(self) -> None:
        if not all((self.id, self.claim_type, self.label, self.meta_window_id)):
            raise ValueError("claims require identity, type, label, and Meta Window")
        if not self.supporting_observation_ids or not self.evidence_ids:
            raise ValueError("an Inference cannot exist without linked Observations")
        if not 1 <= self.numerator <= self.denominator:
            raise ValueError(
                "claim numerator must be within its opportunity denominator"
            )
        if not 0 <= self.confidence <= 1 or not 0 <= self.recency_weight <= 1:
            raise ValueError("claim confidence and recency must be in [0, 1]")
        if self.status not in {
            "insufficient_evidence",
            "candidate_tell",
            "confirmed_tell",
            "inference",
        }:
            raise ValueError(f"unsupported claim status: {self.status}")

    @property
    def contradiction_rate(self) -> float:
        return len(self.contradictory_rounds) / self.denominator

    def to_dict(self) -> dict[str, object]:
        return {
            "record_type": "inference",
            "id": self.id,
            "claim_type": self.claim_type,
            "label": self.label,
            "status": self.status,
            "meta_window_id": self.meta_window_id,
            "scope": self.scope.to_dict(),
            "sample_size": len(self.supporting_observation_ids),
            "numerator": self.numerator,
            "denominator": self.denominator,
            "rate": self.numerator / self.denominator,
            "confidence": self.confidence,
            "recency_weight": self.recency_weight,
            "supporting_observation_ids": list(self.supporting_observation_ids),
            "evidence_ids": list(self.evidence_ids),
            "supporting_rounds": [item.to_dict() for item in self.supporting_rounds],
            "contradictory_observation_ids": list(self.contradictory_observation_ids),
            "contradictory_evidence_ids": list(self.contradictory_evidence_ids),
            "contradictory_rounds": [
                item.to_dict() for item in self.contradictory_rounds
            ],
            "contradiction_rate": self.contradiction_rate,
            "unknowns": list(self.unknowns),
            "details": dict(self.details),
        }


def exact_meta_rows(
    rows: Iterable[RoundContext | AnalysisObservation], meta_window_id: str
) -> tuple[RoundContext | AnalysisObservation, ...]:
    if not meta_window_id:
        raise ValueError("one exact Meta Window is required")
    return tuple(
        row
        for row in rows
        if (
            row.context.meta_window_id
            if isinstance(row, AnalysisObservation)
            else row.meta_window_id
        )
        == meta_window_id
    )


def partition_observations(
    observations: Iterable[AnalysisObservation],
    meta_window_id: str,
    dimension: str,
) -> dict[str, tuple[AnalysisObservation, ...]]:
    """Return stable one-dimensional splits without mixing Meta Windows."""

    if dimension not in {
        "general",
        "official_map",
        "opponent",
        "side",
        "composition",
        "player",
        "roster_revision",
    }:
        raise ValueError(f"unsupported partition dimension: {dimension}")
    rows = tuple(exact_meta_rows(observations, meta_window_id))
    if dimension == "general":
        return {"general": rows}
    grouped: dict[str, list[AnalysisObservation]] = {}
    for row in rows:
        value: object
        if dimension == "player":
            value = row.player
        elif dimension == "composition":
            value = row.context.composition
        else:
            value = getattr(row.context, dimension)
        if value in (None, (), ""):
            continue
        key = ",".join(value) if isinstance(value, tuple) else str(value)
        grouped.setdefault(key, []).append(row)
    return {key: tuple(grouped[key]) for key in sorted(grouped)}


def aggregate_tendency(
    observations: Iterable[AnalysisObservation],
    rounds: Iterable[RoundContext],
    *,
    meta_window_id: str,
    kind: str,
    value: str,
    scope: Optional[Scope] = None,
    claim_type: str = "tendency",
    label: Optional[str] = None,
    contradiction_values: Iterable[str] = (),
    details: Optional[Mapping[str, Any]] = None,
) -> Optional[Claim]:
    """Aggregate one observable pattern against distinct Round opportunities."""

    scope = scope or Scope()
    scoped_rounds = tuple(
        row
        for row in exact_meta_rows(rounds, meta_window_id)
        if _matches_scope(row, scope)
    )
    if not scoped_rounds:
        return None
    opportunities = {row.ref for row in scoped_rounds}
    scoped_observations = tuple(
        row
        for row in exact_meta_rows(observations, meta_window_id)
        if row.round_ref in opportunities and _matches_observation_scope(row, scope)
    )
    ids = [row.id for row in scoped_observations]
    if len(ids) != len(set(ids)):
        raise ValueError("observation identifiers must be unique within an aggregation")
    support = tuple(
        row for row in scoped_observations if row.kind == kind and row.value == value
    )
    if not support:
        return None
    contradiction_set = set(contradiction_values)
    contradictions = tuple(
        row
        for row in scoped_observations
        if row.kind == kind
        and row.value != value
        and (not contradiction_set or row.value in contradiction_set)
    )
    support_rounds = tuple(sorted({row.round_ref for row in support}))
    contradiction_rounds = tuple(sorted({row.round_ref for row in contradictions}))
    support_map_games = {row.map_game_id for row in support_rounds}
    numerator = len(support_rounds)
    denominator = len(opportunities)
    status = "inference"
    if claim_type == "tell":
        # Confirmation requires a completeness contract that tactical inputs do not yet provide.
        status = "candidate_tell" if numerator >= 2 else "insufficient_evidence"
    recency_weight = _recency_weight(support, scoped_rounds)
    confidence = _confidence(
        numerator=numerator,
        denominator=denominator,
        observations=numerator,
        independent_map_games=len(support_map_games),
        contradictory_rounds=len(contradiction_rounds),
        recency_weight=recency_weight,
    )
    unknowns = []
    if kind != "round_outcome":
        unknowns.append("Tactical coverage is unverified; the scoped-round ratio is not a verified occurrence rate")
    if numerator < 3:
        unknowns.append("fewer than three supporting Rounds")
    if len(support_map_games) < 2:
        unknowns.append("support comes from fewer than two Map Games")
    if any(not row.reviewed for row in support):
        unknowns.append("some supporting Observations are not Ground Truth reviewed")
    claim_id = f"{claim_type}:{kind}:{value}:{scope.name}:{meta_window_id}"
    return Claim(
        id=claim_id,
        claim_type=claim_type,
        label=label or f"{kind}: {value}",
        meta_window_id=meta_window_id,
        scope=scope,
        numerator=numerator,
        denominator=denominator,
        confidence=confidence,
        supporting_observation_ids=tuple(row.id for row in support),
        evidence_ids=_unique(item for row in support for item in row.evidence_ids),
        supporting_rounds=support_rounds,
        contradictory_observation_ids=tuple(row.id for row in contradictions),
        contradictory_evidence_ids=_unique(
            item for row in contradictions for item in row.evidence_ids
        ),
        contradictory_rounds=contradiction_rounds,
        unknowns=tuple(unknowns),
        details=dict(details or {}),
        status=status,
        recency_weight=recency_weight,
    )


def useful_scopes(
    observations: Iterable[AnalysisObservation], meta_window_id: str
) -> tuple[Scope, ...]:
    """General plus map/opponent/side/composition/player/roster partitions."""

    rows = tuple(exact_meta_rows(observations, meta_window_id))
    scopes = [Scope()]
    for field_name in (
        "official_map",
        "opponent",
        "side",
        "composition",
        "player",
        "roster_revision",
    ):
        values: set[object] = set()
        for row in rows:
            value = (
                row.player
                if field_name == "player"
                else getattr(row.context, field_name)
            )
            if value not in (None, "", ()):
                values.add(value)
        for value in sorted(values, key=str):
            scopes.append(
                Scope(**{field_name: value})  # type: ignore[arg-type]
            )
    return tuple(scopes)


def _matches_scope(row: RoundContext, scope: Scope) -> bool:
    return (scope.player is None or scope.player in row.players) and all(
        expected in (None, ()) or getattr(row, field_name) == expected
        for field_name, expected in (
            ("official_map", scope.official_map),
            ("opponent", scope.opponent),
            ("side", scope.side),
            ("composition", scope.composition),
            ("roster_revision", scope.roster_revision),
        )
    )


def _matches_observation_scope(row: AnalysisObservation, scope: Scope) -> bool:
    return _matches_scope(row.context, scope) and (
        scope.player is None or row.player == scope.player
    )


def _recency_weight(
    support: Sequence[AnalysisObservation], rounds: Sequence[RoundContext]
) -> float:
    oldest = min(row.observed_at_ms for row in rounds)
    newest = max(row.observed_at_ms for row in rounds)
    if newest == oldest:
        return 1.0
    references = {row.round_ref for row in support}
    contexts = {row.ref: row for row in rounds if row.ref in references}
    normalized = [(row.observed_at_ms - oldest) / (newest - oldest) for row in contexts.values()]
    return round(0.5 + 0.5 * (sum(normalized) / len(normalized)), 6)


def _confidence(
    *,
    numerator: int,
    denominator: int,
    observations: int,
    independent_map_games: int,
    contradictory_rounds: int,
    recency_weight: float,
) -> float:
    support_rate = numerator / denominator
    sample = min(1.0, observations / 3)
    independence = min(1.0, independent_map_games / 2)
    contradiction_rate = contradictory_rounds / denominator
    raw = (
        0.45 * support_rate + 0.2 * sample + 0.2 * independence + 0.15 * recency_weight
    ) * (1 - 0.6 * contradiction_rate)
    return round(max(0.0, min(1.0, raw)), 6)


def _unique(values: Iterable[str]) -> Tuple[str, ...]:
    return tuple(dict.fromkeys(values))
