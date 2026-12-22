from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Optional, Sequence, Tuple

from ..extraction.pressure import PressureSignal
from .aggregate import (
    AnalysisObservation,
    Claim,
    RoundContext,
    Scope,
    aggregate_tendency,
    exact_meta_rows,
    useful_scopes,
    _matches_scope,
)


STAGES = ("setup", "opening", "mid_round", "commitment", "resolution")
_MEASURABLE_ACTIONS = {
    "combat",
    "direction_change",
    "movement",
    "objective",
    "pressure",
    "utility",
}
_COMMITMENT_ACTIONS = {"commitment", "defuse", "execute", "retake", "spike_plant"}
_RESOLUTION_ACTIONS = {
    "defuse",
    "elimination",
    "round_outcome",
    "save",
    "time_expiry",
}


@dataclass(frozen=True)
class StageInterval:
    stage: str
    start_ms: int
    end_ms: int
    observation_ids: Tuple[str, ...]
    evidence_ids: Tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            self.stage not in STAGES
            or self.start_ms < 0
            or self.end_ms <= self.start_ms
        ):
            raise ValueError("stage intervals require a known stage and valid interval")

    def to_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "observation_ids": list(self.observation_ids),
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class Reaction:
    opponent_observation_id: str
    target_observation_id: str
    elapsed_ms: int
    evidence_ids: Tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "opponent_observation_id": self.opponent_observation_id,
            "target_observation_id": self.target_observation_id,
            "elapsed_ms": self.elapsed_ms,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class Pivot:
    observation_id: str
    timestamp_ms: int
    from_location: Optional[str]
    to_location: Optional[str]
    evidence_ids: Tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "observation_id": self.observation_id,
            "timestamp_ms": self.timestamp_ms,
            "from_location": self.from_location,
            "to_location": self.to_location,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class TacticalRound:
    context: RoundContext
    live_start_ms: int
    end_ms: int
    observations: Tuple[AnalysisObservation, ...]
    stages: Tuple[StageInterval, ...]
    reactions: Tuple[Reaction, ...]
    pivots: Tuple[Pivot, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "record_type": "round",
            "meta_window_id": self.context.meta_window_id,
            "map_game_id": self.context.map_game_id,
            "round_number": self.context.round_number,
            "official_map": self.context.official_map,
            "target_team": self.context.target_team,
            "opponent": self.context.opponent,
            "side": self.context.side,
            "composition": list(self.context.composition),
            "roster_revision": self.context.roster_revision,
            "live_start_ms": self.live_start_ms,
            "end_ms": self.end_ms,
            "outcome": _round_outcome(self.context),
            "observations": [row.to_dict() for row in self.observations],
            "stages": [row.to_dict() for row in self.stages],
            "reactions": [row.to_dict() for row in self.reactions],
            "pivots": [row.to_dict() for row in self.pivots],
            "unknowns": _round_unknowns(self),
        }


def derive_round_tactics(
    context: RoundContext,
    observations: Iterable[AnalysisObservation],
    *,
    live_start_ms: int,
    end_ms: int,
    opening_window_ms: int = 20_000,
    reaction_window_ms: int = 8_000,
    commitment_window_ms: int = 5_000,
) -> TacticalRound:
    """Derive observable stages and associations; never infer intent or causation."""

    if live_start_ms < 0 or end_ms <= live_start_ms:
        raise ValueError("round tactical boundaries are invalid")
    if min(opening_window_ms, reaction_window_ms, commitment_window_ms) <= 0:
        raise ValueError("tactical windows must be positive")
    rows = tuple(sorted(observations, key=lambda row: (row.timestamp_ms, row.id)))
    if any(row.context != context for row in rows):
        raise ValueError("tactical observations must belong to the selected Round")
    if any(row.timestamp_ms >= end_ms for row in rows):
        raise ValueError("tactical observations must occur before round end")

    resolution_ms = next(
        (row.timestamp_ms for row in rows if row.kind in _RESOLUTION_ACTIONS), end_ms
    )
    commitment_ms = _commitment_timestamp(
        rows, live_start_ms, resolution_ms, commitment_window_ms
    )
    adaptation_ms = next(
        (
            row.timestamp_ms
            for row in rows
            if row.timestamp_ms >= live_start_ms
            and row.team_role == "target_team"
            and row.kind in {"direction_change", "stall"}
        ),
        live_start_ms + opening_window_ms,
    )
    opening_end = min(
        max(live_start_ms + 1, adaptation_ms), commitment_ms, resolution_ms
    )
    boundaries = [
        (
            "setup",
            min((row.timestamp_ms for row in rows), default=live_start_ms),
            live_start_ms,
        ),
        ("opening", live_start_ms, opening_end),
        ("mid_round", opening_end, commitment_ms),
        ("commitment", commitment_ms, resolution_ms),
        ("resolution", resolution_ms, end_ms),
    ]
    stages = tuple(
        _stage(stage, start, stop, rows)
        for stage, start, stop in boundaries
        if stop > start
    )
    reactions = _reactions(rows, reaction_window_ms, live_start_ms, resolution_ms)
    pivots = tuple(
        Pivot(
            row.id,
            row.timestamp_ms,
            _optional_text(row.attributes.get("from_location")),
            row.location or _optional_text(row.attributes.get("to_location")),
            row.evidence_ids,
        )
        for row in rows
        if row.team_role == "target_team"
        and row.kind == "direction_change"
        and live_start_ms <= row.timestamp_ms < resolution_ms
    )
    return TacticalRound(
        context, live_start_ms, end_ms, rows, stages, reactions, pivots
    )


def tactical_observations(
    observations: Iterable[AnalysisObservation], *, end_ms: int
) -> tuple[AnalysisObservation, ...]:
    """Keep resolution evidence reviewable without treating it as tactical time."""

    if end_ms < 1:
        raise ValueError("round tactical end must be positive")
    return tuple(row for row in observations if row.timestamp_ms < end_ms)


def pressure_observations(
    context: RoundContext, signals: Iterable[PressureSignal]
) -> tuple[AnalysisObservation, ...]:
    """Convert tracking outputs into aggregate-ready observable patterns."""

    rows = []
    for signal in signals:
        if signal.round_number != context.round_number:
            continue
        commitment = (
            signal.final_commitment.location if signal.final_commitment else "unknown"
        )
        value = f"{signal.location}->{commitment}"
        attributes = {
            "case_id": signal.case_id,
            "pressure_location": signal.location,
            "commitment_location": commitment,
            "participating_players": signal.participating_players,
            "participating_player_count": signal.participating_player_count,
            "utility_categories": signal.utility_categories,
            "duration_ms": signal.duration_ms,
            "timing_from_live_start_ms": signal.timing_from_live_start_ms,
            "pivot_locations": signal.pivot.to_locations if signal.pivot else (),
        }
        rows.append(
            AnalysisObservation(
                id=f"pressure:{context.map_game_id}:{context.round_number}:{signal.case_id}",
                context=context,
                timestamp_ms=signal.start_ms,
                kind="pressure_commitment",
                value=value,
                location=signal.location,
                evidence_ids=signal.evidence,
                attributes=attributes,
            )
        )
        for player in signal.participating_players:
            rows.append(
                AnalysisObservation(
                    id=f"pressure-player:{context.map_game_id}:{context.round_number}:{signal.case_id}:{player}",
                    context=context,
                    timestamp_ms=signal.start_ms,
                    kind="player_centered_pattern",
                    value=value,
                    location=signal.location,
                    player=player,
                    evidence_ids=signal.evidence,
                    attributes=attributes,
                )
            )
    return tuple(rows)


def derive_tactical_claims(
    observations: Iterable[AnalysisObservation],
    rounds: Iterable[RoundContext],
    *,
    meta_window_id: str,
) -> tuple[Claim, ...]:
    observation_rows = tuple(exact_meta_rows(observations, meta_window_id))
    target_rows = tuple(
        row
        for row in observation_rows
        if row.team_role == "target_team" and row.reviewed
    )
    round_rows = tuple(exact_meta_rows(rounds, meta_window_id))
    claims = []
    patterns: dict[tuple[str, str], list[AnalysisObservation]] = {}
    rows_by_kind: dict[str, list[AnalysisObservation]] = {}
    for row in target_rows:
        if row.kind in {
                "ability_use",
                "commitment",
                "direction_change",
                "execute",
                "mid_round",
                "objective",
                "opening",
                "player_centered_pattern",
                "pivot",
                "pressure",
                "pressure_commitment",
                "reaction",
                "resolution",
                "setup",
                "setup_position",
                "spike_plant",
                "utility",
        }:
            patterns.setdefault((row.kind, row.value), []).append(row)
            rows_by_kind.setdefault(row.kind, []).append(row)
    for (kind, value), matching in sorted(patterns.items()):
        first = matching[0]
        details = dict(first.attributes)
        claim_type = (
            "tell"
            if kind in {"pressure_commitment", "player_centered_pattern"}
            else "tendency"
        )
        for scope in useful_scopes(matching, meta_window_id):
            claim = aggregate_tendency(
                rows_by_kind[kind],
                round_rows,
                meta_window_id=meta_window_id,
                kind=kind,
                value=value,
                scope=scope,
                claim_type=claim_type,
                label=f"{kind.replace('_', ' ')}: {value}",
                details=details,
            )
            if claim is not None:
                claims.append(claim)
    claims.extend(_outcome_claims(round_rows, meta_window_id))
    return tuple(
        sorted(_dedupe_claims(claims), key=lambda row: (-row.confidence, row.id))
    )


def _outcome_claims(rounds: Sequence[RoundContext], meta_window_id: str) -> list[Claim]:
    observations = tuple(
        AnalysisObservation(
            id=_round_outcome(row)["id"],
            context=row,
            timestamp_ms=row.observed_at_ms,
            kind="round_outcome",
            value="won" if row.won else "lost",
            evidence_ids=row.evidence_ids,
            reviewed=True,
        )
        for row in rounds
        if row.won is not None and row.evidence_ids
    )
    claims = []
    known_rounds = tuple(row.context for row in observations)
    for scope in useful_scopes(observations, meta_window_id):
        scoped = [row for row in observations if _observation_in_scope(row, scope)]
        if not scoped:
            continue
        wins = sum(row.value == "won" for row in scoped)
        if wins / len(scoped) >= 0.6:
            value, claim_type = "won", "strength"
        elif (len(scoped) - wins) / len(scoped) >= 0.6:
            value, claim_type = "lost", "weakness"
        else:
            continue
        claim = aggregate_tendency(
            observations,
            known_rounds,
            meta_window_id=meta_window_id,
            kind="round_outcome",
            value=value,
            scope=scope,
            claim_type=claim_type,
            label=f"{claim_type}: {value} Rounds in {scope.name}",
            details={"outcome": value},
        )
        if claim:
            missing = len({row.ref for row in rounds if _matches_scope(row, scope)}) - claim.denominator
            if missing:
                claim = replace(claim, unknowns=claim.unknowns + (f"outcome unavailable for {missing} Rounds in this scope",))
            claims.append(claim)
    return claims


def _round_outcome(context: RoundContext) -> Optional[dict[str, object]]:
    if context.won is None or not context.evidence_ids:
        return None
    return {
        "id": f"outcome:{context.map_game_id}:{context.round_number}",
        "value": "won" if context.won else "lost",
        "timestamp_ms": context.observed_at_ms,
        "evidence_ids": list(context.evidence_ids),
    }


def _commitment_timestamp(
    rows: Sequence[AnalysisObservation],
    live_start_ms: int,
    resolution_ms: int,
    window_ms: int,
) -> int:
    explicit = next(
        (
            row.timestamp_ms
            for row in rows
            if row.team_role == "target_team"
            and row.timestamp_ms >= live_start_ms
            and row.kind in _COMMITMENT_ACTIONS
        ),
        None,
    )
    if explicit is not None:
        return min(explicit, resolution_ms)
    candidates = [
        row
        for row in rows
        if row.team_role == "target_team"
        and row.timestamp_ms >= live_start_ms
        and row.location
        and row.kind in _MEASURABLE_ACTIONS
    ]
    for candidate in candidates:
        players = {
            row.player
            for row in candidates
            if row.location == candidate.location
            and candidate.timestamp_ms
            <= row.timestamp_ms
            <= candidate.timestamp_ms + window_ms
            and row.player
        }
        if len(players) >= 2:
            return min(candidate.timestamp_ms, resolution_ms)
    return resolution_ms


def _stage(
    stage: str,
    start_ms: int,
    end_ms: int,
    rows: Sequence[AnalysisObservation],
) -> StageInterval:
    owned = tuple(row for row in rows if start_ms <= row.timestamp_ms < end_ms)
    return StageInterval(
        stage,
        start_ms,
        end_ms,
        tuple(row.id for row in owned),
        tuple(dict.fromkeys(item for row in owned for item in row.evidence_ids)),
    )


def _reactions(
    rows: Sequence[AnalysisObservation],
    window_ms: int,
    live_start_ms: int,
    resolution_ms: int,
) -> Tuple[Reaction, ...]:
    reactions = []
    targets = [
        row
        for row in rows
        if row.team_role == "target_team"
        and row.kind in _MEASURABLE_ACTIONS
        and live_start_ms <= row.timestamp_ms < resolution_ms
    ]
    for opponent in (
        row
        for row in rows
        if row.team_role == "opponent"
        and row.kind in _MEASURABLE_ACTIONS | _COMMITMENT_ACTIONS
        and live_start_ms <= row.timestamp_ms < resolution_ms
    ):
        target = next(
            (
                row
                for row in targets
                if opponent.timestamp_ms
                < row.timestamp_ms
                <= opponent.timestamp_ms + window_ms
            ),
            None,
        )
        if target:
            reactions.append(
                Reaction(
                    opponent.id,
                    target.id,
                    target.timestamp_ms - opponent.timestamp_ms,
                    tuple(dict.fromkeys(opponent.evidence_ids + target.evidence_ids)),
                )
            )
    return tuple(reactions)


def _round_unknowns(round_: TacticalRound) -> list[str]:
    unknowns = []
    present = {row.stage for row in round_.stages}
    for stage in STAGES:
        if stage not in present:
            unknowns.append(f"{stage} boundary unavailable")
    if not round_.reactions:
        unknowns.append("no evidence-backed Reaction")
    if not round_.pivots:
        unknowns.append("no evidence-backed Pivot")
    return unknowns


def _optional_text(value: object) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def _observation_in_scope(row: AnalysisObservation, scope: Scope) -> bool:
    context = row.context
    return all(
        expected in (None, ()) or actual == expected
        for actual, expected in (
            (context.official_map, scope.official_map),
            (context.opponent, scope.opponent),
            (context.side, scope.side),
            (context.composition, scope.composition),
            (row.player, scope.player),
            (context.roster_revision, scope.roster_revision),
        )
    )


def _dedupe_claims(claims: Iterable[Claim]) -> tuple[Claim, ...]:
    return tuple({row.id: row for row in claims}.values())
