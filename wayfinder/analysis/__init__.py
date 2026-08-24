"""Deterministic scouting analysis built from evidence-safe competitive inputs."""

from .aggregate import (
    AnalysisObservation,
    Claim,
    RoundContext,
    RoundRef,
    Scope,
    aggregate_tendency,
    exact_meta_rows,
    partition_observations,
    useful_scopes,
)
from .counterplay import Recommendation, rank_counterplay
from .dossier import Dossier, build_dossier
from .tactics import (
    Pivot,
    Reaction,
    StageInterval,
    TacticalRound,
    derive_round_tactics,
    derive_tactical_claims,
    pressure_observations,
    tactical_observations,
)

__all__ = [
    "AnalysisObservation",
    "Claim",
    "Dossier",
    "Pivot",
    "Reaction",
    "Recommendation",
    "RoundContext",
    "RoundRef",
    "Scope",
    "StageInterval",
    "TacticalRound",
    "aggregate_tendency",
    "build_dossier",
    "derive_round_tactics",
    "derive_tactical_claims",
    "exact_meta_rows",
    "partition_observations",
    "pressure_observations",
    "tactical_observations",
    "rank_counterplay",
    "useful_scopes",
]
