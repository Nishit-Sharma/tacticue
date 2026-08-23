from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class CorrectionPolicy:
    target_type: str
    fields: frozenset[str]
    downstream_stages: tuple[str, ...]


POLICIES = {
    "interval": CorrectionPolicy(
        "state_intervals",
        frozenset({"start_ms", "end_ms"}),
        ("canonical_game_state", "deep_observations", "tactical_claims", "dossier"),
    ),
    "live_replay": CorrectionPolicy(
        "state_intervals",
        frozenset({"broadcast_state"}),
        ("canonical_game_state", "deep_observations", "tactical_claims", "dossier"),
    ),
    "identity": CorrectionPolicy(
        "map_games",
        frozenset(
            {"target_team", "opponent", "target_broadcast_slot", "opponent_broadcast_slot"}
        ),
        ("deep_observations", "tactical_claims", "dossier"),
    ),
    "map_revision": CorrectionPolicy(
        "map_games",
        frozenset({"official_map", "map_revision"}),
        ("deep_observations", "tactical_claims", "dossier"),
    ),
    "score": CorrectionPolicy(
        "rounds",
        frozenset({"score_before", "score_after", "winner"}),
        ("canonical_game_state", "tactical_claims", "dossier"),
    ),
    "round": CorrectionPolicy(
        "rounds",
        frozenset({"number", "setup_start_ms", "live_start_ms", "resolution_ms", "winner"}),
        ("canonical_game_state", "deep_observations", "tactical_claims", "dossier"),
    ),
    "side": CorrectionPolicy(
        "rounds",
        frozenset({"side"}),
        ("canonical_game_state", "tactical_claims", "dossier"),
    ),
}


def correction_policy(kind: str) -> CorrectionPolicy:
    try:
        return POLICIES[kind]
    except KeyError as error:
        raise ValueError(f"unsupported correction kind: {kind}") from error


def effective_replacement(
    corrections: Iterable[Any], *, target_type: str, target_id: int
) -> dict[str, Any]:
    rows = [
        row
        for row in corrections
        if row.target_type == target_type and row.target_id == target_id
    ]
    superseded = {row.supersedes_id for row in rows if row.supersedes_id is not None}
    merged: dict[str, Any] = {}
    for row in rows:
        if row.id not in superseded:
            merged.update(dict(row.replacement_json))
    return merged
