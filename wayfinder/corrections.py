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
    "detection": CorrectionPolicy(
        "detections",
        frozenset({"decision", "label", "output_json"}),
        ("vision_observations", "deep_observations", "tactical_claims", "dossier"),
    ),
    "observation": CorrectionPolicy(
        "observations",
        frozenset({"decision", "kind", "value_json"}),
        ("deep_observations", "tactical_claims", "dossier"),
    ),
    "round_observations": CorrectionPolicy(
        "rounds",
        frozenset(
            {
                "observations",
                "reviewed_scope_complete_round_killfeed",
                "reviewed_labels_sha256",
            }
        ),
        ("vision_observations", "deep_observations", "tactical_claims", "dossier"),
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
    rows = tuple(corrections)
    _correction_chains(rows)
    merged: dict[str, Any] = {}
    for row in sorted(rows, key=lambda correction: correction.id):
        if (row.target_type, row.target_id) == (target_type, target_id):
            merged.update(dict(row.replacement_json))
    return merged


def effective_correction_leaves(corrections: Iterable[Any]) -> tuple[Any, ...]:
    return tuple(chain[-1] for chain in _correction_chains(corrections))


def replacement_for_revision(
    corrections: Iterable[Any],
    *,
    supersedes_id: int | None,
    replacement: dict[str, Any],
) -> dict[str, Any]:
    chains = _correction_chains(corrections)
    merged: dict[str, Any] = {}
    if supersedes_id is not None:
        for chain in chains:
            for row in chain:
                merged.update(dict(row.replacement_json))
                if row.id == supersedes_id:
                    merged.update(replacement)
                    return merged
            merged.clear()
        raise ValueError("superseded correction does not exist")
    merged.update(replacement)
    return merged


def validate_active_correction_ownership(corrections: Iterable[Any]) -> None:
    owners: dict[tuple[Any, ...], list[tuple[frozenset[str], int]]] = {}
    for chain in _correction_chains(corrections):
        leaf = chain[-1]
        scope = (
            leaf.target_type,
            leaf.target_id,
            leaf.map_game_id,
        )
        fields = frozenset(
            field for row in chain for field in dict(row.replacement_json)
        )
        for owned_fields, owner_id in owners.setdefault(scope, []):
            overlap = fields & owned_fields
            if overlap:
                names = ", ".join(sorted(overlap))
                raise ValueError(
                    f"active correction histories {owner_id} and {leaf.id} "
                    f"both own fields: {names}"
                )
        owners[scope].append((fields, leaf.id))


def _correction_chains(corrections: Iterable[Any]) -> tuple[tuple[Any, ...], ...]:
    rows = tuple(corrections)
    by_id = {row.id: row for row in rows}
    if len(by_id) != len(rows) or None in by_id:
        raise ValueError("correction history contains missing or duplicate identities")

    children: dict[int, list[Any]] = {}
    for row in rows:
        if row.supersedes_id is None:
            continue
        previous = by_id.get(row.supersedes_id)
        if previous is None:
            raise ValueError(
                f"correction {row.id} has missing predecessor {row.supersedes_id}"
            )
        if _chain_scope(previous) != _chain_scope(row):
            raise ValueError(
                f"correction {row.id} has a predecessor outside its correction scope"
            )
        children.setdefault(previous.id, []).append(row)
    branch = next((key for key, values in children.items() if len(values) > 1), None)
    if branch is not None:
        raise ValueError(f"correction history branches at correction {branch}")

    chains = []
    visited = set()
    for leaf in sorted(
        (row for row in rows if row.id not in children), key=lambda row: row.id
    ):
        chain = []
        seen = set()
        current = leaf
        while current is not None:
            if current.id in seen:
                raise ValueError(f"correction history contains a cycle at {current.id}")
            seen.add(current.id)
            visited.add(current.id)
            chain.append(current)
            current = (
                by_id.get(current.supersedes_id)
                if current.supersedes_id is not None
                else None
            )
        chains.append(tuple(reversed(chain)))
    if len(visited) != len(rows):
        raise ValueError("correction history contains a cycle")
    return tuple(chains)


def _chain_scope(row: Any) -> tuple[Any, ...]:
    return (
        row.target_type,
        row.target_id,
        row.correction_kind,
        row.map_game_id,
        row.review_item_key,
    )
