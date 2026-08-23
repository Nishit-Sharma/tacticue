from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

from sqlalchemy import select

from .domain import GroundTruthCorrection, MapGame, Round, Series, StageRun, StateInterval
from .pipeline import downstream_stages_for_correction, recompute_keys
from .store import WayfinderStore
from .corrections import (
    correction_policy,
    effective_correction_leaves,
    effective_replacement,
    replacement_for_revision,
)


@dataclass(frozen=True)
class ReviewItem:
    key: str
    map_game_id: int
    round_id: int | None
    kind: str
    code: str
    message: str
    start_ms: int | None
    end_ms: int | None
    critical: bool
    resolved_by_correction_id: int | None = None
    correction_kind: str | None = None
    target_id: int | None = None
    source_evidence: tuple[dict[str, Any], ...] = ()
    competing_facts: tuple[dict[str, Any], ...] = ()
    effect: str | None = None

    @property
    def resolved(self) -> bool:
        return self.resolved_by_correction_id is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "map_game_id": self.map_game_id,
            "round_id": self.round_id,
            "kind": self.kind,
            "code": self.code,
            "message": self.message,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "critical": self.critical,
            "resolved": self.resolved,
            "resolved_by_correction_id": self.resolved_by_correction_id,
            "correction_kind": self.correction_kind,
            "target_id": self.target_id,
            "source_evidence": list(self.source_evidence),
            "competing_facts": list(self.competing_facts),
            "effect": self.effect,
        }


@dataclass(frozen=True)
class MapGameReadiness:
    map_game_id: int
    ready: bool
    blocking_review_item_keys: tuple[str, ...]
    stale_stage_keys: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_game_id": self.map_game_id,
            "ready": self.ready,
            "blocking_review_item_keys": list(self.blocking_review_item_keys),
            "stale_stage_keys": list(self.stale_stage_keys),
        }


class ReviewService:
    def __init__(self, store: WayfinderStore):
        self.store = store

    def review_items(
        self, *, map_game_id: int | None = None, include_resolved: bool = False
    ) -> list[ReviewItem]:
        with self.store.session() as session:
            query = select(MapGame).order_by(MapGame.id)
            if map_game_id is not None:
                query = query.where(MapGame.id == map_game_id)
            map_games = list(session.scalars(query))
            if map_game_id is not None and not map_games:
                raise ValueError(f"map game {map_game_id} does not exist")
            corrections = list(
                session.scalars(
                    select(GroundTruthCorrection).order_by(GroundTruthCorrection.id)
                )
            )
            resolved = {
                correction.review_item_key: correction.id
                for correction in effective_correction_leaves(corrections)
                if correction.review_item_key is not None
            }
            items: list[ReviewItem] = []
            for game in map_games:
                items.extend(_metadata_items(game.id, None, game.metadata_json, resolved))
                for round_obj in sorted(game.rounds, key=lambda row: row.number):
                    items.extend(
                        _metadata_items(
                            game.id,
                            round_obj.id,
                            round_obj.metadata_json,
                            resolved,
                        )
                    )
            return [item for item in items if include_resolved or not item.resolved]

    def apply_correction(
        self,
        *,
        correction_kind: str,
        map_game_id: int,
        target_id: int,
        replacement: Mapping[str, Any],
        reason: str,
        author: str,
        review_item_key: str | None = None,
        supersedes_id: int | None = None,
    ) -> GroundTruthCorrection:
        target_type = correction_policy(correction_kind).target_type
        if not reason.strip() or not author.strip():
            raise ValueError("correction reason and author are required")
        replacement_json = dict(replacement)
        _validate_replacement(correction_kind, replacement_json)
        with self.store.session() as session:
            game = session.get(MapGame, map_game_id)
            if game is None:
                raise ValueError(f"map game {map_game_id} does not exist")
            target = _load_target(session, target_type, target_id)
            _validate_scope(session, game, target_type, target)
            corrections = list(
                session.scalars(
                    select(GroundTruthCorrection)
                    .where(GroundTruthCorrection.map_game_id == map_game_id)
                    .order_by(GroundTruthCorrection.id)
                )
            )
            _validate_values(
                correction_kind,
                target,
                replacement_json,
                effective_replacement(
                    corrections, target_type=target_type, target_id=target_id
                ),
            )
            reviewed_replacement = replacement_for_revision(
                corrections,
                supersedes_id=supersedes_id,
                replacement=replacement_json,
            )
        if review_item_key is not None:
            review_item = next(
                (
                    item
                    for item in self.review_items(
                        map_game_id=map_game_id, include_resolved=True
                    )
                    if item.key == review_item_key
                ),
                None,
            )
            if review_item is None:
                raise ValueError("review item does not belong to the affected Map Game")
            if not _matches_review_fact(
                review_item, correction_kind, target_id, reviewed_replacement
            ):
                raise ValueError("correction does not match a supported fact for the review item")
        return self.store.apply_correction(
            correction_kind=correction_kind,
            map_game_id=map_game_id,
            target_type=target_type,
            target_id=target_id,
            replacement_json=replacement_json,
            reason=reason.strip(),
            reviewer=author.strip(),
            stale_stage_keys=downstream_stages_for_correction(correction_kind),
            review_item_key=review_item_key,
            supersedes_id=supersedes_id,
        )

    def corrections(self, map_game_id: int) -> list[dict[str, Any]]:
        rows = self.store.corrections_for_map_game(map_game_id)
        return [self.correction_dict(row) for row in rows]

    def correction_dict(self, correction: GroundTruthCorrection) -> dict[str, Any]:
        with self.store.session() as session:
            target = _load_target(session, correction.target_type, correction.target_id)
            original = _original_value(correction.target_type, target)
        return {
            "id": correction.id,
            "correction_kind": correction.correction_kind,
            "map_game_id": correction.map_game_id,
            "target_type": correction.target_type,
            "target_id": correction.target_id,
            "original": original,
            "replacement": correction.replacement_json,
            "reason": correction.reason,
            "author": correction.reviewer,
            "created_at_ms": correction.created_at_ms,
            "review_item_key": correction.review_item_key,
            "supersedes_id": correction.supersedes_id,
            "stale_stage_keys": correction.stale_stage_keys,
            "recompute_keys": list(
                recompute_keys(correction.map_game_id, correction.correction_kind)
                if correction.map_game_id is not None
                else ()
            ),
        }

    def readiness(self, map_game_id: int) -> MapGameReadiness:
        items = self.review_items(map_game_id=map_game_id)
        blocking = tuple(item.key for item in items if item.critical)
        with self.store.session() as session:
            game = session.get(MapGame, map_game_id)
            if game is None:
                raise ValueError(f"map game {map_game_id} does not exist")
            runs = list(
                session.scalars(
                    select(StageRun)
                    .where(StageRun.map_game_id == map_game_id)
                    .order_by(StageRun.id)
                )
            )
            latest = {run.stage_key: run for run in runs}
            required = {
                key
                for correction in session.scalars(
                    select(GroundTruthCorrection).where(
                        GroundTruthCorrection.map_game_id == map_game_id
                    )
                )
                for key in correction.stale_stage_keys
            }
            stale = tuple(
                sorted(
                    key
                    for key in required
                    if key not in latest
                    or latest[key].stale
                    or latest[key].status != "completed"
                )
            )
            ready = game.completed and not blocking and not stale
        return MapGameReadiness(map_game_id, ready, blocking, stale)

    def ready_map_games(self) -> list[int]:
        with self.store.session() as session:
            ids = list(session.scalars(select(MapGame.id).order_by(MapGame.id)))
        return [map_game_id for map_game_id in ids if self.readiness(map_game_id).ready]


def _metadata_items(
    map_game_id: int,
    round_id: int | None,
    metadata: Mapping[str, Any],
    resolved: Mapping[str | None, int],
) -> list[ReviewItem]:
    items: list[ReviewItem] = []
    nested = metadata.get("map_game")
    if isinstance(nested, dict):
        metadata = {**metadata, **nested}
    stored_identity_rows = metadata.get("identity_conflicts", [])
    identity_rows = list(stored_identity_rows) if isinstance(stored_identity_rows, list) else []
    stored_ambiguities = metadata.get("ambiguities", [])
    if isinstance(stored_ambiguities, list):
        identity_rows.extend(
            row
            for row in stored_ambiguities
            if "identity"
            in (str(row.get("code", "")) if isinstance(row, dict) else str(row))
        )
    groups = (
        ("critical_boundary", metadata.get("critical_ambiguities", []), True),
        ("identity_conflict", identity_rows, True),
    )
    for kind, rows, critical in groups:
        if not isinstance(rows, list):
            continue
        for row in rows:
            value = row if isinstance(row, dict) else {"code": str(row), "message": str(row)}
            code = str(value.get("code", kind))
            message = str(value.get("message", code))
            start_ms = _optional_int(value.get("start_ms"))
            end_ms = _optional_int(value.get("end_ms"))
            key = _item_key(map_game_id, round_id, kind, code, start_ms, end_ms)
            items.append(
                ReviewItem(
                    key,
                    map_game_id,
                    round_id,
                    kind,
                    code,
                    message,
                    start_ms,
                    end_ms,
                    critical,
                    resolved.get(key),
                    _optional_text(value.get("correction_kind")),
                    _optional_int(value.get("target_id")),
                    _mapping_rows(value.get("source_evidence", value.get("evidence", []))),
                    _mapping_rows(value.get("competing_facts", value.get("candidates", []))),
                    _optional_text(value.get("effect")),
                )
            )
    return items


def _item_key(*parts: Any) -> str:
    encoded = json.dumps(parts, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _optional_text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _mapping_rows(value: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(value, list):
        return ()
    return tuple(dict(row) for row in value if isinstance(row, Mapping))


def _matches_review_fact(
    item: ReviewItem,
    correction_kind: str,
    target_id: int,
    replacement: Mapping[str, Any],
) -> bool:
    if not item.competing_facts:
        return (
            item.correction_kind == correction_kind
            and item.target_id == target_id
        )
    for fact in item.competing_facts:
        fact_replacement = fact.get("replacement")
        if not isinstance(fact_replacement, Mapping):
            continue
        if (
            _optional_text(fact.get("correction_kind")) or item.correction_kind
        ) != correction_kind:
            continue
        if (_optional_int(fact.get("target_id")) or item.target_id) != target_id:
            continue
        if dict(fact_replacement) == dict(replacement):
            return True
    return False


def _load_target(session: Any, target_type: str, target_id: int) -> Any:
    models = {"state_intervals": StateInterval, "map_games": MapGame, "rounds": Round}
    model = models.get(target_type)
    target = session.get(model, target_id) if model is not None else None
    if target is None:
        raise ValueError(f"{target_type} {target_id} does not exist")
    return target


def _validate_scope(session: Any, game: MapGame, target_type: str, target: Any) -> None:
    if target_type == "map_games" and target.id != game.id:
        raise ValueError("correction target does not belong to the affected Map Game")
    if target_type == "rounds" and target.map_game_id != game.id:
        raise ValueError("correction target does not belong to the affected Map Game")
    if target_type == "state_intervals":
        if target.round_id is not None and target.round.map_game_id != game.id:
            raise ValueError("correction target does not belong to the affected Map Game")
        segment_id = session.scalar(
            select(Series.segment_id).where(Series.id == game.series_id)
        )
        if target.segment_id != segment_id:
            raise ValueError("correction target does not belong to the affected Map Game")


def _validate_replacement(correction_kind: str, replacement: Mapping[str, Any]) -> None:
    if not replacement:
        raise ValueError("correction replacement cannot be empty")
    unknown = set(replacement) - correction_policy(correction_kind).fields
    if unknown:
        raise ValueError(f"unsupported {correction_kind} fields: {', '.join(sorted(unknown))}")


def _validate_values(
    correction_kind: str,
    target: Any,
    replacement: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> None:
    if correction_kind == "interval":
        start = replacement.get("start_ms", effective.get("start_ms", target.start_ms))
        end = replacement.get("end_ms", effective.get("end_ms", target.end_ms))
        if not _is_non_negative_int(start) or not _is_non_negative_int(end) or end <= start:
            raise ValueError("corrected interval must have non-negative start_ms < end_ms")
    elif correction_kind == "live_replay":
        if replacement.get("broadcast_state") not in {
            "live_observer_feed",
            "replay",
            "replay_transition",
        }:
            raise ValueError("live/replay correction requires a canonical broadcast_state")
    elif correction_kind in {"identity", "map_revision"}:
        if any(not isinstance(value, str) or not value.strip() for value in replacement.values()):
            raise ValueError(f"{correction_kind} values must be non-empty strings")
    elif correction_kind == "score":
        for key in ("score_before", "score_after"):
            value = replacement.get(key)
            if value is not None and (
                not isinstance(value, (list, tuple))
                or len(value) != 2
                or any(not _is_non_negative_int(score) for score in value)
            ):
                raise ValueError(f"{key} must contain two non-negative integers")
        winner = replacement.get("winner")
        if winner is not None and (not isinstance(winner, str) or not winner.strip()):
            raise ValueError("winner must be a non-empty string")
    elif correction_kind == "round":
        if "number" in replacement and (
            not _is_non_negative_int(replacement["number"]) or replacement["number"] < 1
        ):
            raise ValueError("round number must be positive")
        for key in ("setup_start_ms", "live_start_ms", "resolution_ms"):
            value = replacement.get(key)
            if value is not None and not _is_non_negative_int(value):
                raise ValueError(f"{key} must be a non-negative integer or null")
        setup = replacement.get(
            "setup_start_ms", effective.get("setup_start_ms", target.setup_start_ms)
        )
        live = replacement.get(
            "live_start_ms", effective.get("live_start_ms", target.live_start_ms)
        )
        resolution = replacement.get(
            "resolution_ms", effective.get("resolution_ms", target.resolution_ms)
        )
        if live is not None and setup is not None and live < setup:
            raise ValueError("live_start_ms cannot precede setup_start_ms")
        if resolution is not None and live is not None and resolution < live:
            raise ValueError("resolution_ms cannot precede live_start_ms")
        winner = replacement.get("winner")
        if winner is not None and (not isinstance(winner, str) or not winner.strip()):
            raise ValueError("winner must be a non-empty string")
    elif correction_kind == "side" and replacement.get("side") not in {"attack", "defense"}:
        raise ValueError("side must be attack or defense")


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _original_value(target_type: str, target: Any) -> dict[str, Any]:
    if target_type == "state_intervals":
        return {
            "start_ms": target.start_ms,
            "end_ms": target.end_ms,
            "broadcast_state": target.broadcast_state,
            "game_state": target.game_state,
            "round_stage": target.round_stage,
            "evidence": target.evidence_json,
        }
    if target_type == "map_games":
        return {
            "official_map": target.official_map,
            "metadata": target.metadata_json,
            "target_team": target.series.target_team,
            "opponent": target.series.opponent,
        }
    return {
        "number": target.number,
        "setup_start_ms": target.setup_start_ms,
        "live_start_ms": target.live_start_ms,
        "resolution_ms": target.resolution_ms,
        "winner": target.winner,
        "metadata": target.metadata_json,
    }
