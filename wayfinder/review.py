from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from sqlalchemy import select
from sqlalchemy.orm import joinedload, selectinload

from .artifacts import is_sha256

from .domain import (
    Artifact,
    Detection,
    GroundTruthCorrection,
    MapGame,
    Observation,
    RawSample,
    Round,
    Series,
    Source,
    StageRun,
    StateInterval,
)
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
            games, runs, corrections = _review_scope(
                session, [map_game_id] if map_game_id is not None else None
            )
            items = _review_items(session, games, runs, corrections)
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
                session=session,
                game=game,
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
        with self.store.session() as session:
            if session.get(MapGame, map_game_id) is None:
                raise ValueError(f"map game {map_game_id} does not exist")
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
        return self.readiness_many([map_game_id])[0]

    def readiness_many(
        self, map_game_ids: Iterable[int] | None = None
    ) -> list[MapGameReadiness]:
        with self.store.session() as session:
            games, runs, corrections = _review_scope(session, map_game_ids)
            if not games:
                return []
            blocking = defaultdict(list)
            for item in _review_items(session, games, runs, corrections):
                if item.critical and not item.resolved:
                    blocking[item.map_game_id].append(item.key)
            latest = defaultdict(dict)
            for run in runs:
                latest[run.map_game_id][run.stage_key] = run
            required = defaultdict(set)
            for correction in corrections:
                required[correction.map_game_id].update(correction.stale_stage_keys)
            result = []
            for game in games:
                stages = latest[game.id]
                stale = tuple(sorted(
                    key for key in required[game.id]
                    if key not in stages or stages[key].stale or stages[key].status != "completed"
                ))
                keys = tuple(blocking[game.id])
                result.append(MapGameReadiness(
                    game.id, game.completed and not keys and not stale, keys, stale
                ))
            return result

    def ready_map_games(self) -> list[int]:
        return [row.map_game_id for row in self.readiness_many() if row.ready]


def _review_scope(
    session: Any, map_game_ids: Iterable[int] | None
) -> tuple[list[MapGame], list[StageRun], list[GroundTruthCorrection]]:
    ids = set(map_game_ids) if map_game_ids is not None else None
    query = select(MapGame).options(selectinload(MapGame.rounds)).order_by(MapGame.id)
    if ids is not None:
        query = query.where(MapGame.id.in_(ids))
    games = list(session.scalars(query))
    if ids is not None:
        missing = ids - {game.id for game in games}
        if missing:
            raise ValueError(f"map game {min(missing)} does not exist")
    game_ids = [game.id for game in games]
    runs = list(session.scalars(
        select(StageRun).where(StageRun.map_game_id.in_(game_ids)).order_by(StageRun.id)
    )) if game_ids else []
    # Supersession is evaluated over the complete append-only correction history.
    corrections = list(session.scalars(
        select(GroundTruthCorrection).order_by(GroundTruthCorrection.id)
    )) if game_ids else []
    return games, runs, corrections


def _review_items(
    session: Any,
    games: list[MapGame],
    runs: list[StageRun],
    corrections: list[GroundTruthCorrection],
) -> list[ReviewItem]:
    if not games:
        return []
    resolved = {
        correction.review_item_key: correction.id
        for correction in effective_correction_leaves(corrections)
        if correction.review_item_key is not None
    }
    active_vision = {
        run.map_game_id: run
        for run in runs
        if run.stage_key == "vision_detections" and run.status == "completed" and not run.stale
    }
    detections = defaultdict(list)
    rows = session.execute(
        select(Detection, Round.map_game_id)
        .join(RawSample, Detection.raw_sample_id == RawSample.id)
        .join(StateInterval, RawSample.state_interval_id == StateInterval.id)
        .join(Round, StateInterval.round_id == Round.id)
        .where(Round.map_game_id.in_([game.id for game in games]))
        .options(
            joinedload(Detection.raw_sample).joinedload(RawSample.state_interval),
            joinedload(Detection.raw_sample).joinedload(RawSample.artifact),
            selectinload(Detection.observations),
        )
        .order_by(Detection.id)
    )
    for detection, game_id in rows:
        detections[game_id].append(detection)
    artifact_sha256 = set(session.scalars(select(Artifact.sha256)))
    items = []
    for game in games:
        items.extend(_metadata_items(game.id, None, game.metadata_json, resolved))
        for round_obj in sorted(game.rounds, key=lambda row: row.number):
            items.extend(_metadata_items(game.id, round_obj.id, round_obj.metadata_json, resolved))
        items.extend(_vision_items(
            game.id, resolved, active_vision.get(game.id), detections[game.id], artifact_sha256
        ))
    return items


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


def _vision_items(
    map_game_id: int,
    resolved: Mapping[str | None, int],
    latest_run: StageRun | None,
    detections: list[Detection],
    artifact_sha256: set[str],
) -> list[ReviewItem]:
    active_provenance = dict(latest_run.input_json) if latest_run else None
    if active_provenance is not None:
        detections = [
            row for row in detections
            if row.raw_sample.payload_json.get("provenance") == active_provenance
        ]
    items = [
        ReviewItem(
            _item_key(
                map_game_id,
                None,
                "vision_coverage",
                index,
                row.get("timestamp_ms"),
                row.get("lane"),
            ),
            map_game_id,
            None,
            "vision_coverage",
            str(row.get("lane", "unknown")),
            (
                str(row["reason"])
                if isinstance(row.get("reason"), str) and row["reason"].strip()
                else f"Vision coverage is {row.get('coverage', 'unknown')}"
            ),
            _optional_int(row.get("timestamp_ms")),
            _optional_int(row.get("end_ms")),
            False,
            source_evidence=(
                (
                    {
                        "id": f"frame:{row['frame_sha256']}",
                        "label": "Source frame",
                        "role": "frame",
                        "timestamp_ms": row.get("timestamp_ms"),
                        "frame_url": f"/api/workflow/evidence/{row['frame_sha256']}",
                    },
                )
                if isinstance(row.get("frame_sha256"), str)
                and row["frame_sha256"] in artifact_sha256
                and is_sha256(row["frame_sha256"])
                else ()
            ),
            effect="Coverage remains explicit and does not create a gameplay fact.",
        )
        for index, row in enumerate(
            active_provenance.get("coverage", ()) if active_provenance else ()
        )
        if isinstance(row, Mapping)
    ]
    for detection in detections:
        items.append(
            _vision_item(
                detection,
                map_game_id=map_game_id,
                round_id=detection.raw_sample.state_interval.round_id,
                kind="vision_detection",
                correction_kind="detection",
                code=detection.label,
                original={
                    "label": detection.label,
                    "output_json": dict(detection.output_json),
                },
                confidence=detection.detector_confidence,
                resolved=resolved,
                critical=False,
                artifact_sha256=artifact_sha256,
            )
        )
        for observation in detection.observations:
            items.append(
                _vision_item(
                    observation,
                    map_game_id=map_game_id,
                    round_id=detection.raw_sample.state_interval.round_id,
                    kind="vision_observation",
                    correction_kind="observation",
                    code=observation.kind,
                    original={
                        "kind": observation.kind,
                        "value_json": dict(observation.value_json),
                    },
                    confidence=detection.detector_confidence,
                    resolved=resolved,
                    critical=observation.kind in {"ability_use", "kill", "objective"},
                    artifact_sha256=artifact_sha256,
                )
            )
    return items


def _vision_item(
    target: Detection | Observation,
    *,
    map_game_id: int,
    round_id: int | None,
    kind: str,
    correction_kind: str,
    code: str,
    original: dict[str, Any],
    confidence: float,
    resolved: Mapping[str | None, int],
    critical: bool,
    artifact_sha256: set[str],
) -> ReviewItem:
    sample = target.raw_sample if isinstance(target, Detection) else target.detection.raw_sample
    key = _item_key(map_game_id, round_id, kind, target.id)
    payload = sample.payload_json or {}
    evidence = []
    for field, role in (
        ("clip_sha256", "clip"),
        ("before_crop_sha256", "before"),
        ("after_crop_sha256", "after"),
        ("crop_sha256", "crop"),
    ):
        digest = payload.get(field)
        if isinstance(digest, str) and digest in artifact_sha256 and is_sha256(digest):
            evidence.append(
                {
                    "id": f"{role}:{digest}",
                    "label": role.replace("_", " ").title(),
                    "role": role,
                    "timestamp_ms": sample.timestamp_ms,
                    "clip_url" if role == "clip" else "frame_url": (
                        f"/api/workflow/evidence/{digest}"
                    ),
                }
            )
    if sample.artifact is not None and all(
        row.get("frame_url") != f"/api/workflow/evidence/{sample.artifact.sha256}"
        for row in evidence
    ):
        evidence.append(
            {
                "id": f"sample:{sample.artifact.sha256}",
                "label": "Source crop",
                "role": "crop",
                "timestamp_ms": sample.timestamp_ms,
                "frame_url": f"/api/workflow/evidence/{sample.artifact.sha256}",
            }
        )
    coverage = payload.get("coverage")
    message = f"Review {code.replace('_', ' ')} {kind.removeprefix('vision_')}"
    return ReviewItem(
        key,
        map_game_id,
        round_id,
        kind,
        code,
        message,
        sample.timestamp_ms,
        int(payload.get("end_ms", sample.timestamp_ms + 1)),
        critical,
        resolved.get(key),
        correction_kind,
        target.id,
        tuple(evidence),
        (
            {
                "id": f"{correction_kind}:{target.id}",
                "label": "Detected fact",
                "replacement": {"decision": "accept"},
                "original": original,
                "confidence": confidence,
                "coverage": coverage,
            },
        ),
        "Recomputes this Map Game from append-only Ground Truth.",
    )


def _matches_review_fact(
    item: ReviewItem,
    correction_kind: str,
    target_id: int,
    replacement: Mapping[str, Any],
) -> bool:
    if correction_kind in {"detection", "observation"}:
        return item.correction_kind == correction_kind and item.target_id == target_id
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
    models = {
        "state_intervals": StateInterval,
        "map_games": MapGame,
        "rounds": Round,
        "detections": Detection,
        "observations": Observation,
    }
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
    if target_type in {"detections", "observations"}:
        detection = target if target_type == "detections" else target.detection
        interval = detection.raw_sample.state_interval
        if interval.round_id is None or interval.round.map_game_id != game.id:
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
    *,
    session: Any,
    game: MapGame,
) -> None:
    if correction_kind in {"detection", "observation"}:
        decision = replacement.get("decision")
        if decision not in {"accept", "edit", "reject"}:
            raise ValueError("vision decision must be accept, edit, or reject")
        edit_fields = set(replacement) - {"decision"}
        if decision != "edit" and edit_fields:
            raise ValueError("accept and reject decisions cannot edit detector output")
        if decision == "edit" and not edit_fields:
            raise ValueError("edit decisions require a replacement fact")
        if "label" in replacement and (
            not isinstance(replacement["label"], str) or not replacement["label"].strip()
        ):
            raise ValueError("detection label must be non-empty text")
        if "kind" in replacement and (
            not isinstance(replacement["kind"], str) or not replacement["kind"].strip()
        ):
            raise ValueError("observation kind must be non-empty text")
        for field in ("output_json", "value_json"):
            if field in replacement and not isinstance(replacement[field], Mapping):
                raise ValueError(f"{field} must be an object")
    elif correction_kind == "interval":
        start = replacement.get("start_ms", effective.get("start_ms", target.start_ms))
        end = replacement.get("end_ms", effective.get("end_ms", target.end_ms))
        if not _is_non_negative_int(start) or not _is_non_negative_int(end) or end <= start:
            raise ValueError("corrected interval must have non-negative start_ms < end_ms")
        _validate_effective_intervals(session, target, replacement)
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
        if "number" in replacement:
            sibling_rounds = list(
                session.scalars(
                    select(Round).where(Round.map_game_id == game.id).order_by(Round.id)
                )
            )
            round_corrections = list(
                session.scalars(
                    select(GroundTruthCorrection)
                    .where(GroundTruthCorrection.map_game_id == game.id)
                    .order_by(GroundTruthCorrection.id)
                )
            )
            numbers = []
            for sibling in sibling_rounds:
                number = effective_replacement(
                    round_corrections, target_type="rounds", target_id=sibling.id
                ).get("number", sibling.number)
                numbers.append(replacement["number"] if sibling.id == target.id else number)
            if len(numbers) != len(set(numbers)):
                raise ValueError("corrected Round numbers must be unique within a Map Game")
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
    elif correction_kind == "round_observations":
        _validate_round_observations(
            session,
            game,
            target,
            replacement,
            effective,
        )
    elif correction_kind == "side" and replacement.get("side") not in {"attack", "defense"}:
        raise ValueError("side must be attack or defense")


def _validate_round_observations(
    session: Any,
    game: MapGame,
    target: Round,
    replacement: Mapping[str, Any],
    effective: Mapping[str, Any],
) -> None:
    values = replacement.get("observations")
    complete_killfeed = replacement.get("reviewed_scope_complete_round_killfeed")
    reviewed_labels_sha256 = replacement.get("reviewed_labels_sha256")
    if not isinstance(values, list) or (not values and complete_killfeed is not True):
        raise ValueError("round observations must be non-empty unless the reviewed killfeed is complete")
    if complete_killfeed is not None and (
        complete_killfeed is not True or not is_sha256(reviewed_labels_sha256)
    ):
        raise ValueError("complete reviewed killfeed requires its reviewed label hash")
    allowed = {
        "id",
        "timestamp_ms",
        "kind",
        "value",
        "evidence_ids",
        "player",
        "team_role",
        "location",
        "attributes",
    }
    setup_start_ms = effective.get("setup_start_ms", target.setup_start_ms)
    round_end_ms = effective.get(
        "end_ms", target.metadata_json.get("end_ms", target.resolution_ms)
    )
    intervals = _effective_interval_rows(session, game.series.segment_id)
    source_sha256 = game.series.segment.source.content_sha256
    evidence_ids = {
        evidence_id
        for value in values
        if isinstance(value, Mapping)
        for evidence_id in value.get("evidence_ids", [])
        if isinstance(evidence_id, str)
    }
    artifacts = set(
        session.scalars(select(Artifact.sha256).where(Artifact.sha256.in_(evidence_ids)))
    )
    source_artifacts = set(
        session.scalars(
            select(Source.content_sha256).where(Source.content_sha256.in_(evidence_ids))
        )
    )
    if artifacts != evidence_ids or source_artifacts:
        raise ValueError("round observation evidence must resolve to non-source artifacts")
    ids = []
    for value in values:
        if not isinstance(value, Mapping) or set(value) - allowed:
            raise ValueError("round observations contain unsupported fields")
        identifier = value.get("id")
        timestamp_ms = value.get("timestamp_ms")
        kind = value.get("kind")
        evidence = value.get("evidence_ids")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("round observations require an id")
        if not _is_non_negative_int(timestamp_ms):
            raise ValueError("round observation timestamps must be non-negative")
        if setup_start_ms is not None and timestamp_ms < setup_start_ms:
            raise ValueError("round observation precedes its owning Round")
        if isinstance(round_end_ms, int) and timestamp_ms >= round_end_ms:
            raise ValueError("round observation must precede its owning Round end")
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("round observations require a kind")
        if not isinstance(value.get("value"), str) or not value["value"].strip():
            raise ValueError("round observations require a value")
        if value.get("team_role") not in {"target_team", "opponent"}:
            raise ValueError("round observation team_role must be target_team or opponent")
        if not isinstance(evidence, list) or not evidence or any(
            not isinstance(row, str) or not row.strip() for row in evidence
        ):
            raise ValueError("round observations require evidence identifiers")
        if not isinstance(value.get("attributes", {}), Mapping):
            raise ValueError("round observation attributes must be an object")
        attributes = value.get("attributes", {})
        if attributes.get("source_sha256") != source_sha256:
            raise ValueError("round observation evidence does not match its Map Game source")
        if not _timestamp_is_live(timestamp_ms, target.id, intervals):
            raise ValueError("round observation is outside effective live Round evidence")
        spike_death = (
            kind == "spike_detonation_death"
            or attributes.get("cause") == "spike_detonation"
            or attributes.get("ordinary_kill") is False
        )
        if kind == "kill" and spike_death:
            raise ValueError("spike detonation deaths cannot be ordinary kills")
        if kind == "spike_detonation_death" and not (
            attributes.get("cause") == "spike_detonation"
            and attributes.get("ordinary_kill") is False
        ):
            raise ValueError("spike detonation deaths require an explicit non-kill cause")
        ids.append(identifier)
    if len(ids) != len(set(ids)):
        raise ValueError("round observation ids must be unique")


def _effective_interval_rows(
    session: Any,
    segment_id: int,
    corrections: list[GroundTruthCorrection] | None = None,
) -> list[dict[str, Any]]:
    intervals = list(
        session.scalars(
            select(StateInterval)
            .where(StateInterval.segment_id == segment_id)
            .order_by(StateInterval.start_ms, StateInterval.id)
        )
    )
    interval_ids = [row.id for row in intervals]
    if corrections is None:
        corrections = list(
            session.scalars(
                select(GroundTruthCorrection)
                .where(
                    GroundTruthCorrection.target_type == "state_intervals",
                    GroundTruthCorrection.target_id.in_(interval_ids),
                )
                .order_by(GroundTruthCorrection.id)
            )
        )
    rows = []
    for interval in intervals:
        value = {
            "id": interval.id,
            "round_id": interval.round_id,
            "start_ms": interval.start_ms,
            "end_ms": interval.end_ms,
            "broadcast_state": interval.broadcast_state,
        }
        value.update(
            effective_replacement(
                corrections, target_type="state_intervals", target_id=interval.id
            )
        )
        rows.append(value)
    return rows


def _validate_effective_intervals(
    session: Any, target: StateInterval, replacement: Mapping[str, Any]
) -> None:
    rows = _effective_interval_rows(session, target.segment_id)
    for row in rows:
        if row["id"] == target.id:
            row.update(replacement)
    previous_end = -1
    for row in sorted(rows, key=lambda value: (value["start_ms"], value["end_ms"], value["id"])):
        if row["start_ms"] < previous_end:
            raise ValueError("corrected broadcast intervals must not overlap")
        previous_end = row["end_ms"]


def _timestamp_is_live(
    timestamp_ms: int, round_id: int, intervals: list[dict[str, Any]]
) -> bool:
    live = any(
        row["round_id"] == round_id
        and row["broadcast_state"] == "live_observer_feed"
        and row["start_ms"] <= timestamp_ms < row["end_ms"]
        for row in intervals
    )
    replay = any(
        row["broadcast_state"] in {"replay", "replay_transition"}
        and row["start_ms"] <= timestamp_ms < row["end_ms"]
        for row in intervals
    )
    return live and not replay


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _original_value(target_type: str, target: Any) -> dict[str, Any]:
    if target_type == "detections":
        return {
            "label": target.label,
            "output_json": target.output_json,
            "detector_key": target.detector_key,
            "detector_confidence": target.detector_confidence,
        }
    if target_type == "observations":
        return {
            "kind": target.kind,
            "value_json": target.value_json,
            "source_timestamp_ms": target.source_timestamp_ms,
            "reviewed": target.reviewed,
        }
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
