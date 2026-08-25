from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

from sqlalchemy import select

from wayfinder.analysis import (
    AnalysisObservation,
    RoundContext,
    build_dossier,
    derive_round_tactics,
    derive_tactical_claims,
    rank_counterplay,
    tactical_observations,
)
from wayfinder.artifacts import ArtifactReference, ArtifactStore
from wayfinder.corrections import effective_replacement
from wayfinder.domain import GroundTruthCorrection, MapGame, Round, StageRun, StateInterval
from wayfinder.jobs import JobRunner
from wayfinder.store import WayfinderStore


def recompute_correction(
    *,
    store: WayfinderStore,
    artifacts: ArtifactStore,
    runner: JobRunner,
    correction: GroundTruthCorrection,
    veto_trends: tuple[Any, ...] = (),
) -> None:
    if correction.map_game_id is None:
        return
    game_id = correction.map_game_id
    with store.session() as session:
        affected = session.get(MapGame, game_id)
        if affected is None:
            raise ValueError(f"map game {game_id} does not exist")
        target_team = affected.series.target_team
        meta_window_id = str(affected.metadata_json.get("meta_window_id", ""))
        games = [
            row
            for row in session.scalars(select(MapGame).order_by(MapGame.id))
            if row.series.target_team.casefold() == target_team.casefold()
            and row.metadata_json.get("meta_window_id") == meta_window_id
        ]
        corrections = list(
            session.scalars(
                select(GroundTruthCorrection)
                .where(GroundTruthCorrection.map_game_id.in_([row.id for row in games]))
                .order_by(GroundTruthCorrection.id)
            )
        )
        corrections_by_game = {
            row.id: [value for value in corrections if value.map_game_id == row.id]
            for row in games
        }
        correction_watermark = max((row.id for row in corrections), default=0)
        round_models = {row.id: list(row.rounds) for row in games}
        intervals_by_game = {
            row.id: list(
                session.scalars(
                    select(StateInterval)
                    .join(Round, StateInterval.round_id == Round.id)
                    .where(Round.map_game_id == row.id)
                    .order_by(StateInterval.start_ms)
                )
            )
            for row in games
        }

    all_contexts: list[RoundContext] = []
    all_observations: list[AnalysisObservation] = []
    all_tactical = []
    affected_observations: list[AnalysisObservation] = []
    effective_rounds: list[dict[str, Any]] = []
    effective_intervals = {
        row.id: _effective_intervals(
            intervals_by_game[row.id], corrections_by_game[row.id]
        )
        for row in games
    }
    effective_games = {
        row.id: _effective_game(row, corrections_by_game[row.id]) for row in games
    }

    for game in games:
        stored_rounds = _source_stage_payload(
            store, artifacts, game.id, "tactical_claims"
        )
        if not isinstance(stored_rounds, list):
            stored_rounds = []
        db_by_number = {row.number: row for row in round_models[game.id]}
        for stored in stored_rounds:
            if not isinstance(stored, Mapping):
                continue
            original_number = int(stored["round_number"])
            model = db_by_number.get(original_number)
            if model is None:
                continue
            values = _effective_round(model, corrections_by_game[game.id])
            if game.id == game_id:
                effective_rounds.append(values)
            context = _context(
                stored,
                values,
                game=effective_games[game.id],
                target_team=target_team,
                meta_window_id=meta_window_id,
            )
            observations = tuple(
                _observation(row, context)
                for row in stored.get("observations", [])
                if isinstance(row, Mapping)
            )
            reviewed_round_rows, complete_round_killfeed = _reviewed_round_observations(
                corrections_by_game[game.id], model.id, context
            )
            if complete_round_killfeed:
                observations = tuple(
                    row for row in observations if not _is_combat_lane(row)
                )
            observations += reviewed_round_rows
            observations = tuple(
                row
                for row in observations
                if _observation_is_live(
                    row.timestamp_ms,
                    model.id,
                    effective_intervals[game.id],
                )
            )
            observations = _apply_vision_corrections(
                observations, corrections_by_game[game.id]
            )
            live_start = values.get("live_start_ms")
            end_ms = values.get("end_ms") or stored.get("end_ms") or values.get(
                "resolution_ms"
            )
            if (
                not isinstance(live_start, int)
                or not isinstance(end_ms, int)
                or end_ms <= live_start
            ):
                raise ValueError("accepted correction still lacks valid live Round boundaries")
            tactical_rows = tactical_observations(observations, end_ms=end_ms)
            reviewed_tactical_rows = tuple(
                row for row in tactical_rows if row.reviewed
            )
            tactical = derive_round_tactics(
                context,
                reviewed_tactical_rows,
                live_start_ms=live_start,
                end_ms=end_ms,
            )
            all_contexts.append(context)
            all_observations.extend(reviewed_tactical_rows)
            all_tactical.append(tactical)
            if game.id == game_id:
                affected_observations.extend(observations)

    claims = derive_tactical_claims(
        all_observations, all_contexts, meta_window_id=meta_window_id
    )
    recommendations = rank_counterplay(claims)
    previous, basis_run_id = _latest_dossier(
        store, artifacts, target_team, meta_window_id, game_id
    )
    dossier = build_dossier(
        target_team=target_team,
        meta_window_id=meta_window_id,
        rounds=all_tactical,
        claims=claims,
        recommendations=recommendations,
        official_maps=tuple(
            dict.fromkeys(str(effective_games[row.id]["official_map"]) for row in games)
        ),
        veto_forecast=previous.get("veto_forecast"),
        veto_trends=veto_trends,
    ).to_dict()
    dossier["effective_ground_truth"] = {
        str(row.id): {
            "map_game": effective_games[row.id],
            "rounds": [
                _effective_round(round_, corrections_by_game[row.id])
                for round_ in round_models[row.id]
            ],
            "state_intervals": effective_intervals[row.id],
        }
        for row in games
        if corrections_by_game[row.id]
    }
    payloads = {
        "canonical_game_state": {
            "map_game_id": game_id,
            "rounds": effective_rounds,
            "state_intervals": effective_intervals[game_id],
        },
        "deep_observations": [row.to_dict() for row in affected_observations],
        "vision_observations": [row.to_dict() for row in affected_observations],
        "tactical_claims": [
            row.to_dict() for row in all_tactical if row.context.map_game_id == str(game_id)
        ],
        "dossier": dossier,
    }
    references = {
        key: artifacts.put_bytes(
            json.dumps(value, sort_keys=True).encode(),
            "application/vnd.wayfinder.dossier+json" if key == "dossier" else "application/json",
        )
        for key, value in payloads.items()
    }
    for stage_key in correction.stale_stage_keys:
        reference = references[stage_key]
        runner.run_stage(
            job_key=f"map-game:{game_id}",
            stage_key=stage_key,
            idempotency_key=(
                f"map-game:{game_id}:{stage_key}:correction:{correction.id}:basis:{basis_run_id}"
            ),
            map_game_id=game_id,
            input_json={"correction_id": correction.id},
            operation=lambda value=reference: _guarded_reference(
                store, [row.id for row in games], correction_watermark, value
            ),
        )
    dossier_reference = references["dossier"]
    runner.run_stage(
        job_key=f"recompute:{game_id}",
        stage_key="dossier",
        idempotency_key=f"recompute:{game_id}:dossier:{correction.id}:basis:{basis_run_id}",
        input_json={
            "target_team": target_team,
            "meta_window_id": meta_window_id,
            "map_game_ids": [row.id for row in games],
            "correction_id": correction.id,
        },
        map_game_id=game_id,
        operation=lambda: _guarded_reference(
            store, [row.id for row in games], correction_watermark, dossier_reference
        ),
    )


def _effective_game(game: MapGame, corrections: Any) -> dict[str, Any]:
    value = {
        "id": game.id,
        "official_map": game.official_map,
        "target_team": game.series.target_team,
        "opponent": game.series.opponent,
        **game.metadata_json,
    }
    value.update(
        effective_replacement(corrections, target_type="map_games", target_id=game.id)
    )
    return value


def _effective_round(round_: Round, corrections: Any) -> dict[str, Any]:
    value = {
        **round_.metadata_json,
        "id": round_.id,
        "original_number": round_.number,
        "number": round_.number,
        "setup_start_ms": round_.setup_start_ms,
        "live_start_ms": round_.live_start_ms,
        "resolution_ms": round_.resolution_ms,
        "winner": round_.winner,
    }
    value.update(
        effective_replacement(corrections, target_type="rounds", target_id=round_.id)
    )
    return value


def _effective_intervals(
    intervals: list[StateInterval], corrections: Any
) -> list[dict[str, Any]]:
    rows = []
    for interval in intervals:
        value = {
            "id": interval.id,
            "round_id": interval.round_id,
            "start_ms": interval.start_ms,
            "end_ms": interval.end_ms,
            "broadcast_state": interval.broadcast_state,
            "game_state": interval.game_state,
            "round_stage": interval.round_stage,
        }
        value.update(
            effective_replacement(
                corrections, target_type="state_intervals", target_id=interval.id
            )
        )
        rows.append(value)
    return rows


def _context(
    stored: Mapping[str, Any],
    round_: Mapping[str, Any],
    *,
    game: Mapping[str, Any],
    target_team: str,
    meta_window_id: str,
) -> RoundContext:
    winner = round_.get("winner")
    return RoundContext(
        meta_window_id=meta_window_id,
        map_game_id=str(game["id"]),
        round_number=int(round_["number"]),
        observed_at_ms=int(round_.get("resolution_ms") or stored.get("end_ms") or 0),
        official_map=str(game["official_map"]),
        target_team=str(game.get("target_team", target_team)),
        opponent=str(game.get("opponent", stored.get("opponent", "Unknown"))),
        side=str(round_.get("side") or stored.get("side") or "unknown"),
        composition=tuple(stored.get("composition", [])),
        roster_revision=str(stored.get("roster_revision", "unknown")),
        won=(str(winner).casefold() == target_team.casefold() if winner else None),
        evidence_ids=tuple(
            dict.fromkeys(
                evidence
                for row in stored.get("observations", [])
                if isinstance(row, Mapping)
                for evidence in row.get("evidence_ids", [])
            )
        ),
    )


def _observation(value: Mapping[str, Any], context: RoundContext) -> AnalysisObservation:
    return AnalysisObservation(
        id=str(value["id"]),
        local_id=value.get("local_id"),
        context=context,
        timestamp_ms=int(value["timestamp_ms"]),
        kind=str(value["kind"]),
        value=str(value["value"]),
        evidence_ids=tuple(value["evidence_ids"]),
        location=value.get("location"),
        player=value.get("player"),
        team_role=str(value.get("team_role", "target_team")),
        attributes=dict(value.get("attributes", {})),
        reviewed=bool(value.get("reviewed")),
    )


def _reviewed_round_observations(
    corrections: list[GroundTruthCorrection], round_id: int, context: RoundContext
) -> tuple[tuple[AnalysisObservation, ...], bool]:
    replacement = effective_replacement(
        corrections, target_type="rounds", target_id=round_id
    )
    values = replacement.get("observations", ())
    return (
        tuple(
            AnalysisObservation(
                id=str(value["id"]),
                context=context,
                timestamp_ms=int(value["timestamp_ms"]),
                kind=str(value["kind"]),
                value=str(value["value"]),
                evidence_ids=tuple(value["evidence_ids"]),
                location=value.get("location"),
                player=value.get("player"),
                team_role=str(value["team_role"]),
                attributes=dict(value.get("attributes", {})),
                reviewed=True,
            )
            for value in values
            if isinstance(value, Mapping)
        ),
        replacement.get("reviewed_scope_complete_round_killfeed") is True,
    )


def _is_combat_lane(observation: AnalysisObservation) -> bool:
    attributes = dict(observation.attributes)
    vision = attributes.get("vision_value")
    vision = vision if isinstance(vision, Mapping) else {}
    return (
        observation.kind in {"kill", "spike_detonation_death"}
        or (
            observation.kind == "combat"
            and attributes.get("vision_kind") == "kill"
        )
        or attributes.get("cause", vision.get("cause")) == "spike_detonation"
    )


def _apply_vision_corrections(
    observations: tuple[AnalysisObservation, ...], corrections: list[GroundTruthCorrection]
) -> tuple[AnalysisObservation, ...]:
    rows = []
    for observation in observations:
        attributes = dict(observation.attributes)
        observation_id = attributes.get("stored_observation_id")
        detection_ids = attributes.get("supporting_detection_row_ids", [])
        observation_edit = (
            effective_replacement(
                corrections, target_type="observations", target_id=observation_id
            )
            if isinstance(observation_id, int)
            else {}
        )
        detection_edits = [
            effective_replacement(corrections, target_type="detections", target_id=value)
            for value in detection_ids
            if isinstance(value, int)
        ]
        if observation_edit.get("decision") == "reject" or any(
            value.get("decision") == "reject" for value in detection_edits
        ):
            continue
        changes: dict[str, Any] = {
            "reviewed": observation_edit.get("decision") in {"accept", "edit"}
            or observation.reviewed
        }
        for edit in (*detection_edits, observation_edit):
            payload = edit.get("value_json", edit.get("output_json"))
            if edit.get("decision") != "edit" or not isinstance(payload, Mapping):
                continue
            raw_value = payload.get("value", payload)
            changes["value"] = json.dumps(raw_value, sort_keys=True)
            kind = edit.get(
                "kind",
                edit.get("label", payload.get("kind", payload.get("label"))),
            )
            changes["kind"] = {
                "kill": "combat",
                "trade": "combat",
                "ability_use": "utility",
            }.get(kind, kind or observation.kind)
            attributes["corrected_vision_fact"] = dict(edit)
        rows.append(replace(observation, attributes=attributes, **changes))
    return tuple(rows)


def _guarded_reference(
    store: WayfinderStore,
    map_game_ids: list[int],
    expected_correction_id: int,
    reference: ArtifactReference,
) -> ArtifactReference:
    with store.session() as session:
        current = session.scalar(
            select(GroundTruthCorrection.id)
            .where(GroundTruthCorrection.map_game_id.in_(map_game_ids))
            .order_by(GroundTruthCorrection.id.desc())
            .limit(1)
        )
    if (current or 0) != expected_correction_id:
        raise RuntimeError("correction changed while recomputation was running")
    return reference


def _observation_is_live(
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


def _source_stage_payload(
    store: WayfinderStore, artifacts: ArtifactStore, map_game_id: int, stage_key: str
) -> Any:
    with store.session() as session:
        runs = list(
            session.scalars(
                select(StageRun)
                .where(
                    StageRun.map_game_id == map_game_id,
                    StageRun.stage_key == stage_key,
                    StageRun.status == "completed",
                )
                .order_by(StageRun.id.desc())
            )
        )
    run = next(
        (row for row in runs if "correction_id" not in (row.input_json or {})),
        None,
    )
    return _artifact_json(store, artifacts, run.output_artifact_id) if run else None


def _latest_dossier(
    store: WayfinderStore,
    artifacts: ArtifactStore,
    target_team: str,
    meta_window_id: str,
    map_game_id: int,
) -> tuple[dict[str, Any], int]:
    with store.session() as session:
        runs = list(
            session.scalars(
                select(StageRun)
                .where(StageRun.stage_key == "dossier", StageRun.status == "completed")
                .order_by(StageRun.id.desc())
            )
        )
    for run in runs:
        values = run.input_json or {}
        if (
            str(values.get("target_team", "")).casefold() == target_team.casefold()
            and values.get("meta_window_id") == meta_window_id
            and map_game_id in {int(value) for value in values.get("map_game_ids", [])}
        ):
            payload = _artifact_json(store, artifacts, run.output_artifact_id)
            if isinstance(payload, dict):
                return payload, run.id
    raise ValueError("affected Map Game has no recomputable dossier artifact")


def _artifact_json(
    store: WayfinderStore, artifacts: ArtifactStore, artifact_id: int | None
) -> Any:
    artifact = store.artifact(artifact_id) if artifact_id is not None else None
    if artifact is None:
        return None
    path = artifacts.resolve(
        ArtifactReference(
            artifact.sha256,
            artifact.relative_path,
            artifact.size_bytes,
            artifact.media_type,
        )
    )
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
