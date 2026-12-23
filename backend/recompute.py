from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from sqlalchemy import or_, select

from wayfinder.analysis import (
    AnalysisObservation,
    RoundContext,
    build_dossier,
    derive_round_tactics,
    derive_tactical_claims,
    rank_counterplay,
    tactical_observations,
)
from wayfinder.analysis.aggregate import round_won
from wayfinder.analysis.tactics import TacticalRound
from wayfinder.artifacts import ArtifactReference, ArtifactStore
from wayfinder.corrections import effective_replacement
from wayfinder.domain import GroundTruthCorrection, MapGame, Round, StageRun, StateInterval
from wayfinder.jobs import JobRunner
from wayfinder.review import (
    ReviewService,
    published_maps,
    report_scope_games,
    tactical_baseline,
    tactical_baseline_runs,
)
from wayfinder.store import WayfinderStore

logger = logging.getLogger(__name__)


def recompute_correction(
    *,
    store: WayfinderStore,
    artifacts: ArtifactStore,
    runner: JobRunner,
    correction: GroundTruthCorrection,
    veto_trends: tuple[Any, ...] = (),
    baselines: Mapping[int, Mapping[str, int]] | None = None,
) -> None:
    """Rebuild the report from corrected state. baselines names the stages of a rerun not yet published."""
    if correction.map_game_id is None:
        return
    with store.session() as session:
        affected = session.get(MapGame, correction.map_game_id)
        if affected is None:
            raise ValueError(f"map game {correction.map_game_id} does not exist")
        target_team = affected.series.target_team
        meta_window_id = str(affected.metadata_json.get("meta_window_id", ""))
    with store.report_lock(target_team, meta_window_id):
        _recompute_locked(store, artifacts, runner, correction, veto_trends, baselines or {},
                          target_team, meta_window_id)


def list_map_games(dossier: Mapping[str, Any], official_maps: Mapping[int, str]) -> None:
    """Name every Map Game in its map's playbook, also one without a reviewed Round, which has no other place there."""
    for playbook in dossier["map_playbooks"]:
        game_ids = [str(game_id) for game_id, name in official_maps.items() if name == playbook["official_map"]]
        playbook["map_games"] = list(dict.fromkeys([*playbook["map_games"], *game_ids]))
        if game_ids:
            playbook["unknowns"] = [
                row for row in playbook["unknowns"] if row != "no Map Games available for this Official Map"
            ]


def _recompute_locked(
    store: WayfinderStore,
    artifacts: ArtifactStore,
    runner: JobRunner,
    correction: GroundTruthCorrection,
    veto_trends: tuple[Any, ...],
    baselines: Mapping[int, Mapping[str, int]],
    target_team: str,
    meta_window_id: str,
) -> None:
    game_id = correction.map_game_id
    with store.session() as session:
        scope = report_scope_games(session, target_team, meta_window_id)
        # Unfinished analysis has nothing to report yet; its own batch rebuilds this report.
        reportable = {*published_maps(session, scope), *baselines}
        if game_id not in reportable:
            raise ValueError("source publication is incomplete; its corrected report cannot be rebuilt")
        games = [row for row in scope if row.id in reportable]
        identities = [(row.series.segment.source_id, row.series.external_id, row.ordinal) for row in games]
        if len(identities) != len(set(identities)):
            raise ValueError("multiple Map Game versions for one source require correction-aware reconciliation")
        corrections = store.report_corrections(row.id for row in games)
        corrections_by_game = {
            row.id: [value for value in corrections if value.map_game_id == row.id]
            for row in games
        }
        correction_watermark = max((row.id for row in corrections), default=0)
        # A map left out below still counts here, or its own correction would look like one made meanwhile.
        watched = [row.id for row in games]
        saved = {row.id: reviewed_rows(session, row) for row in games}
        round_models = {game_id: rounds for game_id, (rounds, _intervals) in saved.items()}
        intervals_by_game = {game_id: intervals for game_id, (_rounds, intervals) in saved.items()}

    parts: dict[int, list[EffectiveRound]] = {}
    for game in games:
        try:
            ReviewService(store, artifacts).validate_round_evidence([game.id])
            parts[game.id] = effective_rounds_of(
                store, artifacts, game, round_models[game.id], intervals_by_game[game.id], corrections_by_game[game.id],
                target_team=target_team, meta_window_id=meta_window_id,
                unpublished=baselines.get(game.id, {}).get("tactical"))
        except ValueError as error:
            if game.id == game_id:
                raise
            # What is wrong with another map does not stop the work after this correction. A report says why it lacks that map.
            logger.warning("Map Game %s is not in the saved report of a correction of %s: %s", game.id, game_id, error)
    games = [row for row in games if row.id in parts]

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
        part = parts[game.id]
        all_contexts.extend(row.context for row in part)
        all_observations.extend(seen for row in part for seen in row.reviewed)
        all_tactical.extend(row.tactical for row in part)
        if game.id == game_id:
            effective_rounds.extend(row.values for row in part)
            affected_observations.extend(seen for row in part for seen in row.observations)

    # In the order in which build_dossier holds the claims against the Rounds.
    all_contexts.sort(key=lambda row: (row.observed_at_ms, row.ref))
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
    list_map_games(dossier, {row.id: effective_games[row.id]["official_map"] for row in games})
    dossier["effective_ground_truth"] = {
        str(row.id): ground_truth(row, *saved[row.id], corrections_by_game[row.id])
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
    # The combined report below is this Map Game's dossier stage, so it is not ready before that is written.
    required_stages = {key for row in corrections_by_game[game_id] for key in row.stale_stage_keys} - {"dossier"}
    for stage_key in sorted(required_stages):
        reference = references[stage_key]
        runner.run_stage(
            job_key=f"map-game:{game_id}",
            stage_key=stage_key,
            idempotency_key=(
                f"map-game:{game_id}:{stage_key}:correction:{correction.id}:basis:{basis_run_id}"
            ),
            map_game_id=game_id,
            input_json={"correction_id": correction.id},
            recover_abandoned=True,
            operation=lambda value=reference: _guarded_reference(
                store, watched, correction_watermark, value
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
        recover_abandoned=True,
        operation=lambda: _guarded_reference(
            store, watched, correction_watermark, dossier_reference
        ),
    )


def reviewed_rows(session: Any, game: MapGame) -> tuple[list[Round], list[StateInterval]]:
    """The saved Rounds and live times of one Map Game that a person reviewed.

    Rounds the app read itself are unreviewed, so they have no baseline and stay out of the reviewed parts."""

    machine_read = {row.id for row in game.rounds if (row.metadata_json or {}).get("machine_read")}
    intervals = session.scalars(
        select(StateInterval)
        .outerjoin(Round, StateInterval.round_id == Round.id)
        .where(StateInterval.segment_id == game.series.segment_id,
               or_(StateInterval.round_id.is_(None), Round.map_game_id == game.id))
        .order_by(StateInterval.start_ms)
    )
    return ([row for row in game.rounds if row.id not in machine_read],
            [row for row in intervals if row.round_id not in machine_read])


def ground_truth(game: MapGame, rounds: list[Round], intervals: list[StateInterval],
                 corrections: list[GroundTruthCorrection]) -> dict[str, Any]:
    """One corrected Map Game as every saved correction leaves it."""

    return {
        "map_game": _effective_game(game, corrections),
        "rounds": [_effective_round(row, corrections) for row in rounds],
        "state_intervals": _effective_intervals(intervals, corrections),
    }


@dataclass(frozen=True)
class EffectiveRound:
    """One reviewed Round after every saved correction."""

    context: RoundContext
    values: dict[str, Any]
    end_ms: int
    observations: tuple[AnalysisObservation, ...]
    reviewed: tuple[AnalysisObservation, ...]
    tactical: TacticalRound


def effective_rounds_of(
    store: WayfinderStore, artifacts: ArtifactStore, game: MapGame, rounds: list[Round], intervals: list[StateInterval],
    corrections: list[GroundTruthCorrection], *, target_team: str, meta_window_id: str, unpublished: int | None = None,
) -> list[EffectiveRound]:
    """The reviewed Rounds of one Map Game. unpublished is the tactical stage of a rerun that is not published yet."""

    identity, live = _effective_game(game, corrections), _effective_intervals(intervals, corrections)
    found: list[EffectiveRound] = []
    stored_rounds = _source_stage_payload(
        store, artifacts, game.id, "tactical_claims",
        baseline_run_id=None if corrections else unpublished,
    )
    if not isinstance(stored_rounds, list):
        if rounds:
            raise ValueError("reviewed tactical baseline is missing or invalid")
        stored_rounds = []
    if not stored_rounds and rounds:
        raise ValueError("reviewed tactical baseline has no round records")
    db_by_number = {row.number: row for row in rounds}
    seen_numbers = set()
    for stored in stored_rounds:
        if not isinstance(stored, Mapping) or type(stored.get("round_number")) is not int:
            raise ValueError("reviewed tactical baseline has an invalid round record")
        original_number = stored["round_number"]
        model = db_by_number.get(original_number)
        if model is None or original_number in seen_numbers:
            raise ValueError("reviewed tactical baseline has unknown or duplicate rounds")
        seen_numbers.add(original_number)
        values = _effective_round(model, corrections)
        context = _context(
            stored,
            values,
            game=identity,
            target_team=target_team,
            meta_window_id=meta_window_id,
            outcome_changed=any(
                (c.target_type == "rounds" and c.target_id == model.id
                 and bool(set(c.replacement_json) & {"winner", "number", "setup_start_ms", "live_start_ms", "resolution_ms", "score_before", "score_after"}))
                or (c.target_type == "state_intervals" and any(i.id == c.target_id and i.round_id == model.id for i in intervals))
                or (c.target_type == "map_games" and bool(set(c.replacement_json) & {"target_team", "opponent"}))
                for c in corrections
            ),
        )
        observations = tuple(
            saved_observation(row, context)
            for row in stored.get("observations", [])
            if isinstance(row, Mapping)
        )
        reviewed_round_rows, complete_round_killfeed = _reviewed_round_observations(
            corrections, model.id, context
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
                live,
            )
        )
        observations = _apply_vision_corrections(
            observations, corrections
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
        found.append(EffectiveRound(context, values, end_ms, observations, reviewed_tactical_rows, tactical))
    corrected_round_ids = {c.target_id for c in corrections if c.target_type == "rounds"}
    corrected_interval_ids = {c.target_id for c in corrections if c.target_type == "state_intervals"}
    corrected_round_ids.update(row.round_id for row in intervals
                               if row.id in corrected_interval_ids and row.round_id is not None)
    if corrected_round_ids - {db_by_number[number].id for number in seen_numbers}:
        raise ValueError("reviewed tactical baseline is missing a corrected round")
    return found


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
    outcome_changed: bool = False,
) -> RoundContext:
    winner = round_.get("winner")
    opponent = str(game.get("opponent", stored.get("opponent", "Unknown")))
    won = round_won(winner, target_team, opponent)
    outcome = stored.get("outcome")
    evidence = ()
    if (not outcome_changed and isinstance(outcome, Mapping) and won is not None
            and outcome.get("value") == ("won" if won else "lost")
            and outcome.get("timestamp_ms") == (round_.get("resolution_ms") or stored.get("end_ms") or 0)
            and isinstance(outcome.get("evidence_ids"), list)):
        evidence = tuple(outcome["evidence_ids"])
    return RoundContext(
        meta_window_id=meta_window_id,
        map_game_id=str(game["id"]),
        round_number=int(round_["number"]),
        observed_at_ms=int(round_.get("resolution_ms") or stored.get("end_ms") or 0),
        official_map=str(game["official_map"]),
        target_team=target_team,
        opponent=opponent,
        side=str(round_.get("side") or stored.get("side") or "unknown"),
        composition=tuple(stored.get("composition", [])),
        roster_revision=str(stored.get("roster_revision", "unknown")),
        won=won,
        evidence_ids=evidence,
    )


def saved_observation(value: Mapping[str, Any], context: RoundContext) -> AnalysisObservation:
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
                id="reviewed-observation-v1:" + hashlib.sha256(
                    json.dumps([context.map_game_id, round_id, str(value["id"])], separators=(",", ":"), ensure_ascii=False).encode()
                ).hexdigest(),
                local_id=str(value["id"]),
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
        if attributes.get("vision_kind") == "trade":
            # The edit of a killfeed row describes that kill. A trade rests on two kills and stays a trade.
            detection_edits = []
        changes: dict[str, Any] = {
            "reviewed": observation_edit.get("decision") in {"accept", "edit"}
            or observation.reviewed
        }
        for edit in (*detection_edits, observation_edit):
            if edit.get("decision") != "edit":
                continue
            payload = edit.get("value_json", edit.get("output_json"))
            kind = edit.get(
                "kind",
                edit.get("label", payload.get("kind", payload.get("label")) if isinstance(payload, Mapping) else None),
            )
            if kind:
                if kind != attributes.get("vision_kind"):
                    for field in ("killer", "victim", "killer_role", "victim_role", "cause", "ordinary_kill"):
                        attributes.pop(field, None)
                    attributes["vision_value"] = {}
                    changes["player"] = None
                changes["kind"] = {"kill": "combat", "trade": "combat", "ability_use": "utility"}.get(kind, kind)
                attributes["vision_kind"] = kind
            if isinstance(payload, Mapping):
                raw_value = payload.get("value", payload)
                changes["value"] = json.dumps(raw_value, sort_keys=True)
                fields = ("killer", "victim", "killer_role", "victim_role", "cause", "ordinary_kill")
                for field in fields:
                    attributes.pop(field, None)
                attributes["vision_value"] = dict(raw_value) if isinstance(raw_value, Mapping) else {}
                # A trade names its player as the trader.
                player = (raw_value.get("killer") or raw_value.get("trader")) if isinstance(raw_value, Mapping) else None
                changes["player"] = player if isinstance(player, str) else None
            attributes["corrected_vision_fact"] = dict(edit)
        rows.append(replace(observation, attributes=attributes, **changes))
    return tuple(rows)


def _guarded_reference(
    store: WayfinderStore,
    map_game_ids: list[int],
    expected_correction_id: int,
    reference: ArtifactReference,
) -> ArtifactReference:
    if max((row.id for row in store.report_corrections(map_game_ids)), default=0) != expected_correction_id:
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
    store: WayfinderStore, artifacts: ArtifactStore, map_game_id: int, stage_key: str,
    *, baseline_run_id: int | None = None,
) -> Any:
    if stage_key != "tactical_claims":
        raise ValueError(f"{stage_key} has no recomputable baseline")
    with store.session() as session:
        if baseline_run_id is not None:
            run = session.get(StageRun, baseline_run_id)
        else:
            try:
                run = tactical_baseline(session, session.get(MapGame, map_game_id))
            except ValueError:
                if store.report_corrections([map_game_id]):
                    raise
                run = tactical_baseline_runs(session, session.get(MapGame, map_game_id))[-1]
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
        content = Path(path).read_bytes()
        if len(content) != artifact.size_bytes or hashlib.sha256(content).hexdigest() != artifact.sha256:
            return None
        return json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
