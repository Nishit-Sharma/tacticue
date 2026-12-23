from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence, Tuple

from .aggregate import Claim
from .counterplay import Recommendation
from .tactics import TacticalRound, _outcome_claims


STRENGTHS_NOT_CHECKED = "Strengths and weaknesses: not checked yet. There are no finished round reviews to compare."


@dataclass(frozen=True)
class Dossier:
    target_team: str
    meta_window_id: str
    emergency_brief: dict[str, object]
    map_playbooks: Tuple[dict[str, object], ...]
    pattern_library: dict[str, object]
    round_explorer: dict[str, object]
    veto_forecast: Optional[dict[str, object]]
    veto_trends: Tuple[dict[str, object], ...]
    unknowns: Tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "target_team": self.target_team,
            "meta_window_id": self.meta_window_id,
            "emergency_brief": self.emergency_brief,
            "map_playbooks": list(self.map_playbooks),
            "pattern_library": self.pattern_library,
            "round_explorer": self.round_explorer,
            "veto_forecast": self.veto_forecast,
            "veto_trends": list(self.veto_trends),
            "unknowns": list(self.unknowns),
        }


def build_dossier(
    *,
    target_team: str,
    meta_window_id: str,
    rounds: Iterable[TacticalRound],
    claims: Iterable[Claim],
    recommendations: Iterable[Recommendation],
    official_maps: Iterable[str] = (),
    veto_forecast: Optional[Any] = None,
    veto_trends: Iterable[Any] = (),
) -> Dossier:
    """Build four evidence-first payloads; absent evidence stays explicitly unknown."""

    if not target_team or not meta_window_id:
        raise ValueError("dossier needs a Target Team and one exact Meta Window")
    round_rows = tuple(
        sorted(rounds, key=lambda row: (row.context.observed_at_ms, row.context.ref))
    )
    claim_rows = tuple(sorted(claims, key=lambda row: (-row.confidence, row.id)))
    recommendation_rows = tuple(
        sorted(recommendations, key=lambda row: (-row.rank_score, row.id))
    )
    if any(
        row.context.meta_window_id != meta_window_id
        or row.context.target_team != target_team
        for row in round_rows
    ):
        raise ValueError("dossier Rounds cannot mix Target Teams or Meta Windows")
    if any(row.meta_window_id != meta_window_id for row in claim_rows):
        raise ValueError("dossier claims cannot mix Meta Windows")
    if any(row.meta_window_id != meta_window_id for row in recommendation_rows):
        raise ValueError("dossier Recommendations cannot mix Meta Windows")
    claim_ids = {row.id for row in claim_rows}
    if any(row.inference_id not in claim_ids for row in recommendation_rows):
        raise ValueError("dossier Recommendations must link to a supplied Inference")
    # Tactical inputs do not yet establish which rounds were fully reviewed for each kind.
    outcomes = {row.id: row for row in _outcome_claims(tuple(row.context for row in round_rows), meta_window_id)}
    claim_rows = tuple(row for row in claim_rows if row.claim_type in {"strength", "weakness"} and outcomes.get(row.id) == row)
    recommendation_rows = ()

    maps = tuple(
        dict.fromkeys(
            [name for name in official_maps if name]
            + [row.context.official_map for row in round_rows]
        )
    )
    playbooks = tuple(
        _map_playbook(
            official_map,
            round_rows,
            claim_rows,
            recommendation_rows,
        )
        for official_map in maps
    )
    trend_rows = tuple(_profile_payload(row) for row in veto_trends)
    emergency = _emergency_brief(claim_rows, recommendation_rows, veto_forecast, checked=bool(round_rows))
    pattern_claims = tuple(
        row for row in claim_rows if row.claim_type in {"tell", "tendency"}
    )
    pattern_unknowns = []
    if not pattern_claims:
        pattern_unknowns.append("Tactical patterns unavailable until per-kind Round coverage is reviewed")
    pattern_library = {
        "claims": [row.to_dict() for row in pattern_claims],
        "unknowns": pattern_unknowns,
    }
    round_explorer_unknowns = []
    if not round_rows:
        round_explorer_unknowns.append("no reviewed Rounds available")
    missing_outcomes = sum(row.context.won is None or not row.context.evidence_ids for row in round_rows)
    if missing_outcomes:
        round_explorer_unknowns.append(f"outcome unavailable for {missing_outcomes} Rounds")
    round_explorer = {
        "rounds": [row.to_dict() for row in round_rows],
        "unknowns": round_explorer_unknowns,
    }
    unknowns = []
    unknowns.append("Tactical tendencies and counterplay are unavailable until per-kind Round coverage is reviewed")
    if not maps:
        unknowns.append("no Official Map evidence in this Meta Window")
    if veto_forecast is None:
        unknowns.append("Veto Forecast unavailable")
    return Dossier(
        target_team,
        meta_window_id,
        emergency,
        playbooks,
        pattern_library,
        round_explorer,
        _veto_payload(veto_forecast),
        trend_rows,
        tuple(unknowns),
    )


def _emergency_brief(
    claims: Sequence[Claim],
    recommendations: Sequence[Recommendation],
    veto_forecast: Optional[Any],
    *,
    checked: bool,
) -> dict[str, object]:
    strengths = [row for row in claims if row.claim_type == "strength"]
    weaknesses = [row for row in claims if row.claim_type == "weakness"]
    tells = [row for row in claims if row.claim_type == "tell"]
    # Without a reviewed Round nothing was looked for, so "no evidence-backed strengths" would sound like a finding.
    unknowns = [] if checked else [STRENGTHS_NOT_CHECKED]
    for label, rows in (
        ("strengths", strengths),
        ("weaknesses", weaknesses),
    ):
        if checked and not rows:
            unknowns.append(f"no evidence-backed {label}")
    unknowns.append("Tactical tells and counterplay unavailable until per-kind Round coverage is reviewed")
    if veto_forecast is None:
        unknowns.append("Veto Forecast unavailable")
    return {
        "strengths": [row.to_dict() for row in strengths[:5]],
        "weaknesses": [row.to_dict() for row in weaknesses[:5]],
        "tells": [row.to_dict() for row in tells[:5]],
        "ranked_counterplay": [row.to_dict() for row in recommendations[:5]],
        "veto_forecast": _veto_payload(veto_forecast),
        "unknowns": unknowns,
    }


def _map_playbook(
    official_map: str,
    rounds: Sequence[TacticalRound],
    claims: Sequence[Claim],
    recommendations: Sequence[Recommendation],
) -> dict[str, object]:
    map_rounds = [row for row in rounds if row.context.official_map == official_map]
    map_claims = [
        row
        for row in claims
        if row.scope.official_map == official_map
    ]
    claim_ids = {row.id for row in map_claims}
    map_recommendations = [
        row for row in recommendations if row.inference_id in claim_ids
    ]
    reviewed_ids = {
        observation.id
        for round_ in map_rounds
        for observation in round_.observations
        if observation.reviewed
    }
    unknowns = []
    if not map_rounds:
        unknowns.append("no Map Games available for this Official Map")
    unknowns.append("Tactical tendencies and counterplay unavailable until per-kind Round coverage is reviewed")
    return {
        "official_map": official_map,
        "map_games": sorted({row.context.map_game_id for row in map_rounds}),
        "round_count": len(map_rounds),
        "setups": _map_observations(map_rounds, {"setup", "setup_position"}),
        "mid_round_pivots": [
            {
                "map_game_id": round_.context.map_game_id,
                "round_number": round_.context.round_number,
                **pivot.to_dict(),
            }
            for round_ in map_rounds
            for pivot in round_.pivots
            if pivot.observation_id in reviewed_ids
        ],
        "utility_usage": _map_observations(map_rounds, {"ability_use", "utility"}),
        "site_pressure": _map_observations(
            map_rounds, {"pressure", "pressure_commitment"}
        ),
        "reactions": [
            {
                "map_game_id": round_.context.map_game_id,
                "round_number": round_.context.round_number,
                **reaction.to_dict(),
            }
            for round_ in map_rounds
            for reaction in round_.reactions
            if reaction.opponent_observation_id in reviewed_ids
            and reaction.target_observation_id in reviewed_ids
        ],
        "combat_summary": _combat_summary(map_rounds),
        "claims": [row.to_dict() for row in map_claims],
        "ranked_counterplay": [row.to_dict() for row in map_recommendations],
        "unknowns": unknowns,
    }


def _map_observations(
    rounds: Sequence[TacticalRound], kinds: set[str]
) -> list[dict[str, object]]:
    return [
        observation.to_dict()
        for round_ in rounds
        for observation in round_.observations
        if observation.reviewed
        and observation.kind in kinds
        and observation.team_role == "target_team"
    ]


def _combat_summary(rounds: Sequence[TacticalRound]) -> dict[str, object]:
    kills = []
    spike_deaths = []
    players: dict[str, dict[str, int]] = {}
    teams = {
        "target_team": {"ordinary_kills": 0, "ordinary_deaths": 0, "spike_detonation_deaths": 0},
        "opponent": {"ordinary_kills": 0, "ordinary_deaths": 0, "spike_detonation_deaths": 0},
    }
    for round_ in rounds:
        for observation in round_.observations:
            if not observation.reviewed:
                continue
            attributes = dict(observation.attributes)
            vision = attributes.get("vision_value")
            vision = vision if isinstance(vision, dict) else {}
            cause = attributes.get("cause", vision.get("cause"))
            ordinary = attributes.get("ordinary_kill", vision.get("ordinary_kill"))
            if observation.kind == "spike_detonation_death" or (
                cause == "spike_detonation" and ordinary is False
            ):
                spike_deaths.append(observation.to_dict())
                teams[observation.team_role]["spike_detonation_deaths"] += 1
                continue
            killer = attributes.get("killer", vision.get("killer"))
            victim = attributes.get("victim", vision.get("victim"))
            is_kill = observation.kind == "kill" or (
                observation.kind == "combat"
                and attributes.get("vision_kind") == "kill"
            )
            if not is_kill or not isinstance(killer, str) or not isinstance(victim, str):
                continue
            kills.append(observation.to_dict())
            players.setdefault(killer, {"kills": 0, "deaths": 0})["kills"] += 1
            players.setdefault(victim, {"kills": 0, "deaths": 0})["deaths"] += 1
            killer_role = attributes.get("killer_role", observation.team_role)
            victim_role = attributes.get(
                "victim_role", "opponent" if killer_role == "target_team" else "target_team"
            )
            if killer_role in teams:
                teams[killer_role]["ordinary_kills"] += 1
            if victim_role in teams:
                teams[victim_role]["ordinary_deaths"] += 1
    return {
        "ordinary_kill_count": len(kills),
        "spike_detonation_death_count": len(spike_deaths),
        "scope": {
            "reviewed_round_count": len(
                {
                    (row.context.map_game_id, row.context.round_number)
                    for round_ in rounds
                    for row in round_.observations
                    if row.reviewed and row.kind in {"kill", "combat", "spike_detonation_death"}
                }
            ),
            "complete_map_game": False,
        },
        "teams": [
            {"team_role": role, **counts} for role, counts in teams.items()
        ],
        "players": [
            {"player": player, **counts}
            for player, counts in sorted(players.items())
        ],
        "ordinary_kills": kills,
        "spike_detonation_deaths": spike_deaths,
    }


def _veto_payload(value: Optional[Any]) -> Optional[dict[str, object]]:
    if value is None:
        return None
    payload = value.to_dict() if hasattr(value, "to_dict") else value
    if not isinstance(payload, dict):
        raise TypeError("Veto Forecast must provide a dictionary payload")
    return payload


def _profile_payload(value: Any) -> dict[str, object]:
    payload = value.to_dict() if hasattr(value, "to_dict") else value
    if not isinstance(payload, dict):
        raise TypeError("Veto trends must provide dictionary payloads")
    return payload
