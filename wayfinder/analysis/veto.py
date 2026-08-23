from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from ..competitive import TeamMapProfile

MAP_ACTIONS = {"ban", "pick"}
ACTORS = {"team_a", "team_b", "automatic"}
SIDES = ("attack", "defense")


@dataclass(frozen=True)
class VetoRuleStep:
    action: str
    actor: str
    map_from_step: Optional[int] = None

    def __post_init__(self) -> None:
        if self.action not in MAP_ACTIONS | {"side_choice"}:
            raise ValueError(f"unsupported veto action: {self.action}")
        if self.actor not in ACTORS:
            raise ValueError(f"unsupported veto actor: {self.actor}")
        if self.actor == "automatic" and self.action != "pick":
            raise ValueError("only a final remaining-map pick can be automatic")
        if self.action == "side_choice":
            if self.actor == "automatic" or self.map_from_step is None:
                raise ValueError("side_choice needs a team actor and prior map step")
        elif self.map_from_step is not None:
            raise ValueError("map_from_step is only valid for side_choice")

    def to_dict(self) -> Dict[str, Any]:
        value: Dict[str, Any] = {"action": self.action, "actor": self.actor}
        if self.map_from_step is not None:
            value["map_from_step"] = self.map_from_step
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "VetoRuleStep":
        target = value.get("map_from_step")
        return cls(
            action=str(value["action"]),
            actor=str(value["actor"]),
            map_from_step=None if target is None else int(target),
        )


@dataclass(frozen=True)
class VetoRules:
    best_of: int
    map_pool: Tuple[str, ...]
    steps: Tuple[VetoRuleStep, ...]
    source: str
    exact: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.best_of, bool) or self.best_of not in {1, 3, 5}:
            raise ValueError("best_of must be BO1, BO3, or BO5")
        if (
            len(self.map_pool) < self.best_of
            or len(set(self.map_pool)) != len(self.map_pool)
            or any(not isinstance(item, str) or not item for item in self.map_pool)
        ):
            raise ValueError("map_pool must contain enough unique Official Maps")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("veto rules need a source")
        if not isinstance(self.exact, bool):
            raise ValueError("exact must be a boolean")
        pick_step_numbers = {
            number for number, step in enumerate(self.steps, 1) if step.action == "pick"
        }
        for number, step in enumerate(self.steps, 1):
            if step.map_from_step is not None and (
                step.map_from_step >= number
                or step.map_from_step not in pick_step_numbers
            ):
                raise ValueError("side_choice must reference an earlier pick")
        pick_count = sum(step.action == "pick" for step in self.steps)
        if pick_count != self.best_of:
            raise ValueError("veto rules must select exactly best_of maps")
        if sum(step.action in MAP_ACTIONS for step in self.steps) != len(self.map_pool):
            raise ValueError("veto rules must consume the complete Official Map pool")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "best_of": self.best_of,
            "map_pool": list(self.map_pool),
            "steps": [step.to_dict() for step in self.steps],
            "source": self.source,
            "exact": self.exact,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "VetoRules":
        return cls(
            best_of=value["best_of"],
            map_pool=tuple(value["map_pool"]),
            steps=tuple(VetoRuleStep.from_dict(item) for item in value["steps"]),
            source=value["source"],
            exact=value.get("exact", True),
        )


@dataclass(frozen=True)
class CandidateProbability:
    choice: str
    probability: float
    score: float
    reasons: Tuple[str, ...]
    inputs: Mapping[str, Any]
    warnings: Tuple[str, ...] = ()

    def to_dict(self, action: str) -> Dict[str, Any]:
        return {
            "map" if action in MAP_ACTIONS else "side": self.choice,
            "probability": self.probability,
            "score": self.score,
            "reasons": list(self.reasons),
            "inputs": dict(self.inputs),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ForecastStep:
    number: int
    action: str
    team: str
    map_name: str
    side: Optional[str]
    probability: float
    candidates: Tuple[CandidateProbability, ...]

    def to_dict(self) -> Dict[str, Any]:
        value: Dict[str, Any] = {
            "number": self.number,
            "action": self.action,
            "team": self.team,
            "map": self.map_name,
            "probability": self.probability,
            "candidates": [
                candidate.to_dict(self.action) for candidate in self.candidates
            ],
        }
        if self.side is not None:
            value["side"] = self.side
        return value


@dataclass(frozen=True)
class ForecastSequence:
    probability: float
    steps: Tuple[ForecastStep, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "probability": self.probability,
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass(frozen=True)
class VetoForecast:
    team_a: str
    team_b: str
    meta_window_id: str
    rules: VetoRules
    profiles: Tuple[TeamMapProfile, ...]
    sequences: Tuple[ForecastSequence, ...]
    rule_confidence: float
    warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "team_a": self.team_a,
            "team_b": self.team_b,
            "meta_window_id": self.meta_window_id,
            "best_of": self.rules.best_of,
            "rule_source": self.rules.source,
            "rule_confidence": self.rule_confidence,
            "warnings": list(self.warnings),
            "sequences": [sequence.to_dict() for sequence in self.sequences],
            "input": {
                "team_a": self.team_a,
                "team_b": self.team_b,
                "meta_window_id": self.meta_window_id,
                "rules": self.rules.to_dict(),
                "profiles": [profile.to_dict() for profile in self.profiles],
            },
        }


@dataclass(frozen=True)
class VetoEvaluation:
    top_choice_accuracy: float
    full_sequence_accuracy: float
    sequence_likelihood: float
    log_loss: float
    brier_score: float
    calibration_samples: Tuple[Mapping[str, Any], ...]
    steps: Tuple[Mapping[str, Any], ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "top_choice_accuracy": self.top_choice_accuracy,
            "full_sequence_accuracy": self.full_sequence_accuracy,
            "sequence_likelihood": self.sequence_likelihood,
            "log_loss": self.log_loss,
            "brier_score": self.brier_score,
            "calibration_samples": [dict(item) for item in self.calibration_samples],
            "steps": [dict(item) for item in self.steps],
        }


@dataclass(frozen=True)
class _State:
    remaining: Tuple[str, ...]
    maps_by_step: Mapping[int, str]


def forecast_veto(
    *,
    team_a: str,
    team_b: str,
    meta_window_id: str,
    profiles: Iterable[TeamMapProfile],
    rules: Optional[VetoRules] = None,
    best_of: Optional[int] = None,
    map_pool: Sequence[str] = (),
    max_sequences: int = 100,
) -> VetoForecast:
    if not team_a or not team_b or team_a == team_b:
        raise ValueError("veto forecast needs two distinct teams")
    if not meta_window_id:
        raise ValueError("veto forecast needs one exact Meta Window")
    if max_sequences < 1:
        raise ValueError("max_sequences must be positive")
    warnings = []
    if rules is None:
        if best_of is None:
            raise ValueError("best_of is required when exact rules are unavailable")
        rules = generic_rules(best_of, map_pool)
        warnings.append("exact veto rules unavailable; using generic format prior")
    elif best_of is not None or map_pool:
        raise ValueError(
            "best_of and map_pool come from exact rules when rules are supplied"
        )

    profile_rows = tuple(profiles)
    profile_index: Dict[Tuple[str, str], TeamMapProfile] = {}
    for profile in profile_rows:
        if profile.meta_window_id != meta_window_id:
            raise ValueError("team/map profiles cannot mix different Meta Windows")
        key = (profile.team, profile.official_map)
        if key in profile_index:
            raise ValueError(
                f"duplicate team/map profile: {profile.team}/{profile.official_map}"
            )
        profile_index[key] = profile
    for team in (team_a, team_b):
        for official_map in rules.map_pool:
            if (team, official_map) not in profile_index:
                warnings.append(
                    f"missing profile: {team}/{official_map}; using neutral prior"
                )

    paths: list[Tuple[float, _State, Tuple[ForecastStep, ...]]] = [
        (1.0, _State(rules.map_pool, {}), ())
    ]
    for number, rule_step in enumerate(rules.steps, 1):
        expanded = []
        for path_probability, state, path_steps in paths:
            candidates = _candidate_distribution(
                rule_step, state, team_a, team_b, meta_window_id, profile_index
            )
            for candidate in candidates:
                next_state, map_name, side = _apply_choice(
                    number, rule_step, candidate.choice, state
                )
                forecast_step = ForecastStep(
                    number=number,
                    action=rule_step.action,
                    team=_actor_name(rule_step.actor, team_a, team_b),
                    map_name=map_name,
                    side=side,
                    probability=candidate.probability,
                    candidates=candidates,
                )
                expanded.append(
                    (
                        path_probability * candidate.probability,
                        next_state,
                        path_steps + (forecast_step,),
                    )
                )
        paths = sorted(expanded, key=_path_sort_key)[:max_sequences]

    sequences = tuple(
        ForecastSequence(probability, steps) for probability, _, steps in paths
    )
    return VetoForecast(
        team_a=team_a,
        team_b=team_b,
        meta_window_id=meta_window_id,
        rules=rules,
        profiles=profile_rows,
        sequences=sequences,
        rule_confidence=1.0 if rules.exact else 0.55,
        warnings=tuple(warnings),
    )


def generic_rules(best_of: int, map_pool: Sequence[str]) -> VetoRules:
    pool = tuple(str(official_map) for official_map in map_pool)
    if best_of not in {1, 3, 5}:
        raise ValueError("best_of must be BO1, BO3, or BO5")
    if len(pool) < best_of:
        raise ValueError("map_pool does not contain enough maps")

    steps = []
    extra_maps = len(pool) - best_of
    initial_bans = extra_maps if best_of == 1 else min(2, extra_maps)
    for index in range(initial_bans):
        steps.append(VetoRuleStep("ban", _alternating_actor(index)))

    selected = 0
    while selected < best_of - 1:
        actor = _alternating_actor(selected)
        steps.append(VetoRuleStep("pick", actor))
        pick_step = len(steps)
        steps.append(VetoRuleStep("side_choice", _other_actor(actor), pick_step))
        selected += 1

    for index in range(extra_maps - initial_bans):
        steps.append(VetoRuleStep("ban", _alternating_actor(initial_bans + index)))
    steps.append(VetoRuleStep("pick", "automatic"))
    decider_step = len(steps)
    steps.append(VetoRuleStep("side_choice", "team_a", decider_step))
    return VetoRules(
        best_of=best_of,
        map_pool=pool,
        steps=tuple(steps),
        source="generic:wayfinder-v1",
        exact=False,
    )


def evaluate_forecast(
    forecast: VetoForecast,
    actual_steps: Sequence[Mapping[str, Any]],
    *,
    predicted_steps: Optional[Sequence[Mapping[str, Any]]] = None,
) -> VetoEvaluation:
    if len(actual_steps) != len(forecast.rules.steps):
        raise ValueError("actual veto length does not match the applicable rules")
    profile_index = {
        (profile.team, profile.official_map): profile for profile in forecast.profiles
    }
    state = _State(forecast.rules.map_pool, {})
    likelihood = 1.0
    correct = 0
    brier_total = 0.0
    calibration = []
    evaluated_steps = []
    canonical_actual = []

    for number, (rule_step, actual) in enumerate(
        zip(forecast.rules.steps, actual_steps), 1
    ):
        expected_team = _actor_name(rule_step.actor, forecast.team_a, forecast.team_b)
        if str(actual.get("action")) != rule_step.action:
            raise ValueError(f"actual veto step {number} has the wrong action")
        if str(actual.get("team", "automatic")) != expected_team:
            raise ValueError(f"actual veto step {number} has the wrong actor")
        candidates = _candidate_distribution(
            rule_step,
            state,
            forecast.team_a,
            forecast.team_b,
            forecast.meta_window_id,
            profile_index,
        )
        actual_choice = str(
            actual.get("side")
            if rule_step.action == "side_choice"
            else actual.get("map")
        )
        candidate = next(
            (item for item in candidates if item.choice == actual_choice), None
        )
        if candidate is None:
            raise ValueError(f"actual veto step {number} is not legal")
        next_state, map_name, side = _apply_choice(
            number, rule_step, actual_choice, state
        )
        if rule_step.action == "side_choice" and actual.get("map") != map_name:
            raise ValueError(f"actual veto step {number} references the wrong map")

        top = min(candidates, key=lambda item: (-item.probability, item.choice))
        is_top = candidate.choice == top.choice
        correct += int(is_top)
        likelihood *= candidate.probability
        brier = sum(
            (item.probability - float(item.choice == actual_choice)) ** 2
            for item in candidates
        )
        brier_total += brier
        for item in candidates:
            calibration.append(
                {
                    "probability": item.probability,
                    "outcome": int(item.choice == actual_choice),
                }
            )
        evaluated_steps.append(
            {
                "number": number,
                "action": rule_step.action,
                "team": expected_team,
                "map": map_name,
                "side": side,
                "actual_probability": candidate.probability,
                "top_choice_correct": is_top,
                "brier_score": brier,
            }
        )
        canonical_actual.append((rule_step.action, expected_team, map_name, side))
        state = next_state

    if predicted_steps is None:
        predicted = [
            (step.action, step.team, step.map_name, step.side)
            for step in forecast.sequences[0].steps
        ]
    else:
        predicted = [
            (step["action"], step["team"], step["map"], step.get("side"))
            for step in predicted_steps
        ]
    step_count = len(forecast.rules.steps)
    return VetoEvaluation(
        top_choice_accuracy=correct / step_count,
        full_sequence_accuracy=float(predicted == canonical_actual),
        sequence_likelihood=likelihood,
        log_loss=-math.log(max(likelihood, 1e-300)),
        brier_score=brier_total / step_count,
        calibration_samples=tuple(calibration),
        steps=tuple(evaluated_steps),
    )


def evaluate_serialized_forecast(
    payload: Mapping[str, Any], actual_steps: Sequence[Mapping[str, Any]]
) -> VetoEvaluation:
    inputs = payload["input"]
    forecast = forecast_veto(
        team_a=str(inputs["team_a"]),
        team_b=str(inputs["team_b"]),
        meta_window_id=str(inputs["meta_window_id"]),
        profiles=(TeamMapProfile.from_dict(item) for item in inputs["profiles"]),
        rules=VetoRules.from_dict(inputs["rules"]),
        max_sequences=1,
    )
    return evaluate_forecast(
        forecast,
        actual_steps,
        predicted_steps=payload["sequences"][0]["steps"],
    )


def summarize_veto_evaluations(
    evaluations: Iterable[Mapping[str, Any]],
) -> Dict[str, Any]:
    rows = list(evaluations)
    if not rows:
        return {
            "forecast_count": 0,
            "top_choice_accuracy": None,
            "full_sequence_accuracy": None,
            "mean_sequence_likelihood": None,
            "mean_brier_score": None,
            "calibration": [],
        }
    metrics = (
        "top_choice_accuracy",
        "full_sequence_accuracy",
        "sequence_likelihood",
        "brier_score",
    )
    summary: Dict[str, Any] = {"forecast_count": len(rows)}
    names = {
        "top_choice_accuracy": "top_choice_accuracy",
        "full_sequence_accuracy": "full_sequence_accuracy",
        "sequence_likelihood": "mean_sequence_likelihood",
        "brier_score": "mean_brier_score",
    }
    for metric in metrics:
        summary[names[metric]] = sum(float(row[metric]) for row in rows) / len(rows)

    buckets: list[list[Tuple[float, int]]] = [[] for _ in range(10)]
    for row in rows:
        for sample in row.get("calibration_samples", []):
            probability = float(sample["probability"])
            buckets[min(int(probability * 10), 9)].append(
                (probability, int(sample["outcome"]))
            )
    summary["calibration"] = [
        {
            "lower": index / 10,
            "upper": (index + 1) / 10,
            "count": len(bucket),
            "mean_probability": sum(item[0] for item in bucket) / len(bucket),
            "observed_frequency": sum(item[1] for item in bucket) / len(bucket),
        }
        for index, bucket in enumerate(buckets)
        if bucket
    ]
    return summary


def _candidate_distribution(
    step: VetoRuleStep,
    state: _State,
    team_a: str,
    team_b: str,
    meta_window_id: str,
    profiles: Mapping[Tuple[str, str], TeamMapProfile],
) -> Tuple[CandidateProbability, ...]:
    actor = _actor_name(step.actor, team_a, team_b)
    if step.action in MAP_ACTIONS:
        choices = state.remaining
        if step.actor == "automatic":
            if len(choices) != 1:
                raise ValueError("automatic pick is only legal with one map remaining")
            return (
                CandidateProbability(
                    choice=choices[0],
                    probability=1.0,
                    score=1.0,
                    reasons=("only legal Official Map remaining",),
                    inputs={"rule_actor": "automatic"},
                ),
            )
        opponent = team_b if actor == team_a else team_a
        scored = [
            _score_map_choice(
                step.action, official_map, actor, opponent, meta_window_id, profiles
            )
            for official_map in choices
        ]
    else:
        if step.map_from_step not in state.maps_by_step:
            raise ValueError("side-choice rule references an unresolved map")
        official_map = state.maps_by_step[step.map_from_step]
        opponent = team_b if actor == team_a else team_a
        scored = [
            _score_side_choice(
                side, official_map, actor, opponent, meta_window_id, profiles
            )
            for side in SIDES
        ]
    total = sum(item[1] for item in scored)
    return tuple(
        CandidateProbability(
            choice=choice,
            probability=score / total,
            score=score,
            reasons=reasons,
            inputs=inputs,
            warnings=warnings,
        )
        for choice, score, reasons, inputs, warnings in sorted(scored)
    )


def _score_map_choice(
    action: str,
    official_map: str,
    actor: str,
    opponent: str,
    meta_window_id: str,
    profiles: Mapping[Tuple[str, str], TeamMapProfile],
) -> Tuple[str, float, Tuple[str, ...], Mapping[str, Any], Tuple[str, ...]]:
    actor_profile = profiles.get(
        (actor, official_map), TeamMapProfile(actor, official_map, meta_window_id)
    )
    opponent_profile = profiles.get(
        (opponent, official_map), TeamMapProfile(opponent, official_map, meta_window_id)
    )
    if action == "ban":
        fields = (
            ("actor_avoidance", actor_profile, "avoidance"),
            ("actor_weakness", actor_profile, "weakness"),
            ("opponent_preference", opponent_profile, "preference"),
            ("opponent_strength", opponent_profile, "strength"),
        )
    else:
        fields = (
            ("actor_preference", actor_profile, "preference"),
            ("actor_strength", actor_profile, "strength"),
            ("opponent_avoidance", opponent_profile, "avoidance"),
            ("opponent_weakness", opponent_profile, "weakness"),
        )
    adjusted = {name: profile.adjusted(field) for name, profile, field in fields}
    warnings = tuple(
        f"missing {profile.team}/{official_map} {field}; neutral prior"
        for _, profile, field in fields
        if getattr(profile, field) is None
    )
    score = sum(adjusted.values()) / len(adjusted)
    reasons = tuple(f"{name}={value:.3f}" for name, value in sorted(adjusted.items()))
    return (
        official_map,
        score,
        reasons,
        {
            "actor": actor_profile.to_dict(),
            "opponent": opponent_profile.to_dict(),
            "adjusted_signals": adjusted,
        },
        warnings,
    )


def _score_side_choice(
    side: str,
    official_map: str,
    actor: str,
    opponent: str,
    meta_window_id: str,
    profiles: Mapping[Tuple[str, str], TeamMapProfile],
) -> Tuple[str, float, Tuple[str, ...], Mapping[str, Any], Tuple[str, ...]]:
    actor_profile = profiles.get(
        (actor, official_map), TeamMapProfile(actor, official_map, meta_window_id)
    )
    opponent_profile = profiles.get(
        (opponent, official_map), TeamMapProfile(opponent, official_map, meta_window_id)
    )
    actor_field = f"{side}_strength"
    opposite = "defense_strength" if side == "attack" else "attack_strength"
    raw_opponent = getattr(opponent_profile, opposite)
    signals = {
        f"actor_{actor_field}": actor_profile.adjusted(actor_field),
        f"opponent_{opposite}_weakness": 1.0 - opponent_profile.adjusted(opposite),
        "actor_map_strength": actor_profile.adjusted("strength"),
        "opponent_map_weakness": opponent_profile.adjusted("weakness"),
    }
    warnings = []
    if getattr(actor_profile, actor_field) is None:
        warnings.append(f"missing {actor}/{official_map} {actor_field}; neutral prior")
    if raw_opponent is None:
        warnings.append(f"missing {opponent}/{official_map} {opposite}; neutral prior")
    if actor_profile.strength is None:
        warnings.append(f"missing {actor}/{official_map} strength; neutral prior")
    if opponent_profile.weakness is None:
        warnings.append(f"missing {opponent}/{official_map} weakness; neutral prior")
    score = sum(signals.values()) / len(signals)
    return (
        side,
        score,
        tuple(f"{name}={value:.3f}" for name, value in sorted(signals.items())),
        {
            "actor": actor_profile.to_dict(),
            "opponent": opponent_profile.to_dict(),
            "adjusted_signals": signals,
            "map": official_map,
        },
        tuple(warnings),
    )


def _apply_choice(
    number: int, step: VetoRuleStep, choice: str, state: _State
) -> Tuple[_State, str, Optional[str]]:
    if step.action in MAP_ACTIONS:
        if choice not in state.remaining:
            raise ValueError("map action is not legal")
        maps = dict(state.maps_by_step)
        maps[number] = choice
        return (
            _State(tuple(item for item in state.remaining if item != choice), maps),
            choice,
            None,
        )
    map_name = state.maps_by_step[step.map_from_step]
    return state, map_name, choice


def _actor_name(actor: str, team_a: str, team_b: str) -> str:
    return {"team_a": team_a, "team_b": team_b, "automatic": "automatic"}[actor]


def _alternating_actor(index: int) -> str:
    return "team_a" if index % 2 == 0 else "team_b"


def _other_actor(actor: str) -> str:
    return "team_b" if actor == "team_a" else "team_a"


def _path_sort_key(
    path: Tuple[float, _State, Tuple[ForecastStep, ...]],
) -> Tuple[float, Tuple[Tuple[str, str, str, str], ...]]:
    probability, _, steps = path
    identity = tuple(
        (step.action, step.team, step.map_name, step.side or "") for step in steps
    )
    return -probability, identity
