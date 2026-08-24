from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .artifacts import is_sha256
from .extraction.annotations import (
    AnnotationReviewStatus,
    AnnotationRow,
    validate_split_groups,
)
from .extraction.contract import ContractError, CoverageState


BROADCAST_STATES = {
    "live_observer_feed",
    "replay",
    "replay_transition",
    "desk_intermission",
    "pause_timeout",
    "halftime",
    "map_end",
}
ROUND_STAGES = {"Setup", "Opening", "Mid-round", "Commitment", "Resolution"}
REPLAY_STATES = {"replay", "replay_transition"}
REQUIRED_CORPUS_LABELS = BROADCAST_STATES | {
    "overtime",
    "truncated_source",
    "Setup",
    "live_start",
    "official_round_resolution",
}


@dataclass(frozen=True)
class ValidationResult:
    errors: tuple[str, ...]
    media_status: str
    media_message: str

    @property
    def valid(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class CorpusResult:
    fixture_count: int
    package_count: int
    resolutions: tuple[str, ...]
    covered_labels: tuple[str, ...]
    missing_labels: tuple[str, ...]
    errors: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class EvaluationReport:
    interval_iou: float
    boundary_error_ms: float
    round_identity_order_accuracy: float
    replay_leakage: float
    completion_truncation_accuracy: float
    claim_evidence_precision: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


class FixtureValidationError(ValueError):
    pass


class VisionEvaluationError(ValueError):
    """Vision evidence is not safe to score or promote."""


VISION_GATES = {
    "identity": {"accuracy": 0.995},
    "ability_state": {"accuracy": 0.99},
    "ability_use": {"precision": 0.99, "recall": 0.97},
    "kill": {"precision": 0.995, "recall": 0.99},
    "objective_terminal": {"precision": 1.0, "recall": 0.99},
}
VISION_CAPABILITY_POLICY = {
    "identity": {
        "critical": True,
        "requires_round_id": True,
        "round_scoped": False,
        "requires_supported_agents": True,
        "requires_supported_abilities": False,
        "requires_ocr": True,
        "baseline_components": ("template",),
    },
    "ability_state": {
        "critical": True,
        "requires_round_id": True,
        "round_scoped": False,
        "requires_supported_agents": True,
        "requires_supported_abilities": True,
        "requires_ocr": False,
        "baseline_components": ("template", "transition"),
    },
    "ability_use": {
        "critical": True,
        "requires_round_id": True,
        "round_scoped": True,
        "requires_supported_agents": True,
        "requires_supported_abilities": True,
        "requires_ocr": False,
        "baseline_components": ("template", "transition"),
    },
    "kill": {
        "critical": True,
        "requires_round_id": True,
        "round_scoped": True,
        "requires_supported_agents": True,
        "requires_supported_abilities": False,
        "requires_ocr": True,
        "baseline_components": ("template", "transition"),
    },
    "objective_terminal": {
        "critical": True,
        "requires_round_id": True,
        "round_scoped": True,
        "requires_supported_agents": False,
        "requires_supported_abilities": False,
        "requires_ocr": False,
        "baseline_components": ("template", "transition"),
    },
}
CRITICAL_VISION_CAPABILITIES = frozenset(
    name for name, policy in VISION_CAPABILITY_POLICY.items() if policy["critical"]
)
CORE_VISION_CAPABILITIES = (
    "identity",
    "ability_state",
    "ability_use",
    "kill",
    "objective_terminal",
)


@dataclass(frozen=True)
class VisionEvaluationReport:
    status: str
    baseline: Mapping[str, object]
    split: str
    truth_count: int
    prediction_count: int
    sampling_interval_ms: int
    coverage: Mapping[str, object]
    capabilities: Mapping[str, Mapping[str, object]]
    capability_flags: Mapping[str, bool]
    critical_errors: Mapping[str, int]
    timing: Mapping[str, object]
    review_burden: Mapping[str, object]
    parity: Mapping[str, object]
    schema_version: str = "1.0"
    checkpoint_sha256: str | None = None
    corpus_sha256: str | None = None
    prediction_sha256: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_fixture(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _interval(row: Mapping[str, Any]) -> tuple[int, int] | None:
    start, end = row.get("start_ms"), row.get("end_ms")
    if isinstance(start, bool) or isinstance(end, bool):
        return None
    if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start:
        return None
    return start, end


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def _iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    intersection = _overlap(a, b)
    return intersection / (a[1] - a[0] + b[1] - b[0] - intersection)


def _check_non_overlapping(
    rows: Sequence[Mapping[str, Any]], name: str, errors: list[str]
) -> None:
    previous: tuple[int, int] | None = None
    for index, row in enumerate(rows):
        current = _interval(row)
        if current is None:
            errors.append(f"{name}[{index}] must have a non-negative half-open interval")
            continue
        if previous and current[0] < previous[1]:
            errors.append(f"{name}[{index}] overlaps the preceding interval")
        previous = current


def validate_fixture(
    fixture: Mapping[str, Any], *, base_dir: str | Path | None = None
) -> ValidationResult:
    errors: list[str] = []
    required = {"schema_version", "id", "broadcast_package", "source", "map_game"}
    missing = sorted(required - fixture.keys())
    if missing:
        errors.append(f"missing required fields: {', '.join(missing)}")
    if fixture.get("schema_version") != "1":
        errors.append("schema_version must be 1")
    if not isinstance(fixture.get("id"), str) or not fixture.get("id"):
        errors.append("id must be a non-empty string")

    package = fixture.get("broadcast_package")
    if not isinstance(package, Mapping) or not isinstance(package.get("id"), str) or not all(
        isinstance(package.get(field), int) and not isinstance(package.get(field), bool) and package[field] > 0
        for field in ("width", "height")
    ):
        errors.append("broadcast_package must include id, width, and height")

    source = fixture.get("source")
    if not isinstance(source, Mapping):
        source = {}
        errors.append("source must be an object")
    sha256 = source.get("sha256")
    if not is_sha256(sha256):
        errors.append("source.sha256 must be a 64-character content hash")

    map_game = fixture.get("map_game")
    if not isinstance(map_game, Mapping):
        return ValidationResult(tuple(errors + ["map_game must be an object"]), "skipped", "media check skipped: invalid source")

    broadcast = map_game.get("broadcast_intervals", [])
    rounds = map_game.get("rounds", [])
    evidence = map_game.get("evidence", [])
    claims = map_game.get("claims", [])
    if not isinstance(broadcast, list) or not all(isinstance(row, Mapping) for row in broadcast):
        errors.append("map_game.broadcast_intervals must be an array of objects")
        broadcast = []
    if not isinstance(rounds, list) or not all(isinstance(row, Mapping) for row in rounds):
        errors.append("map_game.rounds must be an array of objects")
        rounds = []

    _check_non_overlapping(broadcast, "broadcast_intervals", errors)
    for index, row in enumerate(broadcast):
        if row.get("state") not in BROADCAST_STATES:
            errors.append(f"broadcast_intervals[{index}].state is unknown")

    _check_non_overlapping(rounds, "rounds", errors)
    replay_intervals = [
        interval
        for row in broadcast
        if row.get("state") in REPLAY_STATES and (interval := _interval(row))
    ]
    prior_number: int | None = None
    for index, round_row in enumerate(rounds):
        round_interval = _interval(round_row)
        number = round_row.get("number")
        round_id = round_row.get("id")
        if not isinstance(number, int) or isinstance(number, bool):
            errors.append(f"rounds[{index}].number must be an integer")
        elif prior_number is not None and number <= prior_number:
            errors.append("official Round identity/order must be strictly increasing")
        if isinstance(number, int):
            prior_number = number

        live_start = round_row.get("live_start_ms")
        resolution = round_row.get("resolution_ms")
        if round_interval and not round_row.get("source_truncated_start"):
            if not isinstance(live_start, int) or not (round_interval[0] < live_start < round_interval[1]):
                errors.append(f"rounds[{index}].live_start_ms must fall after Setup")
        if round_interval and (
            not isinstance(resolution, int) or not (round_interval[0] < resolution <= round_interval[1])
        ):
            errors.append(f"rounds[{index}].resolution_ms must fall inside its Round")

        stages = round_row.get("stages", [])
        if not isinstance(stages, list) or not all(isinstance(stage, Mapping) for stage in stages):
            errors.append(f"rounds[{index}].stages must be an array of objects")
            continue
        _check_non_overlapping(stages, f"rounds[{index}].stages", errors)
        setup_count = 0
        for stage_index, stage in enumerate(stages):
            stage_interval = _interval(stage)
            if stage.get("name") not in ROUND_STAGES:
                errors.append(f"rounds[{index}].stages[{stage_index}].name is unknown")
            if stage.get("round_id") != round_id:
                errors.append("a Round stage cannot be owned by another official Round")
            if stage.get("name") == "Setup":
                setup_count += 1
                if round_interval and stage_interval and (
                    stage_interval[0] != round_interval[0] or stage_interval[1] != live_start
                ):
                    errors.append("Setup must start its owning Round and end at live start")
            if round_interval and stage_interval and (
                stage_interval[0] < round_interval[0] or stage_interval[1] > round_interval[1]
            ):
                errors.append("a Round stage must be contained by its owning official Round")
            if stage_interval and any(_overlap(stage_interval, replay) for replay in replay_intervals):
                errors.append("replay/transition footage cannot own Game State")
        if not round_row.get("source_truncated_start") and setup_count != 1:
            errors.append(f"rounds[{index}] must have exactly one Setup stage")

    completion = map_game.get("completion")
    if completion not in {"complete", "truncated"}:
        errors.append("map_game.completion must be complete or truncated")
    if completion == "complete":
        kinds = {
            row.get("kind") for row in map_game.get("terminal_evidence", []) if isinstance(row, Mapping)
        }
        if "final_round_outcome" not in kinds or not ({"terminal_score", "post_map_slate"} & kinds):
            errors.append("a complete Map Game needs final-round and terminal score/post-map evidence")
        if not any(row.get("state") == "map_end" for row in broadcast):
            errors.append("a complete Map Game needs a map_end broadcast interval")

    evidence_ids = {
        row.get("id") for row in evidence if isinstance(row, Mapping) and isinstance(row.get("id"), str)
    }
    for claim in claims if isinstance(claims, list) else []:
        if not isinstance(claim, Mapping):
            errors.append("map_game.claims must contain objects")
            continue
        for evidence_id in claim.get("evidence_ids", []):
            if evidence_id not in evidence_ids:
                errors.append(f"claim references unknown evidence: {evidence_id}")

    review = fixture.get("review", {})
    reviewers = review.get("reviewers", []) if isinstance(review, Mapping) else []
    reviewer_ids = {
        row.get("id") for row in reviewers if isinstance(row, Mapping) and row.get("status") == "accepted"
    }
    if len(reviewer_ids) < 2:
        errors.append("Ground Truth needs two distinct accepting reviewers")

    media_path = source.get("media_path")
    if not media_path:
        media_status, media_message = "skipped", "media check skipped: fixture declares no local media"
    else:
        path = Path(media_path)
        if not path.is_absolute() and base_dir is not None:
            path = Path(base_dir) / path
        if path.is_file():
            media_status, media_message = "available", f"local media available: {path}"
        else:
            media_status, media_message = "skipped", f"media check skipped: local file unavailable: {path}"

    return ValidationResult(tuple(dict.fromkeys(errors)), media_status, media_message)


def assert_valid_fixture(fixture: Mapping[str, Any], *, base_dir: str | Path | None = None) -> None:
    result = validate_fixture(fixture, base_dir=base_dir)
    if result.errors:
        raise FixtureValidationError("; ".join(result.errors))


def fixture_labels(fixture: Mapping[str, Any]) -> set[str]:
    map_game = fixture.get("map_game", {})
    labels = {
        row.get("state")
        for row in map_game.get("broadcast_intervals", [])
        if isinstance(row, Mapping)
    }
    rounds = map_game.get("rounds", [])
    for round_row in rounds:
        for stage in round_row.get("stages", []):
            if stage.get("name") == "Setup":
                labels.add("Setup")
        if isinstance(round_row.get("live_start_ms"), int):
            labels.add("live_start")
        if isinstance(round_row.get("resolution_ms"), int):
            labels.add("official_round_resolution")
        if round_row.get("overtime"):
            labels.add("overtime")
    if map_game.get("completion") == "truncated":
        labels.add("truncated_source")
    return {label for label in labels if isinstance(label, str)}


def validate_corpus(fixtures: Iterable[Mapping[str, Any]]) -> CorpusResult:
    fixtures = list(fixtures)
    errors: list[str] = []
    labels: set[str] = set()
    packages: set[str] = set()
    resolutions: set[str] = set()
    for fixture in fixtures:
        result = validate_fixture(fixture)
        errors.extend(f"{fixture.get('id', '<unknown>')}: {error}" for error in result.errors)
        package = fixture.get("broadcast_package", {})
        packages.add(str(package.get("id", "")))
        resolutions.add(f"{package.get('width')}x{package.get('height')}")
        labels.update(fixture_labels(fixture))
    missing = sorted(REQUIRED_CORPUS_LABELS - labels)
    if len(packages - {""}) < 2:
        errors.append("corpus needs at least two broadcast packages")
    if len(resolutions) < 2:
        errors.append("corpus needs at least two resolutions")
    if missing:
        errors.append(f"corpus is missing labels: {', '.join(missing)}")
    return CorpusResult(
        len(fixtures),
        len(packages - {""}),
        tuple(sorted(resolutions)),
        tuple(sorted(labels)),
        tuple(missing),
        tuple(errors),
    )


def _best_state_matches(
    truth: Sequence[Mapping[str, Any]], prediction: Sequence[Mapping[str, Any]]
) -> list[tuple[Mapping[str, Any], Mapping[str, Any], float]]:
    matches = []
    unused = set(range(len(prediction)))
    for expected in truth:
        expected_interval = _interval(expected)
        candidates = []
        if expected_interval:
            for index in unused:
                candidate = prediction[index]
                candidate_interval = _interval(candidate)
                if candidate.get("state") == expected.get("state") and candidate_interval:
                    candidates.append((_iou(expected_interval, candidate_interval), index, candidate))
        if candidates:
            score, index, candidate = max(candidates, key=lambda item: item[0])
            unused.remove(index)
            matches.append((expected, candidate, score))
    return matches


def evaluate_fixture(
    truth: Mapping[str, Any], prediction: Mapping[str, Any]
) -> EvaluationReport:
    assert_valid_fixture(truth)
    expected_game = truth["map_game"]
    predicted_game = prediction.get("map_game", {})
    expected_intervals = expected_game.get("broadcast_intervals", [])
    predicted_intervals = predicted_game.get("broadcast_intervals", [])
    matches = _best_state_matches(expected_intervals, predicted_intervals)
    interval_iou = sum(match[2] for match in matches) / max(len(expected_intervals), len(predicted_intervals), 1)
    source_span = max((row.get("end_ms", 0) for row in expected_intervals), default=1)
    unmatched = max(len(expected_intervals), len(predicted_intervals)) - len(matches)
    boundary_error = (sum(
        abs(expected["start_ms"] - actual["start_ms"])
        + abs(expected["end_ms"] - actual["end_ms"])
        for expected, actual, _ in matches
    ) + unmatched * source_span * 2) / max(2 * max(len(expected_intervals), len(predicted_intervals)), 1)

    expected_numbers = [row.get("number") for row in expected_game.get("rounds", [])]
    predicted_rounds = predicted_game.get("rounds", [])
    predicted_numbers = [row.get("number") for row in predicted_rounds]
    round_accuracy = sum(
        expected == actual for expected, actual in zip(expected_numbers, predicted_numbers)
    ) / max(len(expected_numbers), len(predicted_numbers), 1)

    replay = [
        interval
        for row in expected_intervals
        if row.get("state") in REPLAY_STATES and (interval := _interval(row))
    ]
    predicted_game_intervals = [
        interval
        for round_row in predicted_rounds
        for stage in round_row.get("stages", [])
        if (interval := _interval(stage))
    ]
    predicted_duration = sum(end - start for start, end in predicted_game_intervals)
    leaked = sum(_overlap(interval, replay_interval) for interval in predicted_game_intervals for replay_interval in replay)
    replay_leakage = min(1.0, leaked / max(predicted_duration, 1))

    completion_accuracy = float(expected_game.get("completion") == predicted_game.get("completion"))
    expected_edges = {
        (claim.get("id"), evidence_id)
        for claim in expected_game.get("claims", [])
        for evidence_id in claim.get("evidence_ids", [])
    }
    predicted_edges = {
        (claim.get("id"), evidence_id)
        for claim in predicted_game.get("claims", [])
        for evidence_id in claim.get("evidence_ids", [])
    }
    claim_precision = len(expected_edges & predicted_edges) / max(len(predicted_edges), 1)
    return EvaluationReport(
        interval_iou,
        boundary_error,
        round_accuracy,
        replay_leakage,
        completion_accuracy,
        claim_precision,
    )


def evaluate_vision(
    truth: Iterable[AnnotationRow],
    predictions: Iterable[AnnotationRow],
    *,
    sampling_interval_ms: int = 1_000,
    parity: Mapping[str, object] | None = None,
    review_summary: Mapping[str, object] | None = None,
    baseline: Mapping[str, object] | None = None,
    checkpoint_sha256: str | None = None,
    corpus_sha256: str | None = None,
    prediction_sha256: str | None = None,
) -> VisionEvaluationReport:
    """Score reviewed visual facts without treating coverage as correctness."""

    truth = tuple(truth)
    predictions = tuple(
        row
        for row in predictions
        if row.review_status != AnnotationReviewStatus.REJECTED
    )
    if sampling_interval_ms < 1:
        raise VisionEvaluationError("sampling_interval_ms must be positive")
    artifact_hashes = (checkpoint_sha256, corpus_sha256, prediction_sha256)
    if any(value is not None for value in artifact_hashes) and not all(
        is_sha256(value) for value in artifact_hashes
    ):
        raise VisionEvaluationError(
            "evaluation artifact lineage must bind checkpoint, corpus, and prediction hashes"
        )
    if not truth or any(
        row.review_status != AnnotationReviewStatus.REVIEWED for row in truth
    ):
        raise VisionEvaluationError("vision truth must contain only reviewed rows")
    if any(
        row.coverage == CoverageState.VISIBLE
        and VISION_CAPABILITY_POLICY.get(_annotation_capability(row), {}).get(
            "requires_round_id", False
        )
        and row.round_id is None
        for row in truth
    ):
        raise VisionEvaluationError("reviewed critical events require round_id")
    try:
        validate_split_groups((*truth, *predictions))
    except ContractError as error:
        raise VisionEvaluationError(str(error)) from error
    splits = {row.split for row in (*truth, *predictions)}
    if len(splits) != 1:
        raise VisionEvaluationError(
            "split leakage: one evaluation run may use exactly one corpus split"
        )
    matches, _unmatched_prediction_indices = _match_annotation_rows(
        truth, predictions, sampling_interval_ms
    )
    prediction_indices = {id(row): index for index, row in enumerate(predictions)}

    coverage_correct = sum(
        prediction is not None and expected.coverage == prediction.coverage
        for expected, prediction, _error in matches
    )
    coverage_states = {}
    for state in CoverageState:
        expected = sum(row.coverage == state for row in truth)
        correct = sum(
            truth_row.coverage == state
            and prediction is not None
            and prediction.coverage == state
            for truth_row, prediction, _error in matches
        )
        coverage_states[state.value] = {
            "expected": expected,
            "correct": correct,
            "recall": correct / expected if expected else None,
        }
    coverage = {
        "accuracy": coverage_correct / len(truth),
        "correct": coverage_correct,
        "total": len(truth),
        "states": coverage_states,
        "note": "coverage is reported separately and unknown coverage is not negative evidence",
    }

    capabilities = {}
    supported = {}
    for capability, gates in VISION_GATES.items():
        expected_rows = [
            row
            for row in truth
            if row.coverage == CoverageState.VISIBLE
            and _annotation_capability(row) == capability
        ]
        predicted_indices = {
            index
            for index, row in enumerate(predictions)
            if row.coverage == CoverageState.VISIBLE
            and _annotation_capability(row) == capability
        }
        true_positive = 0
        for expected, prediction, _error in matches:
            if expected not in expected_rows or prediction is None:
                continue
            index = prediction_indices[id(prediction)]
            if (
                index in predicted_indices
                and _semantic_signature(expected) == _semantic_signature(prediction)
            ):
                true_positive += 1
        expected_count = len(expected_rows)
        predicted_count = len(predicted_indices)
        accuracy = (
            true_positive / max(expected_count, predicted_count)
            if expected_count
            else None
        )
        precision = true_positive / predicted_count if predicted_count else (
            0.0 if expected_count else None
        )
        recall = true_positive / expected_count if expected_count else None
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "true_positive": true_positive,
            "expected": expected_count,
            "predicted": predicted_count,
        }
        if not expected_count:
            status = "unavailable"
            reason = "the selected reviewed split has no facts for this capability"
        else:
            failed = [
                name
                for name, minimum in gates.items()
                if metrics[name] is None or float(metrics[name]) < minimum
            ]
            status = "failed" if failed else "passed"
            reason = (
                f"below accepted gate: {', '.join(failed)}" if failed else None
            )
        capabilities[capability] = {
            "status": status,
            "reason": reason,
            "metrics": metrics,
            "gates": gates,
        }
        supported[capability] = status == "passed"

    replay_leakage = sum(
        expected.coverage == CoverageState.REPLAY
        and prediction is not None
        and prediction.coverage == CoverageState.VISIBLE
        and _annotation_capability(prediction) in VISION_GATES
        for expected, prediction, _error in matches
    )
    wrong_player = sum(
        prediction is not None
        and _annotation_capability(expected)
        in CRITICAL_VISION_CAPABILITIES
        and _annotation_capability(prediction) == _annotation_capability(expected)
        and expected.player != prediction.player
        for expected, prediction, _error in matches
        if expected.coverage == CoverageState.VISIBLE
    )
    wrong_round = sum(
        prediction is not None
        and _annotation_capability(expected)
        in CRITICAL_VISION_CAPABILITIES
        and _annotation_capability(prediction) == _annotation_capability(expected)
        and expected.round_id != prediction.round_id
        for expected, prediction, _error in matches
        if expected.coverage == CoverageState.VISIBLE
    )
    critical_errors = {
        "replay_leakage": replay_leakage,
        "cross_round_duplicates": _cross_round_duplicate_count(predictions) + wrong_round,
        "wrong_player_critical_events": wrong_player,
    }
    timing_errors = [
        error
        for expected, prediction, error in matches
        if prediction is not None
        and expected.coverage == CoverageState.VISIBLE
        and _annotation_capability(expected) in CRITICAL_VISION_CAPABILITIES
    ]
    max_timing_error = max(timing_errors, default=0)
    timing = {
        "status": "passed" if max_timing_error <= sampling_interval_ms else "failed",
        "max_error_ms": max_timing_error,
        "gate_ms": sampling_interval_ms,
    }
    review_count = None
    visible_count = None
    if review_summary is not None:
        review_count = review_summary.get("requires_review")
        visible_count = review_summary.get("otherwise_visible")
        if (
            isinstance(review_count, bool)
            or isinstance(visible_count, bool)
            or not isinstance(review_count, int)
            or not isinstance(visible_count, int)
            or review_count < 0
            or visible_count < 1
            or review_count > visible_count
        ):
            raise VisionEvaluationError("invalid review-burden summary")
    review_rate = review_count / visible_count if visible_count else None
    review_burden = {
        "status": (
            "unavailable"
            if review_rate is None
            else "passed" if review_rate < 0.05 else "failed"
        ),
        "rate": review_rate,
        "requires_review": review_count,
        "otherwise_visible": visible_count,
        "gate": 0.05,
        "reason": (
            None
            if review_rate is not None
            else "review queue outcomes were not supplied; prediction review_status is not Ground Truth"
        ),
    }
    parity_report = _validated_parity(parity)
    baseline_report = _validated_baseline(baseline, predictions)
    runtime_parity = (
        parity_report["cpu_fp32"] == "passed"
        and parity_report["coreml_fp16"] == "passed"
    )
    capability_flags = {
        **supported,
        "objective": supported["objective_terminal"],
        "assists": False,
        "continuous_resources": False,
        "target": False,
        "location": False,
        "full_core_vision": (
            all(supported[name] for name in CORE_VISION_CAPABILITIES)
            and runtime_parity
        ),
    }
    if any(critical_errors.values()) or timing["status"] == "failed" or any(
        row["status"] == "failed" for row in capabilities.values()
    ):
        status = "failed"
    elif not capability_flags["full_core_vision"] or review_burden["status"] != "passed":
        status = "gated"
    else:
        status = "passed"
    return VisionEvaluationReport(
        status=status,
        baseline=baseline_report,
        split=next(iter(splits)).value,
        truth_count=len(truth),
        prediction_count=len(predictions),
        sampling_interval_ms=sampling_interval_ms,
        coverage=coverage,
        capabilities=capabilities,
        capability_flags=capability_flags,
        critical_errors=critical_errors,
        timing=timing,
        review_burden=review_burden,
        parity=parity_report,
        checkpoint_sha256=checkpoint_sha256,
        corpus_sha256=corpus_sha256,
        prediction_sha256=prediction_sha256,
    )


def _annotation_capability(row: AnnotationRow) -> str | None:
    if not row.raw_label or ":" not in row.raw_label:
        return None
    capability = row.raw_label.split(":", 1)[0]
    return capability if capability in VISION_GATES else None


def _time_value(row: AnnotationRow) -> int:
    return row.timestamp_ms if row.timestamp_ms is not None else int(row.start_ms)


def _base_key(row: AnnotationRow) -> tuple[object, ...]:
    return (
        row.source_sha256,
        row.broadcast_id,
        row.series_id,
        row.package_id,
        row.layout_id,
        row.layout_version,
        row.region,
        row.slot,
    )


def _cross_round_duplicate_count(rows: Sequence[AnnotationRow]) -> int:
    groups: dict[tuple[object, ...], set[str | None]] = {}
    for row in rows:
        if (
            row.coverage != CoverageState.VISIBLE
            or not VISION_CAPABILITY_POLICY.get(
                _annotation_capability(row), {}
            ).get("round_scoped", False)
        ):
            continue
        signature = (
            *_base_key(row),
            _time_value(row),
            row.end_ms,
            row.raw_label,
            row.player,
            row.team_role.value,
            row.agent,
            row.ability,
        )
        groups.setdefault(signature, set()).add(row.round_id)
    return sum(max(0, len(rounds) - 1) for rounds in groups.values())


def _semantic_signature(row: AnnotationRow) -> tuple[object, ...]:
    return (
        row.raw_label,
        row.player,
        row.team_role.value,
        row.agent,
        row.ability,
        row.round_id,
    )


def _time_error(left: AnnotationRow, right: AnnotationRow) -> int:
    error = abs(_time_value(left) - _time_value(right))
    if left.end_ms is not None and right.end_ms is not None:
        error = max(error, abs(left.end_ms - right.end_ms))
    return error


def _match_annotation_rows(truth, predictions, tolerance):
    unused = set(range(len(predictions)))
    matches = []
    for expected in truth:
        candidates = [
            (
                _semantic_signature(expected) != _semantic_signature(predictions[index]),
                _time_error(expected, predictions[index]),
                index,
            )
            for index in unused
            if _base_key(expected) == _base_key(predictions[index])
            and _time_error(expected, predictions[index]) <= tolerance
        ]
        if not candidates:
            matches.append((expected, None, tolerance + 1))
            continue
        _semantic_mismatch, error, index = min(candidates)
        unused.remove(index)
        matches.append((expected, predictions[index], error))
    return matches, unused


def _validated_parity(value: Mapping[str, object] | None) -> dict[str, object]:
    report = {
        "cpu_fp32": "unavailable",
        "coreml_fp16": "unavailable",
        "onnx_runtime": "unavailable",
        "nvidia": "unavailable",
    }
    if value is None:
        report["reason"] = (
            "no reviewed model artifact and measured parity run were supplied"
        )
    else:
        report.update(value)
    allowed = {"passed", "failed", "unavailable"}
    if any(report.get(name) not in allowed for name in (
        "cpu_fp32", "coreml_fp16", "onnx_runtime", "nvidia"
    )):
        raise VisionEvaluationError("invalid parity evidence status")
    return report


def _validated_baseline(
    value: Mapping[str, object] | None,
    predictions: Sequence[AnnotationRow],
) -> dict[str, object]:
    versions = sorted({row.derivation_version for row in predictions})
    if value is None:
        return {
            "kind": "template_ocr_transition",
            "status": "unavailable",
            "learned_fallback": False,
            "derivation_versions": versions,
            "components": {
                "template": "unavailable",
                "transition": "unavailable",
                "tesseract": (
                    "available"
                    if importlib.util.find_spec("pytesseract") is not None
                    else "unavailable"
                ),
            },
            "reason": "measured deterministic-baseline metadata was not supplied",
        }
    report = dict(value)
    components = report.get("components")
    capabilities = {
        capability
        for row in predictions
        if (capability := _annotation_capability(row)) is not None
    }
    required_components = {
        component
        for capability in capabilities
        for component in VISION_CAPABILITY_POLICY[capability]["baseline_components"]
    }
    requires_ocr = any(
        VISION_CAPABILITY_POLICY[capability]["requires_ocr"]
        for capability in capabilities
    )
    if (
        report.get("kind") != "template_ocr_transition"
        or report.get("status") != "measured"
        or report.get("learned_fallback") is not False
        or not isinstance(components, Mapping)
        or any(components.get(name) != "measured" for name in required_components)
        or components.get("tesseract")
        not in ({"measured"} if requires_ocr else {"measured", "unavailable"})
    ):
        raise VisionEvaluationError("invalid deterministic baseline evidence")
    report["derivation_versions"] = versions
    return report
