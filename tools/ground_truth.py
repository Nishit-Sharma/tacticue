#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wayfinder.artifacts import is_sha256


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and evaluate Wayfinder Ground Truth fixtures")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("paths", nargs="*", type=Path)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("truth", type=Path)
    evaluate.add_argument("prediction", type=Path)
    args = parser.parse_args()

    if args.command == "evaluate":
        print(json.dumps(evaluate_fixture(load_fixture(args.truth), load_fixture(args.prediction)).to_dict(), indent=2))
        return 0

    paths = args.paths or sorted((Path("tests") / "ground_truth").glob("*.json"))
    paths = [path for path in paths if path.name != "schema.json"]
    fixtures = []
    failed = False
    for path in paths:
        fixture = load_fixture(path)
        fixtures.append(fixture)
        result = validate_fixture(fixture, base_dir=path.parent)
        status = "valid" if result.valid else "invalid"
        print(f"{path}: {status}; {result.media_message}")
        for error in result.errors:
            print(f"  - {error}")
        failed |= not result.valid
    corpus = validate_corpus(fixtures)
    print(json.dumps({"corpus_valid": corpus.valid, **corpus.__dict__}, indent=2))
    return int(failed or not corpus.valid)


if __name__ == "__main__":
    raise SystemExit(main())
