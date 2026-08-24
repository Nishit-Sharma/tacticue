from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Mapping, Sequence, Tuple

from ..extraction.contract import Detection


@dataclass(frozen=True)
class ParityTolerance:
    confidence_abs: float = 1e-3
    box_abs: float = 1.0
    min_iou: float = 0.99

    def __post_init__(self) -> None:
        if self.confidence_abs < 0 or self.box_abs < 0 or not 0 <= self.min_iou <= 1:
            raise ValueError("parity tolerances must be non-negative and IoU must be in [0, 1]")


@dataclass(frozen=True)
class ParityIssue:
    field: str
    reference: object
    candidate: object
    reason: str


@dataclass(frozen=True)
class ParityReport:
    issues: Tuple[ParityIssue, ...]

    @property
    def passed(self) -> bool:
        return not self.issues

    def to_dict(self) -> Mapping[str, object]:
        return {"passed": self.passed, "issues": [asdict(issue) for issue in self.issues]}


def compare_detections(
    reference: Sequence[Detection],
    candidate: Sequence[Detection],
    tolerance: ParityTolerance = ParityTolerance(),
) -> ParityReport:
    issues = []
    if len(reference) != len(candidate):
        issues.append(
            ParityIssue("detections.length", len(reference), len(candidate), "count mismatch")
        )
    for index, (expected, actual) in enumerate(zip(reference, candidate)):
        prefix = f"detections[{index}]"
        for field in (
            "source_id",
            "timestamp_ms",
            "class_id",
            "class_label",
            "model_id",
            "model_version",
            "checkpoint_sha256",
            "schema_version",
        ):
            left, right = getattr(expected, field), getattr(actual, field)
            if left != right:
                issues.append(ParityIssue(f"{prefix}.{field}", left, right, "exact mismatch"))
        if abs(expected.confidence - actual.confidence) > tolerance.confidence_abs:
            issues.append(
                ParityIssue(
                    f"{prefix}.confidence",
                    expected.confidence,
                    actual.confidence,
                    "absolute drift exceeds tolerance",
                )
            )
        box_drift = max(
            abs(left - right)
            for left, right in zip(expected.box_xyxy_source, actual.box_xyxy_source)
        )
        if box_drift > tolerance.box_abs:
            issues.append(
                ParityIssue(
                    f"{prefix}.box_xyxy_source",
                    expected.box_xyxy_source,
                    actual.box_xyxy_source,
                    "coordinate drift exceeds tolerance",
                )
            )
        iou = _box_iou(expected.box_xyxy_source, actual.box_xyxy_source)
        if iou < tolerance.min_iou:
            issues.append(
                ParityIssue(
                    f"{prefix}.box_iou",
                    tolerance.min_iou,
                    iou,
                    "IoU is below tolerance",
                )
            )
    return ParityReport(tuple(issues))


def compare_records(
    reference: Sequence[Mapping[str, object]],
    candidate: Sequence[Mapping[str, object]],
) -> ParityReport:
    """Exact decoded-event parity; inference tolerances are handled before this layer."""

    issues = []
    if len(reference) != len(candidate):
        issues.append(ParityIssue("events.length", len(reference), len(candidate), "count mismatch"))
    for index, (expected, actual) in enumerate(zip(reference, candidate)):
        if expected != actual:
            issues.append(
                ParityIssue(f"events[{index}]", expected, actual, "decoded event mismatch")
            )
    return ParityReport(tuple(issues))


def _box_iou(left: Sequence[float], right: Sequence[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union and math.isfinite(union) else 0.0
