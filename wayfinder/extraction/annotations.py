from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, Mapping, Tuple

from .contract import ContractError, CoverageState
from .observations import TeamRole


ANNOTATION_SCHEMA_VERSION = "1.0"


class DatasetSplit(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class AnnotationReviewStatus(str, Enum):
    UNREVIEWED = "unreviewed"
    REVIEWED = "reviewed"
    REJECTED = "rejected"


@dataclass(frozen=True)
class AnnotationRow:
    source_sha256: str
    broadcast_id: str
    series_id: str
    package_id: str
    split: DatasetSplit
    layout_id: str
    layout_version: str
    region: str
    crop_sha256: str
    coverage: CoverageState
    review_status: AnnotationReviewStatus
    derivation_version: str
    slot: int | None = None
    timestamp_ms: int | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    raw_label: str | None = None
    player: str | None = None
    team_role: TeamRole = TeamRole.UNKNOWN
    agent: str | None = None
    ability: str | None = None
    round_id: str | None = None
    reviewer: str | None = None
    schema_version: str = ANNOTATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != ANNOTATION_SCHEMA_VERSION:
            raise ContractError(f"unsupported annotation schema: {self.schema_version}")
        try:
            object.__setattr__(self, "split", DatasetSplit(self.split))
            object.__setattr__(self, "coverage", CoverageState(self.coverage))
            object.__setattr__(
                self, "review_status", AnnotationReviewStatus(self.review_status)
            )
            object.__setattr__(self, "team_role", TeamRole(self.team_role))
        except (TypeError, ValueError) as error:
            raise ContractError("annotation contains an unknown enum value") from error
        for name, value in (
            ("broadcast_id", self.broadcast_id),
            ("series_id", self.series_id),
            ("package_id", self.package_id),
            ("layout_id", self.layout_id),
            ("layout_version", self.layout_version),
            ("region", self.region),
            ("derivation_version", self.derivation_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ContractError(f"annotation {name} is required")
        if not _is_sha256(self.source_sha256) or not _is_sha256(self.crop_sha256):
            raise ContractError("annotation source and crop hashes must be SHA-256 digests")
        if self.slot is not None and (
            isinstance(self.slot, bool)
            or not isinstance(self.slot, int)
            or not 0 <= self.slot < 10
        ):
            raise ContractError("annotation slot must be between 0 and 9")
        point = self.timestamp_ms is not None
        interval = self.start_ms is not None or self.end_ms is not None
        if point == interval:
            raise ContractError("annotation requires either a timestamp or one interval")
        if point and (
            isinstance(self.timestamp_ms, bool)
            or not isinstance(self.timestamp_ms, int)
            or self.timestamp_ms < 0
        ):
            raise ContractError("annotation timestamp must be non-negative")
        if interval and (
            isinstance(self.start_ms, bool)
            or isinstance(self.end_ms, bool)
            or not isinstance(self.start_ms, int)
            or not isinstance(self.end_ms, int)
            or self.start_ms < 0
            or self.end_ms <= self.start_ms
        ):
            raise ContractError("annotation interval must be non-empty and ordered")
        if self.review_status == AnnotationReviewStatus.REVIEWED and not (
            isinstance(self.reviewer, str) and self.reviewer.strip()
        ):
            raise ContractError("reviewed annotation requires a reviewer")
        for name, value in (
            ("raw_label", self.raw_label),
            ("player", self.player),
            ("agent", self.agent),
            ("ability", self.ability),
            ("round_id", self.round_id),
            ("reviewer", self.reviewer),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ContractError(f"annotation {name} must be non-empty text or None")

    def to_dict(self) -> dict[str, object]:
        return _jsonable(asdict(self))


def load_annotations(path: str | Path) -> Tuple[AnnotationRow, ...]:
    rows = []
    try:
        for line_number, line in enumerate(
            Path(path).read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                raise ContractError(f"blank annotation row at line {line_number}")
            payload = json.loads(line)
            if not isinstance(payload, Mapping):
                raise TypeError("row must be an object")
            rows.append(_row_from_mapping(payload))
    except ContractError:
        raise
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise ContractError(f"invalid annotation JSONL: {error}") from error
    result = tuple(rows)
    validate_split_groups(result)
    return result


def write_annotations(path: str | Path, rows: Iterable[AnnotationRow]) -> None:
    checked = tuple(rows)
    if not all(isinstance(row, AnnotationRow) for row in checked):
        raise ContractError("annotation output accepts only validated AnnotationRow values")
    validate_split_groups(checked)
    ordered = sorted(checked, key=_sort_key)
    content = "".join(
        json.dumps(row.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        for row in ordered
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(destination)


def validate_split_groups(rows: Iterable[AnnotationRow]) -> None:
    checked = tuple(rows)
    if not all(isinstance(row, AnnotationRow) for row in checked):
        raise ContractError("split validation accepts only AnnotationRow values")
    for field in ("broadcast_id", "series_id", "package_id"):
        groups: dict[str, DatasetSplit] = {}
        for row in checked:
            value = getattr(row, field)
            previous = groups.setdefault(value, row.split)
            if previous != row.split:
                raise ContractError(
                    f"split leakage: {field} {value} appears in "
                    f"{previous.value} and {row.split.value}"
                )


def _row_from_mapping(value: Mapping[str, object]) -> AnnotationRow:
    allowed = set(AnnotationRow.__dataclass_fields__)
    unknown = set(value) - allowed
    if unknown:
        raise ContractError(f"unknown annotation fields: {sorted(unknown)}")
    if "schema_version" not in value:
        raise ContractError("annotation schema_version is required")
    try:
        return AnnotationRow(**value)
    except TypeError as error:
        raise ContractError(f"invalid annotation fields: {error}") from error


def _sort_key(row: AnnotationRow) -> tuple[object, ...]:
    timestamp = row.timestamp_ms if row.timestamp_ms is not None else row.start_ms
    return (
        row.split.value,
        row.series_id,
        row.broadcast_id,
        row.source_sha256,
        timestamp,
        row.region,
        -1 if row.slot is None else row.slot,
        row.round_id or "",
        row.crop_sha256,
    )


def _jsonable(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def _is_sha256(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )
