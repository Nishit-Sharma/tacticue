from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional, Tuple


CONTRACT_VERSION = "1.0"
DETECTION_SCHEMA_VERSION = "1.0"


class ContractError(ValueError):
    """An extraction value does not satisfy the shared semantic contract."""


class CoverageState(str, Enum):
    """Whether a visual lane can support a claim for an interval."""

    VISIBLE = "visible"
    HIDDEN = "hidden"
    REPLAY = "replay"
    NON_LIVE = "non_live"
    UNKNOWN_LAYOUT = "unknown_layout"
    UNREADABLE = "unreadable"


def _positive_shape(shape: Tuple[int, ...]) -> None:
    if not shape or any(not isinstance(value, int) or value <= 0 for value in shape):
        raise ContractError("tensor shape must contain only positive integers")


@dataclass(frozen=True)
class Frame:
    """A decoded source frame; pixels stay in the decoder's native allocation."""

    source_id: str
    timestamp_ms: int
    frame_index: int
    width: int
    height: int
    pixels: Any = field(repr=False, compare=False)
    pixel_format: str = "bgr24"
    orientation_degrees: int = 0
    copy_count: int = 0
    contract_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CONTRACT_VERSION:
            raise ContractError(f"unsupported frame contract: {self.contract_version}")
        if not self.source_id:
            raise ContractError("source_id is required")
        if self.timestamp_ms < 0 or self.frame_index < 0:
            raise ContractError("frame timestamp and index must be non-negative")
        if self.width <= 0 or self.height <= 0:
            raise ContractError("frame dimensions must be positive")
        if self.pixel_format not in {"bgr24", "rgb24"}:
            raise ContractError(f"unsupported pixel format: {self.pixel_format}")
        if self.orientation_degrees not in {0, 90, 180, 270}:
            raise ContractError("orientation must be 0, 90, 180, or 270 degrees")
        if self.copy_count < 0:
            raise ContractError("copy_count must be non-negative")

    def metadata(self) -> Mapping[str, object]:
        return {
            "contract_version": self.contract_version,
            "source_id": self.source_id,
            "timestamp_ms": self.timestamp_ms,
            "frame_index": self.frame_index,
            "width": self.width,
            "height": self.height,
            "pixel_format": self.pixel_format,
            "orientation_degrees": self.orientation_degrees,
            "copy_count": self.copy_count,
        }


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: Tuple[int, ...]
    dtype: str = "float32"
    layout: str = "NCHW"
    channel_order: str = "RGB"
    value_range: Tuple[float, float] = (0.0, 1.0)
    resize_rule: str = "letterbox"
    interpolation: str = "bilinear"
    contract_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CONTRACT_VERSION:
            raise ContractError(f"unsupported tensor contract: {self.contract_version}")
        if not self.name:
            raise ContractError("tensor name is required")
        _positive_shape(self.shape)
        if self.dtype != "float32":
            raise ContractError("the CPU reference tensor must be float32")
        if self.layout != "NCHW" or self.channel_order != "RGB":
            raise ContractError("the shared input contract is NCHW RGB")
        if self.value_range != (0.0, 1.0):
            raise ContractError("the shared input range is [0, 1]")
        if self.resize_rule != "letterbox" or self.interpolation != "bilinear":
            raise ContractError("the shared resize contract is bilinear letterbox")


@dataclass(frozen=True)
class Tensor:
    """A prepared tensor plus the reversible source-coordinate transform."""

    spec: TensorSpec
    data: Any = field(repr=False, compare=False)
    crop_xywh: Optional[Tuple[int, int, int, int]] = None
    scale_xy: Tuple[float, float] = (1.0, 1.0)
    pad_xy: Tuple[float, float] = (0.0, 0.0)
    copy_count: int = 0

    def __post_init__(self) -> None:
        if self.crop_xywh is not None:
            x, y, width, height = self.crop_xywh
            if x < 0 or y < 0 or width <= 0 or height <= 0:
                raise ContractError("crop_xywh must be a positive source rectangle")
        if self.scale_xy[0] <= 0 or self.scale_xy[1] <= 0:
            raise ContractError("tensor scale must be positive")
        if self.copy_count < 0:
            raise ContractError("copy_count must be non-negative")

    def source_box(
        self, box: Tuple[float, float, float, float], frame: Frame
    ) -> Tuple[float, float, float, float]:
        crop_x, crop_y, crop_width, crop_height = self.crop_xywh or (
            0,
            0,
            frame.width,
            frame.height,
        )
        x1 = (box[0] - self.pad_xy[0]) / self.scale_xy[0] + crop_x
        y1 = (box[1] - self.pad_xy[1]) / self.scale_xy[1] + crop_y
        x2 = (box[2] - self.pad_xy[0]) / self.scale_xy[0] + crop_x
        y2 = (box[3] - self.pad_xy[1]) / self.scale_xy[1] + crop_y
        return (
            min(max(x1, crop_x), crop_x + crop_width),
            min(max(y1, crop_y), crop_y + crop_height),
            min(max(x2, crop_x), crop_x + crop_width),
            min(max(y2, crop_y), crop_y + crop_height),
        )


@dataclass(frozen=True)
class ModelOutputSpec:
    boxes_name: str = "boxes"
    scores_name: str = "scores"
    class_ids_name: str = "class_ids"
    box_format: str = "xyxy"
    coordinate_space: str = "input_pixels"
    contract_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CONTRACT_VERSION:
            raise ContractError(f"unsupported output contract: {self.contract_version}")
        if not all((self.boxes_name, self.scores_name, self.class_ids_name)):
            raise ContractError("all raw output names are required")
        if self.box_format != "xyxy" or self.coordinate_space != "input_pixels":
            raise ContractError("raw boxes must be xyxy coordinates in input pixels")


@dataclass(frozen=True)
class RawDetection:
    class_id: int
    confidence: float
    box_xyxy: Tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if self.class_id < 0:
            raise ContractError("class_id must be non-negative")
        if not 0.0 <= self.confidence <= 1.0:
            raise ContractError("confidence must be in [0, 1]")
        if len(self.box_xyxy) != 4:
            raise ContractError("box must contain four values")
        if self.box_xyxy[2] < self.box_xyxy[0] or self.box_xyxy[3] < self.box_xyxy[1]:
            raise ContractError("xyxy box corners are reversed")


@dataclass(frozen=True)
class RawModelOutput:
    detections: Tuple[RawDetection, ...]
    contract_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CONTRACT_VERSION:
            raise ContractError(f"unsupported raw model output: {self.contract_version}")


@dataclass(frozen=True)
class PostprocessingSpec:
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.5
    max_detections: int = 300
    class_aware_nms: bool = True
    contract_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.contract_version != CONTRACT_VERSION:
            raise ContractError(f"unsupported postprocessing contract: {self.contract_version}")
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ContractError("confidence threshold must be in [0, 1]")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ContractError("IoU threshold must be in [0, 1]")
        if self.max_detections <= 0:
            raise ContractError("max_detections must be positive")


@dataclass(frozen=True)
class Detection:
    source_id: str
    timestamp_ms: int
    class_id: int
    class_label: str
    confidence: float
    box_xyxy_source: Tuple[float, float, float, float]
    model_id: str
    model_version: str
    checkpoint_sha256: str
    schema_version: str = DETECTION_SCHEMA_VERSION

    def to_dict(self) -> Mapping[str, object]:
        return {
            "schema_version": self.schema_version,
            "source_id": self.source_id,
            "timestamp_ms": self.timestamp_ms,
            "class_id": self.class_id,
            "class_label": self.class_label,
            "confidence": self.confidence,
            "box_xyxy_source": list(self.box_xyxy_source),
            "model": {
                "id": self.model_id,
                "version": self.model_version,
                "checkpoint_sha256": self.checkpoint_sha256,
            },
        }
