from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Tuple

from ..artifacts import is_sha256
from .contract import ContractError, CoverageState, Frame


LAYOUT_SCHEMA_VERSION = "1.0"
DEFAULT_LAYOUTS = Path(__file__).parents[2] / "data" / "vision" / "layouts.json"


@dataclass(frozen=True)
class NormalizedROI:
    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        values = (self.x, self.y, self.width, self.height)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values
        ):
            raise ContractError("normalized ROI values must be finite numbers")
        if self.x < 0 or self.y < 0 or self.width <= 0 or self.height <= 0:
            raise ContractError(
                "normalized ROI must have a non-negative origin and positive size"
            )
        if self.x + self.width > 1 or self.y + self.height > 1:
            raise ContractError("normalized ROI must fit inside the unit frame")

    def to_pixels(
        self, frame_width: int, frame_height: int
    ) -> Tuple[int, int, int, int]:
        if frame_width <= 0 or frame_height <= 0:
            raise ContractError("frame dimensions must be positive")
        x1 = min(frame_width - 1, max(0, math.floor(self.x * frame_width)))
        y1 = min(frame_height - 1, max(0, math.floor(self.y * frame_height)))
        x2 = min(
            frame_width, max(x1 + 1, math.ceil((self.x + self.width) * frame_width))
        )
        y2 = min(
            frame_height,
            max(y1 + 1, math.ceil((self.y + self.height) * frame_height)),
        )
        return x1, y1, x2 - x1, y2 - y1


LABEL_LANGUAGES = ("en-US", "zh-Hans")


@dataclass(frozen=True)
class LayoutRegion:
    name: str
    roi: NormalizedROI

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ContractError("layout region name is required")


@dataclass(frozen=True)
class LayoutProfile:
    layout_id: str
    layout_version: str
    package_id: str
    width: int
    height: int
    source_sha256: Tuple[str, ...]
    regions: Tuple[LayoutRegion, ...]
    source_only: bool = False
    side_colors: Tuple[Tuple[str, str], ...] = ()
    # How much the killfeed is enlarged before its names are read.
    killfeed_scale: float = 1.0
    # The language of the Round label.
    label_language: str = "en-US"

    def __post_init__(self) -> None:
        if not math.isfinite(self.killfeed_scale) or not 1 <= self.killfeed_scale <= 4:
            raise ContractError("layout killfeed_scale must be between 1 and 4")
        if self.label_language not in LABEL_LANGUAGES:
            raise ContractError(f"layout label_language must be one of {', '.join(LABEL_LANGUAGES)}")
        if self.side_colors and (
            {side for side, _color in self.side_colors} != {"attack", "defense"}
            or {color for _side, color in self.side_colors} != {"red", "green"}
        ):
            raise ContractError("layout side colors must give attack and defense one color each")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (self.layout_id, self.layout_version, self.package_id)
        ):
            raise ContractError("layout id, version, and package are required")
        if (
            isinstance(self.width, bool)
            or isinstance(self.height, bool)
            or not isinstance(self.width, int)
            or not isinstance(self.height, int)
            or self.width <= 0
            or self.height <= 0
        ):
            raise ContractError("layout dimensions must be positive")
        if not self.regions or len({region.name for region in self.regions}) != len(
            self.regions
        ):
            raise ContractError("layout regions must be non-empty and unique")
        if type(self.source_only) is not bool or (self.source_only and not self.source_sha256):
            raise ContractError("source-only layout requires explicit source hashes")
        for digest in self.source_sha256:
            if not is_sha256(digest):
                raise ContractError("layout source_sha256 values must be SHA-256 digests")

    def region(self, name: str, slot: int | None = None) -> LayoutRegion:
        if slot is not None and (
            isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < 10
        ):
            raise ContractError("layout slot must be between 0 and 9")
        key = f"{name}:{slot}" if slot is not None else name
        try:
            return next(region for region in self.regions if region.name == key)
        except StopIteration as error:
            raise ContractError(f"layout {self.layout_id} has no reviewed region {key}") from error


@dataclass(frozen=True)
class LayoutRegistry:
    layouts: Tuple[LayoutProfile, ...]
    schema_version: str = LAYOUT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != LAYOUT_SCHEMA_VERSION:
            raise ContractError(f"unsupported layout registry: {self.schema_version}")
        ids = [layout.layout_id for layout in self.layouts]
        if not self.layouts or len(set(ids)) != len(ids):
            raise ContractError("layout ids must be non-empty and unique")
        sources = [digest for layout in self.layouts for digest in layout.source_sha256]
        if len(set(sources)) != len(sources):
            raise ContractError("a reviewed source cannot identify multiple layouts")


@dataclass(frozen=True)
class LayoutMatch:
    layout: LayoutProfile | None
    coverage: CoverageState
    reason: str


@dataclass(frozen=True)
class Crop:
    region: str
    source_xywh: Tuple[int, int, int, int]
    pixels: Any = field(repr=False, compare=False)
    pixel_format: str = "bgr24"


def load_layout_registry(path: str | Path = DEFAULT_LAYOUTS) -> LayoutRegistry:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise TypeError("root must be an object")
        if payload.get("schema_version") != LAYOUT_SCHEMA_VERSION:
            raise ContractError(
                f"unsupported layout registry: {payload.get('schema_version')}"
            )
        raw_layouts = payload["layouts"]
        if not isinstance(raw_layouts, list):
            raise TypeError("layouts must be an array")
        layouts = tuple(_load_profile(value) for value in raw_layouts)
        return LayoutRegistry(layouts, str(payload["schema_version"]))
    except ContractError:
        raise
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ContractError(f"invalid layout registry: {error}") from error


@lru_cache(maxsize=1)
def default_layout_registry() -> LayoutRegistry:
    return load_layout_registry()


def identify_layout(
    frame: Frame,
    *,
    registry: LayoutRegistry | None = None,
    package_id: str | None = None,
    coverage: CoverageState = CoverageState.UNKNOWN_LAYOUT,
) -> LayoutMatch:
    """Resolve only reviewed source/package bindings; geometry alone is never identity."""

    try:
        coverage = CoverageState(coverage)
    except (TypeError, ValueError) as error:
        raise ContractError(f"unknown coverage state: {coverage}") from error
    if coverage != CoverageState.VISIBLE:
        return LayoutMatch(None, coverage, f"broadcast coverage is {coverage.value}")
    registry = registry or default_layout_registry()
    matches = tuple(
        layout
        for layout in registry.layouts
        if layout.width == frame.width
        and layout.height == frame.height
        and (
            frame.source_id in layout.source_sha256
            or (not layout.source_only and package_id is not None and package_id == layout.package_id)
        )
    )
    if len(matches) != 1:
        return LayoutMatch(
            None, CoverageState.UNKNOWN_LAYOUT, "no unique reviewed layout match"
        )
    return LayoutMatch(matches[0], CoverageState.VISIBLE,
        "source-bound candidate layout match" if matches[0].layout_version.startswith("candidate-") else "reviewed layout match")


def crop_region(
    frame: Frame, layout: LayoutProfile, region: str, slot: int | None = None
) -> Crop:
    if (frame.width, frame.height) != (layout.width, layout.height):
        raise ContractError("frame dimensions do not match the reviewed layout")
    frame_pixels = frame_pixel_array(frame)
    frame_shape = getattr(frame_pixels, "shape", ())
    if len(frame_shape) < 2 or tuple(frame_shape[:2]) != (frame.height, frame.width):
        raise ContractError("frame pixel dimensions do not match frame metadata")
    reviewed = layout.region(region, slot)
    x, y, width, height = reviewed.roi.to_pixels(frame.width, frame.height)
    try:
        pixels = frame_pixels[y : y + height, x : x + width]
    except (IndexError, TypeError) as error:
        raise ContractError(
            "frame pixels do not support two-dimensional cropping"
        ) from error
    shape = getattr(pixels, "shape", ())
    if tuple(shape[:2]) != (height, width):
        raise ContractError("cropped pixel dimensions do not match the reviewed ROI")
    return Crop(reviewed.name, (x, y, width, height), pixels, frame.pixel_format)


def frame_pixel_array(frame: Frame) -> Any:
    pixels = frame.pixels
    if not isinstance(pixels, memoryview):
        return pixels
    try:
        import numpy as np

        if pixels.itemsize != 1:
            raise ValueError("raw frame samples must be bytes")
        if pixels.ndim == 3:
            array = np.asarray(pixels)
            if array.shape != (frame.height, frame.width, 3):
                raise ValueError("raw frame shape does not match metadata")
            return array
        if pixels.ndim == 2:
            rows = np.asarray(pixels)
            if rows.shape[0] != frame.height or rows.shape[1] < frame.width * 3:
                raise ValueError("raw frame stride does not match metadata")
        elif pixels.ndim == 1 and pixels.nbytes % frame.height == 0:
            row_stride = pixels.nbytes // frame.height
            if row_stride < frame.width * 3:
                raise ValueError("raw frame stride does not match metadata")
            rows = np.frombuffer(pixels, dtype=np.uint8).reshape(frame.height, row_stride)
        else:
            raise ValueError("raw frame buffer does not have one row stride per frame row")
        return rows[:, : frame.width * 3].reshape(frame.height, frame.width, 3)
    except (BufferError, ImportError, TypeError, ValueError) as error:
        raise ContractError("raw frame pixels do not match frame metadata") from error


def _load_profile(value: object) -> LayoutProfile:
    if not isinstance(value, Mapping):
        raise TypeError("layout must be an object")
    raw_regions = value["regions"]
    raw_sources = value.get("source_sha256", ())
    if not isinstance(raw_regions, Mapping):
        raise TypeError("layout regions must be an object")
    if not isinstance(raw_sources, list) or any(
        not isinstance(item, str) for item in raw_sources
    ):
        raise TypeError("layout source_sha256 must be an array")
    width = value["width"]
    height = value["height"]
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
    ):
        raise TypeError("layout width and height must be integers")
    regions = []
    for name, coordinates in raw_regions.items():
        if (
            not isinstance(name, str)
            or not isinstance(coordinates, list)
            or len(coordinates) != 4
            or any(
                isinstance(item, bool) or not isinstance(item, (int, float))
                for item in coordinates
            )
        ):
            raise TypeError(
                "layout regions must map names to four normalized coordinates"
            )
        regions.append(
            LayoutRegion(name, NormalizedROI(*(float(item) for item in coordinates)))
        )
    return LayoutProfile(
        _required_text(value, "layout_id"),
        _required_text(value, "layout_version"),
        _required_text(value, "package_id"),
        width,
        height,
        tuple(raw_sources),
        tuple(regions),
        value.get("source_only", False),
        tuple(sorted(dict(value.get("side_colors", {})).items())),
        float(value.get("killfeed_scale", 1.0)),
        value.get("label_language", "en-US"),
    )


def _required_text(value: Mapping[str, object], key: str) -> str:
    item = value[key]
    if not isinstance(item, str) or not item.strip():
        raise TypeError(f"layout {key} must be non-empty text")
    return item
