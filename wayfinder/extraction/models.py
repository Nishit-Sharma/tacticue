from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence, Tuple

from .contract import (
    CONTRACT_VERSION,
    ContractError,
    Detection,
    Frame,
    ModelOutputSpec,
    PostprocessingSpec,
    RawDetection,
    RawModelOutput,
    Tensor,
    TensorSpec,
)


class UntrustedCheckpointError(ContractError):
    """A checkpoint cannot safely produce named detections."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _float32(value: float) -> float:
    return struct.unpack("!f", struct.pack("!f", float(value)))[0]


@dataclass(frozen=True)
class ModelManifest:
    model_id: str
    model_version: str
    checkpoint_sha256: str
    task: str
    class_labels: Tuple[str, ...]
    provenance: str
    review_status: str
    input: TensorSpec
    output: ModelOutputSpec
    postprocessing: PostprocessingSpec
    contract_version: str = CONTRACT_VERSION

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "ModelManifest":
        try:
            input_value = value["input"]
            output_value = value["output"]
            post_value = value["postprocessing"]
            labels_value = value["class_labels"]
            if not isinstance(input_value, Mapping):
                raise TypeError("input must be an object")
            if not isinstance(output_value, Mapping):
                raise TypeError("output must be an object")
            if not isinstance(post_value, Mapping):
                raise TypeError("postprocessing must be an object")
            if not isinstance(labels_value, (list, tuple)):
                raise TypeError("class_labels must be an array")
            if not isinstance(post_value.get("class_aware_nms", True), bool):
                raise TypeError("class_aware_nms must be a boolean")
            return cls(
                contract_version=str(value["contract_version"]),
                model_id=str(value["model_id"]),
                model_version=str(value["model_version"]),
                checkpoint_sha256=str(value["checkpoint_sha256"]).lower(),
                task=str(value["task"]),
                class_labels=tuple(str(label) for label in labels_value),
                provenance=str(value["provenance"]),
                review_status=str(value["review_status"]),
                input=TensorSpec(
                    name=str(input_value["name"]),
                    shape=tuple(int(item) for item in input_value["shape"]),
                    dtype=str(input_value.get("dtype", "float32")),
                    layout=str(input_value.get("layout", "NCHW")),
                    channel_order=str(input_value.get("channel_order", "RGB")),
                    value_range=tuple(float(item) for item in input_value.get("value_range", (0, 1))),
                    resize_rule=str(input_value.get("resize_rule", "letterbox")),
                    interpolation=str(input_value.get("interpolation", "bilinear")),
                ),
                output=ModelOutputSpec(
                    boxes_name=str(output_value.get("boxes_name", "boxes")),
                    scores_name=str(output_value.get("scores_name", "scores")),
                    class_ids_name=str(output_value.get("class_ids_name", "class_ids")),
                    box_format=str(output_value.get("box_format", "xyxy")),
                    coordinate_space=str(output_value.get("coordinate_space", "input_pixels")),
                ),
                postprocessing=PostprocessingSpec(
                    confidence_threshold=float(post_value.get("confidence_threshold", 0.5)),
                    iou_threshold=float(post_value.get("iou_threshold", 0.5)),
                    max_detections=int(post_value.get("max_detections", 300)),
                    class_aware_nms=post_value.get("class_aware_nms", True),
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise UntrustedCheckpointError(f"invalid checkpoint metadata: {exc}") from exc

    @classmethod
    def from_checkpoint(cls, checkpoint: Path, metadata: Path | None = None) -> "ModelManifest":
        metadata = metadata or checkpoint.with_suffix(checkpoint.suffix + ".json")
        if not metadata.is_file():
            raise UntrustedCheckpointError(
                f"checkpoint metadata is missing: {metadata}; candidate checkpoints are not runnable"
            )
        try:
            value = json.loads(metadata.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise UntrustedCheckpointError(f"checkpoint metadata is unreadable: {metadata}") from exc
        if not isinstance(value, Mapping):
            raise UntrustedCheckpointError("checkpoint metadata must be a JSON object")
        manifest = cls.from_mapping(value)
        manifest.require_reviewed(checkpoint)
        return manifest

    def __post_init__(self) -> None:
        if self.contract_version != CONTRACT_VERSION:
            raise UntrustedCheckpointError(f"unsupported model contract: {self.contract_version}")
        if not self.model_id or not self.model_version or not self.task:
            raise UntrustedCheckpointError("model id, version, and task are required")
        if len(self.checkpoint_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.checkpoint_sha256.lower()
        ):
            raise UntrustedCheckpointError("checkpoint_sha256 must be a SHA-256 hex digest")
        if len(set(self.class_labels)) != len(self.class_labels):
            raise UntrustedCheckpointError("class labels must be unique")

    def require_reviewed(self, checkpoint: Path) -> None:
        if self.review_status != "reviewed":
            raise UntrustedCheckpointError("checkpoint review_status must be 'reviewed'")
        if not self.provenance.strip():
            raise UntrustedCheckpointError("checkpoint provenance is required")
        if not self.class_labels or any(not label.strip() for label in self.class_labels):
            raise UntrustedCheckpointError("reviewed class labels are required")
        if not checkpoint.is_file():
            raise UntrustedCheckpointError(f"checkpoint is missing: {checkpoint}")
        if _sha256(checkpoint) != self.checkpoint_sha256.lower():
            raise UntrustedCheckpointError("checkpoint hash does not match metadata")


class CPUFP32Runner:
    """Dependency-neutral CPU reference around a reviewed model callable."""

    def __init__(
        self,
        manifest: ModelManifest,
        checkpoint: Path,
        preprocess: Callable[[Frame, TensorSpec], Tensor],
        infer: Callable[[object], RawModelOutput],
    ) -> None:
        manifest.require_reviewed(checkpoint)
        self.manifest = manifest
        self.preprocess = preprocess
        self.infer = infer

    def run(self, frame: Frame) -> Tuple[Detection, ...]:
        tensor = self.preprocess(frame, self.manifest.input)
        if tensor.spec != self.manifest.input:
            raise ContractError("preprocessor returned a tensor that does not match the manifest")
        raw = self.infer(tensor.data)
        if not isinstance(raw, RawModelOutput):
            raise ContractError("model must return RawModelOutput")
        return postprocess_model_output(self.manifest, frame, tensor, raw)


def postprocess_model_output(
    manifest: ModelManifest,
    frame: Frame,
    tensor: Tensor,
    raw: RawModelOutput,
) -> Tuple[Detection, ...]:
    """Apply the shared, deterministic CPU FP32 output contract to any backend."""

    if tensor.spec != manifest.input:
        raise ContractError("preprocessor returned a tensor that does not match the manifest")
    if not isinstance(raw, RawModelOutput):
        raise ContractError("model must return RawModelOutput")
    unknown_ids = sorted(
        {item.class_id for item in raw.detections if item.class_id >= len(manifest.class_labels)}
    )
    if unknown_ids:
        raise UntrustedCheckpointError(
            f"model emitted unknown class ids {unknown_ids}; refusing invented labels"
        )
    candidates = tuple(
        RawDetection(
            class_id=item.class_id,
            confidence=_float32(item.confidence),
            box_xyxy=tuple(_float32(value) for value in item.box_xyxy),
        )
        for item in raw.detections
        if _float32(item.confidence) >= manifest.postprocessing.confidence_threshold
    )
    kept = _non_maximum_suppression(candidates, manifest.postprocessing)
    detections = []
    for item in kept:
        detections.append(
            Detection(
                source_id=frame.source_id,
                timestamp_ms=frame.timestamp_ms,
                class_id=item.class_id,
                class_label=manifest.class_labels[item.class_id],
                confidence=item.confidence,
                box_xyxy_source=tensor.source_box(item.box_xyxy, frame),
                model_id=manifest.model_id,
                model_version=manifest.model_version,
                checkpoint_sha256=manifest.checkpoint_sha256,
            )
        )
    return tuple(detections)


# Backwards-compatible name used by the NVIDIA adapter; both paths share one implementation.
postprocess_detections = postprocess_model_output


def _iou(left: RawDetection, right: RawDetection) -> float:
    x1 = max(left.box_xyxy[0], right.box_xyxy[0])
    y1 = max(left.box_xyxy[1], right.box_xyxy[1])
    x2 = min(left.box_xyxy[2], right.box_xyxy[2])
    y2 = min(left.box_xyxy[3], right.box_xyxy[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left.box_xyxy[2] - left.box_xyxy[0]) * max(
        0.0, left.box_xyxy[3] - left.box_xyxy[1]
    )
    right_area = max(0.0, right.box_xyxy[2] - right.box_xyxy[0]) * max(
        0.0, right.box_xyxy[3] - right.box_xyxy[1]
    )
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def _non_maximum_suppression(
    candidates: Sequence[RawDetection], spec: PostprocessingSpec
) -> Tuple[RawDetection, ...]:
    ordered = sorted(
        candidates,
        key=lambda item: (
            -item.confidence,
            item.class_id,
            item.box_xyxy,
        ),
    )
    kept = []
    for candidate in ordered:
        if any(
            (not spec.class_aware_nms or candidate.class_id == prior.class_id)
            and _iou(candidate, prior) > spec.iou_threshold
            for prior in kept
        ):
            continue
        kept.append(candidate)
        if len(kept) == spec.max_detections:
            break
    return tuple(kept)
