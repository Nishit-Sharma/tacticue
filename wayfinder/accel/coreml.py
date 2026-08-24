from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence, Tuple

from ..artifacts import file_sha256, is_sha256, update_file_sha256
from ..extraction.contract import ContractError, Detection, Frame, RawDetection, RawModelOutput, Tensor, TensorSpec
from ..extraction.models import ModelManifest, UntrustedCheckpointError, postprocess_model_output
from ..vision_release import validate_ability_runtime_contract
from .report import peak_rss_bytes


COREML_ARTIFACT_SCHEMA_VERSION = "1.0"


class CoreMLUnavailable(RuntimeError):
    """The native Core ML path cannot run on this host."""


@dataclass(frozen=True)
class CoreMLArtifactManifest:
    artifact_sha256: str
    checkpoint_sha256: str
    model_id: str
    model_version: str
    class_labels: Tuple[str, ...]
    input_name: str
    boxes_name: str
    scores_name: str
    class_ids_name: str
    compute_precision: str
    provenance: str
    artifact_format: str = "mlprogram"
    contract_version: str = "1.0"
    schema_version: str = COREML_ARTIFACT_SCHEMA_VERSION

    @classmethod
    def from_artifact(
        cls, artifact: Path, metadata: Path | None = None
    ) -> "CoreMLArtifactManifest":
        metadata = metadata or Path(f"{artifact}.json")
        if not metadata.is_file():
            raise UntrustedCheckpointError(
                f"Core ML artifact metadata is missing: {metadata}"
            )
        try:
            value = json.loads(metadata.read_text(encoding="utf-8"))
            if not isinstance(value, Mapping):
                raise TypeError("metadata must be an object")
            labels = value["class_labels"]
            output = value["output"]
            if not isinstance(labels, Sequence) or isinstance(labels, (str, bytes)):
                raise TypeError("class_labels must be an array")
            if not isinstance(output, Mapping):
                raise TypeError("output must be an object")
            result = cls(
                schema_version=str(value["schema_version"]),
                artifact_format=str(value["artifact_format"]),
                artifact_sha256=str(value["artifact_sha256"]),
                contract_version=str(value["contract_version"]),
                checkpoint_sha256=str(value["checkpoint_sha256"]),
                model_id=str(value["model_id"]),
                model_version=str(value["model_version"]),
                class_labels=tuple(str(label) for label in labels),
                input_name=str(value["input_name"]),
                boxes_name=str(output["boxes_name"]),
                scores_name=str(output["scores_name"]),
                class_ids_name=str(output["class_ids_name"]),
                compute_precision=str(value["compute_precision"]),
                provenance=str(value["provenance"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise UntrustedCheckpointError(
                f"invalid Core ML artifact metadata: {exc}"
            ) from exc
        result.require_matches(artifact)
        return result

    def __post_init__(self) -> None:
        if self.schema_version != COREML_ARTIFACT_SCHEMA_VERSION:
            raise UntrustedCheckpointError(
                f"unsupported Core ML artifact metadata: {self.schema_version}"
            )
        if self.artifact_format != "mlprogram":
            raise UntrustedCheckpointError("Core ML artifact must be an ML Program")
        for digest in (self.artifact_sha256, self.checkpoint_sha256):
            if not is_sha256(digest):
                raise UntrustedCheckpointError("Core ML artifact hashes must be SHA-256 hex digests")
        if self.compute_precision not in {"float16", "float32"}:
            raise UntrustedCheckpointError("unsupported Core ML compute precision")
        if not all(
            value.strip()
            for value in (
                self.model_id,
                self.model_version,
                self.input_name,
                self.boxes_name,
                self.scores_name,
                self.class_ids_name,
                self.provenance,
            )
        ):
            raise UntrustedCheckpointError("Core ML artifact provenance and names are required")

    def require_matches(
        self, artifact: Path, manifest: ModelManifest | None = None
    ) -> None:
        if not artifact.exists():
            raise UntrustedCheckpointError(f"Core ML artifact is missing: {artifact}")
        if coreml_artifact_sha256(artifact) != self.artifact_sha256:
            raise UntrustedCheckpointError("Core ML artifact hash does not match metadata")
        if manifest is None:
            return
        expected = (
            self.contract_version == manifest.contract_version,
            self.checkpoint_sha256 == manifest.checkpoint_sha256,
            self.model_id == manifest.model_id,
            self.model_version == manifest.model_version,
            self.class_labels == manifest.class_labels,
            self.input_name == manifest.input.name,
            self.boxes_name == manifest.output.boxes_name,
            self.scores_name == manifest.output.scores_name,
            self.class_ids_name == manifest.output.class_ids_name,
        )
        if not all(expected):
            raise UntrustedCheckpointError(
                "Core ML artifact metadata does not match the reviewed model manifest"
            )


@dataclass(frozen=True)
class CoreMLRuntimeStats:
    backend: str
    optimized: bool
    device_placement_verified: bool
    compute_units: str
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    copies: int
    copy_count_scope: str
    peak_rss_bytes: int | None

    def to_dict(self) -> Mapping[str, object]:
        return asdict(self)


class CoreMLRunner:
    """Native ML Program adapter with the exact CPU reference postprocessing."""

    def __init__(
        self,
        manifest: ModelManifest,
        checkpoint: Path,
        artifact: Path,
        preprocess: Callable[[Frame, TensorSpec], Tensor],
        *,
        compute_units: str = "all",
        metadata: Path | None = None,
        predictor_factory: Callable[[Path, str], object] | None = None,
    ) -> None:
        manifest.require_reviewed(checkpoint)
        artifact_manifest = CoreMLArtifactManifest.from_artifact(artifact, metadata)
        artifact_manifest.require_matches(artifact, manifest)
        if compute_units not in {"all", "cpu_and_gpu", "cpu_and_ne", "cpu_only"}:
            raise ContractError(f"unknown Core ML compute unit selection: {compute_units}")
        self.manifest = manifest
        self.artifact_manifest = artifact_manifest
        self.preprocess = preprocess
        self.compute_units = compute_units
        self.native_runtime = predictor_factory is None
        self.predictor = (
            predictor_factory(artifact, compute_units)
            if predictor_factory
            else _load_coreml_model(artifact, compute_units)
        )
        self.last_stats: CoreMLRuntimeStats | None = None

    def run(self, frame: Frame) -> Tuple[Detection, ...]:
        started = time.perf_counter()
        tensor = self.preprocess(frame, self.manifest.input)
        preprocessed = time.perf_counter()
        if tensor.spec != self.manifest.input:
            raise ContractError("preprocessor returned a tensor that does not match the manifest")
        prediction = self.predictor.predict({self.manifest.input.name: tensor.data})
        inferred = time.perf_counter()
        raw = _raw_output_from_prediction(prediction, self.manifest)
        detections = postprocess_model_output(self.manifest, frame, tensor, raw)
        finished = time.perf_counter()
        self.last_stats = CoreMLRuntimeStats(
            backend=(
                "coreml-mlprogram" if self.native_runtime else "coreml-adapter-test-double"
            ),
            optimized=self.native_runtime and self.compute_units != "cpu_only",
            device_placement_verified=False,
            compute_units=self.compute_units,
            preprocess_ms=(preprocessed - started) * 1_000,
            inference_ms=(inferred - preprocessed) * 1_000,
            postprocess_ms=(finished - inferred) * 1_000,
            copies=frame.copy_count + tensor.copy_count,
            copy_count_scope="caller-visible frame and preprocessing copies",
            peak_rss_bytes=peak_rss_bytes(),
        )
        return detections


def _load_coreml_model(artifact: Path, compute_units: str):
    if platform.system() != "Darwin":
        raise CoreMLUnavailable("Core ML runtime is only available on macOS")
    try:
        import coremltools as ct
    except ImportError as exc:
        raise CoreMLUnavailable("coremltools is not installed") from exc
    units = {
        "all": ct.ComputeUnit.ALL,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
    }
    model = ct.models.MLModel(str(artifact), compute_units=units[compute_units])
    if model.get_spec().WhichOneof("Type") != "mlProgram":
        raise CoreMLUnavailable("loaded Core ML artifact is not an ML Program")
    return model


def _raw_output_from_prediction(
    prediction: Mapping[str, object], manifest: ModelManifest
) -> RawModelOutput:
    try:
        boxes = _rows(prediction[manifest.output.boxes_name], width=4)
        scores = _values(prediction[manifest.output.scores_name])
        class_ids = _values(prediction[manifest.output.class_ids_name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError(f"invalid Core ML output: {exc}") from exc
    if not len(boxes) == len(scores) == len(class_ids):
        raise ContractError(
            "invalid Core ML output: boxes, scores, and class_ids lengths differ"
        )
    return RawModelOutput(
        tuple(
            RawDetection(
                _class_id(class_id),
                float(score),
                tuple(float(item) for item in box),
            )
            for box, score, class_id in zip(boxes, scores, class_ids)
        )
    )


def _class_id(value: object) -> int:
    number = float(value)
    if not math.isfinite(number) or not number.is_integer():
        raise ContractError(f"invalid Core ML class_id: {value}")
    return int(number)


def _tolist(value: object):
    return value.tolist() if hasattr(value, "tolist") else value


def _values(value: object) -> list[object]:
    result = _tolist(value)
    if isinstance(result, tuple):
        result = list(result)
    if not isinstance(result, list):
        raise TypeError("output is not an array")
    if len(result) == 1 and isinstance(result[0], (list, tuple)):
        result = list(result[0])
    if any(isinstance(item, (list, tuple)) for item in result):
        raise TypeError("output has an unexpected rank")
    return result


def _rows(value: object, *, width: int) -> list[list[object]]:
    result = _tolist(value)
    if isinstance(result, tuple):
        result = list(result)
    if not isinstance(result, list):
        raise TypeError("boxes output is not an array")
    if (
        len(result) == 1
        and isinstance(result[0], (list, tuple))
        and result[0]
        and isinstance(result[0][0], (list, tuple))
    ):
        result = list(result[0])
    rows = [list(row) for row in result if isinstance(row, (list, tuple))]
    if len(rows) != len(result) or any(len(row) != width for row in rows):
        raise TypeError(f"boxes output must have shape [N, {width}]")
    return rows


def coreml_artifact_sha256(artifact: Path) -> str:
    digest = hashlib.sha256()
    if artifact.is_file():
        return file_sha256(artifact)
    if not artifact.is_dir():
        raise UntrustedCheckpointError(f"Core ML artifact is missing: {artifact}")
    for child in sorted(path for path in artifact.rglob("*") if path.is_file()):
        if child.is_symlink():
            raise UntrustedCheckpointError("Core ML artifacts may not contain symlinks")
        digest.update(child.relative_to(artifact).as_posix().encode("utf-8"))
        update_file_sha256(digest, child)
    return digest.hexdigest()


def write_coreml_artifact_manifest(
    artifact: Path,
    manifest: ModelManifest,
    *,
    provenance: str,
    compute_precision: str = "float16",
    metadata: Path | None = None,
) -> Path:
    result = CoreMLArtifactManifest(
        artifact_sha256=coreml_artifact_sha256(artifact),
        checkpoint_sha256=manifest.checkpoint_sha256,
        model_id=manifest.model_id,
        model_version=manifest.model_version,
        class_labels=manifest.class_labels,
        input_name=manifest.input.name,
        boxes_name=manifest.output.boxes_name,
        scores_name=manifest.output.scores_name,
        class_ids_name=manifest.output.class_ids_name,
        compute_precision=compute_precision,
        provenance=provenance,
        contract_version=manifest.contract_version,
    )
    destination = metadata or Path(f"{artifact}.json")
    payload = asdict(result)
    payload["class_labels"] = list(result.class_labels)
    payload["output"] = {
        "boxes_name": payload.pop("boxes_name"),
        "scores_name": payload.pop("scores_name"),
        "class_ids_name": payload.pop("class_ids_name"),
    }
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination


def write_coreml_classifier_artifact_manifest(
    artifact: Path,
    *,
    checkpoint_sha256: str,
    model_id: str,
    model_version: str,
    runtime_contract: Mapping[str, object],
    provenance: str,
    review_status: str,
    compute_precision: str = "float16",
    metadata: Path | None = None,
) -> Path:
    """Write the fixed-ROI logits metadata consumed by the M5 benchmark."""

    runtime = validate_ability_runtime_contract(runtime_contract)
    if (
        not is_sha256(checkpoint_sha256)
        or not model_id.strip()
        or not model_version.strip()
        or not provenance.strip()
        or review_status not in {"unreviewed", "reviewed"}
        or compute_precision not in {"float16", "float32"}
    ):
        raise UntrustedCheckpointError("invalid fixed-ROI Core ML artifact metadata")
    destination = metadata or Path(f"{artifact}.json")
    destination.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "review_status": review_status,
                "artifact_format": "mlprogram",
                "artifact_sha256": coreml_artifact_sha256(artifact),
                "checkpoint_sha256": checkpoint_sha256,
                "model_id": model_id,
                "model_version": model_version,
                "provider": "coreml-mlprogram",
                "precision": "fp16" if compute_precision == "float16" else "fp32",
                "runtime_contract": runtime,
                "provenance": provenance,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination


def pytorch_fallback_backend() -> str:
    """Name the available correctness fallback without calling it optimized."""

    try:
        import torch
    except ImportError:
        return "pytorch-cpu-fallback-unavailable"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if platform.system() == "Darwin" and mps is not None and mps.is_available():
        return "pytorch-mps-fallback"
    return "pytorch-cpu-fallback"
