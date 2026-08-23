from __future__ import annotations

import hashlib
import importlib
import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence, Tuple

from ..extraction.contract import ContractError, Detection, Frame, RawDetection, RawModelOutput, Tensor
from ..extraction.models import ModelManifest, postprocess_detections


ARTIFACT_VERSION = "1.0"
TENSORRT_PROVIDER = "TensorrtExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"
_NVIDIA_PROVIDERS = frozenset((TENSORRT_PROVIDER, CUDA_PROVIDER))


class NvidiaError(ContractError):
    """An NVIDIA artifact or runtime would violate the shared model contract."""


class NvidiaHardwareGate(NvidiaError):
    """The NVIDIA-only verification gate cannot run on this host."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class NvidiaArtifact:
    artifact_version: str
    contract_version: str
    model_id: str
    model_version: str
    checkpoint_sha256: str
    onnx_sha256: str
    opset: int
    input_name: str
    output_names: Tuple[str, str, str]

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "NvidiaArtifact":
        try:
            output_names = value["output_names"]
            if not isinstance(output_names, (list, tuple)) or len(output_names) != 3:
                raise TypeError("output_names must contain boxes, scores, and class ids")
            artifact = cls(
                artifact_version=str(value["artifact_version"]),
                contract_version=str(value["contract_version"]),
                model_id=str(value["model_id"]),
                model_version=str(value["model_version"]),
                checkpoint_sha256=str(value["checkpoint_sha256"]).lower(),
                onnx_sha256=str(value["onnx_sha256"]).lower(),
                opset=int(value["opset"]),
                input_name=str(value["input_name"]),
                output_names=tuple(str(name) for name in output_names),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise NvidiaError(f"invalid ONNX artifact manifest: {exc}") from exc
        if artifact.artifact_version != ARTIFACT_VERSION:
            raise NvidiaError(f"unsupported ONNX artifact manifest: {artifact.artifact_version}")
        if artifact.opset < 17:
            raise NvidiaError("ONNX opset 17 or newer is required")
        for name, digest in (
            ("checkpoint_sha256", artifact.checkpoint_sha256),
            ("onnx_sha256", artifact.onnx_sha256),
        ):
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise NvidiaError(f"{name} must be a SHA-256 digest")
        if not artifact.input_name or any(not name for name in artifact.output_names):
            raise NvidiaError("artifact input and output names are required")
        return artifact

    @classmethod
    def load(
        cls,
        onnx_path: Path,
        manifest: ModelManifest,
        checkpoint: Path,
        artifact_path: Path | None = None,
    ) -> "NvidiaArtifact":
        manifest.require_reviewed(checkpoint)
        if not onnx_path.is_file():
            raise NvidiaError(f"ONNX artifact is missing: {onnx_path}")
        sidecar = artifact_path or onnx_path.with_suffix(onnx_path.suffix + ".json")
        try:
            value = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise NvidiaError(f"ONNX artifact manifest is unreadable: {sidecar}") from exc
        if not isinstance(value, Mapping):
            raise NvidiaError("ONNX artifact manifest must be a JSON object")
        artifact = cls.from_mapping(value)
        expected_outputs = (
            manifest.output.boxes_name,
            manifest.output.scores_name,
            manifest.output.class_ids_name,
        )
        if (
            artifact.contract_version != manifest.contract_version
            or artifact.model_id != manifest.model_id
            or artifact.model_version != manifest.model_version
            or artifact.checkpoint_sha256 != manifest.checkpoint_sha256
            or artifact.input_name != manifest.input.name
            or artifact.output_names != expected_outputs
        ):
            raise NvidiaError("ONNX artifact does not match the reviewed checkpoint manifest")
        if _sha256(onnx_path) != artifact.onnx_sha256:
            raise NvidiaError("ONNX artifact hash does not match its manifest")
        return artifact

    def to_dict(self) -> Mapping[str, object]:
        value = asdict(self)
        value["output_names"] = list(self.output_names)
        return value


@dataclass(frozen=True)
class ProviderSelection:
    providers: Tuple[str, ...]
    backend: str
    optimized: bool
    hardware_gate: str | None = None


def select_nvidia_providers(
    available: Sequence[str], requested: Sequence[str] | None = None
) -> ProviderSelection:
    """Select only the reviewed TensorRT -> CUDA execution order."""

    available_set = set(available)
    if requested is not None:
        unknown = set(requested) - _NVIDIA_PROVIDERS
        if unknown:
            raise NvidiaError(f"unknown NVIDIA execution providers: {sorted(unknown)}")
        unavailable = set(requested) - available_set
        if unavailable:
            raise NvidiaHardwareGate(f"requested NVIDIA providers are unavailable: {sorted(unavailable)}")
        if tuple(requested) not in ((TENSORRT_PROVIDER, CUDA_PROVIDER), (CUDA_PROVIDER,)):
            raise NvidiaError("providers must be TensorRT with CUDA fallback, or CUDA only")
        if tuple(requested) == (CUDA_PROVIDER,):
            return ProviderSelection(
                (CUDA_PROVIDER,),
                "cuda_fallback",
                False,
                "TensorRT provider was not selected; CUDA correctness fallback only",
            )
        return ProviderSelection((TENSORRT_PROVIDER, CUDA_PROVIDER), "tensorrt_cuda", True)

    if TENSORRT_PROVIDER in available_set:
        if CUDA_PROVIDER not in available_set:
            raise NvidiaHardwareGate("TensorRT is present without the required CUDA fallback")
        return ProviderSelection((TENSORRT_PROVIDER, CUDA_PROVIDER), "tensorrt_cuda", True)
    if CUDA_PROVIDER in available_set:
        return ProviderSelection(
            (CUDA_PROVIDER,),
            "cuda_fallback",
            False,
            "TensorRT provider unavailable; CUDA correctness fallback only",
        )
    return ProviderSelection(
        (),
        "unverified",
        False,
        "NVIDIA hardware/providers were not exercised on this host",
    )


@dataclass(frozen=True)
class NVDECReport:
    verified: bool
    latency_ms: float
    detail: str


def probe_nvdec(
    source: Path,
    *,
    ffmpeg: str = "ffmpeg",
    run: Callable[..., object] = subprocess.run,
    clock: Callable[[], int] = time.perf_counter_ns,
) -> NVDECReport:
    """Decode one local frame into a CUDA surface without a host download."""

    if not source.is_file():
        raise NvidiaError(f"NVDEC probe source is not a local file: {source}")
    started = clock()
    try:
        completed = run(
            [
                ffmpeg,
                "-v",
                "error",
                "-hwaccel",
                "cuda",
                "-hwaccel_output_format",
                "cuda",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-frames:v",
                "1",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return NVDECReport(False, (clock() - started) / 1_000_000, str(exc))
    latency_ms = (clock() - started) / 1_000_000
    if completed.returncode == 0:
        return NVDECReport(True, latency_ms, "NVDEC CUDA-surface decode verified")
    detail = (completed.stderr or completed.stdout or "NVDEC probe failed").strip()
    return NVDECReport(False, latency_ms, detail[-500:])


@dataclass(frozen=True)
class NvidiaRunReport:
    backend: str
    providers: Tuple[str, ...]
    optimized: bool
    hardware_verified: bool
    device_input: bool
    decode_backend: str
    copy_count: int
    latency_ms: float
    memory_before_bytes: int | None
    memory_after_bytes: int | None
    hardware_gate: str | None


def _nvidia_memory_bytes() -> int | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode:
        return None
    try:
        return sum(int(row.strip()) for row in result.stdout.splitlines() if row.strip()) * 1024 * 1024
    except ValueError:
        return None


def _raw_output(artifact: NvidiaArtifact, outputs: Sequence[object]) -> RawModelOutput:
    if len(outputs) != 3:
        raise NvidiaError(f"expected three ONNX outputs, received {len(outputs)}")
    values = [output.tolist() if hasattr(output, "tolist") else output for output in outputs]
    boxes, scores, class_ids = values
    while isinstance(boxes, (list, tuple)) and len(boxes) == 1 and boxes and isinstance(boxes[0], (list, tuple)) and boxes[0] and isinstance(boxes[0][0], (list, tuple)):
        boxes = boxes[0]
    while isinstance(scores, (list, tuple)) and len(scores) == 1 and scores and isinstance(scores[0], (list, tuple)):
        scores = scores[0]
    while isinstance(class_ids, (list, tuple)) and len(class_ids) == 1 and class_ids and isinstance(class_ids[0], (list, tuple)):
        class_ids = class_ids[0]
    if not isinstance(boxes, (list, tuple)) or not isinstance(scores, (list, tuple)) or not isinstance(class_ids, (list, tuple)):
        raise NvidiaError("ONNX outputs must be arrays")
    if len(boxes) != len(scores) or len(boxes) != len(class_ids):
        raise NvidiaError("ONNX boxes, scores, and class ids have different lengths")
    detections = []
    for index, (box, score, class_id) in enumerate(zip(boxes, scores, class_ids)):
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise NvidiaError(f"{artifact.output_names[0]}[{index}] must be an xyxy box")
        numeric_id = float(class_id)
        if not math.isfinite(numeric_id) or not numeric_id.is_integer():
            raise NvidiaError(f"{artifact.output_names[2]}[{index}] must be an integer")
        detections.append(RawDetection(int(numeric_id), float(score), tuple(float(value) for value in box)))
    return RawModelOutput(tuple(detections))


class ONNXRuntimeRunner:
    """Run a validated artifact for CPU parity or on the strict NVIDIA provider path."""

    def __init__(
        self,
        manifest: ModelManifest,
        checkpoint: Path,
        artifact: NvidiaArtifact,
        preprocess: Callable[[Frame, object], Tensor],
        session: object,
        selection: ProviderSelection,
        *,
        nvdec: NVDECReport | None = None,
        clock: Callable[[], int] = time.perf_counter_ns,
        memory_probe: Callable[[], int | None] = _nvidia_memory_bytes,
    ) -> None:
        manifest.require_reviewed(checkpoint)
        if artifact.checkpoint_sha256 != manifest.checkpoint_sha256:
            raise NvidiaError("runner artifact does not match the reviewed checkpoint")
        session_providers = tuple(session.get_providers())
        if selection.providers and session_providers[: len(selection.providers)] != selection.providers:
            raise NvidiaError(
                f"runtime activated unexpected providers: {session_providers}; expected {selection.providers}"
            )
        self.manifest = manifest
        self.artifact = artifact
        self.preprocess = preprocess
        self.session = session
        self.selection = selection
        self.nvdec = nvdec
        self.clock = clock
        self.memory_probe = memory_probe

    @classmethod
    def for_cpu_validation(
        cls,
        manifest: ModelManifest,
        checkpoint: Path,
        onnx_path: Path,
        preprocess: Callable[[Frame, object], Tensor],
    ) -> "ONNXRuntimeRunner":
        artifact = NvidiaArtifact.load(onnx_path, manifest, checkpoint)
        ort = _module("onnxruntime")
        if CPU_PROVIDER not in ort.get_available_providers():
            raise NvidiaError("ONNX Runtime CPU provider is required for artifact validation")
        session = ort.InferenceSession(str(onnx_path), providers=[CPU_PROVIDER])
        return cls(
            manifest,
            checkpoint,
            artifact,
            preprocess,
            session,
            ProviderSelection(
                (CPU_PROVIDER,),
                "onnx_cpu_validation",
                False,
                "NVIDIA hardware was not exercised by CPU artifact validation",
            ),
            memory_probe=lambda: None,
        )

    @classmethod
    def for_nvidia(
        cls,
        manifest: ModelManifest,
        checkpoint: Path,
        onnx_path: Path,
        preprocess: Callable[[Frame, object], Tensor],
        *,
        requested_providers: Sequence[str] | None = None,
        nvdec: NVDECReport | None = None,
    ) -> "ONNXRuntimeRunner":
        artifact = NvidiaArtifact.load(onnx_path, manifest, checkpoint)
        ort = _module("onnxruntime")
        selection = select_nvidia_providers(
            ort.get_available_providers(), requested_providers
        )
        if not selection.providers:
            raise NvidiaHardwareGate(selection.hardware_gate or "NVIDIA providers unavailable")
        options = ort.SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=options,
            providers=list(selection.providers),
        )
        return cls(
            manifest,
            checkpoint,
            artifact,
            preprocess,
            session,
            selection,
            nvdec=nvdec,
        )

    def run(self, frame: Frame) -> tuple[Tuple[Detection, ...], NvidiaRunReport]:
        tensor = self.preprocess(frame, self.manifest.input)
        if tensor.spec != self.manifest.input:
            raise NvidiaError("preprocessor returned a tensor that does not match the manifest")
        device_name = getattr(tensor.data, "device_name", lambda: "cpu")()
        device_input = device_name == "cuda"
        memory_before = self.memory_probe()
        started = self.clock()
        if device_input:
            binding = self.session.io_binding()
            binding.bind_ortvalue_input(self.artifact.input_name, tensor.data)
            for output_name in self.artifact.output_names:
                binding.bind_output(output_name, "cuda")
            self.session.run_with_iobinding(binding)
            outputs = binding.copy_outputs_to_cpu()
            runtime_copies = 1
        else:
            outputs = self.session.run(
                list(self.artifact.output_names), {self.artifact.input_name: tensor.data}
            )
            runtime_copies = 0 if self.selection.backend == "onnx_cpu_validation" else 2
        latency_ms = (self.clock() - started) / 1_000_000
        memory_after = self.memory_probe()
        detections = postprocess_detections(
            self.manifest, frame, tensor, _raw_output(self.artifact, outputs)
        )
        nvidia_provider = any(
            provider in _NVIDIA_PROVIDERS for provider in self.selection.providers
        )
        nvdec_verified = bool(self.nvdec and self.nvdec.verified)
        optimized = self.selection.optimized and device_input and nvdec_verified
        gate = self.selection.hardware_gate
        if nvidia_provider and not nvdec_verified:
            gate = "NVDEC CUDA-surface decode was not verified"
        elif nvidia_provider and not device_input:
            gate = "host tensor copies were measured; CUDA-resident input was not verified"
        report = NvidiaRunReport(
            backend=self.selection.backend,
            providers=self.selection.providers,
            optimized=optimized,
            hardware_verified=nvidia_provider and nvdec_verified and device_input,
            device_input=device_input,
            decode_backend="nvdec" if nvdec_verified else "not_verified",
            copy_count=frame.copy_count + tensor.copy_count + runtime_copies,
            latency_ms=latency_ms,
            memory_before_bytes=memory_before,
            memory_after_bytes=memory_after,
            hardware_gate=gate,
        )
        return detections, report


def assert_detection_parity(
    reference: Sequence[Detection],
    candidate: Sequence[Detection],
    *,
    confidence_atol: float = 1e-4,
    box_atol: float = 0.25,
) -> None:
    if len(reference) != len(candidate):
        raise NvidiaError(f"detections.length differs: {len(reference)} != {len(candidate)}")
    for index, (expected, actual) in enumerate(zip(reference, candidate)):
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
            if getattr(expected, field) != getattr(actual, field):
                raise NvidiaError(f"detections[{index}].{field} differs")
        if abs(expected.confidence - actual.confidence) > confidence_atol:
            raise NvidiaError(f"detections[{index}].confidence exceeds tolerance")
        for coordinate, (left, right) in enumerate(
            zip(expected.box_xyxy_source, actual.box_xyxy_source)
        ):
            if abs(left - right) > box_atol:
                raise NvidiaError(
                    f"detections[{index}].box_xyxy_source[{coordinate}] exceeds tolerance"
                )


def _module(name: str):
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise NvidiaError(f"{name} is required for ONNX artifact export/validation") from exc


def export_reviewed_onnx(
    checkpoint: Path,
    output: Path,
    *,
    metadata: Path | None = None,
    opset: int = 17,
) -> NvidiaArtifact:
    """Export a reviewed TorchScript checkpoint and validate it with ONNX Runtime CPU."""

    if opset < 17:
        raise NvidiaError("ONNX opset 17 or newer is required")
    manifest = ModelManifest.from_checkpoint(checkpoint, metadata)
    torch = _module("torch")
    onnx = _module("onnx")
    ort = _module("onnxruntime")
    if CPU_PROVIDER not in ort.get_available_providers():
        raise NvidiaError("ONNX Runtime CPU provider is required for local artifact validation")
    model = torch.jit.load(str(checkpoint), map_location="cpu")
    model.eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    sample = torch.zeros(manifest.input.shape, dtype=torch.float32)
    output_names = (
        manifest.output.boxes_name,
        manifest.output.scores_name,
        manifest.output.class_ids_name,
    )
    try:
        torch.onnx.export(
            model,
            sample,
            str(temporary),
            input_names=[manifest.input.name],
            output_names=list(output_names),
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
        graph = onnx.load(str(temporary))
        onnx.checker.check_model(graph)
        session = ort.InferenceSession(str(temporary), providers=[CPU_PROVIDER])
        if [value.name for value in session.get_inputs()] != [manifest.input.name]:
            raise NvidiaError("exported ONNX input does not match the shared manifest")
        if [value.name for value in session.get_outputs()] != list(output_names):
            raise NvidiaError("exported ONNX outputs do not match the shared manifest")
        _raw_output(
            NvidiaArtifact(
                ARTIFACT_VERSION,
                manifest.contract_version,
                manifest.model_id,
                manifest.model_version,
                manifest.checkpoint_sha256,
                "0" * 64,
                opset,
                manifest.input.name,
                output_names,
            ),
            session.run(list(output_names), {manifest.input.name: sample.numpy()}),
        )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    artifact = NvidiaArtifact(
        ARTIFACT_VERSION,
        manifest.contract_version,
        manifest.model_id,
        manifest.model_version,
        manifest.checkpoint_sha256,
        _sha256(output),
        opset,
        manifest.input.name,
        output_names,
    )
    sidecar = output.with_suffix(output.suffix + ".json")
    sidecar.write_text(json.dumps(artifact.to_dict(), indent=2) + "\n", encoding="utf-8")
    NvidiaArtifact.load(output, manifest, checkpoint, sidecar)
    return artifact
