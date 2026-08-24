#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Mapping


ROOT = Path(__file__).parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wayfinder.accel import peak_rss_bytes
from wayfinder.accel.coreml import coreml_artifact_sha256
from wayfinder.artifacts import file_sha256, is_sha256
from wayfinder.extraction.decode import DecodePlan, decode_selective
from wayfinder.extraction.layouts import crop_region, load_layout_registry
from wayfinder.extraction.vision import preprocess_ability_slot
from wayfinder.vision_release import (
    ability_runtime_contract_sha256,
    validate_ability_runtime_contract,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure truthful cold/warm Apple vision release evidence"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("--timestamp-ms", type=int, action="append", default=[])
    parser.add_argument(
        "--decoder", choices=("auto", "videotoolbox", "opencv"), default="auto"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu-artifact", type=Path)
    parser.add_argument("--cpu-metadata", type=Path)
    parser.add_argument("--cpu-metadata-sha256")
    parser.add_argument("--coreml-artifact", type=Path)
    parser.add_argument("--coreml-metadata", type=Path)
    parser.add_argument("--coreml-metadata-sha256")
    parser.add_argument("--layout-registry", type=Path)
    parser.add_argument("--layout-registry-sha256")
    parser.add_argument("--layout-id")
    parser.add_argument("--rail-slot", type=int)
    args = parser.parse_args()

    report = benchmark_source(
        args.source,
        timestamps_ms=tuple(args.timestamp_ms or [0]),
        backend=args.decoder,
        cpu_artifact=args.cpu_artifact,
        cpu_metadata=args.cpu_metadata,
        cpu_metadata_sha256=args.cpu_metadata_sha256,
        coreml_artifact=args.coreml_artifact,
        coreml_metadata=args.coreml_metadata,
        coreml_metadata_sha256=args.coreml_metadata_sha256,
        layout_registry=args.layout_registry,
        layout_registry_sha256=args.layout_registry_sha256,
        layout_id=args.layout_id,
        rail_slot=args.rail_slot,
    )
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["status"] == "passed" else 1


def benchmark_source(
    source: Path,
    *,
    timestamps_ms: tuple[int, ...],
    backend: str = "auto",
    decode: Callable[..., object] = decode_selective,
    host: Mapping[str, object] | None = None,
    cpu_artifact: Path | None = None,
    cpu_metadata: Path | None = None,
    cpu_metadata_sha256: str | None = None,
    coreml_artifact: Path | None = None,
    coreml_metadata: Path | None = None,
    coreml_metadata_sha256: str | None = None,
    layout_registry: Path | None = None,
    layout_registry_sha256: str | None = None,
    layout_id: str | None = None,
    rail_slot: int | None = None,
    cpu_runner: Callable[[object], object] | None = None,
    coreml_runner: Callable[[object], object] | None = None,
) -> dict[str, object]:
    """Measure one real decode twice; unavailable model paths stay gated."""

    source = Path(source)
    if not source.is_file():
        raise ValueError(f"benchmark source is unavailable: {source}")
    plan = DecodePlan.requested(timestamps_ms=timestamps_ms)
    runs = []
    last = None
    for run_scope in ("first", "warm"):
        started = time.perf_counter()
        decoded = decode(source, plan, backend=backend)
        wall_ms = (time.perf_counter() - started) * 1_000
        stats = decoded.stats
        planned = int(stats.planned_frames)
        frames_read = int(stats.frames_read)
        decode_ms = float(stats.decode_ms)
        complete = planned > 0 and frames_read == planned and decode_ms > 0
        runs.append(
            {
                "status": "measured" if complete else "failed",
                "run_scope": run_scope,
                "cache_state": "uncontrolled",
                "wall_ms": round(wall_ms, 3),
                "decode_ms": round(decode_ms, 3),
                "planned_frames": planned,
                "frames_read": frames_read,
                "requested_sample_throughput_fps": round(planned * 1_000 / decode_ms, 3)
                if decode_ms > 0
                else None,
                "latency_ms_per_requested_sample": round(decode_ms / planned, 3)
                if planned
                else None,
                "backend": str(stats.backend),
                "optimized": bool(stats.optimized),
                "hardware_decode": bool(stats.hardware_decode),
                "copies": int(stats.copies),
                "seeks": int(stats.seeks),
                "process_peak_rss_bytes_after_run": peak_rss_bytes(),
            }
        )
        last = decoded
    assert last is not None
    stats = last.stats
    decoded_frames = tuple(getattr(last, "frames", ()))
    inference_frame = decoded_frames[0] if decoded_frames else None
    inference_configured = any(
        value is not None
        for value in (
            cpu_artifact,
            cpu_metadata,
            coreml_artifact,
            coreml_metadata,
            cpu_runner,
            coreml_runner,
        )
    )
    inference_crop = None
    inference_package = None
    inference_roi = {
        "status": "gated",
        "region": None,
        "source_xywh": None,
        "layout_id": None,
        "layout_registry_sha256": None,
        "reason": "no reviewed promoted artifacts were supplied",
    }
    if inference_configured:
        inference_crop, inference_package, inference_roi = _reviewed_side_rail_crop(
            inference_frame,
            source_sha256=file_sha256(source),
            registry_path=layout_registry,
            registry_sha256=layout_registry_sha256,
            layout_id=layout_id,
            rail_slot=rail_slot,
        )
    cpu = _inference_lane(
        artifact=cpu_artifact,
        metadata=cpu_metadata,
        metadata_sha256=cpu_metadata_sha256,
        provider="pytorch-cpu-fp32",
        precision="fp32",
        semantic_role="oracle",
        runner=cpu_runner,
        pixels=getattr(inference_crop, "pixels", None),
        pixel_format=getattr(inference_frame, "pixel_format", None),
        package_id=inference_package,
    )
    coreml = _inference_lane(
        artifact=coreml_artifact,
        metadata=coreml_metadata,
        metadata_sha256=coreml_metadata_sha256,
        provider="coreml-mlprogram",
        precision="fp16",
        semantic_role="acceleration_target",
        runner=coreml_runner,
        pixels=getattr(inference_crop, "pixels", None),
        pixel_format=getattr(inference_frame, "pixel_format", None),
        package_id=inference_package,
    )
    parity = _parity(cpu, coreml)
    host_identity = dict(host or _host_identity())
    decode_failed = any(row["status"] == "failed" for row in runs)
    inference_failed = any(row["status"] == "failed" for row in (cpu, coreml))
    fully_measured = (
        host_identity.get("target_m5_pro") is True
        and all(row["status"] == "measured" for row in (cpu, coreml))
        and all(row.get("review_status") == "reviewed" for row in (cpu, coreml))
        and parity["status"] == "passed"
    )
    return {
        "schema_version": "1.0",
        "status": (
            "failed"
            if decode_failed or inference_failed or parity["status"] == "failed"
            else "passed" if fully_measured else "gated"
        ),
        "measurement_scope": (
            "selective requested samples; inference uses the first reviewed side-rail "
            "crop, not sequential source-frame decode"
        ),
        "source": str(source.resolve()),
        "source_sha256": file_sha256(source),
        "host": host_identity,
        "hardware_gate": {
            "status": "passed" if host_identity.get("target_m5_pro") is True else "gated",
            "reason": None
            if host_identity.get("target_m5_pro") is True
            else "the benchmark did not run on an Apple M5 Pro",
        },
        "runtime": _runtime_identity(),
        "decode": {
            "status": "failed" if decode_failed else "measured",
            "cold_cache_status": "gated",
            "cold_cache_reason": (
                "the OS cache was not cleared; the first call is not cold-cache evidence"
            ),
            "warm_cache_status": "gated",
            "warm_cache_reason": (
                "the second call reused the source and timestamps, but OS cache "
                "residency was not controlled"
            ),
            "backend": stats.backend,
            "optimized": bool(stats.optimized),
            "hardware_decode": bool(stats.hardware_decode),
            "copies": int(stats.copies),
            "seeks": int(stats.seeks),
            "source_fps": float(last.fps),
            "fallback_reason": stats.fallback_reason,
            "copy_count_scope": "Core Video host download into Python RGB frames",
        },
        "runs": runs,
        "inference_roi": inference_roi,
        "inference": {
            "cpu_fp32": {key: value for key, value in cpu.items() if not key.startswith("_")},
            "coreml_fp16": {key: value for key, value in coreml.items() if not key.startswith("_")},
            "int8": {
                "status": "excluded",
                "reason": "INT8 is outside the accepted release scope",
            },
        },
        "postprocess": {
            "status": "passed" if parity["status"] == "passed" else "not_run",
            "provider": "shared-deterministic-postprocessing",
            "reason": None if parity["status"] == "passed" else "inference is gated",
        },
        "parity": parity,
        "peak_memory_bytes": peak_rss_bytes(),
    }


def _inference_lane(
    *,
    artifact: Path | None,
    metadata: Path | None,
    metadata_sha256: str | None,
    provider: str,
    precision: str,
    semantic_role: str,
    runner: Callable[[object], object] | None,
    pixels: object | None,
    pixel_format: str | None,
    package_id: str | None,
) -> dict[str, object]:
    unavailable = {
        "status": "gated",
        "provider": provider,
        "precision": precision,
        "semantic_role": semantic_role,
        "artifact_status": "unavailable",
        "model_id": None,
        "model_version": None,
        "artifact_sha256": None,
        "checkpoint_sha256": None,
        "review_status": None,
        "first_latency_ms": None,
        "warm_latency_ms": None,
        "latency_ms": None,
        "throughput_fps": None,
        "peak_memory_bytes": None,
        "reason": "no reviewed promoted artifact and metadata were supplied",
    }
    if artifact is None and metadata is None and runner is None:
        return unavailable
    if artifact is None or metadata is None:
        raise ValueError(f"{provider} artifact metadata is required")
    manifest = _load_inference_metadata(
        artifact, metadata, metadata_sha256, provider, precision
    )
    try:
        runtime = manifest["runtime_contract"]
        if package_id not in runtime["package_ids"]:
            raise ValueError("reviewed ROI package is outside the model runtime contract")
        sample = _frame_input(pixels, pixel_format, runtime)
        active_runner = runner or (
            _torchscript_runner(artifact)
            if provider == "pytorch-cpu-fp32"
            else _coreml_runner(artifact)
        )
        started = time.perf_counter_ns()
        first_output = active_runner(sample)
        first_ms = (time.perf_counter_ns() - started) / 1_000_000
        warm_started = time.perf_counter_ns()
        warm_output = None
        warm_runs = 5
        for _ in range(warm_runs):
            warm_output = active_runner(sample)
        warm_total_ms = (time.perf_counter_ns() - warm_started) / 1_000_000
        output = _numeric_output(warm_output)
        if not output or len(output) != len(_numeric_output(first_output)):
            raise ValueError("inference output is empty or unstable")
        return {
            "status": "measured",
            "provider": provider,
            "precision": precision,
            "semantic_role": semantic_role,
            "artifact_status": "available",
            "model_id": manifest["model_id"],
            "model_version": manifest["model_version"],
            "artifact_sha256": manifest["artifact_sha256"],
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "review_status": manifest["review_status"],
            "first_latency_ms": round(first_ms, 3),
            "warm_latency_ms": round(warm_total_ms / warm_runs, 3),
            "latency_ms": round(warm_total_ms / warm_runs, 3),
            "throughput_fps": round(warm_runs * 1_000 / warm_total_ms, 3),
            "peak_memory_bytes": peak_rss_bytes(),
            "reason": None,
            "_output": output,
            "_identity": {
                name: manifest[name]
                for name in (
                    "model_id",
                    "model_version",
                    "checkpoint_sha256",
                    "runtime_contract",
                )
            },
        }
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        return {
            **unavailable,
            "status": "failed",
            "artifact_status": "available",
            "model_id": manifest["model_id"],
            "model_version": manifest["model_version"],
            "artifact_sha256": manifest["artifact_sha256"],
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "review_status": manifest["review_status"],
            "reason": str(error),
        }


def _reviewed_side_rail_crop(
    frame,
    *,
    source_sha256,
    registry_path,
    registry_sha256,
    layout_id,
    rail_slot,
):
    if (
        frame is None
        or registry_path is None
        or not is_sha256(registry_sha256)
        or not isinstance(layout_id, str)
        or not layout_id.strip()
        or isinstance(rail_slot, bool)
        or not isinstance(rail_slot, int)
        or not 0 <= rail_slot < 10
    ):
        raise ValueError(
            "model inference requires a reviewed layout registry hash, layout id, and rail slot"
        )
    registry_path = Path(registry_path).expanduser().resolve()
    if not registry_path.is_file() or file_sha256(registry_path) != registry_sha256:
        raise ValueError("reviewed layout registry hash does not match")
    registry = load_layout_registry(registry_path)
    matches = [
        row
        for row in registry.layouts
        if row.layout_id == layout_id
        and source_sha256 in row.source_sha256
        and (row.width, row.height) == (frame.width, frame.height)
    ]
    if len(matches) != 1:
        raise ValueError("benchmark source does not match one reviewed layout")
    crop = crop_region(frame, matches[0], "side_rail", rail_slot)
    return (
        crop,
        matches[0].package_id,
        {
            "status": "reviewed",
            "region": crop.region,
            "source_xywh": list(crop.source_xywh),
            "layout_id": matches[0].layout_id,
            "layout_registry_sha256": registry_sha256,
            "reason": None,
        },
    )


def _load_inference_metadata(
    artifact, metadata, metadata_sha256, provider, precision
):
    artifact, metadata = Path(artifact).resolve(), Path(metadata).resolve()
    if not artifact.exists() or not metadata.is_file():
        raise ValueError(f"{provider} artifact or metadata is unavailable")
    if not is_sha256(metadata_sha256) or file_sha256(metadata) != metadata_sha256:
        raise ValueError(f"{provider} metadata hash does not match")
    try:
        value = json.loads(metadata.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{provider} metadata is unreadable") from error
    required = {
        "schema_version",
        "review_status",
        "artifact_format",
        "artifact_sha256",
        "checkpoint_sha256",
        "model_id",
        "model_version",
        "provider",
        "precision",
        "runtime_contract",
        "provenance",
    }
    if (
        not isinstance(value, dict)
        or set(value) != required
        or value.get("schema_version") != "1.0"
        or value.get("review_status") not in {"unreviewed", "reviewed"}
        or value.get("provider") != provider
        or value.get("precision") != precision
        or not is_sha256(value.get("artifact_sha256"))
        or not is_sha256(value.get("checkpoint_sha256"))
        or any(
            not isinstance(value.get(name), str) or not value[name].strip()
            for name in ("model_id", "model_version", "provenance")
        )
    ):
        raise ValueError(f"{provider} metadata is not reviewed and complete")
    actual = coreml_artifact_sha256(artifact) if artifact.is_dir() else file_sha256(artifact)
    if actual != value["artifact_sha256"]:
        raise ValueError(f"{provider} artifact hash does not match metadata")
    expected_format = "torchscript" if provider == "pytorch-cpu-fp32" else "mlprogram"
    if value["artifact_format"] != expected_format:
        raise ValueError(f"{provider} artifact format is invalid")
    value["runtime_contract"] = validate_ability_runtime_contract(
        value["runtime_contract"]
    )
    return value


def _frame_input(pixels, pixel_format, runtime_contract):
    if pixels is None:
        raise ValueError("reviewed side-rail pixels are unavailable for inference")
    import numpy as np

    if isinstance(pixels, memoryview):
        raise ValueError("reviewed side-rail pixels require an explicit array shape")
    else:
        pixels = np.asarray(pixels)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("decoded source pixels are not three-channel video")
    return preprocess_ability_slot(
        pixels, runtime_contract, pixel_format=pixel_format
    )


def _torchscript_runner(artifact):
    if importlib.util.find_spec("torch") is None:
        raise ValueError("torch is unavailable")
    import torch

    model = torch.jit.load(str(artifact), map_location="cpu")
    model.eval()
    return lambda sample: model(torch.from_numpy(sample))


def _coreml_runner(artifact):
    if importlib.util.find_spec("coremltools") is None:
        raise ValueError("coremltools is unavailable")
    import coremltools as ct
    model = ct.models.MLModel(str(artifact))
    input_name = model.get_spec().description.input[0].name
    return lambda sample: model.predict({input_name: sample})


def _numeric_output(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().reshape(-1).tolist()
    elif hasattr(value, "reshape") and hasattr(value, "tolist"):
        value = value.reshape(-1).tolist()
    if isinstance(value, Mapping):
        value = [item for key in sorted(value) for item in _numeric_output(value[key])]
    if not isinstance(value, (list, tuple)):
        value = [value]
    flattened = []
    for item in value:
        flattened.extend(_numeric_output(item) if isinstance(item, (list, tuple, Mapping)) else [float(item)])
    return flattened


def _parity(cpu, coreml):
    if cpu["status"] != "measured" or coreml["status"] != "measured":
        return {
            "status": "not_run",
            "cpu_fp32": "unavailable",
            "coreml_fp16": "unavailable",
            "onnx_runtime": "unavailable",
            "nvidia": "unavailable",
            "reason": "inference is gated",
        }
    if cpu["_identity"] != coreml["_identity"]:
        return {
            "status": "failed",
            "cpu_fp32": "failed",
            "coreml_fp16": "failed",
            "onnx_runtime": "unavailable",
            "nvidia": "unavailable",
            "reason": "CPU/Core ML model lineage or input contract differs",
        }
    left, right = cpu["_output"], coreml["_output"]
    if len(left) != len(right):
        return {"status": "failed", "reason": "CPU/Core ML output lengths differ"}
    drift = max(abs(a - b) for a, b in zip(left, right))
    same_class = max(range(len(left)), key=left.__getitem__) == max(
        range(len(right)), key=right.__getitem__
    )
    passed = same_class and drift <= 1e-3
    reviewed = all(
        row.get("review_status") == "reviewed" for row in (cpu, coreml)
    )
    identity = cpu["_identity"]
    return {
        "status": "passed" if passed and reviewed else "gated" if passed else "failed",
        "cpu_fp32": "passed" if passed else "failed",
        "coreml_fp16": "passed" if passed else "failed",
        "onnx_runtime": "unavailable",
        "nvidia": "unavailable",
        "review_status": "reviewed" if reviewed else "unreviewed",
        "model_id": identity["model_id"],
        "model_version": identity["model_version"],
        "checkpoint_sha256": identity["checkpoint_sha256"],
        "cpu_artifact_sha256": cpu["artifact_sha256"],
        "coreml_artifact_sha256": coreml["artifact_sha256"],
        "runtime_contract_sha256": ability_runtime_contract_sha256(
            identity["runtime_contract"]
        ),
        "reason": (
            None
            if passed and reviewed
            else "artifact metadata is not reviewed"
            if passed
            else "CPU FP32/Core ML FP16 semantic parity failed"
        ),
        "max_abs_drift": drift,
        "tolerance": 1e-3,
        "same_class": same_class,
    }


def _host_identity() -> dict[str, object]:
    processor = platform.processor() or None
    memory_bytes = None
    if platform.system() == "Darwin":
        processor = _sysctl("machdep.cpu.brand_string") or processor
        memory = _sysctl("hw.memsize")
        memory_bytes = int(memory) if memory and memory.isdigit() else None
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": processor,
        "target_m5_pro": bool(processor and "M5 Pro" in processor),
        "memory_bytes": memory_bytes,
    }


def _sysctl(name: str) -> str | None:
    completed = subprocess.run(
        ["sysctl", "-n", name], capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() or None


def _runtime_identity() -> dict[str, object]:
    packages = {}
    for name in (
        "numpy",
        "opencv-python",
        "opencv-python-headless",
        "torch",
        "coremltools",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "packages": packages}


if __name__ == "__main__":
    raise SystemExit(main())
