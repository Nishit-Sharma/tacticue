#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.metadata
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
from wayfinder.artifacts import file_sha256
from wayfinder.extraction.decode import DecodePlan, decode_selective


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
    args = parser.parse_args()

    report = benchmark_source(
        args.source,
        timestamps_ms=tuple(args.timestamp_ms or [0]),
        backend=args.decoder,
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
) -> dict[str, object]:
    """Measure one real decode twice; unavailable model paths stay gated."""

    source = Path(source)
    if not source.is_file():
        raise ValueError(f"benchmark source is unavailable: {source}")
    plan = DecodePlan.requested(timestamps_ms=timestamps_ms)
    runs = []
    last = None
    for temperature in ("cold", "warm"):
        started = time.perf_counter()
        decoded = decode(source, plan, backend=backend)
        wall_ms = (time.perf_counter() - started) * 1_000
        stats = decoded.stats
        planned = int(stats.planned_frames)
        decode_ms = float(stats.decode_ms)
        runs.append(
            {
                "temperature": temperature,
                "wall_ms": round(wall_ms, 3),
                "decode_ms": round(decode_ms, 3),
                "planned_frames": planned,
                "frames_read": int(stats.frames_read),
                "planned_sample_throughput_fps": round(planned * 1_000 / decode_ms, 3)
                if decode_ms > 0
                else None,
                "latency_ms_per_planned_sample": round(decode_ms / planned, 3)
                if planned
                else None,
                "cache_scope": (
                    "first process run; OS cache was not cleared"
                    if temperature == "cold"
                    else "second process run against the same source and timestamps"
                ),
                "peak_rss_bytes": peak_rss_bytes(),
            }
        )
        last = decoded
    assert last is not None
    stats = last.stats
    inference_reason = (
        "no reviewed promoted checkpoint and exported Core ML ML Program are available"
    )
    return {
        "schema_version": "1.0",
        "status": "gated",
        "measurement_scope": "selective requested samples, not sequential source-frame decode",
        "source": str(source.resolve()),
        "source_sha256": file_sha256(source),
        "host": dict(host or _host_identity()),
        "runtime": _runtime_identity(),
        "decode": {
            "status": "measured",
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
        "inference": {
            "cpu_fp32": {
                "status": "gated",
                "provider": "pytorch-cpu-fp32",
                "precision": "fp32",
                "model_id": None,
                "checkpoint_sha256": None,
                "latency_ms": None,
                "throughput_fps": None,
                "reason": inference_reason,
            },
            "coreml_fp16": {
                "status": "gated",
                "provider": "coreml-mlprogram",
                "precision": "fp16",
                "model_id": None,
                "checkpoint_sha256": None,
                "latency_ms": None,
                "throughput_fps": None,
                "reason": inference_reason,
            },
            "int8": {
                "status": "excluded",
                "reason": "INT8 is outside the accepted release scope",
            },
        },
        "postprocess": {
            "status": "not_run",
            "provider": "shared-deterministic-postprocessing",
            "reason": "inference is gated",
        },
        "parity": {"status": "not_run", "reason": "inference is gated"},
        "peak_memory_bytes": peak_rss_bytes(),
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
