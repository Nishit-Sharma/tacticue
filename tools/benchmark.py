#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from sqlalchemy import select


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.workflow import LocalWorkflowService
from wayfinder.accel import peak_rss_bytes
from wayfinder.artifacts import ArtifactStore
from wayfinder.extraction import BroadcastSample
from wayfinder.indexer import IndexSample, MetadataCatalog, build_broadcast_index
from wayfinder.store import WayfinderStore
from wayfinder.domain import StageRun


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure the truthful WF-017 release gates")
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks" / "manifest.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = [_real_case(row) for row in manifest["cases"]]
    report = {
        "schema_version": "1.0",
        "scope": "Wayfinder local release benchmark; synthetic results are never hardware acceptance evidence",
        "host": _host(),
        "budgets_ms": manifest["budgets_ms"],
        "cases": cases,
        "synthetic_index": _synthetic_index(),
        "external_gates": {
            "coreml_primary": {
                "status": "gated",
                "reason": "requires a reviewed model and real Core ML extraction run on the target M5 Pro",
            },
            "nvidia": {
                "status": "gated",
                "reason": "requires CUDA, TensorRT, NVDEC, and ONNX parity on target hardware",
            },
        },
    }
    report["status"] = _report_status(
        cases, report["host"]["target_m5_pro"], report["external_gates"]
    )
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if report["status"] == "passed" else 1


def _real_case(case):
    source_value = os.getenv(case["source_env"])
    if not source_value:
        return {
            "id": case["id"],
            "kind": case["kind"],
            "status": "gated",
            "reason": f"{case['source_env']} is not set",
        }
    source = Path(source_value).expanduser().resolve()
    if not source.is_file():
        return {
            "id": case["id"],
            "kind": case["kind"],
            "status": "gated",
            "reason": f"source does not exist: {source}",
        }
    companion = Path(f"{source}.wayfinder.json")
    if not companion.is_file():
        return {
            "id": case["id"],
            "kind": case["kind"],
            "status": "gated",
            "reason": "source lacks a hash-matched reviewed companion manifest",
        }
    reviewed = json.loads(companion.read_text(encoding="utf-8"))
    if case["kind"] == "long_broadcast" and int(reviewed.get("end_ms", 0)) < 8 * 60 * 60 * 1_000:
        return {
            "id": case["id"],
            "kind": case["kind"],
            "status": "gated",
            "reason": "reviewed long-broadcast source is shorter than eight hours",
        }
    meta_window_id = os.getenv(case["meta_window_env"])
    if not meta_window_id:
        return {
            "id": case["id"],
            "kind": case["kind"],
            "status": "gated",
            "reason": f"{case['meta_window_env']} is not set to an exact recorded Meta Window",
        }

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        store = WayfinderStore(root / "wayfinder.sqlite3")
        service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
        try:
            batch = service.submit_batch(
                sources=[str(source)],
                target_team=case["target_team"],
                meta_window_id=meta_window_id,
            )
            started = time.perf_counter()
            service.run_batch(batch["id"])
            cold_ms = (time.perf_counter() - started) * 1_000
            result = service.batch(batch["id"])
            dossier = service.dossier(
                target_team=case["target_team"],
                meta_window_id=meta_window_id,
            )
            outer_runs = service.store.stage_runs_for_job(
                service._batch_key(batch["id"])
            )
            source_runs = service.store.stage_runs_for_job(
                service._source_job_key(batch["id"], 0)
            )
            batch_run = next(row for row in outer_runs if row.stage_key == "batch")
            dossier_run = next(row for row in outer_runs if row.stage_key == "dossier")
            map_game_ids = [row["id"] for row in result["map_games"]]
            with service.store.session() as session:
                canonical_runs = list(
                    session.scalars(
                        select(StageRun).where(
                            StageRun.map_game_id.in_(map_game_ids),
                            StageRun.stage_key == "canonical_game_state",
                            StageRun.status == "completed",
                            StageRun.stale.is_(False),
                        )
                    )
                ) if map_game_ids else []
            index_run = next(
                (
                    row
                    for row in source_runs
                    if row.stage_key == "automatic_broadcast_index"
                ),
                next(
                    (row for row in source_runs if row.stage_key == "broadcast_index"),
                    None,
                ),
            )
            stage_wall_ms = {
                row.stage_key: max(0, row.updated_at_ms - row.created_at_ms)
                for row in outer_runs + source_runs
            }
            first_map_completed_at = min(
                (row.updated_at_ms for row in canonical_runs), default=None
            )
            first_map_ms = (
                first_map_completed_at - batch_run.created_at_ms
                if first_map_completed_at is not None
                else None
            )
            full_dossier_ms = dossier_run.updated_at_ms - batch_run.created_at_ms
            warm_batch = service.submit_batch(
                sources=[str(source)],
                target_team=case["target_team"],
                meta_window_id=meta_window_id,
            )
            started = time.perf_counter()
            service.run_batch(warm_batch["id"])
            warm_ms = (time.perf_counter() - started) * 1_000
            warm_result = service.batch(warm_batch["id"])
            warm_source_run = next(
                row
                for row in service.store.stage_runs_for_job(
                    service._batch_key(warm_batch["id"])
                )
                if row.stage_key == "source:0"
            )
            warm_reexecuted = (
                warm_batch["id"] != batch["id"]
                and warm_result["status"] == "completed"
                and warm_source_run.status == "completed"
                and warm_source_run.output_artifact_id is not None
            )
            disk_bytes = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
        finally:
            store.close()
    first_budget = 30 * 60 * 1_000
    dossier_budget = 90 * 60 * 1_000
    speedup = cold_ms / warm_ms if warm_ms else None
    passed = (
        result["status"] == "completed"
        and bool(result["map_games"])
        and all(row["completed"] for row in result["map_games"])
        and dossier.get("partial") is False
        and dossier.get("veto_forecast") is not None
        and first_map_ms is not None
        and first_map_ms <= first_budget
        and full_dossier_ms <= dossier_budget
        and warm_reexecuted
        and (
            case["kind"] != "long_broadcast"
            or index_run is not None
            and stage_wall_ms[index_run.stage_key] <= 30 * 60 * 1_000
        )
        and speedup is not None
        and speedup >= 5
    )
    return {
        "id": case["id"],
        "kind": case["kind"],
        "status": "passed" if passed else "failed",
        "source": str(source),
        "measurement_scope": "source acquisition through completed local dossier using persisted stage timestamps",
        "cold_wall_ms": round(cold_ms, 3),
        "first_relevant_map_ms": first_map_ms,
        "full_dossier_ms": full_dossier_ms,
        "stage_wall_ms": stage_wall_ms,
        "warm_wall_ms": round(warm_ms, 3),
        "warm_batch_reexecuted": warm_reexecuted,
        "cached_speedup": round(speedup, 3) if speedup is not None else None,
        "peak_rss_bytes": peak_rss_bytes(),
        "temporary_disk_bytes": disk_bytes,
        "map_game_count": len(result["map_games"]),
        "dossier_unknown_count": len(dossier.get("unknowns", [])),
    }


def _synthetic_index():
    samples = tuple(
        IndexSample(
            BroadcastSample(
                timestamp_ms,
                desk_layout=True,
                confidence=0.99,
                evidence=("synthetic:index-complexity",),
            )
        )
        for timestamp_ms in range(0, 9 * 60 * 60 * 1_000, 60_000)
    )
    started = time.perf_counter()
    index = build_broadcast_index(
        samples,
        source_key="synthetic-nine-hour",
        end_ms=9 * 60 * 60 * 1_000,
        metadata=MetadataCatalog(aliases={"fnatic": ("fnatic",)}, series=()),
        target_team="Fnatic",
    )
    return {
        "status": "measured",
        "measurement_scope": "synthetic sample-count/index complexity only; not VOD, decode, model, dossier, or M5 acceptance evidence",
        "wall_ms": round((time.perf_counter() - started) * 1_000, 3),
        "sample_count": index.sample_count,
        "video_duration_ms": 9 * 60 * 60 * 1_000,
    }


def _report_status(cases, target_m5_pro, external_gates):
    if any(row["status"] == "failed" for row in cases):
        return "failed"
    if (
        target_m5_pro is not True
        or any(row["status"] != "passed" for row in cases)
        or external_gates["coreml_primary"]["status"] != "passed"
    ):
        return "gated"
    return "passed"


def _host():
    model = None
    if platform.system() == "Darwin":
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        model = result.stdout.strip() or None
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": model or platform.processor() or None,
        "target_m5_pro": bool(model and "M5 Pro" in model),
    }


if __name__ == "__main__":
    raise SystemExit(main())
