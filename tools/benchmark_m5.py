#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wayfinder.accel import BenchmarkReport, StageReport, peak_rss_bytes, pytorch_fallback_backend
from wayfinder.extraction.decode import DecodePlan, decode_selective


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure the truthful Apple decode path and emit the WF-012 report schema"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("--timestamp-ms", type=int, action="append", default=[])
    parser.add_argument(
        "--decoder", choices=("auto", "videotoolbox", "opencv"), default="auto"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    timestamps = args.timestamp_ms or [0]
    started = time.perf_counter()
    decoded = decode_selective(
        args.source,
        DecodePlan.requested(timestamps_ms=timestamps),
        backend=args.decoder,
    )
    wall_ms = (time.perf_counter() - started) * 1_000
    stats = decoded.stats
    report = BenchmarkReport(
        source=str(args.source),
        planned_frames=stats.planned_frames,
        wall_ms=wall_ms,
        decode=StageReport(
            status="measured",
            backend=stats.backend,
            optimized=stats.optimized,
            elapsed_ms=stats.decode_ms,
            copies=stats.copies,
            reason=stats.fallback_reason,
            details={
                "hardware_decode": stats.hardware_decode,
                "fps": decoded.fps,
                "frames_read": stats.frames_read,
                "seeks": stats.seeks,
                "copy_count_scope": "Core Video host download into Python RGB frames",
            },
        ),
        inference=StageReport(
            status="gated",
            backend=pytorch_fallback_backend(),
            optimized=False,
            reason="supply a reviewed checkpoint and exported ML Program to measure inference",
        ),
        postprocess=StageReport(
            status="not_run",
            backend="shared-deterministic-postprocessing",
            optimized=False,
            reason="inference was gated",
        ),
        peak_memory_bytes=peak_rss_bytes(),
        parity={"status": "not_run", "reason": "inference was gated"},
    )
    payload = json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
