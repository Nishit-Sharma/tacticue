#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Wayfinder local release gates")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    checks = (
        ("python_tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"], ROOT),
        ("ground_truth", [sys.executable, "tools/ground_truth.py", "validate"], ROOT),
        ("vod_corpus", [sys.executable, "tools/corpus.py"], ROOT),
        ("website_tests", ["npm", "test"], ROOT / "website"),
        ("website_eslint", ["npx", "eslint", "src/app/layout.js", "src/app/upload/page.js", "src/app/review/page.js", "src/app/dossier/[team]/page.js", "src/app/api/workflow"], ROOT / "website"),
        ("website_build", ["npm", "run", "build"], ROOT / "website"),
        ("npm_audit_high", ["npm", "audit", "--audit-level=high"], ROOT / "website"),
    )
    results = []
    for name, command, cwd in checks:
        print(f"\n== {name} ==", flush=True)
        started = time.perf_counter()
        completed = subprocess.run(command, cwd=cwd, check=False)
        results.append(
            {
                "name": name,
                "command": command,
                "status": "passed" if completed.returncode == 0 else "failed",
                "exit_code": completed.returncode,
                "wall_ms": round((time.perf_counter() - started) * 1_000, 3),
            }
        )
    payload = {
        "schema_version": "1.0",
        "status": "passed" if all(row["status"] == "passed" for row in results) else "failed",
        "checks": results,
        "external_gates": {
            "m5_real_corpus": "Source acquisition and sparse-decode measurements exist; complete reviewed companions are still required for end-to-end budgets.",
            "coreml_hardware": "The minimap candidate has M5 Pro parity and timing evidence; reviewed minimap quality and training lineage are still gated.",
            "nvidia_hardware": "Requires CUDA, TensorRT, NVDEC, and ONNX parity on target NVIDIA hardware.",
        },
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if payload["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
