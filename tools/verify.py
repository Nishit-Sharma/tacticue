#!/usr/bin/env python3
"""Run the release checks: all of them, or the ones named with --only."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEBSITE = ROOT / "website"
PYTHON_TESTS = "python_tests"
COMMANDS = {
    "ground_truth": ([sys.executable, "tools/ground_truth.py", "validate"], ROOT),
    "vod_corpus": ([sys.executable, "tools/corpus.py"], ROOT),
    "website_tests": (["npm", "test"], WEBSITE),
    "website_eslint": (["npx", "eslint", "src"], WEBSITE),
    "website_build": (["npm", "run", "build"], WEBSITE),
    "npm_audit_high": (["npm", "audit", "--audit-level=high"], WEBSITE),
}

# These files take longest, so each of their tests gets a process of its own. The rest run one process per file.
SPLIT_FILES = {
    "test_clip_sequences", "test_companion_reconciliation", "test_coverage_revision", "test_end_to_end",
    "test_evidence_source_binding", "test_first_ingestion_concurrency", "test_killfeed_vision",
    "test_machine_read_reanalysis", "test_partial_corrected_dossier", "test_recovered_correction_regressions",
    "test_refused_clip", "test_reviewed_plant_import", "test_saved_vision_rows", "test_scoreboard_workflow",
    "test_source_hash_reuse", "test_storage_recovery", "test_vision_workflow",
}
# Tests that need packages or video which neither the pinned requirements nor the repository provide.
KNOWN_SKIPS = {
    "tests.test_coreml_parity.CoreMLParityTests.test_tiny_reviewed_mlprogram_matches_cpu_reference",
    "tests.test_nvidia_parity.NVIDIAParityTests.test_reviewed_torchscript_exports_and_validates_on_cpu_when_available",
    "tests.test_objective_vision.ObjectiveVisionTests.test_real_vod_low_clock_is_not_a_plant_and_spike_icon_is",
}
LIST_TESTS = """
import sys, unittest
def names(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from names(test)
        else:
            yield test.id()
loader = unittest.defaultTestLoader
for module in sys.argv[1:]:
    found = list(names(loader.loadTestsFromName("tests." + module)))
    if not found:
        loader.errors.append(f"tests.{module} has no tests in it")
    for name in found:
        print("test:", module, name)
sys.exit("\\n".join(loader.errors) or 0)
"""
RUN_TESTS = """
import json, sys, unittest, warnings
name, report = sys.argv[1:]
# unittest never runs the body of a plain "async def" test, or of one that yields. It only warns.
warnings.filterwarnings("error", "It is deprecated to return a value")
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(name))
with open(report, "w", encoding="utf-8") as file:
    json.dump({"ran": result.testsRun, "skipped": [[test.id(), reason] for test, reason in result.skipped]}, file)
sys.exit(not result.wasSuccessful())
"""


def discover_tests(environment: dict[str, str]) -> Counter[str]:
    """Name what each test process loads, slowest first, with the number of tests in it.

    Each part makes this list for itself, so a file that cannot be imported on one machine would shift that part's share.
    """

    folder = ROOT / "tests"
    modules = sorted(".".join(path.relative_to(folder).with_suffix("").parts) for path in folder.rglob("test_*.py"))
    listed = subprocess.run(
        [sys.executable, "-c", LIST_TESTS, *modules], cwd=ROOT, env=environment, stdout=subprocess.PIPE, text=True,
    )
    if listed.returncode:
        raise SystemExit("FAILED: the backend tests could not be listed, see above")
    rows = [line.split()[1:] for line in listed.stdout.splitlines() if line.startswith("test: ")]
    units = Counter(name for module, name in rows if module in SPLIT_FILES)
    units.update(f"tests.{module}" for module, _name in rows if module not in SPLIT_FILES)
    return units


def run_python_tests(jobs: int, part: int, parts: int) -> dict[str, object]:
    """Run one part of the backend tests. A test that was found but did not run is a failure."""

    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2"}
    found = discover_tests(environment)
    mine = list(found.items())[part - 1 :: parts]

    def run(unit: tuple[str, int]) -> dict[str, object]:
        name, expected = unit
        started = time.perf_counter()
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report.json"
            completed = subprocess.run(
                [sys.executable, "-c", RUN_TESTS, name, str(report)],
                cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
            )
            outcome = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {"ran": 0, "skipped": []}
        seconds = time.perf_counter() - started
        passed = completed.returncode == 0 and outcome["ran"] == expected
        text = f"{'ok    ' if passed else 'FAILED'} {name}: ran {outcome['ran']} of {expected} in {seconds:.0f} s"
        if not passed:
            text += f", exit code {completed.returncode}\n{completed.stdout}"
        print(text, flush=True)
        return {"name": name, "passed": passed, "seconds": seconds, **outcome}

    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(run, mine))
    return {
        "part": f"{part}/{parts}",
        "found_in_all_parts": found.total(),
        "expected": sum(expected for _name, expected in mine),
        "ran": sum(row["ran"] for row in rows),
        "skipped": dict(skip for row in rows for skip in row["skipped"]),
        "failed": [row["name"] for row in rows if not row["passed"]],
        "slowest_s": {row["name"]: round(row["seconds"]) for row in sorted(rows, key=lambda row: -row["seconds"])[:5]},
    }


def part_of(value: str) -> tuple[int, int]:
    part, parts = (int(number) for number in value.split("/"))
    if not 1 <= part <= parts:
        raise ValueError(value)
    return part, parts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="also write the report to this file")
    parser.add_argument("--only", nargs="+", choices=(PYTHON_TESTS, *COMMANDS), help="run only these checks")
    parser.add_argument("--jobs", type=int, default=4, help="backend test processes at a time (default: 4)")
    parser.add_argument("--fail-on-new-skips", action="store_true", help="fail when a test outside KNOWN_SKIPS is skipped")
    parser.add_argument("--part", type=part_of, default=(1, 1), help="run one part of the backend tests, such as 2/4")
    args = parser.parse_args()
    results = []
    for name in args.only or (PYTHON_TESTS, *COMMANDS):
        print(f"\n== {name} ==", flush=True)
        started = time.perf_counter()
        if name == PYTHON_TESTS:
            tests = run_python_tests(args.jobs, *args.part)
            new_skips = sorted(tests["skipped"].keys() - KNOWN_SKIPS) if args.fail_on_new_skips else []
            for test in new_skips:
                print(f"FAILED {test} was skipped: {tests['skipped'][test]}", flush=True)
            passed, details = tests["ran"] > 0 and not tests["failed"] and not new_skips, {"tests": tests}
        else:
            command, cwd = COMMANDS[name]
            exit_code = subprocess.run(command, cwd=cwd, check=False).returncode
            passed, details = exit_code == 0, {"command": command, "exit_code": exit_code}
        results.append({
            "name": name,
            "status": "passed" if passed else "failed",
            "wall_ms": round((time.perf_counter() - started) * 1_000, 3),
            **details,
        })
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
