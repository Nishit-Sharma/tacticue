#!/usr/bin/env python3
"""Run the release checks: all of them, or the ones named with --only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEBSITE = ROOT / "website"
PYTHON_TESTS = "python_tests"
COMMANDS = {
    # Also one of the python tests. It has a line of its own here, so that nobody can lose what it guards without a red check.
    "rounds_without_a_match_are_saved": ([
        sys.executable, "-m", "unittest", "tests.test_unknown_match.UnknownMatchGuard."
        "test_GUARD_a_recording_without_a_key_or_a_match_ends_with_its_rounds_in_the_report"], ROOT),
    "ground_truth": ([sys.executable, "tools/ground_truth.py", "validate"], ROOT),
    "vod_corpus": ([sys.executable, "tools/corpus.py"], ROOT),
    "website_tests": (["npm", "test"], WEBSITE),
    "website_eslint": (["npx", "eslint", "src"], WEBSITE),
    "website_build": (["npm", "run", "build"], WEBSITE),
    # Needs the build above, Google Chrome and the packages of the backend.
    "website_browser_tests": (["npm", "run", "test:browser"], WEBSITE),
    "npm_audit_high": (["npm", "audit", "--audit-level=high"], WEBSITE),
}

# Tests that need packages or video which neither the pinned requirements nor the repository provide.
KNOWN_SKIPS = {
    "tests.test_objective_vision.ObjectiveVisionTests.test_real_vod_low_clock_is_not_a_plant_and_spike_icon_is",
}
# How long the slow units took on GitHub, only to share the work out evenly.
TEST_SECONDS = Path(__file__).with_name("test_seconds.json")
# A unit that takes longer than this needs a line there, or one part gets too many slow ones.
NOTED_FROM_SECONDS = 5
# A test process loads every test file once and then runs one unit after another, so that Python and the
# libraries do not start again for each file. A unit is one test, or all tests that share a setUpClass or setUpModule.
TEST_PROCESS = """
import faulthandler, json, os, pathlib, sys, unittest, warnings
answers = os.fdopen(os.dup(1), "w")
# A program that a test starts reads the standard input of this process, and could take the name of the next unit.
names = os.fdopen(os.dup(0))
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
log = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_APPEND)
os.dup2(log, 1)
os.dup2(log, 2)
# When loading, one unit or the exit takes longer, this prints where every thread is and ends the process.
hung_after = float(sys.argv[2])
faulthandler.dump_traceback_later(hung_after, exit=True)

def tests_in(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from tests_in(test)
        else:
            yield test

def unit_of(test):
    kind = type(test)
    if hasattr(sys.modules.get(kind.__module__), "setUpModule"):
        return kind.__module__
    shares = kind.setUpClass.__func__ is not unittest.TestCase.setUpClass.__func__
    return f"{kind.__module__}.{kind.__qualname__}" if shares else test.id()

loader, units = unittest.defaultTestLoader, {}
folder = pathlib.Path("tests")
for path in sorted(folder.rglob("test_*.py")):
    module = ".".join(path.with_suffix("").parts)
    # When a file ends the process while it is loaded, this line is all there is to name it.
    os.ftruncate(log, 0)
    print("loading", module, flush=True)
    found = list(tests_in(loader.loadTestsFromName(module)))
    if not found:
        loader.errors.append(f"{module} has no tests in it")
    for test in found:
        units.setdefault(unit_of(test), []).append(test)
if loader.errors:
    sys.exit("\\n".join(loader.errors))
print(json.dumps({name: len(tests) for name, tests in units.items()}), file=answers, flush=True)

for line in names:
    faulthandler.dump_traceback_later(hung_after, exit=True)
    os.ftruncate(log, 0)
    with warnings.catch_warnings():
        # unittest never runs the body of a plain "async def" test, or of one that yields. It only warns.
        warnings.filterwarnings("error", "It is deprecated to return a value")
        result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(units[json.loads(line)]))
    sys.stdout.flush()
    print(json.dumps({
        "ran": result.testsRun, "ok": result.wasSuccessful(),
        "skipped": [[test.id(), reason] for test, reason in result.skipped],
    }), file=answers, flush=True)
"""


class TestProcess:
    def __init__(self, directory: Path, time_limit: float) -> None:
        handle, log = tempfile.mkstemp(dir=directory)
        os.close(handle)
        self.log = Path(log)
        self.ran: list[str] = []
        self.process = subprocess.Popen(
            [sys.executable, "-c", TEST_PROCESS, log, str(time_limit)], cwd=ROOT,
            # The processes share the recordings that the tests draw and decode, see tests/generated.py.
            env={**os.environ, "OMP_NUM_THREADS": "2", "TACTICUE_TEST_SHARED": str(directory)},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )

    def answer(self) -> dict[str, object] | None:
        """What the process says next, or None when it ended without a word."""

        line = self.process.stdout.readline()
        return json.loads(line) if line.endswith("\n") else None

    def run(self, unit: str) -> dict[str, object] | None:
        self.ran.append(unit)
        try:
            print(json.dumps(unit), file=self.process.stdin, flush=True)
        except BrokenPipeError:
            return None
        return self.answer()

    def output(self) -> str:
        return self.log.read_text(encoding="utf-8", errors="replace")

    def stop(self) -> int:
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        self.process.stdout.close()
        return self.process.wait()


def noted_seconds() -> dict[str, float]:
    return json.loads(TEST_SECONDS.read_text(encoding="utf-8")) if TEST_SECONDS.is_file() else {}


def share_out(found: dict[str, int], parts: int) -> list[list[str]]:
    """Give each part about the same work, slowest first. A unit without a known time counts as one second."""

    known = noted_seconds()
    shares: list[list[str]] = [[] for _ in range(parts)]
    load = [0.0] * parts
    for unit in sorted(found, key=lambda name: (-known.get(name, 1), name)):
        least = load.index(min(load))
        shares[least].append(unit)
        load[least] += known.get(unit, 1)
    return shares


def run_python_tests(jobs: int, time_limit: float, part: int, parts: int) -> dict[str, object]:
    """Run one part of the backend tests. A test that was found but did not run is a failure."""

    rows: list[dict[str, object]] = []
    failed: list[str] = []
    lock = threading.Lock()
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        first = TestProcess(directory, time_limit)
        others = [TestProcess(directory, time_limit) for _ in range(jobs - 1)]
        found = first.answer()
        if found is None:
            code = first.stop()
            for process in others:
                process.stop()
            output = first.output()
            hint = ". The packages that the tests need are in requirements-dev.txt" if "No module named" in output else ""
            raise SystemExit(f"{output}\nFAILED: the backend tests could not be listed, exit code {code}, see above{hint}")
        shares = share_out(found, parts)
        waiting = iter(shares[part - 1])

        def fail(unit: str, text: str) -> None:
            with lock:
                failed.append(unit)
                print(f"FAILED {unit}: {text}", flush=True)

        def work(process: TestProcess) -> None:
            listed = found if process is first else process.answer()
            while listed == found:
                with lock:
                    unit = next(waiting, None)
                if unit is None:
                    break
                started = time.perf_counter()
                outcome = process.run(unit)
                seconds = time.perf_counter() - started
                row = {"name": unit, "seconds": seconds, **(outcome or {"ran": 0, "ok": False, "skipped": []})}
                text = f"ran {row['ran']} of {found[unit]} in {seconds:.1f} s"
                with lock:
                    rows.append(row)
                if row["ok"] and row["ran"] == found[unit]:
                    with lock:
                        print(f"ok     {unit}: {text}", flush=True)
                    continue
                if outcome is None:
                    text += f", and its process ended with exit code {process.stop()}"
                fail(unit, f"{text}\n{process.output()}\nBefore it, the same process ran: {', '.join(process.ran[:-1]) or 'nothing'}")
                if outcome is None:
                    process = TestProcess(directory, time_limit)
                    listed = process.answer()
            else:
                fail("a test process", f"it found other tests than the first one\n{process.output()}")
            code = process.stop()
            if code:
                fail("a test process", f"it ended with exit code {code} after its last test\n{process.output()}")

        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(work, (first, *others)))
    missing = set(shares[part - 1]) - {row["name"] for row in rows}
    seconds = {row["name"]: round(row["seconds"], 1) for row in sorted(rows, key=lambda row: -row["seconds"])}
    noted = noted_seconds()
    slow = {unit: value for unit, value in seconds.items() if value > NOTED_FROM_SECONDS and unit not in noted}
    for unit, value in slow.items():
        print(f"NOTE   {unit} took {value} s and has no line in tools/{TEST_SECONDS.name}", flush=True)
    return {
        "part": f"{part}/{parts}",
        # Equal in all parts only when they shared out the same tests in the same way.
        "shares_sha256": hashlib.sha256(json.dumps([found, shares]).encode()).hexdigest(),
        "found_in_all_parts": sum(found.values()),
        "expected": sum(found[unit] for unit in shares[part - 1]),
        "ran": sum(row["ran"] for row in rows),
        "skipped": dict(skip for row in rows for skip in row["skipped"]),
        "failed": sorted(failed) + [f"{unit} was not run" for unit in sorted(missing)],
        "slow_without_noted_seconds": slow,
        "seconds": seconds,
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
    parser.add_argument("--time-limit", type=float, default=300, help="seconds after which a test that hangs fails (default: 300)")
    parser.add_argument("--fail-on-new-skips", action="store_true", help="fail when a test outside KNOWN_SKIPS is skipped")
    parser.add_argument("--part", type=part_of, default=(1, 1), help="run one part of the backend tests, such as 2/4")
    args = parser.parse_args()
    results = []
    for name in args.only or (PYTHON_TESTS, *COMMANDS):
        print(f"\n== {name} ==", flush=True)
        started = time.perf_counter()
        if name == PYTHON_TESTS:
            tests = run_python_tests(args.jobs, args.time_limit, *args.part)
            new_skips = sorted(tests["skipped"].keys() - KNOWN_SKIPS) if args.fail_on_new_skips else []
            for test in new_skips:
                print(f"FAILED {test} was skipped: {tests['skipped'][test]}", flush=True)
            passed, details = tests["ran"] > 0 and not tests["failed"] and not new_skips, {"tests": tests}
        else:
            command, cwd = COMMANDS[name]
            exit_code = subprocess.run(command, cwd=cwd, env={**os.environ, "PYTHON": sys.executable}, check=False).returncode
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
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if payload["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
