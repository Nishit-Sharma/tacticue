#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the local Wayfinder API and UI")
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    npm = shutil.which("npm")
    if npm is None:
        parser.error("npm is required")
    if not (ROOT / "website" / "node_modules" / ".bin" / "next").is_file():
        parser.error("website dependencies are missing; run: cd website && npm ci")

    environment = os.environ.copy()
    environment.setdefault("BACKEND_URL", "http://127.0.0.1:8000")
    environment.setdefault("NEXT_PUBLIC_BACKEND_URL", "http://127.0.0.1:8000")
    api_command = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]
    if args.reload:
        api_command.append("--reload")
    processes = [
        subprocess.Popen(api_command, cwd=ROOT, env=environment),
        subprocess.Popen([npm, "run", "dev"], cwd=ROOT / "website", env=environment),
    ]
    exit_code = 0
    try:
        while all(process.poll() is None for process in processes):
            time.sleep(0.25)
        exit_code = next(
            (process.returncode for process in processes if process.returncode is not None),
            0,
        )
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
