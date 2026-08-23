#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wayfinder.evaluation import evaluate_fixture, load_fixture, validate_corpus, validate_fixture


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and evaluate Wayfinder Ground Truth fixtures")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("paths", nargs="*", type=Path)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("truth", type=Path)
    evaluate.add_argument("prediction", type=Path)
    args = parser.parse_args()

    if args.command == "evaluate":
        print(json.dumps(evaluate_fixture(load_fixture(args.truth), load_fixture(args.prediction)).to_dict(), indent=2))
        return 0

    paths = args.paths or sorted((Path("tests") / "ground_truth").glob("*.json"))
    paths = [path for path in paths if path.name != "schema.json"]
    fixtures = []
    failed = False
    for path in paths:
        fixture = load_fixture(path)
        fixtures.append(fixture)
        result = validate_fixture(fixture, base_dir=path.parent)
        status = "valid" if result.valid else "invalid"
        print(f"{path}: {status}; {result.media_message}")
        for error in result.errors:
            print(f"  - {error}")
        failed |= not result.valid
    corpus = validate_corpus(fixtures)
    print(json.dumps({"corpus_valid": corpus.valid, **corpus.__dict__}, indent=2))
    return int(failed or not corpus.valid)


if __name__ == "__main__":
    raise SystemExit(main())
