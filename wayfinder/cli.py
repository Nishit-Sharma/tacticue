from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .artifacts import ArtifactStore
from .ingest import Ingestor
from .store import WayfinderStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest local or YouTube/Twitch VOD sources")
    parser.add_argument("sources", nargs="*")
    parser.add_argument("--bulk", action="append", default=[], metavar="FILE")
    parser.add_argument("--target-team")
    parser.add_argument("--data-dir", type=Path, default=Path(".wayfinder"))
    args = parser.parse_args()

    store = WayfinderStore(args.data_dir / "wayfinder.sqlite3")
    ingestor = Ingestor(store=store, artifacts=ArtifactStore(args.data_dir / "artifacts"))
    results = ingestor.ingest_many(args.sources, target_team_hint=args.target_team)
    all_results = list(results.results)
    all_errors = list(results.errors)
    for bulk_file in args.bulk:
        bulk = ingestor.ingest_bulk_file(bulk_file, target_team_hint=args.target_team)
        all_results.extend(bulk.results)
        all_errors.extend(bulk.errors)
    print(
        json.dumps(
            {
                "results": [asdict(item) for item in all_results],
                "errors": [asdict(item) for item in all_errors],
            },
            indent=2,
        )
    )
    store.close()
    return bool(all_errors)


if __name__ == "__main__":
    raise SystemExit(main())
