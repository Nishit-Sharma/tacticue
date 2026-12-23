#!/usr/bin/env python3
"""Compare the kills that tools/killbench.py read with labels made by a person.

A read kill matches a labelled one in the same round with the same killer and victim, at most 1.5 seconds away.
Each kill is matched once. A read kill more than 1.5 seconds after the last labelled kill of its round is counted
apart, as post-round. Rounds without labels are not scored.

A label folder holds rounds.csv with the column round_number, and kills.csv with the columns round_number, video_ms,
killer and victim.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


TOLERANCE_MS = 1_500


def read_labels(folder: Path) -> dict[int, list[dict[str, str]]]:
    """Return the labelled kills of each round, also of a round without kills."""

    with open(folder / "rounds.csv", encoding="utf-8-sig", newline="") as file:
        rounds: dict[int, list[dict[str, str]]] = {int(row["round_number"]): [] for row in csv.DictReader(file)}
    with open(folder / "kills.csv", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            rounds[int(row["round_number"])].append(row)
    return rounds


def _players(kill: dict) -> tuple[str, str]:
    return kill["killer"].casefold(), kill["victim"].casefold()


def match_round(labels: list[dict], kills: list[dict]) -> dict[str, list]:
    """Match the kills of one round, label by label, each with the nearest read kill that is left."""

    left = list(kills)
    result: dict[str, list] = {"errors_ms": [], "missed": [], "extra": [], "post_round": []}
    for label in labels:
        labelled_ms = int(label["video_ms"])
        near = [kill for kill in left
                if _players(kill) == _players(label) and abs(kill["ms"] - labelled_ms) <= TOLERANCE_MS]
        if near:
            nearest = min(near, key=lambda kill: abs(kill["ms"] - labelled_ms))
            left.remove(nearest)
            result["errors_ms"].append(nearest["ms"] - labelled_ms)
        else:
            result["missed"].append(label)
    last_ms = max((int(label["video_ms"]) for label in labels), default=None)
    for kill in left:
        late = last_ms is not None and kill["ms"] > last_ms + TOLERANCE_MS
        result["post_round" if late else "extra"].append(kill)
    return result


def score(kills_by_round: dict[int, list[dict]], label_folders: list[Path]) -> dict[str, list]:
    """Print what differs in each round and return everything found, over all label folders."""

    total: dict[str, list] = {"errors_ms": [], "missed": [], "extra": [], "post_round": []}
    for folder in label_folders:
        for number, labels in sorted(read_labels(folder).items()):
            kills = kills_by_round.get(number, [])
            found = match_round(labels, kills)
            for name, word in (("missed", "MISSED"), ("extra", "EXTRA"), ("post_round", "POST-ROUND")):
                for kill in found[name]:
                    print(word, number, kill)
            print(f"round {number}: labels {len(labels)}, detected {len(kills)}")
            for name, values in found.items():
                total[name] += values
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kills", type=Path, help="the file that tools/killbench.py wrote")
    parser.add_argument("labels", type=Path, nargs="+", help="a label folder")
    args = parser.parse_args()
    rounds = json.loads(args.kills.read_text(encoding="utf-8"))["rounds"]
    found = score({row["round"]: row["kills"] for row in rounds}, args.labels)
    errors = sorted(found["errors_ms"])
    timing = f"min {errors[0]}, median {errors[len(errors) // 2]}, max {errors[-1]}" if errors else "none, nothing matched"
    print(f"matched {len(errors)}, missed {len(found['missed'])}, extra {len(found['extra'])}, "
          f"post-round {len(found['post_round'])}; timing error ms {timing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
