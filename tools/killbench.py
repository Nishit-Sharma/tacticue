#!/usr/bin/env python3
"""Read the kills of each round of one recording, straight from the picture, and write them for tools/score_kills.py.

Only the killfeed reader and its tracker run, without the second look and the settling of kills that the app adds.
The code comes from the checkout that is named first, so that two versions can be compared.

The rounds file is JSON: {"rounds": [[number, start second, end second, anything], ...]}. Reading starts 4 seconds
before a round and stops 4 seconds after it. Each round runs in its own process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


MARGIN_S = 4


class SavedText:
    """Stands in for the text recognition of the killfeed. Counts its failures and can keep its answers in a file.

    A saved answer belongs to the picture alone, so use a new folder after a change to how text is recognized."""

    def __init__(self, killfeed, file: Path | None) -> None:
        self.killfeed, self.file = killfeed, file
        self.recognize = killfeed._apple_vision_ocr
        self.answers = json.loads(file.read_text(encoding="utf-8")) if file and file.exists() else {}
        self.loaded = len(self.answers)
        self.errors: dict[str, int] = {}

    def __call__(self, pixels, roster):
        key = hashlib.sha1(pixels.tobytes() + str(pixels.shape).encode()).hexdigest()
        if key in self.answers:
            saved = self.answers[key]
            return None if saved is None else tuple(self.killfeed.OCRBox(*box) for box in saved)
        try:
            boxes = self.recognize(pixels, roster)
        except self.killfeed._UnreadableOCR as error:
            cause = repr(error.__cause__)[:200]
            self.errors[cause] = self.errors.get(cause, 0) + 1
            raise
        self.answers[key] = None if boxes is None else [
            [box.text, box.confidence, box.x, box.y, box.width, box.height] for box in boxes
        ]
        return boxes

    def save(self) -> None:
        if self.file and len(self.answers) != self.loaded:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.file.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.answers), encoding="utf-8")
            temporary.replace(self.file)


def read_round(args: argparse.Namespace, number: int, start_s: int, end_s: int) -> dict[str, object]:
    """Read one round and return its kills, with how often each kind of coverage and each failure occurred."""

    sys.path.insert(0, str(args.checkout))
    from wayfinder.extraction import killfeed
    from wayfinder.extraction.contract import CoverageState
    from wayfinder.extraction.decode import DecodePlan, visit_selective
    from wayfinder.extraction.layouts import identify_layout, load_layout_registry
    from wayfinder.extraction.vision import roster
    from wayfinder.recorded_context import default_recorded_context

    context = default_recorded_context(args.checkout)
    players, _ = roster(
        context.map_game_context(args.match, args.map), context.metadata.resolve_team(args.team), None
    )
    if not players:
        raise SystemExit(f"map {args.map} of {args.match} has no known players for {args.team}")
    registry = load_layout_registry(args.layouts or args.checkout / "data/vision/layouts.json")
    text = SavedText(killfeed, args.ocr_cache and args.ocr_cache / f"r{number}.json")
    facts, coverage = [], {}

    def visit(frame) -> None:
        match = identify_layout(frame, registry=registry, coverage=CoverageState.VISIBLE)
        sample = reader.read(
            frame, match.layout, players, round_id=str(number),
            coverage=match.coverage if match.layout is None else CoverageState.VISIBLE,
        )
        state = sample.coverage.value + ("/incomplete" if getattr(sample, "incomplete", False) else "")
        coverage[state] = coverage.get(state, 0) + 1
        facts.extend(tracker.observe(sample))

    started = time.time()
    times = range(max(0, start_s - MARGIN_S) * 1_000, (end_s + MARGIN_S) * 1_000, args.step)
    plan = DecodePlan.requested(timestamps_ms=tuple(times))
    killfeed._apple_vision_ocr = text
    try:
        reader, tracker = killfeed.KillfeedReader(), killfeed.KillfeedTracker()
        visit_selective(args.recording, plan, visit, source_id=args.recording_sha256)
        facts.extend(tracker.flush())
    finally:
        killfeed._apple_vision_ocr = text.recognize
    text.save()
    return {
        "round": number,
        "coverage": coverage,
        "ocr_errors": text.errors,
        "seconds": round(time.time() - started, 1),
        "kills": [
            {
                "ms": fact.timestamp_ms, "end_ms": fact.end_ms,
                "killer": fact.value.killer, "victim": fact.value.victim, "confidence": round(fact.confidence, 3),
            }
            for fact in sorted(facts, key=lambda fact: fact.timestamp_ms)
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkout", type=lambda value: Path(value).resolve(), help="folder of the TactiCue version to run")
    parser.add_argument("output", type=Path, help="file to write the kills to")
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--recording-sha256", required=True, help="the layout of the picture is found by it")
    parser.add_argument("--rounds-file", type=Path, required=True, help="when each round starts and ends in whole seconds, see above")
    parser.add_argument("--match", required=True, help="key of the match in data/competitive")
    parser.add_argument("--map", type=int, required=True, help="number of the map in the match, from 1")
    parser.add_argument("--team", required=True, help="the team that the report is about")
    parser.add_argument("--layouts", type=Path, help="layout file (default: data/vision/layouts.json of the checkout)")
    parser.add_argument("--ocr-cache", type=Path, help="folder that keeps recognized text for the next run")
    parser.add_argument("--step", type=int, default=500, help="milliseconds between pictures (default: 500)")
    parser.add_argument("-j", "--jobs", type=int, default=4, help="rounds at a time (default: 4)")
    parser.add_argument("--rounds", help="read only these rounds, such as 1,2")
    args = parser.parse_args()
    wanted = {int(number) for number in args.rounds.split(",")} if args.rounds else None
    listed = json.loads(args.rounds_file.read_text(encoding="utf-8"))["rounds"]
    windows = [(number, start, end) for number, start, end, *_ in listed if not wanted or number in wanted]
    with ProcessPoolExecutor(args.jobs) as pool:
        rounds = list(pool.map(read_round, [args] * len(windows), *zip(*windows)))
    args.output.write_text(json.dumps({"step": args.step, "rounds": rounds}, indent=1), encoding="utf-8")
    counts = {row["round"]: len(row["kills"]) for row in rounds}
    print(args.output, sum(counts.values()), "kills", counts)
    print({row["round"]: (row["seconds"], row["coverage"], row["ocr_errors"]) for row in rounds})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
