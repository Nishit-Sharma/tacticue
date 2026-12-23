"""Notice a change in what the app reads whose author did not raise READER_VERSION.

The pictures are drawn, because the repository holds no pictures of real broadcasts, and are always the same. What the app
reads in them is saved in fixtures/reader_version/readings.json with the version that read it. After raising the version,
save the new readings with

    python -m tests.test_saved_readings --save

They cover the scoreboard's type and cells, the rounds, the killfeed's rows, times and kills. The text in the pictures is
given to the readers, so what macOS makes of real letters has a test of its own, which only a Mac can run. Abilities and the
spike are not covered, because the reviewed files that read them are not in the repository.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from tests.killfeed_video import ROOT, SERIES, players
from tests.recognized_video import CHAMPIONS, CHINA_2025, LEAGUE, SECONDS, TYPES, Reader, draw
from wayfinder import reader_version, scoreboard_rounds
from wayfinder.extraction import killfeed, layout_recognition, scoreboard, vision
from wayfinder.extraction.contract import Frame
from wayfinder.extraction.decode import DecodeStats
from wayfinder.extraction.layout_recognition import SCOREBOARD_TYPES
from wayfinder.extraction.layouts import crop_region, load_layout_registry
from wayfinder.game_state import reconstruct_game_state
from wayfinder.recorded_context import default_recorded_context
from wayfinder.scoreboard_rounds import read_timeline

SAVED = Path(__file__).with_name("fixtures") / "reader_version" / "readings.json"
SOURCE = "a" * 64
# A kill, two that follow each other quickly, one right after the round that a cut hides, and one in the next round.
ROWS = ((8.0, 12.5), (9.4, 13.9), (9.6, 14.1), (16.4, 18.0), (25.0, 29.5))
RAISE = ("The app reads the drawn pictures differently than version {} did. If that is meant, raise READER_VERSION in "
         "wayfinder/reader_version.py and run: python -m tests.test_saved_readings --save")


class Pictures:
    """The drawn recording, ten pictures a second, in place of a decoded file."""

    def __init__(self, layout_id, size):
        self.drawing, self.size, self.drawn = {"regions": TYPES[layout_id], "rows": ROWS, "size": size}, size, {}

    def visit(self, _source, plan, visitor, *, source_id=None, **_options):
        times = sorted({min(round(time / 100), SECONDS * 10 - 1) for time in plan.timestamps_ms})
        for index in times:
            if index not in self.drawn:
                self.drawn[index] = draw(index / 10, **self.drawing)
            visitor(Frame(source_id or SOURCE, index * 100, index, *self.size, self.drawn[index]))
        return DecodeStats(len(plan.timestamps_ms), 0, len(times), 0), 10.0


@contextmanager
def _patched(pictures, text):
    """The pictures in place of a file, and a stand-in for text recognition that knows what they show."""

    patches = [mock.patch.object(module, "visit_selective", pictures.visit)
               for module in (layout_recognition, scoreboard, vision)]
    patches += [mock.patch.object(module, "_apple_vision_ocr", text) for module in (killfeed, scoreboard)]
    for patch in patches:
        patch.start()
    try:
        yield
    finally:
        for patch in patches:
            patch.stop()


def read(layout_id, size):
    """What the app reads in one drawn recording, without any words."""

    end_ms, context = SECONDS * 1_000, default_recorded_context(ROOT)
    with _patched(Pictures(layout_id, size), Reader(ROWS, regions=TYPES[layout_id], size=size)):
        found = layout_recognition.recognize_layout("drawn", source_sha256=SOURCE, end_ms=end_ms)
        if found.layout_id is None:
            return {"layout": None}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "layouts.json"
            saved = found.saved(SOURCE)
            path.write_text(json.dumps({key: saved[key] for key in ("schema_version", "layouts")}))
            layout, = load_layout_registry(path).layouts
            signals, _summary = scoreboard.read_scoreboard("drawn", source_sha256=SOURCE, layout=layout, end_ms=end_ms)
            catalog = context.metadata
            teams = ("fnatic", "koi")
            timeline = read_timeline(
                signals, start_ms=0, end_ms=end_ms, side_colors=dict(layout.side_colors), resolve_team=catalog.resolve_team,
                match_teams=teams, target="fnatic", team_name=context.team_name)
            state = reconstruct_game_state(timeline.intervals, timeline.signals, gaps=timeline.gaps)
            candidate = SimpleNamespace(series_key=SERIES, ordinal=1, official_map="Ascent", team_keys=teams,
                                        start_ms=0, end_ms=end_ms)
            result = vision.extract_candidate(
                source_path=Path("drawn"), source_sha256=SOURCE, readable_end_ms=end_ms, candidate=candidate,
                game_state=state, game_id=1, target_team="Fnatic", meta_window_id=context.windows[0].id,
                recorded_context=context, adapters=vision.load_production_vision_adapters(ROOT), layout_path=path)
    return {
        "layout": found.layout_id,
        "scoreboard": changes(signals),
        "rounds": [[row.number, row.start_ms, row.live_start_ms, row.resolution_ms, row.end_ms, row.score_before,
                    row.score_after, row.winner, row.side and row.side.value,
                    [[gap.code, gap.start_ms, gap.end_ms] for gap in row.ambiguities]] for row in state.rounds],
        "rows": [[fact.timestamp_ms, fact.end_ms, fact.kind.value, fact.value.killer, fact.value.victim,
                  round(fact.confidence, 2), fact.coverage.value,
                  [text for text in fact.evidence if not text.startswith(("crop-", "before-", "after-"))]]
                 for fact in result.facts],
        "kills": [[row.kind.value, row.round_number, row.start_ms, row.end_ms, row.value.killer, row.value.victim,
                   row.clip.start_ms, row.clip.end_ms] for row in result.observations],
        "samples": [[row["lane"], row["timestamp_ms"], row["end_ms"], row["coverage"]] for row in result.coverage],
        "notices": [[row.kind.value, row.round_number] for row in result.unknowns],
    }


def changes(signals):
    """The scoreboard each time that something besides its clock changes, with the clock then."""

    rows = []
    for row in signals:
        said = [row.overlay_present, row.round_number, row.left_score, row.right_score, row.left_team_name,
                row.right_team_name, row.left_team_color, row.right_team_color, list(row.conflicts)]
        if not rows or rows[-1][2:] != said:
            rows.append([row.timestamp_ms, row.timer_seconds, *said])
    return rows


def all_readings():
    return json.loads(json.dumps({
        f"{layout_id} {width}x{height}": read(layout_id, (width, height))
        for layout_id, (width, height) in ((LEAGUE, (1280, 720)), (CHAMPIONS, (1920, 1080)), (CHINA_2025, (1280, 720)))}))


def problem(version, readings, saved):
    """What is wrong with these readings by this version, or None."""

    if readings != saved["readings"]:
        return RAISE.format(saved["reader_version"]) if version == saved["reader_version"] else (
            "The readings of the new version are not saved yet. Run: python -m tests.test_saved_readings --save")
    return None if version == saved["reader_version"] else (
        "READER_VERSION changed, but these readings did not. Save them with: python -m tests.test_saved_readings --save")


class SavedReadingsTests(unittest.TestCase):
    maxDiff = 4_000

    @classmethod
    def setUpClass(cls):
        cls.readings, cls.saved = all_readings(), json.loads(SAVED.read_text(encoding="utf-8"))

    def test_the_readings_are_those_of_the_version(self):
        said = problem(reader_version.READER_VERSION, self.readings, self.saved)
        if said:
            self.assertEqual(self.readings, self.saved["readings"], said)
            self.fail(said)

    def test_the_pictures_show_the_readers_something(self):
        for name, seen in self.readings.items():
            with self.subTest(name=name):
                self.assertEqual(seen["layout"], name.split(" ")[0])
                self.assertEqual([row[0] for row in seen["rounds"]], [1, 2])
                # The killfeed is drawn for the smaller size only.
                self.assertEqual(len(seen["kills"]), len(ROWS) if name.endswith("1280x720") else 0)

    def test_only_a_change_in_the_readings_asks_for_a_new_version(self):
        name, version = f"{LEAGUE} 1280x720", self.saved["reader_version"]

        def after(module, constant, value):
            with mock.patch.object(module, constant, value):
                return {**self.readings, name: json.loads(json.dumps(read(LEAGUE, (1280, 720))))}

        self.assertIsNone(problem(version, after(scoreboard_rounds, "KILLS_MISSING", "Other words."), self.saved))
        # The colors of the two scores tell who attacks.
        changed = after(scoreboard, "_MIN_COLOR", 0.99)
        self.assertIn("raise READER_VERSION", problem(version, changed, self.saved))
        self.assertIn("not saved yet", problem(version + 1, changed, self.saved))
        self.assertIn("these readings did not", problem(version + 1, self.readings, self.saved))


def written(frame, layout, name, text):
    """Write white text on the dark cell of a drawn picture, as large as a broadcast does."""

    x, y, width, height = crop_region(frame, layout, name).source_xywh
    big = np.zeros((120, 80 * len(text) + 80, 3), dtype=np.uint8)
    cv2.putText(big, text, (20, 90), cv2.FONT_HERSHEY_DUPLEX, 2.4, (255, 255, 255), 6, cv2.LINE_AA)
    left, top, wide, tall = cv2.boundingRect(big[:, :, 0])
    scale = min(height * 0.6 / tall, width * 0.9 / wide)
    small = cv2.resize(big[top : top + tall, left : left + wide], (round(wide * scale), round(tall * scale)),
                       interpolation=cv2.INTER_AREA)
    cell = frame.pixels[y : y + height, x : x + width]
    cell[:] = 40
    at = (height - small.shape[0]) // 2, (width - small.shape[1]) // 2
    cell[at[0] : at[0] + small.shape[0], at[1] : at[1] + small.shape[1]] = np.maximum(small, 40)


def lettered(second, number, clock, score):
    """A drawn picture of the league's scoreboard with real letters, and its layout."""

    layout = next(row for row in load_layout_registry(SCOREBOARD_TYPES).layouts if row.layout_id == LEAGUE)
    layout = replace(layout, width=1920, height=1080)
    pixels = draw(second, regions=TYPES[LEAGUE], size=(1920, 1080), board=lambda _second: (number, score, clock))
    frame = Frame(SOURCE, round(second * 1_000), 0, 1920, 1080, pixels)
    for name, text in (("scoreboard_round", f"ROUND {number}"), ("scoreboard_clock", f"{clock // 60}:{clock % 60:02d}"),
                       ("scoreboard_left_team", "MKOI"), ("scoreboard_right_team", "FNC")):
        written(frame, layout, name, text)
    return frame, layout


class RealTextTests(unittest.TestCase):
    """What the Mac's own text recognition makes of letters. It has no version of ours, so this compares with the truth."""

    def setUp(self):
        if killfeed._apple_vision_modules() is None:
            self.skipTest("macOS text recognition is unavailable")

    def test_the_scoreboard_is_read_as_drawn(self):
        for number, clock, score in ((3, 83, (0, 2)), (12, 45, (5, 6)), (21, 9, (12, 8))):
            with self.subTest(number=number):
                frame, layout = lettered(10, number, clock, score)
                seen = scoreboard.ScoreboardReader(layout).read(frame)
                self.assertEqual((seen.round_number, seen.timer_seconds, (seen.left_score, seen.right_score)),
                                 (number, clock, score), "What this Mac reads changed. If a change of the app did that, "
                                                         "raise READER_VERSION")


def save():
    saved = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.is_file() else None
    readings, version = all_readings(), reader_version.READER_VERSION
    if saved is not None and "--drawings-changed" not in sys.argv and version <= saved["reader_version"] and (
            readings != saved["readings"]):
        raise SystemExit(f"Nothing was saved. {RAISE.format(saved['reader_version'])} If only the drawings in the tests "
                         "changed and no reader did, add --drawings-changed.")
    # One line for each part, so that a difference shows what changed.
    parts = ",\n".join(f"  {json.dumps(name)}: {{\n" + ",\n".join(
        f"    {json.dumps(part)}: {json.dumps(value)}" for part, value in seen.items()) + "\n  }"
        for name, seen in readings.items())
    SAVED.write_text(f'{{"reader_version": {version}, "readings": {{\n{parts}\n}}}}\n', encoding="utf-8")
    print(f"Saved what version {version} reads in {SAVED.relative_to(ROOT)}")


if __name__ == "__main__":
    save() if "--save" in sys.argv else unittest.main()
