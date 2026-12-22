"""Recognise from the picture which known scoreboard type a recording shows.

The regions of a type are used only when many pictures agree with the rules of the game. A type
that is not known is refused, because wrong regions would give wrong Rounds and kills.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from .contract import Frame
from .decode import DecodePlan, visit_selective
from .hud import HUDSignal
from .killfeed import prove_text_recognition
from .layouts import LayoutProfile, crop_region, frame_pixel_array, load_layout_registry
from .scoreboard import TEXT_FAILED, OCRFunction, ScoreboardReader


LAYOUT_RULE_VERSION = "layout-recognition@1.2"
SCOREBOARD_TYPES = Path(__file__).parents[2] / "data" / "vision" / "scoreboard-types.json"
FULL_SIZE = (1920, 1080)
SIZES = (FULL_SIZE, (1280, 720))

# How the recording is sampled: this many pictures, but never closer or further apart than this.
_PICTURES = 150
_MIN_STEP_MS, _MAX_STEP_MS = 1_000, 20_000

# What makes a type certain.
MIN_COUNTED = 10
MIN_SPAN_MS = 20_000
MIN_CLOCK_PAIRS = 3
MIN_ROUNDS_IN_A_ROW = 3
# A short clip can show fewer Rounds. Then the scoreboard must be in this share of all pictures.
MIN_SHARE = 0.25
MIN_LEAD = 5
_CLOCK_TOLERANCE_S = 1.5

# A score digit is this share of its cell high in every type, and clear of the cell's top and bottom.
# A picture that was shrunk or enlarged has digits of another height.
_DIGIT_HEIGHT, _DIGIT_HEIGHT_TOLERANCE = 0.76, 0.04
_DIGIT_MARGIN = 0.02
_MIN_SHAPE_HEIGHT = 0.35
_MIN_BRIGHTNESS = 150
# The top edge of the round label is this far above the middle of its cell, as a share of the picture's height
# (4 lines at 1080p, give or take 4). Only the edge is used, because soft letters touch and the clock is close below.
_LABEL_TOP, _LABEL_TOLERANCE = 4 / 1080, 4 / 1080


@dataclass(frozen=True)
class Recognition:
    """The decision about one recording, with the numbers it rests on."""

    layout_id: str | None
    width: int
    height: int
    pictures: int = 0
    step_ms: int = 0
    unread: int = 0
    counts: dict[str, dict[str, int]] | None = None

    @property
    def known_size(self) -> bool:
        return (self.width, self.height) in SIZES

    def saved(self, source_sha256: str) -> dict[str, Any]:
        """The decision: the contents of a layout file that names this one recording, or no layout, and the numbers."""

        types = json.loads(SCOREBOARD_TYPES.read_text(encoding="utf-8"))
        return {
            "schema_version": types["schema_version"],
            "layouts": [
                {
                    **row,
                    "width": self.width,
                    "height": self.height,
                    "source_only": True,
                    "source_sha256": [source_sha256],
                    "killfeed_scale": FULL_SIZE[1] / self.height,
                }
                for row in types["layouts"]
                if row["layout_id"] == self.layout_id
            ],
            "recognition": {
                "rule": LAYOUT_RULE_VERSION,
                "picture": [self.width, self.height],
                "pictures": self.pictures,
                "step_ms": self.step_ms,
                "unread": self.unread,
                "counts": self.counts or {},
            },
        }


def recognize_layout(
    source: str | Path, *, source_sha256: str, end_ms: int, ocr: OCRFunction | None = None
) -> Recognition:
    """Look at pictures from the whole recording and accept a type only when it is certain."""

    size: list[tuple[int, int]] = []
    _visit(source, (0,), lambda frame: size.append((frame.width, frame.height)), source_sha256)
    width, height = size[0]
    if (width, height) not in SIZES:
        return Recognition(None, width, height)
    readers = {
        layout.layout_id: ScoreboardReader(replace(layout, width=width, height=height), ocr=ocr)
        for layout in load_layout_registry(SCOREBOARD_TYPES).layouts
    }
    readings: dict[str, list[HUDSignal]] = {name: [] for name in readers}
    step_ms = min(_MAX_STEP_MS, max(_MIN_STEP_MS, end_ms // _PICTURES))
    times = range(0, end_ms, step_ms)

    def look(frame: Frame) -> None:
        labelled = False
        for name, reader in readers.items():
            # The 2025 Chinese scoreboard is almost the size of the league's. An English label settles which one it is.
            if labelled and reader.layout.label_language != "en-US":
                continue
            if scoreboard_in_place(frame, reader.layout):
                if ocr is None and not any(readings.values()):
                    prove_text_recognition()
                readings[name].append(reader.read(frame))
                labelled = labelled or bool(readings[name][-1].overlay_present)

    _visit(source, times, look, source_sha256)
    counts = {name: count_pictures(rows, step_ms) for name, rows in readings.items()}
    unread = {row.timestamp_ms for rows in readings.values() for row in rows if TEXT_FAILED in row.conflicts}
    return Recognition(decide(counts, len(times)), width, height, len(times), step_ms, len(unread), counts)


def decide(counts: dict[str, dict[str, int]], pictures: int) -> str | None:
    """The one type that passes every test, or None."""

    accepted = [
        name
        for name, row in counts.items()
        if row["counted"] >= MIN_COUNTED
        and row["span_ms"] >= MIN_SPAN_MS
        and row["clock_pairs"] >= MIN_CLOCK_PAIRS
        and (row["rounds_in_a_row"] >= MIN_ROUNDS_IN_A_ROW or row["counted"] >= MIN_SHARE * pictures)
        and all(row["counted"] >= MIN_LEAD * other["counted"] for key, other in counts.items() if key != name)
    ]
    return accepted[0] if len(accepted) == 1 else None


def count_pictures(readings: Sequence[HUDSignal], step_ms: int) -> dict[str, int]:
    """Count the pictures of one type that follow the rules of the game and show the usual two teams."""

    rows = [(row, _teams(row)) for row in readings if _follows_the_rules(row)]
    usual = max(Counter(teams for _row, teams in rows if teams).items(), key=lambda item: item[1], default=(None, 0))[0]
    shown = [row for row, teams in rows if teams and all(_same_name(*pair) for pair in zip(teams, usual))]
    numbers = {row.round_number for row in shown}
    return {
        "counted": len(shown),
        "span_ms": shown[-1].timestamp_ms - shown[0].timestamp_ms if shown else 0,
        "clock_pairs": sum(_runs_down(*pair, step_ms) for pair in zip(shown, shown[1:])),
        "rounds_in_a_row": max((_run_from(number, numbers) for number in numbers), default=0),
    }


def scoreboard_in_place(frame: Frame, layout: LayoutProfile) -> bool:
    """Whether the score digits and the round label sit where this type has them, at its size, within a few lines.

    Another type cuts the digits. A moved or resized picture can pass every other test, but its
    killfeed is then somewhere else.
    """

    return all(
        _digit_in_place(frame, layout, name) for name in ("scoreboard_left_score", "scoreboard_right_score")
    ) and _label_in_place(frame, layout)


def _digit_in_place(frame: Frame, layout: LayoutProfile, name: str) -> bool:
    light, top, height = _light(frame, layout, name)
    shapes = _shapes(light, max(_MIN_BRIGHTNESS, (float(np.median(light)) + float(light.max())) / 2))
    tall_shapes = [row for row in shapes if row[cv2.CC_STAT_HEIGHT] > height * _MIN_SHAPE_HEIGHT]
    if not tall_shapes:
        return False
    digit = max(tall_shapes, key=lambda row: row[cv2.CC_STAT_AREA])
    first = (digit[cv2.CC_STAT_TOP] - top) / height
    tall = digit[cv2.CC_STAT_HEIGHT] / height
    return (
        first > _DIGIT_MARGIN
        and first + tall < 1 - _DIGIT_MARGIN
        and abs(tall - _DIGIT_HEIGHT) <= _DIGIT_HEIGHT_TOLERANCE
    )


def _label_in_place(frame: Frame, layout: LayoutProfile) -> bool:
    light, top, height = _light(frame, layout, "scoreboard_round")
    rows = np.percentile(light, 90, axis=1) - float(np.median(light[top : top + height]))
    edge = int(np.argmax(rows > rows[top : top + height].max() / 2))
    above = (top + height / 2 - edge) / frame.height
    return abs(above - _LABEL_TOP) <= _LABEL_TOLERANCE


def _light(frame: Frame, layout: LayoutProfile, name: str) -> tuple[Any, int, int]:
    """The brightness of a cell and of half its height more above and below, where the cell starts, and its height."""

    x, top, width, height = crop_region(frame, layout, name).source_xywh
    above = max(0, top - height // 2)
    column = np.asarray(frame_pixel_array(frame))[above : top + height + height // 2, x : x + width]
    # The text is white, so the darkest channel shows it alike in either channel order.
    return column.min(axis=2), top - above, height


def _shapes(light: Any, threshold: float) -> Any:
    return cv2.connectedComponentsWithStats((light > threshold).astype(np.uint8))[2][1:]


def _follows_the_rules(row: HUDSignal) -> bool:
    if row.round_number is None or row.score is None:
        return False
    # Just after a Round the new score already shows beside the old number.
    return row.round_number - sum(row.score) in {0, 1} and {row.left_team_color, row.right_team_color} == {"red", "green"}


def _teams(row: HUDSignal) -> tuple[str, str] | None:
    left, right = (_letters(name or "") for name in (row.left_team_name, row.right_team_name))
    return (left, right) if len(left) > 1 and len(right) > 1 else None


def _letters(name: str) -> str:
    """Drop accents and marks, so that a name read once with and once without them stays the same."""

    return re.sub(r"[^A-Z0-9]", "", unicodedata.normalize("NFKD", name.upper()))


def _same_name(one: str, two: str) -> bool:
    """Whether two readings can be the same short team name with a letter misread or lost."""

    if len(one) == len(two):
        return sum(a != b for a, b in zip(one, two)) <= max(1, len(one) // 3)
    return one in two or two in one


def _runs_down(before: HUDSignal, after: HUDSignal, step_ms: int) -> bool:
    if before.timer_seconds is None or after.timer_seconds is None:
        return False
    passed_ms = after.timestamp_ms - before.timestamp_ms
    return passed_ms <= 3 * step_ms and abs(before.timer_seconds - after.timer_seconds - passed_ms / 1_000) <= _CLOCK_TOLERANCE_S


def _run_from(number: int, numbers: set[int]) -> int:
    length = 0
    while number + length in numbers:
        length += 1
    return length


def _visit(source: str | Path, times: Sequence[int], visitor: Callable[[Frame], None], source_sha256: str) -> None:
    visit_selective(source, DecodePlan.requested(timestamps_ms=tuple(times)), visitor, source_id=source_sha256)
