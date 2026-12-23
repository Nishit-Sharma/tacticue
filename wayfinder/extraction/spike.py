"""Read from a broadcast's scoreboard whether and when the Spike was planted, on which site, and how the round ended."""

from __future__ import annotations

import math
import re
from bisect import bisect_left
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from statistics import median
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..rounds import OfficialRound, RoundSide
from ..scoreboard_rounds import AFTER_END_MS
from .contract import Frame
from .decode import DecodePlan, visit_selective
from .hud import HUDSignal
from .killfeed import (
    OCRBox, RosterPlayer, TeamRole, _apple_vision_ocr, _UnreadableOCR, prove_text_recognition, resolve_roster_player,
)
from .layouts import frame_pixel_array
from .scoreboard import _bgr, _digits, _text_line


READER = "spike"
VERSION = 1

# What stands in the clock's place. A clock below 15 seconds is red and shows hundredths. The white one with hundredths
# stands still: it is the time that was left when the Spike was defused, or that a cut off defuse still needed.
RUNNING, LOW, STOPPED, SPIKE = "running", "low", "stopped", "spike"
PLANTING = "planting"
LIVE, BUY, AFTER_ROUND = "live", "buy", "after_round"
NOT_SHOWN, COVERED, UNCLEAR, TEXT_FAILED, NOT_READ = "not_shown", "covered", "unclear", "text_failed", "not_read"
ELIMINATION, DEFUSE, DETONATION, TIME = "elimination", "defuse", "detonation", "time"

# All places are in pixels of a 1920x1080 picture, as (x, y, width, height).
_HEIGHT = 1080
# In a lower picture the signs and digits are too small.
_LOWEST = 360
_CLOCK = (920, 24, 80, 46)
# The Spike slides into the clock's place from below.
_SPIKE_ROOM = (900, 12, 120, 118)
_BANNER = (832, 132, 256, 50)
_BAR = (834, 183, 252, 19)
_MINIMAP = (0, 0, 470, 491)


@dataclass(frozen=True)
class _Board:
    spike_width: int
    # The bar of past rounds in the buy phase: a row for each team, and in each a sign for every round that it won.
    past: tuple[tuple[int, int, int, int], tuple[int, int, int, int]]
    # Whether the winner's color fills the cell behind a white sign, or is the color of the sign.
    past_filled: bool = True
    language: str = "en-US"


_LEAGUE_PAST = ((530, 626, 862, 50), (530, 676, 862, 50))
_BOARDS = {
    "vct-emea-2025-stage2-mapfeed-1080p": _Board(61, _LEAGUE_PAST),
    "vct-scoreboard-2025-league": _Board(61, _LEAGUE_PAST),
    "vct-scoreboard-2025-champions": _Board(61, ((590, 661, 890, 34), (590, 697, 890, 34)), past_filled=False),
    "vct-scoreboard-2025-china": _Board(61, _LEAGUE_PAST, language="zh-Hans"),
    "vct-scoreboard-2026-china": _Board(49, ((530, 606, 862, 50), (530, 656, 862, 48)), language="zh-Hans"),
}
CANNOT_READ = "The Spike cannot be read here, because the app does not know this recording's screen layout."


@dataclass(frozen=True)
class SpikeReading:
    """What one picture shows. A value that is not clear is None."""

    time_ms: int
    clock: str | None = None
    seconds: float | None = None
    # The line that names who plants, and how much of its bar is full.
    doing: str | None = None
    banner: str | None = None
    filled: float | None = None
    # On the minimap: the middle of everything that looks like the planted Spike, and of the letters of the sites.
    spike_at: tuple[tuple[float, float], ...] = ()
    sites: Mapping[str, tuple[float, float]] | None = None
    # The newest sign in the bar of past rounds: how that round ended, and whether the attackers won it.
    past: str | None = None
    past_attackers_won: bool | None = None
    phase: str | None = None
    text_failed: bool = False


class SpikeReader:
    def __init__(self, layout_id: str, *, ocr: Callable[..., tuple[OCRBox, ...] | None] | None = None):
        self._board = _BOARDS[layout_id]
        self._ocr = ocr or (lambda pixels, *language: _apple_vision_ocr(pixels, (), *language))

    def read(self, picture: Frame, time_ms: int) -> SpikeReading:
        pixels = _bgr_picture(picture)
        reading = SpikeReading(time_ms)
        height, width = pixels.shape[:2]
        if height < _LOWEST or width / height < max(x + wide for x, _, wide, _ in self._board.past) / _HEIGHT:
            return reading
        if _shows_spike(_cut(pixels, _SPIKE_ROOM), self._board.spike_width):
            minimap = _cut(pixels, _MINIMAP)
            reading = replace(reading, clock=SPIKE, spike_at=_planted_spikes(minimap), sites=_site_letters(minimap))
        try:
            if reading.clock is None:
                clock, seconds = self._clock(_cut(pixels, _CLOCK))
                reading = replace(reading, clock=clock, seconds=seconds)
                past, attackers_won = _past_ending(pixels, self._board)
                reading = replace(reading, past=past, past_attackers_won=attackers_won)
            doing, banner, filled = self._banner(pixels)
        except _UnreadableOCR:
            return replace(reading, text_failed=True)
        return replace(reading, doing=doing, banner=banner, filled=filled)

    def _clock(self, cell: Any) -> tuple[str | None, float | None]:
        import cv2
        import numpy as np

        # Red digits are dark in grey, so the brightest color counts.
        light = cell.max(axis=2)
        dark, bright = float(np.median(light)), int(light.max())
        if bright - dark < _CONTRAST:
            return None, None
        # Text recognition finds a lone clock better with some room around it.
        line = cv2.copyMakeBorder(_text_line(light, 80), 40, 40, 60, 60, cv2.BORDER_CONSTANT)
        for box in self._text(cv2.cvtColor(line, cv2.COLOR_GRAY2BGR)):
            if running := _MINUTES.match(text := _digits(box.text)):
                return RUNNING, float(int(running[1]) * 60 + int(running[2]))
            if hundredths := _HUNDREDTHS.match(text):
                digits = cell[light > (bright + dark) / 2].astype(int)
                red = float(np.median(digits[:, 2] - digits[:, :2].max(axis=1)))
                return LOW if red > _RED_DIGITS else STOPPED, int(hundredths[1]) + int(hundredths[2]) / 100
        return None, None

    def _banner(self, pixels: Any) -> tuple[str | None, str | None, float | None]:
        import cv2

        filled = _filled(_cut(pixels, _BAR))
        if filled is None:
            return None, None, None
        picture = cv2.resize(_cut(pixels, _BANNER), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        language = (self._board.language,) if self._board.language != "en-US" else ()
        boxes = sorted(self._text(picture, *language), key=lambda box: box.x)
        text = " ".join(box.text for box in boxes)
        return (PLANTING, text, filled) if _PLANTING_LINE.search(text) else (None, None, None)

    def _text(self, pixels: Any, *language: str) -> tuple[OCRBox, ...]:
        boxes = self._ocr(pixels, *language)
        if boxes is None:
            raise _UnreadableOCR("this computer has no text recognition")
        return boxes


_MINUTES = re.compile(r"^(\d) ?: ?([0-5]\d)$")
_HUNDREDTHS = re.compile(r"^(\d\d)[: ]?(\d\d)$")
# A defuse has such a line as well, but its end is shown by the clock.
_PLANTING_LINE = re.compile(r"PLANTING|部署", re.IGNORECASE)
# Smallest difference in brightness between a clock's digits and what is behind them.
_CONTRAST = 60
# Red digits have at least so much more red than green and blue.
_RED_DIGITS = 80
# How well the clock's place must look like the drawn Spike, from -1 to 1, and how red the Spike must be.
_SPIKE_LIKE, _SPIKE_RED = 0.6, 60
_LETTER_LIKE = 0.65
# In the bar of past rounds: how wide a cell and a sign are, and how much better the best of the four signs must fit.
_PAST_CELL, _PAST_SIGN = 48, 13
_SIGN_LIKE, _SIGN_CLEARLY = 0.7, 0.12
_SIGN_SIZES = 0.85, 1.0, 1.1
_LETTER_HEIGHT = 14
# Sides of the planted Spike on the minimap. Players partly cover it, which makes it smaller.
_PLANTED_SIDE = (7, 26)


def _bgr_picture(picture: Frame) -> Any:
    pixels = frame_pixel_array(picture)
    return pixels[:, :, ::-1] if picture.pixel_format == "rgb24" else pixels


def _cut(pixels: Any, place: tuple[int, int, int, int]) -> Any:
    """A place of the picture in the size it has at 1920x1080."""

    import cv2

    scale = pixels.shape[0] / _HEIGHT
    x, y, width, height = place
    cell = pixels[round(y * scale):round((y + height) * scale), round(x * scale):round((x + width) * scale)]
    if cell.shape[:2] == (height, width):
        return cell.copy()
    return cv2.resize(cell, (width, height), interpolation=cv2.INTER_CUBIC if scale < 1 else cv2.INTER_AREA)


def _shows_spike(room: Any, spike_width: int) -> bool:
    import cv2
    import numpy as np

    colors = room.astype(np.int16)
    red = np.clip(colors[:, :, 2] - colors[:, :, :2].max(axis=2), 0, 255).astype(np.float32)
    drawn = _drawn_spike(spike_width)
    _, like, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(red, drawn, cv2.TM_CCOEFF_NORMED))
    here = red[y:y + drawn.shape[0], x:x + drawn.shape[1]]
    return like >= _SPIKE_LIKE and float(np.median(here[drawn > 0.9])) >= _SPIKE_RED


@lru_cache
def _drawn_spike(width: int) -> Any:
    """The Spike sign: a triangle on its tip, cut in three around a ring, with a small triangle in each part."""

    import cv2
    import numpy as np

    large, margin = 8, 3
    drawn = np.zeros((63 * large, 67 * large), np.uint8)

    def points(*values: tuple[float, float]) -> Any:
        return np.array([[round((x + margin) * large), round((y + margin) * large)] for x, y in values], np.int32)

    def fill(color: int, *values: tuple[float, float]) -> None:
        cv2.fillPoly(drawn, [points(*values)], color)

    fill(255, (6, 0), (55, 0), (61, 8), (36, 55), (33, 57), (28, 57), (25, 55), (0, 8))
    middle = (30.5, 21.4)
    for end in ((30.5, 0), (13, 32), (48, 32)):
        cv2.line(drawn, *(tuple(map(int, point)) for point in points(middle, end)), 0, 2 * large)
    center = tuple(map(int, points(middle)[0]))
    cv2.circle(drawn, center, round(15.3 * large), 0, -1)
    for radius, color in ((9.5, 255), (5.5, 0)):
        fill(color, *((middle[0] + radius * np.sin(turn), middle[1] + radius * np.cos(turn))
                      for turn in np.arange(6) * np.pi / 3))
    for x, y in ((10, 9), (51, 9), (30.5, 45)):
        fill(0, (x, y - 5), (x - 5, y + 4), (x + 5, y + 4))
    size = round(67 * width / 61), round(63 * width / 61)
    return cv2.resize(drawn, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _filled(bar: Any) -> float | None:
    """How much of the pale yellow bar of a plant or defuse is full, or None without such a bar."""

    import numpy as np

    colors = bar[4:-4].astype(np.int16)
    blue, green, red = (colors[:, :, index] for index in range(3))
    pale = (green > 195) & (red > 195) & (np.minimum(green, red) - blue > 20) & (abs(green - red) < 35)
    columns = pale.mean(axis=0) > 0.7
    full = int(np.argmin(columns)) if not columns.all() else len(columns)
    if full < 4 or columns[full:].sum() > len(columns) / 10:
        return None
    return round(full / len(columns), 3)


def _past_ending(pixels: Any, board: _Board) -> tuple[str | None, bool | None]:
    """How the newest round in the bar of past rounds ended, and whether the attackers won it."""

    import cv2
    import numpy as np

    newest = None
    for place in board.past:
        row = _cut(pixels, place)
        colors = row.astype(np.int16)
        blue, green, red = (colors[:, :, index] for index in range(3))
        for attackers, color in ((True, red - np.maximum(blue, green)), (False, np.minimum(blue, green) - red)):
            if board.past_filled:
                # A cell is filled above and below its sign.
                shown, width = (np.vstack([color[4:12], color[-12:-4]]) > 20).mean(axis=0) > 0.8, _PAST_CELL
            else:
                shown, width = (color > 60).sum(axis=0) >= 2, _PAST_SIGN
            columns = np.flatnonzero(shown)
            if not len(columns) or newest and columns[-1] < newest[0]:
                continue
            right = int(columns[-1])
            newest = right, attackers, None
            if right >= width + 5 and shown[right - width + 1:right + 1].mean() > 0.8:
                sign = row.min(axis=2) if board.past_filled else np.clip(color, 0, 255).astype(np.uint8)
                newest = right, attackers, sign[:, right - width - 5:right + 5]
    if newest is None or newest[2] is None:
        return None, None
    sign = cv2.copyMakeBorder(newest[2], 8, 8, 8, 8, cv2.BORDER_REPLICATE).astype(np.float32)
    like = sorted(
        ((max(float(cv2.matchTemplate(sign, _drawn_ending(name, share), cv2.TM_CCOEFF_NORMED).max())
              for share in _SIGN_SIZES), name)
         for name in (ELIMINATION, DEFUSE, DETONATION, TIME)), reverse=True)
    if like[0][0] < _SIGN_LIKE or like[0][0] - like[1][0] < _SIGN_CLEARLY:
        return None, None
    return like[0][1], newest[1]


@lru_cache
def _drawn_ending(name: str, share: float) -> Any:
    """The sign of an ending: a crossed out ring, pliers, a flame, or an hourglass."""

    import cv2
    import numpy as np

    large = 8
    drawn = np.zeros((26 * large, 26 * large), np.uint8)

    def points(values: Iterable[tuple[float, float]]) -> Any:
        return np.array([[round((x + 3) * large), round((y + 3) * large)] for x, y in values], np.int32)

    if name == ELIMINATION:
        cv2.circle(drawn, (13 * large, 13 * large), round(7.5 * large), 255, round(2.4 * large))
        for line in (((2, 2), (18, 18)), ((18, 2), (2, 18))):
            cv2.line(drawn, *(tuple(map(int, point)) for point in points(line)), 255, round(2.4 * large))
    elif name == DEFUSE:
        for side in (1, -1):
            half = ((1.5, 0), (4, 2), (5, 7), (3, 11), (8.5, 20), (5, 19), (0, 12.5), (-2, 10), (1.5, 7))
            cv2.fillPoly(drawn, [points((10 + side * x, y) for x, y in half)], 255)
    elif name == DETONATION:
        cv2.fillPoly(drawn, [points((
            (10, 0), (12.5, 8), (14.5, 10), (15.5, 6.5), (17, 9.5), (20, 9), (18, 17), (15, 18.5), (12.5, 14), (10, 11),
            (7.5, 14), (5, 18.5), (2, 17), (0, 9), (3, 9.5), (4.5, 6.5), (5.5, 10), (7.5, 8)))], 255)
    else:
        cv2.polylines(drawn, [points(((2.5, 1), (17.5, 1), (10, 10.5)))], True, 255, round(1.8 * large))
        cv2.fillPoly(drawn, [points(((10, 7), (18.5, 20), (1.5, 20)))], 255)
    size = round(26 * share)
    return cv2.resize(drawn, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


def _planted_spikes(minimap: Any) -> tuple[tuple[float, float], ...]:
    """The middle of every sign as dark yellow and as large as the planted Spike, the largest first."""

    import cv2
    import numpy as np

    hue, strength, light = cv2.split(cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV))
    yellow = ((hue >= 16) & (hue <= 32) & (strength > 140) & (light > 110)).astype(np.uint8)
    joined = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(joined)
    found = []
    for index in range(1, count):
        x, y, width, height, _ = (int(value) for value in boxes[index])
        size = int(yellow[labels == index].sum())
        if size >= 15 and _PLANTED_SIDE[0] <= max(width, height) <= _PLANTED_SIDE[1]:
            found.append((size, (x + width / 2, y + height / 2)))
    return tuple(place for _, place in sorted(found, reverse=True)[:4])


def _site_letters(minimap: Any) -> dict[str, tuple[float, float]]:
    """Where the minimap shows the letters of the sites."""

    import cv2

    gray = 255 - cv2.cvtColor(minimap, cv2.COLOR_BGR2GRAY)
    found = []
    for letter in "ABC":
        drawn = _drawn_letter(letter)
        _, like, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(gray, drawn, cv2.TM_CCOEFF_NORMED))
        if like >= _LETTER_LIKE:
            found.append((like, letter, (x + drawn.shape[1] / 2, y + drawn.shape[0] / 2)))
    # A B also looks somewhat like a C.
    return {
        letter: place for like, letter, place in found
        if not any(better > like and math.dist(place, other) < _LETTER_HEIGHT for better, _, other in found)
    }


@lru_cache
def _drawn_letter(letter: str) -> Any:
    import cv2
    import numpy as np

    large = 8
    drawn = np.zeros((20 * large, 18 * large), np.uint8)
    lines = {
        "A": (((4, 16), (9, 4), (14, 16)), ((6, 12.5), (12, 12.5))),
        "B": (((5, 4), (5, 16), (10, 16), (13, 14.5), (13, 11.5), (10, 10), (5, 10)),
              ((5, 4), (10, 4), (12.5, 5.5), (12.5, 8.5), (10, 10))),
        "C": (((13.5, 6.5), (11.5, 4), (7.5, 4), (4.5, 7), (4.5, 13), (7.5, 16), (11.5, 16), (13.5, 13.5)),),
    }[letter]
    for line in lines:
        points = np.array([[round(x * large), round(y * large)] for x, y in line], np.int32)
        cv2.polylines(drawn, [points], False, 255, round(2.4 * large))
    return cv2.resize(drawn, (18, 20), interpolation=cv2.INTER_AREA)


# The scoreboard is read once a second. Around a change of the clock's place, pictures this close together are read too.
CLOSER_MS = 200
# Two moments this close together are the same picture.
_SAME_MS = 20
_CLOSER_WITHIN_MS = 3_000
# Planting takes this long, and its bar says how much of it is over.
_PLANT_MS = 4_000
_BANNER_STEP_MS = 400
# A round's clock starts at 1:40, the buy phase's at 0:45 at most, and the one after a round at 0:07.
_BUY_CLOCK_S, _AFTER_CLOCK_S = 45, 8
# After a round's end, this much of the recording belongs to it.
_AFTER_MS = 12_000
# The bar of past rounds is read in this many pictures of a buy phase.
_BUY_PICTURES = 4


@dataclass(frozen=True)
class NotRead:
    since_ms: int
    until_ms: int
    why: str
    who: str | None = None


@dataclass(frozen=True)
class SpikeReadings:
    """Everything read from one recording."""

    readings: tuple[SpikeReading, ...]
    not_read: tuple[NotRead, ...] = ()
    doubts: tuple[str, ...] = ()

    @property
    def text_failed(self) -> bool:
        """Whether these readings must not be kept as finished, because reading again can give more."""

        return any(row.why == TEXT_FAILED for row in self.not_read)

    def to_dict(self) -> dict[str, object]:
        return {
            "reader": READER,
            "version": VERSION,
            "step_ms": CLOSER_MS,
            "readings": [asdict(row) for row in self.readings],
            "not_read": [asdict(row) for row in self.not_read],
            "doubts": list(self.doubts),
        }

    @classmethod
    def from_dict(cls, saved: Mapping[str, Any]) -> SpikeReadings:
        return cls(
            tuple(SpikeReading(**{
                **row,
                "spike_at": tuple(tuple(place) for place in row["spike_at"]),
                "sites": None if row["sites"] is None else {name: tuple(place) for name, place in row["sites"].items()},
            }) for row in saved["readings"]),
            tuple(NotRead(**row) for row in saved["not_read"]),
            tuple(saved["doubts"]),
        )


def times_to_read(scoreboard: Iterable[HUDSignal]) -> tuple[int, ...]:
    """The pictures of the scoreboard reader that show no clock that it could read, and a few of each buy phase."""

    scoreboard = tuple(scoreboard)
    phases = _phases(scoreboard, {
        row.timestamp_ms: SpikeReading(row.timestamp_ms, RUNNING, float(row.timer_seconds))
        for row in scoreboard if row.overlay_present and row.timer_seconds is not None
    })
    wanted = {row.timestamp_ms for row in scoreboard if row.overlay_present and row.timer_seconds is None}
    for phase, times in groupby(phases, key=phases.get):
        if phase == BUY:
            times = tuple(times)
            wanted.update(times[len(times) * part // (_BUY_PICTURES + 1)] for part in range(1, _BUY_PICTURES + 1))
    return tuple(sorted(wanted))


def closer_times(readings: Sequence[SpikeReading]) -> tuple[int, ...]:
    """The moments to read as well, to time a plant and an end, and to see who plants."""

    wanted: set[int] = set()
    for before, after in zip(readings, readings[1:]):
        if before.clock == after.clock or SPIKE not in (before.clock, after.clock):
            continue
        if after.time_ms - before.time_ms <= _CLOSER_WITHIN_MS:
            wanted.update(range(before.time_ms + CLOSER_MS, after.time_ms, CLOSER_MS))
        if after.clock == SPIKE:
            wanted.update(range(max(0, after.time_ms - _PLANT_MS - 1_000), after.time_ms, _BANNER_STEP_MS))
    near = {row.time_ms + step for row in readings for step in range(-_SAME_MS, _SAME_MS + 1)}
    return tuple(sorted(wanted - near))


def read_spikes(
    source: str | Path,
    *,
    source_sha256: str,
    layout_id: str,
    scoreboard: Sequence[HUDSignal],
    ocr: Callable[..., tuple[OCRBox, ...] | None] | None = None,
) -> SpikeReadings:
    """Read the Spike in the parts of a recording where the scoreboard reader found its board."""

    if layout_id not in _BOARDS:
        return SpikeReadings((), _not_read({row.timestamp_ms: NOT_READ for row in scoreboard}), (CANNOT_READ,))
    if ocr is None:
        prove_text_recognition()
    reader = SpikeReader(layout_id, ocr=ocr)
    found: dict[int, SpikeReading] = {}

    def visit(timestamps: Sequence[int]) -> None:
        if timestamps:
            visit_selective(
                source,
                DecodePlan.requested(timestamps_ms=timestamps),
                lambda picture: found.__setitem__(picture.timestamp_ms, reader.read(picture, picture.timestamp_ms)),
                source_id=source_sha256,
            )

    visit(times_to_read(scoreboard))
    closer = closer_times(join_readings(scoreboard, found.values()).readings)
    visit([time_ms for time_ms in closer if not _board_away(scoreboard, time_ms)])
    return join_readings(scoreboard, found.values())


def _board_away(scoreboard: Sequence[HUDSignal], time_ms: int) -> bool:
    """Whether the board is away just before or after this moment. A replay then shows the clock of an earlier one."""

    after = bisect_left(scoreboard, time_ms, key=lambda row: row.timestamp_ms)
    return any(row.overlay_present is not True for row in scoreboard[max(0, after - 1):after + 1])


def join_readings(scoreboard: Sequence[HUDSignal], read: Iterable[SpikeReading]) -> SpikeReadings:
    """The Spike readings together with the clocks that the scoreboard reader already read."""

    rows = {
        row.timestamp_ms: SpikeReading(row.timestamp_ms, RUNNING, float(row.timer_seconds))
        for row in scoreboard if row.overlay_present and row.timer_seconds is not None
    }
    for row in read:
        known = rows.get(row.time_ms)
        rows[row.time_ms] = replace(row, clock=RUNNING, seconds=known.seconds) if known and row.clock is None else row
    phases = _phases(scoreboard, rows)
    # The bar of past rounds is not shown during play, where something else can look like it.
    readings = tuple(
        replace(rows[at], phase=phases[at], **({"past": None, "past_attackers_won": None} if phases[at] == LIVE else {}))
        for at in sorted(rows)
    )
    missing = {
        row.timestamp_ms: NOT_SHOWN if row.overlay_present is False else TEXT_FAILED if row.conflicts else UNCLEAR
        for row in scoreboard if row.timestamp_ms not in rows
    }
    missing.update((row.time_ms, TEXT_FAILED if row.text_failed else UNCLEAR)
                   for row in readings if row.clock is None or row.text_failed)
    return SpikeReadings(readings, _not_read({at: missing.get(at) for at in {*rows, *missing}}))


def _not_read(reasons: Mapping[int, str | None]) -> tuple[NotRead, ...]:
    """The stretches of moments that follow each other and miss for the same reason. A moment that was read has none."""

    found: list[NotRead] = []
    before_ms = before = None
    for time_ms, why in sorted(reasons.items()):
        if why and why == before and time_ms - before_ms <= _NEXT_MS:
            found[-1] = replace(found[-1], until_ms=time_ms)
        elif why:
            found.append(NotRead(time_ms, time_ms, why))
        before_ms, before = time_ms, why
    return tuple(found)


def _phases(scoreboard: Iterable[HUDSignal], rows: Mapping[int, SpikeReading]) -> dict[int, str]:
    """Whether each reading is of live play, of a buy phase, or of the seconds after a round."""

    scored = [(row.timestamp_ms, row.score) for row in scoreboard if row.score is not None]
    # A score that no picture beside it shows was misread.
    scores = {
        time_ms: score for index, (time_ms, score) in enumerate(scored)
        if score in [beside for _, beside in (*scored[max(0, index - 1):index], *scored[index + 1:index + 2])]
    }
    phase, score, scored_ms, phases = BUY, None, 0, {}
    for time_ms in sorted({*rows, *scores}):
        shown = scores.get(time_ms)
        if shown is not None and shown != score:
            phase, score, scored_ms = AFTER_ROUND if score is not None else phase, shown, time_ms
        row = rows.get(time_ms)
        if row is None:
            continue
        # Only a round shows more time, hundredths of a second or a planted Spike. The Spike stays after its end.
        if row.clock == RUNNING and row.seconds > _BUY_CLOCK_S or row.clock in (LOW, SPIKE) and phase == BUY:
            phase = LIVE
        elif row.clock == RUNNING and phase == AFTER_ROUND and (
            row.seconds > _AFTER_CLOCK_S or time_ms - scored_ms > _AFTER_MS
        ):
            phase = BUY
        phases[time_ms] = phase
    return phases


@dataclass(frozen=True)
class Fact:
    """A value with the picture that shows it. Without a value, `why` says what is missing."""

    value: bool | int | str | None = None
    picture_ms: int | None = None
    why: str | None = None


@dataclass(frozen=True)
class Disagreement:
    """What the pictures of a Round show, against what the next buy phase's bar of past rounds says about it."""

    about: str
    pictures_say: bool | str
    pictures_ms: int | None
    past_says: str
    past_ms: int


@dataclass(frozen=True)
class SpikeFacts:
    """What is known about one Round. When the Spike was not planted, the plant's facts have neither value nor `why`.

    With a `disagreement`, only the facts that hold whichever side is right have a value.
    """

    number: int
    planted: Fact
    plant_ms: Fact
    site: Fact
    planter: Fact
    ending: Fact
    disagreement: Disagreement | None = None
    # What the Round's own clock showed at a plant that was seen. A cut or a pause makes it differ from the time since the start.
    left_ms: int | None = None


# Whether the Spike was planted, by how a round ended and whether the attackers won it.
_PLANTED_BY_ENDING = {
    (DEFUSE, False): True, (DETONATION, True): True, (TIME, False): False, (ELIMINATION, False): False,
}
# The Spike explodes this long after it was planted.
_FUSE_MS = 45_000
# Readings this far apart follow each other. The scoreboard is read once a second.
_NEXT_MS = 1_300
# A round's clock shows minutes and seconds down to 0:15, and hundredths after that.
_LAST_MINUTES_S = 15
# Clocks that run out within this time of each other are the same clock: minutes and seconds leave out up to a second.
_SAME_CLOCK_MS = 1_000
# How long after the end a Spike that did not explode must still be shown, and how far worked out times may be off.
_STILL_SHOWN_MS, _TOLERANCE_MS = 600, 700
# Time left on the clock when the defenders win without a plant: up to the first value the time ran out.
_RAN_OUT_S, _LEFT_S = 0.35, 1.0
# Largest distance between a planted Spike and its site's letter, and how much further the next letter must be.
_SITE_WITHIN, _NEXT_SITE = 75, 1.8
# Places on the minimap this close together are the same. Players hide the Spike and can look like it, so it must be seen
# in several pictures.
_SAME_PLACE, _SPIKE_PICTURES = 5, 3


def facts(
    readings: SpikeReadings, rounds: Sequence[OfficialRound], players: Iterable[RosterPlayer], *, target: str,
    site_count: int | None = None,
) -> tuple[SpikeFacts, ...]:
    """What the readings say about each Round of one Map Game. `target` is the team whose side the Rounds give.

    `site_count` is how many sites the map has. Without it, only a map that shows an A, a B and a C gets its sites,
    because a third letter may never have been read.
    """

    players, ordered = tuple(players), sorted(rounds, key=lambda row: row.number)
    if not ordered:
        return ()
    letters = _letters(
        (row for row in readings.readings if ordered[0].start_ms <= row.time_ms <= ordered[-1].end_ms), site_count or 3)
    return tuple(
        _RoundReadings(readings, row, following, target).facts(letters, players)
        for row, following in zip(ordered, [*ordered[1:], None])
    )


class _RoundReadings:
    def __init__(self, readings: SpikeReadings, row: OfficialRound, following: OfficialRound | None, target: str):
        self.number = row.number
        if following and following.number != row.number + 1:
            following = None
        self.end_ms = row.resolution_ms
        self.attacking = {RoundSide.ATTACK: TeamRole.TARGET, RoundSide.DEFENSE: TeamRole.OPPONENT}.get(row.side)
        self.attackers_won = (
            (row.winner == target) == (row.side == RoundSide.ATTACK) if row.winner and row.side else None
        )
        live_ms = next((at for at in (row.live_play_ms, row.live_start_ms) if at is not None), row.start_ms)
        # Where the end is not shown, the next Round's first picture shows who won, and the Round ended before it.
        self.scored_ms = following.start_ms if following else row.end_ms
        self.limit_ms = limit = self.scored_ms if self.end_ms is None else self.end_ms
        until = min(limit + _AFTER_MS, following.start_ms if following else limit + _AFTER_MS)
        rows = [one for one in readings.readings if live_ms <= one.time_ms < max(until, limit)]
        self.played = [one for one in rows if one.time_ms < limit and one.phase == LIVE]
        # The score can change a moment before the saved end.
        self.after = [one for one in rows if one.phase == AFTER_ROUND]
        self.clocks, self.runs_out_ms = self._round_clock()
        self.countdown = self._countdown_after(rows)
        self.from_live = [one for one in readings.readings if one.time_ms >= live_ms]
        self.not_read = [one for one in readings.not_read if one.since_ms <= limit and one.until_ms >= live_ms]
        self.away = [one for one in readings.not_read if one.why == NOT_SHOWN]
        self.past = self._past_sign(readings, following)

    def _past_sign(self, readings: SpikeReadings, following: OfficialRound | None) -> SpikeReading | None:
        """A picture of the next buy phase whose bar of past rounds says how this Round ended."""

        if following is None:
            return None
        live_ms = next((at for at in (following.live_play_ms, following.live_start_ms) if at is not None), None)
        if live_ms is None:
            return None
        signs = [one for one in readings.readings if self.limit_ms <= one.time_ms < live_ms and one.past]
        if len(signs) < 2 or len({(one.past, one.past_attackers_won) for one in signs}) != 1:
            return None
        return signs[0] if self.attackers_won in (None, signs[0].past_attackers_won) else None

    def _round_clock(self) -> tuple[list[SpikeReading], float | None]:
        """The pictures with this Round's own clock, and the moment when it runs out."""

        stretches: list[list[SpikeReading]] = []
        for row in self.played:
            if row.clock == LOW or row.clock == RUNNING and row.seconds >= _LAST_MINUTES_S:
                same = next((rows for rows in reversed(stretches)
                             if abs(_runs_out_ms([row]) - _runs_out_ms(rows)) <= _SAME_CLOCK_MS), None)
                if same is None:
                    stretches.append(same := [])
                same.append(row)
        # A recording can leave out a part of a Round. Its clock then goes on lower, and never higher.
        clocks: list[SpikeReading] = []
        runs_out_ms = None
        for rows in stretches:
            # No other clock shows hundredths, or more time than a buy phase has.
            sure = any(row.clock == LOW or row.seconds > _BUY_CLOCK_S for row in rows)
            if sure and len(rows) >= 2 and (not clocks or rows[0].seconds <= clocks[-1].seconds):
                clocks, runs_out_ms = clocks + rows, _runs_out_ms(rows)
        return sorted(clocks, key=lambda row: row.time_ms), runs_out_ms

    def _countdown_after(self, rows: Sequence[SpikeReading]) -> tuple[int, int] | None:
        """The earliest and the latest moment when the countdown after this Round started, which is when it was over."""

        since = self.clocks[-1].time_ms if self.clocks else 0
        # A countdown that has run out can stay on 0:00.
        shown = [row for row in rows
                 if row.time_ms > since and row.clock == RUNNING and 0 < row.seconds * 1_000 < AFTER_END_MS]
        shown = [row for row in shown if row.time_ms - shown[0].time_ms <= AFTER_END_MS]
        # Without a new score beside it, or in a single picture, it can be a misread clock.
        if len(shown) < 2 or self.end_ms is None and all(row.phase != AFTER_ROUND for row in shown):
            return None
        started = [round(row.time_ms + row.seconds * 1_000) - AFTER_END_MS for row in shown]
        earliest, latest = max(started), min(started) + 1_000
        return (min(earliest, latest), latest) if earliest - latest <= CLOSER_MS else None

    def why(self, since_ms: int, until_ms: int) -> str:
        """The reason why something between two moments is unknown."""

        reasons = [row.why for row in self.not_read if row.since_ms <= until_ms and row.until_ms >= since_ms]
        return next((why for why in (TEXT_FAILED, NOT_SHOWN, UNCLEAR) if why in reasons), NOT_READ)

    def facts(self, letters: Mapping[str, tuple[float, float]], players: tuple[RosterPlayer, ...]) -> SpikeFacts:
        planted = self.planted()
        seen = self.plant_seen() if planted.value else None
        plant = Fact(why=planted.why) if not planted.value else seen or self.plant_from_its_end()
        ending = (self.ending(plant) if planted.value else self.ending_without_plant() if planted.value is False
                  else Fact(why=planted.why))
        disagreement = None
        if self.past:
            says = _PLANTED_BY_ENDING.get((self.past.past, self.past.past_attackers_won))
            other_plant = None not in (says, planted.value) and says != planted.value
            if other_plant or ending.value not in (None, self.past.past):
                about, shown = ("planted", planted) if other_plant else ("ending", ending)
                disagreement = Disagreement(about, shown.value, shown.picture_ms, self.past.past, self.past.time_ms)
                ending = Fact(why=UNCLEAR)
                # The clock that gives way to the Spike shows a plant, whatever came after it.
                if other_plant and not seen:
                    planted = Fact(why=UNCLEAR)
            elif ending.value is None:
                ending = Fact(self.past.past, self.past.time_ms)
            if planted.value is None and says is not None and not disagreement:
                planted = Fact(says, self.past.time_ms)
                plant = Fact(why=self.why(0, self.limit_ms)) if says else Fact()
        if not planted.value:
            nothing = Fact(why=planted.why)
            return SpikeFacts(self.number, planted, nothing, nothing, nothing, ending, disagreement)
        return SpikeFacts(
            self.number, planted, plant, self.site(letters), self.planter(plant, players), ending, disagreement,
            self.left_ms(seen) if seen and not (disagreement and disagreement.about == "planted") else None)

    def planted(self) -> Fact:
        spikes = [row for row in self.played if row.clock == SPIKE]
        if spikes:
            # The clock never comes back after a plant. Only the countdown after the Round can follow.
            back = any(row.time_ms > spikes[0].time_ms and
                       (row.clock == LOW or row.clock == RUNNING and row.seconds * 1_000 >= AFTER_END_MS)
                       for row in self.played)
            return Fact(why=UNCLEAR) if len(spikes) < 2 or back else Fact(True, spikes[0].time_ms)
        if not self.clocks:
            return Fact(why=NOT_READ if not self.played and not self.not_read else self.why(0, self.limit_ms))
        if self._goes_on():
            return Fact(why=UNCLEAR)
        last = self.clocks[-1]
        over_ms = self.countdown[0] if self.countdown else self.end_ms
        if over_ms is None or over_ms - last.time_ms > _NEXT_MS:
            return Fact(why=self.why(last.time_ms, self.limit_ms))
        following = self._next_clock(last)
        if following and any(row.why == NOT_SHOWN and last.time_ms < row.until_ms and row.since_ms < following.time_ms
                             for row in self.away):
            return Fact(why=NOT_SHOWN)
        if following and self._misses_pictures(last.time_ms, following.time_ms):
            return Fact(why=self.why(last.time_ms, following.time_ms))
        if following is None or following.time_ms - last.time_ms > _AFTER_MS or self._skips_after(last):
            return Fact(why=NOT_READ)
        if following.clock in (SPIKE, STOPPED):
            # The clock went just before the end, so the plant and the end are too close together to tell.
            return Fact(why=UNCLEAR)
        return Fact(False, last.time_ms)

    def _misses_pictures(self, last_ms: int, next_ms: int) -> bool:
        """Whether so many pictures are missing between two clocks, for any reason, that a plant fits in there."""

        seen = [row.time_ms for row in self.from_live if last_ms <= row.time_ms <= next_ms and not row.text_failed]
        return any(after - before > _NEXT_MS for before, after in zip(seen, seen[1:]))

    def _next_clock(self, row: SpikeReading) -> SpikeReading | None:
        """The next clock or Spike that is not this Round's own clock."""

        return next((one for one in self.from_live
                     if one.time_ms > row.time_ms and one.clock and not self._own_clock(one)), None)

    def _goes_on(self) -> bool:
        """Whether the Round's own clock or its Spike is still shown, with the old score, after the saved end."""

        # The picture at the end itself can still show the clock.
        return self.end_ms is not None and any(
            row.clock == SPIKE or self._own_clock(row) for row in self.from_live
            if CLOSER_MS <= row.time_ms - self.end_ms < _AFTER_MS and row.phase == LIVE)

    def _own_clock(self, row: SpikeReading) -> bool:
        """Whether this clock runs out together with the Round's own."""

        # When a Round is over, its last hundredths can turn white and stand still.
        return (row.seconds is not None and self.runs_out_ms is not None
                and abs(_runs_out_ms([row]) - self.runs_out_ms) <= _SAME_CLOCK_MS)

    def _skips_after(self, last: SpikeReading) -> bool:
        """Whether the clock after this picture comes sooner than a Round's end allows, so the recording skips there."""

        following = self._next_clock(last)
        if following is None or following.clock not in (RUNNING, LOW) or (
            following.time_ms - last.time_ms >= AFTER_END_MS - _NEXT_MS
        ):
            return False
        # Only the countdown can come so soon, and it cannot have started before the Round was over.
        started_ms = following.time_ms + following.seconds * 1_000 + 1_000 - AFTER_END_MS
        return following.seconds * 1_000 >= AFTER_END_MS or started_ms < last.time_ms - _TOLERANCE_MS

    def plant_seen(self) -> Fact | None:
        """The plant when the pictures show it: the clock goes, and then the red Spike comes in its place."""

        first = next(row for row in self.played if row.clock == SPIKE)
        if not self.clocks:
            return None
        last = self.clocks[-1]
        gone = next(row for row in self.played if row.time_ms > last.time_ms)
        bars = [row for row in self.played if row.doing == PLANTING and 0 < gone.time_ms - row.time_ms <= _PLANT_MS]
        if gone.time_ms - last.time_ms > _NEXT_MS or bars and not _ends_at(bars[-1], gone.time_ms):
            return None
        # The Spike is in the clock's place, and red, only up to a second and a half later.
        if first.time_ms - gone.time_ms <= _NEXT_MS or self._bar_filled_up(gone, first, bars):
            return Fact(gone.time_ms, first.time_ms)
        return None

    def left_ms(self, plant: Fact) -> int | None:
        """What the Round's own clock showed at a plant that was seen."""

        last = next(row for row in reversed(self.played) if row.clock not in (None, SPIKE) and row.time_ms < plant.picture_ms)
        # After a cut or a pause, only the last pictures have the clock that counts, and one of them alone can be misread.
        # Without the bar that filled up as the clock went, the recording can leave out the plant itself.
        if not self._own_clock(last) or not any(row.doing == PLANTING and _ends_at(row, plant.value) for row in self.played):
            return None
        return max(0, round(_runs_out_ms([last]) - plant.value))

    def _bar_filled_up(self, gone: SpikeReading, first: SpikeReading, bars: Sequence[SpikeReading]) -> bool:
        """Whether the bar of a plant was full when the clock went, and nothing is missing from there to the Spike."""

        between = [row for row in self.played if gone.time_ms <= row.time_ms <= first.time_ms]
        if any(row.clock for row in between[:-1]) or any(
            after.time_ms - before.time_ms > _NEXT_MS for before, after in zip(between, between[1:])
        ):
            return False
        return len(bars) >= 2 and gone.time_ms - bars[-1].time_ms <= _NEXT_MS

    def plant_from_its_end(self) -> Fact:
        """The plant when only its end is shown, by how long the Spike then lay."""

        first = next(row for row in self.played if row.clock == SPIKE)
        since = self.clocks[-1].time_ms if self.clocks else 0
        for plant_ms, picture in (self._before_defuse(), self._before_detonation()):
            if plant_ms is not None and since - _TOLERANCE_MS <= plant_ms <= first.time_ms + _TOLERANCE_MS:
                return Fact(plant_ms, picture)
        return Fact(why=self.why(since, first.time_ms))

    def _before_defuse(self) -> tuple[int | None, int | None]:
        stopped = [row for row in (*self.played, *self.after) if row.clock == STOPPED]
        if self.attackers_won is not False or len(stopped) < 2 or stopped[0].seconds != stopped[1].seconds:
            return None, None
        if not self._follows_spike(stopped[0]):
            return None, None
        return round(stopped[0].time_ms - _FUSE_MS + stopped[0].seconds * 1_000), stopped[0].time_ms

    def _before_detonation(self) -> tuple[int | None, int | None]:
        # That the Spike went with the Round's end is no proof on its own.
        gone = self._explosion() if self.past and self.past.past == DETONATION else None
        return (gone.time_ms - _FUSE_MS, gone.time_ms) if gone else (None, None)

    def _follows_spike(self, row: SpikeReading) -> bool:
        spikes = [one.time_ms for one in (*self.played, *self.after) if one.clock == SPIKE and one.time_ms < row.time_ms]
        return bool(spikes) and row.time_ms - spikes[-1] <= _TOLERANCE_MS

    def _explosion(self) -> SpikeReading | None:
        """The first picture without the Spike, when it is gone as soon as the Round ends."""

        if self.end_ms is None or self._still_shown():
            return None
        last = [row.time_ms for row in self.played if row.clock == SPIKE][-1]
        later = [row for row in (*self.played, *self.after) if last < row.time_ms <= self.end_ms + 2 * _NEXT_MS]
        # While the Spike slides away, its place shows nothing that can be read.
        clock = any(row.clock in (RUNNING, STOPPED) for row in later)
        return later[0] if clock and later[0].time_ms - last <= _TOLERANCE_MS else None

    def _still_shown(self) -> SpikeReading | None:
        if self.end_ms is None:
            return None
        # A Spike that comes back after another clock is in a replay.
        clock = next((row.time_ms for row in self.after
                      if row.clock in (RUNNING, STOPPED) and row.time_ms >= self.end_ms), math.inf)
        return next((row for row in self.after
                     if row.clock == SPIKE and self.end_ms + _STILL_SHOWN_MS <= row.time_ms < clock), None)

    def ending(self, plant: Fact) -> Fact:
        if self.attackers_won is None:
            return Fact(why=UNCLEAR)
        shown, gone = self._still_shown(), self._explosion()
        lay_ms = self.end_ms - plant.value if self.end_ms is not None and plant.value is not None else None
        if not self.attackers_won:
            # Only a defuse wins a round for the defenders once the Spike is planted.
            stopped = next((row for row in (*self.played, *self.after) if row.clock == STOPPED), None)
            exploded = lay_ms is not None and lay_ms > _FUSE_MS - _TOLERANCE_MS and not self._time_left_fits(
                stopped, plant.value)
            if exploded or stopped is None and (shown or gone):
                return Fact(why=UNCLEAR)
            times = stopped and stopped.time_ms, self.end_ms, self.scored_ms
            return Fact(DEFUSE, next(at for at in times if at is not None))
        if self._goes_on():
            return Fact(why=UNCLEAR)
        if shown and (lay_ms is None or lay_ms < _FUSE_MS + _TOLERANCE_MS):
            return Fact(ELIMINATION, shown.time_ms)
        if gone and plant.value is not None and abs(gone.time_ms - plant.value - _FUSE_MS) <= _TOLERANCE_MS:
            return Fact(DETONATION, gone.time_ms)
        after = any(row.clock == SPIKE for row in self.after)
        if after and not gone and lay_ms is not None and lay_ms < _FUSE_MS - 2 * _TOLERANCE_MS:
            return Fact(ELIMINATION, self.end_ms)
        return Fact(why=self.why(self.limit_ms, self.limit_ms + _AFTER_MS))

    def _time_left_fits(self, stopped: SpikeReading | None, plant_ms: int) -> bool:
        """Whether a clock that stands still shows the time that was left of the fuse, so the Spike was defused."""

        if stopped is None:
            return False
        stopped_ms = plant_ms + _FUSE_MS - stopped.seconds * 1_000
        last_ms = [row.time_ms for row in self.played if row.clock == SPIKE][-1]
        return last_ms - _TOLERANCE_MS <= stopped_ms <= stopped.time_ms + _TOLERANCE_MS

    def ending_without_plant(self) -> Fact:
        if self.attackers_won is None:
            return Fact(why=UNCLEAR)
        if self.attackers_won:
            return Fact(ELIMINATION, self.clocks[-1].time_ms if self.end_ms is None else self.end_ms)
        # The Round was over between its last clock and the first sign of its end.
        last = self.clocks[-1]
        earliest, latest = self.countdown or (last.time_ms, self.end_ms)
        if self.end_ms is not None:
            latest = min(latest, self.end_ms)
        if not last.time_ms <= earliest <= latest:
            earliest, latest = last.time_ms, max(last.time_ms, latest)
        if self.runs_out_ms - latest >= _LEFT_S * 1_000:
            return Fact(ELIMINATION, last.time_ms)
        return Fact(TIME, last.time_ms) if self.runs_out_ms - earliest <= _RAN_OUT_S * 1_000 else Fact(why=UNCLEAR)

    def site(self, letters: Mapping[str, tuple[float, float]]) -> Fact:
        seen = [(place, row.time_ms) for row in (*self.played, *self.after) if row.clock == SPIKE for place in row.spike_at]
        spike, times = _most_seen(seen)
        if len(times) < _SPIKE_PICTURES:
            return Fact(why=COVERED if any(row.clock == SPIKE for row in self.played) else self.why(0, self.limit_ms))
        other, others = _most_seen([(place, at) for place, at in seen if math.dist(place, spike) > 2 * _SAME_PLACE])
        # When something else looks like the Spike about as often, both must be on the same site.
        sites = {_nearest_site(spike, letters)} | ({_nearest_site(other, letters)} if 2 * len(others) > len(times) else set())
        if len(sites) > 1 or None in sites:
            return Fact(why=UNCLEAR)
        return Fact(sites.pop(), times[0])

    def planter(self, plant: Fact, players: tuple[RosterPlayer, ...]) -> Fact:
        if plant.value is None:
            return Fact(why=plant.why)
        lines = [row for row in self.played if row.doing == PLANTING and _ends_at(row, plant.value)]
        named = [(player, row.time_ms) for row in lines if (player := _named(row.banner, players)) is not None]
        if len({player for player, _ in named}) != 1 or named[0][0].team_role != self.attacking:
            return Fact(why=UNCLEAR if lines or not players else self.why(plant.value - _PLANT_MS, plant.value))
        return Fact(named[0][0].player, named[0][1])


def _runs_out_ms(rows: Sequence[SpikeReading]) -> float:
    """When the clock of these pictures runs out. Hundredths are exact, minutes and seconds leave out up to a second."""

    exact = [row for row in rows if row.clock == LOW]
    return median(row.time_ms + row.seconds * 1_000 + (0 if exact else 500) for row in exact or rows)


def _ends_at(row: SpikeReading, plant_ms: int) -> bool:
    """Whether the bar of a plant will be full at this moment."""

    return abs(row.time_ms + _PLANT_MS * (1 - row.filled) - plant_ms) <= _TOLERANCE_MS


def _nearest_site(place: tuple[float, float], letters: Mapping[str, tuple[float, float]]) -> str | None:
    near = sorted((math.dist(place, there), letter) for letter, there in letters.items())
    if len(near) < 2 or near[0][0] > _SITE_WITHIN or near[1][0] < _NEXT_SITE * near[0][0]:
        return None
    return near[0][1]


def _letters(readings: Iterable[SpikeReading], site_count: int) -> dict[str, tuple[float, float]]:
    """The place of each site's letter, which is the same all through a map, or nothing when a letter is missing."""

    seen: dict[str, list[tuple[tuple[float, float], int]]] = {}
    for row in readings:
        for letter, place in (row.sites or {}).items():
            seen.setdefault(letter, []).append((place, row.time_ms))
    found = {letter: _most_seen(places) for letter, places in seen.items()}
    letters = {letter: place for letter, (place, times) in found.items()
               if letter in "ABC"[:site_count] and len(times) > max(2, len(seen[letter]) / 2)}
    return letters if len(letters) == site_count else {}


def _most_seen(places: Sequence[tuple[tuple[float, float], int]]) -> tuple[tuple[float, float] | None, list[int]]:
    """The place where most pictures show something, and the times of those pictures."""

    times: dict[tuple[float, float], set[int]] = {}
    for place, time_ms in places:
        times.setdefault(place, set()).add(time_ms)
    best, most = None, set()
    for place in times:
        near = set().union(*(seen for other, seen in times.items() if math.dist(place, other) <= _SAME_PLACE))
        if len(near) > len(most):
            best, most = place, near
    return best, sorted(most)


def _named(banner: str, players: tuple[RosterPlayer, ...]) -> RosterPlayer | None:
    """The one player whom a line such as `FNC Boaster PLANTING` names after the team."""

    words = re.split("[\u4e00-\u9fff]|PLANTING", banner, maxsplit=1, flags=re.IGNORECASE)[0].split()
    # The team's short name is sometimes not read. The first word can then belong to the player's name.
    parts = {" ".join(words), " ".join(words[1:]), *words[1:]}
    found = {player for word in parts if (player := resolve_roster_player(word, players))}
    return found.pop() if len(found) == 1 else None
