"""From decoded pictures to the saved minimap readings of one recording.

`PositionTrack.read` takes one picture after the other, so the caller can hand the same picture to other
readers. It finds the map on the first live pictures and reads eight pictures at a time. It also reads the area
the broadcast prints for the watched player: these certain places teach `MapAreas` where each area ends.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from wayfinder.extraction.killfeed import (
    TextRecognitionUnavailable, _apple_vision_ocr, _UnreadableOCR, prove_text_recognition,
)
from wayfinder.map_areas import MapAreas, Marker, Watched, callout_markers, printed_markers
from wayfinder.position_facts import ATTACKER, DEFENDER, NOT_READ, STEP_MS, TEXT_FAILED, UNCLEAR, UNITS, save_readings, stretches_of
from wayfinder.positions import (
    SIDES, Ground, Pictures, Player, PositionsUnavailable, Reader, Reading, fit_map, minimap_view,
)

ENGLISH, CHINESE = "en-US", "zh-Hans"
# Where the area is printed, for each kind of broadcast: its language and first line in a 1080p picture.
PRINTED_AT = {
    "vct-emea-2025-stage2-mapfeed-1080p": (ENGLISH, 438),
    "vct-scoreboard-2025-league": (ENGLISH, 438),
    "vct-scoreboard-2025-champions": (ENGLISH, 438),
    "vct-scoreboard-2025-china": (CHINESE, 475),
    "vct-scoreboard-2026-china": (CHINESE, 475),
}
NO_PLACES = "The minimap of this kind of broadcast cannot be read yet."
NO_MAP = "No map was found on the minimap. Is this the right recording, and is the map one the reader knows?"
NO_PICTURES = "No picture of the rounds could be read from the recording, so nobody has a place."
NO_AREAS = "The names of the map's areas are missing, so places have no names. `tools/positions.py fetch` brings them."

AT_ONCE = 8
FRAME_MS = 42  # a picture carries its own time, up to one frame beside the moment asked for
FIT_EVERY_MS, FIT_VIEWS, FIT_TRIES = 4_000, 8, 5
TEXT_LEFT, TEXT_WIDTH, TEXT_HEIGHT = 110, 250, 42  # in a 1080p picture
SHEET_ROWS, SHEET_COLUMNS = 6, 2
SAME_TEXT = 0.8
# The watched player has a cream outline: its darkest color channel, and how far it is above everybody else's.
OUTLINE, OUTLINE_LEAD = 180, 15
# The bars under the watched player's four abilities, in a 1080p picture: red for an attacker, teal for a defender.
# Charges fill the first three, points the last. A device's view has none.
BARS_TOP, BARS_BOTTOM = 1039, 1051
BARS = (756, 824), (870, 938), (984, 1050), (1098, 1162)
BARS_SHARE, BARS_LEAD = 0.015, 4


@dataclass(frozen=True)
class Live:
    """A stretch of live play, and the team that attacks in it."""

    start_ms: int
    end_ms: int
    attackers: str


class PositionTrack:
    """The minimap readings of one map of a recording, one decoded picture after the other, in order of time.

    `players` gives the agent and the team of each of the ten names. `map_id` can be left out: then all maps are
    compared, which takes some seconds. `ocr` takes a picture and a language and gives the text boxes.
    A player whose agent is not known, or is also a teammate's, has no places; the others have.
    """

    def __init__(
        self, layout_id: str, live: Sequence[Live], players: Mapping[str, tuple[str, str]], reader: Reader,
        *, map_id: str | None = None, ocr: Callable[[np.ndarray, str], Any] | None = None,
    ) -> None:
        self.live, self.reader = sorted(live, key=lambda stretch: stretch.start_ms), reader
        count = Counter(players.values())
        self.players = {name: row for name, row in players.items() if row[0] in reader.agents and count[row] == 1}
        self.left_out = sorted(set(players) - set(self.players))
        self.readable = layout_id in PRINTED_AT
        self.language, self._top = PRINTED_AT.get(layout_id, (ENGLISH, 0))
        self.ground: Ground | None = None
        self.map_id = map_id
        self._no_map = False
        self._ocr = ocr
        self._views: list[np.ndarray] = []
        self._viewed_ms: int | None = None
        self._waiting: list[tuple[int, Live, np.ndarray, str]] = []
        self._read: dict[Live, list[tuple[int, Reading]]] = {stretch: [] for stretch in self.live}
        self._watched: dict[int, tuple[str, float | None, float | None]] = {}
        self._strips: list[tuple[int, np.ndarray]] = []
        self._texts: dict[int, str] = {}
        self._text_failed: list[int] = []
        self._no_text = False

    def read(self, picture: np.ndarray, time_ms: int) -> None:
        """One picture with blue first (the Mac's own decoder gives red first). Pictures outside live play are passed over."""
        stretch = next((s for s in self.live if s.start_ms - FRAME_MS <= time_ms <= s.end_ms + FRAME_MS), None)
        if not self.readable or stretch is None or self._no_map:
            return
        view = minimap_view(picture)
        self._waiting.append((time_ms, stretch, view, watched_side(picture)))
        self._strips.append((time_ms, self._strip(picture)))
        if self.ground is None and (self._viewed_ms is None or time_ms - self._viewed_ms >= FIT_EVERY_MS):
            self._views.append(view)
            self._viewed_ms = time_ms
            if len(self._views) % FIT_VIEWS == 0:
                self._find_map()
        while self.ground is not None and len(self._waiting) >= AT_ONCE:
            self._read_waiting()
        if len(self._strips) >= SHEET_ROWS * SHEET_COLUMNS:
            self._read_texts()

    def saved(self, step_ms: int = STEP_MS) -> dict[str, Any]:
        """What the recording keeps. A `text_failed` row in `not_read` means: use it now, and read again next time."""
        if self.ground is None and self._views and not self._no_map:
            self._find_map(last=True)
        while self._waiting and self.ground is not None:
            self._read_waiting()
        if self._strips:
            self._read_texts()
        out = save_readings([self._read[stretch] for stretch in self.live], step_ms)
        for stretch in self.live:
            asked = np.arange(stretch.start_ms, stretch.end_ms + 1, step_ms)
            read = np.array([at for at, _ in self._read[stretch]] or [-np.inf])
            missing = np.abs(asked[:, None] - read).min(1) > step_ms / 2
            out["not_read"] += stretches_of(asked.tolist(), [NOT_READ if gone else "" for gone in missing], None)
        out["not_read"] += [
            {"since_ms": s.start_ms, "until_ms": s.end_ms, "why": UNCLEAR, "who": name} for name in self.left_out for s in self.live
        ]
        out["not_read"] += [{"since_ms": at, "until_ms": at, "why": TEXT_FAILED, "who": None} for at in self._text_failed]
        out["doubts"] += [
            {"kind": "unknown_agent", "who": name, "text": f"Which agent does {name} play? Without it they have no places."}
            for name in self.left_out
        ]
        if not self.readable:
            out["doubts"].append({"kind": "no_places", "who": None, "text": NO_PLACES})
        elif self.live and self._viewed_ms is None:
            out["doubts"].append({"kind": "no_pictures", "who": None, "text": NO_PICTURES})
        elif self._no_map or (self.live and self.ground is None):
            out["doubts"].append({"kind": "no_map", "who": None, "text": NO_MAP})
        elif self.ground is not None and self._callouts() is None:
            out["doubts"].append({"kind": "no_areas", "who": None, "text": NO_AREAS})
        out["map"] = self.ground.fit.map_id if self.ground else None
        out["printed"] = [[m.area, round(m.u * UNITS), round(m.v * UNITS)] for m in self._printed(step_ms)]
        return out

    def _find_map(self, last: bool = False) -> None:
        pictures = self.reader.pictures
        names = [self.map_id] if self.map_id else pictures.maps
        fit = fit_map(self._views, {name: pictures.plan(name) for name in names})
        if fit is not None and fit.sure:
            self.ground, self._views = self.reader.ground(fit), []
        elif last or len(self._views) >= FIT_VIEWS * FIT_TRIES:
            self._no_map, self._views, self._waiting, self._strips = True, [], [], []

    def _read_waiting(self) -> None:
        now, self._waiting = self._waiting[:AT_ONCE], self._waiting[AT_ONCE:]
        listed = [
            [Player(name, agent, SIDES[team != stretch.attackers]) for name, (agent, team) in self.players.items()]
            for _, stretch, _, _ in now
        ]
        readings = self.reader.read_many([view for _, _, view, _ in now], listed, self.ground, len(self.left_out))
        for (time_ms, stretch, view, side), reading in zip(now, readings):
            self._read[stretch].append((time_ms, reading))
            self._watched[time_ms] = watched_player(view, reading, side)

    # The printed area ------------------------------------------------------------------------------

    def _strip(self, picture: np.ndarray) -> np.ndarray:
        scale = picture.shape[0] / 1080
        rows = slice(round(self._top * scale), round((self._top + TEXT_HEIGHT) * scale))
        columns = slice(round(TEXT_LEFT * scale), round((TEXT_LEFT + TEXT_WIDTH) * scale))
        return cv2.resize(picture[rows, columns], (2 * TEXT_WIDTH, 2 * TEXT_HEIGHT), interpolation=cv2.INTER_CUBIC)

    def _read_texts(self) -> None:
        """Twelve pictures in one request: one request each would take as long as the whole minimap."""
        strips, self._strips = self._strips, []
        size = SHEET_ROWS * SHEET_COLUMNS
        for first in range(0, len(strips), size):
            part = strips[first : first + size]
            sheet = np.zeros((SHEET_ROWS * 2 * TEXT_HEIGHT, SHEET_COLUMNS * 2 * TEXT_WIDTH, 3), np.uint8)
            for number, (_, strip) in enumerate(part):
                row, column = divmod(number, SHEET_COLUMNS)
                sheet[row * strip.shape[0] :, column * strip.shape[1] :][: strip.shape[0], : strip.shape[1]] = strip
            try:
                boxes = None if self._no_text else self._recognize(sheet)
            except (_UnreadableOCR, TextRecognitionUnavailable) as error:
                boxes, self._no_text = None, isinstance(error, TextRecognitionUnavailable)
            if boxes is None:
                self._text_failed += [time_ms for time_ms, _ in part]
                continue
            for box in sorted(boxes, key=lambda box: box.x):
                row, column = int((box.y + box.height / 2) * SHEET_ROWS), int((box.x + box.width / 2) * SHEET_COLUMNS)
                if (number := row * SHEET_COLUMNS + column) < len(part):
                    time_ms = part[number][0]
                    self._texts[time_ms] = f"{self._texts.get(time_ms, '')} {box.text}".strip()

    def _recognize(self, sheet: np.ndarray):
        if self._ocr is None:
            prove_text_recognition()
            self._ocr = lambda pixels, language: _apple_vision_ocr(pixels, (), language)
        return self._ocr(sheet, self.language)

    def _callouts(self) -> dict[str, list] | None:
        return _callouts(self.reader.pictures, self.ground.fit.map_id) if self.ground else None

    def _printed(self, step_ms: int) -> tuple[Marker, ...]:
        if (callouts := self._callouts()) is None:
            return ()
        names = area_names(callouts, self.language)
        return printed_markers(
            [Watched(at, name, area_printed(self._texts.get(at, ""), names), u, v) for at, (name, u, v) in self._watched.items()],
            step_ms,
        )


def _callouts(pictures: Pictures, map_id: str) -> dict[str, list] | None:
    try:
        return pictures.callouts(map_id)
    except PositionsUnavailable:
        return None


def area_names(callouts: Mapping[str, Sequence], language: str) -> dict[str, str]:
    """From the printed text to the area. A Chinese name two areas share stands for neither."""
    if language == ENGLISH:
        return {name: name for name in callouts}
    count = Counter(row[3] for row in callouts.values())
    return {row[3]: name for name, row in callouts.items() if row[3] and count[row[3]] == 1}


def area_printed(text: str, names: Mapping[str, str]) -> str:
    """The area a text means. Letters may be misread, but not the one that tells A from B."""
    def plain(words: str) -> str:
        return "".join(words.split()).casefold()

    def part(words: str) -> str:
        return plain(words.split()[0]) if words.split() else ""

    likely = [
        (SequenceMatcher(None, plain(text), plain(printed)).ratio(), area)
        for printed, area in names.items() if part(printed) and plain(text).startswith(part(printed))
    ]
    best = max(likely, default=(0.0, ""))
    return best[1] if best[0] >= SAME_TEXT else ""


def watched_player(view: np.ndarray, reading: Reading, side: str) -> tuple[str, float | None, float | None]:
    """Whose view the broadcast shows, from the cream outline of their icon, and their place. "" when unclear.

    Light walls around an icon look like an outline, so nobody is taken when `side`, the side that is shown, is the
    other one. It is often not known (""); asking for it then costs names of areas and makes none of them safer.
    """
    bright = sorted(((_outline(view, p.x, p.y), p.player.name, p) for p in reading.places if p.x is not None), key=lambda b: b[:2], reverse=True)
    if not bright or bright[0][0] < OUTLINE or (len(bright) > 1 and bright[0][0] - bright[1][0] < OUTLINE_LEAD):
        return "", None, None
    _, name, place = bright[0]
    return (name, place.u, place.v) if side in ("", place.player.side) else ("", None, None)


def watched_side(picture: np.ndarray) -> str:
    """The side of the player whose view is shown, from the color of their ability bars. "" when there are none."""
    scale = picture.shape[0] / 1080
    rows = slice(round(BARS_TOP * scale), round(BARS_BOTTOM * scale))
    bars = [picture[rows, round(left * scale) : round(right * scale)].reshape(-1, 3) for left, right in BARS]
    blue, green, red = np.concatenate(bars).astype(int).T
    reds = np.mean((red > 150) & (red - np.maximum(green, blue) > 80) & (abs(green - blue) < 50))
    teals = np.mean((green > 150) & (green - red > 60) & (blue - red > 30) & (green > blue + 5))
    if max(reds, teals) < BARS_SHARE or max(reds, teals) < BARS_LEAD * min(reds, teals):
        return ""
    return ATTACKER if reds > teals else DEFENDER


def _outline(view: np.ndarray, x: float, y: float) -> float:
    """How bright the ring around an icon is: the median over 16 directions of the brightest pixel in each."""
    top, left = int(y) - 13, int(x) - 13
    patch = view[max(0, top) : top + 27, max(0, left) : left + 27]
    if patch.shape[:2] != (27, 27):
        return 0.0
    rows, columns = np.mgrid[top : top + 27, left : left + 27]
    away = np.hypot(columns + 0.5 - x, rows + 0.5 - y)
    ring = (away > 7.8) & (away < 10.8)
    direction = ((np.arctan2(rows - y, columns - x) + np.pi) / (2 * np.pi) * 16).astype(int)[ring] % 16
    brightest = np.zeros(16)
    np.maximum.at(brightest, direction, patch.min(2)[ring])
    return float(np.median(brightest))


def map_areas(saved: Mapping[str, Any], pictures: Pictures) -> MapAreas | None:
    """The named areas for `facts`, from the callout points and what this recording printed. None without them."""
    if not saved.get("map") or (callouts := _callouts(pictures, saved["map"])) is None:
        return None
    printed = [Marker(area, u / UNITS, v / UNITS) for area, u, v in saved["printed"]]
    return MapAreas(pictures.plan(saved["map"]), callout_markers({name: row[:3] for name, row in callouts.items()}), printed)
