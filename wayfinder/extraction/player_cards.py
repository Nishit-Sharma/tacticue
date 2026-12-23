"""What the ten player cards at the sides of a broadcast show: agent, alive, charges, ultimate and name.

A card names its agent by the icons of the four abilities, compared with Riot's own. A living player's card shows
all four, a dead player's only the ultimate. Whatever is not clear is None, never a guess. The cards are on screen in
live play and some seconds after a round. In the buy phase a table replaces them, and the replays seen so far had none.

A place on screen is no player: when only two are left, some broadcasts move their cards to the top. So a name counts
only for the agent on the same card of the same picture. `decide_players` puts many of them together.

The caller says what is live play: with the round over, charges and shields can come back while the cards are still
there. Riot's icons are not part of the repository, see `tools/positions.py fetch`.
"""
from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import cv2
import numpy as np

from ..positions import MANIFEST, Pictures
from .contract import Frame
from .decode import DecodePlan, visit_selective
from .killfeed import (
    OCRBox, RosterPlayer, _apple_vision_ocr, _UnreadableOCR, prove_text_recognition, resolve_roster_player,
)
from .layouts import frame_pixel_array
from .observations import TeamRole

# Raise this when the same picture is read differently. It is in the key of the saved readings of the cards only.
VERSION = 1
STEP_MS = 1_000
NAMES_EVERY_MS = 10_000

LEFT, RIGHT = "left", "right"
SLOTS = ("grenade", "ability1", "ability2")  # as on the card, from left to right
ULTIMATE = "ultimate"
LIVE = "live"
# Why a stretch has no reading. After TEXT_FAILED the same recording has to be read again.
NOT_SHOWN, NOT_READ, TEXT_FAILED = "not_shown", "not_read", "text_failed"
# Doubts: this event's cards have no places here, and what can be wrong with a list of players.
NO_PLACES, OTHER_AGENT, TWO_AGENTS, NOT_SEEN, NOT_LISTED, OTHER_SIDE, FEW_PICTURES = (
    "cannot_be_read_here", "other_agent", "two_agents", "not_seen", "not_listed", "other_side", "few_pictures")

# The outer strips of the picture, at their size in a 1080p picture. Everything is measured there.
_STRIP, _TOP = 340, 540


@dataclass(frozen=True)
class Style:
    """Where a card has what, in pixels of a 1080p picture, for the top card on the left. The right is its mirror."""

    pitch: int
    bar: tuple[int, int, int]  # from x, to x, y
    ultimate: tuple[float, float]
    ring: int  # radius
    abilities: tuple[float, float, float]
    icons_y: float
    marks_y: float
    mark: tuple[int, int]
    apart: float
    # Chamber's bullets are smaller and stand in rows of four.
    small: tuple[int, int]
    small_apart: float
    name: tuple[int, int, int, int]
    round_marks: bool = True
    slide: int = 1  # how far the marks can be from the middle of their icon


_WEST_2025 = Style(106, (18, 326, 590), (41, 615), 19, (85, 123, 161), 607, 628, (8, 8), 12, (6, 6), 8,
                   (80, 552, 170, 32))
_CHINA_2025 = replace(_WEST_2025, ultimate=(40, 617.5), abilities=(83, 123, 163), icons_y=608.5, marks_y=631,
                      mark=(6, 6), apart=8, name=(75, 552, 170, 32))
_WEST_2026 = Style(106, (76, 323, 591), (41, 614.5), 21, (95.5, 137.5, 179.5), 609.5, 628, (8, 4), 12, (7, 3), 9.1,
                   (82, 555, 150, 32), False)
_CHINA_2026 = Style(100, (152, 299, 618), (72, 641), 18, (107.5, 145.5, 183.5), 641.5, 656, (6, 6), 6.5, (6, 6), 6.5,
                    (95, 583, 130, 27), slide=4)  # one of two charges is not in the middle
# By layout: the one or two ways its broadcasts place the cards.
STYLES = {
    "vct-emea-2025-stage2-mapfeed-1080p": (_WEST_2025,),
    "vct-scoreboard-2025-league": (_WEST_2025, _CHINA_2025),  # EMEA and Americas, Pacific
    "vct-scoreboard-2025-china": (_CHINA_2025,),
    "vct-scoreboard-2025-champions": (_WEST_2026,),
    "vct-scoreboard-2026-china": (_CHINA_2026,),
}

_ULTIMATE_SIZES, _ABILITY_SIZES = (18, 20, 22, 24, 26), (14, 15, 17, 18, 20)
_ULTIMATE_BOX, _ABILITY_BOX = 28, 22
# Inside the ring only: a full white ring touches the corners of the box.
_ROUND = np.hypot(*(np.indices((_ULTIMATE_BOX, _ULTIMATE_BOX)) - (_ULTIMATE_BOX - 1) / 2)).ravel() < 14
# On pictures looked at by eye the right agent has 0.85 or more and leads by 0.10 or more.
MIN_LIKE, MIN_LEAD = 0.75, 0.08
MIN_MARKS, MIN_MARKS_LEAD = 0.75, 0.06
STARS = "astra"  # Her marks are stars, not charges of one ability.
BULLETS = ("chamber", 1)  # The one ability with more than three.

# A player's agent counts from this many pictures on, when this share of them agrees.
MIN_PICTURES, MIN_SHARE = 5, 0.9
# Without a list, a text less like the name than this is another name, when it has MIN_PICTURES and is not just the
# share that may disagree.
MIN_SAME_NAME = 0.6
# Of 255, how far the ultimate's icon and the name stand out. On 350 labelled cards the icon is never under 122, the
# name never under 137 on a dead card and 153 on a living one. What covers a card can have a texture of its own.
MIN_CONTRAST, MIN_NAME_CONTRAST = 110, 90


@dataclass(frozen=True)
class Card:
    side: str
    place: int  # from the top, 0 to 4
    agent: str | None = None
    alive: bool | None = None
    charges: tuple[int | None, int | None, int | None] = (None, None, None)
    ultimate_ready: bool | None = None
    health: int | None = None  # by the length of the bar, so a point or two off
    name: str | None = None
    shown: bool = True


class Icons:
    """Riot's ability icons as small patterns, each in several sizes because the broadcasts draw them differently."""

    def __init__(self, shapes: Mapping[str, Mapping[str, np.ndarray]]) -> None:
        """Take the shape of each agent's four icons, by agent and slot, as their alpha channel."""

        self.agents = list(shapes)
        self.patterns = {
            slot: np.stack([_patterns(row[slot], box, sizes, spot) for row in shapes.values()])
            for slot, box, sizes, spot in ((ULTIMATE, _ULTIMATE_BOX, _ULTIMATE_SIZES, _ROUND),
                                           *((slot, _ABILITY_BOX, _ABILITY_SIZES, None) for slot in SLOTS))
        }

    @classmethod
    def fetched(cls, cache: Path, manifest: Path = MANIFEST) -> Icons:
        """Riot's icons, from where `tools/positions.py fetch` put them. Raises PositionsUnavailable without them."""

        pictures = Pictures(cache, manifest)
        return cls({
            row["id"]: {slot: pictures.load("abilities", f"{_catalog_id(row)}_{slot}", "icon")[..., 3]
                        for slot in (ULTIMATE, *SLOTS)}
            for row in pictures.pins["agents"]
        })

    def likeness(self, slot: str, light: np.ndarray, x: float, y: float) -> np.ndarray:
        """How much the icon at x, y looks like this slot's icon of each agent, up to 1."""

        patterns = self.patterns[slot]
        box = _ULTIMATE_BOX if slot == ULTIMATE else _ABILITY_BOX
        spot = _ROUND if slot == ULTIMATE else None
        seen = np.stack([_unit(_cut(light, x + dx, y + dy, box, box), spot) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
        return (patterns @ seen.T).max(axis=(1, 2))


class CardReader:
    def __init__(self, layout_id: str, icons: Icons, *, ocr: Callable[..., Any] | None = None) -> None:
        self.styles, self.icons = STYLES[layout_id], icons
        self._ocr = ocr or (lambda pixels: _apple_vision_ocr(pixels, ()))
        self._marks = {(style, bullets): _mark_patterns(style, bullets)
                       for style in self.styles for bullets in (False, True)}

    def read(self, picture: np.ndarray, *, names: bool = False) -> tuple[Card, ...]:
        """The ten cards of one BGR picture. Raises _UnreadableOCR when asked for names and text recognition fails."""

        strips = {side: _strip(picture, side) for side in (LEFT, RIGHT)}
        found = []
        for style in self.styles:
            rows = [self._card(style, strips[side], side, place) for side in (LEFT, RIGHT) for place in range(5)]
            cards = [card for card, _ in rows]
            # The marks tell two styles apart, their icons are almost in the same places.
            readable = sum(count is not None for card in cards for count in card.charges)
            found.append((readable, sum(like for _, like in rows), cards, style))
        *_, cards, style = max(found, key=lambda row: row[:2])
        if names and any(card.shown for card in cards):
            found = self._names(style, strips, cards)
            cards = [replace(card, name=found.get((card.side, card.place))) for card in cards]
        return tuple(cards)

    def _card(self, style: Style, strip: np.ndarray, side: str, place: int) -> tuple[Card, float]:
        """One card, and how well its icons fit where this style has them."""

        down = place * style.pitch - _TOP
        light = strip.min(2)

        def across(x: float) -> float:
            return x if side == LEFT else _STRIP - x

        spots = [across(x) for x in style.abilities]
        order = spots if side == LEFT else spots[::-1]
        health = self._health(style, strip, side, round(style.bar[2] + down))
        circle = across(style.ultimate[0]), style.ultimate[1] + down
        ultimate = self.icons.likeness(ULTIMATE, light, *circle)
        abilities = np.stack([self.icons.likeness(slot, light, x, style.icons_y + down)
                              for slot, x in zip(SLOTS, order)])
        # One icon can be covered or drawn differently, so the weakest does not count.
        agent, every = _best((ultimate + abilities.sum(0) - np.minimum(ultimate, abilities.min(0))) / 3)
        alive = True if health and agent is not None and every >= MIN_LIKE else None
        if alive is None:
            agent, _ = _best(ultimate)
            if agent is None:
                return Card(side, place, shown=False), 0.0
            # A card that is just changing has a bit of both, so it says nothing.
            if health is None and abilities[:, agent].mean() < 0.35:
                alive = False
        name = self.icons.agents[agent]
        dark, bright = np.percentile(_cut(light, *circle, _ULTIMATE_BOX, _ULTIMATE_BOX).ravel()[_ROUND], (20, 95))
        # What is behind a card that fades can pass for its bar, or for no marks. And a dead player's card keeps the
        # name, so without one something covers the card. An unclear card says only whose it may be.
        faint = bright - dark < MIN_CONTRAST
        if alive is None or faint or not alive and not _has_name(_name_cell(style, light, side, place)):
            return Card(side, place, name), float(ultimate[agent])
        ready = self._ready(light, *circle, style.ring)
        if not alive:
            return Card(side, place, name, False, ultimate_ready=ready), float(ultimate[agent])
        charges = (None, None, None) if name == STARS else tuple(
            self._charges(style, light, x, style.marks_y + down, (name, number) == BULLETS)
            for number, x in enumerate(order))
        return Card(side, place, name, True, charges, ready, health), every

    def _health(self, style: Style, strip: np.ndarray, side: str, y: int) -> int | None:
        """The share of the bar that is in the team's color, or None without any. It is always full at the outer end."""

        start, end, _ = style.bar
        row = strip[y - 1 : y + 2] if side == LEFT else strip[y - 1 : y + 2, ::-1]
        blue, green, red = np.median(row[:, start:end], axis=0).astype(int).T
        teal = (green > 170) & (green - red > 90) & (blue > 110)
        pink = (red > 170) & (red - green > 90) & (red - blue > 70)
        color = max((teal, pink), key=lambda mask: int(mask[:12].sum()))
        if color[:12].sum() < 4:
            return None
        return max(1, min(100, round(100 * float(color.mean()))))

    def _ready(self, light: np.ndarray, x: float, y: float, radius: int) -> bool | None:
        """A ready ultimate has a white ring without a gap. Before that the ring is in pieces, one for each point."""

        rings = _ring(light, x, y, radius)
        low = float(np.percentile(rings, 6, axis=1).max())
        inside = float(np.median(_ring(light, x, y, radius - 5)[len(rings) // 2]))
        # On pictures looked at by eye: ready from 164 and 68 above the inside, not ready up to 126 and 39 above it.
        if low > 150 and low > inside + 55:
            return True
        return False if low < 140 and low < inside + 45 else None

    def _charges(self, style: Style, light: np.ndarray, x: float, y: float, bullets: bool) -> int | None:
        numbers, patterns, wide, tall = self._marks[style, bullets]
        slide = style.slide
        cells = [_cut(light, x + dx, y + dy, wide, tall) for dx in range(-slide, slide + 1) for dy in (-1, 0, 1)]
        found = (patterns @ np.stack([_unit(cell) for cell in cells]).T).max(1)
        order = np.argsort(-found)
        best, second = order[0], order[1]
        cell = cells[len(cells) // 2]
        ground = float(np.median(cell))
        mark = style.small if bullets else style.mark
        spots = cv2.blur(cell.astype(np.float32), (max(3, mark[0] - 2), max(3, mark[1] - 2)))
        peak = float(spots[3:-3, 3:-3].max())
        if found[best] >= MIN_MARKS and found[best] - found[second] >= MIN_MARKS_LEAD and peak > 170:
            return int(numbers[best])
        # No mark counts as none only where a white one would stand out.
        return 0 if peak < ground + 45 and ground < 170 else None

    def _names(
        self, style: Style, strips: Mapping[str, np.ndarray], cards: Sequence[Card]
    ) -> dict[tuple[str, int], str]:
        # All ten on one sheet, because one request takes about as long for ten names as for one.
        tall = style.name[3]
        lines = []
        for card in cards:
            line = np.zeros((64, 400), np.uint8)
            if card.shown:
                cell = _name_cell(style, strips[card.side].min(2), card.side, card.place).astype(np.float32)
                dark, bright = float(np.median(cell)), float(cell.max())
                cell = np.clip((cell - dark) / max(bright - dark, 1) * 255, 0, 255).astype(np.uint8)
                cell = cv2.resize(cell, None, fx=52 / tall, fy=52 / tall, interpolation=cv2.INTER_CUBIC)
                line[6 : 6 + cell.shape[0], 20 : 20 + cell.shape[1]] = cell
            lines.append(line)
        sheet = np.vstack([np.hstack([lines[place], lines[place + 5]]) for place in range(5)])
        boxes: Iterable[OCRBox] | None = self._ocr(cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR))
        if boxes is None:
            raise _UnreadableOCR("text recognition gave no answer")
        words: dict[tuple[str, int], list[OCRBox]] = defaultdict(list)
        for box in boxes:
            side = LEFT if box.x + box.width / 2 < 0.5 else RIGHT
            words[side, min(4, int((box.y + box.height / 2) * 5))].append(box)
        found = {}
        for key, row in words.items():
            text = " ".join(box.text for box in sorted(row, key=lambda box: box.x))
            # The edge of the portrait can look like a sign before the name.
            text = re.sub(r"^[\W_]+|[\W_]+$", "", text)
            if len(re.sub(r"\W", "", text)) >= 2 and min(box.confidence for box in row) >= 0.3:
                found[key] = text
        return found


def _catalog_id(agent: Mapping[str, Any]) -> str:
    return Path(agent["files"]["portrait"]).name.split("_")[0].lower()


def _strip(picture: np.ndarray, side: str) -> np.ndarray:
    height, width = picture.shape[:2]
    scale = height / 1080
    top, wide = round(_TOP * scale), round(_STRIP * scale)
    part = picture[top:, :wide] if side == LEFT else picture[top:, width - wide :]
    if scale == 1:
        return part
    return cv2.resize(np.ascontiguousarray(part), (_STRIP, 1080 - _TOP), interpolation=cv2.INTER_CUBIC)


def _name_cell(style: Style, light: np.ndarray, side: str, place: int) -> np.ndarray:
    left, top, wide, tall = style.name
    start = left if side == LEFT else _STRIP - left - wide
    down = top + place * style.pitch - _TOP
    return light[down : down + tall, start : start + wide]


def _has_name(cell: np.ndarray) -> bool:
    # The letters of a very short name fill less than two hundredths of the cell.
    return float(np.percentile(cell, 99.5) - np.median(cell)) >= MIN_NAME_CONTRAST


def _ring(light: np.ndarray, x: float, y: float, radius: int) -> np.ndarray:
    """The brightness around rings of about this size at about this place, one row for each."""

    angles = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    near = range(-2, 3)
    shifts = np.array([(dx, dy, dr) for dx in near for dy in near for dr in near])
    across = x - 0.5 + shifts[:, :1] + (radius + shifts[:, 2:]) * np.cos(angles)
    down = y - 0.5 + shifts[:, 1:2] + (radius + shifts[:, 2:]) * np.sin(angles)
    return cv2.remap(light, np.float32(across), np.float32(down), cv2.INTER_LINEAR)


def _cut(light: np.ndarray, x: float, y: float, wide: int, tall: int) -> np.ndarray:
    # Pixel n reaches from n to n + 1, so a thing in the middle of pixel n is at n + 0.5.
    left, top = round(x - wide / 2), round(y - tall / 2)
    return light[top : top + tall, left : left + wide]


def _unit(cell: np.ndarray, spot: np.ndarray | None = None) -> np.ndarray:
    flat = cell.astype(np.float32).ravel()
    flat = flat if spot is None else flat[spot]
    flat = flat - flat.mean()
    # A plain cell has no pattern, so its faint noise must not count as one.
    return flat / max(float(np.linalg.norm(flat)), 4.0 * flat.size**0.5)


def _patterns(alpha: np.ndarray, box: int, sizes: Sequence[int], spot: np.ndarray | None) -> np.ndarray:
    made = []
    for size in sizes:
        icon = cv2.resize(alpha, (size, size), interpolation=cv2.INTER_AREA)
        field = np.zeros((box + 12, box + 12), np.float32)
        start = (box + 12 - size) // 2
        field[start : start + size, start : start + size] = icon
        field = cv2.GaussianBlur(field, (0, 0), 0.6)
        # The broadcasts also place icons between two pixels.
        for dx, dy in ((0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)):
            moved = cv2.warpAffine(field, np.float32([[1, 0, dx], [0, 1, dy]]), field.shape[::-1])
            made.append(_unit(moved[6 : 6 + box, 6 : 6 + box], spot))
    return np.stack(made)


def _mark_patterns(style: Style, bullets: bool) -> tuple[np.ndarray, np.ndarray, int, int]:
    """What one to three marks look like, or up to eight small ones in two rows."""

    wide, tall, fine = 38, 16, 8
    if not bullets:  # No larger than three marks need, or the icon above and the ring of the ultimate get in.
        wide = min(wide, 2 * round(style.apart + style.mark[0] / 2 + 3))
        tall = min(tall, 2 * int(style.marks_y - style.icons_y - 8.5))
    numbers, made = [], []
    for number in range(1, 9 if bullets else 4):
        small = bullets and number > 2
        (across, down), apart = (style.small, style.small_apart) if small else (style.mark, style.apart)
        rows = [min(number, 4), number - 4] if number > 4 else [number]
        field = np.zeros((tall * fine, wide * fine), np.uint8)
        for row, count in enumerate(rows):
            y = tall / 2 + (row - (len(rows) - 1) / 2) * (down + 2)
            for mark in range(count):
                x = wide / 2 + (mark - (count - 1) / 2) * apart
                if style.round_marks:
                    cv2.circle(field, (round(x * fine), round(y * fine)), round(across / 2 * fine), 255, -1)
                else:
                    left, top = round((x - across / 2) * fine), round((y - down / 2) * fine)
                    cv2.rectangle(field, (left, top), (left + across * fine, top + down * fine), 255, -1)
        numbers.append(number)
        made.append(_unit(cv2.GaussianBlur(cv2.resize(field, (wide, tall), interpolation=cv2.INTER_AREA), (0, 0), 0.7)))
    return np.array(numbers), np.stack(made), wide, tall


def _best(scores: np.ndarray) -> tuple[int | None, float]:
    order = np.argsort(-scores)
    top, next_ = float(scores[order[0]]), float(scores[order[1]])
    return (int(order[0]) if top >= MIN_LIKE and top - next_ >= MIN_LEAD else None), top


class CardTrack:
    """The readings of one recording, one decoded picture after the other, in order of time."""

    def __init__(self, layout_id: str, icons: Icons, *, ocr: Callable[..., Any] | None = None) -> None:
        self._reader = CardReader(layout_id, icons, ocr=ocr) if layout_id in STYLES else None
        self._readings: list[dict[str, Any]] = []
        self._why: dict[int, str | None] = {}  # by the time of the picture, None for one that was read
        self._named_ms: int | None = None

    def read(self, picture: np.ndarray, time_ms: int) -> None:
        self._why[time_ms] = self._read(picture, time_ms)

    def _read(self, picture: np.ndarray, time_ms: int) -> str | None:
        height, width = picture.shape[:2]
        # The places are those of a 16:9 picture. Some sizes, such as 848x480, are that only almost.
        if self._reader is None or abs(width / height - 16 / 9) > 0.012:
            return NOT_READ
        why, cards = None, self._reader.read(picture)
        if not any(card.shown for card in cards):
            return NOT_SHOWN
        if self._named_ms is None or time_ms - self._named_ms >= NAMES_EVERY_MS:
            try:
                cards = self._reader.read(picture, names=True)
                self._named_ms = time_ms
            except _UnreadableOCR:
                why = TEXT_FAILED
        rows = [{key: value for key, value in asdict(card).items() if key != "shown"} for card in cards if card.shown]
        self._readings.append({"at_ms": time_ms, "phase": LIVE, "cards": rows})
        return why

    def saved(self, step_ms: int = STEP_MS, asked: Sequence[Sequence[int]] | None = None) -> dict[str, Any]:
        """What to save. `asked` has the moments asked for in order, one row for each stretch without a break.

        Without it the pictures count as asked for, with a break where one is missing between two. In `not_read`,
        `until_ms` is the last moment asked for without a reading.
        """

        seen = sorted(self._why)
        if asked is None:
            breaks = [at for at in range(1, len(seen)) if 2 * (seen[at] - seen[at - 1]) >= 3 * step_ms]
            asked = [seen[start:end] for start, end in zip([0, *breaks], [*breaks, len(seen)])]
        missing: list[dict[str, Any]] = []
        for stretch in asked:
            before = None
            for time_ms in stretch:
                near = _nearest(seen, time_ms, step_ms)
                why = NOT_READ if near is None else self._why[near]
                if why and why == before:
                    missing[-1]["until_ms"] = time_ms
                elif why:
                    missing.append({"since_ms": time_ms, "until_ms": time_ms, "why": why, "who": None})
                before = why
        return {
            "reader": "player_cards", "version": VERSION, "step_ms": step_ms, "readings": self._readings,
            "not_read": missing, "doubts": [] if self._reader else [{"what": NO_PLACES}],
        }


def _nearest(times: Sequence[int], time_ms: int, step_ms: int) -> int | None:
    """The nearest of these ordered times, or None when it is more than half a step away."""

    at = bisect_left(times, time_ms)
    near = min(times[max(0, at - 1) : at + 1], key=lambda other: abs(other - time_ms), default=None)
    return near if near is not None and 2 * abs(near - time_ms) <= step_ms else None


def _asked(live: Iterable[tuple[int, int]]) -> list[list[int]]:
    """The moments to read, one row for each stretch. Stretches that touch or overlap are one."""

    rows: list[set[int]] = []
    until = -1
    for start, end in sorted(live):
        if start < end:
            if not rows or start > until:
                rows.append(set())
            rows[-1].update(range(start, end, STEP_MS))
            until = max(until, end)
    return [sorted(row) for row in rows]


def read_cards(
    source: str | Path, live: Sequence[tuple[int, int]], *, source_sha256: str, layout_id: str, icons: Icons,
    ocr: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Read the cards once a second in the stretches of live play, given as (from, until) in milliseconds.

    Raises TextRecognitionUnavailable, before the recording is opened, when this computer cannot read text.
    """

    track = CardTrack(layout_id, icons, ocr=ocr)
    asked = _asked(live)
    times = [time_ms for stretch in asked for time_ms in stretch]
    if layout_id in STYLES and times:
        if ocr is None:
            prove_text_recognition()

        def visit(frame: Frame) -> None:
            # Where pictures are missing, the nearest one can be far away, even outside live play.
            if _nearest(times, frame.timestamp_ms, STEP_MS) is None:
                return
            picture = frame_pixel_array(frame)
            # The Mac's own decoder gives red first, OpenCV blue first.
            track.read(picture[..., ::-1] if frame.pixel_format == "rgb24" else picture, frame.timestamp_ms)

        visit_selective(source, DecodePlan.requested(timestamps_ms=times), visit, source_id=source_sha256)
    return track.saved(asked=asked)


@dataclass(frozen=True)
class MapPlayer:
    """A player and their agent. `sure` is about the agent and not about the spelling, which other places show too."""

    name: str
    agent: str | None
    side: str | None  # of the screen, the same for the whole map
    sure: bool
    pictures: int  # that show this name with this agent
    against: int  # that show it with another one
    spellings: tuple[tuple[str, int], ...] = ()  # as read, the most common first


def decide_players(
    readings: Iterable[Mapping[str, Any]], listed: Sequence[RosterPlayer] = ()
) -> tuple[tuple[MapPlayer, ...], tuple[dict[str, Any], ...]]:
    """Who plays which agent on one map, and every doubt about it, from the saved readings of that map only.

    A name and an agent count together when one card shows both, so two teammates listed with each other's agent
    are two doubts. The agent on screen wins over the list. Without a list the names are spelled as they were read.
    """

    seen: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for reading in readings:
        for card in reading["cards"]:
            if card["agent"] and card["name"]:
                seen[card["side"], card["name"]][card["agent"]] += 1
    spelled = {} if listed else _names_read(seen)
    names = {row.player: row.agent for row in listed} or dict.fromkeys(spelled.values())
    votes: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    spellings: dict[str, Counter[str]] = defaultdict(Counter)
    strangers: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for (side, text), agents in seen.items():
        match = resolve_roster_player(text, listed)
        player = match.player if match else spelled.get((side, text))
        for agent, count in agents.items():
            if player:
                votes[player][side, agent] += count
                spellings[player][text] += count
            else:
                strangers[side, agent][text] += count
    players, doubts = [], []
    for name, listed_agent in names.items():
        found = votes[name].most_common()
        (side, agent), count = found[0] if found else ((None, None), 0)
        total = sum(votes[name].values())
        sure = count >= MIN_PICTURES and count >= MIN_SHARE * total
        if not found:
            doubts.append({"what": NOT_SEEN, "player": name, "listed": listed_agent})
        elif total < MIN_PICTURES:
            doubts.append({"what": FEW_PICTURES, "player": name, "listed": listed_agent,
                           "seen": [[*key, n] for key, n in found]})
        elif not sure:
            doubts.append({"what": TWO_AGENTS, "player": name, "seen": [[*key, n] for key, n in found]})
        elif sure and listed_agent and _plain(listed_agent) != _plain(agent):
            doubts.append(
                {"what": OTHER_AGENT, "player": name, "listed": listed_agent, "seen": agent, "pictures": count})
        players.append(MapPlayer(name, agent if sure else None, side if sure else None, sure, count, total - count,
                                 tuple(spellings[name].most_common())))
    for (side, agent), texts in sorted(strangers.items()):
        count = sum(texts.values())  # One player, however the name was read.
        known = max((row.pictures for row in players if row.sure and (row.side, row.agent) == (side, agent)), default=0)
        # Next to many pictures of a listed player with this agent, a few other texts are that name misread.
        if count >= MIN_PICTURES and known < MIN_SHARE * (known + count):
            text = texts.most_common(1)[0][0]
            doubts.append({"what": NOT_LISTED, "name": text, "side": side, "seen": agent, "pictures": count})
    # A team stays on its side, so a name read on the other one is somebody else's.
    roles = {row.player: row.team_role for row in listed if row.team_role != TeamRole.UNKNOWN}
    placed = {player.name: (player.side == LEFT) == (roles[player.name] == TeamRole.TARGET)
              for player in players if player.sure and player.name in roles}
    ways = Counter(placed.values())
    for at, player in enumerate(players):
        way = placed.get(player.name)
        if way is not None and ways[way] <= ways[not way]:
            doubts.append({"what": OTHER_SIDE, "player": player.name, "side": player.side, "seen": player.agent})
            players[at] = replace(player, agent=None, side=None, sure=False)
    # Nobody plays an agent that a teammate has.
    taken = Counter((player.side, player.agent) for player in players if player.sure)
    for key, count in taken.items():
        if count > 1:
            twice = [player.name for player in players if player.sure and (player.side, player.agent) == key]
            doubts.append({"what": TWO_AGENTS, "players": twice, "seen": key[1]})
            players = [replace(player, agent=None, sure=False) if player.name in twice else player
                       for player in players]
    return tuple(players), tuple(doubts)


def _names_read(seen: Mapping[tuple[str, str], Counter[str]]) -> dict[tuple[str, str], str]:
    """Which player each text means. Teammates never share an agent, so similar or rare texts with it are misread."""

    texts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for (side, text), agents in seen.items():
        texts[side, agents.most_common(1)[0][0]][text] += sum(agents.values())
    found = {}
    for side in (LEFT, RIGHT):
        team = sorted((row for key, row in texts.items() if key[0] == side), key=lambda row: -sum(row.values()))
        for row in team[:5]:
            total = sum(row.values())
            if total >= MIN_PICTURES:
                name = row.most_common(1)[0][0]
                enough = max(MIN_PICTURES, (1 - MIN_SHARE) * total)
                for text, count in row.items():
                    like = SequenceMatcher(None, text.casefold(), name.casefold()).ratio()
                    found[side, text] = text if count >= enough and like < MIN_SAME_NAME else name
    return found


def _plain(agent: str) -> str:
    return re.sub(r"[^a-z]", "", agent.lower())
