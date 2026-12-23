"""Which named area of the map a place is in, or "" when it could be two of them.

Riot's map data has one point for each callout, not its borders. The broadcast prints the area the watched
player stands in, so every recording also gives many places whose name is certain. Both kinds are
`Marker`s here. A place gets the name of the marker with the shortest walk to it, unless a marker with
another name is nearly as close, or the printed names right there disagree: some areas lie on top of
each other, and the plan is flat. More printed places make the doubtful strips along the borders thinner.

All places are shares of Riot's official map plan (u to the right, v down, 0 to 1), as in
`wayfinder.positions.Place`.
"""
from __future__ import annotations

import heapq
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

import cv2
import numpy as np

CELLS = 190  # one cell is about two pixels of the 1080p minimap
# The nearest name counts when the walk to it is at most this share of the walk to the next name.
NEARER = 0.5
FAR = 0.16  # no name for a place further than this from every marker
# No name where this share of the printed places within so many cells says something else.
CLOSE_CELLS = 4
OTHERS = 0.34
LEAST_OTHERS = 2

SITE = "Site"


@dataclass(frozen=True)
class Marker:
    """A place whose name is known. `area` is the game's own full name, such as "A Site" or "Mid Link"."""

    area: str
    u: float
    v: float


@dataclass(frozen=True)
class Watched:
    """One picture: whose view the broadcast showed ("" when unclear), the printed area and that player's place."""

    at_ms: int
    player: str
    area: str = ""
    u: float | None = None
    v: float | None = None


@dataclass(frozen=True)
class AreaName:
    """`area` is the callout, `part` the larger piece of the map it belongs to ("A", "Mid", "Attacker Side").

    `part` can be known while `area` is not, when only callouts of the same part are possible.
    """

    area: str = ""
    part: str = ""


NOWHERE = AreaName()


def part_of(area: str) -> str:
    """The game names an area by its part and its own word; only the last word is never the part."""
    for part in ("Attacker Side", "Defender Side", "Mid", "A", "B", "C"):
        if area.startswith(part + " "):
            return part
    raise ValueError(f"{area!r} does not start with a part of the map")


def callout_markers(callouts: Mapping[str, Sequence[float]]) -> tuple[Marker, ...]:
    return tuple(Marker(name, float(u), float(v)) for name, (u, v) in sorted(callouts.items()))


def printed_markers(pictures: Sequence[Watched], step_ms: int = 500) -> tuple[Marker, ...]:
    """The printed places that are certain.

    When the broadcast goes to another player, the text and the marked icon change at slightly different
    times. So the same player must be watched in a picture next to it, and nobody else in either.
    """
    ordered = sorted(pictures, key=lambda picture: picture.at_ms)
    markers = []
    for number, now in enumerate(ordered):
        beside = [
            other.player
            for other in (*ordered[max(0, number - 1) : number], *ordered[number + 1 : number + 2])
            if abs(other.at_ms - now.at_ms) <= 1.5 * step_ms and other.player
        ]
        if now.player and now.area and now.u is not None and set(beside) == {now.player}:
            markers.append(Marker(now.area, now.u, now.v))
    return tuple(markers)


def drop_misfits(markers: Sequence[Marker], near: float = 0.03, least: int = 3) -> tuple[Marker, ...]:
    """Without the markers whose neighbours mostly say something else, such as a name printed for another player."""
    spots = np.array([(m.u, m.v) for m in markers]).reshape(-1, 2)
    kept = []
    for marker in markers:
        close = np.hypot(*(spots - (marker.u, marker.v)).T) <= near
        names = Counter(markers[i].area for i in np.flatnonzero(close))
        others = sum(names.values()) - names[marker.area]
        if others < least or names[marker.area] - 1 >= others / 2:
            kept.append(marker)
    return tuple(kept)


class MapAreas:
    """The names of one map. Making it takes about a second; asking it is a look into a table."""

    def __init__(self, plan: np.ndarray, callouts: Sequence[Marker], printed: Sequence[Marker] = ()) -> None:
        markers = (*callouts, *drop_misfits(printed))
        if not markers:
            raise ValueError("a map without markers has no named areas")
        self.names = sorted({m.area for m in markers})
        self.floor = _floor(plan)
        walks = np.stack([
            _walks(self.floor, [cell for m in markers if m.area == name and (cell := _cell(m.u, m.v))]) for name in self.names
        ])
        parts = [part_of(name) for name in self.names]
        nearest = walks.argmin(0)
        self._nearest = [[self.names[k] if far < np.inf else "" for k, far in zip(*row)] for row in zip(nearest, walks.min(0))]
        self._areas = _winner(walks, self.names, printed)
        self._to_site: dict[str, np.ndarray] = {}
        self._parts = _winner(
            np.stack([np.min([w for w, p in zip(walks, parts) if p == part], 0) for part in sorted(set(parts))]),
            sorted(set(parts)),
            [Marker(part_of(m.area), m.u, m.v) for m in printed],
        )

    def name(self, u: float, v: float) -> AreaName:
        cell = _cell(u, v)
        if cell is None:
            return NOWHERE
        row, column = cell
        area = self._areas[row][column]
        return AreaName(area, part_of(area) if area else self._parts[row][column])

    def nearest(self, u: float, v: float) -> str:
        """The nearest name even when another is as near. Only for the moment somebody crosses a border."""
        cell = _cell(u, v)
        return self._nearest[cell[0]][cell[1]] if cell else ""

    def walk(self, site: str, u: float, v: float) -> float:
        """The shortest walk from a place to a site, in shares of the plan."""
        if site not in self._to_site:
            inside = [(r, c) for r, row in enumerate(self._nearest) for c, near in enumerate(row) if near == site]
            self._to_site[site] = _walks(self.floor, inside)
        cell = _cell(u, v)
        return float(self._to_site[site][cell]) if cell else float("inf")

    @property
    def sites(self) -> tuple[str, ...]:
        return tuple(name for name in self.names if name.split()[1:] == [SITE])


def _cell(u: float, v: float) -> tuple[int, int] | None:
    row, column = int(v * CELLS), int(u * CELLS)
    return (row, column) if u >= 0 and v >= 0 and row < CELLS and column < CELLS else None


def _floor(plan: np.ndarray) -> np.ndarray:
    """Where a player can walk: on the plan, and not on one of its light wall lines."""
    small = cv2.resize(plan, (CELLS, CELLS), interpolation=cv2.INTER_AREA)
    return (small[..., 3] > 80) & (small[..., :3].min(2) < 205)


def _walks(floor: np.ndarray, starts: Sequence[tuple[int, int]]) -> np.ndarray:
    """The shortest walk from any of the starting cells to every cell, in shares of the plan."""
    away = np.full(floor.shape, np.inf)
    waiting = [(0.0, *start) for start in starts]
    for start in starts:
        away[start] = 0.0
    heapq.heapify(waiting)
    steps = [(r, c, float(np.hypot(r, c)) / CELLS) for r in (-1, 0, 1) for c in (-1, 0, 1) if r or c]
    while waiting:
        walk, row, column = heapq.heappop(waiting)
        if walk > away[row, column]:
            continue
        for down, right, length in steps:
            r, c = row + down, column + right
            if not (0 <= r < CELLS and 0 <= c < CELLS):
                continue
            # A wall is expensive, not closed: icons and markers can sit a little inside one.
            further = walk + length * (1 if floor[r, c] else 8)
            if further < away[r, c]:
                away[r, c] = further
                heapq.heappush(waiting, (further, r, c))
    return away


def _winner(walks: np.ndarray, names: Sequence[str], printed: Sequence[Marker]) -> list[list[str]]:
    order = np.argsort(walks, 0)
    first = np.take_along_axis(walks, order[:1], 0)[0]
    second = np.take_along_axis(walks, order[1:2], 0)[0] if len(names) > 1 else np.full(first.shape, np.inf)
    sure = (first <= FAR) & (first <= NEARER * second)
    said = _said_nearby(printed, names)
    others = said.sum(0) - np.take_along_axis(said, order[:1], 0)[0]
    sure &= (others < LEAST_OTHERS) | (others <= OTHERS * said.sum(0))
    return [[names[order[0, r, c]] if sure[r, c] else "" for c in range(walks.shape[2])] for r in range(walks.shape[1])]


def _said_nearby(printed: Sequence[Marker], names: Sequence[str]) -> np.ndarray:
    """For each name and cell: how many cells close by had that name printed. Standing still counts once."""
    said = np.zeros((len(names), CELLS, CELLS), np.float32)
    for marker in printed:
        cell = _cell(marker.u, marker.v)
        if cell and marker.area in names:
            said[(names.index(marker.area), *cell)] = 1
    reach = np.arange(-CLOSE_CELLS, CLOSE_CELLS + 1)
    disk = (np.hypot(*np.meshgrid(reach, reach)) <= CLOSE_CELLS).astype(np.float32)
    return np.stack([cv2.filter2D(layer, -1, disk, borderType=cv2.BORDER_CONSTANT) for layer in said]).round()
