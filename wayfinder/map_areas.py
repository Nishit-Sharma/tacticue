"""Which named area of the map a place is in: one name, two when it could be either, a larger part, or nothing.

The map data has one point for each callout, not its borders. The broadcast prints the area the watched
player stands in, so a recording also gives many places whose name is certain. Both kinds are `Marker`s
here. Near a printed place every name is possible that is nearly as close as the nearest one. Areas can lie
above each other while the plan is flat, so names a storey apart are possible further away.

Far from every printed place, or in a recording without them, an area may reach far from its point. Then only
the larger part of the map is told, and only when all areas in reach belong to it.

All places are shares of Riot's official map plan (u to the right, v down, 0 to 1), as in
`wayfinder.positions.Place`.
"""
from __future__ import annotations

import heapq
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np

CELLS = 190  # one cell is about two pixels of the 1080p minimap
FAR = 0.16  # no name for a place further than this from every marker
NEARER = 0.5  # another name is possible when the walk to the nearest is more than this share of the walk to it
ONE_ICON = 10 / 380  # or when it is no further than one icon on the minimap
STOREY = 180  # game units between the callout points of areas that can lie above each other
STOREY_REACH = 0.04
LEARNED = 0.05  # how near a printed place has to be for names to be told
ENOUGH_PLACES = 8  # an area printed in fewer places than this may reach further than they show
POINT_REACH = 0.2  # how far such an area may reach from its callout point
ASTRAY = 0.35  # an area printed further than this from its callout point was printed for a device or somebody else
SPAWN_REACH = 0.3  # a spawn is a whole part of the map with one point
SPAWN_ASTRAY = 0.5  # on Split the attackers' spawn is really printed up to 0.42 from its point

SITE, SPAWN = "Site", "Spawn"


@dataclass(frozen=True)
class Marker:
    """A place whose name is known. `area` is the game's own full name, such as "A Site" or "Mid Link"."""

    area: str
    u: float
    v: float
    height: float | None = None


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

    `either` holds two names when it is one of them, such as "A Rafters" above "A Site". `part` can be known
    while the others are not.
    """

    area: str = ""
    part: str = ""
    either: tuple[str, ...] = ()


NOWHERE = AreaName()


def part_of(area: str) -> str:
    """The game names an area by its part and its own word; only the last word is never the part."""
    for part in ("Attacker Side", "Defender Side", "Mid", "A", "B", "C"):
        if area.startswith(part + " "):
            return part
    raise ValueError(f"{area!r} does not start with a part of the map")


def callout_markers(callouts: Mapping[str, Sequence[float]]) -> tuple[Marker, ...]:
    """From name -> (u, v, height) of the callout's point."""
    return tuple(Marker(name, *map(float, point)) for name, point in sorted(callouts.items()))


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
        # Somebody who stands still is one place, however many pictures show it.
        names = Counter(area for area, _ in {(markers[i].area, _cell(*spots[i])) for i in np.flatnonzero(close)})
        others = sum(names.values()) - names[marker.area]
        if others < least or names[marker.area] - 1 >= others / 2:
            kept.append(marker)
    return tuple(kept)


class MapAreas:
    """The names of one map. Making it takes a second or two; asking it is a look into a table."""

    def __init__(self, plan: np.ndarray, callouts: Sequence[Marker], printed: Sequence[Marker] = ()) -> None:
        if not (*callouts, *printed):
            raise ValueError("a map without markers has no named areas")
        self.names = sorted({m.area for m in (*callouts, *printed)})
        self.floor = _floor(plan)
        from_point = self._by_name(callouts)
        printed = drop_misfits([m for m in printed if not self._astray(m, from_point)])
        self._walks = self._by_name((*callouts, *printed)) if printed else from_point
        to_printed = _walks(self.floor, _cells(printed))
        self._learned = to_printed <= LEARNED
        reach = np.array([SPAWN_REACH if name.endswith(SPAWN) else POINT_REACH for name in self.names])
        self._in_reach = from_point <= reach[:, None, None]
        places = Counter(area for area, _ in {(m.area, _cell(m.u, m.v)) for m in printed})
        self.little_known = {name for name in self.names if places[name] < ENOUGH_PLACES}
        little_known = np.array([name in self.little_known for name in self.names])[:, None, None]
        self._possible = self._near_as_the_nearest(callouts) | (
            self._in_reach & little_known & (to_printed > ONE_ICON)
        )
        nearest, walk = self._walks.argmin(0), self._walks.min(0)
        self._known = walk <= FAR
        self._nearest = [[self.names[k] if far < np.inf else "" for k, far in zip(*row)] for row in zip(nearest, walk)]
        self._to_site: dict[str, np.ndarray] = {}
        self._fields = _planting_fields(plan, [m for m in callouts if m.area in self.sites])

    def _by_name(self, markers: Sequence[Marker]) -> np.ndarray:
        return np.stack([_walks(self.floor, _cells(m for m in markers if m.area == name)) for name in self.names])

    def _astray(self, marker: Marker, from_point: np.ndarray) -> bool:
        """An area without a point is never astray."""
        cell = _cell(marker.u, marker.v)
        if cell is None:
            return False
        limit = SPAWN_ASTRAY if marker.area.endswith(SPAWN) else ASTRAY
        return limit < from_point[self.names.index(marker.area)][cell] < np.inf

    def _near_as_the_nearest(self, callouts: Sequence[Marker]) -> np.ndarray:
        heights = {m.area: m.height for m in callouts if m.height is not None}
        height = np.array([heights.get(name, np.nan) for name in self.names])
        nearest, walk = self._walks.argmin(0), self._walks.min(0)
        apart = np.abs(height[:, None, None] - height[nearest]) >= STOREY
        margin = np.where(apart, STOREY_REACH, ONE_ICON)
        with np.errstate(invalid="ignore"):
            return (NEARER * self._walks < walk) | (self._walks - walk <= margin)

    def name(self, u: float, v: float) -> AreaName:
        cell = _cell(u, v)
        if cell is None or not self._known[cell]:
            return NOWHERE
        table = self._possible if self._learned[cell] else self._in_reach
        possible = tuple(name for name, is_possible in zip(self.names, table[(slice(None), *cell)]) if is_possible)
        parts = {part_of(name) for name in possible}
        part = parts.pop() if len(parts) == 1 else ""
        if not self._learned[cell] or len(possible) > 2:
            return AreaName("", part)
        return AreaName(possible[0], part) if len(possible) == 1 else AreaName("", part, possible)

    def on_site(self, u: float, v: float) -> tuple[str, bool]:
        """The site a place belongs to ("" for none), and whether that is sure or only its border, where many turn back.

        The borders of a site that was hardly printed are not known. Then only its planting field is sure.
        """
        cell = _cell(u, v)
        if cell is None or not self._known[cell]:
            return "", False
        if (field := self._fields.get(cell)) in self.little_known:
            return field, True
        site = self._nearest[cell[0]][cell[1]]
        if site not in self.sites or site in self.little_known:
            reached = [name for name in self.sites if name in self.little_known and self._in_reach[(self.names.index(name), *cell)]]
            return min(reached, key=lambda name: self._walks[(self.names.index(name), *cell)], default=""), False
        others = np.delete(self._walks[(slice(None), *cell)], self.names.index(site))
        return site, bool(self._walks[(self.names.index(site), *cell)] <= NEARER * others.min(initial=np.inf))

    def walk(self, site: str, u: float, v: float) -> float:
        """The shortest walk from a place to a site or its border, in shares of the plan."""
        if site not in self._to_site:
            near = np.array(self._nearest) == site
            if site in self.little_known:
                near |= self._in_reach[self.names.index(site)]
            self._to_site[site] = _walks(self.floor, [tuple(cell) for cell in np.argwhere(near).tolist()])
        cell = _cell(u, v)
        return float(self._to_site[site][cell]) if cell else float("inf")

    @property
    def sites(self) -> tuple[str, ...]:
        return tuple(name for name in self.names if name.split()[1:] == [SITE])


def _cell(u: float, v: float) -> tuple[int, int] | None:
    row, column = int(v * CELLS), int(u * CELLS)
    return (row, column) if u >= 0 and v >= 0 and row < CELLS and column < CELLS else None


def _cells(markers: Iterable[Marker]) -> list[tuple[int, int]]:
    return [cell for marker in markers if (cell := _cell(marker.u, marker.v))]


def _planting_fields(plan: np.ndarray, sites: Sequence[Marker]) -> dict[tuple[int, int], str]:
    """The cells of the yellow fields on the plan, each with the nearest site."""
    small = cv2.resize(plan, (CELLS, CELLS), interpolation=cv2.INTER_AREA).astype(int)
    yellow = (small[..., 3] > 80) & (small[..., 1:3].min(2) - small[..., 0] >= 20)
    return {
        (int(row), int(column)): min(sites, key=lambda m: np.hypot(m.u - column / CELLS, m.v - row / CELLS)).area
        for row, column in np.argwhere(yellow) if sites
    }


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
