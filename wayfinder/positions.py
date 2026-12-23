"""Where every living player stands on the broadcast minimap, or "unknown" and why.

Three steps, each able to say no:

1. `fit_map` lays Riot's official map plan over the walls on the minimap and names the map.
2. `minimap_share` checks for one picture that those walls are really on screen.
3. `Reader.read` finds the portrait of each living player on the list it is given.

The reader compares every icon with all agents in the catalog, not only with the ten on the list. When an
agent off the list fits an icon better, nobody gets it and it is reported as a stranger. `fill_gaps`
follows players over time, for moments without a clear picture only.

A single moment cannot prove the list right. A wrong agent who looks like the real one is sometimes
placed, and with the two sides swapped a moment can look fine. When both teams have the same five agents,
no picture ever shows that the sides are swapped. So before using any place, a caller must run
`roster_doubts` over the whole match and stop if it names anybody, and must confirm which team attacks in
some other way than from the minimap.

Riot's pictures and the trained network are not part of the repository. `tools/positions.py` fetches
and makes them; this module opens only files whose hash is pinned in the manifest.
Nothing here can tell a replay from live play: broadcasts show the same minimap in both. The caller
has to say so (`live`).
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np

MANIFEST = Path(__file__).resolve().parents[1] / "data/vision/minimap-positions.json"

# The minimap corner of a broadcast picture, always worked on at its size in a 1080p picture.
VIEW_HEIGHT, VIEW_WIDTH = 491, 470
SIDES = ("attacker", "defender")

SEEN, FOLLOWED, UNKNOWN = "seen", "followed", "unknown"
NOT_LIVE = "not live play"
NO_MINIMAP = "no minimap on screen"
NOT_SEEN = "not seen"
TWO_PLACES = "two places look alike"
CHECK_ROSTER = "check the roster"
LIST_DISAGREES = "check the roster: several icons are nobody's on the list"
KILLS_DISAGREE = "the picture does not match the kill list"
SIDE_HIDDEN = "the outline hides the team colour"

MIN_FIT, MIN_FIT_LEAD = 0.22, 1.8
MIN_SHARE = 0.06
MIN_SCORE = 0.35
NEAR_EQUAL = 0.75
MIN_ICON = 0.6
MIN_STRANGER = 0.5
# An agent who is not on the list has to look this much more like the icon than one who is.
STRANGER_HANDICAP = 4.0
SAME_ICON = 7.0
# On a true list, a player looked like one and the same other agent in up to 8 % of their moments; a wrong
# agent showed in 32 % or more, even the closest lookalike.
DOUBT_SHARE = 0.15
WINDOW_EDGE = 12  # pixels of the view kept around the map; more of them changed no place
MAX_GAP_MS = 1500
READ_THREADS = 3
MAX_SPEED = 25.0  # minimap pixels a second; running is about 20


class PositionsUnavailable(RuntimeError):
    """A picture or the network is missing, or is not the pinned file."""


NO_NETWORK = (
    "the trained network {name} is missing. `tools/positions.py fetch` does not bring it: the file is not public, so ask "
    "the project's owner for it. Training again makes a different file, which needs a new pin and a new test"
)


# Pictures --------------------------------------------------------------------------------------


class Pictures:
    """Riot's portraits and map plans from the cache, each checked against its pinned hash."""

    def __init__(self, cache: Path, manifest: Path = MANIFEST) -> None:
        self.pins = json.loads(Path(manifest).read_text())
        self.folder = Path(cache) / self.pins["catalog_version"]
        self.agents = [row["id"] for row in self.pins["agents"]]
        self.maps = [row["id"] for row in self.pins["maps"]]

    def load(self, group: str, name: str, kind: str) -> np.ndarray:
        row = next((row for row in self.pins[group] if row["id"] == name), None)
        if row is None:
            raise PositionsUnavailable(f"{name} is not in the pinned catalog")
        data = pinned_bytes(self.folder / row["files"][kind], row["sha256"][kind])
        picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if picture is None or picture.ndim != 3 or picture.shape[2] != 4:
            raise PositionsUnavailable(f"{row['files'][kind]} is not a picture with transparency")
        return picture

    def portrait(self, agent: str, size: int = 64) -> np.ndarray:
        """The round cut the minimap shows. The catalog holds a square bust, so each agent has cut numbers."""
        row = next((row for row in self.pins["agents"] if row["id"] == agent), {})
        scale, left, top = row.get("cut") or self.pins["usual_cut"]
        return round_cut(self.load("agents", agent, "portrait"), scale, left, top, size)

    def plan(self, name: str) -> np.ndarray:
        return self.load("maps", name, "plan")

    def callouts(self, name: str) -> dict[str, list]:
        """The named areas of a map: their point on the plan, height and Chinese name as [u, v, height, Chinese]."""
        pin = self.pins["callouts"]
        return json.loads(pinned_bytes(self.folder / pin["file"], pin["sha256"]))[name]


def pinned_bytes(path: Path, sha256: str, missing: str = "{name} is missing; run tools/positions.py fetch") -> bytes:
    if not path.is_file():
        raise PositionsUnavailable(missing.format(name=path.name))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise PositionsUnavailable(f"{path.name} is not the pinned file")
    return data


def network_bytes(path: Path, pins: Mapping) -> bytes:
    return pinned_bytes(Path(path), pins["network"]["sha256"], NO_NETWORK)


def round_cut(bust: np.ndarray, scale: float, left: float, top: float, size: int = 64) -> np.ndarray:
    """Cut a circle out of a square bust. Scale, left and top are shares of the bust's width."""
    side = 256
    small = cv2.resize(bust, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
    small[..., :3] *= small[..., 3:] / 255
    small = cv2.GaussianBlur(small, (0, 0), max(0.01, side * scale / size / 2.5))
    grow = size / (side * scale)
    move = np.float32([[grow, 0, -left * size / scale], [0, grow, -top * size / scale]])
    cut = cv2.warpAffine(small, move, (size, size), flags=cv2.INTER_LINEAR)
    row, column = np.mgrid[:size, :size]
    middle = (size - 1) / 2
    cut *= np.clip(size / 2 + 0.5 - np.hypot(row - middle, column - middle), 0, 1)[..., None]
    alpha = cut[..., 3:]
    cut[..., :3] = np.where(alpha > 1, cut[..., :3] * 255 / np.maximum(alpha, 1), 0)
    return np.clip(np.rint(cut), 0, 255).astype(np.uint8)


# Minimap and map -------------------------------------------------------------------------------


def minimap_view(picture: np.ndarray) -> np.ndarray:
    """The top left corner of a broadcast picture, at its 1080p size."""
    height, width = picture.shape[:2]
    corner = picture[: round(height * VIEW_HEIGHT / 1080), : round(width * VIEW_WIDTH / 1920)]
    if corner.shape[:2] == (VIEW_HEIGHT, VIEW_WIDTH):
        return corner.copy()
    way = cv2.INTER_CUBIC if corner.shape[0] < VIEW_HEIGHT else cv2.INTER_AREA
    return cv2.resize(corner, (VIEW_WIDTH, VIEW_HEIGHT), interpolation=way)


@dataclass(frozen=True)
class MapFit:
    """The official plan turned by quarter turns, scaled to `size` pixels and put at (left, top)."""

    map_id: str
    turns: int
    size: float
    left: float
    top: float
    score: float
    runner_up: str = ""
    runner_up_score: float = 0.0

    @property
    def sure(self) -> bool:
        return self.score >= MIN_FIT and self.score >= MIN_FIT_LEAD * self.runner_up_score

    def to_view(self, u: float, v: float) -> tuple[float, float]:
        for _ in range(self.turns):
            u, v = v, 1 - u
        return self.left + u * self.size, self.top + v * self.size

    def to_plan(self, x: float, y: float) -> tuple[float, float]:
        u, v = (x - self.left) / self.size, (y - self.top) / self.size
        for _ in range(self.turns):
            u, v = 1 - v, u
        return u, v


def _walls(plan: np.ndarray) -> np.ndarray:
    solid = (plan[..., 3] > 0.35 * 255).astype(np.uint8)
    small = cv2.resize(solid, (512, 512), interpolation=cv2.INTER_AREA)
    return cv2.morphologyEx(small, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32)


def _thin_light_lines(view: np.ndarray, floor: float, top: float) -> np.ndarray:
    grey = view.min(2)
    around = cv2.erode(cv2.medianBlur(grey, 9), np.ones((3, 3), np.uint8))
    return np.clip(grey.astype(np.float32) - around - floor, 0, top) / top


def _best_place(lines: np.ndarray, walls: np.ndarray, size: float, detail: int) -> tuple[float, float, float] | None:
    side = round(size * detail)
    drawn = cv2.GaussianBlur(cv2.resize(walls, (side, side), interpolation=cv2.INTER_AREA), (0, 0), float(detail))
    rows, columns = np.where(drawn > 0.1)
    if not len(rows):
        return None
    top, left = rows.min(), columns.min()
    drawn = drawn[top : rows.max() + 1, left : columns.max() + 1]
    if drawn.shape[0] >= lines.shape[0] or drawn.shape[1] >= lines.shape[1]:
        return None
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(lines, drawn, cv2.TM_CCOEFF_NORMED))
    return score, (x - left) / detail, (y - top) / detail


def fit_map(views: Sequence[np.ndarray], plans: Mapping[str, np.ndarray]) -> MapFit | None:
    """Name the map and lay its plan over the minimap. Use several live pictures seconds apart.

    Only what is on all of them counts: thin light lines in the median picture. Check `sure`.
    """
    if not len(views) or not plans:
        return None
    lines = np.median([_thin_light_lines(view, 25, 60) for view in views], 0).astype(np.float32)
    lines = cv2.GaussianBlur(lines, (0, 0), 1.2)
    lines[:26] = lines[470:] = 0
    found = []
    for name, plan in plans.items():
        walls = _walls(plan)
        best = None
        for turns in range(4):
            turned = np.rot90(walls, turns).copy()
            for size in range(300, 470, 4):
                place = _best_place(lines, turned, size, 1)
                if place and (best is None or place[0] > best[0]):
                    best = (place[0], name, turns, float(size))
        if best:
            found.append(best)
    if not found:
        return None
    found.sort(reverse=True)
    _, name, turns, size = found[0]
    double = cv2.resize(lines, None, fx=2, fy=2)
    turned = np.rot90(_walls(plans[name]), turns).copy()
    fine = [(place, near) for near in np.arange(size - 4, size + 4.1, 0.5) if (place := _best_place(double, turned, near, 2))]
    (score, left, top), size = max(fine)
    runner_up = found[1] if len(found) > 1 else (0.0, "")
    return MapFit(name, turns, float(size), float(left), float(top), float(score), runner_up[1], float(runner_up[0]))


def _laid(picture: np.ndarray, fit: MapFit, way: int) -> np.ndarray:
    """A square picture of the plan, turned, scaled and put where the fit says, on an empty view."""
    side = round(fit.size)
    small = cv2.resize(np.rot90(picture, fit.turns).copy(), (side, side), interpolation=way)
    view = np.zeros((VIEW_HEIGHT + 2 * side, VIEW_WIDTH + 2 * side), picture.dtype)
    row, column = round(fit.top) + side, round(fit.left) + side
    view[row : row + side, column : column + side] = small
    return view[side : side + VIEW_HEIGHT, side : side + VIEW_WIDTH]


class Ground:
    """What the reader needs to know about one fitted map: its walls and where a player can be."""

    def __init__(self, plan: np.ndarray, fit: MapFit) -> None:
        self.fit, self._plan = fit, plan
        self.walls = cv2.GaussianBlur(_laid(_walls(plan), fit, cv2.INTER_AREA), (0, 0), 1)
        floor = cv2.resize((plan[..., 3] > 80).astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_NEAREST)
        self.area = cv2.dilate(_laid(floor, fit, cv2.INTER_NEAREST), np.ones((7, 7), np.uint8)) > 0

    @cached_property
    def window(self) -> tuple[slice, slice, Ground]:
        """The part of the view that holds the map, and this ground as seen in that part alone."""
        rows, columns = np.where(self.area)
        if not len(rows):
            return slice(None), slice(None), self
        # The network works in steps of 8 pixels, so the part starts on one of them.
        top, left = (max(0, int(low.min()) - WINDOW_EDGE) // 8 * 8 for low in (rows, columns))
        part = Ground(self._plan, replace(self.fit, left=self.fit.left - left, top=self.fit.top - top))
        return slice(top, int(rows.max()) + WINDOW_EDGE), slice(left, int(columns.max()) + WINDOW_EDGE), part


def minimap_share(view: np.ndarray, ground: Ground) -> float:
    """How well the map's walls show at their exact place, less the best of four shifted tries.

    Pictures without the minimap score 0.01 or less, pictures with it 0.10 or more.
    """
    lines = cv2.GaussianBlur(_thin_light_lines(view, 20, 50), (0, 0), 1)

    def agree(one: np.ndarray, two: np.ndarray) -> float:
        return float(((one - one.mean()) * (two - two.mean())).mean() / (one.std() * two.std() + 1e-6))

    shifted = max(agree(np.roll(lines, step, axis), ground.walls) for step in (-7, 7) for axis in (0, 1))
    return agree(lines, ground.walls) - shifted


# Players ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Player:
    """One line of the list the reader is given. `alive` comes from the kill list."""

    name: str
    agent: str
    side: str
    alive: bool = True


@dataclass(frozen=True)
class Place:
    """x and y are pixels of the 1080p picture, u and v shares of the official plan (0 to 1)."""

    player: Player
    state: str
    reason: str = ""
    x: float | None = None
    y: float | None = None
    u: float | None = None
    v: float | None = None
    score: float = 0.0


@dataclass(frozen=True)
class Stranger:
    """An icon nobody on the list explains, and the agent it looks like."""

    side: str
    agent: str
    x: float
    y: float
    score: float


@dataclass(frozen=True)
class Reading:
    places: tuple[Place, ...]
    strangers: tuple[Stranger, ...] = ()
    dead_shown: tuple[str, ...] = ()
    minimap: float = 0.0


def _all_unknown(players: Sequence[Player], reason: str, minimap: float = 0.0) -> Reading:
    return Reading(tuple(Place(p, UNKNOWN, reason) for p in players if p.alive), minimap=minimap)


def check_players(players: Sequence[Player], agents: Iterable[str]) -> None:
    known = set(agents)
    if any(p.side not in SIDES or p.agent not in known for p in players):
        raise ValueError("every player needs a known agent and a side")
    if len({(p.side, p.agent) for p in players}) != len(players):
        raise ValueError("a side cannot field the same agent twice")


def match_icons(
    icons: np.ndarray, likeness: np.ndarray, agents: Sequence[str], players: Sequence[Player], ground: Ground,
    minimap: float = 1.0, unlisted: int = 0,
) -> Reading:
    """Give icons to players. `unlisted` players are known to be missing from the list, so they are no sign that it is wrong.

    `icons` is 3 x H x W (nothing, attacker, defender; adds up to 1) and `likeness` agents x H x W, one
    value for every 2 x 2 pixels of the view.
    """
    check_players(players, agents)
    height, width = icons.shape[1:]
    area = ground.area[1::2, 1::2]
    inside = np.zeros((height, width), bool)
    inside[: area.shape[0], : area.shape[1]] = area[:height, :width]
    spots, shares = {}, {}
    for number, side in enumerate(SIDES, 1):
        spots[side] = cv2.blur((icons[number] * inside).astype(np.float32), (3, 3))
        on_list = np.array([any(p.side == side and p.agent == agent for p in players) for agent in agents])
        scaled = likeness - np.where(on_list, 0, np.log(STRANGER_HANDICAP))[:, None, None]
        scaled = np.exp(scaled - scaled.max(0))
        shares[side] = scaled / scaled.sum(0)

    def middle(chart: np.ndarray, row: int, column: int) -> tuple[float, float]:
        top, left = max(0, row - 2), max(0, column - 2)
        part = chart[top : row + 3, left : column + 3]
        rows, columns = np.mgrid[top : top + part.shape[0], left : left + part.shape[1]]
        total = part.sum() + 1e-9
        return float((part * columns).sum() / total * 2 + 1), float((part * rows).sum() / total * 2 + 1)

    charts = {}
    for player in players:
        likely = icons[SIDES.index(player.side) + 1] * shares[player.side][agents.index(player.agent)] * inside
        charts[player] = cv2.blur(likely.astype(np.float32), (3, 3))
    open_players, found = set(players), {}
    while open_players:
        player = max(open_players, key=lambda p: (float(charts[p].max()), p.alive, p.name))
        open_players.discard(player)
        chart = charts[player]
        row, column = divmod(int(chart.argmax()), width)
        best = float(chart[row, column])
        if best < 0.05:
            continue
        rest = chart.copy()
        rest[max(0, row - 5) : row + 6, max(0, column - 5) : column + 6] = 0
        found[player] = (best, *middle(chart, row, column), float(rest.max()))
        for other in open_players:
            charts[other][max(0, row - 1) : row + 2, max(0, column - 1) : column + 2] *= 0.3

    clear = {p: f for p, f in found.items() if f[0] >= MIN_SCORE and f[3] < NEAR_EQUAL * f[0]}
    strangers = _strangers(spots, shares, agents, players, [f for f in found.values() if f[0] >= MIN_SCORE], middle)
    # An agent on the list who only resembles the icon must not get it: the one who fits better is a stranger.
    for player, (score, x, y, _) in list(clear.items()):
        if better := _better_off_list(likeness, agents, players, player, x, y):
            del clear[player]
            strangers += (Stranger(player.side, better, x, y, score),)
    # The player the camera follows has a cream outline, which can hide the team colour. An icon read as the
    # other team's is that player's if they are nowhere else and their own best place is this very icon.
    outlined = {}
    for stranger in strangers:
        for player, (_, x, y, _) in found.items():
            same_agent = player.agent == stranger.agent and player.side != stranger.side
            here = np.hypot(x - stranger.x, y - stranger.y) < SAME_ICON
            if player.alive and player not in clear and same_agent and here:
                outlined[player] = stranger
    clear |= {player: (s.score, s.x, s.y, 0.0) for player, s in outlined.items()}
    strangers = tuple(s for s in strangers if s not in outlined.values())
    dead_shown = tuple(p.name for p in players if not p.alive and p in clear)
    if len(dead_shown) > 1:
        return replace(_all_unknown(players, KILLS_DISAGREE, minimap), dead_shown=dead_shown, strangers=strangers)
    # One stranger leaves the others believable. Two mean a wrong list, such as one with the sides swapped, and
    # then an agent both teams picked would be given to the wrong player without any sign of it.
    if len(strangers) > 1 + unlisted:
        return replace(_all_unknown(players, LIST_DISAGREES, minimap), dead_shown=dead_shown, strangers=strangers)
    places = []
    for player in players:
        if not player.alive:
            continue
        side_strangers = [s for s in strangers if s.side == player.side]
        if player in clear:
            score, x, y, _ = clear[player]
            reason = SIDE_HIDDEN if player in outlined else ""
            places.append(Place(player, SEEN, reason, x, y, *ground.fit.to_plan(x, y), score))
            continue
        score = found.get(player, (0.0,))[0]
        reason = NOT_SEEN if score < MIN_SCORE else TWO_PLACES
        if side_strangers:
            reason = f"{CHECK_ROSTER}: an icon looks like {side_strangers[0].agent}"
        places.append(Place(player, UNKNOWN, reason, score=score))
    return Reading(tuple(places), strangers, dead_shown, minimap)


def _better_off_list(likeness, agents, players, player, x: float, y: float) -> str:
    """The agent not on the player's side of the list who fits the icon at (x, y) better than the player's own, if any."""
    row, column = int(y / 2), int(x / 2)
    near = likeness[:, max(0, row - 1) : row + 2, max(0, column - 1) : column + 2]
    fits = np.exp(near - near.max(0))
    fits = (fits / fits.sum(0)).mean((1, 2))
    listed = {p.agent for p in players if p.side == player.side}
    best = max((agent for agent in agents if agent not in listed), key=lambda agent: fits[agents.index(agent)], default="")
    return best if best and fits[agents.index(best)] > fits[agents.index(player.agent)] else ""


def _strangers(spots, shares, agents, players, explained, middle) -> tuple[Stranger, ...]:
    out = []
    for side in SIDES:
        listed = {p.agent for p in players if p.side == side}
        chart = spots[side].copy()
        while True:
            row, column = divmod(int(chart.argmax()), chart.shape[1])
            score = float(chart[row, column])
            if score < MIN_ICON:
                break
            x, y = middle(spots[side], row, column)
            window = (slice(None), slice(max(0, row - 1), row + 2), slice(max(0, column - 1), column + 2))
            likely = shares[side][window].mean((1, 2))
            best = int(likely.argmax())
            chart[max(0, row - 4) : row + 5, max(0, column - 4) : column + 5] = 0
            near = any(np.hypot(x - f[1], y - f[2]) < SAME_ICON for f in explained)
            if not near and agents[best] not in listed and likely[best] >= MIN_STRANGER:
                out.append(Stranger(side, agents[best], x, y, score))
    return tuple(out)


class Reader:
    """Reads one picture at a time. Make it once: it opens the pictures and the network."""

    def __init__(self, cache: Path, network: Path, manifest: Path = MANIFEST, device: str = "cpu") -> None:
        from wayfinder.positions_net import Matcher

        self.pictures = Pictures(cache, manifest)
        self.agents = self.pictures.agents
        weights = network_bytes(network, self.pictures.pins)
        self.matcher = Matcher(weights, [self.pictures.portrait(agent) for agent in self.agents], device)

    def ground(self, fit: MapFit) -> Ground:
        return Ground(self.pictures.plan(fit.map_id), fit)

    def read(self, view: np.ndarray, players: Sequence[Player], ground: Ground, *, live: bool) -> Reading:
        check_players(players, self.agents)
        if not live:
            return _all_unknown(players, NOT_LIVE)
        share = minimap_share(view, ground) if ground.fit.sure else 0.0
        if share < MIN_SHARE:
            return _all_unknown(players, NO_MINIMAP, share)
        icons, likeness = self.matcher(view)
        return match_icons(icons, likeness, self.agents, players, ground, share)

    def read_many(
        self, views: Sequence[np.ndarray], players: Sequence[Sequence[Player]], ground: Ground, unlisted: int = 0
    ) -> list[Reading]:
        """The same as `read` for pictures of live play, about twice as fast for eight at once.

        `players` has one list for each picture.
        """
        for listed in players:
            check_players(listed, self.agents)
        rows, columns, part = ground.window

        def placed(share: float, listed: Sequence[Player], answer) -> Reading:
            if answer is None:
                return _all_unknown(listed, NO_MINIMAP, share)
            reading = match_icons(*answer, self.agents, listed, part, share, unlisted)
            left, top = columns.start or 0, rows.start or 0
            return replace(
                reading,
                places=tuple(p if p.x is None else replace(p, x=p.x + left, y=p.y + top) for p in reading.places),
                strangers=tuple(replace(s, x=s.x + left, y=s.y + top) for s in reading.strangers),
            )

        with ThreadPoolExecutor(READ_THREADS) as pool:
            shares = list(pool.map(lambda view: minimap_share(view, ground) if ground.fit.sure else 0.0, views))
            shown = [index for index, share in enumerate(shares) if share >= MIN_SHARE]
            answers = dict(zip(shown, self.matcher.many([views[index][rows, columns] for index in shown]))) if shown else {}
            return list(pool.map(placed, shares, players, map(answers.get, range(len(views)))))


# Over time -------------------------------------------------------------------------------------


def roster_doubts(readings: Sequence[Reading], least: int = 3) -> dict[str, list]:
    """Signs over many moments that the list is wrong: agents seen who are not on it, players hardly ever seen.

    Give it the readings of the whole match, and trust no single moment while it names anybody. It cannot
    notice swapped sides when both teams have the same five agents.
    """
    strangers: dict[tuple[str, str], int] = {}
    agents: dict[str, int] = {}
    alive: dict[tuple[str, str], int] = {}  # by name, because teams change sides
    seen: dict[tuple[str, str], list[bool]] = {}
    for reading in readings:
        for key in {(s.side, s.agent) for s in reading.strangers}:
            strangers[key] = strangers.get(key, 0) + 1
        for agent in {s.agent for s in reading.strangers}:
            agents[agent] = agents.get(agent, 0) + 1
        for place in reading.places:
            key = place.player.name, place.player.agent
            if place.reason not in (NOT_LIVE, NO_MINIMAP):
                alive[key] = alive.get(key, 0) + 1
                if place.reason not in (KILLS_DISAGREE, LIST_DISAGREES):
                    seen.setdefault(key, []).append(place.state == SEEN)
    # Whoever is wrongly on the list was alive at least this often
    fewest = min((count for count in alive.values() if count >= least), default=0)
    enough = max(least, DOUBT_SHARE * fewest)
    return {
        "not_on_the_list": sorted((*key, count) for key, count in strangers.items() if agents[key[1]] >= enough),
        "hardly_seen": sorted(
            name for (name, _), hits in seen.items() if len(hits) >= least and sum(hits) < DOUBT_SHARE * len(hits)
        ),
    }


def fill_gaps(track: Sequence[tuple[int, Reading]]) -> list[tuple[int, Reading]]:
    """Fill "not seen" and "two places" between two clear readings of the same player.

    Both have to be within `MAX_GAP_MS` of each other and no further apart than a player can run. A clear
    reading is never changed, and a doubt about the roster, the kills or the screen is never filled.
    """
    out = [(at, list(reading.places)) for at, reading in track]
    clear: dict[Player, list[tuple[int, Place]]] = {}
    for at, reading in track:
        for place in reading.places:
            if place.state == SEEN:
                clear.setdefault(place.player, []).append((at, place))
    for at, places in out:
        for index, place in enumerate(places):
            if place.state != UNKNOWN or place.reason not in (NOT_SEEN, TWO_PLACES):
                continue
            known = clear.get(place.player, [])
            before = max((k for k in known if k[0] < at), key=lambda k: k[0], default=None)
            after = min((k for k in known if k[0] > at), key=lambda k: k[0], default=None)
            if not before or not after or not 0 < after[0] - before[0] <= MAX_GAP_MS:
                continue
            one, two, span = before[1], after[1], after[0] - before[0]
            if np.hypot(two.x - one.x, two.y - one.y) > 3 + MAX_SPEED * span / 1000:
                continue
            if any(before[0] < t < after[0] and not _same_doubt(reading, place.player) for t, reading in track):
                continue
            part = (at - before[0]) / span
            between = {key: getattr(one, key) + part * (getattr(two, key) - getattr(one, key)) for key in "xyuv"}
            places[index] = replace(place, state=FOLLOWED, **between)
    return [(at, replace(reading, places=tuple(places))) for (at, reading), (_, places) in zip(track, out)]


def _same_doubt(reading: Reading, player: Player) -> bool:
    """The player is alive on every picture in the gap, and none of them is a replay or without a minimap."""
    return any(p.player == player and p.reason in (NOT_SEEN, TWO_PLACES) for p in reading.places)
