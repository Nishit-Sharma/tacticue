"""Made-up broadcast minimaps for training `wayfinder.positions`. No video is used, only Riot's pictures.

A scene has players, and everything that must not be read as one: painted site letters, ability icons
on dark or black discs, triangles and dots, cones of sight, walls, smokes, crosses of dead players, and
the Spike carried, dropped or planted.
"""
from __future__ import annotations

import cv2
import numpy as np

from wayfinder.positions import VIEW_HEIGHT, VIEW_WIDTH, Pictures

# Never trained on, so that a test on them says how a new agent will do.
WITHHELD = ("hush", "miks", "veto", "vyse", "waylay")
FINE = 4
RED, GREEN = (70, 50, 215), (170, 215, 75)
SPIKE = (30, 235, 225)
PLANTED = (25, 175, 235)


class Kit:
    """Everything cut and scaled once, so that a scene takes a few hundredths of a second."""

    def __init__(self, pictures: Pictures, withheld: tuple[str, ...] = WITHHELD) -> None:
        self.agents = [agent for agent in pictures.agents if agent not in withheld]
        self.portraits = [pictures.portrait(agent) for agent in self.agents]
        self.figures = [
            cv2.resize(pictures.load("agents", agent, "figure"), (512, 465), interpolation=cv2.INTER_AREA)
            for agent in self.agents
        ]
        self.plans = [cv2.resize(pictures.plan(name), (840, 840), interpolation=cv2.INTER_AREA) for name in pictures.maps]
        self.glyphs = [
            cv2.resize(pictures.load("abilities", row["id"], "icon")[..., 3], (64, 64), interpolation=cv2.INTER_AREA)
            for row in pictures.pins["abilities"]
        ]

    def bank(self, rng: np.random.Generator, invented: int = 24) -> list[np.ndarray]:
        """The trained agents plus faces that are no agent, so the network learns to compare, not to name."""
        return self.portraits + [self._invent(rng) for _ in range(invented)]

    def _invent(self, rng: np.random.Generator) -> np.ndarray:
        number = int(rng.integers(len(self.agents)))
        if rng.random() < 0.5:
            figure = self.figures[number]
            height, width = figure.shape[:2]
            side = int(height * rng.uniform(0.3, 0.6))
            row, column = int(rng.uniform(0, 0.35) * height), int(rng.uniform(0.05, 0.95) * (width - side))
            face = cv2.resize(figure[row : row + side, column : column + side], (64, 64), interpolation=cv2.INTER_AREA)
            if (face[..., 3] > 128).mean() < 0.45:
                return self._invent(rng)
        else:
            face = self.portraits[number].copy()
        if rng.random() < 0.6:
            face = face[:, ::-1].copy()
        tones = cv2.cvtColor(face[..., :3], cv2.COLOR_BGR2HSV).astype(np.int32)
        tones[..., 0] = (tones[..., 0] + rng.integers(15, 165)) % 180
        tones[..., 1] = np.clip(tones[..., 1] * rng.uniform(0.5, 1.5), 0, 255)
        tones[..., 2] = np.clip(tones[..., 2] * rng.uniform(0.6, 1.35), 0, 255)
        face[..., :3] = cv2.cvtColor(tones.astype(np.uint8), cv2.COLOR_HSV2BGR)
        row, column = np.mgrid[:64, :64]
        face[..., 3] = np.where(np.hypot(row - 31.5, column - 31.5) < 32, face[..., 3], 0)
        return face


def _stamp(view: np.ndarray, colour: np.ndarray, alpha: np.ndarray, x: float, y: float) -> None:
    """Lay a sprite, drawn `FINE` times too large, on the view with its middle at (x, y), between pixels too."""
    side = alpha.shape[0] // FINE
    left, top = int(np.floor(x - side / 2)), int(np.floor(y - side / 2))
    part_x, part_y = x - side / 2 - left, y - side / 2 - top
    move = np.float32([[1 / FINE, 0, part_x + 0.5 / FINE - 0.5], [0, 1 / FINE, part_y + 0.5 / FINE - 0.5]])
    paint = cv2.warpAffine(cv2.blur(colour * alpha[..., None], (FINE, FINE)), move, (side + 1, side + 1))
    cover = cv2.warpAffine(cv2.blur(alpha, (FINE, FINE)), move, (side + 1, side + 1))
    height, width = view.shape[:2]
    x0, y0, x1, y1 = max(0, left), max(0, top), min(width, left + side + 1), min(height, top + side + 1)
    if x1 <= x0 or y1 <= y0:
        return
    window = slice(y0 - top, y1 - top), slice(x0 - left, x1 - left)
    view[y0:y1, x0:x1] = view[y0:y1, x0:x1] * (1 - cover[window][..., None]) + paint[window]


def _shade(view: np.ndarray, mask: np.ndarray, colour, strength: float) -> None:
    """Tint the view where the mask (0 to 255) is set."""
    x, y, width, height = cv2.boundingRect(mask)
    if width and height:
        cover = mask[y : y + height, x : x + width, None].astype(np.float32) * (strength / 255)
        view[y : y + height, x : x + width] *= 1 - cover
        view[y : y + height, x : x + width] += cover * np.float32(colour)


def _icon(rng, portrait: np.ndarray, defender: bool, size: float, watched: bool) -> tuple[np.ndarray, np.ndarray]:
    side = 40 * FINE
    middle = side / 2
    colour, alpha = np.zeros((side, side, 3), np.float32), np.zeros((side, side), np.float32)

    def near(tone):
        return tuple(float(np.clip(part + rng.normal(0, 10), 0, 255)) for part in tone)

    ring, tip = (near((178, 226, 135)), near((178, 228, 62))) if defender else (near((78, 62, 200)), near((62, 42, 222)))
    radius, turn, reach = (size / 2 + rng.uniform(0.9, 1.7)) * FINE, rng.uniform(0, 2 * np.pi), (size / 2 + rng.uniform(5.5, 8)) * FINE
    pointer = np.array([
        [middle + length * np.cos(turn + lean), middle + length * np.sin(turn + lean)]
        for length, lean in ((reach, 0), (radius, 0.8), (radius, -0.8))
    ])

    def fill(points, radius, tone):
        for target, value in ((colour, tone), (alpha, 1)):
            cv2.fillPoly(target, [points.astype(np.int32)], value)
            cv2.circle(target, (int(middle), int(middle)), int(radius), value, -1)

    if watched:
        fill(middle + (pointer - middle) * 1.13, radius + 1.4 * FINE, near((205, 240, 250)))
    fill(pointer, 1, tip)
    cv2.circle(colour, (int(middle), int(middle)), int(radius), ring, -1)
    cv2.circle(alpha, (int(middle), int(middle)), int(radius), 1, -1)
    across = round(size * FINE)
    # The cut numbers of a new agent are a guess: move and scale the face a little inside its circle.
    grow, shift = 64 / across * rng.uniform(0.94, 1.06), rng.normal(0, 1.2, 2)
    move = np.float32([[grow, 0, 32 - grow * across / 2 + shift[0]], [0, grow, 32 - grow * across / 2 + shift[1]]])
    face = portrait.astype(np.float32)
    face[..., :3] *= face[..., 3:] / 255
    face = cv2.warpAffine(face, move, (across, across), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    row, column = np.mgrid[:across, :across]
    face[np.hypot(row + 0.5 - across / 2, column + 0.5 - across / 2) > across / 2] = 0
    start = int(round(middle - across / 2))
    spot = slice(start, start + across), slice(start, start + across)
    colour[spot] = colour[spot] * (1 - face[..., 3:] / 255) + face[..., :3]
    return colour, alpha


def _spike(rng, planted: bool) -> tuple[np.ndarray, np.ndarray]:
    side = 32 * FINE
    colour, alpha = np.zeros((side, side, 3), np.float32), np.zeros((side, side), np.float32)
    middle = side // 2
    tone = tuple(float(part + rng.normal(0, 8)) for part in (PLANTED if planted else SPIKE))
    dark = (15, 40, 40)
    if planted:
        half, turn = rng.uniform(5.5, 7.5) * FINE, rng.uniform(0, np.pi / 2)
        corners = np.array([[np.cos(turn + k * np.pi / 2), np.sin(turn + k * np.pi / 2)] for k in range(4)]) * half * 1.35 + middle
    else:
        up = -1 if rng.random() < 0.35 else 1
        corners = np.array([[-9, -5 * up], [9, -5 * up], [0, 9 * up]]) * FINE * rng.uniform(0.9, 1.1) + middle
    for target, value in ((colour, tone), (alpha, 1)):
        cv2.fillPoly(target, [corners.astype(np.int32)], value)
    if planted:
        for corner in corners:
            cv2.line(colour, (middle, middle), tuple(int(v) for v in corner), dark, FINE // 2)
        if rng.random() < 0.6:
            for corner in (corners + np.roll(corners, 1, 0)) / 2:
                cv2.circle(colour, tuple(int(v) for v in corner), int(1.6 * FINE), dark, -1)
                cv2.circle(alpha, tuple(int(v) for v in corner), int(1.6 * FINE), 0.5, -1)
    cv2.circle(colour, (middle, middle), int(3.8 * FINE), dark, FINE)
    cv2.circle(colour, (middle, middle), int(1.3 * FINE), dark, -1)
    return colour, alpha


def _glyph_disc(rng, kit: Kit) -> tuple[np.ndarray, np.ndarray, float]:
    side = 40 * FINE
    middle = side // 2
    black = rng.random() < 0.4
    radius = rng.uniform(9, 13) if black else rng.uniform(7.5, 11)
    team = RED if rng.random() < 0.5 else GREEN
    base, ink = ((8, 8, 8), (245, 245, 245)) if black else (
        tuple(part * rng.uniform(0.2, 0.45) + 15 for part in team), tuple(part * rng.uniform(0.6, 1) + 20 for part in team))
    colour, alpha = np.zeros((side, side, 3), np.float32), np.zeros((side, side), np.float32)
    colour[:] = base
    cv2.circle(alpha, (middle, middle), int(radius * FINE), 1, -1)
    glyph = kit.glyphs[int(rng.integers(len(kit.glyphs)))]
    across = int(radius * FINE * rng.uniform(1.1, 1.6))
    glyph = cv2.resize(glyph, (across, across), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    start = middle - across // 2
    spot = slice(start, start + across), slice(start, start + across)
    colour[spot] = colour[spot] * (1 - glyph) + np.float32(ink) * glyph
    if rng.random() < 0.3:
        cv2.circle(colour, (middle, middle), int(radius * FINE), ink, FINE)
    return colour, alpha, 1.0 if black else float(rng.uniform(0.65, 1))


def _letter(rng, letter: str) -> tuple[np.ndarray, np.ndarray]:
    side = 36 * FINE
    alpha = np.zeros((side, side), np.float32)
    font = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX)[int(rng.integers(2))]
    thick = int(rng.integers(9, 14))
    tall = rng.uniform(11, 17) * FINE
    size = cv2.getFontScaleFromHeight(font, int(tall), thick)
    (width, height), _ = cv2.getTextSize(letter, font, size, thick)
    cv2.putText(alpha, letter, ((side - width) // 2, (side + height) // 2), font, size, 1, thick, cv2.LINE_AA)
    colour = np.zeros((side, side, 3), np.float32)
    colour[:] = rng.uniform(20, 70) * np.float32((0.9, 1.05, 1.0))
    return colour, alpha


def _background(rng) -> np.ndarray:
    grid = int(rng.integers(2, 9))
    tones = rng.uniform(0, 255, (grid, grid, 3)).astype(np.float32) * rng.uniform(0.3, 1) + rng.uniform(0, 120, 3).astype(np.float32)
    way = (cv2.INTER_CUBIC, cv2.INTER_NEAREST, cv2.INTER_LINEAR)[int(rng.integers(3))]
    view = cv2.resize(tones, (VIEW_WIDTH, VIEW_HEIGHT), interpolation=way)
    for _ in range(rng.integers(0, 8)):
        points = rng.uniform(-50, 520, (int(rng.integers(3, 6)), 2)).astype(np.int32)
        cv2.fillPoly(view, [points], tuple(rng.uniform(0, 255, 3)))
    return np.clip(cv2.GaussianBlur(view, (0, 0), rng.uniform(0.6, 5)), 0, 255)


def make_scene(
    rng: np.random.Generator, kit: Kit, bank: list[np.ndarray], crowd: tuple[int, int] = (6, 14)
) -> tuple[np.ndarray, list[list[float]]]:
    """A view and its players as [number in the bank, 0 attacker or 1 defender, x, y, share not covered]."""
    view = _background(rng)
    side, left, top = round(rng.uniform(365, 425)), int(39 + rng.uniform(-4, 6)), int(39 + rng.uniform(-4, 6))
    plan = np.rot90(kit.plans[int(rng.integers(len(kit.plans)))], int(rng.integers(4)))
    plan = cv2.resize(plan, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
    height, width = min(side, VIEW_HEIGHT - top), min(side, VIEW_WIDTH - left)
    plan = plan[:height, :width]
    cover = plan[..., 3:] / 255 * rng.uniform(0.85, 1)
    view[top : top + height, left : left + width] *= 1 - cover
    view[top : top + height, left : left + width] += plan[..., :3] * rng.uniform(0.9, 1.08) * cover
    floor = np.zeros((VIEW_HEIGHT, VIEW_WIDTH), np.uint8)
    floor[top : top + height, left : left + width] = (plan[..., 3] > 90) * np.uint8(255)
    rows, columns = np.where(floor)

    def anywhere() -> tuple[float, float]:
        pick = int(rng.integers(len(rows)))
        return columns[pick] + rng.random(), rows[pick] + rng.random()

    def layer(draw, colour, strength: float, clip: bool = False) -> None:
        mask = np.zeros((VIEW_HEIGHT, VIEW_WIDTH), np.uint8)
        draw(mask)
        _shade(view, cv2.bitwise_and(mask, floor) if clip else mask, colour, strength)

    # Site letters, on the yellow areas and now and then elsewhere
    plan_tone = plan[..., :3]
    yellow = ((plan_tone[..., 2] - plan_tone[..., 0] > 18) & (plan[..., 3] > 90)).astype(np.uint8)
    count, _, boxes, middles = cv2.connectedComponentsWithStats(yellow)
    sites = [(middles[k][0] + left, middles[k][1] + top) for k in range(1, count) if boxes[k][4] > 150]
    letters = [(*spot, "ABC"[number % 3]) for number, spot in enumerate(sites)]
    letters += [(*anywhere(), "ABC"[int(rng.integers(3))]) for _ in range(rng.integers(0, 3))]

    # Players first, because their cones lie under everything
    size, players, used = rng.uniform(14.2, 16), [], (set(), set())
    number = int(rng.integers(crowd[0], crowd[1] + 1))
    watched = int(rng.integers(max(1, number)))
    centres = [(x + rng.uniform(-8, 8), y + rng.uniform(-8, 8)) for x, y, _ in letters]
    for index in range(number):
        team, face = index % 2, int(rng.integers(len(bank)))
        if face in used[team]:
            continue
        used[team].add(face)
        chance = rng.random()
        if players and chance < 0.45:
            other = players[int(rng.integers(len(players)))]
            turn, away = rng.uniform(0, 2 * np.pi), rng.uniform(3, 17)
            x, y = other[2] + away * np.cos(turn), other[3] + away * np.sin(turn)
        elif chance < 0.52 and centres:
            x, y = centres[int(rng.integers(len(centres)))]
        else:
            x, y = anywhere()
        if 14 < x < VIEW_WIDTH - 14 and 14 < y < VIEW_HEIGHT - 14:
            players.append([face, team, x, y, float(index == watched)])
    for face, team, x, y, _ in players:
        if rng.random() < 0.8:
            turn, half, far = rng.uniform(0, 2 * np.pi), rng.uniform(0.2, 0.95), rng.uniform(20, 170)
            arc = [(x + far * np.cos(turn + k * half), y + far * np.sin(turn + k * half)) for k in np.linspace(-1, 1, 7)]
            points = np.array([(x, y), *arc]).astype(np.int32)
            tone = (200, 230, 150) if team else (120, 100, 250)
            layer(lambda mask: cv2.fillPoly(mask, [points], 255, cv2.LINE_AA), tone, rng.uniform(0.35, 0.95), True)
    for x, y, letter in letters:
        _stamp(view, *_letter(rng, letter), x, y)

    # Abilities
    for _ in range(rng.integers(0, 9)):
        x, y = anywhere()
        kind, team = int(rng.integers(8)), RED if rng.random() < 0.5 else GREEN
        spot = int(x), int(y)
        if kind == 0:
            wide = int(rng.uniform(25, 130))
            layer(lambda mask: cv2.circle(mask, spot, wide, 255, -1, cv2.LINE_AA), team, rng.uniform(0.08, 0.3))
            layer(lambda mask: cv2.circle(mask, spot, wide, 255, 2, cv2.LINE_AA), team, rng.uniform(0.3, 0.8))
        elif kind == 1:
            end = anywhere() if rng.random() < 0.3 else (x + rng.uniform(-30, 30), y + rng.uniform(-12, 12))
            tone = team if rng.random() < 0.8 else tuple(rng.uniform(0, 255, 3))
            wide = int(rng.integers(2, 6))
            layer(lambda mask: cv2.line(mask, spot, (int(end[0]), int(end[1])), 255, wide, cv2.LINE_AA), tone, 0.85)
        elif kind == 2:
            wide, grey = int(rng.uniform(7, 14)), float(rng.uniform(35, 120))
            layer(lambda mask: cv2.circle(mask, spot, wide, 255, -1, cv2.LINE_AA), (grey, grey, grey), rng.uniform(0.4, 0.95))
        elif kind == 3:
            wide, turn = rng.uniform(3, 7), rng.uniform(0, 2 * np.pi)
            sides = int(rng.choice([3, 3, 4, 12]))
            points = np.array([(x + wide * np.cos(turn + 2 * np.pi * k / sides), y + wide * np.sin(turn + 2 * np.pi * k / sides)) for k in range(sides)]).astype(np.int32)
            layer(lambda mask: cv2.fillPoly(mask, [points], 255, cv2.LINE_AA), team, rng.uniform(0.6, 1))
        else:
            if players and rng.random() < 0.3:
                other = players[int(rng.integers(len(players)))]
                x, y = other[2] + rng.uniform(-16, 16), other[3] + rng.uniform(-16, 16)
            colour, alpha, strength = _glyph_disc(rng, kit)
            _stamp(view, colour, alpha * strength, x, y)
    for _ in range(rng.integers(0, 6)):
        x, y = anywhere()
        tone, arm = (60, 40, 215) if rng.random() < 0.5 else (225, 130, 40), rng.uniform(3.5, 5.5)
        cross = lambda mask: [cv2.line(mask, (int(x - arm), int(y - arm * s)), (int(x + arm), int(y + arm * s)), 255, 2, cv2.LINE_AA) for s in (1, -1)]
        layer(cross, tone, rng.uniform(0.6, 1))
    planted = rng.random() < 0.3
    if planted:
        x, y, _ = letters[int(rng.integers(len(letters)))] if letters else (*anywhere(), "")
        x, y = x + rng.uniform(-14, 14), y + rng.uniform(-14, 14)
        _stamp(view, *_spike(rng, True), x, y)

    for face, team, x, y, eye in players:
        colour, alpha = _icon(rng, bank[face], bool(team), size, bool(eye))
        _stamp(view, colour, alpha * rng.choice([1, 1, 1, 0.85]), x, y)
    carried = None
    if not planted and rng.random() < 0.9:
        x, y = players[int(rng.integers(len(players)))][2:4] if players and rng.random() < 0.8 else anywhere()
        carried = x + rng.uniform(-9, 3), y + rng.uniform(3, 10)
        _stamp(view, *_spike(rng, False), *carried)

    row, column = np.mgrid[-7:8, -7:8]
    disc = np.hypot(row, column) <= 7.3
    down, right = row[disc], column[disc]
    for index, player in enumerate(players):
        x, y = player[2] + right, player[3] + down
        hidden = np.zeros(len(x), bool)
        for other in players[index + 1 :]:
            hidden |= np.hypot(x - other[2], y - other[3]) < 8.8
        if carried:
            hidden |= np.hypot(x - carried[0], y - carried[1]) < 6
        player[4] = 1 - hidden.mean()
    return _broadcast(rng, view), players


def _broadcast(rng, view: np.ndarray) -> np.ndarray:
    """What an encoder does to it: weaker colour, 720p, blur, sharpening, noise and block compression."""
    view = np.clip(view, 0, 255)
    if rng.random() < 0.05:
        view = view * (fade := rng.uniform(0.55, 0.9)) + _background(rng) * (1 - fade)
    grey = view.mean(2, keepdims=True)
    view = grey + (view - grey) * rng.uniform(0.65, 1.05)
    small = rng.random() < 0.45
    if small:
        view = cv2.resize(view, (313, 327), interpolation=cv2.INTER_AREA)
    elif rng.random() < 0.6:
        view = cv2.GaussianBlur(view, (0, 0), rng.uniform(0.3, 0.9))
    if rng.random() < 0.4:
        view = view + (view - cv2.GaussianBlur(view, (0, 0), 1)) * rng.uniform(0.3, 1.2)
    view = np.clip(view + rng.normal(0, rng.uniform(0, 5), view.shape), 0, 255).astype(np.uint8)
    for _ in range(rng.integers(1, 3)):
        packed = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(22, 80))])[1]
        view = cv2.imdecode(packed, cv2.IMREAD_COLOR)
    return cv2.resize(view, (VIEW_WIDTH, VIEW_HEIGHT), interpolation=cv2.INTER_CUBIC) if small else view
