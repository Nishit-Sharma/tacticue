"""Player cards, tested on drawn cards with made-up icons: no Riot picture or video is needed."""
from __future__ import annotations

import unittest
from dataclasses import replace
from unittest import mock

import cv2
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from wayfinder.extraction import player_cards
from wayfinder.extraction.contract import Frame
from wayfinder.extraction.killfeed import OCRBox, RosterPlayer, TextRecognitionUnavailable, _UnreadableOCR
from wayfinder.extraction.player_cards import (
    FEW_PICTURES, LEFT, NO_PLACES, NOT_LISTED, NOT_READ, NOT_SEEN, NOT_SHOWN, OTHER_AGENT, OTHER_SIDE, RIGHT, SLOTS,
    STYLES, TEXT_FAILED, TWO_AGENTS, ULTIMATE, Card, CardReader, CardTrack, Icons, decide_players, read_cards,
)

AGENTS = ("ash", "birch", "cedar", "elm", "fir", "gum", "chamber", "astra")
TEAL, PINK = (170, 240, 20), (90, 60, 250)
GROUND = 60


def _shape(seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(size=(9, 9)).astype(np.float32)
    cloud = cv2.GaussianBlur(cv2.resize(noise, (128, 128), interpolation=cv2.INTER_CUBIC), (0, 0), 5)
    return np.uint8(cloud > np.median(cloud)) * 255


SHAPES = {agent: {slot: _shape(10 * number + place) for place, slot in enumerate((ULTIMATE, *SLOTS))}
          for number, agent in enumerate(AGENTS)}
ICONS = Icons(SHAPES)


def _paste(picture: np.ndarray, shape: np.ndarray, x: float, y: float, size: int) -> None:
    left, top = round(x - size / 2), round(y - size / 2)
    share = cv2.resize(shape, (size, size), interpolation=cv2.INTER_AREA)[..., None] / 255
    cell = picture[top : top + size, left : left + size]
    cell[:] = np.uint8(cell * (1 - share) + 235 * share)


def draw(layout: str, cards, *, look: int = 0, height: int = 1080, style=None, name: str = "PLAYER",
         letters: float = 0.7) -> np.ndarray:
    """A picture with these cards: (side, place, agent, alive, charges, ready, health)."""

    style = style or STYLES[layout][look]
    picture = np.full((1080, 1920, 3), GROUND, np.uint8)
    for side, place, agent, alive, charges, ready, health in cards:
        down = place * style.pitch

        def across(x: float) -> float:
            return x if side == LEFT else 1920 - x

        x, y = across(style.ultimate[0]), style.ultimate[1] + down
        center = round(x - 0.5), round(y - 0.5)
        cv2.circle(picture, center, style.ring, (25, 25, 25), -1)
        _paste(picture, SHAPES[agent][ULTIMATE], x, y, 20)
        for part in range(1 if ready else 6):
            turn = (0, 360) if ready else (part * 60 + 10, part * 60 + 50)
            color = (250, 250, 250) if ready or part < 4 else (70, 70, 70)
            cv2.ellipse(picture, center, (style.ring, style.ring), 0, *turn, color, 3)
        left, top, wide, tall = style.name
        cv2.putText(picture, name, (left if side == LEFT else 1920 - left - wide, top + down + tall - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, letters, (240, 240, 240), max(1, int(3 * letters)))
        if not alive:
            continue
        start, end, line = style.bar
        until = start + round((end - start) * health / 100)
        left, right = sorted((round(across(start)), round(across(until))))
        picture[line + down - 2 : line + down + 2, left:right] = TEAL if side == LEFT else PINK
        spots = sorted(across(x) for x in style.abilities)
        for number, (slot, spot) in enumerate(zip(SLOTS, spots)):
            _paste(picture, SHAPES[agent][slot], spot, style.icons_y + down, 17)
            count = charges[number]
            small = (agent, number) == ("chamber", 1) and count > 2
            (wide, tall), apart = (style.small, style.small_apart) if small else (style.mark, style.apart)
            rows = [min(count, 4), count - 4] if count > 4 else [count]
            for row, marks in enumerate(rows):
                for mark in range(marks):
                    mx = spot + (mark - (marks - 1) / 2) * apart
                    my = style.marks_y + down + (row - (len(rows) - 1) / 2) * (tall + 2)
                    corner = round(mx - wide / 2), round(my - tall / 2)
                    if style.round_marks:
                        cv2.circle(picture, (corner[0] + wide // 2, corner[1] + tall // 2), wide // 2, (250,) * 3, -1)
                    else:
                        cv2.rectangle(picture, corner, (corner[0] + wide - 1, corner[1] + tall - 1), (250,) * 3, -1)
    return picture if height == 1080 else cv2.resize(picture, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)


TEAMS = [
    (LEFT, 0, "ash", True, (0, 1, 2), False, 100),
    (LEFT, 1, "birch", True, (1, 0, 1), True, 40),
    (LEFT, 2, "cedar", False, None, False, 0),
    (LEFT, 3, "chamber", True, (1, 8, 0), False, 100),
    (LEFT, 4, "elm", False, None, True, 0),
    (RIGHT, 0, "chamber", True, (0, 5, 1), True, 100),
    (RIGHT, 1, "gum", True, (2, 2, 0), False, 75),
    (RIGHT, 2, "fir", False, None, True, 0),
    (RIGHT, 3, "ash", True, (3, 0, 1), False, 10),
    (RIGHT, 4, "birch", True, (0, 0, 0), False, 100),
]
LIVING = [(side, place, "ash", True, (1, 2, 3), False, 100) for side in (LEFT, RIGHT) for place in range(5)]


def names_of(texts):
    """Text recognition that finds these texts, by side and place, on the sheet of names."""

    def ocr(_pixels):
        return tuple(OCRBox(text, 1.0, 0.05 if side == LEFT else 0.55, place / 5 + 0.05, 0.3, 0.1)
                     for (side, place), text in texts.items())

    return ocr


class Cards(unittest.TestCase):
    def test_every_card_in_every_layout_and_size(self) -> None:
        for layout, look in ((layout, look) for layout, styles in STYLES.items() for look in range(len(styles))):
            for height in (1080, 720):
                cards = CardReader(layout, ICONS).read(draw(layout, TEAMS, look=look, height=height))
                for card, (side, place, agent, alive, charges, ready, health) in zip(cards, TEAMS, strict=True):
                    with self.subTest(layout=layout, look=look, height=height, side=side, place=place):
                        self.assertEqual((card.side, card.place, card.agent, card.alive, card.ultimate_ready),
                                         (side, place, agent, alive, ready))
                        self.assertEqual(card.charges, charges or (None, None, None))
                        self.assertEqual(card.health is not None, alive)
                        self.assertLessEqual(abs((card.health or 0) - health), 2)

    def test_the_marks_decide_between_two_looks_with_icons_in_the_same_places(self) -> None:
        layout = "vct-scoreboard-2025-league"
        first, second = STYLES[layout]
        style = replace(second, ultimate=first.ultimate, abilities=first.abilities, icons_y=first.icons_y)
        cards = CardReader(layout, ICONS).read(draw(layout, TEAMS[:1], style=style))
        self.assertEqual(cards[0].charges, (0, 1, 2))

    def test_a_bright_picture_behind_the_marks_makes_charges_unknown_and_never_none(self) -> None:
        layout = "vct-scoreboard-2025-champions"
        picture = draw(layout, TEAMS)
        style, = STYLES[layout]
        picture[round(style.marks_y) - 10 : round(style.marks_y) + 11, 70:200] = 235
        self.assertEqual(CardReader(layout, ICONS).read(picture)[0].charges, (None, None, None))

    def test_a_card_that_fades_says_nothing_about_life(self) -> None:
        layout = "vct-scoreboard-2025-champions"
        picture = draw(layout, TEAMS)
        style, = STYLES[layout]
        picture[style.bar[2] - 3 : style.bar[2] + 3, 60:340] = GROUND
        card = CardReader(layout, ICONS).read(picture)[0]
        self.assertEqual((card.agent, card.alive, card.charges), ("ash", None, (None, None, None)))

    def test_a_covered_card_is_not_dead(self) -> None:
        for layout, (style, *_) in STYLES.items():
            picture = draw(layout, LIVING)
            edge = round(style.ultimate[0]) + style.ring + 3
            picture[:, edge : 1920 - edge] = 30
            for card in CardReader(layout, ICONS).read(picture):
                with self.subTest(layout, side=card.side, place=card.place):
                    self.assertEqual((card.alive, card.ultimate_ready), (None, None))

    def test_a_cover_with_a_texture_is_no_name(self) -> None:
        texture = np.random.default_rng(1).normal(110, 30, (1080, 1920, 1))
        texture = np.uint8(np.clip(texture, 0, 255)).repeat(3, 2)
        for layout, (style, *_) in STYLES.items():
            picture = draw(layout, LIVING)
            edge = round(style.ultimate[0]) + style.ring + 3
            picture[:, edge : 1920 - edge] = texture[:, edge : 1920 - edge]
            for card in CardReader(layout, ICONS).read(picture):
                with self.subTest(layout, side=card.side, place=card.place):
                    self.assertIsNone(card.alive)

    def test_a_dead_player_with_a_very_short_name_is_dead(self) -> None:
        dead = [(side, place, "ash", False, None, False, 0) for side in (LEFT, RIGHT) for place in range(5)]
        for layout in STYLES:
            for card in CardReader(layout, ICONS).read(draw(layout, dead, name="Rb", letters=0.45)):
                with self.subTest(layout, side=card.side, place=card.place):
                    self.assertIs(card.alive, False)

    def test_a_faint_card_states_nothing(self) -> None:
        random = np.random.default_rng(1)
        ground = cv2.GaussianBlur(random.normal(size=(270, 480, 3)).astype(np.float32), (0, 0), 6)
        ground = cv2.resize(ground / ground.std() * 53 + 120, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        ground = np.uint8(np.clip(ground, 0, 255))
        for layout in STYLES:
            reader, picture = CardReader(layout, ICONS), draw(layout, LIVING)
            for share in (0.1, 0.2, 0.3):
                for card in reader.read(cv2.addWeighted(picture, share, ground, 1 - share, 0)):
                    with self.subTest(layout, share=share, side=card.side, place=card.place):
                        self.assertEqual((card.alive, card.health, card.charges, card.ultimate_ready),
                                         (None, None, (None, None, None), None))

    def test_marks_of_astra_are_no_charges(self) -> None:
        layout = "vct-scoreboard-2025-league"
        cards = CardReader(layout, ICONS).read(draw(layout, [(LEFT, 0, "astra", True, (1, 1, 1), False, 100)]))
        self.assertEqual((cards[0].agent, cards[0].charges), ("astra", (None, None, None)))
        self.assertFalse(any(card.shown for card in cards[1:]))

    def test_names_come_with_the_card_they_stand_on(self) -> None:
        layout = "vct-scoreboard-2026-china"
        texts = {(LEFT, 1): "KRÜ Klaus", (RIGHT, 4): "something"}
        cards = CardReader(layout, ICONS, ocr=names_of(texts)).read(draw(layout, TEAMS), names=True)
        self.assertEqual({(card.side, card.place): card.name for card in cards if card.name}, texts)


class Track(unittest.TestCase):
    layout = "vct-scoreboard-2025-champions"

    def test_what_is_not_read_says_why(self) -> None:
        def broken(_pixels):
            raise _UnreadableOCR("no text")

        track = CardTrack(self.layout, ICONS, ocr=broken)
        blank = draw(self.layout, ())
        track.read(blank, 1_000)
        track.read(blank, 2_000)
        track.read(draw(self.layout, TEAMS), 3_000)
        track.read(blank, 4_000)
        saved = track.saved()
        self.assertEqual([(row["since_ms"], row["until_ms"], row["why"]) for row in saved["not_read"]],
                         [(1_000, 2_000, NOT_SHOWN), (3_000, 3_000, TEXT_FAILED), (4_000, 4_000, NOT_SHOWN)])
        # The cards count without their names.
        self.assertEqual([(row["at_ms"], len(row["cards"])) for row in saved["readings"]], [(3_000, 10)])

    def test_no_answer_from_text_recognition_is_not_a_picture_without_names(self) -> None:
        track = CardTrack(self.layout, ICONS, ocr=lambda _pixels: None)
        track.read(draw(self.layout, TEAMS), 0)
        self.assertEqual([row["why"] for row in track.saved()["not_read"]], [TEXT_FAILED])

    def test_text_recognition_is_proved_before_the_video_is_opened(self) -> None:
        with (mock.patch.object(player_cards, "prove_text_recognition", side_effect=TextRecognitionUnavailable("no")),
              mock.patch.object(player_cards, "visit_selective") as opened,
              self.assertRaises(TextRecognitionUnavailable)):
            read_cards("video", [(0, 1_000)], source_sha256="0" * 64, layout_id=self.layout, icons=ICONS)
        opened.assert_not_called()

    def test_a_picture_of_another_shape_is_not_read(self) -> None:
        track, picture = CardTrack(self.layout, ICONS, ocr=lambda _pixels: ()), draw(self.layout, TEAMS)
        for second, (wide, tall) in enumerate(((1440, 1080), (1920, 1200), (854, 480), (1281, 719))):
            track.read(cv2.resize(picture, (wide, tall)), second * 1_000)
        self.assertEqual([(row["since_ms"], row["until_ms"], row["why"]) for row in track.saved()["not_read"]],
                         [(0, 1_000, NOT_READ)])

    def test_a_picture_that_is_almost_16_to_9_is_read(self) -> None:
        picture = draw(self.layout, TEAMS)
        for size, why in (((848, 480), []), ((854, 480), []), ((1920, 1088), [NOT_READ]), ((1440, 1080), [NOT_READ])):
            track = CardTrack(self.layout, ICONS, ocr=lambda _pixels: ())
            track.read(cv2.resize(picture, size, interpolation=cv2.INTER_AREA), 0)
            with self.subTest(size):
                self.assertEqual([row["why"] for row in track.saved()["not_read"]], why)

    def test_a_missing_picture_is_a_break_even_when_its_neighbours_are_a_bit_off(self) -> None:
        for later, rows in ((1_499, [(0, 1_499)]), (1_500, [(0, 0), (1_500, 1_500)]),
                            (1_983, [(0, 0), (1_983, 1_983)])):
            track, blank = CardTrack(self.layout, ICONS), draw(self.layout, ())
            track.read(blank, 0)
            track.read(blank, later)
            with self.subTest(later):
                self.assertEqual([(row["since_ms"], row["until_ms"]) for row in track.saved()["not_read"]], rows)

    def test_two_stretches_of_pictures_do_not_become_one(self) -> None:
        track, blank = CardTrack(self.layout, ICONS), draw(self.layout, ())
        for at_ms in (99_000, 100_000, 140_000, 141_000):
            track.read(blank, at_ms)
        self.assertEqual([(row["since_ms"], row["until_ms"], row["why"]) for row in track.saved()["not_read"]],
                         [(99_000, 100_000, NOT_SHOWN), (140_000, 141_000, NOT_SHOWN)])

    @settings(max_examples=150, deadline=None, derandomize=True)
    @given(
        layout=st.sampled_from([layout, layout, "other"]),
        live=st.lists(st.tuples(st.integers(0, 120), st.integers(-10, 80)), max_size=4),
        shown=st.sets(st.integers(0, 200), min_size=1, max_size=60), blank=st.sets(st.integers(0, 200)),
    )
    def test_every_asked_moment_is_in_a_reading_or_has_a_reason(self, layout, live, shown, blank) -> None:
        """Stretches that are empty, reversed or overlap, in a recording with missing pictures. In tenths of seconds."""

        live = [(start * 100, (start + wide) * 100) for start, wide in live]
        shown = sorted(at * 100 for at in shown)

        def visit(source, plan, visitor, source_id):
            for at_ms in sorted({min(shown, key=lambda at: abs(at - asked)) for asked in plan.timestamps_ms}):
                visitor(Frame(source_id, at_ms, 0, 16, 9, memoryview(bytes([at_ms // 100 in blank] * 16 * 9 * 3))))

        def read(_reader, picture, names=False):
            return (Card(LEFT, 0, shown=not picture.any()),)

        with (mock.patch.object(player_cards, "visit_selective", visit), mock.patch.object(CardReader, "read", read)):
            saved = read_cards("video", live, source_sha256="0" * 64, layout_id=layout, icons=ICONS, ocr=lambda _: ())
        asked = {at_ms for start, end in live for at_ms in range(start, end, 1_000)}
        readings = [row["at_ms"] for row in saved["readings"]]
        for at_ms in asked:
            near = any(abs(at_ms - other) <= 500 for other in readings)
            missing = any(row["since_ms"] <= at_ms <= row["until_ms"] for row in saved["not_read"])
            self.assertTrue(near or missing, at_ms)
        for other in readings:
            self.assertTrue(any(abs(at_ms - other) <= 500 for at_ms in asked), other)
        for row in saved["not_read"]:
            self.assertLessEqual({row["since_ms"], row["until_ms"]}, asked)
            for at_ms in range(row["since_ms"], row["until_ms"], 100):  # nothing between was left out of the question
                self.assertTrue(any(start <= at_ms < end for start, end in live), row)

    def test_names_are_asked_for_again_only_after_some_seconds(self) -> None:
        asked = []
        track = CardTrack(self.layout, ICONS, ocr=lambda pixels: asked.append(pixels) or ())
        picture = draw(self.layout, TEAMS[:1])
        for second in range(12):
            track.read(picture, second * 1_000)
        self.assertEqual(len(asked), 2)

    def test_the_colors_of_both_decoders(self) -> None:
        picture = draw(self.layout, TEAMS)
        for name, pixels in (("bgr24", picture), ("rgb24", picture[..., ::-1])):
            frame = Frame("0" * 64, 0, 0, 1920, 1080, memoryview(pixels.tobytes()), pixel_format=name)
            with self.subTest(name), mock.patch.object(
                player_cards, "visit_selective", lambda _source, _plan, visit, source_id, frame=frame: visit(frame)):
                saved = read_cards("video", [(0, 1_000)], source_sha256="0" * 64, layout_id=self.layout, icons=ICONS,
                                   ocr=lambda _pixels: ())
                self.assertEqual([card["alive"] for card in saved["readings"][0]["cards"]], [row[3] for row in TEAMS])

    def test_an_unknown_scoreboard_is_one_plain_answer(self) -> None:
        saved = read_cards("no-such-video", [(0, 5_000)], source_sha256="0" * 64, layout_id="other", icons=ICONS)
        self.assertEqual((saved["readings"], saved["doubts"]), ([], [{"what": NO_PLACES}]))
        self.assertEqual(saved["not_read"], [{"since_ms": 0, "until_ms": 4_000, "why": NOT_READ, "who": None}])


def _seen(*rows):
    """Readings from (side, name, agent, pictures)."""

    return [{"cards": [{"side": side, "name": name, "agent": agent}]}
            for side, name, agent, many in rows for _ in range(many)]


NAMES = ("flyuh", "Ilyuh", "jkuro", "jkura", "Boaster", "B0astor", "s0m", "sorn", "zekken", "zekk", "nataNk", "kaajak",
         "Erv", "TenZ", "Derke", "Derrek", "Klaus", "Mazino")
PLAYED = ("ash", "birch", "cedar", "elm", "fir", "gum", "kayo")
MISREAD = {"l": "I", "I": "l", "o": "0", "0": "o", "u": "v", "h": "n", "a": "e", "r": "t"}


@st.composite
def maps(choose):
    """Who plays what, a list with players missing, replaced or with another agent, and readings partly misread."""

    names = choose(st.lists(st.sampled_from(NAMES), min_size=12, max_size=12, unique=True))
    playing, absent = names[:10], names[10:]
    truth = {}
    for side, team in ((LEFT, playing[:5]), (RIGHT, playing[5:])):
        truth.update({name: (side, agent) for name, agent in zip(team, choose(st.permutations(PLAYED)))})
    listed, home = [], {}
    for name, (side, agent) in truth.items():
        kind = choose(st.sampled_from(["right"] * 7 + ["missing", "replaced", "other agent"]))
        if kind == "missing" or kind == "replaced" and not absent:
            continue
        name = absent.pop() if kind == "replaced" else name
        agent = choose(st.sampled_from(PLAYED)) if kind == "other agent" else agent
        home[name] = side
        listed.append(RosterPlayer(name, "target_team" if side == LEFT else "opponent", agent))
    rows = []
    for name, (side, agent) in truth.items():
        wrong = choose(st.lists(st.tuples(st.integers(0, 11), st.integers(0, 6), st.sampled_from(PLAYED)), max_size=2))
        for picture in range(choose(st.integers(0, 12))):
            text, shown = name, agent
            for at, letter, other in wrong:
                if at == picture:
                    letter %= len(text)
                    text = text[:letter] + MISREAD.get(text[letter], text[letter]) + text[letter + 1 :]
                    shown = other if len(wrong) == 2 else shown
            rows.append((side, text, shown, 1))
    return truth, home, listed, rows


class Players(unittest.TestCase):
    @settings(max_examples=150, deadline=None, derandomize=True)
    @given(maps())
    def test_sure_means_right_or_a_doubt_says_otherwise(self, made) -> None:
        truth, home, listed, rows = made
        players, doubts = decide_players(_seen(*rows), listed)
        doubted = {name for row in doubts for name in (row.get("player"), *row.get("players", ()))}
        for player in players if listed else ():
            if not player.sure:
                self.assertIn(player.name, doubted)  # no player is unknown without a word
            elif player.name in truth:
                self.assertTrue((player.side, player.agent) == truth[player.name] or player.name in doubted, player)
            else:  # Listed, but someone else plays.
                self.assertTrue(player.side == home[player.name] or player.name in doubted, player)

    def test_a_name_read_on_the_other_teams_side_is_somebody_else(self) -> None:
        listed = [RosterPlayer("Boaster", "target_team", "Ash"), RosterPlayer("kaajak", "target_team", "Fir"),
                  RosterPlayer("flyuh", "target_team", "KAY/O"), RosterPlayer("nataNk", "opponent", "Elm")]
        seen = _seen((LEFT, "Boaster", "ash", 9), (LEFT, "kaajak", "fir", 9), (RIGHT, "nataNk", "elm", 9),
                     (RIGHT, "Ilyuh", "kayo", 9))
        players, doubts = decide_players(seen, listed)
        self.assertEqual([row.sure for row in players], [True, True, False, True])
        self.assertEqual((players[2].agent, players[2].side), (None, None))
        self.assertEqual(doubts, ({"what": OTHER_SIDE, "player": "flyuh", "side": RIGHT, "seen": "kayo"},))
        # Without teams in the list nothing says which side is wrong.
        players, doubts = decide_players(seen, [replace(row, team_role="unknown") for row in listed])
        self.assertEqual(([row.sure for row in players], doubts), ([True] * 4, ()))

    def test_sides_that_are_split_evenly_leave_nobody_sure(self) -> None:
        listed = [RosterPlayer("Boaster", "target_team", "Ash"), RosterPlayer("flyuh", "target_team", "KAY/O")]
        players, doubts = decide_players(_seen((LEFT, "Boaster", "ash", 9), (RIGHT, "flyuh", "kayo", 9)), listed)
        self.assertEqual([(row.agent, row.side, row.sure) for row in players], [(None, None, False)] * 2)
        self.assertEqual([(row["what"], row["player"]) for row in doubts],
                         [(OTHER_SIDE, "Boaster"), (OTHER_SIDE, "flyuh")])

    def test_a_swap_seen_in_a_few_pictures_is_a_doubt(self) -> None:
        listed = [RosterPlayer("nataNk", "target_team", "Ash"), RosterPlayer("flyuh", "target_team", "KAY/O")]
        players, doubts = decide_players(_seen((LEFT, "nataNk", "kayo", 4), (LEFT, "flyuh", "ash", 1)), listed)
        self.assertFalse(any(row.sure for row in players))
        self.assertEqual(doubts, (
            {"what": FEW_PICTURES, "player": "nataNk", "listed": "Ash", "seen": [[LEFT, "kayo", 4]]},
            {"what": FEW_PICTURES, "player": "flyuh", "listed": "KAY/O", "seen": [[LEFT, "ash", 1]]}))

    def test_a_stranger_read_in_several_spellings_is_one(self) -> None:
        listed = [RosterPlayer("Boaster", "target_team", "Elm")]
        _, doubts = decide_players(
            _seen((LEFT, "Boaster", "elm", 9), (LEFT, "SpiritZ1", "ash", 4), (LEFT, "Sp1ritZ1", "ash", 3)), listed)
        self.assertEqual(doubts, (
            {"what": NOT_LISTED, "name": "SpiritZ1", "side": LEFT, "seen": "ash", "pictures": 7},))

    def test_a_few_misread_names_of_a_listed_player_are_no_stranger(self) -> None:
        listed = [RosterPlayer("Boaster", "target_team", "Ash")]
        misread = [(LEFT, text, "ash", 1) for text in ("Bo", "xx", "qqq", "vvv", "zz")]
        players, doubts = decide_players(_seen((LEFT, "Boaster", "ash", 200), *misread), listed)
        self.assertEqual((players[0].agent, players[0].sure, doubts), ("ash", True, ()))

    def test_a_stand_in_is_a_doubt(self) -> None:
        listed = [RosterPlayer("Boaster", "target_team", "Ash"), RosterPlayer("kaajak", "target_team", "Elm")]
        stranger = {"what": NOT_LISTED, "name": "SpiritZ1", "side": LEFT, "seen": "ash"}
        # For the whole map, with an agent nobody listed was seen with, and for a part of it.
        _, doubts = decide_players(_seen((LEFT, "SpiritZ1", "ash", 200), (LEFT, "kaajak", "elm", 200)), listed)
        self.assertEqual([row["what"] for row in doubts], [NOT_SEEN, NOT_LISTED])
        _, doubts = decide_players(_seen((LEFT, "SpiritZ1", "ash", 5), (LEFT, "kaajak", "elm", 200)), listed)
        self.assertIn({**stranger, "pictures": 5}, doubts)
        _, doubts = decide_players(_seen((LEFT, "Boaster", "ash", 170), (LEFT, "SpiritZ1", "ash", 30)), listed[:1])
        self.assertEqual(doubts, ({**stranger, "pictures": 30},))

    def test_without_a_list_a_few_unlike_readings_are_no_other_name(self) -> None:
        # Few by number, and few beside all the others.
        for right, wrong in ((9, 4), (200, 5)):
            players, doubts = decide_players(_seen((LEFT, "Boaster", "ash", right), (LEFT, "Bo", "ash", wrong)))
            with self.subTest(right=right, wrong=wrong):
                self.assertEqual([(row.name, row.agent, row.sure) for row in players], [("Boaster", "ash", True)])
                self.assertEqual(doubts, ())

    def test_without_a_list_two_unlike_names_with_one_agent_are_a_doubt(self) -> None:
        players, doubts = decide_players(_seen((LEFT, "Boaster", "ash", 9), (LEFT, "kaajak", "ash", 8)))
        self.assertEqual([(row.name, row.sure) for row in players], [("Boaster", False), ("kaajak", False)])
        self.assertEqual(doubts, ({"what": TWO_AGENTS, "players": ["Boaster", "kaajak"], "seen": "ash"},))
        players, doubts = decide_players(_seen((LEFT, "Boaster", "ash", 9), (LEFT, "BOASTER", "ash", 8)))
        self.assertEqual(([(row.name, row.sure) for row in players], doubts), ([("Boaster", True)], ()))

    def test_two_teammates_listed_with_each_others_agent(self) -> None:
        listed = [RosterPlayer("nataNk", "target_team", "Ash"), RosterPlayer("flyuh", "target_team", "KAY/O")]
        players, doubts = decide_players(_seen((LEFT, "nataNk", "kayo", 9), (LEFT, "Ilyuh", "ash", 9)), listed)
        self.assertEqual([(row.name, row.agent, row.side, row.sure) for row in players],
                         [("nataNk", "kayo", LEFT, True), ("flyuh", "ash", LEFT, True)])
        self.assertEqual([(row["what"], row["player"], row["listed"], row["seen"]) for row in doubts],
                         [(OTHER_AGENT, "nataNk", "Ash", "kayo"), (OTHER_AGENT, "flyuh", "KAY/O", "ash")])

    def test_a_list_that_is_right_has_no_doubt(self) -> None:
        listed = [RosterPlayer("nataNk", "target_team", "Ash"), RosterPlayer("flyuh", "target_team", "KAY/O")]
        players, doubts = decide_players(_seen((LEFT, "nataNk", "ash", 9), (LEFT, "flyuh", "kayo", 9)), listed)
        self.assertTrue(all(row.sure for row in players))
        self.assertEqual(doubts, ())

    def test_readings_that_disagree_leave_the_agent_unknown(self) -> None:
        players, doubts = decide_players(_seen((LEFT, "Boaster", "ash", 6), (LEFT, "Boaster", "elm", 3)))
        self.assertEqual((players[0].agent, players[0].sure, doubts[0]["what"]), (None, False, TWO_AGENTS))

    def test_two_teammates_never_share_an_agent(self) -> None:
        listed = [RosterPlayer("Boaster", "target_team"), RosterPlayer("kaajak", "target_team")]
        players, doubts = decide_players(_seen((LEFT, "Boaster", "ash", 9), (LEFT, "kaajak", "ash", 9)), listed)
        self.assertEqual([(row.agent, row.sure) for row in players], [(None, False), (None, False)])
        self.assertEqual(doubts, ({"what": TWO_AGENTS, "players": ["Boaster", "kaajak"], "seen": "ash"},))

    def test_without_a_list_misread_letters_make_no_new_player(self) -> None:
        players, doubts = decide_players(_seen(
            (LEFT, "jkuro", "ash", 20), (LEFT, "jkura", "ash", 6), (RIGHT, "Erv", "ash", 9), (RIGHT, "xx", "elm", 1)))
        self.assertEqual([(row.name, row.side, row.agent, row.pictures) for row in players],
                         [("jkuro", LEFT, "ash", 26), ("Erv", RIGHT, "ash", 9)])
        self.assertEqual(players[0].spellings, (("jkuro", 20), ("jkura", 6)))
        self.assertEqual(doubts, ())

    def test_a_listed_player_who_is_not_there_and_one_who_is_not_listed(self) -> None:
        listed = [RosterPlayer("Boaster", "target_team", "Elm")]
        players, doubts = decide_players(_seen((LEFT, "SpiritZ1", "ash", 9)), listed)
        self.assertEqual((players[0].agent, players[0].sure), (None, False))
        self.assertEqual([row["what"] for row in doubts], [NOT_SEEN, NOT_LISTED])


if __name__ == "__main__":
    unittest.main()
