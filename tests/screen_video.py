"""The generated recording of scoreboard_video with player cards beside the picture and a plant in round 2.

The cards, icons, Spike and minimap are drawn, so no picture of the game is in it. Text recognition is replaced: the names
on the cards are the players of the match, and the line under the clock names who plants.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from backend import screen_readings
from tests import test_player_cards as cards
from tests.killfeed_video import players
from tests.scoreboard_video import KILL_ROWS, ROUNDS, SECONDS, board_at, made_once, recognize, write_video
from tests.test_spike import Picture, text
from wayfinder.extraction import player_cards, spike

LAYOUT, LIKE = "generated-720p", "vct-scoreboard-2025-league"
# Round 2 is live from 22 s to 30 s. The team on the left attacks and wins both the round and the plant.
PLANT_S = 26
SITES = {"A": (350.0, 420.0), "B": (110.0, 420.0)}
# The agents of the recorded match, by the place of their player's card.
AGENTS = {player_cards.LEFT: ("sova", "waylay", "omen", "kayo", "killjoy"),
          player_cards.RIGHT: ("sova", "chamber", "omen", "yoru", "vyse")}
SHAPES = {agent: {slot: cards._shape(100 + 10 * number + place) for place, slot in enumerate(("ultimate", *player_cards.SLOTS))}
          for number, agent in enumerate(dict.fromkeys((*AGENTS["left"], *AGENTS["right"])))}


def planted_board(second: float):
    """The scoreboard as board_at has it, without a clock from the plant on."""

    shown = board_at(second)
    return (*shown[:2], None) if shown and shown[0] == 2 and second >= PLANT_S else shown


def clock_at(second: float) -> str:
    """The clock over the picture: of the round, then the 7 seconds after its end. A planted Spike takes and keeps its place."""

    shown = planted_board(second)
    end = ROUNDS[0][3]
    if shown and shown[0] == 1 and second >= end:
        return f"0:{int(end + 6.9 - second):02d}"
    return f"{shown[2] // 60}:{shown[2] % 60:02d}" if shown and shown[2] is not None else ""


@made_once
def write_screen_video(path: Path, agents=(AGENTS["left"], AGENTS["right"]), shown=True) -> None:
    """With shown=False no card and no Spike is on screen."""

    plain = path.with_name(f"{path.name}.plain.mp4")
    write_video(plain, KILL_ROWS)
    reader = cv2.VideoCapture(str(plain))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1280, 720))
    with mock.patch.dict(cards.SHAPES, SHAPES):
        drawn = cards.draw(LIKE, [(side, place, agent, True, (1, 1, 1), False, 100) for side, row in
                                  zip(("left", "right"), agents) for place, agent in enumerate(row)], height=720)
    try:
        for index in range(SECONDS * 10):
            second, (read, frame) = index / 10, reader.read()
            assert read
            if shown and board_at(second):
                for side in (slice(0, 230), slice(1050, 1280)):
                    frame[355:, side] = drawn[355:, side]
                if PLANT_S - 4 <= second < PLANT_S:
                    frame[122:135, 556:724] = Picture(720).bar((second - PLANT_S + 4) / 4).frame().pixels[122:135, 556:724]
                if clock_at(second):
                    cv2.putText(frame, clock_at(second), (618, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                if second >= PLANT_S:
                    picture = Picture(720).spike().minimap(planted=(330, 390), letters=SITES).frame().pixels
                    frame[8:88, 600:690] = picture[8:88, 600:690]
                    frame[250:310, 40:300] = picture[250:310, 40:300]
            writer.write(frame)
    finally:
        reader.release()
        writer.release()
        plain.unlink()


@contextmanager
def readers_know_the_layout(names=None):
    """Let the real readers read the drawn recording, with the drawn icons and the names of the recorded match."""

    target, opponent = players()
    read, now = spike.SpikeReader.read, []

    def timed(reader, picture, time_ms):
        now[:] = [time_ms / 1_000]
        return read(reader, picture, time_ms)

    def lines(pixels, _roster, *_language):
        return text(clock_at(now[0]), f"KOI {opponent[0]} PLANTING")(pixels)

    names = names or {(side, place): name for side, row in (("left", opponent), ("right", target)) for place, name in enumerate(row)}
    with ExitStack() as stack:
        for places in (player_cards.STYLES, spike._BOARDS):
            stack.enter_context(mock.patch.dict(places, {LAYOUT: places[LIKE]}))
        for module, ocr in ((player_cards, lambda pixels, _roster: cards.names_of(names)(pixels)),
                            (spike, lines)):
            stack.enter_context(mock.patch.object(module, "_apple_vision_ocr", ocr))
        stack.enter_context(mock.patch.object(spike.SpikeReader, "read", timed))
        stack.enter_context(mock.patch.object(player_cards, "NAMES_EVERY_MS", 1_000))
        stack.enter_context(mock.patch.object(screen_readings, "prove_text_recognition", lambda: None))
        stack.enter_context(mock.patch.object(screen_readings, "_icons", lambda folder: player_cards.Icons(SHAPES)))
        yield


screen_text = recognize(KILL_ROWS, board=planted_board)
