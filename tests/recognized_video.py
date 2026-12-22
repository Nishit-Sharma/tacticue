"""A generated broadcast whose file is not listed anywhere, with a scoreboard the app must recognise by its picture.

The score digits, the side colors and the killfeed rows are really drawn at the places of one scoreboard type.
Only the macOS text recognition call and the match binding are replaced. Each frame carries its own time as
white blocks in the round cell, so the stub reads exactly what the frame shows.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from tests.killfeed_video import ROOT, players
from tests.scoreboard_video import App, board_at
from wayfinder.extraction import killfeed
from wayfinder.extraction.killfeed import OCRBox, _UnreadableOCR
from wayfinder.extraction.layout_recognition import SCOREBOARD_TYPES
from wayfinder.extraction.layouts import NormalizedROI
from wayfinder.extraction.scoreboard import _SHEET
from wayfinder.recorded_context import RecordedContext, default_recorded_context


SECONDS = 36
TYPES = {row["layout_id"]: row["regions"] for row in json.loads(SCOREBOARD_TYPES.read_text())["layouts"]}
LEAGUE, CHAMPIONS = TYPES
_BITS = 9
# The round cell shows the time as small blocks. The first ones are always there, as a label's letters are.
_MARKS = 4
_BLOCKS = _MARKS + _BITS
_ROW_HEIGHT, _ROW_STEP = 22, 30


def _box(region, size):
    x, y, width, height = region
    return round(x * size[0]), round(y * size[1]), round(width * size[0]), round(height * size[1])


def _digits(text: str, tall: int):
    """The number in white on black, exactly `tall` lines high."""

    drawn = np.zeros((120, 200), dtype=np.uint8)
    cv2.putText(drawn, text, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, 255, 9)
    x, y, width, height = cv2.boundingRect(drawn)
    return cv2.resize(drawn[y : y + height, x : x + width], (round(width * tall / height), tall), interpolation=cv2.INTER_AREA)


def draw(second: float, *, regions, rows=(), size=(1280, 720), shift=(0, 0), board=board_at):
    """Draw one picture. The scoreboard, but not the killfeed, is moved by `shift` pixels."""

    frame = np.full((size[1], size[0], 3), 40, dtype=np.uint8)
    shown = board(second)
    if shown is not None:
        _number, score, _clock = shown
        for side, color in enumerate(((40, 120, 40), (40, 40, 130))):
            x, y, width, height = _box(regions[("scoreboard_left_score", "scoreboard_right_score")[side]], size)
            x, y = x + shift[0], y + shift[1]
            frame[max(0, y - height // 2) : y + 2 * height, x : x + width] = color
            number = _digits(str(score[side]), round(height * 0.76))
            tall, wide = number.shape
            top, left = y + (height - tall) // 2, x + (width - wide) // 2
            cell = frame[max(0, top) : top + tall, left : left + wide]
            cell[:] = np.maximum(cell, number[-cell.shape[0] :, :, None])
    # The marks are always there, so the stub also knows a picture without a scoreboard. The blocks fill less than half
    # of the cell, because the reader takes the most common brightness of a cell for its background.
    x, y, width, height = _box(regions["scoreboard_round"], size)
    x, y = x + shift[0], y + shift[1]
    for block in range(_BLOCKS):
        if block < _MARKS or round(second * 10) >> (block - _MARKS) & 1:
            left, right = (round(x + width * share / _BLOCKS) for share in (block, block + 1))
            frame[max(0, y + round(height * 0.3)) : y + round(height * 0.7), left : right - 1] = 255
    x, y, width, height = _box(regions["killfeed"], size)
    for slot, (start, end) in enumerate(rows):
        if start <= second < end:
            top = y + 6 + slot * _ROW_STEP
            frame[top : top + _ROW_HEIGHT, x : x + width // 2] = (80, 80, 210)
            frame[top : top + _ROW_HEIGHT, x + width // 2 : x + width] = (160, 180, 100)
            frame[top + 2 : top + 12, x + 80 : x + 100] = 255
            cv2.putText(frame, f"ROW {slot}", (x + 280, top + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame


def write_video(path: Path, **drawing) -> None:
    size = drawing.get("size", (1280, 720))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, size)
    try:
        for index in range(SECONDS * 10):
            writer.write(draw(index / 10, **drawing))
    finally:
        writer.release()


class Reader:
    """Text recognition that knows the generated broadcast, and keeps count of what it was asked."""

    def __init__(self, rows=(), *, regions, size=(1280, 720), board=board_at, failed=()):
        _x, _y, width, height = NormalizedROI(*regions["scoreboard_round"]).to_pixels(*size)
        # The sheet shows the round cell 60 lines high, from its column 20 on.
        self.block = width * 60 / height / _BLOCKS
        self.pairs = tuple(zip(*players()))[: len(rows)]
        self.board, self.failed = board, failed
        self.feeds: list[tuple[int, int]] = []

    def __call__(self, pixels, roster):
        if pixels.shape[:2] == _SHEET:
            return self._scoreboard(pixels)
        if not roster:
            return (OCRBox(killfeed.TEXT_CHECK_WORD, 1.0, 0.1, 0.1, 0.8, 0.8),)
        self.feeds.append(pixels.shape[:2])
        width, height = _box(TYPES[LEAGUE]["killfeed"], (1280, 720))[2:]
        native = cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA)
        boxes = []
        for slot, (killer, victim) in enumerate(self.pairs):
            top = 6 + slot * _ROW_STEP
            if native[top + 4 : top + 10, 84:96].min() > 150:
                y, tall = top / height, _ROW_HEIGHT / height
                boxes += [OCRBox(killer, 0.99, 0.05, y, 0.30, tall), OCRBox(victim, 0.99, 0.70, y, 0.25, tall)]
        return tuple(boxes)

    def _scoreboard(self, sheet):
        line = sheet[144:156, 20:320, 0].mean(axis=0) > 128
        blocks = [bool(line[round(self.block * (index + 0.4))]) for index in range(_BLOCKS)]
        if not all(blocks[:_MARKS]):
            return ()
        second = sum(1 << index for index, white in enumerate(blocks[_MARKS:]) if white) / 10
        if any(start <= second < stop for start, stop in self.failed):
            raise _UnreadableOCR("request failed")
        shown = self.board(second)
        if shown is None:
            return ()
        number, score, clock = shown
        boxes = [
            OCRBox("MKOI", 0.9, 0.06, 0.13, 0.1, 0.1), OCRBox("FNC", 0.9, 0.57, 0.13, 0.1, 0.1),
            OCRBox(f"ROUND {number}", 0.9, 0.07, 0.46, 0.2, 0.1),
            OCRBox(f"SCORE {score[0]} TO {score[1]}", 0.9, 0.02, 0.81, 0.8, 0.1),
        ]
        if clock is not None:
            boxes.append(OCRBox(f"{clock // 60}:{clock % 60:02d}", 0.9, 0.56, 0.46, 0.1, 0.1))
        return tuple(boxes)


@contextmanager
def unlisted_app(*, rows=(), board=board_at, failed=(), **drawing):
    """The app over one recording that no layout file names."""

    binding = default_recorded_context(ROOT).source_binding(
        "9542b6e75ad52c81812a2a8d860b1b3ef9fbd61cec14e972b4b94c2b587134b6"
    )
    real = RecordedContext.source_binding
    with tempfile.TemporaryDirectory() as directory:
        built = App(Path(directory))
        write_video(built.source, rows=rows, board=board, **drawing)
        built.digest = hashlib.sha256(built.source.read_bytes()).hexdigest()
        built.reader = Reader(
            rows, regions=drawing["regions"], size=drawing.get("size", (1280, 720)), board=board, failed=failed
        )
        with (
            mock.patch.object(killfeed, "_apple_vision_ocr", lambda *args: built.reader(*args)),
            mock.patch("wayfinder.extraction.scoreboard._apple_vision_ocr", lambda *args: built.reader(*args)),
            mock.patch("wayfinder.extraction.automatic_broadcast._tesseract", return_value=""),
            mock.patch.object(
                RecordedContext, "source_binding",
                lambda self, sha, *args: binding if sha == built.digest else real(self, sha, *args),
            ),
        ):
            try:
                yield built
            finally:
                built.store.close()
