"""A generated broadcast with a scoreboard and a killfeed, analyzed through the app without a companion.

Only the macOS text recognition call, the layout file and the match binding are replaced. Each frame
carries its own time as white blocks in the round cell, so the stub reads exactly what the frame shows.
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

from backend.workflow import LocalWorkflowService
from tests.generated import decoded_once, made_once
from tests.killfeed_video import _FEED_HEIGHT, _FEED_WIDTH, _FEED_X, _ROW_HEIGHT, ROOT, players, text_reader
from wayfinder.artifacts import ArtifactStore
from wayfinder.extraction import killfeed
from wayfinder.extraction.killfeed import OCRBox, _UnreadableOCR
from wayfinder.extraction.scoreboard import _SHEET
from wayfinder.extraction.vision import load_production_vision_adapters
from wayfinder.recorded_context import RecordedContext, default_recorded_context
from wayfinder.store import WayfinderStore


SECONDS = 36
# In a recording with several maps, each one starts so long after the one before.
MAP_STEP = 60
_BLOCK = 16
_BITS = 11
_CELLS = {
    "scoreboard_round": (40, 100, _BLOCK * (_BITS + 1), 40),
    "scoreboard_clock": (300, 100, 40, 20),
    "scoreboard_left_team": (400, 100, 40, 20),
    "scoreboard_right_team": (500, 100, 40, 20),
    "scoreboard_left_score": (400, 140, 40, 20),
    "scoreboard_right_score": (500, 140, 40, 20),
}
# Round 1 is live from 6 s to 14 s, round 2 from 22 s to 30 s. The feed is cut from 18.1 s to 20.5 s.
ROUNDS = ((1, 2, 6, 14, 18.1, (0, 0), (0, 1)), (2, 20.5, 22, 30, 34.1, (0, 1), (1, 1)))
KILL_ROWS = ((8, 12), (25, 29))
# Rows that cross the edges of a hidden scoreboard: (hidden spans, killfeed rows, rows that must be listed).
# Each set has rows that begin before, inside and at the end of the hidden part, and right after it.
EDGE_ROWS = {
    "cut in play": (((8.5, 11.5),), ((7.4, 12.3), (9.5, 14.4), (11.4, 15.9), (12.1, 15.9), (8.7, 11.2)), (0, 3)),
    "hidden start": (((4, 7.5),), ((2.5, 7.4), (6.5, 11.4), (7.3, 12.2), (8.1, 13.0)), (3,)),
    "hidden end": (((11.5, 18.2),), ((9.5, 14.4), (12.2, 17.1), (13.8, 18.0)), (0,)),
    "hidden end, seen again": (((11.5, 14.5),), ((10.5, 15.4), (12.2, 17.1), (13.8, 18.0)), (0,)),
    # The scoreboard always leaves 4.1 s after the end. Kills count for 7 s.
    "late kill": ((), ((9.5, 14.4), (17.2, 20.3), (19.0, 23.9)), (0, 1)),
}


def board_at(second: float):
    """Return (round, score, clock) of the live scoreboard, or None when it is not on screen."""

    for number, seen, live, end, gone, before, after in ROUNDS:
        if seen <= second < gone:
            clock = int(live - second) if second < live else int(100 - (second - live)) if second < end else None
            return number, after if second >= end else before, clock
    return None


def maps_board(*starts, other=lambda second: None):
    """The live scoreboard of a recording with several maps, by the winners of the two rounds that each one shows.

    A winner is 0 for the team on the left. other gives what the recording shows between the maps."""

    def board(second):
        place, within = divmod(second, MAP_STEP)
        shown = board_at(within) if place < len(starts) else None
        if shown is None:
            return other(second)
        number, score, clock = shown
        won = starts[int(place)][: sum(score)]
        return number, (won.count(0), won.count(1)), clock

    return board


def recognize(rows, *, failed=(), hidden=(), board=board_at):
    """Read the killfeed as usual, and the scoreboard sheet from the time drawn into it."""

    target, opponent = players()
    feed = text_reader(tuple(zip(target, opponent))[: len(rows)])

    def read(pixels, roster):
        if pixels.shape[:2] != _SHEET:
            return feed(pixels, roster)
        blocks = [pixels[128:142, 20 + index * 24 + 6 : 20 + index * 24 + 18].mean() > 128 for index in range(_BITS + 1)]
        if not blocks[0]:
            return ()
        second = sum(1 << index for index, white in enumerate(blocks[1:]) if white) / 10
        if any(start <= second < end for start, end in failed):
            raise _UnreadableOCR("request failed")
        shown = None if any(start <= second < end for start, end in hidden) else board(second)
        if shown is None:
            return ()
        number, score, clock = shown
        boxes = [
            OCRBox("MKOI", 0.9, 0.06, 0.13, 0.1, 0.1), OCRBox("FNC", 0.9, 0.57, 0.13, 0.1, 0.1),
            OCRBox(f"ROUND {number}" if number <= 24 else "OVERTIME", 0.9, 0.07, 0.46, 0.2, 0.1),
            OCRBox(f"SCORE {score[0]} TO {score[1]}", 0.9, 0.02, 0.81, 0.8, 0.1),
        ]
        if clock is not None:
            boxes.append(OCRBox(f"{clock // 60}:{clock % 60:02d}", 0.9, 0.56, 0.46, 0.1, 0.1))
        return tuple(boxes)

    return read


@made_once
def write_video(path: Path, rows=KILL_ROWS, maps=1) -> None:
    """Every map shows the same killfeed rows. In every second one, the teams start on the other sides."""

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1280, 720))
    try:
        for index in range(((maps - 1) * MAP_STEP + SECONDS) * 10):
            place, second = divmod(index / 10, MAP_STEP)
            frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
            x, y, _width, _height = _CELLS["scoreboard_round"]
            for bit in range(_BITS + 1):
                if bit == 0 or index >> (bit - 1) & 1:
                    frame[y : y + 20, x + bit * _BLOCK : x + (bit + 1) * _BLOCK] = 255
            for name, color in zip(("scoreboard_left_score", "scoreboard_right_score"),
                                   ((40, 40, 200), (60, 180, 60))[:: -1 if place % 2 else 1]):
                x, y, width, height = _CELLS[name]
                frame[y - 8 : y + height + 8, x - 8 : x + width + 8] = color
            feed = frame[:_FEED_HEIGHT, _FEED_X:]
            for slot, (start, end) in enumerate(rows):
                if start <= second < end:
                    top = 10 + slot * 40
                    feed[top : top + _ROW_HEIGHT, : _FEED_WIDTH // 2] = (80, 80, 210)
                    feed[top : top + _ROW_HEIGHT, _FEED_WIDTH // 2 :] = (160, 180, 100)
                    feed[top + 2 : top + 14, 86:104] = 255
                    cv2.putText(feed, f"ROW {slot}", (290, top + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()


def show_rows(built, rows, **read) -> None:
    """Replace the recording of `built` by one with these killfeed rows."""

    write_video(built.source, rows)
    built.digest = hashlib.sha256(built.source.read_bytes()).hexdigest()
    layout_file(built.layouts, built.digest)
    built.recognize = recognize(rows, **read)


def layout_file(path: Path, digest: str, *, cells=True) -> None:
    regions = {"killfeed": [_FEED_X / 1280, 0.0, _FEED_WIDTH / 1280, _FEED_HEIGHT / 720]}
    if cells:
        regions.update({
            name: [x / 1280, y / 720, width / 1280, height / 720] for name, (x, y, width, height) in _CELLS.items()
        })
    layouts = json.loads((ROOT / "data/vision/layouts.json").read_text())
    layouts["layouts"] = [{
        "layout_id": "generated-720p", "layout_version": "1.0", "package_id": "generated", "width": 1280, "height": 720,
        "source_sha256": [digest], "side_colors": {"attack": "red", "defense": "green"}, "regions": regions,
    }]
    path.write_text(json.dumps(layouts))


class App:
    """The workflow over one temporary store, with everything a test may change between two runs."""

    def __init__(self, root: Path):
        self.root, self.source, self.layouts = root, root / "map.mp4", root / "layouts.json"
        write_video(self.source)
        self.digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        layout_file(self.layouts, self.digest)
        self.store = WayfinderStore(root / "wayfinder.sqlite3")
        self.artifacts = ArtifactStore(root / "artifacts")
        self.recognize = recognize(KILL_ROWS)
        self.match_known = True
        self.window = LocalWorkflowService(self.store, self.artifacts).meta_windows()[0]["id"]

    def service(self) -> LocalWorkflowService:
        return LocalWorkflowService(
            self.store, self.artifacts, vision_adapters=load_production_vision_adapters(ROOT)
        )

    def run(self, source: Path | None = None, team: str = "Fnatic"):
        service = self.service()
        batch = service.submit_batch(
            sources=[str(source or self.source)], target_team=team, meta_window_id=self.window
        )
        service.run_batch(batch["id"])
        return service.batch(batch["id"])

    def analysis(self):
        batch = self.run()
        row = batch["sources"][0]
        assert row["result"], row["error"]
        return row["result"]["analysis"]

    def dossier(self):
        return self.service().dossier(target_team="Fnatic", meta_window_id=self.window)

    def counted(self):
        """The report without its list of recordings, which also says how the last run of each one ended."""

        return {name: value for name, value in self.dossier().items() if name != "recordings"}


@contextmanager
def app():
    binding = default_recorded_context(ROOT).source_binding(
        "9542b6e75ad52c81812a2a8d860b1b3ef9fbd61cec14e972b4b94c2b587134b6"
    )
    real = RecordedContext.source_binding
    with tempfile.TemporaryDirectory() as directory:
        built = App(Path(directory))
        with (
            decoded_once(),
            mock.patch.object(killfeed, "_apple_vision_ocr", lambda pixels, roster: built.recognize(pixels, roster)),
            mock.patch("wayfinder.extraction.scoreboard._apple_vision_ocr", lambda pixels, roster: built.recognize(pixels, roster)),
            mock.patch("wayfinder.extraction.vision._layout_path", return_value=built.layouts),
            mock.patch("backend.workflow._layout_path", return_value=built.layouts),
            mock.patch("wayfinder.extraction.automatic_broadcast._tesseract", return_value=""),
            mock.patch.object(
                RecordedContext, "source_binding",
                lambda self, sha, *args: binding if sha == built.digest and built.match_known else real(self, sha, *args),
            ),
        ):
            try:
                yield built
            finally:
                built.store.close()
