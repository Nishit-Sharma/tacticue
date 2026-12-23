"""Read round number, clock, score, team tags and side colors from a known broadcast scoreboard."""

from __future__ import annotations

import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable

from ..scoreboard_maps import OVERTIME_LABEL
from ..scoreboard_rounds import SAMPLE_MS, edge_timestamps
from .contract import ContractError, Frame
from .decode import DecodePlan, visit_selective
from .hud import HUDSignal
from .killfeed import OCRBox, _apple_vision_ocr, _UnreadableOCR, prove_text_recognition
from .layouts import Crop, LayoutProfile, crop_region


SCOREBOARD_READER_VERSION = "scoreboard@1.6"
TEXT_FAILED = "scoreboard_text_recognition_failed"
_SCORES = ("scoreboard_left_score", "scoreboard_right_score")
_TEAMS = ("scoreboard_left_team", "scoreboard_right_team")
SCOREBOARD_REGIONS = (*_TEAMS, *_SCORES, "scoreboard_round", "scoreboard_clock")
_ROUND = re.compile(r"\bROUND\b(?: (\d{1,2})\b)?")
_CLOCK = re.compile(r"^(\d):([0-5]\d)$")
_SCORE = re.compile(r"^SCORE\s*(\d{1,2})(?:\s*TO\s*|\s+)(\d{1,2})$")
# The three rows of the sheet given to text recognition, as (top, bottom) shares of its height.
_SHEET = (300, 640)
_TEAM_ROW, _ROUND_ROW, _SCORE_ROW = (0, 100), (100, 200), (200, 300)
# Share of red minus green in a score cell. Both package colors measure above 0.15 either way.
_MIN_COLOR = 0.08
# The digits are white, so all three channels are bright there. The side color never is.
_WHITE = 110
# Without a record or seed under it, a team name is printed lower, by this share of the picture's height.
_LOWER_NAME = 0.009
# A name is that low when its letters are cut by the cell's lower edge.
_CUT_LETTER = 0.8

# A Chinese label says 回合 and the number, in overtime too. Its dense first letter is often read as another one, and a 1
# beside another digit as an L or I. A number with anything after it is not certain, so it is left out.
_CHINESE_ROUND = re.compile(r"合 ?(?:([0-9LI]?[0-9]|[0-9][LI])$)?")
_OTHER_WORD = re.compile("[\u4e00-\u9fff]{2}|[A-Z]{3}")

# Text recognition sometimes answers with a Cyrillic letter of the same shape.
_LOOKALIKES = str.maketrans("\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0423\u0425", "ABEKMHOPCTYX")

OCRFunction = Callable[..., "tuple[OCRBox, ...] | None"]


class ScoreboardUnavailable(RuntimeError):
    """This computer has no text recognition that can read a scoreboard."""


def supports_scoreboard(layout: LayoutProfile) -> bool:
    names = {region.name for region in layout.regions}
    return bool(layout.side_colors) and names.issuperset(SCOREBOARD_REGIONS)


class ScoreboardReader:
    def __init__(self, layout: LayoutProfile, *, ocr: OCRFunction | None = None):
        if not supports_scoreboard(layout):
            raise ContractError(f"layout {layout.layout_id} has no scoreboard regions")
        self.layout = layout
        self._lower_names = replace(layout, regions=tuple(
            replace(row, roi=replace(row.roi, y=row.roi.y + _LOWER_NAME)) if row.name in _TEAMS else row
            for row in layout.regions
        ))
        self._ocr = ocr or (lambda pixels, *language: _apple_vision_ocr(pixels, (), *language))
        # The moments at which a second look at the score failed. The reading itself does not say so.
        self.scores_failed: set[int] = set()
        self._score_failed = False

    def read(self, frame: Frame) -> HUDSignal:
        """Read one frame. A board without its round label, as in a replay, is no scoreboard.

        When the label cannot be read but both scores stand on their side colors, the frame is unread.
        In overtime the label holds no number. The frame then has none either, and is marked OVERTIME_LABEL.
        """

        import cv2

        self._score_failed, cells = False, {}
        for name in SCOREBOARD_REGIONS:
            cells[name] = _bgr(crop_region(frame, self.layout, name))
        gray = {name: cv2.cvtColor(value.copy(), cv2.COLOR_BGR2GRAY) for name, value in cells.items()}
        for name in _TEAMS:
            if _is_cut_below(gray[name]):
                gray[name] = cv2.cvtColor(_bgr(crop_region(frame, self._lower_names, name)).copy(), cv2.COLOR_BGR2GRAY)
        sheet = _sheet(gray)
        try:
            boxes = self._text(sheet)
        except _UnreadableOCR:
            return HUDSignal(frame.timestamp_ms, conflicts=(TEXT_FAILED,))
        teams, label, scores = (_row(boxes, row) for row in (_TEAM_ROW, _ROUND_ROW, _SCORE_ROW))
        colors = _color(cells[_SCORES[0]]), _color(cells[_SCORES[1]])
        sides = None not in colors and colors[0] != colors[1]
        text = " ".join(box.text for box in label)
        chinese = self.layout.label_language == "zh-Hans"
        if chinese:
            # Only this one cell is read in Chinese, because the names and the score are read worse that way.
            try:
                text = _in_english(self._text(_label_picture(gray["scoreboard_round"]), "zh-Hans")) if sides else ""
            except _UnreadableOCR:
                return HUDSignal(frame.timestamp_ms, conflicts=(TEXT_FAILED,))
        text = _label(text, 2 if sides else 0)
        shown, overtime = _ROUND.search(text), _is_overtime(text)
        unread = shown is None and not overtime
        if unread and (not sides or re.search(r"[A-Z]{3}", text)):
            return HUDSignal(frame.timestamp_ms, overlay_present=False)
        clock = next((match for box in label if (match := _CLOCK.match(_digits(box.text)))), None)
        score = _score(scores)
        if score is None:
            # Beside the other rows a lone digit is sometimes lost. The line alone keeps it.
            score = self._score_line(sheet[slice(*_SCORE_ROW)])
        number = int(shown[1] or 0) or None if shown else None
        if chinese and score and number and not score_fits(score, number):
            # The narrow 7 of 2025 is often read as a 1. In a smaller line of its own it rarely is.
            line = cv2.resize(sheet[slice(*_SCORE_ROW)], None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
            again = self._score_line(line)
            score = again if again and score_fits(again, number) else score
        if unread:
            return HUDSignal(frame.timestamp_ms, overlay_present=None if score else False)
        if self._score_failed:
            self.scores_failed.add(frame.timestamp_ms)
        middle = 0.5
        left = [box.text.translate(_LOOKALIKES) for box in teams if box.x + box.width / 2 < middle]
        right = [box.text.translate(_LOOKALIKES) for box in teams if box.x + box.width / 2 >= middle]
        return HUDSignal(
            frame.timestamp_ms,
            overlay_present=True,
            overlay_layout=self.layout.layout_id,
            left_score=score[0] if score else None,
            right_score=score[1] if score else None,
            timer_seconds=int(clock[1]) * 60 + int(clock[2]) if clock else None,
            left_team_name=" ".join(left) or None,
            right_team_name=" ".join(right) or None,
            left_team_color=colors[0],
            right_team_color=colors[1],
            round_number=number,
            confidence=0.85,
            evidence=("scoreboard_ocr", OVERTIME_LABEL) if overtime else ("scoreboard_ocr",),
        )

    def _score_line(self, line: Any) -> tuple[int, int] | None:
        try:
            return _score(sorted(self._text(line), key=lambda box: box.x))
        except _UnreadableOCR:
            self._score_failed = True
            return None

    def _text(self, pixels: Any, *language: str) -> tuple[OCRBox, ...]:
        boxes = self._ocr(pixels, *language)
        if boxes is None:
            raise ScoreboardUnavailable("this computer has no text recognition that can read a scoreboard")
        return boxes


def read_scoreboard(
    source: str | Path,
    *,
    source_sha256: str,
    layout: LayoutProfile,
    end_ms: int,
    ocr: OCRFunction | None = None,
) -> tuple[tuple[HUDSignal, ...], dict[str, object]]:
    """Read the whole recording once a second, then look closer where a round starts or ends."""

    if ocr is None:
        prove_text_recognition()
    reader = ScoreboardReader(layout, ocr=ocr)
    readings: dict[int, HUDSignal] = {}
    summary: dict[str, object] = {"planned_frames": 0, "decoded_frames": 0, "decode_ms": 0.0, "backends": []}
    started = time.perf_counter()

    def visit(timestamps: Iterable[int]) -> None:
        timestamps = tuple(timestamps)
        if not timestamps:
            return
        stats, _fps = visit_selective(
            source,
            DecodePlan.requested(timestamps_ms=timestamps),
            lambda frame: readings.__setitem__(frame.timestamp_ms, reader.read(frame)),
            source_id=source_sha256,
        )
        summary["planned_frames"] += len(timestamps)
        summary["decoded_frames"] += stats.frames_read
        summary["decode_ms"] += stats.decode_ms
        summary["backends"] = list(dict.fromkeys([*summary["backends"], stats.backend]))

    visit(range(0, end_ms, SAMPLE_MS))
    visit(row for row in edge_timestamps(tuple(readings[key] for key in sorted(readings))) if row < end_ms)
    summary["ocr_calls"] = len(readings)
    if reader.scores_failed:
        summary["scores_failed_ms"] = sorted(reader.scores_failed)
    summary["wall_ms"] = (time.perf_counter() - started) * 1_000
    return tuple(readings[key] for key in sorted(readings)), summary


def _sheet(cells: dict[str, Any]) -> Any:
    """Lay the cells out as three text lines. A lone digit is only read reliably inside a phrase."""

    import cv2
    import numpy as np

    sheet = np.zeros(_SHEET, dtype=np.uint8)

    def place(name: str, left: int, top: int, height: int) -> None:
        line = _text_line(cells[name], height)
        sheet[top : top + height, left : left + line.shape[1]] = line

    def write(text: str, left: int) -> None:
        cv2.putText(sheet, text, (left, 276), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 6, cv2.LINE_AA)

    place(_TEAMS[0], 20, 14, 72)
    place(_TEAMS[1], 340, 14, 72)
    place("scoreboard_round", 20, 120, 60)
    place("scoreboard_clock", 340, 110, 80)
    write("SCORE", 10)
    place(_SCORES[0], 240, 214, 72)
    write("TO", 330)
    place(_SCORES[1], 430, 214, 72)
    return cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR)


def _text_line(cell: Any, height: int) -> Any:
    """A cell in full contrast, so many lines high."""

    import cv2
    import numpy as np

    cell = cell.astype(np.float32)
    dark, bright = float(np.median(cell)), float(cell.max())
    cell = np.clip((cell - dark) / max(bright - dark, 1.0), 0.0, 1.0) * 255
    width = max(1, round(cell.shape[1] * height / cell.shape[0]))
    return cv2.resize(cell.astype(np.uint8), (width, height), interpolation=cv2.INTER_CUBIC)


def _label_picture(cell: Any) -> Any:
    """The round cell alone on black, as Chinese is read best."""

    import cv2

    return cv2.cvtColor(cv2.copyMakeBorder(_text_line(cell, 40), 20, 20, 40, 40, cv2.BORDER_CONSTANT), cv2.COLOR_GRAY2BGR)


def _in_english(boxes: Iterable[OCRBox]) -> str:
    """What an English label says where this Chinese one stands. English words there are no Chinese label."""

    text = " ".join(box.text for box in sorted(boxes, key=lambda box: box.x)).upper()
    if shown := _CHINESE_ROUND.search(text):
        return f"ROUND {re.sub('[LI]', '1', shown[1] or '')}"
    return "OTHER" if _OTHER_WORD.search(text) else ""


def _row(boxes: Iterable[OCRBox], row: tuple[int, int]) -> list[OCRBox]:
    top, bottom = (value / _SHEET[0] for value in row)
    return sorted(
        (box for box in boxes if top <= box.y + box.height / 2 < bottom), key=lambda box: box.x
    )


def _label(text: str, wrong: int) -> str:
    """The round label, with ROUND corrected when up to `wrong` letters are misread, as in ROUNO, ADUND or ROUNDO.

    Small pictures often need that. It is only safe over two scores on their side colors.
    """

    text = _digits(re.sub(r"(?<=\d)\.(?=\d)", "", text))
    return " ".join(
        "ROUND" if _is_like(word, "ROUND", 5 - wrong) or wrong and word == "ROUNDO" else word for word in text.split()
    )


def _is_overtime(text: str) -> bool:
    """Whether a word is OVERTIME, with up to three letters misread. HALFTIME shares only four."""

    return any(_is_like(word, "OVERTIME", 5) for word in text.split())


def _is_like(word: str, wanted: str, same: int) -> bool:
    return len(word) == len(wanted) and sum(a == b for a, b in zip(word, wanted)) >= same


def _score(boxes: Iterable[OCRBox]) -> tuple[int, int] | None:
    shown = _SCORE.match(_digits(" ".join(box.text for box in boxes)))
    return (int(shown[1]), int(shown[2])) if shown else None


def score_fits(score: tuple[int, int], number: int) -> bool:
    """Whether this score can show in this Round. Just after it, the new score is beside the old number."""

    return number - sum(score) in {0, 1}


def _digits(text: str) -> str:
    """Drop stray marks, and read a lone letter O as the zero it stands for on a scoreboard."""

    text = re.sub(r"[^A-Z0-9: ]", " ", text.upper().translate(_LOOKALIKES).replace("\u0417", "3"))
    return " ".join(re.sub(r"(?<![A-Z])O(?![A-Z])", "0", text).split())


def _bgr(crop: Crop) -> Any:
    return crop.pixels[:, :, ::-1] if crop.pixel_format == "rgb24" else crop.pixels


def _is_cut_below(cell: Any) -> bool:
    import numpy as np

    dark, bright = (float(value) for value in (np.median(cell), cell.max()))
    return float(cell[-1].max()) - dark > _CUT_LETTER * (bright - dark) > 0


def _color(cell: Any) -> str | None:
    behind = cell[cell.min(axis=2) < _WHITE]
    if not len(behind):
        return None
    _blue, green, red = (float(value) for value in behind.mean(axis=0))
    balance = (red - green) / max(red + green, 1.0)
    if abs(balance) < _MIN_COLOR:
        return None
    return "red" if balance > 0 else "green"
