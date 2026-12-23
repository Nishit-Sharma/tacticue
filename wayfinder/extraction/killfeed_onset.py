"""Second look that finds when a killfeed row first appeared.

The first pass samples a whole map sparsely, and a row can be on screen for a while before
its names are readable. The look-back matches the picture of the row as it was first read
against denser earlier frames, so it needs no further text recognition.

Two rows can name the same victim, such as a knockdown and the death after it. A new row always
enters below the older ones and only ever moves up, so going back in time it may only be found at
its height or lower. Where that cannot tell two rows apart, their whole pictures are compared.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping

from .contract import Frame
from .killfeed import KILLFEED_ROW_LIFE_MS, KillfeedRow, RowSighting, kill_detection_id, killfeed_pixels
from .layouts import LayoutProfile
from .observations import DetectedFact


LOOK_STEP_MS = 100
# A row stays on screen for about five seconds, so it cannot have been missed for longer.
LOOK_BACK_MS = 5_000
# Most rows are found within one sampling step; only unfinished looks go further back.
LOOK_STAGE_MS = 1_200
# A row that vanishes sooner than this after it appeared was only hidden.
MIN_ROW_MS = 4_700
# Compression, a flash or a scene cut can spoil the match for a frame or two.
MAX_DIP_MS = 250
# On one reviewed full map a fully shown row scores 0.79 or more. Other rows score 0.61 or less there
# and 0.37 or less on a second broadcast.
MIN_MATCH = 0.70
# A soft picture or a bright wall can hold a shown row under MIN_MATCH: 11 % of the frames on a 720p copy
# of that map. Only a score under this one proves that the row is not there; in between, a frame says
# nothing. Frames from before a row appeared score 0.33 or less on four broadcasts, and all but one of
# 3,677 frames that show their row on the 720p copy score 0.46 or more.
MAX_ABSENT = 0.40
# The score of a frame that clearly shows the older row with the same names, but not the row itself.
ABSENT = -1.0
# The victim side is always covered by the row itself, however short the row is.
_VICTIM_SIDE = 0.62
_SHIFT_PX = 3
# How far a row's height may wander between frames without it being another row.
_HEIGHT_SLACK = 0.3
_DETAIL_PX = 3.0


@dataclass
class _Template:
    """The parts of a row's picture that are looked for in other frames."""

    victim: Any
    whole: Any
    trim: int
    height: int

    @classmethod
    def of(cls, row: KillfeedRow) -> _Template:
        detail = _detail(row.image)
        height, width = detail.shape[:2]
        trim = max(1, round(height * 0.1))
        inner = detail[trim : height - trim, : width - _SHIFT_PX]
        return cls(inner[:, int(width * _VICTIM_SIDE) :], inner[:, _SHIFT_PX:], trim, height)


@dataclass(frozen=True)
class _Place:
    """Where a frame shows the victim side of a row, and whether the whole row fits too."""

    top: int
    score: float
    same_row: bool = True
    # Whether it is the knockdown that the row may be without its ring.
    knockdown: bool = False


@dataclass
class _Look:
    sighting: RowSighting
    template: _Template
    top: int
    matched_ms: int
    searched_ms: int
    # Pictures of other rows with this victim that were on screen around the same time.
    others: tuple[_Template, ...] = ()
    # The one of them that is the knockdown this row may be without its ring.
    knockdown: _Template | None = None
    # An older row with the same names showed above this one.
    second: bool = False
    # Every frame from here back to the last one compared clearly lacks the row. None if that one may show it.
    absent_ms: int | None = None
    done: bool = False
    # The look ended where the live footage begins, not at a frame without the row.
    at_edge: bool = False


class KillfeedLookBack:
    """Trace each newly read row back to the first frame that shows it."""

    def __init__(
        self,
        sightings: Mapping[str, RowSighting],
        *,
        live: Callable[[int], bool],
        rows_seen: Iterable[RowSighting] = (),
    ) -> None:
        self._live = live
        self._moved: dict[str, str] = {}
        rows_seen = tuple(rows_seen)
        self._looks = {}
        for detection_id, seen in sightings.items():
            if seen.row.image is None:
                continue
            others = {
                id(other): _Template.of(other.row)
                for other in rows_seen
                if other.row.key != seen.row.key
                and other.row.victim == seen.row.victim
                and other.last_ms >= seen.read_ms - 2 * LOOK_BACK_MS
                and other.read_ms <= seen.read_ms + LOOK_BACK_MS
            }
            self._looks[detection_id] = _Look(
                seen, _Template.of(seen.row), seen.row.top, seen.read_ms, seen.read_ms, tuple(others.values()),
                others.get(id(seen.follows)) if seen.unclear else None,
            )

    def run(
        self,
        visit: Callable[[tuple[int, ...], Callable[[Frame], None]], object],
        layout: Callable[[Frame], LayoutProfile | None],
    ) -> None:
        """Visit earlier frames in stages until every row has a first frame."""

        while plan := self._plan():
            places: dict[str, dict[int, list[_Place]]] = {detection_id: {} for detection_id in plan}

            def find(frame: Frame) -> None:
                profile = layout(frame)
                waiting = [
                    detection_id
                    for detection_id, times in plan.items()
                    if abs(frame.timestamp_ms - (times[0] + times[-1]) / 2)
                    <= (times[-1] - times[0] + LOOK_STEP_MS) / 2
                ]
                if profile is None or not waiting:
                    return
                pixels = _detail(killfeed_picture(frame, profile))
                for detection_id in waiting:
                    places[detection_id][frame.timestamp_ms] = _places(
                        pixels, self._looks[detection_id]
                    )

            visit(tuple(sorted({value for times in plan.values() for value in times})), find)
            for detection_id, times in plan.items():
                look = self._looks[detection_id]
                self._advance(look, times, self._follow(look, places[detection_id]))

    def _plan(self) -> dict[str, tuple[int, ...]]:
        plan = {}
        for detection_id, look in self._looks.items():
            if look.done:
                continue
            read_ms = look.sighting.read_ms
            floor = max(0, read_ms - LOOK_BACK_MS, look.searched_ms - LOOK_STAGE_MS)
            times = []
            for value in range(look.searched_ms - LOOK_STEP_MS, floor - 1, -LOOK_STEP_MS):
                if not self._live(value):
                    break
                times.append(value)
            if times:
                plan[detection_id] = tuple(reversed(times))
            else:
                look.done = True
                look.at_edge = look.searched_ms - LOOK_STEP_MS >= read_ms - LOOK_BACK_MS
        return plan

    @staticmethod
    def _follow(look: _Look, places: Mapping[int, list[_Place]]) -> dict[int, float]:
        """Score each frame by the row itself, never by an older row above it."""

        scores = {}
        for timestamp in sorted(places, reverse=True):
            highest = look.top - look.template.height * _HEIGHT_SLACK
            named = [row for row in places[timestamp] if row.same_row and row.score >= MIN_MATCH]
            both = [row for row in places[timestamp] if row.score >= MIN_MATCH and (row.same_row or row.knockdown)]
            if len(both) == 1 and (look.second or look.sighting.beside):
                # Going back, the older row with the same names outlasts this one.
                scores[timestamp] = ABSENT
                continue
            shown = [row for row in named if row.top >= highest]
            if not shown:
                scores[timestamp] = max(
                    (row.score for row in places[timestamp] if row.same_row and row.top >= highest),
                    default=0.0,
                )
                continue
            # The other row with the same names is above this one if it is older, and below if newer.
            pick = max if look.sighting.follows and not look.sighting.upper else min
            place = pick(shown, key=lambda row: row.top)
            look.top, scores[timestamp] = place.top, place.score
            look.second |= any(row.top < place.top - look.template.height / 2 for row in both)
        return scores

    @staticmethod
    def _advance(look: _Look, times: tuple[int, ...], scores: Mapping[int, float]) -> None:
        for timestamp in sorted(scores, reverse=True):
            score = scores[timestamp]
            if score >= MAX_ABSENT:
                look.absent_ms = None
                if score >= MIN_MATCH:
                    look.matched_ms = timestamp
                continue
            if look.absent_ms is None:
                look.absent_ms = timestamp
            if score == ABSENT or look.absent_ms + LOOK_STEP_MS - timestamp > MAX_DIP_MS:
                look.searched_ms, look.done = timestamp, True
                return
        look.searched_ms = times[0]

    def already_shown(self) -> frozenset[str]:
        """Return the kills whose row no frame clearly lacks, back to where their live footage began."""

        return frozenset(
            self._moved.get(detection_id, detection_id)
            for detection_id, look in self._looks.items()
            if look.at_edge and look.absent_ms is None
        )

    def shown_from(self) -> dict[str, int]:
        """Return the first moment each row may have been on screen, by the first id of its kill.

        That is before its first matched frame only when no frame clearly lacks the row, back to where its
        live footage began. Elsewhere the frames before it may show another row that looks alike.
        """

        return {
            detection_id: look.searched_ms if look.at_edge and look.absent_ms is None else look.matched_ms
            for detection_id, look in self._looks.items()
        }

    def unproven(self) -> frozenset[str]:
        """Return the kills that may be an earlier row with the same names, still on screen.

        A row can freeze there, as after the last round. Another row shows below the first one,
        or appears once the first one has had its time and is gone.
        """

        looks = {id(look.sighting): look for look in self._looks.values()}

        def proven(look: _Look) -> bool:
            follows = look.sighting.follows
            if look.sighting.upper:
                return look.absent_ms is not None
            # A knockdown's icon can also turn unclear while its row fades, so its time must be over.
            life_ms = KILLFEED_ROW_LIFE_MS if look.sighting.unclear else MIN_ROW_MS
            if (
                follows is None
                or look.sighting.beside
                # The row above can also be the one that the earlier row itself followed.
                or look.second
                and not follows.beside
            ):
                return True
            if follows.unclear:
                # That row may be a knockdown without its ring, and is then as old as the knockdown.
                follows = follows.follows
            return (
                look.absent_ms is not None
                and look.matched_ms
                >= (looks[id(follows)].matched_ms if id(follows) in looks else follows.first_ms) + life_ms
            )

        doubtful = {id(look.sighting) for look in self._looks.values() if not proven(look)}
        for look in self._looks.values():
            before = looks.get(id(look.sighting.follows))
            # The upper of two rows is the knockdown itself, so it says nothing about the row below it.
            if look.sighting.upper:
                continue
            if before and before.sighting.unclear and abs(before.matched_ms - look.matched_ms) <= MAX_DIP_MS:
                # Both are one row, first read while it could still be the knockdown and then after that one was gone.
                both = {id(look.sighting), id(before.sighting)}
                if not both <= doubtful:
                    doubtful -= both
        return frozenset(
            self._moved.get(detection_id, detection_id)
            for detection_id, look in self._looks.items()
            if id(look.sighting) in doubtful
        )

    def apply(self, facts: Iterable[DetectedFact]) -> tuple[DetectedFact, ...]:
        """Move each traced kill to the first frame that shows its row."""

        result = []
        for fact in facts:
            look = self._looks.get(fact.detection_id)
            if look is not None:
                onset = look.matched_ms
                value = replace(fact.value, first_seen_ms=onset)
                moved = kill_detection_id(fact.source_id, look.sighting.round_id, onset, value)
                self._moved[fact.detection_id] = moved
                fact = replace(
                    fact,
                    detection_id=moved,
                    timestamp_ms=onset,
                    value=value,
                    evidence=(*fact.evidence, f"look-back-onset:{onset}"),
                )
            result.append(fact)
        return tuple(result)


def killfeed_picture(frame: Frame, layout: LayoutProfile) -> Any:
    """Return the killfeed as BGR, so both decode backends compare alike."""

    pixels = killfeed_pixels(frame, layout)
    return pixels[:, :, ::-1] if frame.pixel_format == "rgb24" else pixels


def _detail(image: Any) -> Any:
    """Keep names, icons and portraits, and drop the smooth color band every row shares."""

    import cv2
    import numpy as np

    pixels = np.ascontiguousarray(image).astype(np.float32)
    return pixels - cv2.GaussianBlur(pixels, (0, 0), _DETAIL_PX)


def _places(pixels: Any, look: _Look) -> list[_Place]:
    """Find every height that shows the row's victim, best match first."""

    template = look.template
    if template.victim.std() < 1:
        # A picture without any detail would match everywhere.
        return []
    heights = _match(pixels, template.victim).max(axis=1)
    places: list[_Place] = []
    while True:
        line = int(heights.argmax())
        score = float(heights[line])
        if places and score < MIN_MATCH:
            return places
        top = line - template.trim
        same_row, knockdown = True, False
        if score >= MIN_MATCH and look.others:
            best = max(look.others, key=lambda other: _whole_match(pixels, other, top))
            same_row = _whole_match(pixels, template, top) >= _whole_match(pixels, best, top)
            knockdown = not same_row and best is look.knockdown
        places.append(_Place(top, score, same_row, knockdown))
        heights[max(0, line - template.height // 2) : line + template.height // 2 + 1] = -1.0


def _whole_match(pixels: Any, template: _Template, top: int) -> float:
    reach = template.height // 4
    band = pixels[max(0, top - reach) : top + template.height + reach]
    return float(_match(band, template.whole).max()) if len(band) >= len(template.whole) else -1.0


def _match(pixels: Any, template: Any) -> Any:
    """Compare a right-aligned part of a row at every height."""

    import cv2
    import numpy as np

    strip = np.ascontiguousarray(
        pixels[:, pixels.shape[1] - template.shape[1] - 2 * _SHIFT_PX :]
    )
    return cv2.matchTemplate(strip, np.ascontiguousarray(template), cv2.TM_CCOEFF_NORMED)
