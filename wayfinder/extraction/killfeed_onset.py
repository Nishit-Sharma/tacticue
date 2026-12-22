"""Second look that finds when a killfeed row first appeared.

The first pass samples a whole map sparsely, and a row can be on screen for a while before
its names are readable. The look-back matches the picture of the row as it was first read
against denser earlier frames, so it needs no further text recognition.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping

from .contract import Frame
from .killfeed import RowSighting, kill_detection_id
from .layouts import LayoutProfile, crop_region
from .observations import DetectedFact


LOOK_STEP_MS = 100
# A row stays on screen for about five seconds, so it cannot have been missed for longer.
LOOK_BACK_MS = 5_000
# Most rows are found within one sampling step; only unfinished looks go further back.
LOOK_STAGE_MS = 1_200
# Compression, a flash or a scene cut can spoil the match for a frame or two.
MAX_DIP_MS = 250
# On one reviewed full map a fully shown row scores 0.79 or more. Other rows score 0.61 or less there
# and 0.37 or less on a second broadcast.
MIN_MATCH = 0.70
# The victim side is always covered by the row itself, however short the row is.
_VICTIM_SIDE = 0.62
_SHIFT_PX = 3
_DETAIL_PX = 3.0


@dataclass
class _Look:
    sighting: RowSighting
    template: Any
    matched_ms: int
    searched_ms: int
    done: bool = False


class KillfeedLookBack:
    """Trace each newly read row back to the first frame that shows it."""

    def __init__(
        self,
        sightings: Mapping[str, RowSighting],
        *,
        same_round: Callable[[int, int], bool],
    ) -> None:
        self._same_round = same_round
        self._looks = {
            detection_id: _Look(row, _victim_side(_detail(row.image)), row.read_ms, row.read_ms)
            for detection_id, row in sightings.items()
            if row.image is not None
        }

    def run(
        self,
        visit: Callable[[tuple[int, ...], Callable[[Frame], None]], object],
        layout: Callable[[Frame], LayoutProfile | None],
    ) -> None:
        """Visit earlier frames in stages until every row has a first frame."""

        while plan := self._plan():
            scores: dict[str, dict[int, float]] = {detection_id: {} for detection_id in plan}

            def score(frame: Frame) -> None:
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
                    scores[detection_id][frame.timestamp_ms] = _match(
                        pixels, self._looks[detection_id].template
                    )

            visit(tuple(sorted({value for times in plan.values() for value in times})), score)
            for detection_id, times in plan.items():
                self._advance(self._looks[detection_id], times, scores[detection_id])

    def _plan(self) -> dict[str, tuple[int, ...]]:
        plan = {}
        for detection_id, look in self._looks.items():
            if look.done:
                continue
            read_ms = look.sighting.read_ms
            floor = max(0, read_ms - LOOK_BACK_MS, look.searched_ms - LOOK_STAGE_MS)
            times = []
            for value in range(look.searched_ms - LOOK_STEP_MS, floor - 1, -LOOK_STEP_MS):
                if not self._same_round(value, read_ms):
                    break
                times.append(value)
            if times:
                plan[detection_id] = tuple(reversed(times))
            else:
                look.done = True
        return plan

    @staticmethod
    def _advance(look: _Look, times: tuple[int, ...], scores: Mapping[int, float]) -> None:
        for timestamp in sorted(scores, reverse=True):
            if look.matched_ms - timestamp > MAX_DIP_MS and scores[timestamp] < MIN_MATCH:
                look.done = True
                return
            if scores[timestamp] >= MIN_MATCH:
                look.matched_ms = timestamp
        look.searched_ms = times[0]

    def apply(self, facts: Iterable[DetectedFact]) -> tuple[DetectedFact, ...]:
        """Move each traced kill to the first frame that shows its row."""

        result = []
        for fact in facts:
            look = self._looks.get(fact.detection_id)
            if look is not None:
                onset = look.matched_ms
                value = replace(fact.value, first_seen_ms=onset)
                fact = replace(
                    fact,
                    detection_id=kill_detection_id(
                        fact.source_id, look.sighting.round_id, onset, value
                    ),
                    timestamp_ms=onset,
                    value=value,
                    evidence=(*fact.evidence, f"look-back-onset:{onset}"),
                )
            result.append(fact)
        return tuple(result)


def killfeed_picture(frame: Frame, layout: LayoutProfile) -> Any:
    """Return the killfeed as BGR, so both decode backends compare alike."""

    pixels = crop_region(frame, layout, "killfeed").pixels
    return pixels[:, :, ::-1] if frame.pixel_format == "rgb24" else pixels


def _detail(image: Any) -> Any:
    """Keep names, icons and portraits, and drop the smooth color band every row shares."""

    import cv2
    import numpy as np

    pixels = np.ascontiguousarray(image).astype(np.float32)
    return pixels - cv2.GaussianBlur(pixels, (0, 0), _DETAIL_PX)


def _victim_side(image: Any) -> Any:
    height, width = image.shape[:2]
    trim = max(1, round(height * 0.1))
    return image[trim : height - trim, int(width * _VICTIM_SIDE) : width - _SHIFT_PX]


def _match(pixels: Any, template: Any) -> float:
    """Best match at any height, because rows move up as older ones leave."""

    import cv2
    import numpy as np

    strip = np.ascontiguousarray(
        pixels[:, pixels.shape[1] - template.shape[1] - 2 * _SHIFT_PX :]
    )
    return float(cv2.matchTemplate(strip, np.ascontiguousarray(template), cv2.TM_CCOEFF_NORMED).max())
