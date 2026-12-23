"""A knocked-down KAY/O can be revived, so his ring row is not a kill until he dies."""
import unittest

import cv2
import numpy as np

from tests.test_killfeed_vision import _layout
from wayfinder.extraction.contract import Frame
from wayfinder.extraction.killfeed import KillfeedReader, KillfeedTracker, OCRBox, RosterPlayer
from wayfinder.extraction.observations import TeamRole


WIDTH, HEIGHT, TOP = 400, 240, 10
KAYO = RosterPlayer("Charlie", TeamRole.OPPONENT, "KAY/O")
OTHER = RosterPlayer("Delta", TeamRole.OPPONENT, "Raze")
KILLER = RosterPlayer("Alpha", TeamRole.TARGET, "Jett")


def draw(feed, slot, *, ring, washed=False, icon=False):
    top = TOP + slot * 40
    row = feed[top : top + 32]
    row[:, : WIDTH // 2] = (80, 80, 210)
    row[:, WIDTH // 2 :] = (160, 180, 100)
    # A weapon outline and a headshot dot share the middle of an ordinary row.
    cv2.rectangle(row, (170, 12), (215, 18), (235, 235, 235), -1)
    cv2.circle(row, (232, 16), 5, (235, 235, 235), 1)
    if icon:
        # Three quarters of a circle, as round as a weapon icon gets.
        cv2.ellipse(row, (260, 16), (16, 16), 0, 0, 270, (240, 240, 240), 2, cv2.LINE_AA)
    if ring:
        cv2.circle(row, (260, 16), 16, (170, 190, 130) if washed else (240, 240, 240), 2, cv2.LINE_AA)


def count(frames, *, victim=KAYO):
    """Track (timestamp, [row kinds]) frames and return the start time of every counted kill."""

    current = []

    def recognize(_pixels, _roster):
        boxes = []
        for slot in range(len(current)):
            y = (TOP + slot * 40) / HEIGHT
            boxes += [OCRBox("Alpha", 0.99, 0.05, y, 0.3, 32 / HEIGHT),
                      OCRBox(victim.player, 0.99, 0.72, y, 0.25, 32 / HEIGHT)]
        return tuple(boxes)

    reader = KillfeedReader(roi_ocr=recognize, ocr_refresh_ms=1)
    tracker, facts = KillfeedTracker(), []
    for timestamp_ms, rows in frames:
        current[:] = rows
        pixels = np.full((HEIGHT, WIDTH * 2, 3), 40, dtype=np.uint8)
        for slot, kind in enumerate(rows):
            draw(pixels[:, WIDTH:], slot, ring=kind in ("ring", "washed"), washed=kind == "washed", icon=kind == "icon")
        frame = Frame("source", timestamp_ms, timestamp_ms // 100, WIDTH * 2, HEIGHT, pixels)
        layout = _layout()
        layout = type(layout)(layout.layout_id, "1.0", layout.package_id, WIDTH * 2, HEIGHT, (), layout.regions)
        facts += tracker.observe(reader.read(frame, layout, (KILLER, victim, *FILLERS), round_id="1"))
    return [fact.timestamp_ms for fact in (*facts, *tracker.flush())]


FILLERS = (RosterPlayer("Bravo", TeamRole.TARGET, "Sova"),)


class KnockdownTests(unittest.TestCase):
    def test_a_knockdown_row_is_not_a_kill(self):
        self.assertEqual(count([(1_000, ["ring"]), (1_800, ["ring"]), (2_600, [])]), [])

    def test_an_ordinary_row_on_the_same_player_is_a_kill(self):
        self.assertEqual(count([(1_000, ["kill"]), (1_800, ["kill"]), (2_600, [])]), [1_000])

    def test_a_round_weapon_icon_is_no_ring(self):
        self.assertEqual(count([(1_000, ["icon"]), (1_800, ["icon"]), (2_600, [])]), [1_000])

    def test_a_real_kill_after_the_knockdown_still_counts(self):
        frames = [(1_000, ["ring"]), (2_600, ["ring"]), (3_400, ["ring", "kill"]), (4_200, ["ring", "kill"]), (6_600, ["kill"])]
        self.assertEqual(count(frames), [3_400])

    def test_a_frame_with_an_unclear_ring_does_not_turn_into_a_kill(self):
        for order in (["ring", "washed", "ring"], ["washed", "ring", "ring"]):
            with self.subTest(order=order):
                frames = [(1_000 + index * 800, [kind]) for index, kind in enumerate(order)]
                self.assertEqual(count(frames), [])

    def test_a_ring_shape_on_any_other_agent_is_still_a_kill(self):
        self.assertEqual(count([(1_000, ["ring"]), (1_800, ["ring"])], victim=OTHER), [1_000])


if __name__ == "__main__":
    unittest.main()
