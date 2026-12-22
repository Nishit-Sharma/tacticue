"""A kill is timed by the first frame that shows its row, not by the first frame that is read."""
import unittest

import cv2
import numpy as np

from wayfinder.extraction import ObservationContext, ObservationKind, TeamRole
from wayfinder.extraction.contract import Frame
from wayfinder.extraction.killfeed import KillfeedReader, OCRBox, OCRRead, RosterPlayer
from wayfinder.extraction.layouts import LayoutProfile, LayoutRegion, LayoutRegistry, NormalizedROI
from wayfinder.extraction.vision import VisionAccumulator
from tests.test_killfeed_round_window import LIVE_MS, NEXT_SETUP_MS, game_state


SOURCE = "a" * 64
WIDTH, HEIGHT, ROW, TOP = 560, 240, 32, 6
LAYOUT = LayoutProfile("generated", "1.0", "generated", WIDTH, HEIGHT, (SOURCE,),
                       (LayoutRegion("killfeed", NormalizedROI(0.0, 0.0, 1.0, 1.0)),))
PLAYERS = {
    name: RosterPlayer(name, role, agent)
    for name, role, agent in (
        ("Alpha", TeamRole.TARGET, "Jett"), ("Bravo", TeamRole.TARGET, "Sova"),
        ("Charlie", TeamRole.OPPONENT, "Omen"), ("Delta", TeamRole.OPPONENT, "Raze"),
        ("Echo", TeamRole.OPPONENT, "KAY/O"),
    )
}
STEP_MS, NEAR_MS = 800, 100


def portrait(row, name, *, gray):
    """Give each player their own fixed face, as agent portraits do."""

    face = np.random.default_rng(sum(name.encode())).integers(0, 255, (4, 5, 3), dtype=np.uint8)
    if gray:
        face = np.repeat(face.mean(axis=2, keepdims=True).astype(np.uint8) // 2, 3, axis=2)
    row[:, WIDTH - 60 : WIDTH - 5] = cv2.resize(face, (55, ROW), interpolation=cv2.INTER_CUBIC)


class Scene:
    """Rows are (killer, victim, shown from, shown until, readable from), newest at the bottom.

    A row that ends in "knockdown" carries the ring of a player who can still be revived.
    """

    def __init__(self, *rows, bands=True, spoiled=(), glare_from=None):
        self.rows, self.bands, self.spoiled, self.glare_from = rows, bands, spoiled, glare_from

    def visible(self, timestamp_ms):
        return [row for row in self.rows if row[2] <= timestamp_ms < row[3]]

    def frame(self, timestamp_ms):
        # The game behind the feed keeps moving.
        noise = np.random.default_rng(timestamp_ms).integers(20, 90, (12, 28), dtype=np.uint8)
        pixels = cv2.cvtColor(cv2.resize(noise, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        for slot, (killer, victim, _start, _end, _readable, *kind) in enumerate(self.visible(timestamp_ms)):
            row = pixels[TOP + slot * 38 : TOP + slot * 38 + ROW]
            row[:, :340] = (80, 80, 210) if self.bands else (70, 70, 70)
            row[:, 340:] = (160, 180, 100) if self.bands else (90, 90, 90)
            portrait(row, victim, gray=not self.bands)
            if kind:
                cv2.circle(row, (300, 16), 16, (240, 240, 240), 2, cv2.LINE_AA)
            else:
                cv2.rectangle(row, (270, 12), (315, 18), (235, 235, 235), -1)
            for text, x in ((f"AA {killer}", 70), (f"BB {victim}", 370)):
                cv2.putText(row, text, (x, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2, cv2.LINE_AA)
        if self.glare_from is not None and timestamp_ms >= self.glare_from:
            # Rows are see-through, so a bright wall behind them lights up one end.
            glare = np.clip(np.linspace(-400, 190, WIDTH), 0, None).astype(np.uint8)
            pixels = cv2.add(pixels, np.repeat(np.tile(glare, (HEIGHT, 1))[:, :, None], 3, axis=2))
        if any(start <= timestamp_ms < end for start, end in self.spoiled):
            pixels[:] = 255
        return Frame(SOURCE, timestamp_ms, timestamp_ms // 20, WIDTH, HEIGHT, pixels)

    def kills(self):
        """Return the start of each victim's kill."""

        return {victim: start_ms for _killer, victim, start_ms in self.starts()}

    def starts(self):
        """Read the round every 800 ms, take the second look, and return (killer, victim, start) in order."""

        now = [0]

        def readable():
            return [(slot, row) for slot, row in enumerate(self.visible(now[0])) if row[4] <= now[0]]

        def whole(_pixels, _roster):
            return tuple(
                OCRBox(name, 0.99, x, (TOP + slot * 38) / HEIGHT, width, ROW / HEIGHT)
                for slot, row in readable()
                for name, x, width in ((row[0], 0.12, 0.2), (row[1], 0.7, 0.18))
            )

        calls = []

        def one_row(_pixels, field):
            calls.append(field)
            rows = readable()
            slot = (len(calls) - 1) // 2 % max(1, len(rows))
            return OCRRead(rows[slot][1][0 if field == "killer" else 1] if rows else "", 0.99)

        reader = KillfeedReader(ocr=one_row, roi_ocr=whole, ocr_refresh_ms=1,
                                row_presence=lambda pixels: float(pixels.min(axis=2).max() > 200))
        accumulator = VisionAccumulator(
            ObservationContext(SOURCE, SOURCE, "1", "Ascent", "ascent-2025-01", "Target", "Opponent"),
            game_state(), tuple(PLAYERS.values()), LayoutRegistry((LAYOUT,)),
            {"source_sha256": SOURCE, "contract_version": "1.0", "contract_hash": "c" * 64,
             "layout_registry_hash": "d" * 64, "detector_hashes": {}, "template_hashes": {},
             "model_hashes": {}, "temporal_rule_versions": {}},
            reader, None, None, None, None, None,
        )
        for timestamp_ms in range(LIVE_MS, NEXT_SETUP_MS, STEP_MS):
            now[0] = timestamp_ms
            accumulator.observe(self.frame(timestamp_ms))
        self.looked = []

        def visit(timestamps_ms, visitor):
            self.looked += timestamps_ms
            for timestamp_ms in timestamps_ms:
                visitor(self.frame(timestamp_ms))

        accumulator.trace_kill_onsets(visit)
        return [(row.value.killer, row.value.victim, row.start_ms) for row in accumulator.finish().observations
                if row.kind == ObservationKind.KILL]


class KillOnsetTests(unittest.TestCase):
    def assertStarts(self, scene, **expected):
        found = scene.kills()
        self.assertEqual(set(found), set(expected))
        for victim, start_ms in expected.items():
            self.assertLessEqual(abs(found[victim] - start_ms), NEAR_MS, (victim, found[victim], start_ms))

    def test_a_row_between_two_samples_starts_when_it_appears(self):
        self.assertStarts(Scene(("Alpha", "Charlie", 40_500, 45_500, 0)), Charlie=40_500)

    def test_a_row_that_is_read_late_starts_when_it_appears(self):
        self.assertStarts(Scene(("Alpha", "Charlie", 40_500, 45_500, 43_000)), Charlie=40_500)

    def test_a_row_is_followed_after_it_moves_up(self):
        self.assertStarts(
            Scene(("Alpha", "Charlie", 40_000, 42_500, 0), ("Bravo", "Delta", 41_300, 46_300, 43_000)),
            Charlie=40_000, Delta=41_300,
        )

    def test_a_row_whose_color_band_is_not_found_is_followed_too(self):
        self.assertStarts(Scene(("Alpha", "Charlie", 40_500, 45_500, 42_000), bands=False), Charlie=40_500)

    def test_a_row_first_read_over_a_bright_background_is_followed_to_darker_frames(self):
        self.assertStarts(
            Scene(("Alpha", "Charlie", 40_500, 45_500, 43_000), glare_from=43_000), Charlie=40_500
        )

    def test_an_older_row_with_the_same_colors_and_killer_is_not_taken_for_the_new_one(self):
        self.assertStarts(
            Scene(("Alpha", "Charlie", 40_000, 45_000, 0), ("Alpha", "Delta", 43_300, 48_300, 0)),
            Charlie=40_000, Delta=43_300,
        )

    def assertKills(self, scene, *expected):
        found = scene.starts()
        self.assertEqual([row[:2] for row in found], [row[:2] for row in expected])
        for (_killer, _victim, start_ms), row in zip(found, expected):
            self.assertLessEqual(abs(start_ms - row[2]), NEAR_MS, (found, expected))

    def test_a_revived_player_killed_by_somebody_else_keeps_both_times(self):
        self.assertKills(
            Scene(("Alpha", "Charlie", 40_000, 45_000, 0), ("Bravo", "Charlie", 42_600, 47_600, 0)),
            ("Alpha", "Charlie", 40_000), ("Bravo", "Charlie", 42_600),
        )

    def test_a_death_after_a_knockdown_is_not_timed_at_the_knockdown(self):
        for killer in ("Alpha", "Bravo"):
            for readable_ms in (0, 45_200):
                with self.subTest(killer=killer, readable_ms=readable_ms):
                    self.assertKills(
                        Scene(("Alpha", "Echo", 40_000, 45_000, 0, "knockdown"),
                              ("Bravo", "Delta", 41_200, 46_200, 0),
                              (killer, "Echo", 42_600, 47_600, readable_ms)),
                        ("Bravo", "Delta", 41_200), (killer, "Echo", 42_600),
                    )

    def test_a_row_that_takes_the_place_of_one_with_the_same_victim_is_told_apart(self):
        # The top row leaves, the middle one moves up, and the new row enters where the middle one was.
        for older, kind in (("Alpha", ()), ("Bravo", ("knockdown",))):
            with self.subTest(older=older):
                victim = "Echo" if kind else "Charlie"
                found = Scene(("Alpha", "Delta", 38_100, 43_100, 0),
                              (older, victim, 40_000, 45_000, 0, *kind),
                              ("Bravo", victim, 43_200, 48_200, 0)).starts()
                self.assertLessEqual(abs(found[-1][2] - 43_200), NEAR_MS, found)

    def test_a_flash_shorter_than_a_quarter_second_does_not_cut_the_row_short(self):
        self.assertStarts(
            Scene(("Alpha", "Charlie", 40_500, 45_500, 43_000), spoiled=((41_900, 42_100),)), Charlie=40_500
        )

    def test_the_second_look_never_goes_back_further_than_five_seconds(self):
        scene = Scene(("Alpha", "Charlie", LIVE_MS - 9_000, LIVE_MS + 9_000, LIVE_MS + 4_000))
        found = scene.kills()
        self.assertGreaterEqual(min(scene.looked), LIVE_MS + 4_000 - 5_000)
        self.assertGreaterEqual(found["Charlie"], LIVE_MS + 4_000 - 5_000)


if __name__ == "__main__":
    unittest.main()
