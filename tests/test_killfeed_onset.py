"""A kill is timed by the first frame that shows its row, not by the first frame that is read."""
import random
import unittest
from functools import lru_cache

import cv2
import numpy as np

from wayfinder.extraction import ObservationContext, ObservationKind, TeamRole
from wayfinder.extraction.contract import ContractError, Frame
from wayfinder.extraction.killfeed import KillfeedReader, OCRBox, OCRRead, RosterPlayer, _UnreadableOCR
from wayfinder.extraction.layouts import LayoutProfile, LayoutRegion, LayoutRegistry, NormalizedROI
from wayfinder.extraction.vision import VisionAccumulator
from tests.test_killfeed_round_window import LIVE_MS, NEXT_SETUP_MS, game_state
from tests.test_machine_read_rounds import state as machine_read
from tests.test_scoreboard_rounds import hide, play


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
# At this strength a shown row matches at 0.59 to 0.67, as on a soft 720p broadcast.
SOFT = 0.4


def portrait(row, name, *, gray):
    """Give each player their own fixed face, as agent portraits do."""

    face = np.random.default_rng(sum(name.encode())).integers(0, 255, (4, 5, 3), dtype=np.uint8)
    if gray:
        face = np.repeat(face.mean(axis=2, keepdims=True).astype(np.uint8) // 2, 3, axis=2)
    row[:, WIDTH - 60 : WIDTH - 5] = cv2.resize(face, (55, ROW), interpolation=cv2.INTER_CUBIC)


@lru_cache(maxsize=256)
def background(timestamp_ms):
    """The game behind the feed keeps moving."""

    noise = np.random.default_rng(timestamp_ms).integers(20, 90, (12, 28), dtype=np.uint8)
    return cv2.cvtColor(cv2.resize(noise, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)


@lru_cache(maxsize=None)
def row_picture(killer, victim, knockdown, bands, teammates=False):
    row = np.empty((ROW, WIDTH, 3), dtype=np.uint8)
    row[:, :340] = ((160, 180, 100) if teammates else (80, 80, 210)) if bands else (70, 70, 70)
    row[:, 340:] = (160, 180, 100) if bands else (90, 90, 90)
    portrait(row, victim, gray=not bands)
    if knockdown and teammates:
        # Around the ring of a revive the row is nearly as light as the ring.
        row[:, 270:330] = (205, 215, 205)
    if knockdown:
        cv2.circle(row, (300, 16), 16, (240, 240, 240), 2, cv2.LINE_AA)
    else:
        cv2.rectangle(row, (270, 12), (315, 18), (235, 235, 235), -1)
    for text, x in ((f"AA {killer}", 70), (f"BB {victim}", 370)):
        cv2.putText(row, text, (x, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2, cv2.LINE_AA)
    return row


class Scene:
    """Rows are (killer, victim, shown from, shown until, readable from), newest at the bottom.

    A row that ends in "knockdown" carries the ring of a player who can still be revived. Between two
    teammates that is the row of the revive.
    """

    def __init__(self, *rows, bands=True, spoiled=(), glare_from=None, until_ms=NEXT_SETUP_MS,
                 from_ms=LIVE_MS, fails_after=None, players=PLAYERS, state=None, step_ms=STEP_MS,
                 failed=(), missed=frozenset(), soft=(), blurred=(), joined=False, misread=None,
                 washed=()):
        self.rows, self.bands, self.spoiled, self.glare_from, self.until_ms = (
            rows, bands, spoiled, glare_from, until_ms
        )
        self.fails_after = fails_after
        self.from_ms, self.step_ms = from_ms, step_ms
        self.players, self.state = players, state or game_state()
        # Samples where text recognition fails, and (row, sample) pairs where it finds no name.
        self.failed, self.missed = failed, missed
        # Spans where the rows can be read but match only in part.
        self.soft = soft
        # Spans where the picture is so blurred that a row still shows its color band but matches at about 0.62.
        self.blurred = blurred
        # Whether both names of a row come back as one text, so nothing says where the victim's name is.
        self.joined = joined
        # What each name is read as in some samples, by the time of the sample.
        self.misread = misread or {}
        # Spans where the icon of the top row is lost in a bright wall, so that its ring does not show.
        self.washed = washed

    def visible(self, timestamp_ms):
        return [row for row in self.rows if row[2] <= timestamp_ms < row[3]]

    def frame(self, timestamp_ms):
        pixels = background(timestamp_ms).copy()
        for slot, (killer, victim, _start, _end, _readable, *kind) in enumerate(self.visible(timestamp_ms)):
            pixels[TOP + slot * 38 : TOP + slot * 38 + ROW] = row_picture(
                killer, victim, bool(kind), self.bands,
                killer in self.players and victim in self.players
                and self.players[killer].team_role == self.players[victim].team_role,
            )
        if any(start <= timestamp_ms < end for start, end in self.washed):
            pixels[TOP : TOP + ROW, 280:322] = (200, 205, 200)
        if any(start <= timestamp_ms < end for start, end in self.soft):
            # The wall behind the feed is busy and as bright as the text, so the rows match only in part.
            busy = np.random.default_rng(timestamp_ms).integers(0, 255, (HEIGHT // 2, WIDTH // 2, 3), dtype=np.uint8)
            busy = cv2.resize(busy, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
            pixels = cv2.addWeighted(pixels, 1 - SOFT, busy, SOFT, 0)
        if self.glare_from is not None and timestamp_ms >= self.glare_from:
            # Rows are see-through, so a bright wall behind them lights up one end.
            glare = np.clip(np.linspace(-400, 190, WIDTH), 0, None).astype(np.uint8)
            pixels = cv2.add(pixels, np.repeat(np.tile(glare, (HEIGHT, 1))[:, :, None], 3, axis=2))
        if any(start <= timestamp_ms < end for start, end in self.blurred):
            pixels = cv2.GaussianBlur(pixels, (0, 0), 2.5)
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
            return [(slot, row) for slot, row in enumerate(self.visible(now[0])) 
                    if row[4] <= now[0] and (row, now[0]) not in self.missed]

        def whole(_pixels, _roster):
            if now[0] in self.failed:
                raise _UnreadableOCR("request failed")
            return tuple(
                OCRBox(self.misread.get(now[0], {}).get(name, name), 0.99, x, (TOP + slot * 38) / HEIGHT, width, ROW / HEIGHT)
                for slot, row in readable()
                for name, x, width in (
                    ((f"{row[0]} {row[1]}", 0.12, 0.76),) if self.joined else ((row[0], 0.12, 0.2), (row[1], 0.7, 0.18))
                )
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
            self.state, tuple(self.players.values()), LayoutRegistry((LAYOUT,)),
            {"source_sha256": SOURCE, "contract_version": "1.0", "contract_hash": "c" * 64,
             "layout_registry_hash": "d" * 64, "detector_hashes": {}, "template_hashes": {},
             "model_hashes": {}, "temporal_rule_versions": {}},
            reader, None, None, None, None, None,
        )
        for timestamp_ms in range(self.from_ms, self.until_ms, self.step_ms):
            now[0] = timestamp_ms
            accumulator.observe(self.frame(timestamp_ms))
        self.looked = []

        def visit(timestamps_ms, visitor):
            self.looked += timestamps_ms
            for index, timestamp_ms in enumerate(timestamps_ms):
                if index == self.fails_after:
                    raise ContractError("one frame is damaged")
                visitor(self.frame(timestamp_ms))

        accumulator.trace_kill_onsets(visit)
        result = accumulator.finish()
        self.unknowns = result.unknowns
        self.kill_rows = [row for row in result.observations if row.kind == ObservationKind.KILL]
        return [(row.value.killer, row.value.victim, row.start_ms) for row in self.kill_rows]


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
        self.last_kills = scene.kill_rows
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

    def test_a_death_right_after_the_knockdown_row_is_counted_or_named_when_the_picture_cuts_away(self):
        def scene(death_ms):
            return Scene(("Alpha", "Echo", 39_600, 44_500, 0, "knockdown"),
                         ("Alpha", "Echo", death_ms, 45_900, 0))

        # The knockdown row must have been gone by then.
        counted = scene(45_050)
        self.assertKills(counted, ("Alpha", "Echo", 45_050))
        self.assertEqual(counted.unknowns, ())
        # This row may still be the knockdown with an unclear icon.
        named = scene(44_550)
        self.assertKills(named)
        self.assertEqual(len(named.unknowns), 2, named.unknowns)
        self.assertIn("no kills were read that can be counted", named.unknowns[0])
        self.assertIn("Alpha killing Echo at 0:00:44.", named.unknowns[1])

    def test_a_row_that_takes_the_place_of_one_with_the_same_victim_is_told_apart(self):
        # The top row leaves, the middle one moves up, and the new row enters where the middle one was.
        for older, kind in (("Alpha", ()), ("Bravo", ("knockdown",))):
            with self.subTest(older=older):
                victim = "Echo" if kind else "Charlie"
                found = Scene(("Alpha", "Delta", 38_100, 43_100, 0),
                              (older, victim, 40_000, 45_000, 0, *kind),
                              ("Bravo", victim, 43_200, 48_200, 0)).starts()
                self.assertLessEqual(abs(found[-1][2] - 43_200), NEAR_MS, found)

    def test_the_edges_of_a_round_are_judged_by_the_first_frame_of_a_row(self):
        # The outcome is at 60.0 seconds, kills count until 67.0, and samples are 0.8 seconds apart.
        first = ("Alpha", "Charlie", 45_000, 49_900, 0)
        for name, last, readable_ms in (
            ("repeat before the outcome, read after it", 59_700, 0),
            ("repeat before the outcome, readable late", 59_700, 63_500),
            ("repeat right after the outcome", 60_200, 0),
            ("repeat just before a replay can show", 62_900, 66_000),
        ):
            with self.subTest(name=name):
                self.assertKills(
                    Scene(first, ("Alpha", "Charlie", last, last + 4_900, readable_ms)),
                    ("Alpha", "Charlie", 45_000), ("Alpha", "Charlie", last),
                )
        for readable_ms in (0, 68_000):
            with self.subTest(name="last moment before the buy phase", readable_ms=readable_ms):
                self.assertKills(Scene(("Alpha", "Charlie", 66_850, 71_700, readable_ms)), ("Alpha", "Charlie", 66_850))

    def test_a_last_kill_first_read_in_the_next_round_belongs_to_its_own_round(self):
        self.assertKills(
            Scene(("Alpha", "Delta", 63_000, 67_900, 0), ("Alpha", "Charlie", 66_800, 71_700, 70_100),
                  until_ms=NEXT_SETUP_MS + 6_000),
            ("Alpha", "Delta", 63_000), ("Alpha", "Charlie", 66_800),
        )
        self.assertEqual({row.round_number for row in self.last_kills}, {1})

    def test_the_second_look_never_goes_before_the_first_sample(self):
        # Reading starts in round 2, with rows of round 1 still on screen.
        scene = Scene(("Alpha", "Charlie", 66_800, 71_700, 0), from_ms=NEXT_SETUP_MS, until_ms=NEXT_SETUP_MS + 6_000)
        self.assertEqual(scene.starts(), [])
        self.assertGreaterEqual(min(scene.looked, default=NEXT_SETUP_MS), NEXT_SETUP_MS)

    def test_the_same_pair_counts_twice_while_the_first_row_still_shows(self):
        for second_ms in (42_000, 44_000, 45_200):
            with self.subTest(second_ms=second_ms):
                self.assertKills(
                    Scene(("Alpha", "Charlie", 40_000, 44_900, 0), ("Alpha", "Charlie", second_ms, second_ms + 4_900, 0)),
                    ("Alpha", "Charlie", 40_000), ("Alpha", "Charlie", second_ms),
                )

    def test_two_rows_with_the_same_names_first_read_together_both_count(self):
        self.assertKills(
            Scene(("Alpha", "Charlie", 40_000, 44_900, 43_000), ("Alpha", "Charlie", 42_600, 47_500, 0)),
            ("Alpha", "Charlie", 40_000), ("Alpha", "Charlie", 42_600),
        )

    def test_a_row_that_appears_while_reads_fail_is_counted_once_it_can_be_read(self):
        for start_ms in (41_000, 42_300):
            with self.subTest(start_ms=start_ms):
                self.assertKills(
                    Scene(("Bravo", "Delta", 39_000, 43_900, 0), ("Alpha", "Charlie", start_ms, start_ms + 4_900, 0),
                          failed=range(40_400, 42_001)),
                    ("Bravo", "Delta", 39_000), ("Alpha", "Charlie", start_ms),
                )

    def test_a_row_that_freezes_on_screen_counts_once(self):
        for spoiled in ((), ((43_000, 43_400),)):
            with self.subTest(spoiled=spoiled):
                self.assertKills(
                    Scene(("Alpha", "Charlie", 40_000, 58_000, 0), spoiled=spoiled), ("Alpha", "Charlie", 40_000)
                )

    def test_a_row_that_may_be_the_earlier_one_behind_weak_frames_is_left_out_and_named(self):
        # The first row outlasts its time. Every older frame the second look compares matches only in part.
        frozen, soft = ("Alpha", "Charlie", 40_000, 48_000, 0), ((40_600, 45_000),)
        newer = ("Alpha", "Charlie", 45_600, 50_500, 0)
        for name, rows in (("alone", (frozen,)), ("above a new row with the same names", (frozen, newer))):
            with self.subTest(name=name):
                scene = Scene(*rows, soft=soft)
                self.assertKills(scene, *(row[:3] for row in rows))
                self.assertEqual(len(scene.unknowns), 1, scene.unknowns)
                self.assertIn("Alpha killing Charlie at 0:00:45.000 was left out", scene.unknowns[0])
                self.assertIn("an earlier row with the same names may still have been on screen", scene.unknowns[0])

    def test_a_failed_second_look_keeps_every_kill_at_its_first_read(self):
        for frames_before_it_fails in (0, 1, 15):
            with self.subTest(frames=frames_before_it_fails):
                scene = Scene(("Alpha", "Charlie", 40_500, 45_400, 0), ("Bravo", "Delta", 52_500, 57_400, 0),
                              fails_after=frames_before_it_fails)
                self.assertEqual(
                    scene.starts(), [("Alpha", "Charlie", 41_200), ("Bravo", "Delta", 53_200)]
                )
                self.assertEqual(len(scene.unknowns), 1)
                for part in ("Ascent", "second look", "one frame is damaged", "kill times are less exact"):
                    self.assertIn(part, scene.unknowns[0])

    def test_a_flash_shorter_than_a_quarter_second_does_not_cut_the_row_short(self):
        self.assertStarts(
            Scene(("Alpha", "Charlie", 40_500, 45_500, 43_000), spoiled=((41_900, 42_100),)), Charlie=40_500
        )

    def test_the_second_look_never_goes_back_further_than_five_seconds(self):
        scene = Scene(("Alpha", "Charlie", LIVE_MS - 9_000, LIVE_MS + 9_000, LIVE_MS + 4_000))
        found = scene.kills()
        self.assertGreaterEqual(min(scene.looked), LIVE_MS + 4_000 - 5_000)
        self.assertGreaterEqual(found["Charlie"], LIVE_MS + 4_000 - 5_000)

    def test_a_row_whose_names_are_never_read_is_named_in_the_report(self):
        never = 99_000
        scene = Scene(("Alpha", "Charlie", 40_000, 45_000, 0), ("Bravo", "Delta", 41_000, 46_000, never))
        self.assertEqual(scene.starts(), [("Alpha", "Charlie", 40_000)])
        self.assertEqual(
            scene.unknowns,
            ("Ascent round 1: what looks like a killfeed row could not be read from 0:00:41 to 0:00:44, "
             "so a kill there may be missing",),
        )

    def test_a_row_first_read_two_seconds_late_and_then_traced_needs_no_notice(self):
        scene = Scene(("Alpha", "Charlie", 40_300, 45_300, 42_300))
        self.assertStarts(scene, Charlie=40_300)
        self.assertEqual(scene.unknowns, ())

    def test_a_row_that_is_never_read_keeps_its_notice_when_a_similar_row_takes_its_place(self):
        scene = Scene(("Alpha", "Charlie", 40_300, 45_200, 99_000), ("Alpha", "Delta", 45_200, 50_100, 45_800))
        self.assertEqual(scene.starts(), [("Alpha", "Delta", 45_200)])
        self.assertEqual(
            scene.unknowns,
            ("Ascent round 1: what looks like a killfeed row could not be read from 0:00:40 to 0:00:44, "
             "so a kill there may be missing",),
        )

    def test_two_rows_with_the_same_names_on_screen_together_need_no_notice(self):
        scene = Scene(("Alpha", "Charlie", 40_000, 44_900, 0), ("Alpha", "Charlie", 41_300, 46_200, 0))
        self.assertEqual(len(scene.starts()), 2)
        self.assertEqual(scene.unknowns, ())

    def test_a_kill_whose_row_cannot_be_traced_says_that_its_time_can_be_late(self):
        scene = Scene(("Alpha", "Charlie", 40_500, 45_500, 43_000), bands=False, joined=True)
        self.assertEqual(scene.starts(), [("Alpha", "Charlie", 43_600)])
        self.assertEqual(
            scene.unknowns,
            ("Ascent round 1: the first moment of a killfeed row could not be found, so these times can be "
             "up to 5 seconds late: Alpha killing Charlie at 0:00:43.600",),
        )

    def test_a_row_that_is_read_late_or_lost_for_a_moment_needs_no_notice(self):
        row = ("Alpha", "Charlie", 40_000, 45_000, 40_700)
        scene = Scene(row, missed={(row, ms) for ms in range(42_000, 45_000)})
        self.assertStarts(scene, Charlie=40_000)
        self.assertEqual(scene.unknowns, ())


class ScoreboardReturnTests(unittest.TestCase):
    """The scoreboard of a round the app read itself is away from 16 to 22 seconds."""

    BACK_MS, END_MS = 22_000, 29_000

    def scene(self, *rows, **options):
        return Scene(*rows, state=machine_read(hide(play(0, [0]), 16, 22)), from_ms=self.BACK_MS, until_ms=self.END_MS, **options)

    def assertNamed(self, scene, killer, victim):
        self.assertTrue(
            any(f"{killer} killing {victim}" in text and "already on screen when the scoreboard came into view" in text
                for text in scene.unknowns),
            scene.unknowns,
        )

    def test_a_row_that_was_already_shown_is_named_although_its_first_frames_match_weakly(self):
        for name, soft in (("first frame", (22_000, 22_100)), ("first two frames", (22_000, 22_200)),
                           ("300 ms later on", (22_200, 22_500))):
            with self.subTest(name=name):
                scene = self.scene(("Alpha", "Charlie", 19_500, 24_400, 22_800), soft=(soft,))
                self.assertEqual(scene.starts(), [])
                self.assertNamed(scene, "Alpha", "Charlie")

    def test_a_named_row_gets_no_second_notice_for_the_time_it_could_not_be_read(self):
        blurred, readable = ((22_000, 24_400),), 24_500
        named = self.scene(("Alpha", "Charlie", 20_500, 25_400, readable), blurred=blurred)
        self.assertEqual(named.starts(), [])
        self.assertNamed(named, "Alpha", "Charlie")
        self.assertEqual(len(named.unknowns), 2, named.unknowns)
        self.assertIn("no kills were read that can be counted", named.unknowns[0])
        # A row below it that is never read still gets its notice.
        both = self.scene(("Alpha", "Charlie", 21_500, 26_400, readable), ("Bravo", "Delta", 21_500, 26_400, 99_000), blurred=blurred)
        self.assertEqual(both.starts(), [])
        self.assertNamed(both, "Alpha", "Charlie")
        self.assertEqual(len(both.unknowns), 3, both.unknowns)
        self.assertIn("could not be read from 0:00:24 to 0:00:26", both.unknowns[1])

    def test_a_row_that_appears_right_after_the_return_keeps_its_time(self):
        for soft in ((), ((22_400, 22_600),)):
            with self.subTest(soft=soft):
                scene = self.scene(("Alpha", "Charlie", 22_300, 27_200, 0), soft=soft)
                (_killer, _victim, start_ms), = scene.starts()
                self.assertLessEqual(abs(start_ms - 22_300), NEAR_MS)
                self.assertEqual(scene.unknowns, ())

    def test_any_weak_stretch_leaves_no_wrong_time_and_no_silent_loss(self):
        for seed in range(60):
            rng = random.Random(seed)
            onset = rng.randrange(18_500, 25_000, 100)
            readable = max(onset, self.BACK_MS) + rng.randrange(0, 1_600, 100)
            begin = rng.randrange(self.BACK_MS, 24_000, 100)
            soft = begin, begin + rng.randrange(100, 900, 100)
            sampled = next(value for value in range(self.BACK_MS, self.END_MS, STEP_MS) if value >= readable)
            if sampled >= onset + 4_900:
                continue
            with self.subTest(seed=seed, onset=onset, readable=readable, soft=soft):
                scene = self.scene(("Alpha", "Charlie", onset, onset + 4_900, readable), soft=(soft,))
                found = scene.starts()
                if not found:
                    self.assertLessEqual(onset, max(self.BACK_MS, soft[1]))
                    self.assertNamed(scene, "Alpha", "Charlie")
                    continue
                (_killer, _victim, start_ms), = found
                self.assertGreaterEqual(onset, self.BACK_MS)
                if soft[0] <= sampled < soft[1]:
                    # The picture to look for is itself weak, so clear frames before it match weakly too.
                    self.assertTrue(onset <= start_ms <= sampled, start_ms)
                elif soft[0] <= onset < soft[1]:
                    self.assertTrue(onset <= start_ms <= soft[1], start_ms)
                else:
                    self.assertLessEqual(abs(start_ms - onset), NEAR_MS)


if __name__ == "__main__":
    unittest.main()
