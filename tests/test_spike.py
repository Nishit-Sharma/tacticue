"""The Spike reader on drawn pictures with stubbed text recognition, and the facts it gives for each round."""

from __future__ import annotations

import json
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from backend import screen_readings
from wayfinder.extraction import spike
from wayfinder.extraction.contract import Frame
from wayfinder.extraction.hud import HUDSignal
from wayfinder.extraction.killfeed import OCRBox, RosterPlayer, TeamRole, _UnreadableOCR
from wayfinder.extraction.spike import NotRead, SpikeReader, SpikeReading, SpikeReadings
from wayfinder.rounds import ConfidenceState, OfficialRound, RoundSide


LEAGUE, CHINA_2026 = "vct-scoreboard-2025-league", "vct-scoreboard-2026-china"
RED, WHITE, YELLOW, PALE = (90, 70, 235), (245, 245, 245), (25, 165, 200), (175, 228, 228)
SITES = {"A": (350.0, 160.0), "B": (110.0, 140.0)}
PLAYERS = tuple(RosterPlayer(name, TeamRole.TARGET) for name in ("Paper Tiger", "Zed", "KRÜger"))


class Picture:
    def __init__(self, height=1080):
        self.pixels = np.full((1080, 1920, 3), (70, 60, 50), np.uint8)
        self.pixels[20:80, 900:1020] = (30, 22, 16)
        self.height = height

    def spike(self, color=RED, x=930, y=26, size=1.0):
        """A triangle on its tip with a ring around a hexagon, as the broadcasts show it."""

        def shape(points, paint):
            cv2.fillPoly(self.pixels, [np.int32([(x + a * size, y + b * size) for a, b in points])], paint, cv2.LINE_AA)

        behind = (30, 22, 16)
        middle = round(x + 30 * size), round(y + 21 * size)
        shape([(4, 0), (56, 0), (60, 7), (33, 57), (27, 57), (0, 7)], color)
        for end in ((30, 0), (14, 31), (46, 31)):
            cv2.line(self.pixels, middle, (round(x + end[0] * size), round(y + end[1] * size)), behind, 2)
        cv2.circle(self.pixels, middle, round(15 * size), behind, -1, cv2.LINE_AA)
        cv2.circle(self.pixels, middle, round(9 * size), color, -1, cv2.LINE_AA)
        cv2.circle(self.pixels, middle, round(5 * size), behind, -1, cv2.LINE_AA)
        for a, b in ((10, 9), (50, 9), (30, 45)):
            shape([(a, b - 5), (a - 5, b + 4), (a + 5, b + 4)], behind)
        return self

    def clock(self, color):
        cv2.putText(self.pixels, "12.34", (924, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        return self

    def bar(self, filled):
        self.pixels[183:202, 834:1086] = (45, 45, 45)
        self.pixels[183:202, 834:834 + round(252 * filled)] = PALE
        return self

    def minimap(self, planted=(330, 180), letters=SITES):
        self.pixels[20:440, 20:450] = (120, 120, 120)
        for name, (x, y) in letters.items():
            x, y = int(x), int(y)
            self.pixels[y - 30:y + 30, x - 30:x + 30] = (105, 150, 150)
            cv2.putText(self.pixels, name, (x - 6, y + 6), cv2.FONT_HERSHEY_DUPLEX, 0.6, (55, 75, 75), 2, cv2.LINE_AA)
        if planted:
            x, y = planted
            cv2.fillPoly(self.pixels, [np.int32([(x - 9, y - 8), (x + 9, y - 8), (x, y + 9)])], YELLOW)
        return self

    def past(self, endings, top, *, filled=True, cell=51, left=690):
        """The bar of past rounds: one (row, sign, attackers won) for every round."""

        self.pixels[top - 4:top + 2 * cell + 4, left - 140:left + 14 * cell] = (30, 22, 16)
        for index, (row, name, attackers) in enumerate(endings):
            x, y, color = left + index * cell, top + row * cell, RED if attackers else (176, 209, 46)
            if filled:
                self.pixels[y:y + cell - 1, x:x + cell - 1] = (57, 47, 120) if attackers else (105, 120, 35)
            self.sign(name, x + cell / 2, y + cell / 2, WHITE if filled else color)
        return self

    def sign(self, name, x, y, color):
        def shape(*points):
            cv2.fillPoly(self.pixels, [np.int32([(round(x + a), round(y + b)) for a, b in points])], color, cv2.LINE_AA)

        x, y = round(x), round(y)
        if name == "elimination":
            cv2.circle(self.pixels, (x, y), 7, color, 2, cv2.LINE_AA)
            for a in (8, -8):
                cv2.line(self.pixels, (x - a, y - 8), (x + a, y + 8), color, 2, cv2.LINE_AA)
        elif name == "defuse":
            for a in (1, -1):
                shape((a * 1.5, -10), (a * 5, -6), (a * 4, 0), (a * 8, 9), (a * 5, 9), (0, 2), (-a * 2, 0), (a * 2, -4))
        elif name == "detonation":
            shape((0, -10), (3, -2), (6, -4), (9, -1), (8, 7), (4, 8), (0, 1), (-4, 8), (-8, 7), (-9, -1), (-6, -4), (-3, -2))
        elif name == "time":
            shape((0, -2), (8, 9), (-8, 9))
            cv2.polylines(self.pixels, [np.int32([(x - 7, y - 9), (x + 7, y - 9), (x, y)])], True, color, 2, cv2.LINE_AA)

    def frame(self, time_ms=5_000):
        width = self.height * 16 // 9
        pixels = cv2.resize(self.pixels, (width, self.height), interpolation=cv2.INTER_AREA)
        return Frame("x", time_ms, 1, width, self.height, pixels)


def text(clock="", banner=""):
    def ocr(pixels, *_language):
        shown = banner if pixels.shape[1] == 512 else clock
        return (OCRBox(shown, 0.9, 0.1, 0.1, 0.5, 0.5),) if shown else ()
    return ocr


def look(picture, clock="", banner="", layout=LEAGUE):
    return SpikeReader(layout, ocr=text(clock, banner)).read(picture.frame(), 5_000)


class SpikeReaderTest(unittest.TestCase):
    def test_sees_the_planted_spike_on_every_known_board_and_size(self):
        for layout, x, y, size in (
            ("vct-emea-2025-stage2-mapfeed-1080p", 930, 26, 1), (LEAGUE, 930, 26, 1),
            ("vct-scoreboard-2025-champions", 930, 30, 1), ("vct-scoreboard-2025-china", 930, 25, 1),
            (CHINA_2026, 936, 24, 0.8),
        ):
            for height in (1080, 720):
                with self.subTest(layout=layout, height=height):
                    self.assertEqual("spike", look(Picture(height).spike(x=x, y=y, size=size), layout=layout).clock)

    def test_the_clock_or_a_spike_that_is_not_planted_is_no_planted_spike(self):
        for name, picture, expected in (
            ("white Spike of the carrier below the clock", Picture().spike(WHITE, y=92), "1:05"),
            ("white Spike in the clock's place", Picture().spike(WHITE), ""),
            ("white Spike with a tint of red", Picture().spike((225, 225, 245)), ""),
            ("red clock", Picture().clock((20, 10, 220)), "12.34"),
            ("red block", Picture(), ""),
        ):
            if name == "red block":
                picture.pixels[26:80, 930:990] = RED
            with self.subTest(name):
                self.assertNotEqual("spike", look(picture, clock=expected).clock)

    def test_tells_the_three_clocks_apart(self):
        for color, shown, expected in (
            (WHITE, "1:05", ("running", 65.0)), (WHITE, "0:06", ("running", 6.0)),
            ((20, 10, 220), "12.34", ("low", 12.34)), (WHITE, "07.76", ("stopped", 7.76)),
            (WHITE, "7.76", (None, None)), (WHITE, "1:75", (None, None)), (WHITE, "", (None, None)),
        ):
            with self.subTest(shown=shown, color=color):
                row = look(Picture().clock(color), clock=shown)
                self.assertEqual(expected, (row.clock, row.seconds))

    def test_reads_who_plants_only_beside_its_bar(self):
        row = look(Picture().clock(WHITE).bar(0.25), "0:40", "FNC Zed PLANTING")
        self.assertEqual(("planting", "FNC Zed PLANTING"), (row.doing, row.banner))
        self.assertAlmostEqual(0.25, row.filled, delta=0.02)
        self.assertEqual("planting", look(Picture().bar(1.0), "0:40", "BLG Zed正在部署", CHINA_2026).doing)
        self.assertIsNone(look(Picture().spike().bar(0.5), "", "FNC Zed DEFUSING").doing)
        self.assertIsNone(look(Picture(), "0:40", "FNC Zed PLANTING").doing)
        self.assertIsNone(look(Picture().bar(0.5), "0:40", "SPIKE CARRIER KILLED").doing)

    def test_finds_the_planted_spike_and_the_letters_on_the_minimap(self):
        for height in (1080, 720):
            row = look(Picture(height).spike().minimap())
            with self.subTest(height=height):
                self.assertEqual({"A", "B"}, set(row.sites))
                for name, place in row.sites.items():
                    np.testing.assert_allclose(place, SITES[name], atol=4)
                np.testing.assert_allclose(row.spike_at[0], (330, 180), atol=3)
        self.assertEqual((), look(Picture().spike().minimap(planted=None)).spike_at)

    def test_reads_the_newest_sign_of_the_bar_of_past_rounds(self):
        known = (("elimination", True), ("elimination", False), ("defuse", False), ("detonation", True), ("time", False))
        for layout, places in ((LEAGUE, {"top": 626}), (CHINA_2026, {"top": 606}),
                               ("vct-scoreboard-2025-champions", {"top": 661, "filled": False, "cell": 36})):
            for name, attackers in known:
                # The round before it was won by the other team in another way.
                before = (1, "defuse", False) if name != "defuse" else (1, "elimination", True)
                for row in (0, 1):
                    endings = (before, (row, name, attackers))
                    with self.subTest(layout=layout, name=name, attackers=attackers, row=row):
                        shown = look(Picture().past(endings, **places), "0:09", layout=layout)
                        self.assertEqual((name, attackers), (shown.past, shown.past_attackers_won))

    def test_an_unclear_or_cut_off_sign_is_no_sign(self):
        for name, picture in (
            ("no bar", Picture()), ("a cell without a sign", Picture().past([(0, None, True)], 626)),
            ("only the edge of a cell", Picture()), ("the whole row in one color", Picture()),
        ):
            if name.startswith("only"):
                picture.pixels[626:676, 530:536] = (57, 47, 120)
            if name.startswith("the whole"):
                picture.pixels[600:740, 500:1450] = (57, 47, 120)
            with self.subTest(name):
                self.assertIsNone(look(picture, "0:09").past)

    def test_a_failed_text_recognition_is_said_and_never_a_value(self):
        def fails(*_):
            raise _UnreadableOCR("no")
        row = SpikeReader(LEAGUE, ocr=fails).read(Picture().clock(WHITE).frame(), 5_000)
        self.assertEqual((None, None, True), (row.clock, row.doing, row.text_failed))
        joined = spike.join_readings((HUDSignal(5_000, overlay_present=True),), (row,))
        self.assertTrue(joined.text_failed)

    def test_a_picture_without_room_for_the_places_shows_nothing(self):
        for width, height in ((608, 1080), (1080, 1080), (256, 144), (40, 20)):
            pixels = cv2.resize(Picture().spike().minimap().bar(0.5).pixels, (width, height))
            with self.subTest(width=width, height=height):
                row = SpikeReader(LEAGUE, ocr=text("1:05")).read(Frame("x", 5_000, 1, width, height, pixels), 5_000)
                self.assertEqual(SpikeReading(5_000), row)


def board(time_ms, seconds=None, score=(0, 0), shown=True):
    if not shown:
        return HUDSignal(time_ms, overlay_present=False)
    return HUDSignal(time_ms, overlay_present=True, timer_seconds=seconds, left_score=score[0], right_score=score[1])


class ReadingTimesTest(unittest.TestCase):
    def test_only_boards_without_a_clock_are_read_and_replays_never(self):
        rows = [board(0, 50), board(1_000), board(2_000, shown=False), HUDSignal(3_000)]
        self.assertEqual((1_000,), spike.times_to_read(rows))

    def test_a_few_pictures_of_every_buy_phase_are_read_for_the_bar_of_past_rounds(self):
        rows = [board(at * 1_000, 40 - at) for at in range(40)] + [board(at * 1_000, 140 - at) for at in range(41, 60)]
        times = spike.times_to_read(rows)
        self.assertEqual(4, len(times))
        self.assertLess(max(times), 40_000)

    def test_a_clock_that_the_scoreboard_reader_read_is_not_lost(self):
        joined = spike.join_readings([board(0, 20)], [SpikeReading(0, past="defuse", past_attackers_won=False)])
        self.assertEqual(("running", 20.0, "defuse"),
                         (joined.readings[0].clock, joined.readings[0].seconds, joined.readings[0].past))
        # During play nothing is a bar of past rounds.
        joined = spike.join_readings([board(0, 90)], [SpikeReading(0, past="defuse", past_attackers_won=False)])
        self.assertIsNone(joined.readings[0].past)

    def test_looks_closer_at_a_plant_its_banner_and_the_end(self):
        rows = [SpikeReading(time_ms, "running", 60.0) for time_ms in range(0, 10_000, 1_000)]
        rows += [SpikeReading(time_ms, "spike") for time_ms in (10_000, 11_000)] + [SpikeReading(12_000, "running", 6.0)]
        times = spike.closer_times(rows)
        for wanted in (5_400, 7_400, 9_200, 9_400, 9_600, 9_800, 11_200, 11_800):
            self.assertIn(wanted, times)
        self.assertFalse(set(times) & {row.time_ms for row in rows})
        self.assertFalse([time for time in times if time < 5_000 or 10_000 < time < 11_000])

    def test_no_closer_picture_is_read_beside_a_moment_without_the_board(self):
        # A replay runs from 6 to 9 s. It shows the clock of an earlier moment.
        rows = [board(at * 1_000, 60 - at) if at < 6 else board(at * 1_000, shown=False) if at < 9 else board(at * 1_000)
                for at in range(12)]
        asked = []

        def visit(_source, plan, visitor, **_):
            for time_ms in plan.timestamps_ms:
                asked.append(time_ms)
                visitor(SimpleNamespace(timestamp_ms=time_ms))

        with mock.patch.object(spike, "visit_selective", visit), mock.patch.object(
                SpikeReader, "read", lambda _self, _picture, time_ms: SpikeReading(time_ms, "spike")):
            read = spike.read_spikes("x", source_sha256="x", layout_id=LEAGUE, scoreboard=rows, ocr=text())
        self.assertFalse([time_ms for time_ms in asked if 5_000 < time_ms < 9_000])
        self.assertTrue([time_ms for time_ms in asked if 4_000 <= time_ms < 5_000])
        self.assertEqual((NotRead(6_000, 8_000, "not_shown"),), read.not_read)

    def test_an_unknown_screen_layout_is_said_and_not_an_error(self):
        read = spike.read_spikes("x", source_sha256="x", layout_id="some-other-board",
                                 scoreboard=[board(0, 60), board(1_000, 59), board(90_000)], ocr=text())
        self.assertEqual(((), (NotRead(0, 1_000, "not_read"), NotRead(90_000, 90_000, "not_read"))),
                         (read.readings, read.not_read))
        self.assertEqual((spike.CANNOT_READ,), read.doubts)
        self.assertFalse(read.text_failed)
        self.assertEqual(read, SpikeReadings.from_dict(json.loads(json.dumps(read.to_dict()))))

    def test_only_moments_that_follow_each_other_are_missing_together(self):
        rows = [board(0, 60), board(1_000, shown=False), board(2_000, shown=False), board(600_000, shown=False)]
        self.assertEqual((NotRead(1_000, 2_000, "not_shown"), NotRead(600_000, 600_000, "not_shown")),
                         spike.join_readings(rows, ()).not_read)

    def test_keeps_what_could_not_be_read_with_its_reason(self):
        rows = [board(0, 60), board(1_000, shown=False), board(2_000, shown=False), board(3_000), HUDSignal(4_000)]
        joined = spike.join_readings(rows, [SpikeReading(3_000)])
        self.assertEqual((NotRead(1_000, 2_000, "not_shown"), NotRead(3_000, 4_000, "unclear")), joined.not_read)
        self.assertEqual(joined, SpikeReadings.from_dict(json.loads(json.dumps(joined.to_dict()))))
        self.assertFalse(joined.text_failed)

    def test_tells_live_play_from_the_buy_phase_and_the_seconds_after_a_round(self):
        rows = [board(0, 20), board(1_000, 99), board(2_000, 10), board(3_000), board(4_000, 6, (1, 0)),
                board(5_000, None, (1, 0)), board(9_000, 30, (1, 0)), board(39_000, 99, (1, 0))]
        joined = spike.join_readings(rows, [SpikeReading(3_000, "spike"), SpikeReading(5_000, "spike")])
        self.assertEqual(["buy", "live", "live", "live", "after_round", "after_round", "buy", "live"],
                         [row.phase for row in joined.readings])
        # The next round can come back into view only a few seconds before it starts.
        short = spike.join_readings(
            [board(0, 51), board(1_000, 50), board(2_000, 6, (1, 0)), board(20_000, 5, (1, 0))], ())
        self.assertEqual(["live", "live", "after_round", "buy"], [row.phase for row in short.readings])
        misread = spike.join_readings([board(0, 50), board(1_000, 40, (0, 7)), board(2_000, 39), board(3_000, 38)], ())
        self.assertEqual({"live"}, {row.phase for row in misread.readings})
        # A recording can start in the middle of a round.
        late = spike.join_readings([board(0, 30), board(1_000)], [SpikeReading(1_000, "low", 14.5)])
        self.assertEqual(["buy", "live"], [row.phase for row in late.readings])


class Round:
    """One round of a made up recording, read every 200 ms: 100 seconds on the clock from 100 000 ms on.

    The score changes `score_late_s` after the end.
    """

    START = 100_000

    def __init__(self, end_s, *, plant_s=None, attackers_won=True, hidden=(), after="running", end_shown=True, sites=SITES,
                 spike_at=(330.0, 180.0), banner="TIG Zed PLANTING", fuse_left=None, score_late_s=0):
        over_ms = self.START + round(end_s * 1_000)
        self.end_ms = over_ms + round(score_late_s * 1_000)
        plant_ms = None if plant_s is None else self.START + round(plant_s * 1_000)
        rows, lost = [], []
        for time_ms in range(self.START, self.end_ms + 8_000, 200):
            played = time_ms < over_ms
            phase = "live" if time_ms < self.end_ms else "after_round"
            if any(self.START + a * 1_000 <= time_ms < self.START + b * 1_000 for a, b in hidden):
                lost.append(NotRead(time_ms, time_ms, "not_shown"))
                continue
            left = 100 - (time_ms - self.START) / 1_000
            planted = plant_ms is not None and time_ms >= plant_ms
            if planted and (played or after == "spike"):
                row = SpikeReading(time_ms, "spike", spike_at=(spike_at,) if spike_at else (), sites=sites)
            elif not played and after == "stopped":
                row = SpikeReading(time_ms, "stopped", fuse_left)
            elif not played:
                row = SpikeReading(time_ms, "running", float(max(0, 6 - (time_ms - over_ms) // 1_000)))
            else:
                row = SpikeReading(time_ms, "running" if left > 15 else "low", float(int(left)) if left > 15 else left)
                if plant_ms is not None and banner and plant_ms - 4_000 < time_ms:
                    row = SpikeReading(time_ms, row.clock, row.seconds, "planting", banner,
                                       1 - (plant_ms - time_ms) / 4_000)
            rows.append(spike.replace(row, phase=phase))
        self.readings = SpikeReadings(tuple(rows), tuple(lost))
        self.row = OfficialRound(
            1, self.START - 30_000, self.end_ms + 5_000, self.START, self.end_ms if end_shown else None, (0, 0), (1, 0),
            RoundSide.ATTACK, None if attackers_won is None else "TIG" if attackers_won else "OTH", None,
            ConfidenceState.OBSERVED, (), (), (), (), machine_read=True, live_play_ms=self.START,
        )

    def change(self, rule):
        """Replace readings: `rule` gives the changed values of one, or nothing."""

        self.readings = spike.replace(self.readings, readings=tuple(
            spike.replace(row, **(rule(row) or {})) for row in self.readings.readings))
        return self

    def then_shows(self, *signs):
        """Add a next round with these signs in its buy phase, as (ending, attackers won)."""

        start = self.end_ms + 9_000
        self.readings = spike.replace(self.readings, readings=self.readings.readings + tuple(
            SpikeReading(start + at * 1_000, "running", 20.0 - at, past=name, past_attackers_won=attackers, phase="buy")
            for at, (name, attackers) in enumerate(signs)))
        self.following = [spike.replace(self.row, number=2, start_ms=start, live_start_ms=start + 20_000,
                                        live_play_ms=start + 20_000, resolution_ms=None, end_ms=start + 30_000)]
        return self

    following, players, site_count = (), PLAYERS, 2

    def facts(self, **changed):
        rows = [spike.replace(self.row, **changed), *self.following]
        return spike.facts(self.readings, rows, self.players, target="TIG", site_count=self.site_count)[0]


class SpikeFactsTest(unittest.TestCase):
    def values(self, facts):
        return tuple(getattr(facts, name).value for name in ("planted", "plant_ms", "site", "planter", "ending"))

    def test_every_ending_after_a_plant(self):
        for name, round_, expected in (
            ("attackers win by elimination and the Spike stays on screen",
             Round(60, plant_s=30, after="spike"), "elimination"),
            ("it explodes after 45 seconds", Round(75, plant_s=30), "detonation"),
            ("defended by a defuse", Round(60, plant_s=30, attackers_won=False, after="stopped", fuse_left=15.0), "defuse"),
            ("it explodes during a defuse, and the time still needed stays",
             Round(75, plant_s=30, after="stopped", fuse_left=1.33), "detonation"),
        ):
            with self.subTest(name):
                self.assertEqual((True, 130_000, "A", "Zed", expected), self.values(round_.facts()))

    def test_every_ending_without_a_plant(self):
        for end_s, attackers_won, expected in ((40, True, "elimination"), (40, False, "elimination"), (100, False, "time"),
                                               (99.4, False, None)):
            with self.subTest(end_s=end_s, attackers_won=attackers_won):
                self.assertEqual((False, None, None, None, expected),
                                 self.values(Round(end_s, attackers_won=attackers_won).facts()))

    def test_each_fact_names_a_picture_that_was_read(self):
        round_ = Round(75, plant_s=30)
        facts = round_.facts()
        times = {row.time_ms for row in round_.readings.readings}
        for name in ("planted", "plant_ms", "site", "planter", "ending"):
            self.assertIn(getattr(facts, name).picture_ms, times, name)

    def test_a_plant_after_the_end_does_not_count(self):
        self.assertEqual((False, None, None, None, "elimination"),
                         self.values(Round(40, plant_s=41, after="spike", attackers_won=False).facts()))

    def test_a_round_that_goes_on_after_an_end_that_a_person_moved_is_unclear(self):
        for name, round_, end_ms, expected in (
            ("its clock, and then a plant", Round(60, plant_s=30, after="spike"), 129_000, (None,) * 5),
            ("its clock", Round(60), 150_000, (None,) * 5),
            # An explosion, moved to where the Spike still lay.
            ("its Spike", Round(75, plant_s=30), 173_800, (True, 130_000, "A", "Zed", None)),
            ("its Spike, long before", Round(75, plant_s=30), 150_000, (True, 130_000, "A", "Zed", None)),
        ):
            with self.subTest(name):
                facts = round_.facts(resolution_ms=end_ms)
                self.assertEqual((expected, "unclear"), (self.values(facts), facts.ending.why))
        # The Spike comes only after the new score, and the clock was still there just after the saved end.
        late = Round(40, plant_s=39.2, after="spike").change(
            lambda row: {"clock": None} if 139_200 <= row.time_ms < 140_400 else None)
        self.assertEqual((None,) * 5, self.values(late.facts(resolution_ms=138_900)))
        # The picture with the new score can still show the clock, and the last hundredths can turn white.
        self.assertEqual("elimination", Round(40).change(
            lambda row: {"clock": "running", "seconds": 60.0, "phase": "live"} if row.time_ms == 140_000 else None
        ).facts().ending.value)
        white = Round(88, attackers_won=False).change(lambda row: {"clock": "stopped"} if row.time_ms == 187_800 else None)
        self.assertEqual((False, "elimination"), (white.facts().planted.value, white.facts().ending.value))

    def test_an_end_that_no_picture_shows_leaves_the_round_unknown(self):
        for name, round_, why in (
            ("nothing was recorded after it", Round(40, hidden=[(40, 60)]), "not_read"),
            ("the next clock came 20 seconds later", Round(40, hidden=[(40, 60)]), "not_read"),
            ("the clock was not read for a while before it", Round(40).change(
                lambda row: {"clock": None} if 136_000 <= row.time_ms < 140_000 else None), "not_read"),
            ("the board was away around it", Round(40, hidden=[(39.8, 42)]), "not_shown"),
        ):
            if name.startswith("nothing") or name.startswith("the next"):
                round_.readings = spike.replace(round_.readings, not_read=())
            if name.startswith("the next"):
                round_.readings = spike.replace(round_.readings, readings=(
                    *round_.readings.readings, SpikeReading(160_000, "running", 20.0, phase="buy")))
            with self.subTest(name):
                self.assertEqual(((None,) * 5, why), (self.values(round_.facts()), round_.facts().planted.why))

    def test_a_plant_and_an_end_among_missing_pictures_are_unknown_whatever_the_reason(self):
        def missing(round_, until_ms, why, failed=False):
            """No picture from 139 600 ms on. `failed` keeps the pictures, but their text could not be read."""

            gone = [row.time_ms for row in round_.readings.readings if 139_600 <= row.time_ms < until_ms]
            rows = [row for row in round_.readings.readings if row.time_ms not in gone]
            if failed:
                rows += [SpikeReading(at, phase="live", text_failed=True) for at in gone]
            round_.readings = SpikeReadings(tuple(sorted(rows, key=lambda row: row.time_ms)),
                                            tuple(NotRead(at, at, why) for at in gone if why))
            return round_.facts()

        for why, failed in (("not_shown", False), ("unclear", False), ("text_failed", False), ("text_failed", True),
                            (None, False)):
            with self.subTest(why=why, failed=failed):
                # The Spike lay from 139.6 s on, and the pictures come back with the countdown.
                facts = missing(Round(40, plant_s=39.6), 143_000, why, failed)
                self.assertEqual(((None,) * 5, why or "not_read"), (self.values(facts), facts.planted.why))
        # In a single unread second there is no room for a plant.
        for why, failed in (("unclear", False), ("text_failed", True), (None, False)):
            with self.subTest("one second", why=why, failed=failed):
                self.assertEqual((False, None, None, None, "elimination"),
                                 self.values(missing(Round(40), 140_600, why, failed)))

    def test_a_recording_that_skips_the_end_of_a_round_leaves_it_unknown(self):
        def skips(round_, first):
            return round_.change(lambda row: {"clock": "running", "seconds": float(first - (row.time_ms - round_.end_ms) // 1_000)}
                                 if row.phase == "after_round" else None).facts()

        # The countdown after a round starts at seven seconds, and the next buy phase only after it.
        for first in (30, 3):
            with self.subTest(first=first):
                self.assertEqual((None,) * 5, self.values(skips(Round(40), first)))
                planted = skips(Round(50, plant_s=30), first)
                self.assertEqual((True, 130_000, None), (planted.planted.value, planted.plant_ms.value, planted.ending.value))
        # The Spike explodes, though too little of its 45 seconds was recorded. The score can change just before that.
        self.assertIsNone(Round(63, plant_s=30).facts().ending.value)
        late = Round(63, plant_s=30).change(lambda row: {"clock": "spike", "seconds": None}
                                            if 163_000 <= row.time_ms < 163_400 else None)
        self.assertIsNone(late.facts().ending.value)
        # No picture after the end shows the Spike.
        self.assertIsNone(Round(50, plant_s=30, hidden=[(50, 70)]).facts().ending.value)
        # A clock that stands still is what a defuse leaves, so a plant was missed.
        planted = Round(40, attackers_won=False, after="stopped", fuse_left=20.0).facts().planted
        self.assertEqual((None, "unclear"), (planted.value, planted.why))

    def test_a_plant_just_before_an_end_that_is_not_shown_is_unclear(self):
        facts = Round(40, plant_s=39.6, after="spike", end_shown=False).change(
            lambda row: {"clock": None} if 139_600 <= row.time_ms < 140_600
            else {"clock": "running", "seconds": float(6 - (row.time_ms - 140_000) // 1_000)}
            if 143_000 <= row.time_ms < 146_000 else None).facts()
        self.assertEqual((None, "unclear"), (facts.planted.value, facts.planted.why))

    def test_a_spike_that_vanishes_with_the_end_is_an_explosion_only_when_the_plant_fits(self):
        facts = Round(60, plant_s=30, hidden=[(25, 40)]).facts()
        self.assertEqual((True, None, None), (facts.planted.value, facts.plant_ms.value, facts.ending.value))
        self.assertIsNone(Round(73.8, plant_s=30).facts().ending.value)

    def test_a_defuse_needs_a_spike_that_did_not_explode_or_stay(self):
        for name, round_ in (
            ("it exploded", Round(75, plant_s=30)), ("it stays", Round(60, plant_s=30, after="spike")),
            ("it exploded during a defuse", Round(75, plant_s=30, after="stopped", fuse_left=1.33)),
            ("it exploded, and the plant is hidden", Round(75, plant_s=30, hidden=[(25, 40)])),
        ):
            with self.subTest(name):
                facts = round_.facts(winner="OTH")
                self.assertEqual((True, None, "unclear"), (facts.planted.value, facts.ending.value, facts.ending.why))
        for left in (15.0, 0.4):
            defused = Round(75 - left, plant_s=30, attackers_won=False, after="stopped", fuse_left=left)
            self.assertEqual("defuse", defused.facts().ending.value)

    def test_a_round_whose_number_does_not_follow_says_nothing_about_this_one(self):
        round_ = Round(40, hidden=[(30, 48)], end_shown=False, attackers_won=False).then_shows(*[("defuse", False)] * 2)
        self.assertEqual("defuse", round_.facts().ending.value)
        round_.following = [spike.replace(round_.following[0], number=3)]
        self.assertEqual((None,) * 5, self.values(round_.facts()))

    def test_the_plant_is_when_the_clock_goes_though_the_spike_is_recognized_later(self):
        for until in (130_600, 131_200):
            pale = Round(60, plant_s=30, after="spike").change(
                lambda row: {"clock": None, "doing": None} if 130_000 <= row.time_ms < until else {"doing": None}).facts()
            self.assertEqual((130_000, until), (pale.plant_ms.value, pale.plant_ms.picture_ms))

    def test_a_spike_that_is_recognized_late_needs_the_bar_that_filled_up_as_the_clock_went(self):
        def late(**changed):
            return Round(60, plant_s=30, after="spike", **changed).change(
                lambda row: {"clock": None} if 130_000 <= row.time_ms < 131_800 else None)

        facts = late().facts()
        self.assertEqual((130_000, 131_800, "Zed"), (facts.plant_ms.value, facts.plant_ms.picture_ms, facts.planter.value))
        # A plant given up a while before does not count against it.
        twice = late().change(lambda row: {"doing": "planting", "banner": "TIG Zed PLANTING", "filled": 0.2}
                              if 118_000 < row.time_ms < 119_000 else None)
        self.assertEqual(130_000, twice.facts().plant_ms.value)
        for name, round_ in (
            ("no bar", late(banner=None)),
            ("the bar was not full yet", late().change(lambda row: {"filled": row.filled / 2} if row.filled else None)),
            ("the bar went long before", late().change(
                lambda row: {"doing": None, "filled": None} if row.time_ms > 128_000 else None)),
            ("a single picture of the bar", late().change(
                lambda row: {"doing": None, "filled": None} if row.time_ms != 129_800 else None)),
            ("something else in the clock's place", late().change(
                lambda row: {"clock": "stopped", "seconds": 15.0} if row.time_ms == 131_000 else None)),
            ("the board was away in between", late(hidden=[(30.2, 31.8)])),
        ):
            with self.subTest(name):
                self.assertEqual((True, None), (round_.facts().planted.value, round_.facts().plant_ms.value))

    def test_the_countdown_after_a_round_is_not_the_time_left(self):
        for end_s, end_shown, expected in ((100, True, "time"), (87.2, True, "elimination"), (87.2, False, "elimination"),
                                           (60, False, "elimination"), (100, False, "time")):
            for score_late_s in (0, 0.6, 1.4):
                with self.subTest(end_s=end_s, end_shown=end_shown, score_late_s=score_late_s):
                    # This is the last round of its map, so no bar of past rounds follows.
                    round_ = Round(end_s, attackers_won=False, end_shown=end_shown, score_late_s=score_late_s)
                    self.assertEqual((False, None, None, None, expected), self.values(round_.facts()))
        # Near its end the last clock was not read. The countdown still tells that the time ran out.
        late = Round(100, attackers_won=False, score_late_s=0.6).change(
            lambda row: {"clock": None, "seconds": None} if 199_200 <= row.time_ms < 200_000 else None)
        self.assertEqual("time", late.facts().ending.value)
        # The countdown runs in step with the last seven seconds of a round.
        self.assertEqual("elimination", Round(93.2, attackers_won=False, score_late_s=6.6).facts().ending.value)
        # A countdown that starts before the new score does not hide a plant or an explosion.
        self.assertEqual((True, 130_000, "A", "Zed", "detonation"),
                         self.values(Round(75, plant_s=30, score_late_s=0.6).facts()))

    def test_a_win_whose_end_only_the_countdown_shows_names_a_picture(self):
        ending = Round(40, end_shown=False, score_late_s=0.6).facts().ending
        self.assertEqual(("elimination", 139_800), (ending.value, ending.picture_ms))

    def test_a_win_just_before_the_time_ran_out_is_not_a_win_by_time(self):
        # The score comes late, and nothing shows when in the last second the round was over.
        round_ = Round(99.2, attackers_won=False, score_late_s=0.6).change(
            lambda row: {"clock": None, "seconds": None} if 199_200 <= row.time_ms < 206_200 else None)
        self.assertEqual((False, None), (round_.facts().planted.value, round_.facts().ending.value))

    def test_a_countdown_that_starts_after_the_new_score_does_not_move_the_end(self):
        for end_s, expected in ((98.6, "elimination"), (99.2, None)):
            round_ = Round(end_s, attackers_won=False)
            round_.change(lambda row: {
                "clock": "running" if row.time_ms >= round_.end_ms + 800 else None,
                "seconds": float(max(0, 6 - (row.time_ms - round_.end_ms - 800) // 1_000)),
            } if row.phase == "after_round" else None)
            with self.subTest(end_s=end_s):
                self.assertEqual((False, expected), (round_.facts().planted.value, round_.facts().ending.value))

    def test_a_clock_that_stands_still_is_no_countdown(self):
        round_ = Round(40, attackers_won=False, end_shown=False).change(
            lambda row: {"seconds": 6.0} if row.phase == "after_round" else None)
        self.assertEqual((None,) * 5, self.values(round_.facts()))

    def test_hundredths_say_how_much_time_was_left(self):
        # Minutes and seconds change up to half a second early on some broadcasts.
        early = Round(98.9, attackers_won=False).change(
            lambda row: {"seconds": float(int(99.6 - (row.time_ms - 100_000) / 1_000))}
            if row.phase == "live" and row.clock == "running" else None)
        self.assertEqual("elimination", early.facts().ending.value)

    def test_a_countdown_seen_once_or_without_a_new_score_does_not_end_a_round(self):
        for name, gone in (("once", lambda time_ms: time_ms >= 140_800), ("no new score", lambda time_ms: False)):
            round_ = Round(40, attackers_won=False, end_shown=False, score_late_s=0.6).change(
                lambda row: {"clock": None, "seconds": None} if gone(row.time_ms) or 140_000 <= row.time_ms < 140_600
                else {"phase": "live"} if name == "no new score" else None)
            with self.subTest(name):
                self.assertEqual((None,) * 5, self.values(round_.facts()))

    def test_a_clock_out_of_step_with_the_rounds_own_is_another_one(self):
        for name, first in (("the next buy phase", 25.0), ("the next round", 99.0)):
            round_ = Round(60, attackers_won=False, hidden=[(30, 50)]).change(
                lambda row: {"clock": "running", "seconds": float(first - (row.time_ms - 150_000) // 1_000)}
                if 150_000 <= row.time_ms < 160_000 else None)
            with self.subTest(name):
                self.assertEqual((None,) * 5, self.values(round_.facts()))
        # One misread clock never makes it a win by time, not even a last one of 00.20 instead of 12.20.
        lower = Round(88, attackers_won=False).change(lambda row: {"seconds": 0.2} if row.time_ms == 187_800 else None)
        self.assertIn(lower.facts().ending.value, (None, "elimination"))
        misread = Round(40).change(lambda row: {"seconds": 6.0} if row.time_ms == 120_000 else None).facts()
        self.assertEqual((False, "elimination"), (misread.planted.value, misread.ending.value))

    def test_a_clock_that_goes_on_lower_after_a_cut_in_the_recording_is_the_rounds_own(self):
        facts = Round(60, attackers_won=False, end_shown=True).change(
            lambda row: {"seconds": row.seconds - 21} if row.phase == "live" and row.time_ms >= 120_000 else None).facts()
        self.assertEqual((False, "elimination"), (facts.planted.value, facts.ending.value))

    def test_the_time_left_at_a_plant_is_what_the_clock_showed(self):
        def cut(since_ms, seconds=21):
            return lambda row: {"seconds": row.seconds - seconds} if row.clock == "running" and since_ms <= row.time_ms < 150_000 else None

        def paused(row):
            # The clock stands on 1:20 for 20 seconds, and then goes on.
            if row.clock == "running" and 120_000 <= row.time_ms < 150_000:
                return {"seconds": 80.0 if row.time_ms < 140_000 else float(int(80 - (row.time_ms - 140_000) / 1_000))}
            return None

        for name, change, last, left_ms in (
            ("nothing special", lambda row: None, 50.0, 50_000), ("a cut", cut(120_000), 29.0, 29_000),
            ("a cut of one second", cut(149_600, 1), 49.0, 49_000), ("a pause", paused, 70.0, 70_000)):
            with self.subTest(name):
                round_ = Round(80, plant_s=50, after="spike").change(change)
                clocks = [row.seconds for row in round_.readings.readings if row.clock == "running" and row.time_ms < 150_000]
                self.assertEqual(last, clocks[-1])
                facts = round_.facts()
                self.assertEqual(150_000, facts.plant_ms.value)
                self.assertAlmostEqual(left_ms, facts.left_ms, delta=1_000)
        # Only one picture shows the clock after the cut.
        self.assertIsNone(Round(80, plant_s=50, after="spike").change(cut(149_800)).facts().left_ms)

    def test_the_time_left_is_unknown_where_no_clock_was_read_at_a_sure_plant(self):
        defused = {"attackers_won": False, "after": "stopped", "fuse_left": 15.0}
        from_its_end = Round(60, plant_s=30, hidden=[(25, 40)], **defused).facts()
        self.assertEqual((130_000, None), (from_its_end.plant_ms.value, from_its_end.left_ms))
        doubted = Round(60, plant_s=30, **defused).then_shows(*[("elimination", False)] * 2).facts()
        self.assertEqual((True, "planted", None), (doubted.planted.value, doubted.disagreement.about, doubted.left_ms))
        self.assertIsNone(Round(60, plant_s=30, hidden=[(25, 40)], after="spike").facts().left_ms)
        self.assertIsNone(Round(40).facts().left_ms)

    def test_the_time_left_arrives_in_the_report(self):
        row = {"unknowns": []}
        screen_readings._add_spike(row, Round(60, plant_s=30, after="spike").facts(), frozenset())
        self.assertAlmostEqual(70_000, row["spike"]["left_ms"], delta=1_000)

    def test_one_picture_of_the_spike_is_not_enough(self):
        facts = Round(60, plant_s=30, after="spike").change(
            lambda row: {"clock": None} if row.clock == "spike" and row.time_ms != 131_000 else None).facts()
        self.assertEqual((None, "unclear"), (facts.planted.value, facts.planted.why))

    def test_the_site_needs_the_spike_and_the_letters_in_several_pictures(self):
        twice = Round(60, plant_s=30, after="spike").change(
            lambda row: {"spike_at": ()} if row.time_ms > 130_200 else None)
        self.assertEqual("covered", twice.facts().site.why)
        # One picture with a wrong letter beside the Spike does not count.
        odd = Round(60, plant_s=30, after="spike").change(
            lambda row: {"sites": {**SITES, "C": (332.0, 182.0)}} if row.time_ms == 140_000 else None)
        self.assertEqual("A", odd.facts().site.value)
        odd.site_count = 3
        self.assertIsNone(odd.facts().site.value)
        # On a map with two sites, whatever looks like a C is none.
        steady = Round(60, plant_s=30, after="spike", sites={**SITES, "C": (332.0, 182.0)})
        self.assertEqual("A", steady.facts().site.value)
        # The score can change before the saved end. Those pictures show the planted Spike as well.
        late = Round(60, plant_s=30, after="spike").change(
            lambda row: None if 160_000 <= row.time_ms < 160_800 else {"spike_at": ()})
        self.assertEqual("A", late.facts(resolution_ms=161_000).site.value)

    def test_a_hidden_plant_is_timed_by_the_defuse_or_the_explosion(self):
        defuse = Round(60, plant_s=30, hidden=[(25, 40)], attackers_won=False, after="stopped", fuse_left=15.0).facts()
        self.assertEqual((True, 130_000, "defuse"), (defuse.planted.value, defuse.plant_ms.value, defuse.ending.value))
        # The clock left by a cut off defuse does not say when the Spike was planted. The explosion does, once the bar of
        # past rounds shows that it was one.
        for round_ in (Round(75, plant_s=30, hidden=[(25, 40)]),
                       Round(75, plant_s=30, hidden=[(25, 40)], after="stopped", fuse_left=1.4)):
            self.assertEqual((None, None), (round_.facts().plant_ms.value, round_.facts().ending.value))
            facts = round_.then_shows(*[("detonation", True)] * 2).facts()
            self.assertEqual((130_000, "detonation"), (facts.plant_ms.value, facts.ending.value))

    def test_a_hidden_plant_stays_unknown_without_such_a_proof(self):
        facts = Round(60, plant_s=30, hidden=[(25, 40)], after="spike").facts()
        self.assertEqual((True, None, "not_shown"), (facts.planted.value, facts.plant_ms.value, facts.plant_ms.why))
        self.assertEqual((None, "not_shown"), (facts.planter.value, facts.planter.why))
        # A time that does not fit what was seen is a misread clock.
        wrong = Round(60, plant_s=30, hidden=[(25, 40)], attackers_won=False, after="stopped", fuse_left=5.0).facts()
        self.assertIsNone(wrong.plant_ms.value)
        # A win by elimination, with the Spike shown for another second and then the clock of the next buy phase.
        for won, clock in ((True, "running"), (False, "running")):
            left = Round(76, plant_s=30, hidden=[(25, 40)], attackers_won=won, after="spike").change(
                lambda row: {"clock": clock, "seconds": 5.0} if row.time_ms >= 177_000 else None).facts()
            self.assertIsNone(left.plant_ms.value)

    def test_a_hidden_end_leaves_the_round_unknown_unless_the_winner_proves_it(self):
        facts = Round(40, hidden=[(30, 48)], end_shown=False).facts()
        self.assertEqual((None, None, None, None, None), self.values(facts))
        self.assertEqual("not_shown", facts.planted.why)
        self.assertEqual("defuse", Round(60, plant_s=30, hidden=[(50, 68)], end_shown=False,
                                         attackers_won=False).facts().ending.value)
        self.assertIsNone(Round(60, plant_s=30, hidden=[(50, 68)], end_shown=False).facts().ending.value)

    def test_the_bar_of_past_rounds_tells_how_a_hidden_end_was(self):
        def hidden(**changed):
            return Round(40, hidden=[(30, 48)], end_shown=False, **changed)

        defended, attacked = {"attackers_won": False}, {"attackers_won": True}
        for sign, round_, expected in (
            (("elimination", False), hidden(**defended), (False, "elimination")),
            (("time", False), hidden(**defended), (False, "time")),
            (("defuse", False), hidden(**defended), (True, "defuse")),
            (("detonation", True), hidden(**attacked), (True, "detonation")),
            (("elimination", True), hidden(**attacked), (None, "elimination")),
            (("defuse", False), hidden(attackers_won=None), (True, "defuse")),
        ):
            with self.subTest(sign=sign):
                facts = round_.then_shows(sign, sign).facts()
                self.assertEqual(expected, (facts.planted.value, facts.ending.value))
                self.assertIsNone(facts.plant_ms.value)
                self.assertGreater(facts.ending.picture_ms, round_.end_ms)
        for signs in ([("elimination", False)], [("elimination", False), ("defuse", False)], [("detonation", True)] * 2):
            with self.subTest(signs=signs):
                self.assertIsNone(hidden(**defended).then_shows(*signs).facts().ending.value)

    def test_when_the_bar_of_past_rounds_disagrees_only_what_holds_either_way_is_said(self):
        defused = {"attackers_won": False, "after": "stopped", "fuse_left": 15.0}
        hidden = {"hidden": [(25, 40)]}
        for name, round_, sign, expected, about, pictures_say in (
            ("another ending", Round(75, plant_s=30), ("elimination", True),
             (True, 130_000, "A", "Zed", None), "ending", "detonation"),
            ("no plant, though it is seen", Round(60, plant_s=30, **defused), ("elimination", False),
             (True, 130_000, "A", "Zed", None), "planted", True),
            ("no plant, and it is not seen", Round(60, plant_s=30, **defused, **hidden), ("time", False),
             (None,) * 5, "planted", True),
            ("a plant that no picture shows", Round(40), ("detonation", True), (None,) * 5, "planted", False),
            # Too little time is left to tell a win by elimination from one by time, but nothing was planted.
            ("a plant, and the ending is unclear", Round(99.4, attackers_won=False), ("defuse", False),
             (None,) * 5, "planted", False),
            ("another ending without a plant", Round(40, attackers_won=False), ("time", False),
             (False, None, None, None, None), "ending", "elimination"),
        ):
            with self.subTest(name):
                facts = round_.then_shows(sign, sign).facts()
                self.assertEqual(expected, self.values(facts))
                self.assertEqual("unclear", facts.ending.why)
                says = facts.disagreement
                self.assertEqual((about, pictures_say, sign[0]), (says.about, says.pictures_say, says.past_says))
                self.assertLess(says.pictures_ms, says.past_ms)
        self.assertIsNone(Round(75, plant_s=30).then_shows(*[("detonation", True)] * 2).facts().disagreement)

    def test_a_plant_whose_bar_ends_at_another_moment_has_no_time(self):
        # The clock was not read during the last second before the plant.
        facts = Round(60, plant_s=30, after="spike").change(
            lambda row: {"clock": None, "seconds": None} if 128_900 <= row.time_ms < 130_000 else None).facts()
        self.assertEqual((True, None, None), (facts.planted.value, facts.plant_ms.value, facts.planter.value))
        # A plant that was given up long before says nothing about the time.
        given_up = Round(60, plant_s=30, after="spike", banner=None).change(
            lambda row: {"doing": "planting", "banner": "TIG Zed PLANTING", "filled": 0.2}
            if 118_000 < row.time_ms < 119_000 else None).facts()
        self.assertEqual((130_000, None), (given_up.plant_ms.value, given_up.planter.value))

    def test_a_plant_in_the_last_moment_of_a_round_is_unclear(self):
        facts = Round(40, plant_s=39.6, after="spike").change(
            lambda row: {"clock": None} if 139_600 <= row.time_ms < 140_600 else None).facts()
        self.assertEqual((None, "unclear"), (facts.planted.value, facts.planted.why))

    def test_an_unknown_winner_leaves_only_the_ending_unknown(self):
        facts = Round(60, plant_s=30, after="spike", attackers_won=None).facts()
        self.assertEqual((True, 130_000, "A", "Zed", None), self.values(facts))

    def test_a_clock_after_the_spike_makes_it_unclear(self):
        round_ = Round(60, plant_s=30, after="spike").change(
            lambda row: {"clock": "running", "seconds": 50.0} if row.time_ms == 150_000 else None)
        self.assertEqual((None, "unclear"), (round_.facts().planted.value, round_.facts().planted.why))

    def test_the_site_needs_a_clear_nearest_letter_and_a_spike_that_was_seen(self):
        for name, changed, why in (
            ("between two letters", {"spike_at": (320.0, 170.0), "sites": {"A": (350.0, 160.0), "B": (290.0, 160.0)}}, "unclear"),
            ("far from its nearest letter", {"spike_at": (350.0, 260.0)}, "unclear"),
            ("only one letter known", {"sites": {"A": SITES["A"]}}, "unclear"),
            ("one of three letters never read", {"site_count": 3}, "unclear"),
            ("it is not known how many letters there are", {"site_count": None}, "unclear"),
            ("never seen", {"spike_at": None}, "covered"),
        ):
            with self.subTest(name):
                round_ = Round(60, plant_s=30, after="spike", **{k: v for k, v in changed.items() if k != "site_count"})
                round_.site_count = changed.get("site_count", 2)
                self.assertEqual((None, why), (round_.facts().site.value, round_.facts().site.why))
        for site_count in (3, None):
            three = Round(60, plant_s=30, after="spike", sites={**SITES, "C": (200.0, 300.0)})
            three.site_count = site_count
            self.assertEqual("A", three.facts().site.value)

    def test_the_letters_of_a_long_map_are_found_in_no_time(self):
        rows = [SpikeReading(at, "spike", sites={"A": (350.0 + at % 3, 160.0), "B": SITES["B"]}) for at in range(12_000)]
        started = time.perf_counter()
        self.assertEqual({"A", "B"}, set(spike._letters(rows, 2)))
        self.assertLess(time.perf_counter() - started, 2)

    def test_something_that_looks_like_the_spike_counts_only_on_the_same_site(self):
        for other, expected in (((330.0, 120.0), "A"), ((110.0, 160.0), None)):
            round_ = Round(60, plant_s=30, after="spike").change(
                lambda row: {"spike_at": (*row.spike_at, other)} if row.spike_at else None)
            with self.subTest(other=other):
                self.assertEqual(expected, round_.facts().site.value)

    def test_the_planter_must_be_one_known_player_whose_bar_ends_at_the_plant(self):
        for banner, expected in (("TIG Zed PLANTING", "Zed"), ("Zed PLANTING", "Zed"), ("TIG Zed正在部署", "Zed"),
                                 ("TIG Paper Tiger PLANTING", "Paper Tiger"), ("TIG LIVE Zed PLANTING", "Zed"),
                                 ("TIG Somebody PLANTING", None), (None, None)):
            with self.subTest(banner=banner):
                self.assertEqual(expected, Round(60, plant_s=30, after="spike", banner=banner).facts().planter.value)
        given_up = Round(60, plant_s=30, after="spike").change(
            lambda row: {"filled": 0.1} if row.doing and row.time_ms > 127_000 else {"doing": None})
        self.assertIsNone(given_up.facts().planter.value)

    def test_the_planter_must_be_a_known_attacker(self):
        def planter(names, banner="TIG Zed PLANTING", **changed):
            round_ = Round(60, plant_s=30, after="spike", banner=banner)
            round_.players = tuple(RosterPlayer(name, role) for name, role in names)
            return round_.facts(**changed).planter

        ours, theirs = TeamRole.TARGET, TeamRole.OPPONENT
        for name, found in (
            ("a defender", planter([("Zed", theirs)])),
            ("no player list", planter([])),
            ("the target defends", planter([("Zed", ours)], side=RoundSide.DEFENSE, winner="OTH")),
            # Without the team's name in front, the first word belongs to the player.
            ("two names fit", planter([("Paper Tiger", ours), ("Tiger", ours)], "Paper Tiger PLANTING")),
        ):
            with self.subTest(name):
                self.assertEqual((None, "unclear"), (found.value, found.why))
        self.assertEqual("Zed", planter([("Zed", theirs)], side=RoundSide.DEFENSE, winner="OTH").value)
        nobody = Round(60, plant_s=30, after="spike", banner=None)
        nobody.players = ()
        self.assertEqual("unclear", nobody.facts().planter.why)

    def test_a_round_that_a_person_moved_outside_the_readings_is_unknown(self):
        facts = Round(60, plant_s=30).facts(
            start_ms=900_000, live_start_ms=930_000, live_play_ms=930_000, resolution_ms=990_000, end_ms=995_000)
        self.assertEqual((None, "not_read"), (facts.planted.value, facts.planted.why))


if __name__ == "__main__":
    unittest.main()
