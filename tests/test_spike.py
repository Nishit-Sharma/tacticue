"""The Spike reader on drawn pictures with stubbed text recognition, and the facts it gives for each round."""

from __future__ import annotations

import json
import unittest

import cv2
import numpy as np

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

    def test_reads_who_plants_or_defuses_only_beside_its_bar(self):
        row = look(Picture().clock(WHITE).bar(0.25), "0:40", "FNC Zed PLANTING")
        self.assertEqual(("planting", "FNC Zed PLANTING"), (row.doing, row.banner))
        self.assertAlmostEqual(0.25, row.filled, delta=0.02)
        self.assertEqual("planting", look(Picture().bar(1.0), "0:40", "BLG Zed正在部署", CHINA_2026).doing)
        self.assertEqual("defusing", look(Picture().spike().bar(0.5), "", "FNC Zed DEFUSING").doing)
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

    def test_a_failed_text_recognition_is_said_and_never_a_value(self):
        def fails(*_):
            raise _UnreadableOCR("no")
        row = SpikeReader(LEAGUE, ocr=fails).read(Picture().clock(WHITE).frame(), 5_000)
        self.assertEqual((None, None, True), (row.clock, row.doing, row.text_failed))
        joined = spike.join_readings((HUDSignal(5_000, overlay_present=True),), (row,))
        self.assertTrue(joined.text_failed)

    def test_an_unknown_board_is_known_to_be_unreadable(self):
        self.assertFalse(spike.can_read("some-other-board"))
        self.assertEqual(5, len(spike._BOARDS))


def board(time_ms, seconds=None, score=(0, 0), shown=True):
    if not shown:
        return HUDSignal(time_ms, overlay_present=False)
    return HUDSignal(time_ms, overlay_present=True, timer_seconds=seconds, left_score=score[0], right_score=score[1])


class ReadingTimesTest(unittest.TestCase):
    def test_only_boards_without_a_clock_are_read_and_replays_never(self):
        rows = [board(0, 50), board(1_000), board(2_000, shown=False), HUDSignal(3_000)]
        self.assertEqual((1_000,), spike.times_to_read(rows))

    def test_looks_closer_at_a_plant_its_banner_and_the_end(self):
        rows = [SpikeReading(time_ms, "running", 60.0) for time_ms in range(0, 10_000, 1_000)]
        rows += [SpikeReading(time_ms, "spike") for time_ms in (10_000, 11_000)] + [SpikeReading(12_000, "running", 6.0)]
        times = spike.closer_times(rows)
        for wanted in (5_400, 7_400, 9_200, 9_400, 9_600, 9_800, 11_200, 11_800):
            self.assertIn(wanted, times)
        self.assertFalse(set(times) & {row.time_ms for row in rows})
        self.assertFalse([time for time in times if time < 5_000 or 10_000 < time < 11_000])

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
        # A recording can start in the middle of a round.
        late = spike.join_readings([board(0, 30), board(1_000)], [SpikeReading(1_000, "low", 14.5)])
        self.assertEqual(["buy", "live"], [row.phase for row in late.readings])


class Round:
    """One round of a made up recording, read every 200 ms: 100 seconds on the clock from 100 000 ms on."""

    START = 100_000

    def __init__(self, end_s, *, plant_s=None, attackers_won=True, hidden=(), after="running", end_shown=True, sites=SITES,
                 spike_at=(330.0, 180.0), banner="TIG Zed PLANTING", fuse_left=None):
        self.end_ms = self.START + round(end_s * 1_000)
        plant_ms = None if plant_s is None else self.START + round(plant_s * 1_000)
        rows, lost = [], []
        for time_ms in range(self.START, self.end_ms + 8_000, 200):
            played = time_ms < self.end_ms
            phase = "live" if played else "after_round"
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
                row = SpikeReading(time_ms, "running", 6.0)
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

    def facts(self, **changed):
        return spike.facts(self.readings, [spike.replace(self.row, **changed)], PLAYERS, target="TIG")[0]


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

    def test_a_plant_after_an_end_that_a_person_moved_does_not_count(self):
        self.assertIs(False, Round(60, plant_s=30, after="spike").facts(resolution_ms=129_000).planted.value)

    def test_the_plant_is_when_the_clock_goes_though_the_spike_is_recognized_later(self):
        pale = Round(60, plant_s=30, after="spike").change(
            lambda row: {"clock": None} if 130_000 <= row.time_ms < 130_600 else None).facts()
        self.assertEqual((130_000, 130_600), (pale.plant_ms.value, pale.plant_ms.picture_ms))

    def test_the_site_needs_the_spike_and_the_letters_in_several_pictures(self):
        twice = Round(60, plant_s=30, after="spike").change(
            lambda row: {"spike_at": ()} if row.time_ms > 130_200 else None)
        self.assertEqual("covered", twice.facts().site.why)
        # One picture with a wrong letter beside the Spike does not count.
        odd = Round(60, plant_s=30, after="spike").change(
            lambda row: {"sites": {**SITES, "C": (332.0, 182.0)}} if row.time_ms == 140_000 else None)
        self.assertEqual("A", odd.facts().site.value)

    def test_a_hidden_plant_is_timed_by_the_defuse_or_the_explosion(self):
        defuse = Round(60, plant_s=30, hidden=[(25, 40)], attackers_won=False, after="stopped", fuse_left=15.0).facts()
        self.assertEqual((True, 130_000, "defuse"), (defuse.planted.value, defuse.plant_ms.value, defuse.ending.value))
        self.assertEqual(130_000, Round(75, plant_s=30, hidden=[(25, 40)]).facts().plant_ms.value)
        # The clock left by a cut off defuse does not say when the Spike was planted. The explosion does.
        cut_off = Round(75, plant_s=30, hidden=[(25, 40)], after="stopped", fuse_left=1.4).facts()
        self.assertEqual((130_000, "detonation"), (cut_off.plant_ms.value, cut_off.ending.value))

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
            ("never seen", {"spike_at": None}, "covered"),
        ):
            with self.subTest(name):
                site = Round(60, plant_s=30, after="spike", **changed).facts().site
                self.assertEqual((None, why), (site.value, site.why))

    def test_something_that_looks_like_the_spike_counts_only_on_the_same_site(self):
        for other, expected in (((330.0, 120.0), "A"), ((110.0, 160.0), None)):
            round_ = Round(60, plant_s=30, after="spike").change(
                lambda row: {"spike_at": (*row.spike_at, other)} if row.spike_at else None)
            with self.subTest(other=other):
                self.assertEqual(expected, round_.facts().site.value)

    def test_the_planter_must_be_one_known_player_whose_bar_ends_at_the_plant(self):
        for banner, expected in (("TIG Zed PLANTING", "Zed"), ("Zed PLANTING", "Zed"), ("TIG Zed正在部署", "Zed"),
                                 ("TIG Paper Tiger PLANTING", "Paper Tiger"), ("TIG Somebody PLANTING", None), (None, None)):
            with self.subTest(banner=banner):
                self.assertEqual(expected, Round(60, plant_s=30, after="spike", banner=banner).facts().planter.value)
        given_up = Round(60, plant_s=30, after="spike").change(
            lambda row: {"filled": 0.1} if row.doing and row.time_ms > 127_000 else {"doing": None})
        self.assertIsNone(given_up.facts().planter.value)

    def test_a_round_that_a_person_moved_outside_the_readings_is_unknown(self):
        facts = Round(60, plant_s=30).facts(
            start_ms=900_000, live_start_ms=930_000, live_play_ms=930_000, resolution_ms=990_000, end_ms=995_000)
        self.assertEqual((None, "not_read"), (facts.planted.value, facts.planted.why))


if __name__ == "__main__":
    unittest.main()
