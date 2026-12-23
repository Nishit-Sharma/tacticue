"""The track that turns drawn pictures into saved readings. No Riot picture, video, network or text recognition is needed."""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from tests.test_positions import AGENTS, FIT, HALLS, YARDS, drawn, network_answer
from wayfinder.extraction.killfeed import TextRecognitionUnavailable, _UnreadableOCR
from wayfinder.position_facts import NOT_READ, TEXT_FAILED, RoundPlay, facts
from wayfinder.position_track import (
    BARS, BARS_BOTTOM, BARS_TOP, CHINESE, ENGLISH, PRINTED_AT, Live, PositionTrack, area_names, area_printed, map_areas,
    watched_player, watched_side,
)
from wayfinder.positions import PositionsUnavailable, Reader, fit_map

EMEA, CHINA = "vct-emea-2025-stage2-mapfeed-1080p", "vct-scoreboard-2026-china"
PLAYERS = {"Ana": ("ash", "Red"), "Ben": ("birch", "Red"), "Cem": ("cedar", "Blue")}
WHERE = {"Ana": (110, 130), "Ben": (300, 330), "Cem": (330, 150)}  # in the view
CALLOUTS = {"A Site": [0.2, 0.2, 0, "A区 部署区"], "B Main": [0.7, 0.75, 0, "B区 大道"], "Mid Link": [0.7, 0.3, 0, "中区 小道"]}


_fits: dict = {}


def fit_once(views, plans):
    """Finding the map takes seconds, and every test draws the same one."""
    key = tuple(plans), bool(views[0].any())
    if key not in _fits:
        _fits[key] = fit_map(views, plans)
    return _fits[key]


def setUpModule() -> None:
    unittest.enterModuleContext(mock.patch("wayfinder.position_track.fit_map", fit_once))


class DrawnPictures:
    maps = ["halls", "yards"]

    def __init__(self, callouts=CALLOUTS) -> None:
        self.named = callouts

    def plan(self, name):
        return {"halls": HALLS, "yards": YARDS}[name]

    def callouts(self, name):
        if self.named is None:
            raise PositionsUnavailable("callouts.json is missing")
        return self.named


class DrawnNetwork:
    """Finds the drawn icons again: attackers have red ones, defenders green ones, always the same agent."""

    def many(self, views):
        return [self.one(view) for view in views]

    def one(self, view):
        found = []
        for name, (agent, _) in PLAYERS.items():
            for side, color in (("attacker", RED), ("defender", GREEN)):
                shade = np.array(color) + AGENTS.index(agent)
                rows, columns = np.where((view == shade).all(2))
                if len(rows):
                    found.append((side, agent, columns.mean() + 0.5, rows.mean() + 0.5, 0.98))
        answer = network_answer(found)
        height, width = (-(-size // 2) for size in view.shape[:2])
        return answer[0][:, :height, :width], answer[1][:, :height, :width]


RED, GREEN = (20, 20, 220), (20, 220, 20)  # blue first
RED_BAR, TEAL_BAR = (80, 70, 235), (190, 235, 100)


def picture(attackers="Red", watched="Ana", height=1080, shown=True, bars=True) -> np.ndarray:
    """A whole broadcast picture: the minimap, three icons, an outline around the watched one and their ability bars."""
    whole = np.zeros((1080, 1920, 3), np.uint8)
    view = drawn(FIT, HALLS) if shown else np.zeros((491, 470, 3), np.uint8)
    if shown:
        for name, (x, y) in WHERE.items():
            agent, team = PLAYERS[name]
            color = np.array(RED if team == attackers else GREEN) + AGENTS.index(agent)
            cv2.circle(view, (x, y), 10, (235, 240, 240) if name == watched else (20, 20, 20), -1)
            cv2.circle(view, (x, y), 7, color.tolist(), -1)
    whole[:491, :470] = view
    if bars and watched in PLAYERS:
        left, right = BARS[1]
        whole[BARS_TOP:BARS_BOTTOM, left:right] = RED_BAR if PLAYERS[watched][1] == attackers else TEAL_BAR
    return whole if height == 1080 else cv2.resize(whole, (height * 16 // 9, height), interpolation=cv2.INTER_NEAREST)


def reader(callouts=CALLOUTS) -> Reader:
    made = Reader.__new__(Reader)
    made.agents, made.pictures, made.matcher = AGENTS, DrawnPictures(callouts), DrawnNetwork()
    return made


def says(*texts):
    """Text recognition that reads the same text in every place of the sheet, and notes the languages."""
    asked = []

    def ocr(sheet, language):
        asked.append(language)
        return [
            SimpleNamespace(text=text, x=column / 2 + 0.1, y=row / 6 + 0.05, width=0.2, height=0.05)
            for row in range(6) for column in range(2) for text in texts
        ]

    ocr.asked = asked
    return ocr


def run(count=20, layout=EMEA, ocr=None, live=None, callouts=CALLOUTS, height=1080, map_id="halls", shown=True, step=500):
    live = live or [Live(0, (count - 1) * step, "Red")]
    track = PositionTrack(layout, live, PLAYERS, reader(callouts), map_id=map_id, ocr=ocr or says("A Site"))
    for at in range(0, count * step, step):
        side = next((s.attackers for s in live if s.start_ms <= at <= s.end_ms), "Red")
        track.read(picture(side, height=height, shown=shown), at)
    return track, track.saved(step)


class Track(unittest.TestCase):
    def test_every_live_picture_becomes_a_place_for_everybody(self) -> None:
        for height in (1080, 720):
            _, saved = run(height=height)
            self.assertEqual(([], []), (saved["not_read"], saved["doubts"]), height)
            self.assertEqual(20, 1 + len(saved["readings"][0]["after_ms"]))
            for name, row in saved["readings"][0]["players"].items():
                (_, u, v), *_ = row["path"]
                self.assertLess(np.hypot(*np.subtract(FIT.to_view(u / 1000, v / 1000), WHERE[name])), 3, name)

    def test_the_map_is_found_among_all_when_nobody_names_it(self) -> None:
        self.assertEqual("halls", run(map_id=None)[1]["map"])

    def test_sides_follow_the_round(self) -> None:
        _, saved = run(live=[Live(0, 4_500, "Red"), Live(6_000, 9_500, "Blue")])
        self.assertEqual(["attacker", "defender"], [row["players"]["Ana"]["side"] for row in saved["readings"]])
        self.assertEqual([0, 6_000], [row["since_ms"] for row in saved["readings"]], "nothing between the rounds")

    def test_the_printed_area_teaches_the_names(self) -> None:
        track, saved = run()
        self.assertEqual({"A Site"}, {row[0] for row in saved["printed"]})
        areas = map_areas(saved, track.reader.pictures)
        play = [RoundPlay(1, 0, 9_500, "Red")]
        teams = {name: team for name, (_, team) in PLAYERS.items()}
        there = facts(saved, play, teams, areas)[0]["live_start"]["players"]
        self.assertEqual(("A", "B"), (there["Ana"]["part"], there["Ben"]["part"]))

    def test_chinese_broadcasts_are_read_in_chinese_on_their_own_line(self) -> None:
        ocr = says("A区", "部署区")
        _, saved = run(layout=CHINA, ocr=ocr)
        self.assertEqual(({CHINESE}, {"A Site"}), (set(ocr.asked), {row[0] for row in saved["printed"]}))
        self.assertNotEqual(PRINTED_AT[CHINA][1], PRINTED_AT[EMEA][1])

    def test_without_the_names_file_places_have_no_names(self) -> None:
        track, saved = run(callouts=None)
        self.assertEqual(([], ["no_areas"]), (saved["printed"], [row["kind"] for row in saved["doubts"]]))
        self.assertIsNone(map_areas(saved, track.reader.pictures))
        teams = {name: team for name, (_, team) in PLAYERS.items()}
        row = facts(saved, [RoundPlay(1, 0, 9_500, "Red")], teams, None)[0]
        ana = row["live_start"]["players"]["Ana"]
        self.assertEqual((None, None), (ana["area"], row["first_site"]["site"]))
        self.assertIsNotNone(ana["u"])

    def test_failed_text_is_told_and_leaves_the_places(self) -> None:
        def broken(sheet, language):
            raise _UnreadableOCR("no answer")

        _, saved = run(ocr=broken)
        self.assertEqual({TEXT_FAILED}, {row["why"] for row in saved["not_read"]})
        self.assertEqual(3, len(saved["readings"][0]["players"]))

    def test_text_that_cannot_be_read_on_this_computer_costs_the_names_only(self) -> None:
        asked = []

        def missing(sheet, language):
            asked.append(language)
            raise TextRecognitionUnavailable("no Chinese on this Mac")

        _, saved = run(count=30, ocr=missing)
        self.assertEqual(({TEXT_FAILED}, 30), ({row["why"] for row in saved["not_read"]}, len(saved["not_read"])))
        self.assertEqual((3, []), (len(saved["readings"][0]["players"]), saved["printed"]))
        self.assertEqual(1, len(asked), "asking again could take two minutes each time")

    def test_an_unknown_agent_costs_that_player_only(self) -> None:
        for agent in ("nobody-knows", None, "ash"):
            with mock.patch.dict(PLAYERS, Ben=(agent, "Red")):
                track = PositionTrack(EMEA, [Live(0, 4_500, "Red")], PLAYERS, reader(), map_id="halls", ocr=says("A Site"))
            for at in range(0, 5_000, 500):
                track.read(picture(), at)
            saved, lost = track.saved(), {"Ben", "Ana"} if agent == "ash" else {"Ben"}
            self.assertEqual(lost, {row["who"] for row in saved["doubts"] if row["kind"] == "unknown_agent"})
            self.assertEqual({"Ana", "Ben", "Cem"} - lost, set(saved["readings"][0]["players"]))
            self.assertEqual({(name, 0, 4_500) for name in lost}, {(r["who"], r["since_ms"], r["until_ms"]) for r in saved["not_read"]}, agent)

    def test_an_unknown_broadcast_is_one_plain_sentence(self) -> None:
        _, saved = run(layout="something-new")
        self.assertEqual(["no_places"], [row["kind"] for row in saved["doubts"]])
        self.assertEqual([NOT_READ], [row["why"] for row in saved["not_read"]])

    def test_a_recording_without_a_minimap_asks_whether_it_is_the_right_one(self) -> None:
        _, saved = run(shown=False)
        self.assertEqual((None, ["no_map"]), (saved["map"], [row["kind"] for row in saved["doubts"]]))

    def test_a_stretch_nobody_gave_pictures_for_is_not_read(self) -> None:
        _, saved = run(live=[Live(0, 9_500, "Red"), Live(20_000, 30_000, "Red")])
        self.assertEqual([(20_000, 30_000, NOT_READ)], [(r["since_ms"], r["until_ms"], r["why"]) for r in saved["not_read"]])

    def test_every_asked_moment_was_read_or_is_told_as_not_read(self) -> None:
        asked = range(0, 9_501, 500)
        for given in (range(0, 4_001, 500), [*range(0, 3_001, 500), *range(7_000, 9_501, 500)], range(5_000, 9_501, 500)):
            track = PositionTrack(EMEA, [Live(0, 9_500, "Red")], PLAYERS, reader(), map_id="halls", ocr=says("A Site"))
            for at in given:
                track.read(picture(), at)
            rows = track.saved()["not_read"]
            self.assertEqual({NOT_READ}, {row["why"] for row in rows})
            self.assertEqual(set(asked) - set(given), {at for at in asked if any(r["since_ms"] <= at <= r["until_ms"] for r in rows)})

    def test_a_picture_labelled_a_little_beside_the_round_counts(self) -> None:
        for off in (-8, 8):
            track = PositionTrack(EMEA, [Live(1_000, 5_000, "Red")], PLAYERS, reader(), map_id="halls", ocr=says("A Site"))
            for at in range(1_000, 5_001, 500):
                track.read(picture(), at + off)
            saved = track.saved()
            self.assertEqual((1_000 + off, 5_000 + off, []), (saved["readings"][0]["since_ms"], saved["readings"][0]["until_ms"], saved["not_read"]))

    def test_no_picture_at_all_is_said_as_it_is(self) -> None:
        saved = PositionTrack(EMEA, [Live(0, 9_500, "Red")], PLAYERS, reader(), map_id="halls", ocr=says("A Site")).saved()
        self.assertEqual(["no_pictures"], [row["kind"] for row in saved["doubts"]])
        self.assertEqual([(0, 9_500, NOT_READ)], [(r["since_ms"], r["until_ms"], r["why"]) for r in saved["not_read"]])


class PrintedText(unittest.TestCase):
    def test_misread_letters_are_forgiven_but_never_the_part(self) -> None:
        names = area_names(CALLOUTS, ENGLISH)
        self.assertEqual("A Site", area_printed("A Slte", names))
        self.assertEqual("", area_printed("8 Site", names))
        self.assertEqual("", area_printed("B Site", names), "this map has no B Site here, and A Site is another place")
        self.assertEqual("", area_printed("", names))

    def test_a_chinese_name_two_areas_share_stands_for_neither(self) -> None:
        shared = {**CALLOUTS, "A Nest": [0.1, 0.1, 0, "A区 部署区"]}
        self.assertEqual("", area_printed("A区部署区", area_names(shared, CHINESE)))
        self.assertEqual("A Site", area_printed("A区部署区", area_names(CALLOUTS, CHINESE)))
        self.assertEqual("", area_printed("B区部署区", area_names(CALLOUTS, CHINESE)))

    def test_the_watched_player_has_the_only_bright_outline(self) -> None:
        for watched in ("Ben", "nobody"):
            made = reader()
            track = PositionTrack(EMEA, [Live(0, 500, "Red")], PLAYERS, made, map_id="halls", ocr=says())
            track.read(picture(watched=watched), 0)
            track.saved()
            self.assertEqual("" if watched == "nobody" else watched, track._watched[0][0])
        self.assertEqual("", watched_player(np.zeros((491, 470, 3), np.uint8), track._read[track.live[0]][0][1], "attacker")[0])

    def test_the_watched_player_is_of_the_side_whose_bars_are_shown(self) -> None:
        for watched, side in (("Ana", "attacker"), ("Cem", "defender")):
            for height in (1080, 720):
                self.assertEqual(side, watched_side(picture(watched=watched, height=height)))
        self.assertEqual("", watched_side(picture(bars=False)), "the view of a device")
        for shown, taught in ((picture(), True), (picture(bars=False), True), (np.where(
            picture() == RED_BAR, np.uint8(TEAL_BAR), picture()), False)):
            track = PositionTrack(EMEA, [Live(0, 4_500, "Red")], PLAYERS, reader(), map_id="halls", ocr=says("A Site"))
            for at in range(0, 5_000, 500):
                track.read(shown, at)
            self.assertEqual(taught, bool(track.saved()["printed"]))


if __name__ == "__main__":
    unittest.main()
