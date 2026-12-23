"""Minimap positions, tested on generated shapes: no Riot picture, video or trained network is needed."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from tools import positions as tool
from tools.positions import _agent_id, _icon_features, _targets, wanted
from tools.positions_scenes import Kit, make_scene
from wayfinder import positions
from wayfinder.positions import (
    CHECK_ROSTER, FOLLOWED, KILLS_DISAGREE, NO_MINIMAP, NOT_LIVE, NOT_SEEN, SEEN, TWO_PLACES, UNKNOWN,
    VIEW_HEIGHT, VIEW_WIDTH, Ground, MapFit, Pictures, Place, Player, PositionsUnavailable, Reader, Reading,
    fill_gaps, fit_map, match_icons, minimap_share, minimap_view, pinned_bytes, roster_doubts,
)

AGENTS = ["ash", "birch", "cedar", "elm", "fir", "gum"]
ROWS, COLUMNS = 248, 236


def plan(*rooms) -> np.ndarray:
    picture = np.zeros((512, 512, 4), np.uint8)
    for x0, y0, x1, y1 in rooms:
        picture[y0:y1, x0:x1] = (118, 118, 118, 255)
    return picture


HALLS = plan((40, 60, 200, 180), (120, 180, 170, 420), (170, 330, 460, 420), (300, 90, 460, 330))
YARDS = plan((60, 200, 460, 260), (90, 60, 150, 460), (330, 120, 420, 470))


def drawn(fit: MapFit, official: np.ndarray, seed: int = 0) -> np.ndarray:
    """A broadcast corner with the plan's floor in grey and its walls as thin light lines."""
    rng = np.random.default_rng(seed)
    view = cv2.resize(rng.integers(20, 120, (6, 6, 3)).astype(np.uint8), (VIEW_WIDTH, VIEW_HEIGHT))
    side = round(fit.size)
    floor = cv2.resize(np.rot90(official[..., 3], fit.turns).copy(), (side, side), interpolation=cv2.INTER_NEAREST)
    walls = cv2.morphologyEx(floor, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8))
    spot = view[round(fit.top) : round(fit.top) + side, round(fit.left) : round(fit.left) + side]
    spot[floor > 0] = 118
    spot[walls > 0] = 225
    return view


FIT = MapFit("halls", 0, 400.0, 40.0, 40.0, 0.8, "yards", 0.1)
GROUND = Ground(HALLS, FIT)
TEAM = [Player("a1", "ash", "attacker"), Player("a2", "birch", "attacker"),
        Player("d1", "ash", "defender"), Player("d2", "cedar", "defender")]
SPOTS = {"a1": (110.0, 130.0), "a2": (300.0, 330.0), "d1": (330.0, 150.0), "d2": (160.0, 300.0)}


def network_answer(icons, doubt=0.0):
    """What the network gives for icons at (side, agent, x, y, how sure it is a player).

    `doubt` is the chance it gives to the other team.
    """
    kind = np.zeros((3, ROWS, COLUMNS), np.float32)
    kind[0] = 1
    likeness = np.zeros((len(AGENTS), ROWS, COLUMNS), np.float32)
    for side, agent, x, y, sure in icons:
        row, column = int(y / 2), int(x / 2)
        spot = slice(row - 1, row + 2), slice(column - 1, column + 2)
        kind[(slice(None), *spot)] = 0
        kind[(0, *spot)] = 1 - sure
        kind[(1 + positions.SIDES.index(side), *spot)] = sure
        kind[(2 - positions.SIDES.index(side), *spot)] = doubt
        kind[(0, *spot)] -= doubt
        likeness[(slice(None), *spot)] = 0
        likeness[(AGENTS.index(agent), *spot)] = 12
    return kind, likeness


def torn_answer(icons, x, y, chances):
    """The same, but at (x, y) the network is torn between agents, with these chances."""
    kind, likeness = network_answer(icons)
    row, column = int(y / 2), int(x / 2)
    likeness[:, row - 1 : row + 2, column - 1 : column + 2] = -12
    for agent, chance in chances.items():
        likeness[AGENTS.index(agent), row - 1 : row + 2, column - 1 : column + 2] = np.log(chance)
    return kind, likeness


def icons_of(players, sure=0.98):
    return [(p.side, p.agent, *SPOTS[p.name], sure) for p in players]


def places(reading: Reading) -> dict[str, Place]:
    return {place.player.name: place for place in reading.places}


class MapFitTest(unittest.TestCase):
    def test_names_the_map_and_its_turn_and_place(self) -> None:
        true = MapFit("halls", 3, 400.0, 44.0, 38.0, 1.0)
        fit = fit_map([drawn(true, HALLS, seed) for seed in range(4)], {"halls": HALLS, "yards": YARDS})
        self.assertEqual((fit.map_id, fit.turns), ("halls", 3))
        self.assertTrue(fit.sure)
        for u, v in ((0.2, 0.2), (0.8, 0.7)):
            self.assertLess(np.hypot(*np.subtract(fit.to_view(u, v), true.to_view(u, v))), 2.0)

    def test_is_not_sure_of_a_map_it_does_not_know(self) -> None:
        fit = fit_map([drawn(FIT, HALLS, seed) for seed in range(4)], {"yards": YARDS, "bare": plan((50, 50, 90, 450))})
        self.assertFalse(fit.sure)

    def test_view_and_plan_places_are_each_others_opposite(self) -> None:
        for turns in range(4):
            fit = replace(FIT, turns=turns)
            self.assertTrue(np.allclose(fit.to_plan(*fit.to_view(0.31, 0.72)), (0.31, 0.72)))

    def test_minimap_share_tells_shown_from_absent(self) -> None:
        self.assertGreater(minimap_share(drawn(FIT, HALLS), GROUND), 0.1)
        empty = cv2.resize(np.random.default_rng(1).integers(0, 255, (9, 9, 3)).astype(np.uint8), (VIEW_WIDTH, VIEW_HEIGHT))
        self.assertLess(minimap_share(empty, GROUND), positions.MIN_SHARE)
        self.assertLess(minimap_share(drawn(replace(FIT, left=55.0), HALLS), GROUND), positions.MIN_SHARE)

    def test_view_has_one_size_for_every_broadcast(self) -> None:
        for size in ((1080, 1920, 3), (720, 1280, 3), (2160, 3840, 3)):
            self.assertEqual(minimap_view(np.zeros(size, np.uint8)).shape, (VIEW_HEIGHT, VIEW_WIDTH, 3))


class MatchIconsTest(unittest.TestCase):
    def match(self, icons, players=TEAM) -> Reading:
        return match_icons(*network_answer(icons), AGENTS, players, GROUND)

    def test_places_everybody_and_keeps_the_same_agent_on_two_sides_apart(self) -> None:
        reading = self.match(icons_of(TEAM))
        for name, place in places(reading).items():
            self.assertEqual(place.state, SEEN)
            self.assertLess(np.hypot(place.x - SPOTS[name][0], place.y - SPOTS[name][1]), 3)
            self.assertTrue(np.allclose(FIT.to_view(place.u, place.v), (place.x, place.y)))
        self.assertEqual((reading.strangers, reading.dead_shown), ((), ()))

    def test_leaving_one_player_off_the_list_is_noticed_and_nobody_gets_that_icon(self) -> None:
        for missing in TEAM:
            listed = [p for p in TEAM if p is not missing] + [Player("wrong", "gum", missing.side)]
            reading = self.match(icons_of(TEAM), listed)
            self.assertEqual([(s.side, s.agent) for s in reading.strangers], [(missing.side, missing.agent)])
            for name, place in places(reading).items():
                if name == "wrong":
                    self.assertEqual(place.state, UNKNOWN)
                    self.assertIn(CHECK_ROSTER, place.reason)
                    self.assertIn(missing.agent, place.reason)
                else:
                    self.assertLess(np.hypot(place.x - SPOTS[name][0], place.y - SPOTS[name][1]), 3)

    def test_an_outline_that_hides_the_team_colour_does_not_make_a_stranger(self) -> None:
        # a2 is an attacker and birch is on no other list, but the icon looks like a defender's
        icons = [icon for icon in icons_of(TEAM) if icon[1] != "birch"] + [("defender", "birch", *SPOTS["a2"], 0.8)]
        reading = match_icons(*network_answer(icons, doubt=0.15), AGENTS, TEAM, GROUND)
        place = places(reading)["a2"]
        self.assertEqual((place.state, place.reason, reading.strangers), (SEEN, positions.SIDE_HIDDEN, ()))
        self.assertLess(np.hypot(place.x - SPOTS["a2"][0], place.y - SPOTS["a2"][1]), 3)
        # With no doubt about the team it stays a stranger
        reading = match_icons(*network_answer(icons), AGENTS, TEAM, GROUND)
        self.assertEqual((places(reading)["a2"].state, len(reading.strangers)), (UNKNOWN, 1))

    def test_the_outline_rule_leaves_a_player_who_is_seen_elsewhere_alone(self) -> None:
        # birch is clearly seen at its own spot; the other team's birch, far off, is on nobody's list
        icons = icons_of(TEAM) + [("defender", "birch", 330.0, 220.0, 0.8)]
        reading = match_icons(*network_answer(icons, doubt=0.15), AGENTS, TEAM, GROUND)
        place = places(reading)["a2"]
        self.assertEqual((place.state, place.reason), (SEEN, ""))
        self.assertLess(np.hypot(place.x - SPOTS["a2"][0], place.y - SPOTS["a2"][1]), 3)
        self.assertEqual([(s.side, s.agent) for s in reading.strangers], [("defender", "birch")])
        # Nor does a player only faintly seen at their own spot jump to that far icon
        faint = [icon for icon in icons_of(TEAM) if icon[1] != "birch"] + [("attacker", "birch", *SPOTS["a2"], 0.25)]
        reading = match_icons(*network_answer(faint + icons[-1:], doubt=0.05), AGENTS, TEAM, GROUND)
        self.assertEqual((places(reading)["a2"].state, len(reading.strangers)), (UNKNOWN, 1))
        # An attacker who looks like elm right beside the defenders' elm does not become that elm
        pair = [TEAM[0], Player("d3", "elm", "defender")]
        icons = [("attacker", "ash", 110.0, 130.0, 0.98), ("defender", "elm", 116.0, 130.0, 0.98)]
        reading = match_icons(*torn_answer(icons, 110.0, 130.0, {"elm": 0.7, "ash": 0.3}), AGENTS, pair, GROUND)
        self.assertEqual((places(reading)["d3"].state, places(reading)["d3"].reason), (SEEN, ""))
        self.assertEqual([(s.side, s.agent) for s in reading.strangers], [("attacker", "elm")])

    def test_a_listed_agent_who_only_resembles_the_icon_does_not_get_it(self) -> None:
        answer = torn_answer(icons_of(TEAM), *SPOTS["a1"], {"elm": 0.7, "ash": 0.23, "fir": 0.07})
        reading = match_icons(*answer, AGENTS, TEAM, GROUND)
        place = places(reading)["a1"]
        self.assertEqual((place.state, place.x), (UNKNOWN, None))
        self.assertIn(CHECK_ROSTER, place.reason)
        self.assertIn("elm", place.reason)
        self.assertEqual([(s.side, s.agent) for s in reading.strangers], [("attacker", "elm")])
        self.assertEqual(roster_doubts([reading] * 3)["not_on_the_list"], [("attacker", "elm", 3)])

    def test_agents_off_the_list_count_for_less_but_still_count(self) -> None:
        # Best of six, though the network is far from sure: the list settles it
        answer = torn_answer(icons_of(TEAM), *SPOTS["a1"], {"ash": 0.34, "elm": 0.33, "gum": 0.33})
        self.assertEqual(places(match_icons(*answer, AGENTS, TEAM, GROUND))["a1"].state, SEEN)
        # A stranger with a slight look of birch does not make birch's own clear place doubtful
        icons = icons_of(TEAM) + [("attacker", "elm", 330.0, 220.0, 0.98)]
        reading = match_icons(*torn_answer(icons, 330.0, 220.0, {"elm": 0.97, "birch": 0.03}), AGENTS, TEAM, GROUND)
        self.assertEqual(places(reading)["a2"].state, SEEN)
        self.assertEqual([(s.side, s.agent) for s in reading.strangers], [("attacker", "elm")])

    def test_one_icon_goes_to_one_player_only(self) -> None:
        icons = [icon for icon in icons_of(TEAM) if icon[1] != "birch"]
        reading = match_icons(*torn_answer(icons, *SPOTS["a1"], {"ash": 0.6, "birch": 0.4}), AGENTS, TEAM, GROUND)
        self.assertEqual((places(reading)["a1"].state, places(reading)["a2"].state), (SEEN, UNKNOWN))

    def test_a_list_with_the_sides_swapped_places_nobody(self) -> None:
        swapped = [replace(p, side="defender" if p.side == "attacker" else "attacker") for p in TEAM]
        reading = match_icons(*network_answer(icons_of(TEAM)), AGENTS, swapped, GROUND)
        self.assertGreater(len(reading.strangers), 1)
        self.assertEqual({(p.state, p.reason) for p in reading.places}, {(UNKNOWN, positions.LIST_DISAGREES)})

    def test_two_near_equal_places_are_unknown(self) -> None:
        icons = icons_of(TEAM) + [("attacker", "ash", 330.0, 200.0, 0.95)]
        place = places(self.match(icons))["a1"]
        self.assertEqual((place.state, place.reason, place.x), (UNKNOWN, TWO_PLACES, None))

    def test_a_weak_second_place_does_not_hide_a_clear_one(self) -> None:
        icons = icons_of(TEAM) + [("attacker", "ash", 330.0, 200.0, 0.3)]
        self.assertEqual(places(self.match(icons))["a1"].state, SEEN)

    def test_no_icon_means_not_seen(self) -> None:
        place = places(self.match(icons_of(TEAM[1:])))["a1"]
        self.assertEqual((place.state, place.reason), (UNKNOWN, NOT_SEEN))

    def test_an_icon_off_the_map_does_not_count(self) -> None:
        icons = icons_of(TEAM[1:]) + [("attacker", "ash", 20.0, 460.0, 0.99)]
        self.assertEqual(places(self.match(icons))["a1"].reason, NOT_SEEN)

    def test_one_dead_player_still_shown_is_reported_and_gets_no_place(self) -> None:
        players = [replace(TEAM[0], alive=False), *TEAM[1:]]
        reading = self.match(icons_of(TEAM), players)
        self.assertEqual(reading.dead_shown, ("a1",))
        self.assertEqual(sorted(places(reading)), ["a2", "d1", "d2"])
        self.assertTrue(all(place.state == SEEN for place in reading.places))

    def test_two_dead_players_shown_make_everything_unknown(self) -> None:
        players = [replace(p, alive=False) for p in TEAM[:2]] + TEAM[2:]
        reading = self.match(icons_of(TEAM), players)
        self.assertEqual({(p.state, p.reason) for p in reading.places}, {(UNKNOWN, KILLS_DISAGREE)})

    def test_a_side_cannot_list_an_agent_twice(self) -> None:
        with self.assertRaises(ValueError):
            self.match([], [TEAM[0], replace(TEAM[0], name="twin")])
        with self.assertRaises(ValueError):
            self.match([], [Player("x", "nobody", "attacker")])


class ReaderTest(unittest.TestCase):
    def reader(self) -> Reader:
        reader = Reader.__new__(Reader)
        reader.agents, reader.calls = AGENTS, 0

        def matcher(view):
            reader.calls += 1
            return network_answer(icons_of(TEAM))

        reader.matcher = matcher
        return reader

    def test_reads_only_live_play_with_the_minimap_on_screen(self) -> None:
        reader, view = self.reader(), drawn(FIT, HALLS)
        self.assertEqual({p.state for p in reader.read(view, TEAM, GROUND, live=True).places}, {SEEN})
        self.assertEqual(reader.calls, 1)
        for picture, ground, live, reason in (
            (view, GROUND, False, NOT_LIVE),
            (np.zeros_like(view), GROUND, True, NO_MINIMAP),
            (view, Ground(HALLS, replace(FIT, score=0.1)), True, NO_MINIMAP),
        ):
            reading = reader.read(picture, TEAM, ground, live=live)
            self.assertEqual({(p.state, p.reason, p.x) for p in reading.places}, {(UNKNOWN, reason, None)})
        self.assertEqual(reader.calls, 1)


class OverTimeTest(unittest.TestCase):
    player = TEAM[0]

    def at(self, x=None, reason=NOT_SEEN) -> Reading:
        if x is None:
            return Reading((Place(self.player, UNKNOWN, reason),))
        return Reading((Place(self.player, SEEN, "", x, 50.0, x / 400, 0.1, 0.9),))

    def states(self, *track) -> list[str]:
        return [reading.places[0].state for _, reading in fill_gaps(track)]

    def test_fills_a_short_gap_and_marks_it(self) -> None:
        filled = fill_gaps([(0, self.at(100.0)), (250, self.at()), (500, self.at(None, TWO_PLACES)), (1000, self.at(110.0))])
        self.assertEqual([r.places[0].state for _, r in filled], [SEEN, FOLLOWED, FOLLOWED, SEEN])
        self.assertAlmostEqual(filled[1][1].places[0].x, 102.5)
        self.assertEqual(filled[2][1].places[0].reason, TWO_PLACES)

    def test_never_changes_a_clear_reading(self) -> None:
        track = [(0, self.at(100.0)), (200, self.at(180.0)), (400, self.at(104.0))]
        self.assertEqual(fill_gaps(track), track)

    def test_leaves_long_gaps_jumps_and_open_ends_unknown(self) -> None:
        self.assertEqual(self.states((0, self.at(100.0)), (900, self.at()), (1800, self.at(101.0)))[1], UNKNOWN)
        self.assertEqual(self.states((0, self.at(100.0)), (500, self.at()), (1000, self.at(180.0)))[1], UNKNOWN)
        self.assertEqual(self.states((0, self.at()), (500, self.at(100.0)), (1000, self.at())), [UNKNOWN, SEEN, UNKNOWN])

    def test_does_not_fill_a_doubt_or_across_one(self) -> None:
        for reason in (NOT_LIVE, NO_MINIMAP, KILLS_DISAGREE, f"{CHECK_ROSTER}: an icon looks like elm"):
            self.assertEqual(
                self.states((0, self.at(100.0)), (300, self.at(None, reason)), (600, self.at()), (900, self.at(104.0))),
                [SEEN, UNKNOWN, UNKNOWN, SEEN],
            )

    def test_roster_doubts_need_more_than_one_moment(self) -> None:
        wrong = [TEAM[1], TEAM[2], TEAM[3], Player("wrong", "gum", "attacker")]
        reading = match_icons(*network_answer(icons_of(TEAM)), AGENTS, wrong, GROUND)
        self.assertEqual(roster_doubts([reading] * 2), {"not_on_the_list": [], "hardly_seen": []})
        self.assertEqual(roster_doubts([reading] * 3), {"not_on_the_list": [("attacker", "ash", 3)], "hardly_seen": ["wrong"]})
        swapped = [replace(p, side="defender" if p.side == "attacker" else "attacker") for p in wrong]
        turned = [("defender" if side == "attacker" else "attacker", *rest) for side, *rest in icons_of(TEAM)]
        later = match_icons(*network_answer(turned), AGENTS, swapped, GROUND)
        self.assertEqual(roster_doubts([reading] * 3 + [later] * 3)["hardly_seen"], ["wrong"])


    def test_a_long_true_match_is_not_doubted_for_a_few_odd_moments(self) -> None:
        fine = match_icons(*network_answer(icons_of(TEAM)), AGENTS, TEAM, GROUND)
        odd = match_icons(*torn_answer(icons_of(TEAM), *SPOTS["a1"], {"elm": 0.7, "ash": 0.3}), AGENTS, TEAM, GROUND)
        self.assertEqual(roster_doubts([fine] * 92 + [odd] * 8), {"not_on_the_list": [], "hardly_seen": []})
        self.assertEqual(roster_doubts([fine] * 70 + [odd] * 30)["not_on_the_list"], [("attacker", "elm", 30)])
        # Seen now and then is still hardly ever
        self.assertEqual(roster_doubts([odd] * 95 + [fine] * 5)["hardly_seen"], ["a1"])

    def test_a_wrong_agent_who_dies_early_in_most_rounds_is_still_noticed(self) -> None:
        odd = match_icons(*torn_answer(icons_of(TEAM), *SPOTS["a1"], {"elm": 0.7, "ash": 0.3}), AGENTS, TEAM, GROUND)
        dead = match_icons(*network_answer(icons_of(TEAM[1:])), AGENTS, [replace(TEAM[0], alive=False), *TEAM[1:]], GROUND)
        self.assertEqual(roster_doubts([odd] * 10 + [dead] * 90)["not_on_the_list"], [("attacker", "elm", 10)])


class PicturesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.cache = Path(self.folder.name)
        rng = np.random.default_rng(5)

        def save(name: str, picture: np.ndarray) -> str:
            path = self.cache / "1.00" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), picture)
            return hashlib.sha256(path.read_bytes()).hexdigest()

        def face(size: int) -> np.ndarray:
            picture = cv2.resize(rng.integers(0, 255, (5, 5, 4)).astype(np.uint8), (size, size))
            picture[..., 3] = 255
            return picture

        agents = [{"id": name, "files": {"portrait": f"{name}.png", "figure": f"{name}_full.png"},
                   "sha256": {"portrait": save(f"{name}.png", face(128)), "figure": save(f"{name}_full.png", face(512))}}
                  for name in AGENTS]
        maps = [{"id": "halls", "files": {"plan": "halls.png"}, "sha256": {"plan": save("halls.png", HALLS)}}]
        glyphs = [{"id": "glyph", "files": {"icon": "glyph.png"}, "sha256": {"icon": save("glyph.png", face(64))}}]
        self.weights = self.cache / "net.pt"
        self.manifest = self.cache / "pins.json"
        self.manifest.write_text(json.dumps({
            "catalog_version": "1.00", "usual_cut": [0.85, 0.07, 0.06], "agents": agents, "maps": maps,
            "abilities": glyphs, "network": {"sha256": "0" * 64},
        }))

    def test_opens_only_the_pinned_files(self) -> None:
        pictures = Pictures(self.cache, self.manifest)
        cut = pictures.portrait("ash")
        self.assertEqual(cut.shape, (64, 64, 4))
        self.assertEqual((cut[0, 0, 3], cut[32, 32, 3]), (0, 255))
        path = self.cache / "1.00/ash.png"
        path.write_bytes(path.read_bytes() + b"x")
        with self.assertRaises(PositionsUnavailable):
            pictures.portrait("ash")
        with self.assertRaises(PositionsUnavailable):
            pictures.portrait("nobody")

    def test_refuses_a_network_that_is_not_the_pinned_one(self) -> None:
        with self.assertRaises(PositionsUnavailable):
            Reader(self.cache, self.weights, self.manifest)
        self.weights.write_bytes(b"not it")
        with self.assertRaises(PositionsUnavailable):
            Reader(self.cache, self.weights, self.manifest)
        with self.assertRaises(PositionsUnavailable):
            pinned_bytes(self.weights, "0" * 64)

    def test_says_where_a_missing_network_does_not_come_from(self) -> None:
        with self.assertRaises(PositionsUnavailable) as caught:
            Reader(self.cache, self.weights, self.manifest)
        message = str(caught.exception)
        self.assertIn("net.pt is missing", message)
        self.assertIn("does not bring it", message)
        self.assertIn("not public", message)
        self.assertNotIn(str(self.cache), message)

    def test_check_opens_an_unpinned_network_only_when_told_it_is_new(self) -> None:
        import torch

        from wayfinder.positions_net import IconNet

        torch.save(IconNet().state_dict(), self.weights)
        with mock.patch("torch.load", side_effect=AssertionError("opened")), self.assertRaises(PositionsUnavailable):
            tool.check(self.cache, self.weights, 0, manifest=self.manifest)
        self.assertEqual(tool.check(self.cache, self.weights, 0, new=True, manifest=self.manifest), {})

    def test_reader_opens_the_pinned_network_and_answers_for_everybody(self) -> None:
        import torch

        from wayfinder.positions_net import IconNet

        torch.save(IconNet().state_dict(), self.weights)
        pins = json.loads(self.manifest.read_text())
        pins["network"]["sha256"] = hashlib.sha256(self.weights.read_bytes()).hexdigest()
        self.manifest.write_text(json.dumps(pins))
        reader = Reader(self.cache, self.weights, self.manifest)
        icons, likeness = reader.matcher(drawn(FIT, HALLS))
        self.assertEqual((icons.shape, likeness.shape), ((3, ROWS, COLUMNS), (len(AGENTS), ROWS, COLUMNS)))
        self.assertTrue(np.allclose(icons.sum(0), 1, atol=1e-4))
        reading = reader.read(drawn(FIT, HALLS), TEAM, reader.ground(FIT), live=True)
        self.assertEqual([p.player for p in reading.places], TEAM)

    def group_is_gone(self, group: int, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                os.killpg(group, 0)
            except (ProcessLookupError, PermissionError):
                return True
            time.sleep(0.2)
        return False

    def start_training(self, steps: str, **options) -> subprocess.Popen:
        script = Path(tool.__file__).resolve()
        command = [sys.executable, str(script), "train", str(self.cache), str(self.weights), "--manifest", str(self.manifest),
                   "--workers", "2", "--device", "cpu", "--steps", steps]
        started = subprocess.Popen(command, start_new_session=True, **options)
        self.addCleanup(lambda: self.group_is_gone(started.pid, 0.1) or os.killpg(started.pid, signal.SIGKILL))
        return started

    # Two tests, so that they can run at the same time: most of each is starting Python with PyTorch.
    def test_training_ends_by_itself_and_leaves_no_worker_behind(self) -> None:
        done = self.start_training("2", stdout=subprocess.PIPE, text=True)
        printed, _ = done.communicate(timeout=240)
        self.assertEqual(done.returncode, 0)
        self.assertIn(hashlib.sha256(self.weights.read_bytes()).hexdigest(), printed)
        self.assertTrue(self.group_is_gone(done.pid, 20))

    def test_a_killed_training_leaves_no_worker_behind(self) -> None:
        killed = self.start_training("100000", stdout=subprocess.DEVNULL)
        workers = ["pgrep", "-P", str(killed.pid), "-f", "spawn_main"]
        end = time.monotonic() + 120
        while len(subprocess.run(workers, capture_output=True, text=True).stdout.split()) < 2 and time.monotonic() < end:
            time.sleep(0.2)
        self.assertLess(time.monotonic(), end)
        killed.kill()
        killed.wait()
        self.assertTrue(self.group_is_gone(killed.pid, 60))

    def test_scenes_label_players_only(self) -> None:
        kit = Kit(Pictures(self.cache, self.manifest), withheld=("gum",))
        self.assertNotIn("gum", kit.agents)
        rng = np.random.default_rng(0)
        bank = kit.bank(rng, 4)
        for _ in range(3):
            view, players = make_scene(rng, kit, bank)
            self.assertEqual((view.shape, view.dtype), ((VIEW_HEIGHT, VIEW_WIDTH, 3), np.uint8))
            self.assertTrue(all(0 <= share <= 1 and face < len(bank) for face, _, _, _, share in players))
            kind, owner = _targets([(0, *p) for p in players], 1, ROWS, COLUMNS)
            self.assertEqual(set(np.unique(owner[owner >= 0])) <= set(range(len(players))), True)
            self.assertTrue(((kind > 0) == (owner >= 0)).all())


class DownloadTest(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        patch = mock.patch.object(tool.time, "sleep")
        patch.start()
        self.addCleanup(patch.stop)

    def test_a_refused_connection_and_a_missing_page_are_errors(self) -> None:
        class NotThere(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_error(404)

            def log_message(self, *_) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), NotThere)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/catalog.zip"
        try:
            with self.assertRaisesRegex(PositionsUnavailable, "could not download .*catalog.zip.*404"):
                tool._curl(url)
        finally:
            server.shutdown()
            server.server_close()
        with self.assertRaisesRegex(PositionsUnavailable, "could not download .*catalog.zip"):
            tool._curl(url)

    def test_a_server_that_never_answers_is_given_up_on(self) -> None:
        with socket.create_server(("127.0.0.1", 0)) as silent, mock.patch.object(tool, "MAX_SECONDS", 1):
            with self.assertRaisesRegex(PositionsUnavailable, "timed out"):
                tool._curl(f"http://127.0.0.1:{silent.getsockname()[1]}/catalog.zip")

    def test_two_fetches_at_once_do_not_take_each_others_files(self) -> None:
        data = b"an icon" * 50
        pin = {"id": "1", "files": {"icon": "1.png"}, "sha256": {"icon": hashlib.sha256(data).hexdigest()}}
        both, write = threading.Barrier(2, timeout=10), Path.write_bytes

        def written(path: Path, content: bytes) -> int:
            done = write(path, content)
            both.wait()  # Both have written their part before one of them gives it its name.
            return done

        def fetch(_) -> None:
            tool.fetch(Path(self.folder.name), "3.00", {"agents": [], "maps": [], "abilities": [pin]})

        packed = SimpleNamespace(infolist=lambda: [SimpleNamespace(filename="1.png")])
        with (mock.patch.object(tool, "_member", lambda *_: data), mock.patch.object(tool, "_Remote"),
              mock.patch.object(tool.io, "BufferedReader"), mock.patch.object(tool.zipfile, "ZipFile") as opened,
              mock.patch.object(Path, "write_bytes", written), mock.patch("builtins.print"), ThreadPoolExecutor(2) as pool):
            opened.return_value.__enter__.return_value = packed
            list(pool.map(fetch, range(2)))
        self.assertEqual([path.name for path in (Path(self.folder.name) / "3.00").iterdir()], ["1.png"])

    def test_fetches_pinned_files_and_names_one_that_is_gone(self) -> None:
        packed = BytesIO()
        with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("Maps/1.png", b"a plan" * 50)
        data = packed.getvalue()

        def curl(*arguments: str) -> bytes:
            if arguments[0] == "--head":
                return f"HTTP/2 200\r\nContent-Length: {len(data)}\r\n".encode()
            start, end = arguments[1].split("-")
            return data[int(start) : int(end) + 1]

        def rows(file: str) -> dict:
            pin = {"id": "1", "files": {"plan": file}, "sha256": {"plan": hashlib.sha256(b"a plan" * 50).hexdigest()}}
            return {"agents": [], "maps": [pin], "abilities": []}

        cache = Path(self.folder.name)
        with mock.patch.object(tool, "_curl", curl), mock.patch("builtins.print"):
            tool.fetch(cache, "1.00", rows("Maps/1.png"))
            self.assertEqual((cache / "1.00/Maps/1.png").read_bytes(), b"a plan" * 50)
            with self.assertRaisesRegex(PositionsUnavailable, "Maps/2.png is not in catalog 1.00"):
                tool.fetch(cache, "1.00", rows("Maps/2.png"))
        with mock.patch.object(tool, "_curl", lambda *_: b""), self.assertRaises(PositionsUnavailable):
            tool.fetch(cache, "2.00", rows("Maps/1.png"))
        data = b"<html>please sign in to this network</html>"
        with mock.patch.object(tool, "_curl", curl), self.assertRaisesRegex(PositionsUnavailable, "is not the catalog"):
            tool.fetch(cache, "2.00", rows("Maps/1.png"))

    def test_named_areas_in_an_answer_nobody_understands_are_one_plain_sentence(self) -> None:
        maps, spot = [{"id": "halls"}], {"x": 1, "y": 2, "z": 3}
        good = {"displayName": "Halls", "uuid": "1", "xMultiplier": 1, "yMultiplier": 1, "xScalarToAdd": 0, "yScalarToAdd": 0,
                "callouts": [{"superRegionName": "A", "regionName": "Site", "location": spot}]}
        for english, chinese in (
            (b"<html>please sign in</html>",) * 2, (b"{}",) * 2, (b'{"data": null}',) * 2,
            (json.dumps({"data": [good]}).encode(), b'{"data": []}'),
        ):
            answers = iter((english, chinese))
            with mock.patch.object(tool, "_curl", lambda _: next(answers)), self.assertRaisesRegex(PositionsUnavailable, "valorant-api.com"):
                tool.fetch_callouts(Path(self.folder.name), "1.00", maps, None)


class IconFeaturesTest(unittest.TestCase):
    def test_picks_the_same_features_as_plain_indexing(self) -> None:
        import torch

        feature = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
        picture, row, column = np.array([0, 0, 1]), np.array([3, 1, 2]), np.array([4, 0, 2])
        expected = feature.permute(0, 2, 3, 1)[picture, row, column]
        self.assertTrue(torch.equal(_icon_features(feature, picture, row, column), expected))


class ManifestTest(unittest.TestCase):
    pins = json.loads(positions.MANIFEST.read_text())

    def test_every_picture_has_a_hash(self) -> None:
        for group in ("agents", "maps", "abilities"):
            for row in self.pins[group]:
                self.assertEqual(set(row["files"]), set(row["sha256"]))
                self.assertTrue(all(len(value) == 64 for value in row["sha256"].values()))
        self.assertTrue({"hush", "miks", "veto"} <= {row["id"] for row in self.pins["agents"]})
        self.assertTrue({"ascent", "haven", "summit"} <= {row["id"] for row in self.pins["maps"]})

    def test_catalog_rows_leave_out_what_has_no_picture_or_no_place_on_a_map(self) -> None:
        def text(name: str) -> dict:
            return {"defaultText": name}

        world = {"xMultiplier": "0.00007", "xScalarToAdd": "0.8", "yMultiplier": "-0.00007", "yScalarToAdd": "0.5"}
        catalog = {
            "characters": [{"id": "1", "name": text("KAY/O")}, {"id": "2", "name": text("Robot")}],
            "maps": [{"id": "3", "name": text("Ascent"), **world}, {"id": "4", "name": text("Range"), **world, "xMultiplier": "0"}],
        }
        names = {"Characters/1_small.png", "Characters/1_full.png", "Characters/2_small.png", "Maps/3.png", "Maps/4.png",
                 "Abilities/1_Ability1.png", "Abilities/"}
        rows = wanted(catalog, names)
        self.assertEqual([row["id"] for row in rows["agents"]], ["kayo"])
        self.assertEqual([row["id"] for row in rows["maps"]], ["ascent"])
        self.assertEqual([row["id"] for row in rows["abilities"]], ["1_ability1"])
        self.assertEqual(_agent_id("KAY/O"), "kayo")


if __name__ == "__main__":
    unittest.main()
