"""Named areas, the kept form of the minimap readings and the facts of a round, on a made-up map.

The map is one hall from left to right with a wall in the middle that has a door at the bottom:
A Site | A Main | wall | B Main | B Site. No Riot picture, video or network is needed.
"""
from __future__ import annotations

import json
import random
import unittest

import numpy as np

from wayfinder.map_areas import AreaName, MapAreas, Marker, Watched, callout_markers, drop_misfits, part_of, printed_markers
from wayfinder.position_facts import (
    COVERED, NOT_READ, NOT_SHOWN, UNCLEAR, Entry, RoundPlay, commitment, facts, list_doubts, save_readings, site_entries, stretch_of,
)
from wayfinder.positions import CHECK_ROSTER, NO_MINIMAP, NOT_SEEN, SEEN, UNKNOWN, Place, Player, Reading, Stranger


def hall() -> np.ndarray:
    plan = np.zeros((512, 512, 4), np.uint8)
    plan[150:350, 25:487] = (118, 118, 118, 255)
    plan[150:300, 246:266] = 0  # the wall; the door is below it
    return plan


CALLOUTS = {"A Site": (0.1, 0.4, 0), "A Main": (0.4, 0.4, 0), "B Main": (0.6, 0.4, 0), "B Site": (0.9, 0.4, 0)}


def printed(*rows, count: int = 10) -> list[Marker]:
    """The name of each row printed in `count` places from left to right, starting at (u, v)."""
    return [Marker(name, u + 0.006 * k, v) for name, u, v in rows for k in range(count)]


PRINTED = printed(("A Site", 0.07, 0.42), ("A Main", 0.36, 0.42), ("B Main", 0.58, 0.42), ("B Site", 0.87, 0.42))
AREAS = MapAreas(hall(), callout_markers(CALLOUTS), PRINTED)


def border_of_a() -> float:
    """The last place on the way out of A Site that is nearer to it than to A Main."""
    return next(u / 1000 for u in range(400, 0, -1) if AREAS.on_site(u / 1000, 0.45)[0])


RED = [Player("Ana", "ash", "attacker"), Player("Ben", "birch", "attacker")]
BLUE = [Player("Cem", "cedar", "defender")]
OTHERS = [Player("Dan", "dogwood", "attacker"), Player("Eve", "elm", "attacker"), Player("Fay", "fir", "attacker")]
TEAMS = {"Ana": "Red", "Ben": "Red", "Cem": "Blue", "Dan": "Red", "Eve": "Red", "Fay": "Red"}
IN_A, A_MAIN, IN_B, B_MAIN = (0.1, 0.45), (0.38, 0.45), (0.9, 0.45), (0.62, 0.45)
WAITING = {player.name: (0.5, 0.65) for player in OTHERS}  # in the door all round long


def reading(spots: dict, reason: str = NOT_SEEN, strangers=()) -> Reading:
    places = []
    for player in (*RED, *BLUE, *(other for other in OTHERS if other.name in spots)):
        spot = spots.get(player.name)
        places.append(
            Place(player, SEEN, "", spot[0] * 380, spot[1] * 380, *spot, 0.9) if spot else Place(player, UNKNOWN, reason)
        )
    return Reading(tuple(places), tuple(strangers), (), 0.3)


def track(*moments, start: int = 10_000, step: int = 500):
    """One reading for each moment, half a second apart."""
    return [(start + step * number, reading(spots)) for number, spots in enumerate(moments)]


def still(**spots):
    return dict(spots)


def whole_team(moments):
    return [{**WAITING, **spots} for spots in moments]


def round_of(moments, kills=(), **changes):
    row = RoundPlay(1, 10_000, 10_000 + 500 * (len(moments) - 1), "Red", tuple(kills))
    return facts(save_readings([track(*whole_team(moments))]), [RoundPlay(**{**row.__dict__, **changes})], TEAMS, AREAS)[0]


def only(spots: dict) -> dict:
    """The spots of the players a test is about."""
    return {name: spot for name, spot in spots.items() if name not in WAITING}


class NamedAreas(unittest.TestCase):
    def test_near_printed_places_a_place_has_one_name(self) -> None:
        self.assertEqual(AreaName("A Site", "A"), AREAS.name(0.12, 0.45))
        self.assertEqual(AreaName("B Main", "B"), AREAS.name(0.6, 0.45))
        self.assertEqual(AreaName(), AREAS.name(-0.1, 0.4))
        self.assertEqual(AreaName(), AREAS.name(0.4, 1.0))

    def test_on_a_border_both_names_are_told(self) -> None:
        touching = printed(("A Site", 0.15, 0.42), ("A Main", 0.21, 0.42))
        areas = MapAreas(hall(), callout_markers(CALLOUTS), touching)
        self.assertEqual(AreaName("", "A", ("A Main", "A Site")), areas.name(0.208, 0.43))
        self.assertEqual("A Site", areas.name(0.16, 0.42).area)

    def test_areas_a_storey_apart_are_both_possible_further_away(self) -> None:
        above = printed(("A Rafters", 0.10, 0.5), count=9)
        below = printed(("A Site", 0.10, 0.532), count=9)

        def name(height):
            callouts = {**CALLOUTS, "A Rafters": (0.12, 0.5, height)}
            return MapAreas(hall(), callout_markers(callouts), above + below + PRINTED[10:]).name(0.12, 0.5)

        self.assertEqual("A Rafters", name(0).area, "on one floor the printed names are far enough apart")
        self.assertEqual(("A Rafters", "A Site"), name(300).either)

    def test_three_possible_names_leave_the_larger_part(self) -> None:
        three = printed(("A Site", 0.12, 0.42), ("A Main", 0.12, 0.432), ("A Tree", 0.12, 0.444))
        areas = MapAreas(hall(), callout_markers({**CALLOUTS, "A Tree": (0.12, 0.45, 0)}), three)
        self.assertEqual(AreaName("", "A"), areas.name(0.14, 0.432))

    def test_without_printed_names_nearby_only_the_larger_part_is_told(self) -> None:
        points = MapAreas(hall(), callout_markers(CALLOUTS))
        self.assertEqual(AreaName("", "A"), points.name(0.1, 0.4), "even on the point itself")
        self.assertEqual(AreaName(), points.name(0.5, 0.65), "A Main and B Main are both in reach of the door")
        one_side = MapAreas(hall(), callout_markers(CALLOUTS), PRINTED[:10])
        self.assertEqual("A Site", one_side.name(0.1, 0.42).area)
        self.assertEqual(AreaName("", "B"), one_side.name(0.9, 0.42))

    def test_an_area_nobody_was_watched_in_stays_possible(self) -> None:
        callouts = callout_markers({**CALLOUTS, "A Tree": (0.3, 0.4, 0)})
        tree = printed(("A Tree", 0.27, 0.42))
        self.assertEqual(("A Site", "A Tree"), MapAreas(hall(), callouts, PRINTED).name(0.16, 0.42).either)
        self.assertEqual("A Site", MapAreas(hall(), callouts, PRINTED + tree).name(0.16, 0.42).area)

    def test_a_spawn_reaches_further_from_its_one_point(self) -> None:
        def name(area):
            return MapAreas(hall(), callout_markers({"A Site": (0.1, 0.4, 0), area: (0.36, 0.4, 0)})).name(0.12, 0.4)

        self.assertEqual("A", name("Mid Link").part)
        self.assertEqual(AreaName(), name("Defender Side Spawn"))

    def test_the_way_round_a_wall_counts_not_the_straight_line(self) -> None:
        both = printed(("A Main", 0.4, 0.35), ("B Main", 0.6, 0.35), count=9)
        areas = MapAreas(hall(), callout_markers(CALLOUTS), both)
        self.assertEqual("B Main", areas.name(0.56, 0.35).area, "A Main is as near through the wall, but far on foot")

    def test_a_site_is_surely_entered_only_past_its_border(self) -> None:
        self.assertEqual(("A Site", True), AREAS.on_site(*IN_A))
        self.assertEqual(("", False), AREAS.on_site(*A_MAIN))
        self.assertEqual(("A Site", False), AREAS.on_site(border_of_a(), 0.45))
        self.assertEqual(("", False), AREAS.on_site(2, 2))

    def test_without_printed_names_only_the_planting_field_is_a_site(self) -> None:
        plan = hall()
        plan[190:260, 30:70] = (110, 150, 150, 255)
        areas = MapAreas(plan, callout_markers(CALLOUTS))
        self.assertEqual(("A Site", True), areas.on_site(0.1, 0.45))
        self.assertEqual(("A Site", False), areas.on_site(0.1, 0.54), "in the room, but nothing shows where it ends")
        learned = MapAreas(plan, callout_markers(CALLOUTS), PRINTED)
        self.assertEqual(("A Site", True), learned.on_site(0.1, 0.54))

    def test_only_a_printed_name_of_a_player_who_stays_watched_is_certain(self) -> None:
        def view(at_ms, player, area="A Site", u=0.1):
            return Watched(at_ms, player, area, u, 0.4)

        marker = Marker("A Site", 0.1, 0.4)
        self.assertEqual((marker, marker), printed_markers([view(500, "Ana"), view(0, "Ana")]), "any order")
        self.assertEqual((marker,), printed_markers([view(0, "Ana"), view(500, "Ana"), view(1000, "Ben")]), "a switch")
        self.assertEqual((), printed_markers([view(0, "Ana"), view(5000, "Ana")]), "too far apart")
        self.assertEqual((), printed_markers([view(0, ""), view(500, "")]))
        self.assertEqual((), printed_markers([view(0, "Ana", ""), view(500, "Ana", u=None)]))

    def test_a_name_printed_for_somebody_else_is_left_out(self) -> None:
        good = [Marker("A Site", 0.1 + 0.006 * k, 0.4) for k in range(5)]
        alone = Marker("B Main", 0.7, 0.4)
        self.assertEqual((*good, alone), drop_misfits([*good, Marker("B Site", 0.105, 0.4), alone]))

    def test_a_name_printed_far_from_its_own_point_teaches_nothing(self) -> None:
        """The picture of a device in B Site, while the outlined player walks through A Main."""
        areas = MapAreas(hall(), callout_markers(CALLOUTS), PRINTED + printed(("B Site", 0.3, 0.42)))
        self.assertNotEqual("B Site", areas.on_site(0.32, 0.42)[0])
        self.assertNotIn("B Site", (areas.name(0.32, 0.42).area, *areas.name(0.32, 0.42).either))
        self.assertEqual("A Main", areas.name(0.4, 0.42).area)

    def test_the_text_of_a_device_does_not_rename_the_place_where_its_owner_stands(self) -> None:
        walked = [Marker("A Site", 0.1 + 0.006 * k, 0.4) for k in range(5)]
        camera = [Marker("B Main", 0.115, 0.4)] * 20
        self.assertEqual(tuple(walked), drop_misfits(walked + camera), "twenty pictures of one place are one place")

    def test_a_spawn_is_large_but_not_everywhere(self) -> None:
        callouts = callout_markers({"Attacker Side Spawn": (0.06, 0.4, 0), "B Site": (0.9, 0.4, 0)})
        areas = MapAreas(hall(), callouts, printed(("Attacker Side Spawn", 0.42, 0.42), ("Attacker Side Spawn", 0.68, 0.42)))
        self.assertEqual("Attacker Side Spawn", areas.name(0.44, 0.42).area)
        self.assertNotEqual("Attacker Side Spawn", areas.name(0.7, 0.42).area)

    def test_parts_and_sites(self) -> None:
        self.assertEqual("Attacker Side", part_of("Attacker Side Spawn"))
        self.assertEqual("Mid", part_of("Mid Link"))
        self.assertEqual(("A Site", "B Site"), AREAS.sites)
        with self.assertRaises(ValueError):
            part_of("Garage")
        with self.assertRaises(ValueError):
            MapAreas(hall(), ())


class KeptReadings(unittest.TestCase):
    def test_every_place_comes_back_and_every_unknown_stays_unknown(self) -> None:
        for seed in range(30):
            rng = random.Random(seed)
            moments, spot = [], [0.2, 0.5]
            for _ in range(60):
                spot = [min(0.95, max(0.05, value + rng.uniform(-0.02, 0.02))) for value in spot]
                moments.append({"Ana": tuple(spot)} if rng.random() > 0.3 else {})
            # Gaps are filled before saving, so compare with the filled and unfilled places seen
            saved = json.loads(json.dumps(save_readings([track(*moments)])))
            back = stretch_of(saved["readings"][0]).places["Ana"]
            self.assertEqual(60, len(back))
            for given, kept in zip(moments, back):
                if given:
                    self.assertLessEqual(max(abs(a - b) for a, b in zip(given["Ana"], kept)), 0.003, f"seed {seed}")
            unknown = {at for row in saved["not_read"] if row["who"] == "Ana" for at in range(row["since_ms"], row["until_ms"] + 1, 500)}
            times = stretch_of(saved["readings"][0]).times_ms
            self.assertEqual(unknown, {at for at, kept in zip(times, back) if kept is None}, "each moment is in one or the other")

    def test_somebody_who_stands_still_takes_two_corners(self) -> None:
        saved = save_readings([track(*[still(Ana=IN_A)] * 200)])
        self.assertEqual([[0, 100, 450], [199, 100, 450]], saved["readings"][0]["players"]["Ana"]["path"])

    def test_no_minimap_is_nobodys_fault(self) -> None:
        moments = track(*[still(Ana=IN_A, Ben=IN_A, Cem=IN_B)] * 10)
        moments[4:7] = [(at, reading({}, NO_MINIMAP)) for at, _ in moments[4:7]]
        self.assertEqual(
            [{"since_ms": 12_000, "until_ms": 13_000, "why": NOT_SHOWN, "who": None}], save_readings([moments])["not_read"]
        )

    def test_one_wrong_picture_does_not_move_a_player(self) -> None:
        moments = [still(Ana=A_MAIN)] * 4 + [still(Ana=IN_B)] + [still(Ana=A_MAIN)] * 4
        self.assertIsNone(stretch_of(save_readings([track(*moments)])["readings"][0]).places["Ana"][4])

    def test_a_teleport_stays(self) -> None:
        moments = [still(Ana=A_MAIN)] * 4 + [still(Ana=IN_B)] * 4
        self.assertNotIn(None, stretch_of(save_readings([track(*moments)])["readings"][0]).places["Ana"])


class ListDoubts(unittest.TestCase):
    def test_too_few_moments_are_named(self) -> None:
        doubts = list_doubts([track(*[still(Ana=IN_A, Ben=IN_A, Cem=IN_B)] * 5)])
        self.assertEqual([("too_few_moments", name) for name in ("Ana", "Ben", "Cem")], [(d["kind"], d["who"]) for d in doubts])

    def test_the_time_after_a_player_was_last_seen_does_not_count_against_them(self) -> None:
        moments = [still(Ana=IN_A, Ben=IN_A, Cem=IN_B)] * 30 + [still(Ben=IN_A, Cem=IN_B)] * 400
        self.assertEqual([], list_doubts([track(*moments)]))

    def test_a_player_never_found_and_a_stranger_are_asked_about(self) -> None:
        moments = [
            (at, reading({"Ben": IN_A, "Cem": IN_B}, f"{CHECK_ROSTER}: x", [Stranger("attacker", "elm", 1, 1, 0.9)]))
            for at in range(0, 20_000, 500)
        ]
        self.assertEqual([("not_on_the_list", None), ("hardly_seen", "Ana")], [(d["kind"], d["who"]) for d in list_doubts([moments])])


class RoundFacts(unittest.TestCase):
    def test_where_everybody_stood_at_the_start_and_after_twenty_seconds(self) -> None:
        moments = [still(Ana=A_MAIN, Ben=B_MAIN, Cem=IN_B)] * 20 + [still(Ana=IN_A, Ben=B_MAIN)] * 40
        row = round_of(moments, [(19_800, "Ana", "Cem")])
        self.assertEqual(
            {"Ana": "A Main", "Ben": "B Main", "Cem": "B Site"},
            {name: spot["area"] for name, spot in only(row["live_start"]["players"]).items()},
        )
        self.assertEqual({"Ana": "A Site", "Ben": "B Main"}, {n: s["area"] for n, s in only(row["later"]["players"]).items()})

    def test_a_round_shorter_than_twenty_seconds_has_no_later_moment(self) -> None:
        self.assertIsNone(round_of([still(Ana=A_MAIN)] * 10)["later"])

    def test_the_victim_is_where_they_were_last_seen_before_the_kill(self) -> None:
        moments = [still(Ana=A_MAIN, Cem=IN_A)] * 10 + [still(Ana=A_MAIN)] * 10
        kill = round_of(moments, [(15_100, "Ana", "Cem")])["kills"][0]
        self.assertEqual(("A Main", "A Site"), (kill["killer_at"]["area"], kill["victim_at"]["area"]))
        self.assertEqual(14_500, kill["victim_at"]["seen_ms"])

    def test_a_victim_not_seen_for_long_has_no_place(self) -> None:
        moments = [still(Ana=A_MAIN, Cem=IN_A)] * 5 + [still(Ana=A_MAIN)] * 15
        kill = round_of(moments, [(17_000, "Ana", "Cem")])["kills"][0]
        self.assertEqual({"area": None, "either": None, "part": None, "why": COVERED}, kill["victim_at"])

    def test_a_kill_by_the_spike_has_no_killer_place(self) -> None:
        kill = round_of([still(Ana=A_MAIN, Cem=IN_A)] * 10, [(12_000, "spike", "Cem")])["kills"][0]
        self.assertIsNone(kill["killer_at"])

    def test_the_first_site_and_the_second_attacker(self) -> None:
        both = still(Ana=A_MAIN, Ben=A_MAIN, Cem=IN_B)
        moments = [both] * 10 + [still(Ana=IN_A, Ben=A_MAIN, Cem=IN_B)] * 4 + [still(Ana=IN_A, Ben=IN_A, Cem=IN_B)] * 4
        row = round_of(moments)
        self.assertEqual({"site": "A Site", "at_ms": 15_000, "player": "Ana"}, row["first_site"])
        self.assertEqual({"site": "A Site", "at_ms": 17_000, "player": "Ben"}, row["commitment"])

    def test_one_attacker_alone_is_no_commitment(self) -> None:
        moments = [still(Ana=A_MAIN, Ben=B_MAIN)] * 10 + [still(Ana=IN_A, Ben=B_MAIN)] * 10
        self.assertEqual({"site": "none"}, round_of(moments)["commitment"])

        def came(player, at_ms, site="A Site"):
            return Entry(player, site, at_ms, at_ms, True)

        late = came("Ben", 15_001)
        self.assertIsNone(commitment([came("Ana", 10_000), late]))
        self.assertEqual(late, commitment([came("Ana", 10_001), late]))
        self.assertIsNone(commitment([came("Ana", 1), came("Ana", 2), came("Ben", 3, "B Site")]))

    def test_a_defender_in_a_site_is_no_entry(self) -> None:
        self.assertEqual({"site": "none"}, round_of([still(Ana=A_MAIN, Ben=B_MAIN, Cem=IN_B)] * 10)["first_site"])

    def test_an_unseen_attacker_who_had_the_time_makes_the_first_site_unknown(self) -> None:
        seen = still(Ana=A_MAIN, Ben=B_MAIN)
        moments = [seen] * 4 + [still(Ana=A_MAIN)] * 40 + [seen] * 4 + [still(Ana=IN_A, Ben=B_MAIN)] * 4
        first = round_of(moments)["first_site"]
        self.assertEqual((None, COVERED, "Ben"), (first["site"], first["why"], first["who"]))
        self.assertEqual({"site": "A Site", "at_ms": 34_000, "player": "Ana"}, first["seen"])

    def test_an_unseen_attacker_without_the_time_does_not(self) -> None:
        seen = still(Ana=A_MAIN, Ben=B_MAIN)
        moments = [seen] * 4 + [still(Ana=A_MAIN)] * 3 + [seen] * 4 + [still(Ana=IN_A, Ben=B_MAIN)] * 4
        self.assertEqual("A Site", round_of(moments)["first_site"]["site"])

    def test_one_unseen_attacker_alone_does_not_blur_the_commitment(self) -> None:
        """Ben was unseen long before anybody else was near a site, so no two could have entered together."""
        seen = still(Ana=A_MAIN, Ben=B_MAIN)
        moments = (
            [seen] * 4 + [still(Ana=A_MAIN)] * 40 + [seen] * 30
            + [still(Ana=IN_A, Ben=B_MAIN)] * 4
        )
        row = round_of(moments)
        self.assertIsNone(row["first_site"]["site"])
        self.assertEqual({"site": "none"}, row["commitment"])

    def test_an_unseen_attacker_who_may_have_come_along_blurs_the_commitment(self) -> None:
        moments = [still(Ana=A_MAIN, Ben=A_MAIN)] * 4 + [still(Ana=A_MAIN)] * 20 + [still(Ana=IN_A)] * 20
        answer = round_of(moments)["commitment"]
        self.assertEqual((None, COVERED, "Ben", {"site": "none"}), tuple(answer[k] for k in ("site", "why", "who", "seen")))

    def test_two_unseen_attackers_may_have_gone_together(self) -> None:
        moments = [still(Ana=A_MAIN, Ben=A_MAIN)] * 4 + [{}] * 40 + [still(Ana=A_MAIN, Ben=A_MAIN)] * 4
        self.assertIsNone(round_of(moments)["commitment"]["site"])

    def test_when_only_the_time_is_unsure_the_site_is_still_told(self) -> None:
        """Ben can only have come into A before he was seen there: B is too far away."""
        moments = [still(Ana=A_MAIN, Ben=A_MAIN)] * 4 + [still(Ana=IN_A)] * 8 + [still(Ana=IN_A, Ben=IN_A)] * 4
        answer = round_of(moments)["commitment"]
        self.assertEqual(("A Site", "Ben"), (answer["site"], answer["player"]))
        self.assertLess(answer["maybe_since_ms"], answer["at_ms"])

    def test_where_everybody_stood_at_the_plant(self) -> None:
        moments = [still(Ana=A_MAIN, Ben=A_MAIN, Cem=IN_B)] * 10
        plant = round_of(moments, plant_ms=12_000)["plant"]
        self.assertEqual((12_000, "B Site"), (plant["at_ms"], plant["players"]["Cem"]["area"]))
        self.assertIsNone(round_of(moments)["plant"])

    def test_without_known_borders_nobody_is_said_to_have_stayed_out(self) -> None:
        plan = hall()
        plan[190:260, 30:70] = (110, 150, 150, 255)
        areas = MapAreas(plan, callout_markers(CALLOUTS))

        def first(moments):
            row = RoundPlay(1, 10_000, 10_000 + 500 * (len(moments) - 1), "Red")
            return facts(save_readings([track(*whole_team(moments))]), [row], TEAMS, areas)[0]["first_site"]

        away = [still(Ana=A_MAIN, Ben=B_MAIN)] * 10
        self.assertEqual((None, "none"), (first(away)["site"], first(away)["seen"]["site"]))
        entered = first(away + [still(Ana=IN_A, Ben=B_MAIN)] * 4)
        self.assertIsNone(entered["site"], "nobody knows whether somebody was in B before")
        self.assertEqual(("A Site", "planting field"), (entered["seen"]["site"], entered["seen"]["seen_on"]))

    def test_a_dead_attacker_is_not_an_unseen_one(self) -> None:
        moments = [still(Ana=A_MAIN, Ben=B_MAIN)] * 4 + [still(Ana=A_MAIN)] * 60
        self.assertEqual({"site": "none"}, round_of(moments, [(12_000, "Cem", "Ben")])["first_site"])

    def test_a_corrected_round_outside_what_was_read_is_not_read(self) -> None:
        row = round_of([still(Ana=A_MAIN)] * 10, live_start_ms=100_000, end_ms=150_000)
        self.assertEqual(NOT_READ, row["live_start"]["players"]["Ana"]["why"])
        self.assertEqual(NOT_READ, row["first_site"]["why"])

    def test_a_round_whose_sides_were_corrected_is_not_read(self) -> None:
        row = round_of([still(Ana=A_MAIN)] * 10, attackers="Blue")
        self.assertEqual(NOT_READ, row["live_start"]["players"]["Ana"]["why"])

    def test_a_round_without_a_known_start_still_places_its_kills(self) -> None:
        row = round_of([still(Ana=A_MAIN, Cem=IN_A)] * 10, [(14_000, "Ana", "Cem")], live_start_ms=None)
        self.assertIsNone(row["live_start"])
        self.assertEqual("A Main", row["kills"][0]["killer_at"]["area"])
        self.assertEqual(NOT_READ, row["first_site"]["why"])

    def test_a_round_without_a_known_end_takes_its_own_pictures_not_a_longer_later_part(self) -> None:
        saved = save_readings([track(*[still(Ana=A_MAIN)] * 10), track(*[still(Ana=IN_B)] * 60, start=100_000)])
        row = facts(saved, [RoundPlay(1, 10_000, None, "Red")], TEAMS, AREAS)[0]
        self.assertEqual("A Main", row["live_start"]["players"]["Ana"]["area"])

    def test_passing_the_border_only_is_no_entry(self) -> None:
        moments = [still(Ana=A_MAIN)] * 3 + [still(Ana=(border_of_a(), 0.45))] * 3 + [still(Ana=A_MAIN)] * 3
        stretch = stretch_of(save_readings([track(*moments)])["readings"][0])
        self.assertEqual([Entry("Ana", "A Site", 11_500, 12_500, False)], site_entries(stretch, "Ana", 10_000, 14_000, AREAS))
        self.assertIsNone(round_of([{"Ben": B_MAIN, **spots} for spots in moments])["first_site"]["site"])


if __name__ == "__main__":
    unittest.main()
