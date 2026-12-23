"""Made-up rounds on a made-up map: whatever `facts` says of a site is true, or it says it does not know.

The true border of a site lies somewhere in the strip that `MapAreas.on_site` itself calls "only its border". Nobody
moves faster than a player runs. Site, player and time must all be true. The named tests are the smallest rounds
that once broke a rule.
"""
from __future__ import annotations

import unittest

from hypothesis import given, settings, strategies as st

from tests.test_position_facts import CALLOUTS, hall, reading
from wayfinder.map_areas import MapAreas, Marker, callout_markers
from wayfinder.position_facts import BACK_MS, BACK_PICTURES, COMMIT_MS, NOT_READ, RoundPlay, facts, save_readings

LANE = 0.62  # everybody walks along the bottom of the hall, through the door
STEP, SPEED = 500, 0.05 / 2  # shares of the plan in half a second; running is about 20 of 380 pixels a second
TEAMS = {"Ana": "Red", "Ben": "Red", "Dan": "Red", "Eve": "Red", "Fay": "Red", "Cem": "Blue"}
START = 10_000


def lane(name: str, first: float, last: float) -> list[Marker]:
    return [Marker(name, first + k / 190, LANE) for k in range(int((last - first) * 190) + 1)]


KNOWN = MapAreas(hall(), callout_markers(CALLOUTS), [
    *lane("A Site", 0.07, 0.17), *lane("A Main", 0.24, 0.45), *lane("B Main", 0.55, 0.76), *lane("B Site", 0.83, 0.93),
])
LEFT = [u / 1000 for u in range(500) if KNOWN.on_site(u / 1000, LANE)[0]][-1]
SURE = [u / 1000 for u in range(500) if KNOWN.on_site(u / 1000, LANE)[1]][-1]


def walk(stops, count: int) -> list[float]:
    """A place every half second: from stop to stop, waiting at each."""
    here, out = stops[0][0], []
    for aim, wait in stops:
        while abs(aim - here) > SPEED:
            out.append(here)
            here += SPEED if aim > here else -SPEED
        here = aim
        out += [here] * wait
    return (out + [here] * count)[:count]


def truth(paths, alive, border: float):
    """The entries that were first, and the ones that made the first commitment, as (time, player, site)."""
    entries = []
    for name, path in paths.items():
        before = ""
        for index, u in enumerate(path):
            site = ("A Site" if u < border else "B Site" if u > 1 - border else "") if alive(name, index) else ""
            if site and site != before:
                entries.append((START + index * STEP, name, site))
            before = site
    pairs = [two for one in entries for two in entries if one[2] == two[2] and one[1] != two[1] and 0 <= two[0] - one[0] <= COMMIT_MS]
    return tuple([row for row in rows if row[0] == min(rows)[0]] for rows in (entries, pairs))


stops = st.lists(
    st.tuples(st.sampled_from([0.1, 0.16, (SURE + LEFT) / 2, LEFT, 0.3, 0.4, 0.6, 0.7, 1 - LEFT, 0.84, 0.9]), st.integers(1, 24)),
    min_size=1, max_size=4,
)
gaps = st.lists(st.tuples(st.integers(0, 59), st.integers(1, 20)), max_size=2)
rounds = st.fixed_dictionaries({
    "stops": st.tuples(stops, stops, stops),
    "gaps": st.tuples(gaps, gaps, gaps),
    "border": st.floats(0.05, 0.95),
    "unread": st.tuples(st.integers(0, 12), st.integers(0, 12)),
    "hole": st.none() | st.tuples(st.integers(15, 40), st.integers(1, 12)),
    "killed": st.none() | st.tuples(st.sampled_from(["Ana", "Ben"]), st.integers(1, 40), st.none() | st.integers(5, 15)),
})


def said_and_true(paths, unseen=None, border=None, read=None, hole=(), kills=(), back=None, players=TEAMS, areas=KNOWN):
    """`read` are the first and last picture, `hole` those between that nobody read, `back` when a dead player returns.

    A return that hardly any picture shows cannot be noticed, so it does not happen here.
    """
    count = len(paths["Ana"])
    paths = {name: [0.5] * count for name in ("Dan", "Eve", "Fay")} | paths
    dead_from = {victim: (at - START) // STEP for at, _, victim in kills}

    pictures = [index for index in range(*(read or (0, count))) if index not in hole]
    if back is not None:
        victim = kills[0][2]
        again = [i for i in pictures if i >= max(back, dead_from[victim] + BACK_MS // STEP) and i not in (unseen or {}).get(victim, ())]
        back = back if len(again) >= BACK_PICTURES else None

    def alive(name, index):
        return index < dead_from.get(name, count) or (back is not None and index >= back)

    parts = [[]]
    for index in range(*(read or (0, count))):
        if index in hole:
            parts.append([])
            continue
        spots = {n: (path[index], LANE) for n, path in paths.items() if index not in (unseen or {}).get(n, ()) and alive(n, index)}
        parts[-1].append((START + index * STEP, reading(spots)))
    row = RoundPlay(1, START, START + (count - 1) * STEP, "Red", tuple(kills))
    said = facts(save_readings(parts), [row], players, areas)[0]
    return (said["first_site"], said["commitment"]), truth(paths, alive, border or (SURE + LEFT) / 2)


def untrue(said, true) -> str:
    """What is wrong with a fact, or ""."""
    if said["site"] is None:
        return ""
    if said["site"] not in ({site for *_, site in true} or {"none"}):
        return "site"
    if said["site"] == "none":
        return ""
    if not said.get("maybe_since_ms", said["at_ms"]) - STEP <= true[0][0] <= said["at_ms"] + STEP:  # to within one picture
        return "time"
    named = {said["player"]} if said["player"] else set(said["either"])
    return "" if named & {name for _, name, _ in true} else "player"


def made_up(made) -> tuple:
    paths = {name: walk(way, 60) for name, way in zip(("Ana", "Ben", "Dan"), made["stops"])}
    unseen = {n: {i for first, long in rows for i in range(first, first + long)} for n, rows in zip(paths, made["gaps"])}
    victim, died, away = made["killed"] or ("Ana", 60, None)
    hole = range(made["hole"][0], sum(made["hole"])) if made["hole"] else ()
    return said_and_true(
        paths, unseen, SURE + made["border"] * (LEFT - SURE), (made["unread"][0], 60 - made["unread"][1]), hole,
        [(START + died * STEP, "Cem", victim)] if made["killed"] else (), died + away if away else None,
    )


class Generated(unittest.TestCase):
    def check(self, *given, **changes):
        said, true = said_and_true(*given, **changes)
        self.assertEqual(["", ""], [untrue(*pair) for pair in zip(said, true)], (said, true))
        return said

    def test_waiting_on_the_border_is_not_being_in_the_site(self):
        self.check({"Ana": [LEFT] * 40 + [0.16] * 10, "Ben": [0.7] * 10 + walk([(0.7, 1), (0.9, 1)], 40)}, border=SURE + 0.001)

    def test_two_who_wait_and_then_go_in_together_are_a_commitment(self):
        self.check({"Ana": [LEFT] * 40 + [0.16] * 10, "Ben": [0.3] * 40 + walk([(0.3, 1), (0.16, 1)], 10)}, border=SURE + 0.001)

    def test_a_round_that_goes_on_after_the_last_picture(self):
        said = self.check({"Ana": walk([(0.4, 25), (0.1, 1)], 60), "Ben": [0.4] * 60}, read=(0, 20))
        self.assertEqual([NOT_READ, NOT_READ], [fact["why"] for fact in said])

    def test_a_round_that_begins_before_the_first_picture(self):
        said = self.check({"Ana": walk([(0.1, 5), (0.4, 1)], 60), "Ben": walk([(0.6, 40), (0.9, 1)], 60)}, read=(25, 60))
        self.assertEqual(NOT_READ, said[0]["why"])

    def test_a_round_that_was_read_in_two_parts(self):
        paths = {"Ana": walk([(0.4, 10), (0.1, 1)], 60), "Ben": [0.4] * 60}
        self.assertEqual("A Site", self.check(paths, hole=range(45, 55))[0]["site"], "both parts count")
        paths = {"Ana": walk([(0.4, 45), (0.1, 1)], 70), "Ben": walk([(0.7, 10), (0.9, 3), (0.7, 1)], 70)}
        self.assertEqual((None, NOT_READ), tuple(self.check(paths, hole=range(5, 40))[0][key] for key in ("site", "why")))

    def test_a_player_who_comes_back_to_life(self):
        self.check({"Ana": walk([(0.4, 45), (0.1, 5)], 70), "Ben": walk([(0.6, 20), (0.9, 5)], 70)},
                   kills=[(START + 4 * STEP, "Cem", "Ben")], back=10)

    def test_an_attacker_of_whom_there_are_no_readings(self):
        paths = {"Ana": walk([(0.4, 20), (0.1, 5)], 60), "Ben": [0.4] * 60}
        everybody = {**{name: team for name, team in TEAMS.items() if name != "Fay"}, "Gil": "Red"}
        first, commitment = self.check(paths, players=everybody)
        self.assertEqual((None, "Gil", "A Site"), (first["site"], first["who"], first["seen"]["site"]))
        self.assertIsNone(commitment["site"])

    def test_an_attacker_who_is_missing_from_the_list(self):
        paths = {"Ana": walk([(0.4, 20), (0.1, 5)], 60), "Ben": [0.4] * 60}
        four = {name: team for name, team in TEAMS.items() if name != "Fay"}
        first, commitment = self.check(paths, players=four)
        self.assertEqual((None, None, "A Site"), (first["site"], first["who"], first["seen"]["site"]))
        self.assertIsNone(commitment["site"])
        self.assertEqual("none", self.check({"Ana": [0.4] * 60, "Ben": [0.4] * 60}, players=four)[1]["site"], "one alone is none")

    def test_a_site_whose_borders_are_not_known(self):
        plan = hall()
        plan[300:340, 30:60] = plan[300:340, 455:485] = (110, 150, 150, 255)
        callouts = callout_markers({name: (u, 0.6, 0) for name, (u, _, _) in CALLOUTS.items()})
        areas = MapAreas(plan, callouts, [*lane("A Site", 0.07, 0.17), *lane("A Main", 0.24, 0.45), *lane("B Main", 0.55, 0.76)])
        for there in (0.86, 0.76):  # beside the planting field, and as far from the site's point as it may reach
            self.check({"Ana": walk([(0.4, 30), (0.1, 5)], 50), "Ben": walk([(0.7, 4), (there, 1)], 50)}, areas=areas, border=0.245)

    def test_somebody_already_in_the_site_when_first_seen_did_not_come_in_then(self):
        self.check({"Ana": [0.1] * 60, "Ben": walk([(0.4, 14), (0.1, 5)], 60)}, {"Ana": range(24)})

    def test_two_who_come_in_at_once_are_both_named(self):
        first, _ = self.check({"Ana": walk([(0.4, 14), (0.1, 5)], 60), "Ben": walk([(0.4, 14), (0.1, 5)], 60)})
        self.assertEqual(("A Site", None, ["Ana", "Ben"]), (first["site"], first["player"], first["either"]))

    def test_a_step_over_the_border_that_no_picture_shows(self):
        out = LEFT + 0.005
        for missed in ((), (11,), (11, 12)):  # half a second between pictures, or one or two in which Ana was not found
            ana = [out] * 11 + [SURE - 0.01] * len(missed) + [out] * (49 - len(missed))
            said, _ = said_and_true({"Ana": ana, "Ben": walk([(0.6, 20), (0.9, 5)], 60)}, {"Ana": missed})
            self.assertEqual((None, "Ana", "B Site"), (said[0]["site"], said[0]["who"], said[0]["seen"]["site"]), missed)

    def test_an_attacker_without_a_name_is_not_in_the_list_of_names(self):
        paths = {"Ana": walk([(0.4, 20), (0.1, 5)], 60), "Ben": walk([(0.4, 22), (0.1, 5)], 60)}
        said, _ = said_and_true(paths, players={name: team for name, team in TEAMS.items() if name != "Fay"})
        self.assertEqual(("A Site", None, None), tuple(said[1][key] for key in ("site", "player", "either")))

    def test_standing_in_a_site_is_not_coming_in_again(self):
        paths = {"Ana": [0.4] * 10 + [0.1] * 20, "Ben": [0.4] * 24 + [0.1] * 6}
        track = [(START + k * 1000, reading({"Dan": (0.5, LANE), "Eve": (0.5, LANE), "Fay": (0.5, LANE)} | {n: (p[k], LANE) for n, p in paths.items()})) for k in range(30)]
        said = facts(save_readings([track], 1000), [RoundPlay(1, START, START + 29_000, "Red")], TEAMS, KNOWN)[0]
        self.assertEqual({"site": "none"}, said["commitment"], "fourteen seconds apart, one picture a second")

    @settings(max_examples=250, deadline=None, derandomize=True)
    @given(made=rounds)
    def test_whatever_is_said_is_true(self, made):
        said, true = made_up(made)
        self.assertEqual(["", ""], [untrue(*pair) for pair in zip(said, true)], (said, true))


if __name__ == "__main__":
    unittest.main()
