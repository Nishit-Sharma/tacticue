"""Ability use, tested on written card readings: no picture is needed."""
from __future__ import annotations

import unittest

from wayfinder.extraction.ability_use import (
    AFTER_DEATH, BEFORE_DEATH, GONE_BEFORE, NO_CHARGE_SHOWN, NOT_SEEN, NOT_USED, UNCLEAR, USED, RoundSpan, facts,
)
from wayfinder.extraction.player_cards import (
    LEFT, NOT_READ, NOT_SHOWN, RIGHT, SLOTS, TEXT_FAILED, MapPlayer,
)

DEAD = "dead"
START = 100_000


def card(agent, look, *, ready=False, side=LEFT, place=0):
    """`look` is three charges, DEAD, or None for a card that is there but not clear."""

    alive = {DEAD: False, None: None}.get(look, True) if not isinstance(look, tuple) else True
    return {
        "side": side, "place": place, "agent": agent, "alive": alive, "ultimate_ready": ready, "health": None,
        "charges": look if isinstance(look, tuple) else (None, None, None), "name": None,
    }


def saved(pictures, not_read=(), phase="live"):
    """`pictures` are (second in the round, cards)."""

    return {"readings": [{"at_ms": START + round(1000 * at), "phase": phase, "cards": cards} for at, cards in pictures],
            "not_read": list(not_read)}


def player(name, agent, side=LEFT, sure=True):
    return MapPlayer(name, agent if sure else None, side if sure else None, sure, 9, 0)


class AbilityUseTests(unittest.TestCase):
    def one(self, agent, looks, *, ready=(), end=None, **more):
        """The facts of one player whose card looks like this, second by second."""

        ready = tuple(ready) + (False,) * (len(looks) - len(ready))
        pictures = [(at, [card(agent, look, ready=full)]) for at, (look, full) in enumerate(zip(looks, ready))]
        span = RoundSpan(1, START, START + 1000 * (len(looks) if end is None else end))
        (row,) = facts(saved(pictures, **more), [span], [player("Ann", agent)])
        (found,) = row["players"]
        self.assertEqual((found["player"], found["agent"]), ("Ann", agent))
        return found

    def uses(self, found, slot):
        """(second, charges) of every use."""

        return [((use["at_ms"] - START) / 1000, use["charges"]) for use in found["abilities"][slot]["uses"]]

    def unseen(self, rows):
        return [((row["since_ms"] - START) / 1000, (row["until_ms"] - START) / 1000, row["why"]) for row in rows]

    def last(self, found, slot):
        """(charges, second) of the last clear picture."""

        at = found["abilities"][slot]["last_seen_ms"]
        return found["abilities"][slot]["left"], at if at is None else (at - START) / 1000

    def states(self, found):
        return [found["abilities"][slot]["state"] for slot in SLOTS]

    def test_a_charge_that_goes_is_a_use_and_one_that_stays_is_none(self):
        found = self.one("sova", [(1, 2, 1)] * 3 + [(1, 1, 1)] * 3)
        self.assertEqual(self.states(found), [NOT_USED, USED, NOT_USED])
        (use,) = found["abilities"]["ability1"]["uses"]
        self.assertEqual((use["since_ms"], use["at_ms"]), (START + 2000, START + 3000))
        self.assertEqual((use["charges"], use["left"]), (1, 1))
        self.assertEqual(found["abilities"]["grenade"]["not_seen"], [])
        self.assertIsNone(found["died_ms"])

    def test_a_card_that_fades_at_death_shows_no_use(self):
        found = self.one("sova", [(1, 2, 1)] * 4 + [(0, 0, 0)] + [DEAD] * 3)
        self.assertEqual(self.states(found), [NOT_SEEN] * 3)
        self.assertEqual(self.unseen(found["abilities"]["grenade"]["not_seen"]), [(3, 5, BEFORE_DEATH)])
        self.assertEqual(self.last(found, "grenade"), (1, 3))
        self.assertEqual(found["died_ms"], START + 5000)

    def test_a_card_that_fades_when_the_round_ends_shows_no_use(self):
        found = self.one("sova", [(1, 2, 1)] * 4 + [(0, 0, 0)])
        self.assertEqual(self.states(found), [NOT_SEEN] * 3)

    def test_a_death_that_only_the_last_picture_shows(self):
        found = self.one("sova", [(1, 2, 1)] * 4 + [DEAD])
        self.assertEqual(self.states(found), [NOT_SEEN] * 3)
        self.assertEqual(found["died_ms"], START + 4000)

    def test_a_player_who_dies_has_no_ability_that_was_not_used(self):
        found = self.one("breach", [(1, 2, 1)] * 3 + [(1, 2, 0)] * 3 + [None] + [DEAD] * 3)
        self.assertEqual(self.states(found), [NOT_SEEN, NOT_SEEN, USED])
        for ability in found["abilities"].values():
            self.assertEqual(self.unseen(ability["not_seen"]), [(5, 7, BEFORE_DEATH)])
        self.assertEqual([self.last(found, slot) for slot in SLOTS], [(1, 5), (2, 5), (0, 5)])

    def test_a_player_who_was_hidden_before_the_death(self):
        found = self.one("breach", [(1, 2, 1)] * 3 + [None] * 5 + [DEAD] * 3)
        self.assertEqual(
            self.unseen(found["abilities"]["grenade"]["not_seen"]), [(2, 8, BEFORE_DEATH), (2, 8, UNCLEAR)])

    def test_the_last_moment_of_a_round_needs_a_clear_picture_close_by(self):
        close = self.one("sova", [(1, 2, 1)] * 5, end=5.4)
        self.assertEqual(self.states(close), [NOT_USED] * 3)
        self.assertEqual(self.last(close, "ability1"), (2, 4))
        far = self.one("sova", [(1, 2, 1)] * 5 + [None], ready=[True] * 5, end=6)
        self.assertEqual(self.states(far), [NOT_SEEN] * 3)
        self.assertEqual(self.unseen(far["abilities"]["ability1"]["not_seen"]), [(4, 6, UNCLEAR)])
        self.assertEqual(self.last(far, "ability1"), (2, 4))

    def test_what_was_never_seen_has_no_last_count(self):
        self.assertEqual(self.last(self.one("astra", [(None, None, None)] * 6), "grenade"), (None, None))

    def test_an_extra_picture_half_a_second_after_the_start(self):
        looks = {0.5: (2, 1, 1), 1: (1, 1, 1), 2: (1, 1, 1), 3: (1, 0, 1), 4: (1, 0, 1), 5: (1, 0, 1)}
        pictures = [(at, [card("omen", look)]) for at, look in looks.items()]
        (row,) = facts(saved(pictures), [RoundSpan(1, START, START + 6000)], [player("Ann", "omen")])
        found = row["players"][0]
        self.assertEqual([self.uses(found, slot) for slot in SLOTS], [[(1, 1)], [(3, 1)], []])
        self.assertEqual(self.states(found), [USED, USED, NOT_USED])
        flicker = {0: (2, 1, 1), 0.5: (0, 0, 0), 1: (2, 1, 1), 2: (2, 1, 1)}
        pictures = [(at, [card("omen", look)]) for at, look in flicker.items()]
        (row,) = facts(saved(pictures), [RoundSpan(1, START, START + 3000)], [player("Ann", "omen")])
        self.assertEqual([self.uses(row["players"][0], slot) for slot in SLOTS], [[], [], []])

    def test_one_picture_with_fewer_charges_is_no_use(self):
        found = self.one("sova", [(1, 2, 1)] * 3 + [(0, 0, 0)] + [(1, 2, 1)] * 3)
        self.assertEqual(self.states(found), [NOT_SEEN] * 3)
        self.assertEqual(self.unseen(found["abilities"]["ability1"]["not_seen"]), [(2, 4, UNCLEAR)])

    def test_the_lower_count_has_to_stay_a_second_and_not_two_pictures(self):
        pictures = [(at / 2, [card("sova", (1, 2, 1) if at < 6 else (0, 0, 0))]) for at in range(8)]
        (row,) = facts(saved(pictures), [RoundSpan(1, START, START + 4000)], [player("Ann", "sova")])
        self.assertEqual(self.states(row["players"][0]), [NOT_SEEN] * 3)

    def test_two_uses_between_two_pictures(self):
        found = self.one("fade", [(2, 1, 1)] * 2 + [(0, 1, 1)] * 3)
        self.assertEqual(self.uses(found, "grenade"), [(2, 2)])

    def test_two_uses_one_picture_apart(self):
        found = self.one("fade", [(2, 1, 1)] * 2 + [(1, 1, 1)] + [(0, 1, 1)] * 3)
        self.assertEqual(self.uses(found, "grenade"), [(2, 1), (3, 1)])

    def test_a_charge_that_comes_back_for_one_picture_and_goes_again_is_a_use(self):
        found = self.one("omen", [(2, 1, 1)] * 2 + [(2, 1, 0)] * 30 + [(2, 1, 1)] + [(2, 1, 0)] * 3)
        self.assertEqual(self.uses(found, "ability2"), [(2, 1), (33, 1)])
        self.assertEqual(found["abilities"]["ability2"]["back_ms"], [START + 32_000])
        self.assertFalse(found["abilities"]["ability2"]["uses"][1]["maybe_same_device"])

    def test_a_charge_on_a_card_that_is_not_clear_did_not_come_back(self):
        found = self.one("omen", [(2, 1, 0)] * 5 + [(2, None, 1)] + [(2, 1, 0)] * 5)
        self.assertEqual(found["abilities"]["ability2"]["back_ms"], [])
        self.assertEqual(self.uses(found, "ability2"), [])

    def test_a_first_card_that_is_not_clear_says_nothing(self):
        found = self.one("omen", [(None, 1, 2)] + [(2, 1, 1)] * 5)
        self.assertEqual(self.uses(found, "ability2"), [])

    def test_a_device_placed_after_it_came_back_may_be_the_same_one(self):
        looks = [(1, 1, 1)] * 2 + [(1, 1, 0)] * 25 + [(1, 1, 1)] * 5 + [(1, 1, 0)] * 3
        uses = self.one("killjoy", looks)["abilities"]["ability2"]["uses"]
        self.assertEqual([use["maybe_same_device"] for use in uses], [False, True])

    def test_an_empty_ability_at_the_start_was_not_seen(self):
        found = self.one("killjoy", [(0, 0, 0)] * 6)
        self.assertEqual(self.states(found), [NOT_SEEN] * 3)
        self.assertEqual(self.unseen(found["abilities"]["grenade"]["not_seen"]), [(0, 6, GONE_BEFORE)])
        found = self.one("killjoy", [(0, 0, 0)] * 6 + [(0, 0, 1)] * 6)
        self.assertEqual(self.states(found), [NOT_SEEN] * 3)

    def test_a_use_before_the_first_picture_is_not_seen(self):
        shown = [(at, [card("omen", (2, 1, 1))]) for at in range(1, 8)]
        later = [(at, [card("omen", (2, 1, 2))]) for at in range(50, 55)]
        rounds = [RoundSpan(1, START, START + 8000), RoundSpan(2, START + 50_000, START + 55_000)]
        first, second = (row["players"][0] for row in facts(saved(shown + later), rounds, [player("Ann", "omen")]))
        self.assertEqual(self.states(first), [NOT_USED, NOT_USED, NOT_SEEN])
        self.assertEqual(self.unseen(first["abilities"]["ability2"]["not_seen"]), [(0, 1, GONE_BEFORE)])
        self.assertEqual(self.unseen(first["ultimate"]["not_seen"]), [(0, 1, GONE_BEFORE)])
        self.assertEqual(self.states(second), [NOT_USED] * 3)
        self.assertEqual(second["ultimate"]["not_seen"], [])

    def test_the_frame_just_before_the_start_belongs_to_the_round(self):
        pictures = [(-0.01, [card("sova", (1, 2, 1))])] + [(at, [card("sova", (1, 1, 1))]) for at in range(1, 5)]
        (row,) = facts(saved(pictures), [RoundSpan(1, START, START + 5000)], [player("Ann", "sova")])
        self.assertEqual(self.uses(row["players"][0], "ability1"), [(1, 1)])

    def test_cards_out_of_sight_for_long_are_not_seen_and_never_not_used(self):
        looks = {at: (1, 2, 1) for at in (0, 1, 2, 7, 8, 9)}
        pictures = [(at, [card("sova", look)]) for at, look in looks.items()]
        hidden = {"since_ms": START + 3000, "until_ms": START + 6000, "why": NOT_SHOWN, "who": None}
        names = {"since_ms": START, "until_ms": START + 9000, "why": TEXT_FAILED, "who": None}
        (row,) = facts(saved(pictures, [names, hidden]), [RoundSpan(1, START, START + 10_000)], [player("Ann", "sova")])
        found = row["players"][0]
        self.assertEqual(self.states(found), [NOT_SEEN] * 3)
        for ability in found["abilities"].values():
            self.assertEqual(self.unseen(ability["not_seen"]), [(2, 7, NOT_SHOWN)])

    def test_a_card_that_is_missing_beside_the_others_was_not_shown(self):
        pictures = [(at, [card("omen", (2, 1, 2))] + [card("sova", (1, 2, 1))] * (at < 3)) for at in range(10)]
        people = [player("Ann", "omen"), player("Bob", "sova")]
        (row,) = facts(saved(pictures), [RoundSpan(1, START, START + 10_000)], people)
        self.assertEqual(self.states(row["players"][0]), [NOT_USED] * 3)
        for ability in row["players"][1]["abilities"].values():
            self.assertEqual(self.unseen(ability["not_seen"]), [(2, 10, NOT_SHOWN)])

    def test_stretches_that_overlap_are_told_once(self):
        found = self.one("sova", [(1, 2, 1)] * 3 + [(0, 0, 0)] + [None] * 6)
        self.assertEqual(self.unseen(found["abilities"]["grenade"]["not_seen"]), [(2, 10, UNCLEAR)])

    def test_a_card_that_is_unclear_for_long_is_not_seen(self):
        found = self.one("sova", [(1, 2, 1)] * 2 + [None] * 5 + [(1, 1, 1)] * 3)
        self.assertEqual(self.uses(found, "ability1"), [(7, 1)])
        self.assertEqual(self.states(found), [NOT_SEEN, USED, NOT_SEEN])
        self.assertEqual(self.unseen(found["abilities"]["grenade"]["not_seen"]), [(1, 7, UNCLEAR)])

    def test_a_card_missed_for_a_moment_is_still_watched(self):
        found = self.one("sova", [(1, 2, 1)] * 2 + [None] * 2 + [(1, 2, 1)] * 3)
        self.assertEqual(self.states(found), [NOT_USED] * 3)

    def test_a_player_is_followed_by_agent_when_the_cards_move(self):
        early = [card("omen", (2, 1, 2)), card("sova", (1, 2, 1), place=1), card("omen", (1, 1, 1), side=RIGHT)]
        late = [card("sova", (1, 2, 1), place=0), card("omen", (1, 1, 0), side=RIGHT)]
        pictures = [(at, early if at < 4 else late) for at in range(8)]
        people = [player("Ann", "omen"), player("Bob", "sova"), player("Cat", "omen", RIGHT)]
        (row,) = facts(saved(pictures), [RoundSpan(1, START, START + 8000)], people)
        found = {one["player"]: one for one in row["players"]}
        self.assertEqual(self.states(found["Bob"]), [NOT_USED] * 3)
        self.assertEqual(self.uses(found["Cat"], "ability2"), [(4, 1)])
        self.assertEqual([self.uses(found["Ann"], slot) for slot in SLOTS], [[], [], []])

    def test_rounds_do_not_mix(self):
        pictures = [(at, [card("sova", (1, 2, 1) if at < 5 else (0, 0, 0))]) for at in range(10)]
        rounds = [RoundSpan(1, START, START + 5000), RoundSpan(2, START + 5000, START + 10_000)]
        first, second = facts(saved(pictures), rounds, [player("Ann", "sova")])
        self.assertEqual((first["round"], second["round"]), (1, 2))
        self.assertEqual(self.states(first["players"][0]), [NOT_USED] * 3)
        self.assertEqual(self.states(second["players"][0]), [NOT_SEEN] * 3)

    def test_pictures_outside_live_play_count_for_nothing(self):
        pictures = [(at, [card("sova", (1, 2, 1) if at < 5 else (0, 0, 0))]) for at in range(10)]
        readings = saved(pictures)
        for row in readings["readings"][5:]:
            row["phase"] = "after_round"
        (row,) = facts(readings, [RoundSpan(1, START, START + 10_000)], [player("Ann", "sova")])
        self.assertEqual([self.uses(row["players"][0], slot) for slot in SLOTS], [[], [], []])
        self.assertEqual(self.states(row["players"][0]), [NOT_SEEN] * 3)

    def test_what_the_cards_cannot_show(self):
        self.assertEqual(self.states(self.one("astra", [(None, None, None)] * 6)), [NOT_SEEN] * 3)
        viper = self.one("viper", [(1, 1, 0)] * 6)
        self.assertEqual(self.states(viper), [NOT_USED, NOT_USED, NOT_SEEN])
        self.assertEqual(self.unseen(viper["abilities"]["ability2"]["not_seen"])[-1], (0, 6, NO_CHARGE_SHOWN))
        self.assertEqual(self.states(self.one("skye", [(1, 1, 2)] * 6)), [NOT_SEEN, NOT_USED, NOT_USED])
        neon = self.one("neon", [(1, 1, 1)] * 3 + [(1, 1, 0)] * 3)
        self.assertEqual(self.states(neon), [NOT_USED, NOT_USED, USED])

    def test_clove_acts_after_death(self):
        found = self.one("clove", [(1, 1, 2)] * 5 + [DEAD] * 5, ready=[True] * 7)
        self.assertEqual(self.states(found), [NOT_SEEN] * 3)
        self.assertEqual(self.unseen(found["abilities"]["ability2"]["not_seen"]),
                         [(4, 5, BEFORE_DEATH), (5, 10, AFTER_DEATH)])
        self.assertEqual(found["ultimate"]["used_ms"], [START + 7000])
        hidden = self.one("clove", [(1, 1, 2)] * 5 + [DEAD] * 5, ready=[True] * 10, end=12)
        self.assertEqual(self.unseen(hidden["ultimate"]["not_seen"]), [(9, 12, NOT_READ)])
        self.assertEqual(self.one("sova", [(1, 1, 2)] * 5 + [DEAD] * 5, end=12)["ultimate"]["not_seen"], [])

    def test_a_player_who_is_down_uses_nothing(self):
        looks = [(1, 2, 1)] * 5 + [None] * 3 + [(1, 2, 1)] * 3
        found = self.one("kayo", looks)
        self.assertIsNone(found["died_ms"])
        self.assertEqual([self.uses(found, slot) for slot in SLOTS], [[], [], []])

    def test_a_covered_card_is_no_death_and_a_revived_player_lives_on(self):
        covered = self.one("sova", [(1, 2, 1)] * 3 + [DEAD] + [(1, 2, 1)] * 3)
        self.assertIsNone(covered["died_ms"])
        self.assertEqual(self.states(covered), [NOT_USED] * 3)
        revived = self.one("sova", [(1, 2, 1)] * 3 + [DEAD] * 5 + [(1, 1, 1)] * 5 + [(1, 0, 1)] * 5)
        self.assertIsNone(revived["died_ms"])
        self.assertEqual(self.uses(revived, "ability1"), [(13, 1)])

    def test_headhunter_shots_close_together_are_one_use(self):
        counts = [8, 8, 7, 7, 6, *[5] * 7, 4, 4, 4]
        found = self.one("chamber", [(1, count, 1) for count in counts])
        self.assertEqual(self.uses(found, "ability1"), [(2, 3), (12, 1)])
        self.assertEqual([use["last_ms"] - START for use in found["abilities"]["ability1"]["uses"]], [5000, 12_000])
        two = self.one("fade", [(2, 1, 1), (2, 1, 1), (1, 1, 1), (1, 1, 1), (0, 1, 1), (0, 1, 1)])
        self.assertEqual(self.uses(two, "grenade"), [(2, 1), (4, 1)])

    def test_when_the_ultimate_was_ready_and_used(self):
        looks = [(1, 2, 1)] * 10
        held = self.one("sova", looks, ready=[True] * 10)["ultimate"]
        self.assertEqual((held["ready_ms"], held["ready_at_start"], held["used_ms"]), (START, True, []))
        used = self.one("sova", looks, ready=[False] * 4 + [True] + [False] * 5)["ultimate"]
        self.assertEqual((used["ready_ms"], used["ready_at_start"], used["used_ms"]),
                         (START + 4000, False, [START + 5000]))
        never = self.one("sova", looks)["ultimate"]
        self.assertEqual((never["ready_ms"], never["used_ms"], never["not_seen"]), (None, [], []))

    def test_an_ultimate_that_goes_with_the_player_was_not_seen(self):
        looks = [(1, 2, 1)] * 5 + [DEAD] * 5
        kept = self.one("sova", looks, ready=[True] * 10)["ultimate"]
        self.assertEqual((kept["used_ms"], kept["not_seen"]), ([], []))
        gone = self.one("sova", looks, ready=[True] * 5)["ultimate"]
        self.assertEqual((gone["used_ms"], self.unseen(gone["not_seen"])), ([], [(4, 5, BEFORE_DEATH)]))
        self.assertEqual((kept["ready_at_death"], gone["ready_at_death"], gone["ready_last"]), (True, None, True))

    def test_whether_the_ultimate_was_ready_when_the_player_died(self):
        looks = [(1, 2, 1)] * 5 + [DEAD] * 5
        never = self.one("sova", looks)["ultimate"]
        self.assertEqual((never["ready_at_death"], never["ready_last"], never["not_seen"]), (False, False, []))
        # A death gives a point, so a ring that is full only afterwards may have been filled by it.
        filled = self.one("sova", looks, ready=[False] * 5 + [True] * 5)["ultimate"]
        self.assertEqual((filled["ready_at_death"], filled["ready_ms"]), (None, START + 5000))
        alive = self.one("sova", [(1, 2, 1)] * 5, ready=[True] * 5)["ultimate"]
        self.assertEqual(
            (alive["ready_at_death"], alive["ready_last"], alive["last_seen_ms"]), (None, True, START + 4000))

    def test_a_dead_player_whose_ultimate_is_not_shown(self):
        looks = [(1, 2, 1)] * 5 + [DEAD]
        found = self.one("sova", looks, ready=[True] * 5 + [None])["ultimate"]
        self.assertEqual((found["ready_at_death"], found["used_ms"]), (None, []))
        self.assertEqual(self.unseen(found["not_seen"]), [(4, 5, BEFORE_DEATH)])

    def test_a_ring_on_a_card_that_is_neither_alive_nor_dead_is_not_the_living_player(self):
        faint = {**card("neon", None, ready=True), "alive": None}
        pictures = [(at, [card("neon", (1, 1, 1))]) for at in range(3)] + [(3, [faint])]
        pictures += [(at, [card("neon", DEAD, ready=True)]) for at in range(4, 7)]
        (row,) = facts(saved(pictures), [RoundSpan(1, START, START + 7000)], [player("Ann", "neon")])
        found = row["players"][0]["ultimate"]
        self.assertEqual(
            (found["ready_last"], found["last_seen_ms"], found["ready_at_death"]), (False, START + 2000, None))
        pictures = [(at, [card("neon", (1, 1, 1), ready=True)]) for at in range(3)] + pictures[3:]
        (row,) = facts(saved(pictures), [RoundSpan(1, START, START + 7000)], [player("Ann", "neon")])
        found = row["players"][0]["ultimate"]
        self.assertEqual((found["last_seen_ms"], found["ready_at_death"]), (START + 2000, True))

    def test_a_round_that_was_not_read(self):
        readings = saved([(at, [card("sova", (1, 2, 1))]) for at in range(5)])
        outside, longer, unknown = facts(readings, [
            RoundSpan(1, START + 60_000, START + 90_000), RoundSpan(2, START, START + 30_000),
            RoundSpan(3, None, START),
        ], [player("Ann", "sova")])
        for row in (outside, longer, unknown):
            found = row["players"][0]
            self.assertEqual(self.states(found), [NOT_SEEN] * 3)
            self.assertIsNone(found["died_ms"])
        self.assertEqual(self.unseen(outside["players"][0]["abilities"]["grenade"]["not_seen"]), [(60, 90, NOT_READ)])
        self.assertEqual(self.unseen(outside["players"][0]["ultimate"]["not_seen"]), [(60, 90, NOT_READ)])
        self.assertEqual(self.unseen(longer["players"][0]["abilities"]["grenade"]["not_seen"]), [(4, 30, NOT_READ)])
        self.assertEqual(unknown["players"][0]["ultimate"]["not_seen"][0]["why"], NOT_READ)

    def test_an_agent_without_a_sure_player_has_no_name(self):
        pictures = [(at, [card("sova", (1, 2, 1) if at < 3 else (1, 1, 1))]) for at in range(6)]
        (row,) = facts(saved(pictures), [RoundSpan(1, START, START + 6000)], [player("Ann", "sova", sure=False)])
        self.assertEqual([(one["player"], one["agent"]) for one in row["players"]], [(None, "sova")])
        self.assertEqual(self.uses(row["players"][0], "ability1"), [(3, 1)])

    def test_two_teammates_with_one_agent_in_a_picture_are_misread(self):
        twice = [card("sova", (1, 2, 1)), card("sova", (0, 0, 0), place=1)]
        pictures = [(at, twice if at in (3, 4) else [card("sova", (1, 2, 1))]) for at in range(8)]
        (row,) = facts(saved(pictures), [RoundSpan(1, START, START + 8000)], [player("Ann", "sova")])
        self.assertEqual(self.states(row["players"][0]), [NOT_USED] * 3)


if __name__ == "__main__":
    unittest.main()
