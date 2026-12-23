"""What the second review of the ability use facts found at 9cf4340, one written case each."""
from __future__ import annotations

import unittest

from tests.test_ability_use import DEAD, START, card, player, saved
from wayfinder.extraction.ability_use import NOT_SEEN, NOT_USED, RoundSpan, facts

FULL = (1, 2, 1)


def one(agent, looks, end=None, other=()):
    """`looks` are (second, look, ring)."""

    rows = [(at, [card(agent, look, ready=ready)]) for at, look, ready in [*looks, *other]]
    span = RoundSpan(1, START, START + 1000 * (end or len(looks)))
    return facts(saved(rows), [span], [player("Ann", agent)])[0]["players"][0]


class SecondReviewTests(unittest.TestCase):
    def told(self, ultimate, second):
        """Whether a use at this second is inside something the facts say."""

        rows = [*zip(ultimate["used_since_ms"], ultimate["used_ms"])]
        rows += [(row["since_ms"], row["until_ms"]) for row in ultimate["not_seen"]]
        return any(a <= START + 1000 * second <= b for a, b in rows)

    def test_1_reyna_heals_during_empress_without_losing_a_charge(self):
        found = one("reyna", [(at, (1, 2, 2), at < 5) for at in range(20)])
        self.assertEqual([found["abilities"][slot]["state"] for slot in ("ability1", "ability2")], [NOT_SEEN] * 2)

    def test_2_phoenix_dies_just_after_his_ultimate_ended(self):
        looks = [(at, FULL, True) for at in range(19)] + [(at, DEAD, False) for at in range(19, 30)]
        self.assertTrue(self.told(one("phoenix", looks)["ultimate"], 9))

    def test_3_phoenix_was_running_before_the_cards_went_away(self):
        looks = [(at, FULL, True) for at in range(31)]
        self.assertTrue(self.told(one("phoenix", looks, 40)["ultimate"], 23))

    def test_4_clove_is_back_when_the_round_ends(self):
        looks = [(at, (1, 1, 2), True) for at in range(10)] + [(at, DEAD, True) for at in range(10, 13)]
        looks += [(at, (1, 1, 2), True) for at in range(13, 15)]
        self.assertTrue(self.told(one("clove", looks)["ultimate"], 12))

    def test_5_one_misread_card_does_not_silence_the_map(self):
        misread = [(200, (2, 2, 1), False)]
        found = one("sova", [(at, FULL, False) for at in range(10)], other=misread)
        self.assertEqual(found["abilities"]["grenade"]["state"], NOT_USED)


if __name__ == "__main__":
    unittest.main()
