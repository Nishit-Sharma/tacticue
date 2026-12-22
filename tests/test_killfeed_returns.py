"""A row can show a player who comes back, and a row with two teammates can be a revive or a real kill."""
import unittest
from dataclasses import replace

from tests.test_killfeed_onset import PLAYERS, Scene
from wayfinder.extraction.vision import NO_KILLS


def scene(*rows, **agents):
    """Rows as in Scene, with the agents of some players changed."""

    return Scene(*rows, players={name: replace(player, agent=agents.get(name, player.agent))
                                 for name, player in PLAYERS.items()})


def row_notices(found):
    """The notices about rows, without the line for a map that has no kills at all."""

    return tuple(text for text in found.unknowns if NO_KILLS not in text)


class ReturnTests(unittest.TestCase):
    def test_a_phoenix_who_falls_in_his_ultimate_is_no_kill_and_his_real_death_is(self):
        found = scene(("Alpha", "Delta", 40_000, 45_000, 0, "ring"), ("Bravo", "Delta", 47_000, 52_000, 0), Delta="Phoenix")
        self.assertEqual([row[:2] for row in found.starts()], [("Bravo", "Delta")])
        self.assertEqual(found.unknowns, ())

    def test_a_ring_on_any_other_agent_stays_a_kill_and_asks_for_a_check(self):
        for agent in ("Raze", "Clove", None):
            with self.subTest(agent=agent):
                found = scene(("Alpha", "Delta", 40_000, 45_000, 0, "ring"), Delta=agent)
                (killer, victim, _start_ms), = found.starts()
                self.assertEqual((killer, victim), ("Alpha", "Delta"))
                notice, = found.unknowns
                self.assertRegex(
                    notice, r"^Ascent round 1: the row that shows Alpha killing Delta at 0:00:(39\.9|40\.0)00 has a sign "
                    "that Delta may have come back. It is counted as a kill, so check whether it was one$"
                )

    def test_an_ordinary_kill_asks_for_no_check(self):
        for agent in ("Raze", "Clove", "Phoenix", "KAY/O", None):
            with self.subTest(agent=agent):
                found = scene(("Alpha", "Delta", 40_000, 45_000, 0), Delta=agent)
                self.assertEqual([row[:2] for row in found.starts()], [("Alpha", "Delta")])
                self.assertEqual(found.unknowns, ())


class TeammateTests(unittest.TestCase):
    def test_a_teammate_killed_by_an_ability_is_named(self):
        found = scene(("Charlie", "Delta", 40_000, 45_000, 0), ("Alpha", "Charlie", 41_600, 46_600, 0))
        self.assertEqual([row[:2] for row in found.starts()], [("Alpha", "Charlie")])
        notice, = row_notices(found)
        self.assertRegex(
            notice, r"^Ascent round 1: a killfeed row shows two teammates, Charlie and Delta, at 0:00:40\.\d00, without a "
            "sign that Charlie brought Delta back. It is not counted, so check whether Charlie killed Delta$",
        )

    def test_a_revive_is_not_named(self):
        for name, rows, agents in (
            ("the ring shows", ("Charlie", "Delta", 40_000, 45_000, 0, "ring"), {}),
            ("Sage only ever revives a teammate", ("Charlie", "Delta", 40_000, 45_000, 0), {"Charlie": "Sage"}),
        ):
            with self.subTest(name):
                found = scene(rows, **agents)
                self.assertEqual(found.starts(), [])
                self.assertEqual(row_notices(found), ())

    def test_a_row_with_two_teammates_for_less_than_a_second_is_not_named(self):
        found = scene(("Charlie", "Delta", 40_000, 40_700, 0))
        self.assertEqual(found.starts(), [])
        self.assertEqual(row_notices(found), ())

    def test_a_moment_read_as_two_teammates_does_not_hide_an_unread_row(self):
        """The name of a third player stands on the row for one sample, and its own names are never read."""

        unread = ("Alpha", "Delta", 40_000, 45_000, 99_000)
        found = scene(unread, ("Charlie", "Delta", 40_300, 40_900, 0))
        self.assertEqual(found.starts(), [])
        notice, = row_notices(found)
        self.assertRegex(notice, "a killfeed row could not be read from 0:00:4[01] to 0:00:44, so a kill there may be missing$")

    def test_a_revived_player_can_be_killed_again_by_the_same_opponent(self):
        found = scene(
            ("Alpha", "Delta", 40_000, 45_000, 0), ("Charlie", "Delta", 43_000, 48_000, 0, "ring"),
            ("Alpha", "Delta", 50_000, 55_000, 0), Charlie="Sage",
        )
        self.assertEqual([row[:2] for row in found.starts()], [("Alpha", "Delta"), ("Alpha", "Delta")])


if __name__ == "__main__":
    unittest.main()
