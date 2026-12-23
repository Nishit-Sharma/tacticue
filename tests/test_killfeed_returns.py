"""A row can show a player who comes back, and a row with two teammates can be a revive or a real kill."""
import unittest
from dataclasses import replace

from tests.test_killfeed_onset import NEAR_MS, PLAYERS, Scene
from wayfinder.extraction.vision import NO_KILLS


def scene(*rows, options=None, **agents):
    """Rows as in Scene, with the agents of some players changed."""

    return Scene(*rows, players={name: replace(player, agent=agents.get(name, player.agent))
                                 for name, player in PLAYERS.items()}, **(options or {}))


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

    def test_a_ring_that_shows_late_still_asks_for_a_check(self):
        """The ring is clear from 1.6 seconds after the first read on. A failed text read ends the row before that."""

        for agent in ("Clove", "Phoenix", "KAY/O"):
            for failed in ((), (41_200,)):
                with self.subTest(agent=agent, failed=failed):
                    found = scene(("Alpha", "Delta", 40_000, 45_000, 0, "ring"), Delta=agent,
                                  options={"washed": ((40_000, 41_900),), "failed": failed})
                    self.assertEqual([row[:2] for row in found.starts()], [("Alpha", "Delta")])
                    self.assertEqual(len([text for text in found.unknowns if "Delta may have come back" in text]), 1)

    def test_a_death_after_a_knockdown_asks_for_no_check(self):
        """The row of the death is unread for a moment, so that only the ring row above it is read."""

        death = ("Alpha", "Echo", 41_500, 46_500, 0)
        found = scene(("Alpha", "Echo", 40_000, 45_000, 0, "ring"), death, options={"missed": {(death, 43_600)}})
        self.assertEqual([row[:2] for row in found.starts()], [("Alpha", "Echo")])
        self.assertEqual(found.unknowns, ())

    def test_a_knockdown_after_an_earlier_kill_by_the_same_opponent_asks_for_no_check(self):
        found = scene(("Alpha", "Echo", 40_000, 45_000, 0), ("Alpha", "Echo", 47_000, 52_000, 0, "ring"))
        self.assertEqual([row[:2] for row in found.starts()], [("Alpha", "Echo")])
        self.assertEqual(found.unknowns, ())


class TeammateTests(unittest.TestCase):
    def test_a_revive_does_not_hide_an_unread_row(self):
        found = scene(
            ("Alpha", "Delta", 40_000, 45_000, 99_000), ("Bravo", "Echo", 40_100, 45_100, 0),
            ("Charlie", "Echo", 40_200, 45_200, 0, "ring"), Charlie="Sage",
        )
        self.assertEqual([row[:2] for row in found.starts()], [("Bravo", "Echo")])
        notice, = found.unknowns
        self.assertRegex(notice, "a killfeed row could not be read from 0:00:40 to 0:00:44, so a kill there may be missing$")

    def test_a_kill_first_misread_as_two_teammates_keeps_its_time(self):
        for agent in ("Omen", "Sage"):
            for ring in ((), ("ring",)):
                for start_ms, times in ((40_000, (40_400,)), (40_000, (40_400, 41_200, 42_000)), (66_300, (66_800,))):
                    with self.subTest(agent=agent, ring=ring, times=times):
                        found = scene(("Alpha", "Delta", start_ms, start_ms + 3_650, 0, *ring), Charlie=agent,
                                      options={"misread": {time: {"Alpha": "Charlie"} for time in times}})
                        (killer, victim, found_ms), = found.starts()
                        self.assertEqual((killer, victim), ("Alpha", "Delta"))
                        self.assertLessEqual(abs(found_ms - start_ms), NEAR_MS)

    def test_a_death_while_the_row_of_the_revive_still_shows_keeps_its_time(self):
        found = scene(("Charlie", "Delta", 43_000, 48_000, 0, "ring"), ("Bravo", "Delta", 47_900, 52_900, 0), Charlie="Sage")
        (killer, _victim, found_ms), = found.starts()
        self.assertEqual(killer, "Bravo")
        self.assertLessEqual(abs(found_ms - 47_900), NEAR_MS)

    def test_a_teammate_kill_behind_a_soft_picture_moves_no_other_kill(self):
        found = scene(
            ("Echo", "Alpha", 36_150, 41_150, 38_750), ("Bravo", "Alpha", 38_750, 43_550, 40_450),
            ("Delta", "Charlie", 39_900, 44_800, 0), ("Echo", "Bravo", 40_900, 45_700, 0),
            options={"soft": ((38_500, 40_900),)},
        )
        self.assertEqual(found.starts(), [("Echo", "Alpha", 36_200), ("Echo", "Bravo", 40_900)])

    def test_a_row_outside_the_time_when_kills_count_is_not_named(self):
        for start_ms, options in ((27_000, {"from_ms": 20_000}), (67_300, {"until_ms": 76_000})):
            with self.subTest(start_ms=start_ms):
                found = scene(("Charlie", "Delta", start_ms, start_ms + 2_600, 0), options=options)
                self.assertEqual(found.starts(), [])
                self.assertEqual(row_notices(found), ())

    def test_a_row_that_freezes_on_screen_is_named_once(self):
        found = scene(("Charlie", "Delta", 40_000, 52_000, 0))
        self.assertEqual(found.starts(), [])
        self.assertEqual(len(row_notices(found)), 1)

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
