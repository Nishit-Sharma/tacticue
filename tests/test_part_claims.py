"""Part "claims": what the report counts from rounds, and in which words. No test here has a key or an official record."""
from __future__ import annotations

import unittest

from tests.parts import OPPONENT, TARGET, PartCase, first_kill, round_, save_rounds
from tests.scoreboard_video import app

ACE, SECOND = TARGET[:2]
THEIRS = OPPONENT[0]


class ClaimTests(PartCase):
    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        cls.built.analysis()

    def test_one_round_is_told_as_one_round(self):
        game_id, = save_rounds(self.built, ("Ascent", [round_(13, "us", "attack", first_kill(ACE))]))
        won, first = self.claim("rounds_won"), self.claim("first_kills", player=ACE)
        for claim in (won, first):
            with self.subTest(claim["kind"]):
                self.assertEqual(self.counted(claim), (1, 1, [13], [], []))
                self.assertEqual((claim["side"], claim["official_map"], claim["maps"]), ("attack", "Ascent", 1))
                self.assertIn("In round 13", claim["text"])
                self.assertNotRegex(claim["text"], r"\d of \d|%|usually|often|always|tend")
                row, = claim["rounds"]
                self.assertEqual(row["map_game_id"], str(game_id))
                self.assertEqual(self.built.service().evidence_artifact(row["clip"])[1], "video/mp4")
        self.assertIn(ACE, first["text"])

    def test_a_count_needs_three_rounds_for_it_and_four_in_all_and_a_percentage_needs_fifteen(self):
        def rounds(wins, played, first=1, side="attack"):
            return [round_(number, "us" if number < first + wins else "them", side, first_kill(ACE if number < first + wins else THEIRS))
                    for number in range(first, first + played)]

        cases = (  # maps, count, out of, whether "x of y" is said, whether a percentage is
            ([("Ascent", rounds(2, 6))], 2, 6, False, False),
            ([("Ascent", rounds(3, 3))], 3, 3, False, False),
            ([("Ascent", rounds(3, 4))], 3, 4, True, False),
            ([("Ascent", rounds(4, 6))], 4, 6, True, False),
            ([("Ascent", rounds(5, 8)), ("Bind", rounds(4, 6))], 9, 14, True, False),
            ([("Ascent", rounds(5, 8)), ("Bind", rounds(4, 7))], 9, 15, True, True),
        )
        for maps, count, played, says_count, says_share in cases:
            for kind, player in (("rounds_won", None), ("first_kills", ACE)):
                with self.subTest(kind, count=count, out_of=played):
                    save_rounds(self.built, *maps)
                    part = self.part()
                    together = [row for row in self.claims(kind, side="attack", player=player, part=part) if row["maps"] == len(maps)]
                    self.assertEqual(len(together), 1, together)
                    claim, = together
                    self.assertEqual((claim["count"], claim["out_of"]), (count, played))
                    self.assertEqual((len(claim["rounds"]), len(claim["against"])), (count, played - count))
                    self.assertEqual(f"{count} of {played}" in claim["text"], says_count, claim["text"])
                    self.assertEqual("%" in claim["text"], says_share, claim["text"])
                    if not says_count:
                        self.assertRegex(claim["text"], "rounds 1, 2|rounds 1 and 2|rounds 1 to 3|rounds 1, 2,? (and )?3")
                    if says_share:
                        self.assertIn("60%", claim["text"])

    def test_overtime_counts_and_unknown_rounds_are_left_out_by_name(self):
        rounds = [round_(number, "us", "defense", first_kill(ACE)) for number in range(13, 17)]
        rounds += [round_(17, None, "defense", first_kill(SECOND)), round_(18, "them", None, first_kill(THEIRS)),
                   round_(25, "us", "defense", first_kill(ACE)), round_(26, "them", "attack", first_kill(THEIRS)),
                   round_(27, None, "defense", first_kill(ACE)), round_(28, "us", None, first_kill(ACE))]
        save_rounds(self.built, ("Ascent", rounds))
        # Round 18 has the side of its half. In overtime, nothing says the side of round 28.
        won = self.claim("rounds_won", side="defense")
        self.assertEqual(self.counted(won), (5, 6, [13, 14, 15, 16, 25], [18], [17, 27, 28]))
        self.assertTrue(all(row["reason"] for row in won["left_out"]))
        first = self.claim("first_kills", side="defense", player=ACE)
        self.assertEqual(self.counted(first), (6, 8, [13, 14, 15, 16, 25, 27], [17, 18], [28]))
        self.assertEqual(self.counted(self.claim("rounds_won", side="attack")), (0, 1, [], [26], [28]))


if __name__ == "__main__":
    unittest.main()
