"""Part "reanalysis": what a person corrected holds when the recording is analyzed again, and is never dropped in silence."""
from __future__ import annotations

import json
import unittest

from tests.parts import OPPONENT, TARGET, PartCase, first_kill, round_, save_rounds, waits_for
from tests.scoreboard_video import app
from tests.test_machine_read_reanalysis import ReanalysisCase

ACE, SECOND, THIRD = TARGET[:3]


class AnalyzedAgainTests(PartCase, ReanalysisCase):
    """The recording itself is analyzed again, by the same version and by others."""

    @waits_for("reanalysis")
    def test_corrections_hold_after_every_new_analysis(self):
        self.built = self.recording.built
        self.recording.analyze()
        game_id, = self.recording.games()
        scores = lambda part: [(row["score_before"], row["score_after"]) for row in part["rounds"]]
        before = scores(self.part())
        self.correct(game_id, self.key(2, 0), {"killer": THIRD, "killer_role": "target_team"})
        self.correct(game_id, self.key(1), {"winner": "opponent"})
        # Which team has which number was proven by the winners that the app read, so a corrected one may not turn it around.
        self.assertEqual(scores(self.part()), before)
        for reader in ("plain", "hidden start", "other winner", "late", "plain"):
            with self.subTest(reader=reader):
                source = self.recording.analyze(reader)
                self.assertEqual(source["status"], "completed", source["error"])
                part = self.part()
                rounds = {row["round_number"]: row for row in part["rounds"]}
                self.assertEqual([kill["killer"] for kill in rounds[2]["kills"]], [THIRD])
                self.assertEqual(self.claim("first_kills", player=THIRD, part=part)["count"], 1)
                if 1 in rounds:
                    self.assertEqual(rounds[1]["winner"], "opponent")
                else:  # The new analysis never saw round 1, so its correction has no round, and the report says so.
                    self.assertIn("correction", " ".join(part["unknowns"]))
        self.assertEqual(self.recording.games(), [game_id])


class ReadDifferentlyTests(PartCase):
    """The new analysis gives other times, names and round numbers for the same moments."""

    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        cls.built.analysis()

    @waits_for("reanalysis")
    def test_a_corrected_kill_is_found_again_by_its_moment_and_never_put_on_a_guess(self):
        def rounds(*kills, number=1):
            return "Ascent", [round_(number, "us", kills=kills), round_(number + 1, "them", kills=first_kill(OPPONENT[0]))]

        game_id, = save_rounds(self.built, rounds((3, None, OPPONENT[0]), (6, ACE, OPPONENT[1])))
        key = self.key(1, 0)
        self.correct(game_id, key, {"killer": SECOND, "killer_role": "target_team"})
        found = [[SECOND, ACE]]
        for name, again, expected in (
            ("a little later", rounds((3.4, None, OPPONENT[0]), (6, ACE, OPPONENT[1])), found),
            ("now with a wrong name", rounds((2.8, THIRD, OPPONENT[0]), (6, ACE, OPPONENT[1])), found),
            ("beside another kill", rounds((2.9, None, OPPONENT[0]), (3.5, THIRD, OPPONENT[2]), (6, ACE, OPPONENT[1])),
             [[SECOND, THIRD, ACE]]),
            ("under another round number", rounds((3, None, OPPONENT[0]), (6, ACE, OPPONENT[1]), number=5), found),
            ("not read at all", rounds((6, ACE, OPPONENT[1])), found),
        ):
            with self.subTest(name):
                save_rounds(self.built, again)
                part = self.part()
                self.assertEqual([[kill["killer"] for kill in part["rounds"][0]["kills"]]], expected)
                self.assertEqual(self.claim("first_kills", player=SECOND, part=part)["count"], 1)
                self.assertEqual(self.key(part["rounds"][0]["round_number"], 0, part=part), key)
        with self.subTest("two kills could be the one"):
            save_rounds(self.built, rounds((2.6, None, None), (3.4, THIRD, None), (6, ACE, OPPONENT[1])))
            part = self.part()
            self.assert_no_first_kill_counted(1, part=part)
            self.assertIn("correction", json.dumps(part["unknowns"]))


if __name__ == "__main__":
    unittest.main()
