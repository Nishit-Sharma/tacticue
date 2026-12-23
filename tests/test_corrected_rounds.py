"""A person changes a kill or a round that the app read, and the counts follow."""
from __future__ import annotations

import unittest
from unittest import mock

from fastapi.testclient import TestClient

from tests.parts import OPPONENT, TARGET, PartCase, first_kill, round_, save_rounds
from tests.scoreboard_video import app
from tests.test_review_list import _main

ACE, SECOND, THIRD = TARGET[:3]
THEIRS = OPPONENT[0]


class CorrectionTests(PartCase):
    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        cls.built.analysis()

    def start(self, *maps):
        """Publish these maps. Changes of an earlier test are taken back first."""
        for game_id, key in getattr(self.built, "changed", ()):
            self.correct(game_id, key, None)
        self.built.changed = []
        return save_rounds(self.built, *maps)

    def change(self, game_id, key, change):
        self.correct(game_id, key, change)
        if (game_id, key) not in self.built.changed:
            self.built.changed.append((game_id, key))

    def test_a_corrected_kill_and_winner_change_the_counts_and_can_be_taken_back(self):
        game_id, = self.start(("Ascent", [
            round_(1, "us", kills=first_kill(ACE)), round_(2, "us", kills=((3, None, THEIRS), (6, ACE, OPPONENT[1]))),
            round_(3, None, kills=first_kill(ACE))]))
        before = self.part()
        self.assertEqual(self.counted(self.claim("first_kills", player=ACE, part=before)), (2, 2, [1, 3], [], [2]))
        self.assertEqual(self.counted(self.claim("rounds_won", part=before)), (2, 2, [1, 2], [], [3]))
        kill, lost = self.key(2, 0, part=before), self.key(3, part=before)
        self.change(game_id, kill, {"killer": SECOND, "killer_role": "target_team"})
        self.change(game_id, lost, {"winner": "opponent"})
        after = self.part()
        self.assertEqual(self.counted(self.claim("first_kills", player=ACE, part=after)), (2, 3, [1, 3], [2], []))
        self.assertEqual(self.counted(self.claim("first_kills", player=SECOND, part=after)), (1, 3, [2], [1, 3], []))
        self.assertEqual(self.counted(self.claim("rounds_won", part=after)), (2, 3, [1, 2], [3], []))
        self.assertEqual([row["corrected"] for row in after["rounds"]], [False, True, True])
        # What was corrected can be named again under the same key, changed again, and taken back.
        self.assertEqual((self.key(2, 0, part=after), self.key(3, part=after)), (kill, lost))
        self.change(game_id, kill, {"killer": THIRD, "killer_role": "target_team"})
        self.assertEqual(self.claim("first_kills", player=THIRD)["count"], 1)
        self.change(game_id, kill, None)
        self.change(game_id, lost, None)
        self.assertEqual(self.part(), before)

    def test_a_kill_the_app_missed_or_made_up_can_be_added_or_removed(self):
        game_id, = self.start(("Ascent", [
            round_(1, "us", kills=first_kill(ACE, 5), notices=(("killfeed_row_unread", "what looks like a killfeed row could not be read"),)),
            round_(2, "them", kills=((3, SECOND, THEIRS), (6, ACE, OPPONENT[1])))]))
        self.assert_no_first_kill_counted(1)
        # The person saw a kill 2 seconds before the first one that was read, and says that no other is missing.
        self.change(game_id, "kill:3000:", {"killer": THIRD, "victim": THEIRS, "killer_role": "target_team", "victim_role": "opponent"})
        self.change(game_id, self.key(1), {"complete": True})
        self.change(game_id, self.key(2, 0), {"rejected": True})
        part = self.part()
        self.assertEqual([[kill["killer"] for kill in row["kills"]] for row in part["rounds"]], [[THIRD, ACE], [ACE]])
        first = self.claim("first_kills", player=THIRD, part=part)
        self.assertEqual(self.counted(first), (1, 2, [1], [2], []))
        self.assertEqual(self.built.service().evidence_artifact(first["rounds"][0]["clip"])[1], "video/mp4")

    def test_a_correction_changes_only_its_own_map_also_when_another_has_the_same_name(self):
        rounds = [round_(1, "us", kills=first_kill(ACE)), round_(2, "them", kills=first_kill(THEIRS))]
        first, second = self.start(("Ascent", rounds), ("Ascent", rounds))
        self.assertNotEqual(first, second)
        self.assertEqual(self.claim("rounds_won")["count"], 2)
        self.change(second, self.key(1, game_id=second), {"winner": "opponent"})
        part = self.part()
        self.assertEqual([(int(row["map_game_id"]), row["round_number"], row["winner"]) for row in part["rounds"]], [
            (first, 1, "target_team"), (first, 2, "opponent"), (second, 1, "opponent"), (second, 2, "opponent")])
        claim = self.claim("rounds_won", part=part)
        self.assertEqual((claim["count"], claim["out_of"], claim["maps"]), (1, 4, 2))
        self.assertEqual([row["map_game_id"] for row in claim["rounds"]], [str(first)])

    def test_the_page_can_correct_and_a_wrong_change_is_refused_in_plain_words(self):
        game_id, = self.start(("Ascent", [round_(1, None, kills=first_kill(ACE))]))
        key = self.key(1)
        send = lambda **change: client.post("/workflow/readings/corrections", json={
            "map_game_id": game_id, "key": key, "change": {"winner": "target_team"}, "author": "analyst",
            "reason": "Seen on the recording.", **change})
        main = _main()
        with mock.patch.object(main, "workflow", self.built.service()), TestClient(main.app, base_url="http://127.0.0.1") as client:
            for change in ({"change": {"winner": "Somebody"}}, {"change": {"color": "red"}}, {"key": "round:999999999"}, {"key": "nothing"}):
                with self.subTest(change):
                    refused = send(**change)
                    self.assertEqual(refused.status_code, 400, refused.text)
                    self.assertRegex(refused.json()["detail"], r"^[A-Z].*\.$")
            self.assertEqual(self.claims("rounds_won")[0]["out_of"], 0)
            self.built.changed.append((game_id, key))
            self.assertEqual(send().status_code, 200)
        self.assertEqual(self.counted(self.claim("rounds_won"))[:2], (1, 1))


if __name__ == "__main__":
    unittest.main()
