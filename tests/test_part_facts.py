"""Part "facts": which winner, side and first kill of a round may be counted, and what is unknown instead."""
from __future__ import annotations

import hashlib
import json
import unittest

import cv2

from tests.parts import OPPONENT, TARGET, PartCase, first_kill, round_, save_rounds
from tests.scoreboard_video import _CELLS, KILL_ROWS, app, board_at, layout_file, recognize, write_video
from tests.test_official_workflow import second_recording, setup

ACE, SECOND = TARGET[:2]
THEIRS = OPPONENT[0]


class SavedRoundTests(PartCase):
    """Without a key: only what the app itself says about each round decides."""

    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        cls.built.analysis()

    def test_a_first_kill_counts_only_when_nothing_before_it_can_be_missing(self):
        cases = (
            ("nothing is missing", {}, True),
            ("the scoreboard leaves after the round, as it nearly always does", {"gaps": (("after_end_not_shown", 8.3, 8.8),)}, True),
            ("a gap after the first kill", {"gaps": (("view_interrupted", 4, 5),)}, True),
            ("a gap before the first kill", {"gaps": (("view_interrupted", 1.5, 2.5),)}, False),
            ("the start is hidden", {"gaps": (("live_start_not_shown", 0, 2),)}, False),
            ("a kill line that nobody could read", {"notices": (("killfeed_row_unread", "what looks like a killfeed row could not be read"),)}, False),
            ("a kill line that was left out", {"notices": (("killfeed_row_left_out", "a killfeed row was left out"),)}, False),
            ("text recognition failed", {"notices": (("killfeed_text_failed", "text recognition failed on 9 of 400 frames"),)}, False),
            ("the killer has no name", {"kills": ((3, None, THEIRS), (5, ACE, OPPONENT[1]))}, False),
            ("no kill at all was read", {"kills": ()}, False),
        )
        for name, changes, counts in cases:
            with self.subTest(name):
                rounds = [round_(2, kills=first_kill(ACE)), round_(3, **{"kills": first_kill(ACE), **changes})]
                save_rounds(self.built, ("Ascent", rounds))
                if counts:
                    self.assertEqual(self.counted(self.claim("first_kills", player=ACE)), (2, 2, [2, 3], [], []))
                else:
                    self.assert_no_first_kill_counted(3)
                    self.assertEqual(self.counted(self.claim("first_kills", player=ACE))[:3], (1, 1, [2]))
                if changes.get("kills") != ():  # Without a kill, an older analysis has no clip that shows the round.
                    self.assertEqual(self.counted(self.claim("rounds_won"))[:2], (2, 2))


class OfficialRecordTests(PartCase):
    """With a key: the official record settles the winner, and says whether every kill was read."""

    def analyzed(self, **options):
        built = self.enterContext(setup(**options))
        batch = built.run()
        self.assertEqual(batch["status"], "completed", batch["error"])
        self.built, built.window = built, batch["meta_window_id"]
        return built

    def test_a_winner_that_differs_from_the_official_record_is_never_counted_as_read(self):
        built = self.analyzed()
        self.assertEqual(self.counted(self.claim("rounds_won"))[:4], (1, 2, [1], [2]))
        # The same saved match, now with the other winner in both rounds.
        saved = built.root / "official" / "matches" / f"{built.digest}.json"
        value = json.loads(saved.read_text())
        for row in value["record"]["rounds"][:2]:
            row["winner"] = 1 - row["winner"]
        saved.write_text(json.dumps(value))
        built.run()
        part = self.part()
        claim = self.claim("rounds_won", part=part)
        self.assertEqual(self.counted(claim)[:4], (1, 2, [2], [1]))
        self.assertTrue(all(row["official"]["differences"] for row in part["rounds"]))
        self.assertIn("The official record says", claim["text"])
        # When another match takes the place of the one it was compared with, a difference no longer says who won.
        value["record"]["date"] = "2030-01-01"
        saved.write_text(json.dumps(value))
        self.assertEqual(self.counted(self.claim("rounds_won", side="defense")), (0, 0, [], [], [1, 2]))

    def test_a_kill_that_only_the_official_record_has_leaves_the_first_kill_unknown(self):
        pairs = list(zip(TARGET, OPPONENT))
        self.analyzed(kills=[[pairs[0], pairs[2]], [pairs[1]]])
        self.assert_no_first_kill_counted(1)
        self.assertEqual(self.counted(self.claim("first_kills", player=SECOND))[:3], (1, 1, [2]))

    def test_two_recordings_of_one_map_count_each_round_once(self):
        built = self.analyzed()
        second, _digest = second_recording(built)
        batch = built.run(second)
        self.assertEqual(batch["status"], "completed", batch["error"])
        part = self.part()
        self.assertEqual({row["recording"] for row in part["rounds"]}, {"map.mp4", "second.mp4"})
        won = self.claim("rounds_won", part=part)
        self.assertEqual((*self.counted(won)[:4], won["maps"]), (1, 2, [1], [2], 1))
        self.assertEqual(self.counted(self.claim("first_kills", player=ACE, part=part))[:2], (1, 2))


def halves(first):
    """The generated scoreboard with other round numbers: first, and the one after it."""

    def board(second):
        shown = board_at(second)
        if shown is None:
            return None
        number, score, clock = shown
        low = (first - 1) // 2
        return number + first - 1, (score[0] + first - 1 - low, score[1] + low), clock
    return board


def swap_sides(path, from_second):
    """Let the two teams change their colors on the scoreboard from this second on."""

    reader = cv2.VideoCapture(str(path))
    frames = []
    while (read := reader.read())[0]:
        frames.append(read[1])
    reader.release()
    areas = [(slice(y - 8, y + height + 8), slice(x - 8, x + width + 8))
             for x, y, width, height in (_CELLS["scoreboard_left_score"], _CELLS["scoreboard_right_score"])]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1280, 720))
    for index, frame in enumerate(frames):
        if index >= from_second * 10:
            left, right = (frame[area].copy() for area in areas)
            frame[areas[0]], frame[areas[1]] = right, left
        writer.write(frame)
    writer.release()


class SideTests(PartCase):
    """A real reading: the teams change sides after round 12, and after every round of overtime."""

    def recording(self, first, **read):
        self.built = built = self.enterContext(app())
        write_video(built.source)
        swap_sides(built.source, 19.5)
        built.digest = hashlib.sha256(built.source.read_bytes()).hexdigest()
        layout_file(built.layouts, built.digest)
        built.recognize = recognize(KILL_ROWS, board=halves(first), **read)
        built.analysis()

    def test_the_side_changes_at_half_time(self):
        self.recording(12)
        part = self.part()
        self.assertEqual([(row["round_number"], row["side"]) for row in part["rounds"]], [(12, "defense"), (13, "attack")])
        self.assertEqual(self.counted(self.claim("rounds_won", side="defense", part=part))[:4], (1, 1, [12], []))
        self.assertEqual(self.counted(self.claim("rounds_won", side="attack", part=part))[:4], (0, 1, [], [13]))

    def test_overtime_changes_sides_and_counts_like_any_other_round(self):
        self.recording(24)
        part = self.part()
        self.assertEqual([(row["round_number"], row["side"]) for row in part["rounds"]], [(24, "defense"), (25, "attack")])
        self.assertEqual(self.counted(self.claim("rounds_won", side="defense", part=part))[:4], (1, 1, [24], []))
        self.assertEqual(self.counted(self.claim("rounds_won", side="attack", part=part))[:4], (0, 1, [], [25]))


if __name__ == "__main__":
    unittest.main()
