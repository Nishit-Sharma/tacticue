"""A recording nobody has listed, taken through the app: it finds the match by itself and checks its own readings.

The service and every match in it are invented. The generated recording shows only two rounds, so these tests lower how
many scores are enough. tests/test_official_match.py covers the real number.
"""
from __future__ import annotations

import json
import random
import unittest
from contextlib import contextmanager
from unittest import mock

from backend.machine_read import _rounds
from backend.workflow import LocalWorkflowService
from tests.killfeed_video import ROOT, players
from tests.official_matches import KEY, Service, game, team, winners
from tests.scoreboard_video import KILL_ROWS, app, recognize
from tests.test_machine_read_report import correct, games
from wayfinder.extraction.vision import load_production_vision_adapters

EVENT = "VCT Nowhere - Stage 2 2031 (Regular Season: Group B)"
FOUND = "2 of {} rounds match the official record."


@contextmanager
def setup(*, listed=True, kills=None, start=(1, 0), others=0, key=KEY):
    """The generated recording, and a service that lists the match it shows."""

    target, opponent = players()
    pairs = list(zip(target, opponent))
    rng = random.Random(3)
    teams = [{"id": "1", "name": "Movistar KOI", "tag": "MKOI", "players": opponent},
             {"id": "2", "name": "Fnatic", "tag": "FNC", "players": target}]
    service = Service()
    stranger = team(rng, 3)
    service.add([teams[1], stranger], [game(rng, [teams[1], stranger], 1)])
    series = [service.add(teams, [game(rng, teams, 1, name="ascent", won=winners(rng, start),
                                       kills=kills or [[pairs[0]], [pairs[1]]])]) for _ in range(listed + others)]
    with app() as built, mock.patch("wayfinder.official_match.MIN_SCORES", 2):
        built.match_known, built.window = False, ""
        built.grid, built.series, built.key = service, series, key
        built.service = lambda: LocalWorkflowService(
            built.store, built.artifacts, vision_adapters=load_production_vision_adapters(ROOT),
            official=service.data(built.root / "official", built.key))
        yield built


def rounds(built, batch):
    report = built.service().dossier(target_team=batch["target_team"], meta_window_id=batch["meta_window_id"])
    return report["machine_read_rounds"]


class OfficialWorkflowTests(unittest.TestCase):
    def test_the_match_and_event_are_found_without_a_window_and_every_round_is_checked(self):
        with setup() as built:
            batch = built.run()
            source, = batch["sources"]
            self.assertEqual((batch["status"], source["error"]), ("completed", None))
            self.assertTrue(batch["meta_window_id"].startswith("patch-31.07&vct-nowhere-stage-2-2031-regular-season@"))
            self.assertIsNone(source["official_match"]["reason"])
            part = rounds(built, batch)
            record, = part["official_record"]
            played = len(built.grid.states[built.series[0]]["games"][0]["segments"])
            self.assertIn(FOUND.format(played), record["text"])
            self.assertIn("not read from this recording", record["text"])
            self.assertEqual((record["event"], record["date"]), (EVENT, "2031-07-25"))
            for row in part["rounds"]:
                self.assertEqual((row["official_map"], row["target_team"]), ("Ascent", "FNATIC"))
                self.assertEqual(row["official"], {"differences": [], "used_for": []})
                self.assertEqual(len(row["kills"]), 1)
            self.assertFalse([text for text in part["unknowns"] if "did not compare" in text])

    def test_the_report_is_the_same_as_with_a_match_listed_by_hand(self):
        with app() as built:
            by_hand = built.dossier() if built.analysis() else None
        with setup() as built:
            found = rounds(built, built.run())
        plain = lambda row: {key: value for key, value in row.items() if key not in {"official", "map_game_id", "kills"}} | {
            "kills": [(kill["killer"], kill["victim"], kill["timestamp_ms"]) for kill in row["kills"]]}
        self.assertEqual([plain(row) for row in found["rounds"]],
                         [plain(row) for row in by_hand["machine_read_rounds"]["rounds"]])

    def test_a_difference_is_shown_on_its_round_only_and_the_reading_stays(self):
        pairs = list(zip(*players()))
        with setup(kills=[[pairs[0]], [pairs[2]]]) as built:
            part = rounds(built, built.run())
            first, second = part["rounds"]
            self.assertEqual(first["official"]["differences"], [])
            self.assertEqual(len(second["official"]["differences"]), 4)
            self.assertIn(f"{pairs[1][0]}: the app counted 1 kill, the official record 0", second["official"]["differences"])
            self.assertEqual((second["kills"][0]["killer"], second["kills"][0]["victim"]), pairs[1])
            self.assertIn("Round 2 differs.", part["official_record"][0]["text"])

    def test_a_hidden_end_takes_the_winner_from_the_record_and_says_so(self):
        # Nothing after round 2 is seen, and its end is hidden.
        with setup() as built, mock.patch("wayfinder.official_match.MIN_SCORES", 1):
            built.recognize = recognize(KILL_ROWS, hidden=((29.5, 40),))
            batch = built.run()
            first, second = rounds(built, batch)["rounds"]
            self.assertEqual((first["winner"], first["official"]["used_for"]), ("target_team", []))
            self.assertEqual((second["winner"], second["score_after"]), ("opponent", {"target_team": 1, "opponent": 1}))
            self.assertEqual(second["official"]["used_for"], ["winner", "score_after"])
            self.assertTrue(any("The winner is from the official record" in text for text in second["unknowns"]))
            self.assertFalse(any("its winner is unknown" in text for text in second["unknowns"]))
            saved = batch["sources"][0]["result"]["analysis"]["machine_read_rounds"][1]
            self.assertIsNone(saved["winner"], "the reading itself stays empty")

    def test_without_the_service_the_result_is_the_same_as_before_with_a_plain_reason(self):
        with app() as built:
            built.match_known = False
            plain = built.analysis()
        for fault, key, listed, reason in (
            (None, None, True, "No GRID key has been entered."), ("refused", KEY, True, "GRID refused the key."),
            ("timeout", KEY, True, "GRID did not answer in time."), ("offline", KEY, True, "GRID could not be reached."),
            (None, KEY, False, "No official map fits the scores in this recording."),
        ):
            with self.subTest(fault=fault, key=bool(key), listed=listed), setup(listed=listed, key=key) as built:
                built.grid.fault = fault
                built.window = LocalWorkflowService(built.store, built.artifacts).meta_windows()[0]["id"]
                batch = built.run()
                self.assertEqual(batch["status"], "completed")
                analysis = batch["sources"][0]["result"]["analysis"]
                note = f"The app did not compare this recording with the official record: {reason}"
                said = [text for text in analysis["unknowns"] if "did not compare" in text]
                self.assertEqual(len(said), 1)
                self.assertTrue(said[0].startswith(note.rstrip(".")), said)
                self.assertEqual([text for text in analysis["unknowns"] if text not in said], plain["unknowns"])
                self.assertEqual((analysis["machine_read_rounds"], analysis["official_record"]),
                                 (plain["machine_read_rounds"], []))
                # Without an event, there is nowhere to put the result.
                built.window = ""
                batch = built.run()
                self.assertEqual(batch["status"], "failed")
                self.assertIn(reason.rstrip("."), batch["error"])
                self.assertIn("hoose the event yourself", batch["error"])
                self.assertNotIn(KEY, json.dumps(batch))

    def test_rounds_in_a_row_are_named_as_a_run(self):
        self.assertEqual([_rounds(row) for row in ([4], [4, 5], [1, 3, 4, 5, 9], [3, 4, 5, 6])],
                         ["Round 4", "Rounds 4 and 5", "Rounds 1, 3 to 5 and 9", "Rounds 3 to 6"])

    def test_a_missing_file_is_named_when_no_event_was_chosen(self):
        with setup() as built:
            built.source = built.source.with_name("gone.mp4")
            batch = built.run()
            self.assertEqual(batch["status"], "failed")
            self.assertIn("Source 1 could not be read", batch["error"])
            self.assertIn("gone.mp4", batch["error"])

    def test_a_match_found_once_opens_without_the_service(self):
        with setup() as built:
            first = built.run()
            asked = built.grid.asked
            built.key, built.grid.fault = None, "offline"
            self.assertEqual(rounds(built, first), rounds(built, built.run()))
            self.assertEqual(built.grid.asked, asked)

    def test_a_listed_recording_keeps_its_match_and_is_checked_against_that_one_only(self):
        # The listed match ended 7:13. The rounds are invented.
        ends_the_same = [1, 0] + [1, 0, 1] * 6
        for start, reason in ((ends_the_same, None), ((1, 0, *[0] * 12), "is not the match recorded for this recording")):
            with self.subTest(reason=reason), setup(start=start) as built:
                built.match_known = True
                built.window = LocalWorkflowService(built.store, built.artifacts).meta_windows()[0]["id"]
                batch = built.run()
                self.assertEqual(list(games(built)), ["vct-emea-2025-stage2-koi-fnatic"])
                said, records = batch["sources"][0]["official_match"]["reason"], rounds(built, batch).get("official_record", [])
                if reason:
                    self.assertIn(reason, said)
                    self.assertEqual(records, [])
                else:
                    self.assertIsNone(said)
                    self.assertIn(FOUND.format(20), records[0]["text"])

    def test_several_fitting_matches_are_left_to_a_person_whose_choice_is_used(self):
        with setup(others=1) as built:
            batch = built.run()
            self.assertEqual(batch["status"], "failed")
            self.assertIn("Several official maps fit", batch["error"])
            closest = batch["sources"][0]["official_match"]["closest"]
            self.assertEqual({row["series_id"] for row in closest}, set(built.series))
            with self.assertRaisesRegex(ValueError, "no finished map 4"):
                built.service().pick_match(batch["id"], 0, built.series[1], 4)
            service = built.service()
            again = service.pick_match(batch["id"], 0, built.series[1], 1)
            service.run_batch(again["id"])
            again = service.batch(again["id"])
            self.assertEqual(again["status"], "completed")
            self.assertEqual(list(games(built)), [f"grid-{built.series[1]}"])
            self.assertIn("A person chose this match.", rounds(built, again)["official_record"][0]["text"])

    def test_a_person_who_corrects_the_map_wins_over_the_official_record(self):
        with setup() as built:
            batch = built.run()
            game_id, = games(built).values()
            correct(built, "map_revision", game_id, game_id, {"official_map": "Bind"})
            part = rounds(built, batch)
            self.assertEqual((part["official_record"], part["official_credit"]), ([], True))
            self.assertTrue(all(row["official"] is None for row in part["rounds"]))


if __name__ == "__main__":
    unittest.main()
