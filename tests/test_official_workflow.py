"""A recording nobody has listed, taken through the app: it finds the match by itself and checks its own readings.

The service and every match in it are invented. The generated recording shows only two rounds, so these tests lower how
many scores are enough. tests/test_official_match.py covers the real number.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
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

ELSEWHERE = {"event": "VCT Elsewhere - Stage 1 2031 (Playoffs: Final)", "date": "2031-03-02T17:00:00Z"}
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


def add_match(built, *, name="bind", **event):
    """List another match of the two teams with the scores of the recording."""

    target, opponent = players()
    teams = [{"id": "1", "name": "Movistar KOI", "tag": "MKOI", "players": opponent},
             {"id": "2", "name": "Fnatic", "tag": "FNC", "players": target}]
    rng = random.Random(8)
    built.series.append(built.grid.add(teams, [game(rng, teams, 1, name=name, won=winners(rng, (1, 0)))], **event))


def pick(built, batch, series_id):
    service = built.service()
    again = service.pick_match(batch["id"], 0, series_id, 1)
    service.run_batch(again["id"])
    return service.batch(again["id"])


def shown(built, window, team="FNATIC"):
    """The maps of one report, wherever they are named."""

    report = built.service().dossier(target_team=team, meta_window_id=window)
    part = report["machine_read_rounds"]
    return {"rounds": {row["official_map"] for row in part["rounds"]}, "recordings": {row["recording"] for row in part["rounds"]},
            "records": len(part.get("official_record", [])),
            "playbooks": {row["official_map"] for row in report["map_playbooks"] if row["map_games"]},
            "trends": len(report["veto_trends"]), "notes": " ".join((*part["unknowns"], *report["unknowns"]))}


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
            ((200, b'{"data": {"teams": null}}'), KEY, True, "GRID's answer could not be used."),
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
                if key is None:
                    with self.assertRaisesRegex(ValueError, "Choose the event in Meta Window, or save a GRID key"):
                        built.run()
                    continue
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
            built.key, built.grid.fault, built.window = None, "offline", first["meta_window_id"]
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

    def test_another_choice_leaves_only_the_present_match_in_every_report(self):
        for event in ({}, ELSEWHERE):
            with self.subTest(other_event=bool(event)), setup() as built:
                add_match(built, **event)
                batch = built.run()
                windows = []
                for step, (chosen, name) in enumerate(((0, "Ascent"), (1, "Bind"), (0, "Ascent"))):
                    # The page of the last batch still offers both.
                    batch = pick(built, batch, built.series[chosen])
                    source, = batch["sources"]
                    self.assertEqual((batch["status"], source["error"]), ("completed", None))
                    self.assertEqual(list(games(built)), [f"grid-{built.series[chosen]}"])
                    match = source["official_match"]
                    self.assertEqual((match["match"]["series_id"], match["match"]["chosen_by"]), (built.series[chosen], "person"))
                    self.assertEqual({row["series_id"] for row in match["closest"]}, set(built.series))
                    windows.append(batch["meta_window_id"])
                    now = shown(built, windows[-1])
                    self.assertEqual((now["rounds"], now["playbooks"], now["records"]), ({name}, {name}, 1))
                    if event and step:
                        before = shown(built, windows[-2])
                        self.assertEqual({key: before[key] for key in ("rounds", "playbooks", "records", "trends")},
                                         {"rounds": set(), "playbooks": set(), "records": 0, "trends": 0})
                        self.assertNotIn("Bind" if name == "Ascent" else "Ascent", before["notes"])
                self.assertEqual(len(set(windows)), 2 if event else 1)

    def test_another_choice_leaves_the_other_recordings_and_reaches_both_teams_reports(self):
        with setup() as built:
            add_match(built, **ELSEWHERE)
            # A second file with the same pictures.
            second = built.root / "second.mp4"
            second.write_bytes(built.source.read_bytes() + b"\0\0\0\x10free" + bytes(8))
            layouts = json.loads(built.layouts.read_text())
            layouts["layouts"][0]["source_sha256"].append(hashlib.sha256(second.read_bytes()).hexdigest())
            built.layouts.write_text(json.dumps(layouts))
            self.assertEqual(pick(built, built.run(second), built.series[0])["status"], "completed")
            batch = pick(built, built.run(), built.series[0])
            window = batch["meta_window_id"]
            self.assertEqual(built.run(team="KOI")["status"], "completed")
            self.assertEqual(shown(built, window)["recordings"], {"map.mp4", "second.mp4"})
            self.assertEqual(shown(built, window, "KOI")["recordings"], {"map.mp4"})
            self.assertEqual(pick(built, batch, built.series[1])["status"], "completed")
            now, koi = shown(built, window), shown(built, window, "KOI")
            self.assertEqual((now["recordings"], now["playbooks"], now["records"]), ({"second.mp4"}, {"Ascent"}, 1))
            self.assertGreater(now["trends"], 0)
            self.assertEqual((koi["recordings"], koi["playbooks"]), (set(), set()))

    def test_a_match_with_corrections_is_not_changed(self):
        with setup() as built:
            add_match(built, **ELSEWHERE)
            batch = pick(built, built.run(), built.series[0])
            game_id, = games(built).values()
            correct(built, "map_revision", game_id, game_id, {"official_map": "Lotus"})
            file = built.root / "official" / "matches" / f"{built.digest}.json"
            before, saved = shown(built, batch["meta_window_id"]), file.read_bytes()
            with self.assertRaisesRegex(ValueError, "The match was not changed, because a person has corrected or reviewed Ascent"):
                pick(built, batch, built.series[1])
            self.assertEqual((file.read_bytes(), games(built)), (saved, {f"grid-{built.series[0]}": game_id}))
            self.assertEqual(shown(built, batch["meta_window_id"]), before)
            # The same match can still be analyzed again.
            self.assertEqual(pick(built, batch, built.series[0])["status"], "completed")
            self.assertEqual(shown(built, batch["meta_window_id"])["rounds"], {"Lotus"})

    def test_a_match_cannot_be_chosen_while_another_batch_reads_the_recording(self):
        with setup(others=1) as built:
            batch = built.run()
            service = built.service()
            service.submit_batch(sources=[str(built.source)], target_team="Fnatic", meta_window_id="")
            with self.assertRaisesRegex(ValueError, "Wait until the other batch"):
                service.pick_match(batch["id"], 0, built.series[1], 1)

    def test_a_match_from_outside_the_chosen_event_is_not_used(self):
        with setup() as built:
            built.window = LocalWorkflowService(built.store, built.artifacts).meta_windows()[0]["id"]
            batch = built.run()
            self.assertIn("outside the event you chose", batch["sources"][0]["official_match"]["reason"])
            self.assertEqual((games(built), rounds(built, batch).get("official_record")), ({}, None))
            # Without an event the match is used, and then the recording has no place in a report of the first one.
            chosen, built.window = built.window, ""
            self.assertEqual(built.run()["status"], "completed")
            built.window = chosen
            batch = built.run()
            self.assertIn("from another event than the one of this report", batch["sources"][0]["error"])
            self.assertEqual(rounds(built, batch)["rounds"], [])

    def test_the_page_can_tell_how_far_the_search_is(self):
        with setup(others=1) as built:
            seen, service, answer = [], built.service(), built.grid.post

            def post(*question):
                batch = service.batch(batch_id, include_results=False)
                source, = batch["sources"]
                stage = next(row for row in source["stages"] if row["key"] == "official_match")
                seen.append((batch["status"], stage["status"], stage["detail"], source["progress"] < 100))
                return answer(*question)

            service.official._post = post
            batch_id = service.submit_batch(sources=[str(built.source)], target_team="Fnatic", meta_window_id="")["id"]
            service.run_batch(batch_id)
            self.assertEqual({(status, stage, unfinished) for status, stage, _detail, unfinished in seen},
                             {("processing", "running", True)})
            said = [detail for _status, _stage, detail, _unfinished in seen]
            self.assertIn("0 of 2 matches checked. Waiting for GRID.", said)
            self.assertIn("1 of 2 matches checked. Waiting for GRID.", said)
            stage = next(row for row in service.batch(batch_id)["sources"][0]["stages"] if row["key"] == "official_match")
            self.assertEqual(stage, {"key": "official_match", "status": "completed", "error": None})

    def test_the_credit_is_needed_as_soon_as_anything_from_grid_is_saved(self):
        with setup(key=None) as built:
            built.window = built.service().meta_windows()[0]["id"]
            self.assertEqual(built.run()["sources"][0]["official_match"]["closest"], [])
            self.assertFalse(built.service().shows_official_data(), "without a key nothing comes from GRID")
        with setup(others=1) as built:
            built.run()
            self.assertFalse(any((built.root / "official").glob("matches/*.json")))
            self.assertTrue(built.service().shows_official_data(), "the closest matches are GRID's")
        with setup() as built:
            built.run()
            self.assertTrue(built.service().shows_official_data())
            shutil.rmtree(built.root / "official")
            self.assertTrue(built.service().shows_official_data(), "the finished report keeps its comparison")

    def test_the_batch_and_the_report_spell_the_opponent_the_same(self):
        with setup() as built:
            batch = built.run()
            row, = batch["map_games"]
            self.assertEqual({row["opponent_name"]}, {row["opponent"] for row in rounds(built, batch)["rounds"]})
            self.assertEqual(row["opponent_name"], "Movistar KOI")
            correct(built, "identity", row["id"], row["id"], {"opponent": "GIANTX"})
            row, = built.service().batch(batch["id"])["map_games"]
            self.assertEqual({row["opponent_name"]}, {row["opponent"] for row in rounds(built, batch)["rounds"]})

    def test_a_round_with_hidden_play_says_its_kills_were_not_read(self):
        with setup() as built:
            built.recognize = recognize(KILL_ROWS, hidden=((24, 30),))
            part = rounds(built, built.run())
            second = part["rounds"][1]
            self.assertEqual((second["kills"], second["official"]["differences"]), ([], []))
            self.assertTrue(any(text.startswith("Not read, because the recording hides part of this round:")
                                for text in second["unknowns"]))
            text = part["official_record"][0]["text"]
            self.assertIn("Round 2: part of the play is hidden, so not every kill was read.", text)
            self.assertNotIn("differ", text)

    def test_a_person_who_corrects_the_map_wins_over_the_official_record(self):
        with setup() as built:
            batch = built.run()
            game_id, = games(built).values()
            correct(built, "map_revision", game_id, game_id, {"official_map": "Bind"})
            part = rounds(built, batch)
            self.assertEqual(part["official_record"], [])
            self.assertTrue(all(row["official"] is None for row in part["rounds"]))


if __name__ == "__main__":
    unittest.main()
