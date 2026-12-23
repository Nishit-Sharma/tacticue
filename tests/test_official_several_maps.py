"""A recording with several maps, taken through the app: each map gets its own match, and only those that have one count.

Every match is invented. The generated recording shows two rounds of each map, so these tests lower how long a map is and how
many scores are enough. tests/test_official_match.py covers the real numbers.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import random
import re
import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import replace
from unittest import mock

from fastapi.testclient import TestClient
from sqlalchemy import select

from tests.official_matches import game, winners
from tests.scoreboard_video import KILL_ROWS, MAP_STEP, layout_file, maps_board, recognize, write_video
from tests.killfeed_video import players
from tests.test_official_workflow import ELSEWHERE, rounds, second_recording, setup
from tests.test_machine_read_report import correct, games
from wayfinder import recorded_context
from wayfinder.domain import MapGame
from wayfinder.extraction import vision
from wayfinder.extraction.contract import ContractError
from wayfinder.official_match import shown_maps

NAMES = ("ascent", "bind", "lotus", "split")
# The winners of the two rounds that each map shows, 0 for the team on the left.
STARTS = ((1, 0), (0, 1), (1, 1))


def recap(second):
    """A short look at another match, between the first two maps."""

    return (20, (11, 8), 50) if 50 <= second < 56 else None


@contextmanager
def recording(*starts, listed=(), other=recap):
    """A recording that shows these maps. listed gives the maps of every official match, by their first winners."""

    with setup(listed=False) as built, mock.patch("wayfinder.scoreboard_maps.MAP_SECONDS", 15):
        write_video(built.source, maps=len(starts))
        built.digest = hashlib.sha256(built.source.read_bytes()).hexdigest()
        layout_file(built.layouts, built.digest)
        built.recognize = recognize(KILL_ROWS, board=maps_board(*starts, other=other))
        built.rng = random.Random(4)
        built.saved = built.root / "official" / "matches" / f"{built.digest}.json"
        for maps in listed:
            add(built, *maps)
        yield built


def add(built, *starts, **event):
    target, opponent = players()
    pairs = list(zip(target, opponent))
    teams = [{"id": "1", "name": "Movistar KOI", "tag": "MKOI", "players": opponent},
             {"id": "2", "name": "Fnatic", "tag": "FNC", "players": target}]
    built.series.append(built.grid.add(teams, [
        game(built.rng, teams, ordinal, name=NAMES[ordinal - 1], won=winners(built.rng, start), kills=[[pairs[0]], [pairs[1]]])
        for ordinal, start in enumerate(starts, 1)], **event))
    return built.series[-1]


@contextmanager
def choice_and_another_event():
    """A person chose the first map of the second series. Then only another event has a match for the second map."""

    with recording(*STARTS[:2], listed=(STARTS[:2],)) as built:
        twin = add(built, STARTS[0], (0, 0))
        nowhere = choose(built, built.run(), 0, twin, 1)["meta_window_id"]
        there = add(built, (0, 0), STARTS[1], **ELSEWHERE)
        # Another recording makes the other event known.
        second, _digest = second_recording(built)
        (built.root / "official" / "answers").rename(built.root / "official" / "old answers")
        elsewhere = choose(built, built.run(second), 1, there, 2)["meta_window_id"]
        assert nowhere != elsewhere
        built.grid.states[built.series[0]]["games"].pop()
        (built.root / "official" / "answers").rename(built.root / "official" / "older answers")
        yield built, twin, there, nowhere, elsewhere


def maps_of(batch):
    source, = batch["sources"]
    assert source["official_match"], batch["error"]
    return source["official_match"].get("maps")


def matched(batch):
    """The official map of every map in the recording, or None."""

    return [row["match"] and (row["match"]["series_id"], row["match"]["ordinal"]) for row in maps_of(batch)]


def notes(built, batch):
    return batch["sources"][0]["result"]["analysis"]["unknowns"]


def choose(built, batch, place, series_id, ordinal):
    service = built.service()
    again = service.pick_match(batch["id"], 0, series_id, ordinal, maps_of(batch)[place]["start_ms"])
    service.run_batch(again["id"])
    return service.batch(again["id"])


class SeveralMapsWorkflowTests(unittest.TestCase):
    # Some tests here are split in two, so that they can run at the same time.
    def test_every_map_is_found_compared_and_reported_on_its_own(self):
        self.check_every_map(2)

    def test_every_map_of_three_is_found_compared_and_reported_on_its_own(self):
        self.check_every_map(3)

    def check_every_map(self, *counts):
        for count in counts:
            with self.subTest(maps=count), recording(*STARTS[:count], listed=(STARTS[:count],)) as built:
                batch = built.run()
                source, = batch["sources"]
                self.assertEqual((batch["status"], source["error"], batch["error"]), ("completed", None, None))
                series, = built.series
                self.assertEqual(matched(batch), [(series, ordinal) for ordinal in range(1, count + 1)])
                self.assertIsNone(source["official_match"]["reason"])
                self.assertTrue(all(row["reason"] is None and row["closest"] for row in maps_of(batch)))
                part = rounds(built, batch)
                self.assertEqual([(row["official_map"], row["round_number"]) for row in part["rounds"]],
                                 [(name.title(), number) for name in NAMES[:count] for number in (1, 2)])
                for place, row in enumerate(part["rounds"]):
                    self.assertEqual((row["target_team"], row["opponent"]), ("FNATIC", "Movistar KOI"))
                    self.assertEqual(row["official"], {"differences": [], "used_for": []}, row)
                    self.assertEqual(len(row["kills"]), 1)
                    self.assertEqual(row["kills"][0]["timestamp_ms"] // (MAP_STEP * 1_000), place // 2)
                self.assertEqual(len(part["official_record"]), count)
                for record in part["official_record"]:
                    self.assertIn("2 of ", record["text"])
                self.assertEqual(len(games(built)), 1, "all maps are of one series")
                self.assertFalse([text for text in notes(built, batch) if "official record" in text or "not in this report" in text])
                # Every map has its match now, so nothing is asked again, and the result is the same.
                asked, saved = built.grid.asked, built.saved.read_bytes()
                built.key, built.grid.fault = None, "offline"
                built.window = batch["meta_window_id"]
                self.assertEqual(rounds(built, built.run()), part)
                self.assertEqual((built.grid.asked, built.saved.read_bytes()), (asked, saved))

    def test_a_map_nobody_lists_is_named_and_left_out_until_it_is_listed(self):
        with recording(*STARTS, listed=((STARTS[0], (0, 0), STARTS[2]),)) as built:
            batch = built.run()
            series, = built.series
            self.assertEqual(matched(batch), [(series, 1), None, (series, 3)])
            left = maps_of(batch)[1]
            self.assertIn("No official map fits", left["reason"])
            self.assertLess(left["start_ms"], 62_000)
            said = [text for text in rounds(built, batch)["unknowns"] if "did not compare the map" in text]
            self.assertEqual(len(said), 1)
            self.assertRegex(said[0], r"did not compare the map from 0:00:\d\d to 0:01:\d\d with the official record: No official map fits")
            self.assertEqual({row["official_map"] for row in rounds(built, batch)["rounds"]}, {"Ascent", "unknown map 2", "Lotus"})
            # The next run looks for the missing one only.
            before = built.saved.read_bytes()
            other = add(built, STARTS[1])
            (built.root / "official" / "answers").rename(built.root / "official" / "old answers")
            built.grid.fault = "offline"
            batch = built.run()
            self.assertEqual((batch["status"], matched(batch)), ("completed", [(series, 1), None, (series, 3)]))
            self.assertIn("GRID could not be reached", maps_of(batch)[1]["reason"])
            built.grid.fault = None
            batch = built.run()
            self.assertEqual(matched(batch), [(series, 1), (other, 1), (series, 3)])
            self.assertNotEqual(built.saved.read_bytes(), before)
            self.assertEqual({row["official_map"] for row in rounds(built, batch)["rounds"]}, {"Ascent", "Lotus"})
            self.assertEqual(len(rounds(built, batch)["rounds"]), 6)

    def test_a_map_without_kills_is_named_with_its_place_where_another_has_its_name(self):
        reason = "no kills were read, because"
        left_out = "The app did not compare the map from 0:01:48 to 0:02:35 with the official record: No official map fits"
        for listed, name in (((STARTS[:2],), "Bind"), (((STARTS[0],), (STARTS[1],)), "Ascent in map.mp4 from 0:01:02 to 0:01:34")):
            read = vision.visit_selective

            def only_the_first_map(source, plan, *args, **options):
                if plan.timestamps_ms[0] >= MAP_STEP * 1_000:
                    raise ContractError("cut off")
                return read(source, plan, *args, **options)

            with (self.subTest(name=name), recording(*STARTS, listed=listed) as built,
                  mock.patch.object(vision, "visit_selective", only_the_first_map)):
                part = rounds(built, built.run())
                texts = [text for text in part["unknowns"] if not text.startswith("unknown map 3: ")]
                part["rounds"] = [row for row in part["rounds"] if row["official_map"] != "unknown map 3"]
                self.assertEqual([len(row["kills"]) for row in part["rounds"]], [1, 1, 0, 0])
                self.assertEqual([text.partition(f": {reason}")[0] for text in texts if reason in text], [name], texts)
                self.assertEqual(len([text for text in texts if text.startswith(left_out)]), 1, texts)
                # What is about one round is only at that round, and only the map that was looked at may miss some kills.
                self.assertFalse([text for text in texts if " round 1: " in text], texts)
                self.assertEqual([any("may be missing" in text for text in row["unknowns"]) for row in part["rounds"]],
                                 [True, True, False, False])

    def test_a_map_of_another_event_is_named_in_the_counts_and_in_the_list_of_batches(self):
        with recording(*STARTS, listed=(STARTS[:2],)) as built:
            add(built, (0, 0), (0, 0), STARTS[2], **ELSEWHERE)
            batch = built.run()
            self.assertEqual((batch["status"], [row["in_report"] for row in maps_of(batch)]), ("completed", [True, True, False]))
            text, = [row for row in notes(built, batch) if "is not in this report" in row]
            self.assertRegex(text, r"^The map from [\d:]+ to [\d:]+ is not in this report: This map is from VCT Elsewhere")
            self.assertEqual(built.service().recent_batches(1)["items"][0]["notes"], [text])
            self.assertEqual(batch["sources"][0]["absent"], [text])
            part = rounds(built, batch)
            self.assertNotIn("maps_not_read", part, "it is no gap in the report of this event")
            for claim in part["claims"]:
                self.assertEqual(claim["official_map"] is None, claim["text"].endswith(" A map from another event is not counted."), claim)
                self.assertNotIn("Not every map was read", claim["text"])

    def test_nothing_is_guessed_when_no_map_is_listed(self):
        with recording(*STARTS[:2]) as built:
            batch = built.run()
            self.assertEqual((batch["status"], matched(batch)), ("completed", [None, None]))
            self.assertIn("No official map", batch["sources"][0]["official_match"]["reason"])
            self.assertFalse(built.saved.exists())
            self.assertEqual({row["official_map"] for row in rounds(built, batch)["rounds"]}, {"unknown map 1", "unknown map 2"})

    def test_a_person_decides_for_one_map_and_wins_over_the_app(self):
        with recording(*STARTS[:2], listed=(STARTS[:2],)) as built:
            twin = add(built, STARTS[0], (0, 0))
            series = built.series[0]
            # Two official maps fit the first one. Only the second is sure, and it tells which match this is.
            batch = built.run()
            self.assertEqual(matched(batch), [(series, 1), (series, 2)])
            batch = choose(built, batch, 0, twin, 1)
            self.assertEqual(matched(batch), [(twin, 1), (series, 2)])
            self.assertEqual([row["match"]["chosen_by"] for row in maps_of(batch)], ["person", "app"])
            self.assertEqual({row["ordinal"] for row in games_of(built)}, {1, 2})
            # The official map that the app gave to the second one goes to the first.
            batch = choose(built, batch, 0, series, 2)
            self.assertEqual(matched(batch), [(series, 2), None])
            self.assertIn("A person chose the official map that fits this one", maps_of(batch)[1]["reason"])
            self.assertEqual({row["official_map"] for row in rounds(built, batch)["rounds"]}, {"Bind", "unknown map 2"})
            self.assertEqual({row["ordinal"] for row in games_of(built)}, {2})
            with self.assertRaisesRegex(ValueError, "Choose the match for one of the maps"):
                built.service().pick_match(batch["id"], 0, series, 1)
            self.assertEqual(matched(choose(built, batch, 1, twin, 1)), [(series, 2), (twin, 1)])

    def test_two_choices_that_are_swapped_can_both_be_put_right(self):
        with recording(*STARTS[:2], listed=(STARTS[:2],)) as built:
            add(built, STARTS[0], (0, 0))
            series, batch = built.series[0], built.run()
            batch = choose(built, batch, 0, series, 2)
            batch = choose(built, batch, 1, series, 1)
            self.assertEqual(matched(batch), [(series, 2), (series, 1)])
            self.assertEqual({row["match"]["chosen_by"] for row in maps_of(batch)}, {"person"})
            # The newest choice counts, and the answer says at once which map it took the match from.
            service = built.service()
            answer = service.pick_match(batch["id"], 0, series, 1, maps_of(batch)[0]["start_ms"])
            self.assertRegex(answer["notice"], r"^The map from 0:00:\d\d to 0:01:\d\d lost its match, Ascent of Movistar KOI "
                                               r"against Fnatic on 2031-07-25\. A person now chose its "
                                               r"official map for another map of this recording\. The app now looks for another "
                                               r"one, and you can choose it yourself")
            left, = json.loads(built.saved.read_text())["left_out"]
            self.assertIn((series, 2), [(row["series_id"], row["ordinal"]) for row in left["closest"]])
            service.run_batch(answer["id"])
            batch = service.batch(answer["id"])
            self.assertEqual([row["match"]["chosen_by"] for row in maps_of(batch)], ["person", "app"])
            self.assertTrue(any("lost its match, Ascent of" in text for text in notes(built, batch)), "the report says it too")
            service = built.service()
            answer = service.pick_match(batch["id"], 0, series, 2, maps_of(batch)[1]["start_ms"])
            self.assertIsNone(answer["notice"])
            service.run_batch(answer["id"])
            batch = service.batch(answer["id"])
            self.assertEqual(matched(batch), [(series, 1), (series, 2)])
            self.assertEqual([row["match"]["chosen_by"] for row in maps_of(batch)], ["person", "person"])
            self.assertEqual({row["official_map"] for row in rounds(built, batch)["rounds"]}, {"Ascent", "Bind"})

    def test_a_choice_stays_when_the_other_saved_matches_are_refused(self):
        with recording(*STARTS, listed=(STARTS,)) as built:
            twin = add(built, STARTS[0], (0, 0), (0, 0))
            series, batch = built.series[0], built.run()
            batch = choose(built, batch, 0, twin, 1)
            batch = choose(built, batch, 2, series, 3)
            before = built.saved.read_bytes()
            built.grid.fault = "offline"
            # A newer reader does not see the last map.
            built.recognize = recognize(KILL_ROWS, board=maps_board(*STARTS, other=recap), hidden=((119, 170),))
            with mock.patch("backend.workflow.SCOREBOARD_READER_VERSION", "newer"):
                batch = built.run()
                self.assertEqual(matched(batch)[0], (twin, 1))
                self.assertEqual(maps_of(batch)[0]["match"]["chosen_by"], "person")
                self.assertNotEqual(built.saved.read_bytes(), before)
                said, = [text for text in notes(built, batch) if "looked for them again" in text]
                self.assertRegex(said, r"The match that a person chose for the map from 0:01:\d\d to 0:02:\d\d, Lotus of Movistar "
                                       r"KOI against Fnatic on 2031-07-25, could not be kept")

    def test_a_choice_for_one_event_waits_while_a_report_covers_another(self):
        with choice_and_another_event() as (built, twin, there, nowhere, elsewhere):
            for built.window in (elsewhere, ""):
                batch = built.run()
                self.assertEqual(matched(batch), [None, (there, 2)])
                reason, said = maps_of(batch)[0]["reason"], " ".join(notes(built, batch))
                self.assertRegex(reason, "^The match that a person chose for this map, Ascent of Movistar KOI against Fnatic on "
                                         "2031-07-25, is from VCT Nowhere .*, and this report covers another event$")
                self.assertIn(reason, said)
                self.assertNotIn("could not be kept", said)
                self.assertEqual({row["official_map"] for row in rounds(built, batch)["rounds"]
                                  if row["recording"] == "map.mp4"}, {"Bind"})
            built.window = nowhere
            batch = built.run()
            self.assertEqual(matched(batch)[0], (twin, 1))
            self.assertEqual(maps_of(batch)[0]["match"]["chosen_by"], "person")
            self.assertIn("Ascent", {row["official_map"] for row in rounds(built, batch)["rounds"]})

    def test_a_waiting_choice_gives_way_to_a_newer_one_only_with_a_notice(self):
        with choice_and_another_event() as (built, twin, there, _nowhere, elsewhere):
            built.window = elsewhere
            batch, before = built.run(), built.saved.read_bytes()
            place = maps_of(batch)[1]["start_ms"]
            with self.assertRaisesRegex(ValueError, "another event than the one you chose|outside the event you chose"):
                built.service().pick_match(batch["id"], 0, twin, 1, place)
            self.assertEqual(built.saved.read_bytes(), before)
            built.window = ""
            batch, service = built.run(), built.service()
            answer = service.pick_match(batch["id"], 0, twin, 1, place)
            lost = (r"The map from 0:00:\d\d to 0:00:\d\d lost its match, Ascent of Movistar KOI against Fnatic on 2031-07-25\. "
                    r"A person now chose its official map for another map of this recording\.")
            self.assertRegex(answer["notice"], lost)
            service.run_batch(answer["id"])
            batch = service.batch(answer["id"])
            self.assertEqual(matched(batch)[1], (twin, 1))
            self.assertRegex(" ".join(notes(built, batch)), lost)

    def test_a_waiting_choice_decides_when_the_matches_of_the_other_event_no_longer_fit(self):
        with choice_and_another_event() as (built, twin, there, nowhere, elsewhere):
            built.window = elsewhere
            built.run()
            saved = json.loads(built.saved.read_text())
            for row in saved["maps"][0]["record"]["rounds"][:2]:
                row["winner"] ^= 1
            built.saved.write_text(json.dumps(saved))
            built.window = ""
            batch = built.run()
            self.assertEqual((batch["meta_window_id"], matched(batch)), (nowhere, [(twin, 1), None]))
            self.assertEqual(maps_of(batch)[0]["match"]["chosen_by"], "person")
            self.assertIn("This map is from VCT Elsewhere", maps_of(batch)[1]["reason"])
            self.assertEqual({row["official_map"] for row in rounds(built, batch)["rounds"]}, {"Ascent"})

    def test_a_choice_that_cannot_be_saved_leaves_the_earlier_one(self):
        with recording(*STARTS[:2], listed=(STARTS[:2],)) as built:
            twin = add(built, STARTS[0], (0, 0))
            batch = choose(built, built.run(), 0, twin, 1)
            before = built.saved.read_bytes()
            unreadable = add(built, (0, 0), STARTS[0])
            built.grid.states[unreadable]["games"][0]["map"] = {"name": None}
            (built.root / "official" / "answers").rename(built.root / "official" / "old answers")
            with self.assertRaisesRegex(ValueError, "earlier map in this match cannot be read"):
                built.service().pick_match(batch["id"], 0, unreadable, 2, maps_of(batch)[0]["start_ms"])
            self.assertEqual(built.saved.read_bytes(), before)

    def test_a_choice_for_two_maps_that_are_shown_as_one_names_both_earlier_choices(self):
        with recording(*STARTS, listed=(STARTS,)) as built:
            series, batch = built.series[0], built.run()
            twin = add(built, *STARTS)
            (built.root / "official" / "answers").rename(built.root / "official" / "old answers")
            for place in range(3):
                batch = choose(built, batch, place, series, place + 1)

            def one_map(readings):
                first, second, _third = shown_maps(readings)
                return replace(first, end_ms=second.end_ms),

            before = built.saved.read_bytes()
            for picked, names in (((twin, 1), ("Ascent", "Bind", "Lotus")), ((series, 1), ("Bind", "Lotus"))):
                with self.subTest(picked), mock.patch("backend.workflow.shown_maps", one_map):
                    built.saved.write_bytes(before)
                    answer = built.service().pick_match(batch["id"], 0, *picked, maps_of(batch)[0]["start_ms"])
                    self.assertEqual(tuple(re.findall(r"(\w+) of Movistar KOI against Fnatic on 2031-07-25, could not be kept",
                                                      answer["notice"])), names)
                    built.service().run_batch(answer["id"])

    def test_a_choice_names_the_other_choices_that_the_recording_no_longer_shows(self):
        with recording(*STARTS, listed=(STARTS,)) as built:
            twin = add(built, STARTS[0], STARTS[1], (0, 0))
            batch = choose(built, built.run(), 0, twin, 1)
            batch = choose(built, batch, 2, built.series[0], 3)
            # A newer reader does not see the last map, and the page is still the old one.
            built.recognize = recognize(KILL_ROWS, board=maps_board(*STARTS, other=recap), hidden=((119, 170),))
            with mock.patch("backend.workflow.SCOREBOARD_READER_VERSION", "newer"):
                service = built.service()
                answer = service.pick_match(batch["id"], 0, twin, 2, maps_of(batch)[1]["start_ms"])
                lost = (r"The match that a person chose for the map from 0:01:\d\d to 0:02:\d\d, Lotus of Movistar KOI against "
                        r"Fnatic on 2031-07-25, could not be kept")
                self.assertRegex(answer["notice"], lost)
                self.assertNotIn("Ascent", answer["notice"])
                service.run_batch(answer["id"])
                batch = service.batch(answer["id"])
                self.assertEqual(matched(batch), [(twin, 1), (twin, 2)])
                self.assertRegex(" ".join(notes(built, batch)), lost)

    def test_an_old_page_is_told_which_choice_of_another_app_it_took_away(self):
        with recording(*STARTS[:2], listed=((STARTS[0], (0, 0)),)) as built:
            series, batch, old = built.series[0], built.run(), built.service()
            self.assertEqual(matched(batch), [(series, 1), None])
            choose(built, batch, 1, series, 2)
            answer = old.pick_match(batch["id"], 0, series, 2, maps_of(batch)[0]["start_ms"])
            self.assertRegex(answer["notice"], "lost its match, Bind of .* A person now chose its official map for another map")

    def test_refused_matches_stay_saved_until_others_take_their_place(self):
        with recording(*STARTS, listed=(STARTS,)) as built:
            batch = built.run()
            window, first = batch["meta_window_id"], rounds(built, batch)["rounds"]
            before = built.saved.read_bytes()
            for answers in (built.root / "official" / "answers").iterdir():
                answers.unlink()
            built.grid.fault = "offline"
            built.recognize = recognize(KILL_ROWS, board=maps_board(*STARTS, other=recap), hidden=((119, 170),))
            with mock.patch("backend.workflow.SCOREBOARD_READER_VERSION", "newer"):
                for built.window in ("", window):
                    with self.subTest(window=built.window):
                        again = built.run()
                        source, = again["sources"]
                        self.assertEqual(matched(again), [None, None])
                        said = " ".join(filter(None, (again["error"], source["error"])))
                        self.assertIn("do not agree with the maps it shows", said)
                        self.assertIn("GRID could not be reached", said)
                        self.assertEqual(built.saved.read_bytes(), before)
                        self.assertEqual(rounds(built, batch)["rounds"], first, "the report stays")
                self.assertIn("Its report was not changed", said)
                built.grid.fault = None
                self.assertEqual(matched(built.run()), [(built.series[0], 1), (built.series[0], 2)])

    def test_a_corrected_map_that_disappears_keeps_its_match_and_its_report(self):
        with recording(*STARTS, listed=(STARTS,)) as built:
            batch = built.run()
            correct_map(built, 3)
            before, report = built.saved.read_bytes(), rounds(built, batch)["rounds"]
            built.recognize = recognize(KILL_ROWS, board=maps_board(*STARTS, other=recap), hidden=((119, 170),))
            with mock.patch("backend.workflow.SCOREBOARD_READER_VERSION", "newer"):
                for _time in range(2):
                    again = built.run()
                    self.assertIn("do not agree with the maps it shows", again["error"])
                    self.assertIn("The match was not changed, because a person has corrected or reviewed Lotus", again["error"])
                    self.assertEqual((built.saved.read_bytes(), rounds(built, batch)["rounds"]), (before, report))

    def test_a_choice_never_moves_a_corrected_map_to_another_part(self):
        with recording(*STARTS[:2], listed=(STARTS[:2],)) as built:
            batch, series = built.run(), built.series[0]
            correct_map(built, 2)
            before, report = built.saved.read_bytes(), rounds(built, batch)["rounds"]
            self.assertTrue(report)
            with self.assertRaisesRegex(ValueError, "not changed, because a person has corrected or reviewed Bind"):
                choose(built, batch, 0, series, 2)
            self.assertEqual((built.saved.read_bytes(), rounds(built, batch)["rounds"]), (before, report))
            self.assertEqual(matched(built.run()), [(series, 1), (series, 2)])

    def test_a_choice_made_in_another_running_app_is_not_written_over(self):
        with recording(*STARTS, listed=((STARTS[0], (0, 0), STARTS[2]),)) as built:
            twin = add(built, STARTS[0], (0, 0))
            batch, first_app = built.run(), built.service()
            choose(built, batch, 0, twin, 1)
            missing = add(built, STARTS[1])
            (built.root / "official" / "answers").rename(built.root / "official" / "old answers")
            again = first_app.submit_batch(sources=[str(built.source)], target_team="Fnatic", meta_window_id="")
            first_app.run_batch(again["id"])
            for service in (first_app, built.service()):
                self.assertEqual(matched(service.batch(again["id"])), [(twin, 1), (missing, 1), (built.series[0], 3)])
            self.assertEqual(json.loads(built.saved.read_text())["maps"][0]["record"]["chosen_by"], "person")

    def test_a_match_saved_for_one_map_gives_way_when_the_recording_shows_two(self):
        for chosen_by in ("app", "person"):
            with self.subTest(chosen_by), recording(*STARTS[:2], listed=(STARTS[:2],)) as built:
                first = built.run()
                saved = json.loads(built.saved.read_text())
                part = saved["maps"][0]
                built.saved.write_text(json.dumps({
                    "schema_version": "1.0", "source_sha256": built.digest, "record": {**part["record"], "chosen_by": chosen_by},
                    "snapshot": saved["snapshots"][0], "binding": {"source_sha256": built.digest, **part["binding"]}}))
                batch = built.run()
                self.assertEqual((batch["status"], matched(batch)), ("completed", matched(first)))
                said, = [text for text in notes(built, batch) if "is for one map, but it shows several" in text]
                self.assertEqual("a person chose for the whole recording, Ascent of" in said, chosen_by == "person")
                self.assertEqual({row["official_map"] for row in rounds(built, batch)["rounds"]}, {"Ascent", "Bind"})

    def test_a_map_of_another_event_on_the_same_dates_is_left_out(self):
        with recording(*STARTS, listed=((STARTS[0], (0, 0), STARTS[2]),)) as built:
            add(built, STARTS[1], event="Invented Cup 2031 (Playoffs: Final)")
            batch, series = built.run(), built.series[0]
            self.assertIn("This map is from Invented Cup 2031", maps_of(batch)[1]["reason"])
            built.window = batch["meta_window_id"]
            batch = built.run()
            self.assertEqual(matched(batch), [(series, 1), None, (series, 3)])
            self.assertIn("belongs to another event than the one you chose", maps_of(batch)[1]["reason"])

    def test_a_report_covers_one_event_and_a_tie_is_left_to_a_person(self):
        with recording(*STARTS, listed=(STARTS[:1],)) as built:
            here = built.series[0]
            there = add(built, STARTS[1], **ELSEWHERE)
            batch = built.run()
            self.assertEqual((batch["status"], matched(batch)), ("completed", [None, None, None]))
            self.assertIn("as many maps from VCT Elsewhere - Stage 1 2031 (Playoffs) as from VCT Nowhere", maps_of(batch)[0]["reason"])
            self.assertEqual(maps_of(batch)[1]["closest"][0]["series_id"], there)
            batch = choose(built, batch, 1, there, 1)
            self.assertEqual(matched(batch), [None, (there, 1), None])
            self.assertIn("This map is from VCT Nowhere - Stage 2 2031 (Regular Season), and the report of this recording covers "
                          "VCT Elsewhere - Stage 1 2031 (Playoffs)", maps_of(batch)[0]["reason"])
            self.assertTrue(any("from VCT Nowhere" in text and "not in this report" in text for text in notes(built, batch)))
            # The event that a person chooses for a batch counts too, when the recording shows it.
            elsewhere = batch["meta_window_id"]
            batch = choose(built, batch, 0, here, 1)
            self.assertEqual(matched(batch), [(here, 1), None, None])
            self.assertNotEqual(batch["meta_window_id"], elsewhere)

    def test_the_event_with_the_most_maps_counts_until_a_person_chooses_another(self):
        with recording(*STARTS, listed=((STARTS[0], (0, 0), STARTS[2]),)) as built:
            here = built.series[0]
            batch = built.run()
            nowhere = batch["meta_window_id"]
            there = add(built, STARTS[1], **ELSEWHERE)
            (built.root / "official" / "answers").rename(built.root / "official" / "old answers")
            batch = built.run()
            self.assertEqual(matched(batch), [(here, 1), None, (here, 3)])
            self.assertIn("This map is from VCT Elsewhere", maps_of(batch)[1]["reason"])
            built.window = nowhere
            self.assertEqual(matched(built.run()), [(here, 1), None, (here, 3)])
            built.window = next(row["id"] for row in built.service().meta_windows() if "nowhere" not in row["id"])
            batch = built.run()
            self.assertEqual(matched(batch), [(here, 1), None, (here, 3)], "no map is from the chosen event")
            self.assertIn("from another event", batch["sources"][0]["error"])

    def test_saved_matches_that_cannot_be_right_are_refused_as_a_whole(self):
        self.check_refused(True)

    def test_saved_matches_that_cannot_be_right_are_refused_without_the_service_too(self):
        self.check_refused(False)

    def check_refused(self, *service):
        def damage(built):
            built.saved.write_text(built.saved.read_text().replace('"ordinal": 2', '"ordinal": 1'))

        def show_another(built):
            saved = json.loads(built.saved.read_text())
            saved["maps"][1]["record"]["rounds"][0]["winner"] ^= 1
            saved["maps"][1]["record"]["rounds"][1]["winner"] ^= 1
            built.saved.write_text(json.dumps(saved))

        def move(built):
            saved = json.loads(built.saved.read_text())
            for row in saved["maps"]:
                row["start_ms"], row["end_ms"] = row["start_ms"] + 40_000_000, row["end_ms"] + 40_000_000
            built.saved.write_text(json.dumps(saved))

        for change, reason in ((damage, "could not be used"), (move, "do not agree with the maps it shows"),
                               (show_another, "do not agree with the maps it shows")):
            for back in service:
                with self.subTest(change.__name__, service=back), recording(*STARTS[:2], listed=(STARTS[:2],)) as built:
                    first = built.run()
                    change(built)
                    # A damaged file does not name its event either.
                    built.window = first["meta_window_id"] if back and change is not damage else ""
                    if not back:
                        for answers in (built.root / "official" / "answers").iterdir():
                            answers.unlink()
                        built.grid.fault = "offline"
                    batch = built.run()
                    if back:
                        self.assertEqual(matched(batch), matched(first))
                        said = [text for text in notes(built, batch) if "looked for them again" in text]
                        self.assertEqual(len(said), 1)
                        self.assertIn(reason, said[0])
                    else:
                        self.assertEqual((batch["status"], matched(batch)), ("failed", [None, None]))
                        self.assertIn(reason, batch["error"])
                        self.assertIn("GRID could not be reached", batch["error"])

    def test_a_reviewed_recording_keeps_its_parts_and_is_only_compared(self):
        series, real = "vct-emea-2025-stage2-koi-fnatic", recorded_context._source_bindings
        with recording(*STARTS[:2]) as built:
            part = {"source_sha256": built.digest, "series_key": series, "map_ordinal": 1, "provider": "vlr",
                    "provider_match_id": "1", "provider_game_id": "1", "source_url": "https://example.org/",
                    "start_ms": 0, "end_ms": 45_000, "segment_review_status": "unreviewed_candidate"}
            window = built.service().recorded_context.series_window(series)
            # The listed first map ended 7:13. The rounds are invented.
            add(built, [1, 0] + [1, 0, 1] * 6, STARTS[1], date=window.start.isoformat().replace("+00:00", "Z"))
            add_part = lambda paths, metadata: {**real(paths, metadata), **recorded_context._bindings([part], metadata)}
            with mock.patch.object(recorded_context, "_source_bindings", add_part):
                built.window = window.id
                batch = built.run()
                self.assertEqual(matched(batch), [(built.series[0], 1), None])
                self.assertIn("is not the match recorded for this part", maps_of(batch)[1]["reason"])
                self.assertTrue(any(text.startswith("The app did not compare the map from 0:00:") for text in notes(built, batch)))
                self.assertEqual(list(games(built)), [series])
                self.assertEqual(len(rounds(built, batch)["official_record"]), 1)
                self.assertEqual([(row.start_ms, row.end_ms) for row in built.service().recorded_context.source_segments(
                    built.digest)], [(0, 45_000)])


    def test_the_choice_for_one_map_reaches_the_workflow(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, {
                "WAYFINDER_DB_PATH": f"{root}/db.sqlite3", "WAYFINDER_ARTIFACTS_PATH": f"{root}/artifacts"}):
            main = importlib.import_module("backend.main")
        client = TestClient(main.app, base_url="http://localhost")
        with mock.patch.object(main, "workflow") as workflow:
            workflow.pick_match.return_value = {"id": "2"}
            for start in ({}, {"start_ms": 0}, {"start_ms": 61_500}):
                answer = client.post("/workflow/batches/1/official-match", json={
                    "source": 0, "series_id": "9000", "ordinal": 2, **start})
                self.assertEqual(answer.status_code, 202)
                workflow.pick_match.assert_called_with("1", 0, "9000", 2, start.get("start_ms"))
            self.assertEqual(client.post("/workflow/batches/1/official-match", json={
                "source": 0, "series_id": "9000", "ordinal": 2, "start_ms": -1}).status_code, 422)


def correct_map(built, ordinal):
    with built.store.session() as session:
        game_id = next(row.id for row in session.scalars(select(MapGame)) if row.ordinal == ordinal)
    correct(built, "map_revision", game_id, game_id, {"official_map": "Haven"})


def games_of(built):
    with built.store.session() as session:
        return [{"ordinal": row.ordinal, "official_map": row.official_map} for row in session.scalars(select(MapGame))]


if __name__ == "__main__":
    unittest.main()
