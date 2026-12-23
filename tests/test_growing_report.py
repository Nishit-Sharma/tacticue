"""One report per team and event that grows with every batch, counts every map once, and leaves out what a person left out."""
from __future__ import annotations

import itertools
import json
import math
import multiprocessing
import sqlite3
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from sqlalchemy import select

from backend.workflow import LocalWorkflowService
from backend import left_out, unfinished
from tests.official_matches import KEY
from tests.report_desk import TEAM, desk
from tests.test_official_workflow import setup
from tests.test_unknown_match import doors, report_of, upload
from wayfinder import store as store_module
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import Artifact, GroundTruthCorrection, MapGame, Source, StageRun
from wayfinder.recorded_context import NOT_KNOWN_WINDOW, SCRIM_WINDOW
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


class DeskCase(unittest.TestCase):
    def setUp(self):
        self.desk = self.enterContext(desk())

    def playbooks(self, report=None):
        return {row["official_map"]: (row["map_games"], row["round_count"]) for row in (report or self.desk.report())["map_playbooks"]
                if row["map_games"]}


class GrowsTests(DeskCase):
    def test_a_second_batch_adds_its_reviewed_map_to_the_report(self):
        for name, match in (("first.mp4", "one"), ("second.mp4", "two")):
            self.desk.recording(name, match)
            self.assertEqual(self.desk.run(name)["status"], "completed")
        report = self.desk.report()
        first, second = map(self.desk.game, ("first.mp4", "second.mp4"))
        self.assertEqual(set(self.desk.rounds(report)), {(first, 1), (first, 2), (second, 1), (second, 2)})
        self.assertEqual(self.playbooks(report), {"Ascent": ([str(first), str(second)], 4)})
        claim, = report["map_playbooks"][0]["claims"]
        self.assertEqual((claim["numerator"], claim["denominator"]), (4, 4))
        self.assertTrue(all(row["has_dossier"] for row in self.desk.service.recent_batches(9)["items"]))

    def test_a_team_name_in_another_spelling_opens_the_same_report(self):
        for name, match, team in (("a.mp4", "one", "Paper Rex"), ("b.mp4", "two", "PAPER REX"), ("c.mp4", "three", "KRÜ"), ("d.mp4", "four", "krü")):
            self.desk.recording(name, match, team=team)
            batch = self.desk.run(name, team=team)
            self.assertEqual(batch["status"], "completed", batch["sources"][0]["error"])
        for spellings in (("Paper Rex", "paper rex", "PAPER REX"), ("KRÜ", "krü", "Krü")):
            for team in spellings:
                with self.subTest(team=team):
                    report = self.desk.service.dossier(target_team=team, meta_window_id=self.desk.window)
                    self.assertEqual(len(self.desk.rounds(report)), 4)
                    self.assertEqual(len(report["recordings"]), 2)
        self.assertTrue(all(row["has_dossier"] for row in self.desk.service.recent_batches(9)["items"]))

    def test_the_order_of_the_batches_and_reruns_change_nothing(self):
        recordings = {"a.mp4": ("one", "Ascent"), "b.mp4": ("two", "Haven"), "c.mp4": ("three", "Bind")}
        seen = set()
        for order in itertools.permutations(recordings):
            with self.subTest(order=order), desk() as again:
                for name in order:
                    again.recording(name, recordings[name][0], recordings[name][1])
                    again.run(name)
                again.run(order[0])
                again.run(*order[1:])
                report = again.report()
                names = again.history.maps()
                seen.add(json.dumps([
                    sorted((names[game], number, *facts) for (game, number), facts in again.rounds(report).items()),
                    sorted((row["official_map"], [names[int(game)] for game in row["map_games"]], row["round_count"]) for row in report["map_playbooks"]),
                    sorted((row["label"], row["numerator"], row["denominator"]) for row in report["emergency_brief"]["strengths"])]))
                self.assertEqual({row["state"] for row in report["recordings"]}, {"in_report"})
        self.assertEqual(len(seen), 1, "the order of the batches shows in the report")
        self.assertEqual(len(json.loads(seen.pop())[0]), 6)

    def test_a_correction_stays_whether_it_came_before_or_after_the_other_batch(self):
        for before in (True, False):
            with self.subTest(before=before), desk() as again:
                again.recording("a.mp4", "one")
                again.recording("b.mp4", "two")
                again.run("a.mp4")
                if before:
                    again.correct("a.mp4", side="defense")
                again.run("b.mp4")
                if not before:
                    again.correct("a.mp4", side="defense")
                again.run("b.mp4")
                a, b = again.game("a.mp4"), again.game("b.mp4")
                self.assertEqual({key: side for key, (side, _outcome) in again.rounds().items()},
                                 {(a, 1): "defense", (a, 2): "attack", (b, 1): "attack", (b, 2): "attack"})

    def test_a_batch_that_fails_or_stops_takes_no_map_away(self):
        self.desk.recording("a.mp4", "one")
        self.desk.recording("b.mp4", "two")
        self.desk.run("a.mp4")
        before = self.desk.rounds()
        for error in (RuntimeError("the disk is full"), KeyboardInterrupt()):
            for name in ("b.mp4", "a.mp4"):
                with self.subTest(error=error, name=name), mock.patch.object(LocalWorkflowService, "_analyze_source", side_effect=error):
                    try:
                        self.desk.run(name)
                    except KeyboardInterrupt:
                        pass
                    self.assertEqual(self.desk.rounds(), before)
                    row = self.desk.listed()[name]
                    expected = {("a.mp4", True): "in_report", ("a.mp4", False): "in_report",
                                ("b.mp4", True): "failed", ("b.mp4", False): "running"}[name, isinstance(error, RuntimeError)]
                    self.assertEqual(row["state"], expected, row)
                    if isinstance(error, RuntimeError):
                        self.assertIn("the disk is full.", row["text"])

    def test_one_damaged_result_costs_only_its_own_maps_and_is_named(self):
        for name, match in (("a.mp4", "one"), ("b.mp4", "two"), ("c.mp4", "three")):
            self.desk.recording(name, match)
            self.desk.run(name)
        self.desk.correct("a.mp4", side="defense")
        whole, lost = self.desk.rounds(), self.desk.game("b.mp4")
        path = self.desk.result_file("b.mp4")
        content = path.read_bytes()
        for damaged in (None, b"", content[:-1], content.replace(b"Fnatic", b"fnatic", 1)):
            with self.subTest(damaged=damaged and len(damaged)):
                path.unlink() if damaged is None else path.write_bytes(damaged)
                report = self.desk.report()
                self.assertEqual(self.desk.rounds(report), {key: value for key, value in whole.items() if key[0] != lost})
                # One reason, once: a missing file on top of the page, a damaged one among the unknowns.
                said = [*report["unknowns"], *([report["results_missing"]] if "results_missing" in report else [])]
                self.assertEqual([text for text in said if "b.mp4" in text or "incomplete" in text or "unavailable or altered" in text], [
                    self.desk.listed(report)["b.mp4"]["text"]])
                self.assertEqual("results_missing" in report, damaged is None)
                self.assertEqual(self.desk.listed(report)["b.mp4"]["state"], "damaged")
                path.write_bytes(content)
        self.assertEqual(self.desk.rounds(), whole)

    def test_two_recordings_with_different_vetoes_can_come_in_one_batch(self):
        for name, match in (("a.mp4", "one"), ("b.mp4", "two")):
            self.desk.recording(name, match)
        companion = self.desk.root / "b.mp4.wayfinder.json"
        companion.write_text(companion.read_text().replace('["Ascent", "Bind", "Haven"]', '["Ascent", "Bind", "Split"]'))
        batch = self.desk.run("a.mp4", "b.mp4")
        self.assertEqual((batch["status"], batch["error"]), ("completed", None))
        report = self.desk.report()
        self.assertEqual(len(self.desk.rounds(report)), 4)
        self.assertIn("The Veto Forecast is the one of b.mp4. a.mp4 has another one, which is not shown.", report["unknowns"])

    def test_running_a_recording_again_repairs_its_damaged_result(self):
        self.desk.app_read("a.mp4", ("one", 1, "Ascent", ["us", "them"]))
        self.desk.app_read("b.mp4", ("two", 1, "Bind", ["us", "them"]))
        path = self.desk.result_file("a.mp4")
        content = path.read_bytes()
        for damaged in (b"{}", content[:-1] + b" "):
            path.write_bytes(damaged)
            self.assertEqual({row["official_map"] for row in self.desk.report()["machine_read_rounds"]["rounds"]}, {"Bind"})
            self.desk.app_read("a.mp4", ("one", 1, "Ascent", ["us", "them"]))
            self.assertEqual({row["official_map"] for row in self.desk.report()["machine_read_rounds"]["rounds"]}, {"Ascent", "Bind"})

    def test_a_lost_clip_costs_only_its_own_map(self):
        for name, match in (("a.mp4", "one"), ("b.mp4", "two")):
            self.desk.recording(name, match)
            self.desk.run(name)
        analysis = json.loads(self.desk.result_file("a.mp4").read_bytes())["analysis"]
        clip = self.desk.service.evidence_artifact(analysis["observations"][0]["evidence_ids"][0])[0]
        clip.write_bytes(b"other")
        report = self.desk.report()
        self.assertEqual({game for game, _number in self.desk.rounds(report)}, {self.desk.game("b.mp4")})
        self.assertIn("Ascent in a.mp4 is not in this report, because one of its clips is missing or was changed.", report["unknowns"])
        self.assertEqual(self.desk.listed(report)["a.mp4"]["state"], "not_shown")


class SameMapTests(DeskCase):
    """Two recordings of one official map."""

    def both(self, **second):
        self.desk.recording("a.mp4", "one")
        self.desk.recording("b.mp4", "one", **second)
        self.desk.run("a.mp4")
        self.desk.run("b.mp4")

    def test_its_rounds_count_once_and_the_report_says_whose_they_are(self):
        self.both()
        report = self.desk.report()
        self.assertEqual(sorted(number for _game, number in self.desk.rounds(report)), [1, 2])
        self.assertEqual(self.playbooks(report), {"Ascent": ([str(self.desk.game("a.mp4"))], 2)})
        self.assertIn("Ascent: a.mp4 and b.mp4 show the same map. Each of its rounds counts once: rounds 1 and 2 from a.mp4.",
                      report["unknowns"])
        self.assertEqual({name: (row["state"], row["text"]) for name, row in self.desk.listed(report).items()}, {
            "a.mp4": ("in_report", "In the report."), "b.mp4": ("in_report", "In the report. The rounds of Ascent are taken from "
                                                               "a.mp4, which shows the same map.")})
        self.assertTrue(all(row["has_dossier"] for row in self.desk.service.recent_batches(9)["items"]))

    def test_what_they_disagree_about_is_unknown_until_a_person_settles_it(self):
        self.both(winners=("Fnatic", "GiantX"), sides=("defense", "attack"))
        report = self.desk.report()
        self.assertEqual([facts for _key, facts in sorted(self.desk.rounds(report).items())], [("unknown", "won"), ("attack", None)])
        self.assertIn("Ascent: the recordings disagree about the winner of round 2, so it is unknown.", report["unknowns"])
        self.assertIn("Ascent: the recordings disagree about the side of round 1, so it is unknown.", report["unknowns"])
        self.desk.correct("b.mp4", 1, side="defense")
        self.assertEqual([facts[0] for _key, facts in sorted(self.desk.rounds().items())], ["defense", "attack"])

    def test_a_round_corrected_in_either_recording_is_the_one_that_counts(self):
        self.both()
        self.desk.correct("b.mp4", 2, side="defense")
        report = self.desk.report()
        self.assertEqual({number: side for (_game, number), (side, _outcome) in self.desk.rounds(report).items()}, {1: "attack", 2: "defense"})
        self.desk.correct("a.mp4", 1, side="defense")
        report = self.desk.report()
        self.assertEqual({number: side for (_game, number), (side, _outcome) in self.desk.rounds(report).items()}, {1: "defense", 2: "defense"})
        # Rounds from two recordings are still rounds of one map, for everything that counts maps.
        self.assertEqual([count for _maps, count in self.playbooks(report).values()], [2])
        self.assertEqual(len({game for game, _number in self.desk.rounds(report)}), 1)

    def test_leaving_one_out_brings_the_other_one_in(self):
        self.both(winners=("Fnatic", "GiantX"))
        self.desk.leave_out("a.mp4")
        self.assertEqual(self.desk.rounds(), {(self.desk.game("b.mp4"), 1): ("attack", "won"), (self.desk.game("b.mp4"), 2): ("attack", "lost")})


class SaidByPeopleTests(DeskCase):
    """What a person says about an official map holds for it in every recording, whichever one they said it in."""

    def setUp(self):
        super().setUp()
        for name in ("a.mp4", "b.mp4"):
            self.desk.recording(name, "one")
            self.desk.run(name)

    def facts(self, report=None):
        return {number: facts for (_game, number), facts in self.desk.rounds(report).items()}

    def seen(self, report=None):
        return {row["round_number"]: [seen["value"] for seen in row["observations"]]
                for row in (report or self.desk.report())["round_explorer"]["rounds"]}

    def test_values_said_in_two_recordings_all_count(self):
        winner, side = ("score", {"winner": "giantx"}), ("side", {"side": "defense"})
        for first, second in ((winner, side), (side, winner)):
            with self.subTest(first=first), desk() as again:
                for name in ("a.mp4", "b.mp4"):
                    again.recording(name, "one")
                    again.run(name)
                again.say("a.mp4", first[0], 1, **first[1])
                again.say("b.mp4", second[0], 1, **second[1])
                report = again.report()
                self.assertEqual(self.facts.__func__(SimpleNamespace(desk=again), report), {1: ("defense", None), 2: ("attack", "won")})
                claim, = report["map_playbooks"][0]["claims"]
                self.assertEqual((claim["numerator"], claim["denominator"]), (1, 1), "a round that a person says was lost counts as won")

    def test_two_people_who_contradict_each_other_leave_it_unknown(self):
        self.desk.say("a.mp4", "side", 1, side="defense")
        self.desk.say("b.mp4", "side", 1, side="attack")
        self.desk.say("a.mp4", "score", 2, winner="giantx")
        self.desk.say("b.mp4", "score", 2, winner="Fnatic")
        report = self.desk.report()
        self.assertEqual(self.facts(report), {1: ("unknown", "won"), 2: ("attack", None)})
        for text in ("side of round 1", "winner of round 2"):
            self.assertIn(f"Ascent: the recordings disagree about the {text}, so it is unknown.", report["unknowns"])

    def test_a_corrected_name_is_the_name_of_the_map_everywhere(self):
        for name, other in (("a.mp4", "b.mp4"), ("b.mp4", "a.mp4")):
            with self.subTest(name=name):
                self.desk.say(name, "map_revision", official_map="Pearl" if name == "a.mp4" else "Lotus")
                self.desk.say(other, "side", 2, side="defense")
                report, called = self.desk.report(), "Pearl" if name == "a.mp4" else "Lotus"
                self.assertEqual({key: (len(ids), count) for key, (ids, count) in self.playbooks(report).items()}, {called: (1, 2)})
                self.assertEqual({row["official_map"] for row in report["round_explorer"]["rounds"]}, {called})
                self.assertEqual({played["official_map"] for row in report["recordings"] for played in row["maps"]}, {called})
        self.assertIn("Lotus: people named this map Pearl in a.mp4 and Lotus in b.mp4. The newest name counts.", report["unknowns"])

    def test_a_corrected_opponent_holds_and_two_different_ones_are_unknown(self):
        self.desk.say("b.mp4", "identity", opponent="Karmine")
        self.desk.say("a.mp4", "side", 2, side="defense")
        report = self.desk.report()
        self.assertEqual({row["opponent"] for row in report["round_explorer"]["rounds"]}, {"Karmine"})
        # As in one recording: no clip proves a result against another team.
        self.assertEqual(self.facts(report), {1: ("attack", None), 2: ("defense", None)})
        self.desk.say("a.mp4", "identity", opponent="Heretics")
        report = self.desk.report()
        self.assertEqual({row["opponent"] for row in report["round_explorer"]["rounds"]}, {"Unknown"})
        self.assertIn("Ascent: people corrected the opponent to Karmine in b.mp4 and Heretics in a.mp4, so it is unknown.", report["unknowns"])

    def test_what_is_seen_comes_whole_from_the_recording_corrected_last(self):
        self.desk.say_seen("b.mp4", 1, "B Main")
        self.desk.say("a.mp4", "side", 1, side="defense")
        report = self.desk.report()
        self.assertEqual((self.seen(report)[1], self.facts(report)[1][0]), (["A Main->B Site", "B Main"], "defense"))
        self.assertFalse([text for text in report["unknowns"] if "corrected last" in text])
        self.desk.say_seen("a.mp4", 1, "C Main")
        report = self.desk.report()
        self.assertEqual(self.seen(report)[1], ["A Main->B Site", "C Main"])
        self.assertIn("Ascent: people corrected what is seen in round 1 in more than one recording. The kills of two recordings are not "
                      "mixed, so a.mp4 counts there, which was corrected last.", report["unknowns"])
        self.desk.say("b.mp4", "live_replay", 2, broadcast_state="replay")
        self.desk.say("a.mp4", "side", 2, side="defense")
        self.assertEqual((self.seen()[2], self.facts()[2][0]), ([], "defense"))

    def test_it_holds_when_its_own_recording_cannot_be_shown(self):
        self.desk.say("a.mp4", "score", 1, winner="giantx")
        self.desk.say("a.mp4", "map_revision", official_map="Pearl")
        for path in (self.desk.clip_file("a.mp4"), self.desk.result_file("a.mp4")):
            with self.subTest(path=path):
                content = path.read_bytes()
                path.write_bytes(b"{}")
                report = self.desk.report()
                self.assertEqual({game for game, _number in self.desk.rounds(report)}, {self.desk.game("b.mp4")})
                self.assertEqual((self.facts(report), list(self.playbooks(report))), ({1: ("attack", None), 2: ("attack", "won")}, ["Pearl"]))
                path.write_bytes(content)
        self.desk.leave_out("a.mp4")
        self.assertEqual((self.facts()[1], list(self.playbooks())), (("attack", "won"), ["Ascent"]))

    def test_the_part_that_the_app_read_follows_the_same_rule(self):
        self.desk.app_read("c.mp4", ("two", 1, "Haven", ["us", "us"]))
        self.desk.app_read("d.mp4", ("two", 1, "Haven", ["us", "us"]))
        self.desk.service._rebuild_report(TEAM, self.desk.window)
        self.desk.say("d.mp4", "map_revision", official_map="Lotus")
        report = self.desk.report()
        part = report["machine_read_rounds"]
        self.assertEqual({row["official_map"] for row in part["rounds"]}, {"Lotus"})
        self.assertEqual([(row["official_map"], row["count"], row["out_of"]) for row in part["claims"]
                          if row["kind"] == "rounds_won" and row["side"] == "attack"], [("Lotus", 2, 2)])
        self.assertEqual({name: len(ids) for name, (ids, _count) in self.playbooks(report).items()}, {"Ascent": 1, "Lotus": 1})
        # The app read this map too, and what a person said there holds for the reviewed rounds.
        self.desk.app_read("e.mp4", ("one", 1, "Ascent", ["us", "us"]))
        self.desk.service.correct_reading(map_game_id=self.desk.game("e.mp4"), key="round:4500", change={"winner": "opponent"},
                                          author="analyst", reason="seen")
        self.assertEqual(self.facts(), {1: ("attack", None), 2: ("attack", "won")})
        # The other way round: the reviewed recordings are damaged, and the rounds that the app read are shown.
        self.desk.say("a.mp4", "score", 2, winner="giantx")
        for name in ("a.mp4", "b.mp4"):
            self.desk.result_file(name).write_bytes(b"{}")
        claim = next(row for row in self.desk.report()["machine_read_rounds"]["claims"] if row["official_map"] == "Ascent" and
                     row["kind"] == "rounds_won" and row["side"] == "attack")
        self.assertEqual((claim["count"], claim["out_of"]), (0, 2))


class HeldBackTests(DeskCase):
    """A map that cannot be shown is named with its real reason, also when it is the only one."""

    def held_back(self, reason, *names):
        report = self.desk.report()
        for name in names:
            text = f"Ascent in {name} is not in this report, because {reason}."
            self.assertIn(text, report["unknowns"])
            self.assertEqual((self.desk.listed(report)[name]["state"], self.desk.listed(report)[name]["text"]), ("not_shown", text))
            self.assertNotIn(self.desk.game(name), {game for game, _number in self.desk.rounds(report)})
        return report

    def test_a_lost_clip_in_every_recording(self):
        for names in (["a.mp4"], ["a.mp4", "b.mp4"]):
            with self.subTest(names=names):
                self.desk.recording(names[-1], names[-1][0])
                self.desk.run(names[-1])
                self.desk.clip_file(names[-1]).write_bytes(b"other")
                self.assertEqual(self.held_back("one of its clips is missing or was changed", *names)["map_playbooks"], [])

    def test_opening_the_report_finishes_a_correction_that_was_interrupted(self):
        self.desk.recording("a.mp4", "one")
        self.desk.run("a.mp4")
        with mock.patch("backend.workflow.recompute_correction", side_effect=RuntimeError("the app stopped")):
            with self.assertRaises(RuntimeError):
                self.desk.say("a.mp4", "side", 1, side="defense")
            self.held_back("the work after a correction of it was not finished. Run the recording again", "a.mp4")
        self.assertEqual({side for side, _outcome in self.desk.rounds().values()}, {"defense", "attack"})
        self.assertEqual(self.desk.listed()["a.mp4"]["text"], "In the report.")

    def test_one_map_whose_correction_cannot_be_finished_does_not_hold_up_the_next(self):
        for name, match in (("a.mp4", "one"), ("b.mp4", "two")):
            self.desk.recording(name, match)
            self.desk.run(name)
        with mock.patch("backend.workflow.recompute_correction", side_effect=RuntimeError("the app stopped")):
            for name in ("a.mp4", "b.mp4"):
                with self.assertRaises(RuntimeError):
                    self.desk.say(name, "side", 1, side="defense")
        # Whichever of them is broken, the other one is finished.
        for broken, healthy in (("a.mp4", "b.mp4"), ("b.mp4", "a.mp4")):
            with self.subTest(broken=broken), self.desk.store.session() as session:
                damaged = {self.desk.artifacts.root / session.get(Artifact, run.output_artifact_id).relative_path for run in session.scalars(
                    select(StageRun).where(StageRun.map_game_id == self.desk.game(broken), StageRun.output_artifact_id.is_not(None)))}
                kept = {path: path.read_bytes() for path in damaged}
                for path in damaged:
                    path.write_bytes(b"{}")
                shown = {game for game, _number in self.desk.rounds()}
                self.assertIn(self.desk.game(healthy), shown)
                self.assertNotIn(self.desk.game(broken), shown)
                for path, content in kept.items():
                    path.write_bytes(content)

    def test_the_batch_of_a_map_that_is_held_back_still_leads_to_the_report(self):
        self.desk.recording("a.mp4", "one")
        self.desk.run("a.mp4")
        links = lambda: [row["has_dossier"] for row in self.desk.service.recent_batches(9)["items"]]
        self.assertEqual(links(), [True])
        with mock.patch("backend.workflow.recompute_correction", side_effect=RuntimeError("the app stopped")):
            with self.assertRaises(RuntimeError):
                self.desk.say("a.mp4", "side", 1, side="defense")
            self.assertEqual(links(), [True])
            self.held_back("the work after a correction of it was not finished. Run the recording again", "a.mp4")

    def test_only_a_question_in_review_is_called_one(self):
        self.desk.recording("a.mp4", "one")
        self.desk.run("a.mp4")
        self.desk.say("a.mp4", "side", 1, side="defense")
        with self.desk.store.session() as session:
            game = session.get(MapGame, self.desk.game("a.mp4"))
            game.metadata_json = {**game.metadata_json, "critical_ambiguities": [{"code": "ambiguous_boundary", "message": "Which?"}]}
        self.held_back("a person corrected it, and Review still has a question about it. Answer it there", "a.mp4")
        self.assertTrue(ReviewService(self.desk.store).review_list(map_game_id=self.desk.game("a.mp4")))

    def test_an_error_of_any_kind_costs_only_its_own_map(self):
        for name in ("a.mp4", "b.mp4"):
            self.desk.recording(name, name[0])
            self.desk.run(name)
        self.desk.say("a.mp4", "side", 1, side="defense")
        with mock.patch("backend.report.effective_rounds_of", side_effect=ZeroDivisionError("odd")):
            self.held_back("what was saved about it cannot be read", "a.mp4")
            self.assertEqual({game for game, _number in self.desk.rounds()}, {self.desk.game("b.mp4")})

    def test_a_map_that_the_app_read_is_held_back_there_too(self):
        self.desk.recording("b.mp4", "two", "Bind")
        self.desk.run("b.mp4")
        self.desk.app_read("a.mp4", ("one", 1, "Ascent", ["us", "us"]))
        self.assertTrue(self.desk.report()["machine_read_rounds"]["rounds"])
        with mock.patch("backend.workflow.recompute_correction", side_effect=RuntimeError("the app stopped")):
            with self.assertRaises(RuntimeError):
                self.desk.say("a.mp4", "identity", opponent="Karmine")
            report = self.held_back("the work after a correction of it was not finished. Run the recording again", "a.mp4")
        self.assertEqual(report["machine_read_rounds"]["rounds"], [])

    def test_a_saved_copy_that_counts_a_map_twice_is_not_opened(self):
        for name in ("a.mp4", "b.mp4"):
            self.desk.recording(name, "one")
        self.desk.run("a.mp4", "b.mp4")
        for name in ("a.mp4", "b.mp4"):
            self.desk.result_file(name).write_bytes(b"{}")
        report = self.desk.report()
        self.assertEqual(self.desk.rounds(report), {})
        self.assertIn("An earlier saved copy of this report is not shown, because it counts a map twice", report["unknowns"])
        self.assertEqual({row["state"] for row in report["recordings"]}, {"damaged"})


class NotMadeTests(DeskCase):
    """Something goes wrong while the whole report is made. It says so, and nothing false about a map that was read."""

    def broken(self):
        return mock.patch("backend.report.once_per_map", side_effect=ZeroDivisionError("odd"))

    def test_the_earlier_saved_copy_is_called_one(self):
        for name in ("a.mp4", "b.mp4"):
            self.desk.recording(name, name[0])
            self.desk.run(name)
        with self.desk.store.session() as session:
            # Each batch saved a report of its own maps. Only the one of the first batch is left.
            for run in session.scalars(select(StageRun).where(StageRun.stage_key == "dossier")):
                run.stale = run.input_json.get("map_game_ids") != [self.desk.game("a.mp4")]
        with self.broken():
            report, items = self.desk.report(), LocalWorkflowService(self.desk.store, self.desk.artifacts).recent_batches(9)["items"]
        self.assertEqual(report["unknowns"][0], "The app could not make this report from its recordings, so this is an earlier saved copy.")
        self.assertTrue(report["partial"])
        self.assertEqual({game for game, _number in self.desk.rounds(report)}, {self.desk.game("a.mp4")})
        self.assertEqual({name: (row["state"], row["text"]) for name, row in self.desk.listed(report).items()}, {
            "a.mp4": ("in_report", "The report shows an earlier saved copy of it."),
            "b.mp4": ("not_shown", "Not in the report now, because the app could not make the report from its recordings.")})
        self.assertEqual([row["has_dossier"] for row in items], [True, True])
        self.assertNotIn("could not make", json.dumps(self.desk.report()))

    def test_a_map_that_the_copy_lacks_is_named(self):
        self.desk.app_read("a.mp4", ("one", 1, "Ascent", ["us"]), ("one", 2, "Bind", ["us"]))
        opened = self.desk.service._report.open(target_team=TEAM, meta_window_id=self.desk.window)
        opened = opened._replace(map_game_ids=opened.map_game_ids[:1], not_made=True)
        row, = self.desk.service._recordings(opened, TEAM, self.desk.window)
        self.assertEqual((row["state"], row["text"]), (
            "in_report", "In the report. Bind is not in the report now, because the app could not make the report from its recordings."))

    def test_without_a_saved_copy_it_says_that_there_is_none(self):
        self.desk.app_read("a.mp4", ("one", 1, "Ascent", ["us", "us"]))
        with self.broken():
            report = self.desk.report()
        self.assertEqual(report["unknowns"], [
            "The app could not make this report from its recordings, and it has no earlier saved copy that it can show."])
        self.assertEqual((self.desk.listed(report)["a.mp4"]["state"], self.desk.listed(report)["a.mp4"]["text"]), (
            "not_shown", "Not in the report now, because the app could not make the report from its recordings."))

    def test_the_home_page_forgets_it_after_a_moment(self):
        self.desk.recording("a.mp4", "one")
        self.desk.run("a.mp4")
        service = LocalWorkflowService(self.desk.store, self.desk.artifacts)
        scope = {"target_team": TEAM, "meta_window_id": self.desk.window}
        with self.broken():
            self.assertLess(service._shown_in(**scope).until, math.inf)
        with mock.patch("backend.workflow.time.monotonic", return_value=time.monotonic() + 11):
            self.assertEqual(service._shown_in(**scope).until, math.inf)


class BatchTextTests(DeskCase):
    """What a batch says about the report is what the report shows now."""

    STOPPED = {"text": "Ascent was read to its end. Bind (from 0:00:27 to 0:00:54) was not read, because the video could not be read. "
                       "Run the recording again; Ascent is not read a second time."}

    def setUp(self):
        super().setUp()
        self.ids = self.desk.app_read("a.mp4", ("one", 1, "Ascent", ["us", "them", "us"]), ("one", 2, "Bind", ["us", "them", "us"]))
        self.desk.app_read("b.mp4", ("two", 1, "Haven", ["us"]))
        with mock.patch.object(LocalWorkflowService, "_analyze_source", side_effect=RuntimeError(f"{self.STOPPED['text']} {unfinished.KEPT}")):
            self.failed = self.desk.run("a.mp4")["id"]

    def told(self):
        """What the batch of a run that kept the earlier result says, on its page and on the home page."""

        batch = self.desk.service.batch(self.failed, include_results=False)
        listed = next(row for row in self.desk.service.recent_batches(9)["items"] if row["id"] == self.failed)
        self.assertEqual(listed["notes"], [batch["sources"][0]["error"]])
        return batch["sources"][0]

    def later(self):
        """What an earlier run says that lacked Bind, now that another run read it."""

        with self.desk.store.session() as session:
            return self.desk.service._stopped_now(session, {**self.STOPPED, "missing": [{
                "map_game_id": self.ids[1], "official_map": "Bind", "place": "from 0:00:27 to 0:00:54", "rounds_shown": False}]},
                self.desk.source_id("a.mp4"), 0, TEAM, self.desk.window)["text"]

    def test_the_report_has_it(self):
        row = self.told()
        self.assertTrue(row["error"].endswith("Nothing is left to do, because the report has Bind."), row["error"])
        self.assertEqual((row["report_has"], row["left_out"]), (["Ascent", "Bind"], False))
        self.assertTrue(self.later().endswith("A later run of this recording read the rest, and the report has it."), self.later())

    def test_a_recording_left_out_is_not_in_the_report(self):
        self.desk.leave_out("a.mp4")
        row = self.told()
        self.assertEqual((row["report_has"], row["left_out"]), ([], True))
        self.assertTrue(row["error"].endswith(unfinished.LEFT_OUT), row["error"])
        self.assertTrue(self.later().endswith(f"A later run of this recording read the rest. {unfinished.LEFT_OUT}"), self.later())
        for text in (row["error"], self.later()):
            self.assertNotIn("report has", text)
        self.desk.leave_out("a.mp4", False)
        self.test_the_report_has_it()

    def test_a_map_that_is_held_back_is_not_in_the_report(self):
        with mock.patch("backend.workflow.recompute_correction", side_effect=RuntimeError("the app stopped")):
            with self.assertRaises(RuntimeError):
                self.desk.say("a.mp4", "identity", game=self.ids[1], opponent="Karmine")
            row = self.told()
            self.assertEqual(row["report_has"], ["Ascent"])
            self.assertTrue(row["error"].endswith("The report cannot show Bind now. It says why under Recordings."), row["error"])
            self.assertIn("The report cannot show Bind now.", self.later())

    def test_the_name_that_a_person_gave_the_map(self):
        self.desk.service._rebuild_report(TEAM, self.desk.window)
        self.desk.say("a.mp4", "map_revision", game=self.ids[1], official_map="Pearl")
        self.assertEqual(self.told()["report_has"], ["Ascent", "Pearl"])
        self.assertTrue(self.told()["error"].endswith("because the report has Pearl."), self.told()["error"])

    def test_a_missing_or_damaged_result_of_a_recording_left_out_is_not_on_top_of_the_report(self):
        path = self.desk.result_file("a.mp4")
        content = path.read_bytes()
        for damaged in (None, b"{}"):
            path.unlink() if damaged is None else path.write_bytes(damaged)
            self.assertIn("a.mp4", json.dumps([self.desk.report().get("results_missing"), self.desk.report()["unknowns"]]))
            self.desk.leave_out("a.mp4")
            report = self.desk.report()
            self.assertNotIn("a.mp4", json.dumps({**report, "recordings": []}))
            self.assertEqual(self.desk.listed(report)["a.mp4"]["state"], "left_out")
            self.desk.leave_out("a.mp4", False)
            path.write_bytes(content)


class HalvesTests(DeskCase):
    """The side of a half, and words about whole rounds, across the recordings of one map."""

    def change(self, name, change):
        """Publish the same result of this recording with something else in its rounds."""

        path = self.desk.result_file(name)
        result = json.loads(path.read_bytes())
        change({row["number"]: row for row in result["analysis"]["machine_read_rounds"]}, result["analysis"])
        saved = self.desk.store.register_artifact(self.desk.artifacts.put_bytes(json.dumps(result, sort_keys=True).encode(), "application/json"))
        self.desk.store.set_source_publication(self.desk.source_id(name), TEAM, self.desk.window, "complete", saved.id, str(self.desk.artifacts.root))

    def rounds(self, name):
        return {row["round_number"]: row for row in self.desk.report()["machine_read_rounds"]["rounds"]
                if row["map_game_id"] == str(self.desk.game(name))}

    def test_a_side_said_in_a_recording_that_is_not_shown_counts_for_the_whole_half(self):
        self.desk.app_read("c.mp4", ("one", 1, "Ascent", ["us", "us", "us"]))
        self.change("c.mp4", lambda rounds, _analysis: [row.update(side=None) for row in rounds.values()])
        self.desk.recording("a.mp4", "one")
        self.desk.run("a.mp4")
        self.desk.say("a.mp4", "side", 2, side="defense")
        # Its reviewed rounds are gone, so those that the app read are shown. One word of a person is enough for a half.
        self.desk.result_file("a.mp4").write_bytes(b"{}")
        # The list shows what each recording has itself. Round 2 has no other round that knows its side, and is counted with it below.
        self.assertEqual({number: row["side"] for number, row in self.rounds("c.mp4").items()}, {1: "defense", 2: None, 3: "defense"})
        claim, = [row for row in self.desk.report()["machine_read_rounds"]["claims"] if row["kind"] == "rounds_won"]
        self.assertEqual((claim["side"], claim["count"], claim["out_of"]), ("defense", 3, 3))
        self.desk.leave_out("a.mp4")
        self.assertEqual({row["side"] for row in self.rounds("c.mp4").values()}, {None})

    def test_a_round_confirmed_and_a_first_kill_named_in_one_recording(self):
        for name in ("c.mp4", "d.mp4"):
            self.desk.app_read(name, ("one", 1, "Ascent", ["us", "them"]), clips=2)
        state = self.rounds("c.mp4")[1]["state"]
        self.desk.service.correct_reading(map_game_id=self.desk.game("c.mp4"), key="round:4500", change={"complete": True}, author="analyst",
                                          reason="seen", saw=state, from_page=True)
        self.change("d.mp4", lambda rounds, _analysis: rounds[1].update(side="defense", winner="giantx"))
        part = self.desk.report()["machine_read_rounds"]
        won = {row["side"]: (row["count"], row["out_of"]) for row in part["claims"] if row["kind"] == "rounds_won"}
        # The winner and side of the confirmed round count, though the other recording shows something else.
        self.assertEqual(won, {"attack": (1, 2)})
        self.assertEqual([self.rounds(name)[1]["reviewed"] for name in ("c.mp4", "d.mp4")], [True, False])


class AppReadTests(DeskCase):
    def test_a_map_whose_rounds_are_all_withheld_costs_only_itself(self):
        self.desk.app_read("a.mp4", ("one", 1, "Ascent", ["us", "us"]))
        self.desk.app_read("b.mp4", ("two", 1, "Bind", ["us", "us"]))
        report = self.desk.report()
        clips = {sha for row in report["machine_read_rounds"]["rounds"] if row["official_map"] == "Ascent" for kill in row["kills"]
                 for sha in kill["evidence_ids"]}
        for sha in clips:
            self.desk.service.evidence_artifact(sha)[0].write_bytes(b"other")
        part = self.desk.report()["machine_read_rounds"]
        self.assertEqual({row["official_map"] for row in part["rounds"]}, {"Bind"})
        self.assertEqual(part["findings"]["counted"], 2)
        # An answer about a round that the page showed before.
        with self.assertRaisesRegex(ValueError, "This round has changed since the page was opened"):
            self.desk.service.correct_reading(map_game_id=self.desk.game("a.mp4"), key="round:4500", change={"first": "kill:3000:Theirs 0"},
                                              author="analyst", reason="seen")
        self.desk.leave_out("b.mp4")
        self.assertNotIn("findings", self.desk.report()["machine_read_rounds"])

    def counted(self, part):
        return {(row["official_map"], row["side"]): (row["count"], row["out_of"]) for row in part["claims"] if row["kind"] == "rounds_won"}

    def test_over_all_maps_is_said_only_when_no_map_of_the_report_is_missing(self):
        def begins(part):
            return {row["text"].split(",")[0] for row in part["claims"] if row["official_map"] is None and row["kind"] == "rounds_won"}

        def of(report):
            part = report["machine_read_rounds"]
            return begins(part), begins(part["unknown_match"])

        whole, lacking = ({"Over all maps"},) * 2, ({"Over the maps in this report"},) * 2
        for name, match, official_map in (("a.mp4", "one", "Ascent"), ("b.mp4", "two", "Bind"), ("c.mp4", "three", "Haven")):
            self.desk.app_read(name, (match, 1, official_map, ["us", "us"]))
        self.desk.app_read("x.mp4", (None, 1, "unknown map 1", ["us"] * 3), (None, 2, "unknown map 2", ["us"] * 3))
        self.assertEqual(of(self.desk.report()), whole)
        # Its result is damaged, and then gone.
        path = self.desk.result_file("c.mp4")
        content = path.read_bytes()
        path.write_bytes(b"{}")
        self.assertEqual(of(self.desk.report()), lacking)
        path.unlink()
        self.assertEqual(of(self.desk.report()), lacking)
        path.write_bytes(content)
        self.assertEqual(of(self.desk.report()), whole)
        # It is held back.
        with mock.patch("backend.workflow.recompute_correction", side_effect=RuntimeError("the app stopped")):
            with self.assertRaises(RuntimeError):
                self.desk.say("c.mp4", "identity", opponent="Karmine")
            self.assertEqual(of(self.desk.report()), lacking)
            # Another recording of the same map has it, so nothing is missing.
            self.desk.app_read("d.mp4", ("three", 1, "Haven", ["us", "us"]))
            self.assertEqual(of(self.desk.report()), whole)

    def test_a_map_without_a_round_that_is_shown_is_missing_too(self):
        for name, match, official_map in (("a.mp4", "one", "Ascent"), ("b.mp4", "two", "Bind"), ("c.mp4", "three", "Haven")):
            self.desk.app_read(name, (match, 1, official_map, ["us", "us"]))
        for row in self.desk.report()["machine_read_rounds"]["rounds"]:
            for kill in row["kills"] if row["official_map"] == "Haven" else ():
                self.desk.service.evidence_artifact(kill["evidence_ids"][0])[0].write_bytes(b"other")
        part = self.desk.report()["machine_read_rounds"]
        self.assertEqual({row["official_map"] for row in part["rounds"]}, {"Ascent", "Bind"})
        self.assertTrue(all(row["text"].startswith("Over the maps in this report, ") for row in part["claims"]
                            if row["official_map"] is None and row["kind"] == "rounds_won"))

    def test_a_scrim_or_unknown_match_is_counted_by_nothing_else(self):
        self.desk.app_read("official.mp4", ("one", 1, "Ascent", ["us", "us", "them"]))
        alone = self.desk.report()
        self.desk.app_read("unknown.mp4", (None, 1, "unknown map 1", ["them", "them", "them"]))
        self.desk.app_read("scrim.mp4", (None, 1, "unknown map 1", ["them", "them"]), window=SCRIM_WINDOW)
        both = self.desk.report()
        self.assertEqual(self.counted(both["machine_read_rounds"]), self.counted(alone["machine_read_rounds"]))
        self.assertEqual(both["machine_read_rounds"]["findings"], alone["machine_read_rounds"]["findings"])
        self.assertEqual(self.playbooks(both), self.playbooks(alone))
        self.assertEqual(self.counted(both["machine_read_rounds"]["unknown_match"])["unknown map 1", "attack"], (0, 3))
        self.assertNotIn("scrim.mp4", self.desk.listed(both))
        scrim = self.desk.service.dossier(target_team=TEAM, meta_window_id=SCRIM_WINDOW)
        self.assertEqual([row["name"] for row in scrim["recordings"]], ["scrim.mp4"])

    def test_the_newest_published_result_of_a_recording_wins_also_with_fewer_maps(self):
        self.desk.app_read("a.mp4", ("one", 1, "Ascent", ["us"] * 3), ("one", 2, "Bind", ["us"] * 3))
        self.desk.app_read("b.mp4", ("two", 1, "Ascent", ["them"] * 3))
        self.assertEqual(self.counted(self.desk.report()["machine_read_rounds"])[None, "attack"], (6, 9))
        self.desk.app_read("a.mp4", ("one", 1, "Ascent", ["us", "them", "them"]))
        report = self.desk.report()
        self.assertEqual(self.counted(report["machine_read_rounds"])["Ascent", "attack"], (1, 6))
        self.assertEqual(sorted(self.playbooks(report)), ["Ascent"])

    def test_a_recording_left_out_does_not_say_that_a_map_was_not_read(self):
        text = "The map from 0:01:00 to 0:02:00 is not in this report: the app could not read the names of its teams."
        self.desk.app_read("a.mp4", ("one", 1, "Ascent", ["us"] * 3), ("one", 2, "Bind", ["us"] * 3))
        self.desk.app_read("b.mp4", ("two", 1, "Haven", ["us"] * 3))
        HalvesTests.change(self, "b.mp4", lambda _rounds, analysis: analysis["unknowns"].append(text))
        over_all = lambda: {row["text"].endswith("Not every map was read.") for row in self.desk.report()["machine_read_rounds"]["claims"]
                            if row["official_map"] is None}
        self.assertEqual((over_all(), text in json.dumps(self.desk.report()["machine_read_rounds"]["maps_not_read"])), ({True}, True))
        self.desk.leave_out("b.mp4")
        self.assertEqual((over_all(), "maps_not_read" in self.desk.report()["machine_read_rounds"]), ({False}, False))

    def test_player_cards_are_in_no_report_yet(self):
        """Whoever puts them into one has to leave out what a person left out. Then this test goes."""

        for path in ("machine_read", "report", "workflow", "report_recordings"):
            self.assertNotIn("player_cards", (Path(__file__).parents[1] / "backend" / f"{path}.py").read_text())

    def test_leaving_out_removes_it_from_every_part(self):
        self.desk.app_read("a.mp4", ("one", 1, "Ascent", ["us"] * 3))
        alone = self.desk.report()
        self.desk.app_read("b.mp4", ("two", 1, "Bind", ["them"] * 3))
        self.desk.recording("c.mp4", "three", "Haven")
        self.desk.run("c.mp4")
        self.desk.leave_out("b.mp4")
        self.desk.leave_out("c.mp4")
        report = self.desk.report()
        for part in set(alone) - {"recordings"}:
            self.assertEqual(report[part], alone[part], part)
        self.assertEqual({name: row["left_out"] for name, row in self.desk.listed(report).items()}, {"a.mp4": False, "b.mp4": True, "c.mp4": True})
        self.assertEqual([row["official_map"] for row in self.desk.listed(report)["b.mp4"]["maps"]], ["Bind"])


class LeaveOutTests(DeskCase):
    def setUp(self):
        super().setUp()
        for name, match in (("a.mp4", "one"), ("b.mp4", "two")):
            self.desk.recording(name, match)
            self.desk.run(name)
        self.a, self.b = map(self.desk.game, ("a.mp4", "b.mp4"))

    def shown(self):
        return {game for game, _number in self.desk.rounds()}

    def test_it_stays_out_after_a_rerun_and_comes_back_with_its_corrections(self):
        self.desk.correct("b.mp4", side="defense")
        whole = self.desk.rounds()
        self.desk.leave_out("b.mp4")
        self.assertEqual(self.shown(), {self.a})
        batch = self.desk.run("b.mp4")
        self.assertEqual([row["left_out"] for row in batch["sources"]], [True])
        self.assertEqual([row["left_out"] for row in self.desk.service.batch(batch["id"], include_results=False)["sources"]], [True])
        self.assertEqual(self.shown(), {self.a})
        self.assertEqual(self.desk.listed()["b.mp4"]["state"], "left_out")
        with self.desk.store.session() as session:
            self.assertEqual(len(list(session.scalars(select(GroundTruthCorrection)))), 1)
            self.assertEqual(len(list(session.scalars(select(MapGame)))), 2)
        self.desk.leave_out("b.mp4", False)
        self.assertEqual(self.desk.rounds(), whole)

    def test_leaving_out_a_corrected_map_does_not_hold_the_others_back(self):
        self.desk.correct("a.mp4", side="defense")
        self.desk.leave_out("a.mp4")
        self.assertEqual(self.shown(), {self.b})

    def test_everything_left_out_leaves_an_empty_report_that_says_so(self):
        self.desk.leave_out("a.mp4")
        self.desk.leave_out("b.mp4")
        report = self.desk.report()
        self.assertEqual((self.desk.rounds(report), report["map_playbooks"]), ({}, []))
        self.assertIn("Every recording of this report was left out", report["unknowns"])
        self.assertEqual({row["state"] for row in report["recordings"]}, {"left_out"})
        # The way back is the report, so the home page still leads there.
        self.assertTrue(all(row["has_dossier"] for row in self.desk.service.recent_batches(9)["items"]))

    def test_the_choice_is_for_one_team_and_one_event_and_no_other_recording(self):
        other = LocalWorkflowService(self.desk.store, self.desk.artifacts)
        self.desk.app_read("b.mp4", (None, 1, "unknown map 1", ["us"]), window=SCRIM_WINDOW)
        self.desk.leave_out("b.mp4")
        scrim = other.dossier(target_team=TEAM, meta_window_id=SCRIM_WINDOW)
        self.assertEqual([row["left_out"] for row in scrim["recordings"]], [False])
        (self.desk.root / "copy.mp4").write_bytes((self.desk.root / "b.mp4").read_bytes() + b" cut again")
        self.desk.recording("copy.mp4", "four")
        self.desk.run("copy.mp4")
        self.assertFalse(self.desk.listed()["copy.mp4"]["left_out"])

    def test_a_double_click_and_two_windows_keep_the_last_wish(self):
        other = LocalWorkflowService(self.desk.store, self.desk.artifacts)
        for service, left in ((None, True), (None, True), (other, True)):
            self.desk.leave_out("b.mp4", left, service)
            self.assertEqual(self.shown(), {self.a})
        for service in (other, None):
            self.desk.leave_out("b.mp4", False, service)
            self.assertEqual(self.shown(), {self.a, self.b})

    def test_a_recording_of_another_report_is_refused(self):
        self.desk.recording("new.mp4")
        self.desk.store.get_or_create_source(kind="local_file", locator="new.mp4", content_sha256=self.desk.history.sha("new.mp4"))
        for source_id in (self.desk.source_id("new.mp4"), 999):
            with self.assertRaisesRegex(ValueError, "nothing was changed"):
                self.desk.service.leave_out(target_team=TEAM, meta_window_id=self.desk.window, source_id=source_id, left_out=True)

    def test_a_choice_made_during_a_run_is_kept(self):
        analyze = LocalWorkflowService._analyze_source

        def meanwhile(service, **options):
            self.desk.leave_out("b.mp4")
            return analyze(service, **options)

        with mock.patch.object(LocalWorkflowService, "_analyze_source", meanwhile):
            self.assertEqual(self.desk.run("b.mp4")["status"], "completed")
        self.assertEqual(self.shown(), {self.a})

    def test_a_choice_made_while_the_app_notes_a_new_place_of_the_file_is_kept(self):
        merge, others = store_module._merge_source, []

        def meanwhile(source, *args):
            # The saved values are read already, and are written back after this.
            others.append(threading.Thread(target=self.desk.leave_out, args=("b.mp4",)))
            others[-1].start()
            others[-1].join(0.5)
            merge(source, *args)

        with mock.patch.object(store_module, "_merge_source", meanwhile):
            self.desk.store.get_or_create_source(kind="local_file", locator="new place", content_sha256=self.desk.history.sha("b.mp4"))
        others[0].join()
        self.assertEqual(self.shown(), {self.a})

    def test_a_choice_while_another_program_is_saving_is_refused_in_plain_words(self):
        with sqlite3.connect(self.desk.store.database_path, isolation_level=None) as other:
            other.execute("BEGIN IMMEDIATE")
            with self.assertRaisesRegex(ValueError, "Another program is saving something right now, so your choice was not saved"):
                self.desk.leave_out("b.mp4")
            other.execute("ROLLBACK")
        other.close()
        self.assertEqual(self.shown(), {self.a, self.b})

    def test_a_moved_recording_keeps_the_choice_of_a_report_that_still_has_a_part_of_it(self):
        for keep in (True, False):
            with self.subTest(keep=keep), self.desk.store.session() as session:
                source_id = self.desk.source_id("b.mp4")
                left_out._write(session.get(Source, source_id), TEAM, "before", True)
                left_out.move_choice(session, source_id, TEAM, "before", "now", keep=keep)
                self.assertEqual([source_id in left_out.recordings_left_out(session, TEAM, event) for event in ("before", "now")], [keep, True])

    def test_two_programs_that_write_about_one_recording_at_once_lose_nothing(self):
        """The app notes each new place of a file where the choice is, so neither may write over the other."""

        sha256, source_id = self.desk.history.sha("b.mp4"), self.desk.source_id("b.mp4")
        path, window, root = str(self.desk.store.database_path), self.desk.window, str(self.desk.artifacts.root)
        context = multiprocessing.get_context("spawn")
        busy = context.Process(target=_note_places, args=(path, sha256, 60))
        busy.start()
        store = WayfinderStore(path)
        service = LocalWorkflowService(store, ArtifactStore(root))
        turns = 0
        while busy.is_alive() or turns < 20:
            turns += 1
            service.leave_out(target_team=TEAM, meta_window_id=window, source_id=source_id, left_out=bool(turns % 2))
            self.assertEqual(bool(_saved_choice(path, source_id)), bool(turns % 2), f"turn {turns}")
        busy.join()
        self.assertEqual(busy.exitcode, 0)
        with store.session() as session:
            places = {row["locator"] for row in session.get(Source, source_id).metadata_json["locators"]}
        self.assertLessEqual({f"place {number}" for number in range(60)}, places)
        store.close()


class MovedTests(unittest.TestCase):
    """The app itself moves a recording between reports, when it finds a match or a person calls it a scrim."""

    def test_the_choice_goes_along_with_the_recording(self):
        with setup(key=None) as built:
            with doors(built) as ask:
                batch = upload(ask, built, "Fnatic")
            unknown, source_id = batch["meta_window_id"], batch["sources"][0]["source_id"]
            self.assertEqual(unknown, NOT_KNOWN_WINDOW)
            built.key = KEY
            with doors(built) as ask:
                leave = lambda window, left: ask("POST", "/workflow/recordings/left-out", json={
                    "target_team": batch["target_team"], "meta_window_id": window, "source_id": source_id, "left_out": left})
                state = lambda window: [(row["left_out"], row["state"]) for row in ask(
                    "GET", f"/workflow/dossiers/{batch['target_team']}", params={"meta_window_id": window})["recordings"]]
                self.assertEqual(state(unknown), [(False, "in_report")])
                leave(unknown, True)
                found = upload(ask, built, "Fnatic")
                event = found["meta_window_id"]
                self.assertIn("nowhere", event)
                self.assertEqual((found["sources"][0]["left_out"], state(event)), (True, [(True, "left_out")]))
                report = report_of(ask, found)
                self.assertEqual((report["machine_read_rounds"]["rounds"], report["map_playbooks"]), ([], []))
                leave(event, False)
                self.assertEqual(len(report_of(ask, found)["machine_read_rounds"]["rounds"]), 2)
                # Taken back once, it is not left out again when a person calls the recording a scrim.
                scrim = upload(ask, built, "Fnatic", SCRIM_WINDOW)
                self.assertEqual(state(scrim["meta_window_id"]), [(False, "in_report")])
                leave(SCRIM_WINDOW, True)
                self.assertEqual(state(SCRIM_WINDOW), [(True, "left_out")])


def _note_places(path, sha256, times):
    store = WayfinderStore(path)
    for number in range(times):
        store.get_or_create_source(kind="local_file", locator=f"place {number}", content_sha256=sha256)
    store.close()


def _saved_choice(path, source_id):
    with sqlite3.connect(path) as database:
        saved, = database.execute("SELECT metadata_json FROM sources WHERE id = ?", (source_id,)).fetchone()
    return json.loads(saved).get("left_out_of")


if __name__ == "__main__":
    unittest.main()
