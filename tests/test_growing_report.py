"""One report per team and event that grows with every batch, and counts every map once."""
from __future__ import annotations

import itertools
import json
import unittest
from unittest import mock

from backend.workflow import LocalWorkflowService
from tests.report_desk import desk
from wayfinder.recorded_context import SCRIM_WINDOW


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
                self.assertEqual(sum("b.mp4" in text for text in report["unknowns"]), 1, report["unknowns"])
                path.write_bytes(content)
        self.assertEqual(self.desk.rounds(), whole)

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


class AppReadTests(DeskCase):
    def counted(self, part):
        return {(row["official_map"], row["side"]): (row["count"], row["out_of"]) for row in part["claims"] if row["kind"] == "rounds_won"}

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

    def test_the_newest_published_result_of_a_recording_wins_also_with_fewer_maps(self):
        self.desk.app_read("a.mp4", ("one", 1, "Ascent", ["us"] * 3), ("one", 2, "Bind", ["us"] * 3))
        self.desk.app_read("b.mp4", ("two", 1, "Ascent", ["them"] * 3))
        self.assertEqual(self.counted(self.desk.report()["machine_read_rounds"])[None, "attack"], (6, 9))
        self.desk.app_read("a.mp4", ("one", 1, "Ascent", ["us", "them", "them"]))
        report = self.desk.report()
        self.assertEqual(self.counted(report["machine_read_rounds"])["Ascent", "attack"], (1, 6))
        self.assertEqual(sorted(self.playbooks(report)), ["Ascent"])


if __name__ == "__main__":
    unittest.main()
