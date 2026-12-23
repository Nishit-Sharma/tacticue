"""Every notice has a kind, says whose score it gives, and says which map it means where two have one name."""
from __future__ import annotations

import copy
import pickle
import sqlite3
import tempfile
import unittest
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from unittest import mock

from sqlalchemy import select

from backend import machine_read, workflow
from tests.scoreboard_video import KILL_ROWS, app, recognize
from tests.test_machine_read_report import correct
from tests.test_official_workflow import second_recording, setup
from wayfinder.analysis.dossier import STRENGTHS_NOT_CHECKED
from wayfinder.domain import MapGame
from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.vision import NOT_LOOKED_AT, VisionExtractionResult
from wayfinder.notices import Notice, NoticeKind, line_of
from wayfinder.store import WayfinderStore

FIRST, SECOND = "Ascent in map.mp4 from 0:00:02 to 0:00:34", "Ascent in second.mp4 from 0:00:02 to 0:00:34"


def changed_analysis(change):
    """Open a report as if its recordings had been saved another way. change gets the analysis and the recording's place."""

    read = machine_read._published_analysis

    def published(session, publication):
        analysis = copy.deepcopy(read(session, publication))
        change(analysis, publication.id)
        return analysis

    return mock.patch.object(machine_read, "_published_analysis", published)


def without_kinds(analysis, _place):
    del analysis["notices"]


def plain(part):
    """The part as an older analysis gives it."""

    return {**part, "rounds": [{key: value for key, value in row.items() if key not in {"notices", "partly_read"}}
                               for row in part["rounds"]]}


class NoticeTests(unittest.TestCase):
    def test_every_kind_about_a_round_has_a_line_and_no_two_share_one(self):
        lines = {kind: line_of(kind.value) for kind in NoticeKind}
        self.assertEqual([kind for kind, line in lines.items() if line is None], [NoticeKind.MAP])
        self.assertEqual(len(set(lines.values())), len(NoticeKind))
        for code in (None, "", "a_newer_kind"):
            self.assertIsNone(line_of(code))
        self.assertEqual(line_of("view_interrupted"), "Scoreboard gone during the round, kills may be missing")
        self.assertEqual(line_of("view_interrupted", killfeed_read=False), "Scoreboard gone during the round")

    def test_a_notice_from_the_reader_cannot_leave_out_its_kind(self):
        notice = Notice(NoticeKind.ROW_UNREAD, "Ascent", "not read", 3)
        self.assertEqual(notice, "Ascent round 3: not read")
        self.assertEqual(notice.at("from 0:01:02 to 0:01:34"), "Ascent from 0:01:02 to 0:01:34 round 3: not read")
        for again in (copy.deepcopy(notice), pickle.loads(pickle.dumps(notice))):
            self.assertEqual((again, again.kind, again.round_number, again.body), (notice, notice.kind, 3, "not read"))
        # With its kind, only the empty provenance is refused.
        with self.assertRaisesRegex(ContractError, "provenance"):
            VisionExtractionResult((), (), (), {}, (notice,))
        with self.assertRaisesRegex(TypeError, "every notice needs its kind"):
            VisionExtractionResult((), (), (), {}, (notice, "Ascent round 3: a new notice"))

    def test_only_scores_get_the_corrected_name_of_the_other_team(self):
        teams = {"read_opponent": "KRÜ Visa", "opponent": "Paper Rex"}
        for text, shown in (("FNATIC 9, KRÜ Visa 13, at 0:01:00", "FNATIC 9, Paper Rex 13, at 0:01:00"),
                            ("KRÜ Visa player", "KRÜ Visa player"), ("Old KRÜ Visa Two 3", "Old KRÜ Visa Two 3")):
            self.assertEqual(machine_read._renamed(text, teams), shown)


class RoundNoticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        # The scoreboard is away around the start of round 1, during its play and around its end.
        cls.built.recognize = recognize(KILL_ROWS, hidden=((4, 7.5), (9.5, 11), (12.5, 16)))
        cls.built.analysis()

    def part(self):
        return self.built.dossier()["machine_read_rounds"]

    def test_the_notices_of_every_round_have_their_kind_and_none_is_lost(self):
        first, second = self.part()["rounds"]
        for row in (first, second):
            self.assertEqual([notice["text"] for notice in row["notices"]], row["unknowns"])
            self.assertEqual([notice["line"] for notice in row["notices"]], [line_of(notice["kind"]) for notice in row["notices"]])
            self.assertEqual(row["map_label"], "Ascent")
        self.assertLessEqual({"live_start_not_shown", "view_interrupted", "round_end_not_shown"},
                             {notice["kind"] for notice in first["notices"]})
        self.assertEqual([notice["kind"] for notice in second["notices"]], ["after_end_not_shown"])
        # Only the scoreboard leaving right after the round does not make it partly read.
        self.assertEqual((first["partly_read"], second["partly_read"]), (True, False))

    def test_an_analysis_from_before_the_kinds_keeps_its_report(self):
        part = self.part()
        with changed_analysis(without_kinds):
            self.assertEqual(self.part(), plain(part))

    def test_a_kind_the_app_does_not_know_keeps_its_full_text(self):
        def newer(analysis, _place):
            for saved in analysis["machine_read_rounds"]:
                for gap in saved["critical_ambiguities"]:
                    gap["code"] = "a_newer_kind"

        part = self.part()
        with changed_analysis(newer):
            changed = self.part()
        self.assertEqual(plain(changed), plain(part))
        for row in changed["rounds"]:
            self.assertIn({"kind": "a_newer_kind", "line": None, "text": row["unknowns"][0]}, row["notices"])
            self.assertTrue(row["partly_read"])

    def test_without_the_killfeed_no_line_says_that_only_some_kills_may_be_missing(self):
        def not_looked_at(analysis, _place):
            notice = Notice(NoticeKind.MAP, "Ascent", f"{NOT_LOOKED_AT} the players are not known.")
            game = analysis["machine_read_rounds"][0]["context"]["map_game_id"]
            analysis["unknowns"].append(str(notice))
            analysis["notices"][str(notice)] = {"map_game_id": game, "place": "", "kind": "whole_map", "round_number": None,
                                                "body": notice.body}

        with changed_analysis(not_looked_at):
            first = self.part()["rounds"][0]
        self.assertIn("Scoreboard gone during the round", [row["line"] for row in first["notices"]])
        self.assertNotIn("may be missing", str(first["notices"]))

    def test_strengths_of_a_team_without_finished_reviews_are_not_checked_yet(self):
        brief = self.built.dossier()["emergency_brief"]
        self.assertIn(STRENGTHS_NOT_CHECKED, brief["unknowns"])
        self.assertNotIn("no evidence-backed", str(brief))
        # A report saved before this one said it in the words of a finding.
        real = workflow.LocalWorkflowService._artifact_json

        def older(service, *args, **options):
            saved = real(service, *args, **options)
            found = saved.get("emergency_brief") if isinstance(saved, Mapping) else None
            if found and STRENGTHS_NOT_CHECKED in found.get("unknowns", ()):
                found["unknowns"] = ["no evidence-backed strengths", "no evidence-backed weaknesses",
                                     *(row for row in found["unknowns"] if row != STRENGTHS_NOT_CHECKED)]
            return saved

        with mock.patch.object(workflow.LocalWorkflowService, "_artifact_json", older):
            self.assertEqual(self.built.dossier()["emergency_brief"], brief)


class TwoMapsWithOneNameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = built = cls.enterClassContext(setup())
        cls.window = built.run()["meta_window_id"]
        with built.store.session() as session:
            cls.first, = session.scalars(select(MapGame.id))
        cls.one = cls.part()
        second, _digest = second_recording(built)
        assert built.run(second)["sources"][0]["status"] == "completed"

    @classmethod
    def part(cls):
        report = cls.built.service().dossier(target_team="Fnatic", meta_window_id=cls.window)
        return report["machine_read_rounds"]

    def test_every_notice_and_heading_says_which_map_it_means(self):
        self.assertEqual({row["map_label"] for row in self.one["rounds"]}, {"Ascent"})
        self.assertTrue(all(text.startswith("Ascent: ") for text in self.one["unknowns"]), self.one["unknowns"])
        part = self.part()
        self.assertEqual({row["map_label"] for row in part["rounds"]}, {FIRST, SECOND})
        self.assertEqual({row["official_map"] for row in part["rounds"]}, {"Ascent"})
        # The same notices as for one recording, once for each.
        self.assertEqual(sorted(part["unknowns"]), sorted(
            f"{label}{text.removeprefix('Ascent')}" for text in self.one["unknowns"] for label in (FIRST, SECOND)))
        with changed_analysis(without_kinds):
            self.assertEqual(self.part(), plain(part))

    def test_a_reviewed_map_is_named_with_its_place(self):
        real = workflow.machine_read_report
        with mock.patch.object(workflow, "machine_read_report", lambda *args, **options: real(
                *args, **{**options, "reviewed_game_ids": {self.first}})):
            part = self.part()
        self.assertEqual(part["rounds"], [])
        for label, name in ((FIRST, "map.mp4"), (SECOND, "second.mp4")):
            self.assertIn(f"{label}: the app also read this map from {name}. Those rounds are not shown, "
                          "because a person has reviewed this map.", part["unknowns"])

    def test_a_map_that_was_left_out_names_its_recording_only_where_there_are_several(self):
        place = "from 0:01:00 to 0:02:00"
        text = f"The scoreboard was read {place}, but the app does not know the teams, so nothing was saved from that part."
        seen = []

        def left_out(analysis, publication):
            seen.append(publication)
            if publication == min(seen):
                analysis["unknowns"].append(text)
                analysis["notices"][text] = {"place": place}

        with changed_analysis(left_out):
            named = self.part()["unknowns"]
        self.assertEqual([row for row in named if "does not know the teams" in row],
                         [text.replace(place, f"in map.mp4 {place}")])

    def test_the_notices_about_a_corrected_map_name_it_with_its_place(self):
        with tempfile.TemporaryDirectory() as directory:
            # A copy, so that the other tests see no correction.
            path = Path(directory) / "wayfinder.sqlite3"
            with (closing(sqlite3.connect(self.built.root / "wayfinder.sqlite3")) as source,
                  closing(sqlite3.connect(path)) as target):
                source.backup(target)
            store = WayfinderStore(path)
            self.addCleanup(store.close)
            with mock.patch.object(self.built, "store", store):
                given = correct(self.built, "identity", self.first, self.first, {"opponent": "KRÜ Visa"})["id"]
                texts = self.part()["unknowns"]
                self.assertIn(f"{FIRST}: the comparison with the official record is not shown, because a person corrected this map.",
                              texts)
                for label, name in ((FIRST, "KRÜ Visa"), (SECOND, "Movistar KOI")):
                    self.assertTrue(any(text.startswith(f"{label}: The last score read is FNATIC 1, {name} 1, at ")
                                        for text in texts), texts)
                correct(self.built, "identity", self.first, self.first, {"opponent": "FNC"}, supersedes_id=given)
                self.assertIn(f"{FIRST}: the rounds the app read are not shown, because a person changed which teams play on "
                              "this map.", self.part()["unknowns"])


if __name__ == "__main__":
    unittest.main()
