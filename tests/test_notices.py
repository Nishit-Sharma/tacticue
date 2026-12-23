"""Every notice has a kind, says whose score it gives, and says which map it means where two have one name."""
from __future__ import annotations

import copy
import hashlib
import json
import pickle
import re
import sqlite3
import tempfile
import unittest
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from unittest import mock

from sqlalchemy import select

from backend import machine_read, report, workflow
from tests.scoreboard_video import KILL_ROWS, app, maps_board, recognize, write_video
from tests.test_killfeed_returns import row_notices, scene
from tests.test_machine_read_report import OTHER_SERIES, SERIES, add_reviewed_recording, correct, games
from tests.test_official_workflow import second_recording, setup
from tests.test_scoreboard_rounds import hide, play, read
from wayfinder.analysis.dossier import STRENGTHS_NOT_CHECKED
from wayfinder.domain import MapGame, Source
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
    analysis.pop("notices", None)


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

    def test_a_line_speaks_of_kills_exactly_where_its_notice_does(self):
        spoke = set()
        for start in range(0, 36, 3):
            for length in (3, 8, 14, 26):
                _rounds, gaps = read(hide(play(0, [0, 1]), start, start + length))
                for found in gaps.values():
                    for code, text in found.items():
                        with self.subTest(hidden=(start, start + length), notice=text):
                            line = line_of(code, text)
                            says = bool(re.search(r"may be missing|were not (?:counted|read)", text))
                            self.assertEqual("kill" in line, says, line)
                            self.assertNotIn("kill", line_of(code, text, killfeed_read=False).replace("its kills were not read", ""))
                            spoke.add((code, says))
        for code in ("live_start_not_shown", "round_end_not_shown"):
            self.assertLessEqual({(code, True), (code, False)}, spoke)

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
            self.assertEqual([notice["line"] for notice in row["notices"]], [
                line_of(notice["kind"], notice["text"]) for notice in row["notices"]])
            self.assertEqual(row["map_label"], "Ascent")
        self.assertLessEqual({"live_start_not_shown", "view_interrupted", "round_end_not_shown"},
                             {notice["kind"] for notice in first["notices"]})
        self.assertEqual([notice["kind"] for notice in second["notices"]], ["after_end_not_shown"])
        # Only the scoreboard leaving right after the round does not make it partly read.
        self.assertEqual((first["partly_read"], second["partly_read"]), (True, False))

    def test_every_kind_but_the_scoreboard_leaving_after_the_round_makes_it_partly_read(self):
        for kind in NoticeKind:
            def only_this(analysis, _place):
                analysis["unknowns"], analysis["notices"] = [], {}
                for saved in analysis["machine_read_rounds"]:
                    saved["critical_ambiguities"] = [{**saved["critical_ambiguities"][0], "code": kind.value}]

            with self.subTest(kind=kind), changed_analysis(only_this):
                for row in self.part()["rounds"]:
                    self.assertEqual([notice["kind"] for notice in row["notices"]], [kind.value])
                    self.assertEqual(row["partly_read"], kind is not NoticeKind.AFTER_END)

    def test_a_score_without_its_teams_has_its_kind(self):
        def without_winners(analysis, _place):
            for saved in analysis["machine_read_rounds"]:
                saved.update(winner=None, score_before=[0, 1], score_after=[0, 2])

        with changed_analysis(without_winners):
            shown = self.part()["rounds"]
        for row in shown:
            notice, = [notice for notice in row["notices"] if "not which team has which number" in notice["text"]]
            self.assertEqual((notice["kind"], notice["line"]), (
                "score_without_teams", "The score was read, but not which team has which number"))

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
        # The counts stay too. Only the reason for a round that is left out cannot say more than that something was not read.
        for report in (changed, part):
            for claim in report["claims"]:
                claim["left_out"] = [(row["round_number"], bool(row.pop("reason"))) for row in claim["left_out"]]
            self.assertTrue(report["findings"]["others"])
            for finding in (*report["findings"]["highlights"], *report["findings"]["others"]):
                finding["left_out"] = sorted((place, bool(row["reason"])) for row in finding["left_out"] for place in row["rounds"])
            report["findings"]["unanswered"] = sorted(
                (kind, sorted(place for row in item["left_out"] for place in row["rounds"]))
                for item in report["findings"]["unanswered"] for kind in item["kinds"])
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

    def assert_reaches_its_round(self, found, code, line):
        found.starts()
        notice, = row_notices(found)

        def read_too(analysis, _place):
            game = analysis["machine_read_rounds"][0]["context"]["map_game_id"]
            analysis["unknowns"] = [str(notice)]
            analysis["notices"] = {str(notice): {"map_game_id": game, "place": "", "kind": notice.kind.value,
                                                 "round_number": notice.round_number, "body": notice.body}}
            for saved in analysis["machine_read_rounds"]:
                saved["critical_ambiguities"] = []

        def before_kinds(analysis, place):
            read_too(analysis, place)
            without_kinds(analysis, place)

        with changed_analysis(read_too):
            first, second = self.part()["rounds"]
        self.assertEqual(first["notices"], [{"kind": code, "line": line, "text": notice.body}])
        self.assertEqual((first["partly_read"], second["partly_read"]), (True, False))
        # An analysis saved before the kinds has only the text.
        with changed_analysis(before_kinds):
            first, _second = self.part()["rounds"]
        self.assertEqual(first["unknowns"], [notice.body])
        self.assertNotIn("notices", first)

    def test_a_killed_player_who_may_have_come_back_is_named_in_the_round(self):
        self.assert_reaches_its_round(
            scene(("Alpha", "Delta", 40_000, 45_000, 0, "ring")), "killed_player_may_have_come_back",
            "A killed player may have come back, one kill may be too many")

    def test_two_teammates_in_a_row_are_named_in_the_round(self):
        self.assert_reaches_its_round(
            scene(("Charlie", "Delta", 40_000, 45_000, 0)), "killfeed_teammates_in_row",
            "A kill line shows two teammates, a kill may be missing")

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
        real = report.machine_read_report
        with mock.patch.object(report, "machine_read_report", lambda *args, **options: real(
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
                # Both recordings show one official map, so its opponent is corrected in both.
                for label in (FIRST, SECOND):
                    self.assertTrue(any(text.startswith(f"{label}: The last score read is FNATIC 1, KRÜ Visa 1, at ")
                                        for text in texts), texts)
                correct(self.built, "identity", self.first, self.first, {"opponent": "FNC"}, supersedes_id=given)
                self.assertIn(f"{FIRST}: the rounds the app read are not shown, because a person changed which teams play on "
                              "this map.", self.part()["unknowns"])


NO_PLAYERS = "no kills were read, because the ten players of this map are not known."


class ReviewedMapWithTheSameNameTests(unittest.TestCase):
    """One recording of Ascent that the app read, and one whose rounds a person reviewed."""

    LABEL, NOTE = "Ascent in reviewed.mp4 from 0:00:02 to 0:00:07", "Ascent: watch their B execute"

    @classmethod
    def setUpClass(cls):
        cls.built = built = cls.enterClassContext(app())
        built.analysis()
        cls.alone = built.dossier()
        add_reviewed_recording(built, unknowns=(cls.NOTE,))

    def assert_told_apart(self, report):
        part = report["machine_read_rounds"]
        self.assertEqual({row["map_label"] for row in part["rounds"]}, {FIRST})
        self.assertEqual(part["unknowns"], [f"{FIRST}{text.removeprefix('Ascent')}"
                                            for text in self.alone["machine_read_rounds"]["unknowns"]])
        self.assertEqual({row["map_label"] for row in report["round_explorer"]["rounds"]}, {self.LABEL})
        # The words of a person stay as they are.
        self.assertEqual([text for text in report["unknowns"] if text.startswith("Ascent")],
                         [self.NOTE, f"{self.LABEL}: {NO_PLAYERS}"])

    def test_every_notice_and_heading_says_which_of_the_two_it_means(self):
        self.assertEqual({row["map_label"] for row in self.alone["machine_read_rounds"]["rounds"]}, {"Ascent"})
        self.assert_told_apart(self.built.dossier())

    def test_a_reviewed_recording_saved_before_its_notices_had_a_map_is_named_too(self):
        def reviewed_without_kinds(analysis, place):
            if "machine_read_rounds" not in analysis:
                without_kinds(analysis, place)

        with changed_analysis(reviewed_without_kinds):
            self.assert_told_apart(self.built.dossier())

    def test_a_person_changing_the_name_of_the_reviewed_map_does_not_give_its_notice_to_the_other(self):
        with app() as built:
            built.analysis()
            add_reviewed_recording(built)
            game_id = games(built)[OTHER_SERIES]
            correct(built, "map_revision", game_id, game_id, {"official_map": "Bind"})
            report = built.dossier()
            self.assertEqual({row["map_label"] for row in report["machine_read_rounds"]["rounds"]}, {"Ascent"})
            self.assertIn(f"Bind: {NO_PLAYERS}", report["unknowns"])
            self.assertNotIn(f"Ascent: {NO_PLAYERS}", report["unknowns"])

    def test_one_map_that_both_read_keeps_its_short_name_and_the_notice_of_the_reviewed_recording(self):
        with app() as built, mock.patch("backend.workflow.roster", return_value=((), None)), mock.patch(
                "wayfinder.extraction.vision.roster", return_value=((), None)):
            built.analysis()
            add_reviewed_recording(built, series=SERIES, opponent="koi")
            report = built.dossier()
            self.assertEqual([text.split(":")[0] for text in report["machine_read_rounds"]["unknowns"]], ["Ascent"])
            self.assertEqual(len([text for text in report["unknowns"] if text.startswith("Ascent: no kills were read")]), 1)


class RecordingWithoutMatchTests(unittest.TestCase):
    """One recording with its match, and two others of two maps each that no official match fits."""

    @classmethod
    def setUpClass(cls):
        cls.built = built = cls.enterClassContext(setup())
        cls.enterClassContext(mock.patch("wayfinder.scoreboard_maps.MAP_SECONDS", 15))
        built.window = built.run()["meta_window_id"]
        built.recognize = recognize(KILL_ROWS, board=maps_board((0, 0), (0, 0)))
        layouts = json.loads(built.layouts.read_text())
        cls.said = {}
        for number, name in enumerate(("one.mp4", "two.mp4")):
            path = built.root / name
            write_video(path, maps=2)
            path.write_bytes(path.read_bytes() + b"\0\0\0\x10free" + bytes([number] * 8))
            layouts["layouts"][0]["source_sha256"].append(hashlib.sha256(path.read_bytes()).hexdigest())
            built.layouts.write_text(json.dumps(layouts))
            source, = built.run(path)["sources"]
            assert source["status"] == "completed", source["error"]
            cls.said[name] = [text for text in source["result"]["analysis"]["unknowns"] if "compare this recording" in text]

    def named(self):
        part = self.built.dossier()["machine_read_rounds"]
        # The rounds without a match are in the report too. What is said about their maps names the recording in the label.
        self.assertEqual({row["map_label"] for row in part["rounds"] if not row["map_label"].startswith("unknown map ")}, {"Ascent"})
        return [text for text in part["unknowns"]
                if not text.startswith(("Ascent: ", "unknown map ")) and "show the same two teams" not in text]

    def test_every_notice_names_its_recording(self):
        self.assertEqual(self.said["one.mp4"], self.said["two.mp4"])
        self.assertEqual(len(self.said["one.mp4"]), 1)
        expected = [f"{name}: {text}" for name, texts in self.said.items() for text in texts]
        self.assertEqual(self.named(), expected)
        with changed_analysis(without_kinds):
            self.assertEqual(self.named(), expected)

    def test_a_left_out_map_of_an_older_analysis_names_its_recording(self):
        text = "The scoreboard was read from 0:01:00 to 0:02:00, but the app does not know which match is shown there."

        def older(analysis, place):
            without_kinds(analysis, place)
            analysis["unknowns"] = [text]

        with changed_analysis(older):
            self.assertEqual(self.named(), [f"{name}: {text}" for name in ("map.mp4", "one.mp4", "two.mp4")])

    def test_two_recordings_with_the_same_file_name_stay_two(self):
        for paths, names in (
            (("/videos/day 1/final.mp4", "/videos/day 2/final.mp4"), ("day 1/final.mp4", "day 2/final.mp4")),
            # The second file took the place of the first one.
            (("/videos/final.mp4",) * 2, ("final.mp4 (file 1 of 2 with this name)", "final.mp4 (file 2 of 2 with this name)")),
        ):
            with self.subTest(paths=paths), self.built.store.session() as session:
                sources = [source for source in session.scalars(select(Source).order_by(Source.id))
                           if not source.locator.endswith("map.mp4")]
                before = [source.locator for source in sources]
                for source, path in zip(sources, paths, strict=True):
                    source.locator = path
            try:
                self.assertEqual(self.named(), [f"{name}: {text}" for name in names for text in self.said["one.mp4"]])
            finally:
                with self.built.store.session() as session:
                    for source, path in zip(sources, before):
                        session.get(Source, source.id).locator = path


if __name__ == "__main__":
    unittest.main()
