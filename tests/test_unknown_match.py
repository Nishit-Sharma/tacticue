"""Recordings whose official match nobody knows: without a GRID key, or a scrim. Their rounds are saved and shown.

The teams, matches and recordings are invented.
"""
from __future__ import annotations

import importlib
import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from unittest import mock

from fastapi.testclient import TestClient
from sqlalchemy import select, update

from backend import later_match, match_search
from backend.later_match import KEPT_WITHOUT_MATCH
from backend.workflow import LocalWorkflowService
from tests.killfeed_video import players
from tests.official_matches import KEY
from tests.scoreboard_video import KILL_ROWS, app, board_at, recognize
from tests.test_machine_read_report import correct, games
from tests.test_official_several_maps import STARTS, add, matched, recording
from tests.test_official_workflow import second_recording, setup
from wayfinder.domain import GroundTruthCorrection, MapGame, SourcePublication, StageRun
from wayfinder.extraction.killfeed import OCRBox
from wayfinder.store import WayfinderStore
from wayfinder.extraction.hud import HUDSignal
from wayfinder.indexer import MetadataCatalog
from wayfinder.recorded_context import NOT_KNOWN_WINDOW, SCRIM_WINDOW as WINDOW
from wayfinder.unknown_match import NOT_KNOWN, fits, is_unknown, unknown_maps

LEFT, RIGHT = "unknown team on the left", "unknown team on the right"


def tagged(left, right, read=None):
    """The scoreboard with these two team tags. None is a tag that cannot be read."""

    read = read or recognize(KILL_ROWS)
    tags = {"MKOI": left, "FNC": right}
    return lambda *args: tuple(
        OCRBox(tags.get(box.text, box.text), box.confidence, box.x, box.y, box.width, box.height)
        for box in read(*args) if tags.get(box.text, box.text) is not None)


@contextmanager
def doors(built):
    """The addresses that the pages of the app ask, over the store of this test."""

    with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, {
            "WAYFINDER_DB_PATH": f"{root}/db.sqlite3", "WAYFINDER_ARTIFACTS_PATH": f"{root}/artifacts"}):
        main = importlib.import_module("backend.main")
    with mock.patch.object(main, "workflow", built.service()):
        client = TestClient(main.app, base_url="http://localhost")

        def ask(method, path, **options):
            answer = client.request(method, path, **options)
            assert answer.is_success, answer.text
            return answer.json()

        yield ask


def upload(ask, built, team, window="", *sources):
    batch = ask("POST", "/workflow/batches", json={
        "sources": [str(source) for source in sources or (built.source,)], "target_team": team, "meta_window_id": window})
    return ask("GET", f"/workflow/batches/{batch['id']}")


def answer(ask, batch, names, team):
    again = ask("POST", f"/workflow/batches/{batch['id']}/scouted-team", json={"source": 0, "names": names, "team": team})
    return ask("GET", f"/workflow/batches/{again['id']}")


def rounds_of(right, left):
    return [("unknown map 1", 1, right, left, "defense", right, (1, 0)), ("unknown map 1", 2, right, left, "defense", left, (1, 1))]


def report_of(ask, batch):
    return ask("GET", f"/workflow/dossiers/{batch['target_team']}", params={"meta_window_id": batch["meta_window_id"]})


def results(part):
    """Every round as a coach reads it: map, number, side, winner by name and score."""

    return [(row["map_label"], row["round_number"], row["target_team"], row["opponent"], row["side"],
             row["winner"] and row[row["winner"]], tuple((row["score_after"] or {}).values())) for row in part["rounds"]]


class UnknownMatchGuard(unittest.TestCase):
    def test_GUARD_a_recording_without_a_key_or_a_match_ends_with_its_rounds_in_the_report(self):
        """Guards the whole promise: upload, batch and report, with the right winners, sides and scores under the two tags."""

        with setup(listed=False, key=None) as built, doors(built) as ask:
            built.recognize = tagged("RVN", "WLV")
            offered = {row["id"]: row["name"] for row in ask("GET", "/workflow/meta-windows")["items"]}
            self.assertEqual(offered[WINDOW], "No official match (scrim)")
            for window, name in (("", "Match not known yet"), (WINDOW, "No official match (scrim)")):
                with self.subTest(window=window):
                    batch = upload(ask, built, "WLV", window)
                    source, = batch["sources"]
                    self.assertEqual((batch["status"], batch["error"], source["error"], source["team_questions"]),
                                     ("completed", None, None, None))
                    self.assertEqual((batch["meta_window_id"], batch["meta_window_name"]), (window or NOT_KNOWN_WINDOW, name))
                    report = report_of(ask, batch)
                    part = report["machine_read_rounds"]
                    self.assertEqual(results(part), rounds_of("WLV", "RVN"))
                    self.assertEqual(part["unknown_match"]["text"], NOT_KNOWN)
                    # Nothing is counted as official, and nothing was compared with a record.
                    self.assertEqual((part["claims"], part.get("official_record")), ([], None))
                    self.assertEqual([text for text in part["unknowns"] if "no kills were read" in text], [
                        "unknown map 1: no kills were read, because that needs the names of the players, which the app cannot "
                        "read yet."])
                    self.assertFalse([name for name in ("FNATIC", "KOI", "Ascent", "matches no team")
                                      if name in json.dumps([part, report["unknowns"]])])
                    self.assertEqual(len(games(built)), 1)


class TeamQuestionTests(unittest.TestCase):
    def test_a_name_that_does_not_settle_the_team_leads_to_one_question(self):
        for typed, tags, names in (
                ("Somebody", ("RVN", "WLV"), ["RVN", "WLV"]), ("WLV", (None, None), [LEFT, RIGHT]),
                ("Fnatic", ("FNATIC", "FNC"), ["FNATIC on the left", "FNC on the right"]),
                ("Red Fox", (None, "WLV"), ["unknown team", "WLV"])):
            with self.subTest(typed=typed, tags=tags), app() as built, doors(built) as ask:
                built.match_known, built.recognize = False, tagged(*tags)
                batch = upload(ask, built, typed, WINDOW)
                self.assertEqual((batch["status"], batch["sources"][0]["team_questions"]),
                                 ("completed", [{"names": names, "chosen": None}]))
                part = report_of(ask, batch)["machine_read_rounds"]
                self.assertEqual(part["rounds"], [])
                self.assertEqual(sum("is the team you want to scout" in text for text in part["unknowns"]), 1)
                left, right = names
                for again in (answer(ask, batch, names, right), upload(ask, built, typed, WINDOW)):
                    self.assertEqual(again["sources"][0]["team_questions"], [{"names": names, "chosen": right}])
                    self.assertEqual(results(report_of(ask, again)["machine_read_rounds"]), rounds_of(right, left))

    def test_a_wrong_answer_can_be_changed_and_takes_the_corrections_along(self):
        with app() as built, doors(built) as ask:
            built.match_known, built.recognize = False, tagged("RVN", "WLV")
            first = answer(ask, upload(ask, built, "Wolves", WINDOW), ["RVN", "WLV"], "RVN")
            row = report_of(ask, first)["machine_read_rounds"]["rounds"][1]
            self.assertEqual((row[row["winner"]], row["side"]), ("RVN", "attack"))
            # A person says that WLV won round 2, and that is still so when WLV is the scouted team.
            ask("POST", "/workflow/readings/corrections", json={
                "map_game_id": int(row["map_game_id"]), "key": row["key"], "change": {"winner": "opponent", "side": "attack"},
                "author": "Dana", "reason": "Seen.", "saw": row["state"]})
            for team, other, side in (("WLV", "RVN", "defense"), ("RVN", "WLV", "attack")):
                again = answer(ask, first, ["RVN", "WLV"], team)
                self.assertEqual(again["sources"][0]["error"], None)
                part = report_of(ask, again)["machine_read_rounds"]
                self.assertEqual([(row["target_team"], row["side"], row[row["winner"]]) for row in part["rounds"]],
                                 [(team, side, "WLV"), (team, side, "WLV")])
                self.assertEqual(len(games(built)), 1)
                self.assertNotIn("corrections_to_check", part)
            # The answer was for this typed name only.
            self.assertEqual(upload(ask, built, "Somebody", WINDOW)["sources"][0]["team_questions"][0]["chosen"], None)

    def test_a_changed_answer_that_is_not_published_yet_shows_the_rounds_of_the_old_one(self):
        with app() as built, doors(built) as ask:
            built.match_known, built.recognize = False, tagged("RVN", "WLV")
            first = answer(ask, upload(ask, built, "Wolves", WINDOW), ["RVN", "WLV"], "RVN")
            before = results(report_of(ask, first)["machine_read_rounds"])
            again = built.service().choose_team(first["id"], 0, ["RVN", "WLV"], "WLV")
            with mock.patch.object(WayfinderStore, "set_source_publication", side_effect=RuntimeError("the disk is full")):
                built.service().run_batch(again["id"])
            self.assertEqual(results(report_of(ask, first)["machine_read_rounds"]), before)
            upload(ask, built, "Wolves", WINDOW)
            self.assertEqual(results(report_of(ask, first)["machine_read_rounds"]), rounds_of("WLV", "RVN"))

    def test_corrections_and_answers_while_the_changed_team_is_not_published_yet(self):
        with app() as built, doors(built) as ask:
            built.match_known, built.recognize = False, tagged("RVN", "WLV")
            batch = answer(ask, upload(ask, built, "Wolves", WINDOW), ["RVN", "WLV"], "RVN")
            stop = lambda: mock.patch.object(WayfinderStore, "set_source_publication", side_effect=RuntimeError("the disk is full"))

            def unpublished(team):
                again = built.service().choose_team(batch["id"], 0, ["RVN", "WLV"], team)
                with stop():
                    built.service().run_batch(again["id"])
                return report_of(ask, batch)["machine_read_rounds"]["rounds"]

            row = unpublished("WLV")[0]
            self.assertEqual((row["target_team"], row[row["winner"]]), ("RVN", "WLV"))
            # In this state a person says that RVN won round 1. The map itself cannot be corrected now.
            built.service().correct_reading(map_game_id=int(row["map_game_id"]), key=row["key"], change={"winner": "target_team"},
                                            author="Dana", reason="Seen.")
            with self.assertRaisesRegex(ValueError, "being analyzed again"):
                correct(built, "map_revision", int(row["map_game_id"]), int(row["map_game_id"]), {"official_map": "Haven"})
            for team in ("RVN", "WLV", "RVN", "WLV"):  # Changed again and again, and nothing of it was published.
                shown = unpublished(team)
                self.assertEqual([(row["target_team"], row[row["winner"]]) for row in shown], [("RVN", "RVN")] * 2, team)
            part = report_of(ask, upload(ask, built, "Wolves", WINDOW))["machine_read_rounds"]
            self.assertEqual([(row["target_team"], row[row["winner"]], row["side"]) for row in part["rounds"]],
                             [("WLV", "RVN", "defense")] * 2)

    def test_after_a_corrected_map_name_the_other_team_gets_a_report_under_its_own_name(self):
        with app() as built, doors(built) as ask:
            built.match_known, built.recognize = False, tagged("RVN", "WLV")
            batch = answer(ask, upload(ask, built, "Wolves", WINDOW), ["RVN", "WLV"], "RVN")
            game_id, = games(built).values()
            correct(built, "map_revision", game_id, game_id, {"official_map": "Haven"})
            with self.assertRaisesRegex(ValueError, "start a new batch with WLV as the team"):
                built.service().choose_team(batch["id"], 0, ["RVN", "WLV"], "WLV")
            self.assertIsNone(upload(ask, built, "Wolves", WINDOW)["sources"][0]["error"])
            part = report_of(ask, upload(ask, built, "WLV", WINDOW))["machine_read_rounds"]
            self.assertEqual({row["target_team"] for row in part["rounds"]}, {"WLV"})

    def test_a_name_fits_only_when_it_is_the_same_or_recorded_for_that_team(self):
        catalog = MetadataCatalog({"fnatic": ("fnatic",), "fnc": ("fnatic", "other"), "": ("",)}, ())
        for typed, tag, same in (("Fnatic", "FNC", True), ("fnc", "FNC", True), ("Wolves", "WLV", False), ("Wolves", "WOLVE", False),
                                 ("红队", "蓝队", False), ("红队", "红队", True)):
            with self.subTest(typed=typed, tag=tag):
                self.assertEqual(fits(typed, tag, catalog), same)


class ShownTeamsTests(unittest.TestCase):
    """What the readings of several maps say about their teams. Each map is given by the names read in its first and second round."""

    CATALOG = MetadataCatalog({"wlv": ("wlv",)}, ())

    def maps(self, *shown, answers=None):
        readings = []
        for place, names in enumerate(shown):
            for second in range(0, 36):
                state = board_at(second)
                if state is None:
                    continue
                number, (left, right), clock = state
                pair = names[second % len(names)] if isinstance(names, list) else names[number - 1]
                readings.append(HUDSignal((place * 60 + second) * 1_000, overlay_present=True, round_number=number, left_score=left,
                                          right_score=right, timer_seconds=clock, left_team_name=pair[0], right_team_name=pair[1]))
        with mock.patch("wayfinder.scoreboard_maps.MAP_SECONDS", 15):
            return unknown_maps(readings, self.CATALOG, source_sha256="0" * 64, end_ms=len(shown) * 60_000, target_team="WLV",
                                answers=answers or {})

    def test_a_map_with_only_one_of_the_two_names_is_asked_about(self):
        right, misread, other = (("RVN", "WLV"),) * 2, (("RVN", "WIV"),) * 2, (("ABC", "XYZ"),) * 2
        found = self.maps(right, misread, other)
        self.assertEqual([row.names for row in found.maps], [("RVN", "WLV")])
        self.assertEqual(list(found.questions), [{"names": ["RVN", "WIV"], "chosen": None}])
        self.assertEqual(sum("it shows ABC and XYZ, not WLV" in text for text in found.left_out), 1)
        found = self.maps(right, misread, answers={frozenset(("RVN", "WIV")): "WIV"})
        self.assertEqual([row.name_of("wlv") for row in found.maps], ["WLV", "WIV"])

    def test_one_readable_name_on_both_sides_gives_no_rounds_and_a_reason(self):
        found = self.maps(((None, "WLV"), ("WLV", None)))
        self.assertEqual((found.maps, found.questions), ((), ()))
        self.assertIn("The teams may have changed places", *found.left_out)
        # On one side only, the other team is just unknown.
        self.assertEqual([row.names for row in self.maps(((None, "WLV"),) * 2).maps], [("unknown team", "WLV")])

    def test_a_name_without_a_majority_is_not_taken(self):
        found = self.maps([("RVN", "WLV"), ("RVN", "WIV"), ("RVN", "VLV")])
        self.assertEqual([row["names"] for row in found.questions], [["RVN", "unknown team"]])


class SeveralRecordingsTests(unittest.TestCase):
    def test_two_recordings_of_one_scrim_are_in_one_report_and_told_apart(self):
        with app() as built, doors(built) as ask:
            built.match_known, built.recognize = False, tagged("RVN", "WLV")
            second, _digest = second_recording(built)
            batch = upload(ask, built, "WLV", WINDOW, built.source, second)
            self.assertEqual([row["error"] for row in batch["sources"]], [None, None])
            part = report_of(ask, batch)["machine_read_rounds"]
            self.assertEqual([row["recording"] for row in part["rounds"]], ["map.mp4"] * 2 + ["second.mp4"] * 2)
            self.assertEqual(len({row["map_label"] for row in part["rounds"]}), 2)
            # They are never one map, also when a person gives both the same name.
            for replacement in (None, {"official_map": "Ascent"}):
                for game_id in {int(row["map_game_id"]) for row in part["rounds"]} if replacement else ():
                    correct(built, "map_revision", game_id, game_id, replacement)
                shown = report_of(ask, batch)
                claims = shown["machine_read_rounds"]["unknown_match"]["claims"]
                self.assertEqual(len({claim["official_map"] for claim in claims} - {None}), 2)
                self.assertEqual(shown["map_playbooks"], [])
            self.assertTrue(any(text.startswith("map.mp4 and second.mp4 show the same two teams") for text in part["unknowns"]))

    def test_a_map_without_a_match_beside_a_known_one_is_a_group_of_its_own(self):
        with recording(*STARTS[:2], listed=((STARTS[0],),)) as built, doors(built) as ask:
            batch = upload(ask, built, "Fnatic")
            self.assertEqual(matched(batch), [(built.series[0], 1), None])
            part = report_of(ask, batch)["machine_read_rounds"]
            known, unknown = part["rounds"][:2], part["rounds"][2:]
            self.assertEqual({(row["official_map"], row["target_team"], row["opponent"]) for row in known},
                             {("Ascent", "FNATIC", "Movistar KOI")})
            self.assertEqual({(row["official_map"], row["target_team"], row["opponent"]) for row in unknown},
                             {("unknown map 2", "FNC", "MKOI")})
            self.assertEqual(part["unknown_match"]["map_game_ids"], [unknown[0]["map_game_id"]])
            maps = lambda claims: {row["map_game_id"] for claim in claims for name in ("rounds", "against", "left_out")
                                   for row in claim[name]}
            self.assertEqual(maps(part["claims"]), {known[0]["map_game_id"]})
            self.assertEqual(maps(part["unknown_match"]["claims"]), {unknown[0]["map_game_id"]})
            self.assertEqual([row["official_map"] for row in part["official_record"]], ["Ascent"])
            # Its match is listed later. A person has corrected the map in the meantime, to the name of the official one.
            game_id = int(unknown[0]["map_game_id"])
            first = correct(built, "map_revision", game_id, game_id, {"official_map": "Ascent"})["id"]
            books = report_of(ask, batch)["map_playbooks"]
            self.assertEqual([(row["official_map"], row["map_games"]) for row in books], [("Ascent", [known[0]["map_game_id"]])])
            correct(built, "map_revision", game_id, game_id, {"official_map": "Haven"}, supersedes_id=first)
            other = add(built, STARTS[1])
            (built.root / "official" / "answers").rename(built.root / "official" / "old answers")
            batch = upload(ask, built, "Fnatic")
            self.assertEqual((batch["sources"][0]["error"], matched(batch)), (None, [(built.series[0], 1), (other, 1)]))
            part = report_of(ask, batch)["machine_read_rounds"]
            self.assertNotIn("unknown_match", part)
            self.assertEqual([(row["official_map"], row["round_number"], row["opponent"]) for row in part["rounds"]], [
                (name, number, "Movistar KOI") for name in ("Ascent", "Haven") for number in (1, 2)])


class MatchFoundLaterTests(unittest.TestCase):
    def test_a_match_found_later_wins_without_new_readings_and_keeps_what_a_person_corrected(self):
        for replacement in (None, {"official_map": "Haven"}, {"opponent": "Second Squad"}):
            with self.subTest(corrected=replacement), setup(key=None) as built, doors(built) as ask:
                before = upload(ask, built, "Fnatic")
                self.assertEqual(before["meta_window_id"], NOT_KNOWN_WINDOW)
                (series, game_id), = games(built).items()
                self.assertTrue(is_unknown(series))
                if replacement:
                    correct(built, "map_revision" if "official_map" in replacement else "identity", game_id, game_id, replacement)
                built.key = KEY
                with doors(built) as ask, mock.patch(
                        "backend.workflow.read_scoreboard", side_effect=AssertionError("the scoreboard was read again")):
                    batches = [upload(ask, built, "Fnatic") for _time in range(2)]
                    for batch in batches:
                        self.assertEqual((batch["status"], batch["sources"][0]["error"]), ("completed", None))
                        self.assertIn("nowhere", batch["meta_window_id"])
                        part = report_of(ask, batch)["machine_read_rounds"]
                        self.assertNotIn("unknown_match", part)
                        name = {"official_map": "Ascent", "opponent": "Movistar KOI", **(replacement or {})}
                        self.assertEqual(results(part), [
                            (name["official_map"], 1, "FNATIC", name["opponent"], "defense", "FNATIC", (1, 0)),
                            (name["official_map"], 2, "FNATIC", name["opponent"], "defense", name["opponent"], (1, 1))])
                        self.assertEqual(len(part.get("official_record", ())), 0 if replacement else 1)
                        self.assertEqual(any(KEPT_WITHOUT_MATCH in text for text in part["unknowns"]), bool(replacement))
                        self.assertFalse([text for text in part["unknowns"] if "MKOI" in text or "unknown map" in text])
                    # The group of recordings without a match is empty again.
                    self.assertEqual(report_of(ask, before)["machine_read_rounds"]["rounds"], [])
                self.assertEqual(list(games(built)), [f"grid-{built.series[0]}"])
                with built.store.session() as session:
                    kept = [(row.map_game_id, row.replacement_json) for row in session.scalars(select(GroundTruthCorrection))]
                    self.assertEqual(kept, [(game_id, replacement)] if replacement else [])
                    self.assertEqual(len(list(session.scalars(select(SourcePublication)))), 1)
                    if replacement:
                        self.assertEqual([row.id for row in session.scalars(select(MapGame))], [game_id])

    def test_a_corrected_round_is_read_again_with_its_match_and_the_old_rounds_stay_readable_until_then(self):
        with setup(key=None) as built, doors(built) as ask:
            row = report_of(ask, upload(ask, built, "Fnatic"))["machine_read_rounds"]["rounds"][1]
            built.service().correct_reading(map_game_id=int(row["map_game_id"]), key=row["key"], change={"winner": "target_team"},
                                            author="Dana", reason="Seen.")
            built.key, service, during = KEY, built.service(), []
            extract = LocalWorkflowService._extract_candidate_vision

            def look(own, **options):
                window = own.recorded_context.source_window(built.digest).id
                during.append(own.dossier(target_team="Fnatic", meta_window_id=window)["machine_read_rounds"])
                return extract(own, **options)

            with doors(built) as ask, mock.patch.object(LocalWorkflowService, "_extract_candidate_vision", look):
                part = report_of(ask, upload(ask, built, "Fnatic"))["machine_read_rounds"]
            for shown, kills in ((during[0], 0), (part, 1)):
                self.assertEqual([(row["map_label"], row["opponent"], row["winner"], len(row["kills"])) for row in shown["rounds"]],
                                 [("Ascent", "Movistar KOI", "target_team", kills)] * 2)
            self.assertEqual(len(games(built)), 1)


class SearchAgainTests(unittest.TestCase):
    def test_both_teams_of_one_recording_get_their_kills_when_the_match_is_found(self):
        with setup(key=None) as built, doors(built) as ask:
            teams = "Fnatic", "Movistar KOI"
            for team in teams:
                upload(ask, built, team)
            built.key = KEY
            with doors(built) as ask:
                ask("POST", "/workflow/match-search", json={"target_team": teams[0], "meta_window_id": NOT_KNOWN_WINDOW, "again": True})
                window = built.service().recorded_context.source_window(built.digest).id
                for team in teams:
                    part = report_of(ask, {"target_team": team, "meta_window_id": window})["machine_read_rounds"]
                    self.assertEqual([len(row["kills"]) for row in part["rounds"]], [1, 1], team)

    def test_a_recording_that_a_person_calls_a_scrim_leaves_the_match_the_app_found(self):
        with setup() as built, doors(built) as ask:
            found = upload(ask, built, "Fnatic")
            scrim = upload(ask, built, "Fnatic", WINDOW)
            self.assertEqual((scrim["status"], len(report_of(ask, scrim)["machine_read_rounds"]["rounds"])), ("completed", 2))
            self.assertEqual(report_of(ask, found)["machine_read_rounds"]["rounds"], [])

    def test_a_scrim_can_leave_the_found_match_once_its_corrections_are_taken_back_and_is_found_again_only_on_request(self):
        with setup() as built, doors(built) as ask:
            found = upload(ask, built, "Fnatic")
            row = report_of(ask, found)["machine_read_rounds"]["rounds"][1]
            fix = lambda change: built.service().correct_reading(
                map_game_id=int(row["map_game_id"]), key=row["key"], change=change, author="Dana", reason="Seen.")
            fix({"winner": "target_team"})
            error = upload(ask, built, "Fnatic", WINDOW)["sources"][0]["error"]
            self.assertEqual(error, "A person corrected rounds of Ascent in the official match of this recording. Take those corrections "
                                    "back first, then run it again as a scrim.")
            self.assertEqual(len(report_of(ask, found)["machine_read_rounds"]["official_record"]), 1)
            fix(None)
            scrim = upload(ask, built, "Fnatic", WINDOW)
            self.assertIsNone(scrim["sources"][0]["error"])
            part = report_of(ask, scrim)["machine_read_rounds"]
            self.assertEqual([(row["map_label"], len(row["kills"])) for row in part["rounds"]], [("unknown map 1", 0)] * 2)
            left = report_of(ask, found)
            self.assertEqual((left["machine_read_rounds"]["rounds"], left["machine_read_rounds"].get("claims"),
                              left["machine_read_rounds"].get("official_record"), left["map_playbooks"]), ([], None, None, []))
            self.assertEqual((len(games(built)), match_search.due(built.service())), (1, []))
            self.assertEqual(len(report_of(ask, upload(ask, built, "Fnatic", WINDOW))["machine_read_rounds"]["rounds"]), 2)
            self.assertFalse(list((built.root / "official" / "matches").glob("*.json")), "a scrim is not looked for")
            again = upload(ask, built, "Fnatic")
            self.assertEqual([len(row["kills"]) for row in report_of(ask, again)["machine_read_rounds"]["rounds"]], [1, 1])
            self.assertEqual(len(games(built)), 1)

    def test_a_scrim_with_a_known_and_an_unknown_map_keeps_what_a_person_said_about_the_unknown_one(self):
        with recording(*STARTS[:2], listed=((STARTS[0],),)) as built, doors(built) as ask:
            row = report_of(ask, upload(ask, built, "Fnatic"))["machine_read_rounds"]["rounds"][3]
            self.assertEqual(row["map_label"], "unknown map 2")
            built.service().correct_reading(map_game_id=int(row["map_game_id"]), key=row["key"], change={"side": "defense"},
                                            author="Dana", reason="Seen.")
            scrim = upload(ask, built, "Fnatic", WINDOW)
            self.assertIsNone(scrim["sources"][0]["error"])
            self.assertEqual([(row["map_label"], row["corrected"]) for row in report_of(ask, scrim)["machine_read_rounds"]["rounds"]],
                             [("unknown map 1", False)] * 2 + [("unknown map 2", False), ("unknown map 2", True)])

    def test_a_match_that_was_taken_back_is_not_named_as_found_on_the_old_page(self):
        with setup() as built, doors(built) as ask:
            built.grid.fault = "timeout"
            old = upload(ask, built, "Fnatic")
            built.grid.fault, body = None, {"target_team": "Fnatic", "meta_window_id": NOT_KNOWN_WINDOW}
            ask("POST", "/workflow/match-search", json={**body, "again": True})
            self.assertTrue(ask("POST", "/workflow/match-search", json=body)["items"][0]["batch_id"], old["id"])
            upload(ask, built, "Fnatic", WINDOW)
            self.assertEqual(ask("POST", "/workflow/match-search", json=body)["items"], [])

    def test_rounds_of_a_wrong_answer_never_stand_under_the_official_names(self):
        # The scoreboard shows no team tags, so the names in the killfeed tell which match it is.
        with setup(key=None) as built, doors(built) as ask, mock.patch(
                "wayfinder.official_match._teams_known", return_value=True):
            built.recognize = tagged(None, None)
            batch = answer(ask, upload(ask, built, "Fnatic"), [LEFT, RIGHT], LEFT)
            self.assertEqual(report_of(ask, batch)["machine_read_rounds"]["rounds"][0]["winner"], "opponent")
            built.key = KEY
            service = built.service()
            self.assertEqual(service.find_match_again(built.digest, "Fnatic", ""), "")
            scope = {"target_team": "Fnatic", "meta_window_id": service.recorded_context.source_window(built.digest).id}
            with doors(built) as ask:
                self.assertEqual(report_of(ask, scope)["machine_read_rounds"]["rounds"], [])
                match_search.look(built.service())
                self.assertEqual(report_of(ask, scope)["machine_read_rounds"]["rounds"][0]["winner"], "target_team")

    def test_corrections_made_under_a_wrong_answer_keep_their_team_when_the_match_is_found(self):
        # FNATIC is on the right. A person says that the team on the right won round 2, whichever team was chosen.
        for chosen, winner in ((LEFT, "opponent"), (RIGHT, "target_team")):
            for renamed in (False, True):
                with (self.subTest(chosen=chosen, renamed=renamed), setup(key=None) as built, doors(built) as ask,
                      mock.patch("wayfinder.official_match._teams_known", return_value=True)):
                    built.recognize = tagged(None, None)
                    batch = answer(ask, upload(ask, built, "Fnatic"), [LEFT, RIGHT], chosen)
                    row = report_of(ask, batch)["machine_read_rounds"]["rounds"][1]
                    game_id = int(row["map_game_id"])
                    built.service().correct_reading(map_game_id=game_id, key=row["key"], change={"winner": winner},
                                                    author="Dana", reason="Seen.")
                    if renamed:
                        correct(built, "map_revision", game_id, game_id, {"official_map": "Haven"})
                    built.key = KEY
                    with doors(built) as ask:
                        ask("POST", "/workflow/match-search", json={
                            "target_team": "Fnatic", "meta_window_id": NOT_KNOWN_WINDOW, "again": True})
                        window = built.service().recorded_context.source_window(built.digest).id
                        part = report_of(ask, {"target_team": "Fnatic", "meta_window_id": window})["machine_read_rounds"]
                    self.assertEqual([(row["map_label"], row["target_team"], row["winner"]) for row in part["rounds"]],
                                     [("Haven" if renamed else "Ascent", "FNATIC", "target_team")] * 2)
                    if renamed:  # The map keeps its saved rounds, and the Review page shows those.
                        with built.store.session() as session:
                            self.assertEqual([(row.winner.casefold(), row.metadata_json["winner"].casefold(), row.metadata_json["side"])
                                              for row in session.get(MapGame, game_id).rounds],
                                             [(team, team, "defense") for team in ("fnatic", "koi")])

    def test_published_rounds_get_the_right_winner_when_their_other_team_has_an_older_name(self):
        # An answer that was changed but not published leaves the old name of the other team in the published rounds.
        row = lambda winner: {"context": {"map_game_id": "2"}, "winner": winner, "side": "attack"}
        saved = {"machine_read_rounds": [row(LEFT), row("fnatic"), row(None)], "notices": {}, "unknowns": [], "baselines": {},
                 "official_record": []}
        for turned, winners, side in ((False, ["KOI", "Fnatic", None], "attack"), (True, ["Fnatic", "KOI", None], "defense")):
            with self.subTest(turned=turned):
                new = {"map": "Bind", "team": "Fnatic", "opponent": "KOI", "before": RIGHT, "window": "event", "matched": True,
                       "turned": turned}
                rounds = later_match._analysis(saved, {"2": new}, only_these=False)["machine_read_rounds"]
                self.assertEqual([(row["winner"], row["side"]) for row in rounds], [(winner, side) for winner in winners])

    def test_a_moved_map_is_analyzed_at_the_next_start_once_and_a_failing_one_ends(self):
        with setup(key=None) as built, doors(built) as ask:
            upload(ask, built, "Fnatic")
            built.key, batches = KEY, lambda: built.service().recent_batches(50)["total"]
            service = built.service()
            service.find_match_again(built.digest, "Fnatic", "")  # The app ends here, before a batch is started.
            window, before = service.recorded_context.source_window(built.digest).id, batches()
            broken = mock.patch.object(LocalWorkflowService, "_extract_candidate_vision", side_effect=RuntimeError("broken"))
            for start in (1, 2):
                with broken:
                    match_search.look(built.service())
                self.assertEqual(batches(), before + start, "one try at each start")
            # A batch that was not finished is recovered at the start, so nothing else is started for the recording.
            waiting = built.service().submit_batch(sources=[str(built.source)], target_team="Fnatic", meta_window_id="", match_known=True)
            match_search.look(built.service())
            self.assertEqual(batches(), before + 3)
            built.service().run_batch(waiting["id"])
            part = report_of(ask, {"target_team": "Fnatic", "meta_window_id": window})["machine_read_rounds"]
            self.assertEqual([len(row["kills"]) for row in part["rounds"]], [1, 1])
            match_search.look(built.service())
            self.assertEqual(batches(), before + 3)

    def test_grid_without_an_answer_is_asked_again_by_itself_once_an_hour_and_a_scrim_never(self):
        with setup() as built, doors(built) as ask:
            built.grid.fault = "timeout"
            scope = lambda batch, **more: {"target_team": "Fnatic", "meta_window_id": batch["meta_window_id"], **more}
            search = lambda batch, **more: ask("POST", "/workflow/match-search", json=scope(batch, **more))["items"]
            batch = upload(ask, built, "Fnatic")
            self.assertEqual((batch["status"], batch["meta_window_name"]), ("completed", "Match not known yet"))
            self.assertEqual(len(report_of(ask, batch)["machine_read_rounds"]["rounds"]), 2)
            built.grid.fault, asked = None, built.grid.asked
            shown, = search(batch)
            self.assertEqual((shown["recording"], shown["looking"], shown["batch_id"]), ("map.mp4", False, None))
            self.assertIn("GRID did not answer in time", shown["reason"])
            self.assertEqual(built.grid.asked, asked, "it looked less than an hour ago")
            with built.store.session() as session:
                session.execute(update(StageRun).where(StageRun.stage_key == "match_search").values(created_at_ms=1))
            self.assertTrue(search(batch)[0]["looking"])
            found, = search(batch)
            self.assertEqual((found["looking"], found["recording"]), (False, "map.mp4"))
            moved = ask("GET", f"/workflow/batches/{found['batch_id']}")
            self.assertEqual((moved["status"], "nowhere" in moved["meta_window_id"]), ("completed", True))
            part = report_of(ask, moved)["machine_read_rounds"]
            self.assertEqual([(row["map_label"], len(row["kills"])) for row in part["rounds"]], [("Ascent", 1)] * 2)
            self.assertEqual(report_of(ask, batch)["machine_read_rounds"]["rounds"], [])
            self.assertEqual(search(moved), [])

    def test_the_button_does_not_wait_an_hour_and_a_scrim_is_never_looked_for(self):
        for window in ("", WINDOW):
            with self.subTest(window=window), setup(listed=False) as built, doors(built) as ask:
                batch = upload(ask, built, "Fnatic", window)
                (built.root / "official" / "answers").exists() and (built.root / "official" / "answers").rename(built.root / "old")
                asked = built.grid.asked
                items = ask("POST", "/workflow/match-search", json={
                    "target_team": "Fnatic", "meta_window_id": batch["meta_window_id"], "again": True})["items"]
                self.assertEqual(([row["looking"] for row in items], built.grid.asked > asked), ([True], True) if not window else ([], False))
                self.assertEqual(match_search.due(built.service()), [])


if __name__ == "__main__":
    unittest.main()
