"""The report shows the rounds the app read itself in their own part, with their clips, and never as reviewed ones."""
from __future__ import annotations

import hashlib
import json
import random
import unittest
from contextlib import contextmanager
from unittest import mock

from sqlalchemy import select

from tests.killfeed_video import players
from tests.scoreboard_video import KILL_ROWS, app, layout_file, recognize, write_video
from tests.test_scoreboard_workflow import UNKNOWN_LAYOUT
from tests.test_end_to_end import _reviewed_manifest, _video
from wayfinder.domain import MapGame, Round
from wayfinder.review import ReviewService

SERIES, OTHER_SERIES = "vct-emea-2025-stage2-koi-fnatic", "vct-emea-2025-stage2-fnatic-giantx"
NOT_REVIEWED = "The app read the rounds of one or more Map Games itself, and nobody has reviewed them"


def games(built):
    with built.store.session() as session:
        return {game.series.external_id: game.id for game in session.scalars(select(MapGame))}


def add_reviewed_recording(built, *, series=OTHER_SERIES, opponent="giantx", unknowns=()):
    """Analyze a second recording of the same report whose rounds a person reviewed."""
    source = built.root / "reviewed.mp4"
    _video(source)
    manifest = _reviewed_manifest(hashlib.sha256(source.read_bytes()).hexdigest())
    manifest = json.dumps({**manifest, "unknowns": [*manifest.get("unknowns", ()), *unknowns]})
    manifest = manifest.replace(OTHER_SERIES, series).replace("giantx", opponent).replace("GiantX", opponent)
    source.with_name(f"{source.name}.wayfinder.json").write_text(manifest)
    row = built.run(source)["sources"][0]
    assert row["status"] == "completed", row["error"]


def correct(built, kind, game_id, target_id, replacement, supersedes_id=None):
    return built.service().apply_correction(
        correction_kind=kind, map_game_id=game_id, target_id=target_id, replacement=replacement,
        reason="checked on the recording", author="analyst", supersedes_id=supersedes_id,
    )


def tactical_part(report):
    """Everything a coach could take for reviewed: claims, counts, playbooks, the brief and the round explorer."""
    return {key: value for key, value in report.items() if key not in {"machine_read_rounds", "unknowns"}}


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        cls.analysis = cls.built.analysis()

    def rounds(self, team="Fnatic"):
        report = self.built.service().dossier(target_team=team, meta_window_id=self.built.window)
        return report["machine_read_rounds"]["rounds"]

    def test_the_rounds_and_kills_are_listed_with_team_names_and_clips(self):
        first, second = self.rounds()
        for row, number, live, end, winner, before, after, kill_ms in (
            (first, 1, 6_000, 14_000, "target_team", (0, 0), (1, 0), 8_000),
            (second, 2, 22_000, 30_000, "opponent", (1, 0), (1, 1), 25_000),
        ):
            with self.subTest(round=number):
                self.assertEqual((row["official_map"], row["round_number"], row["reviewed"]), ("Ascent", number, False))
                self.assertEqual((row["target_team"], row["opponent"]), ("FNATIC", "Movistar KOI"))
                self.assertEqual((row["winner"], row["side"]), (winner, "defense"))
                for name, (target, opponent) in (("score_before", before), ("score_after", after)):
                    self.assertEqual(row[name], {"target_team": target, "opponent": opponent})
                self.assertAlmostEqual(row["live_start_ms"], live, delta=250)
                # What a correction calls the round and its kill.
                self.assertEqual(row["key"], f"round:{(row['start_ms'] + row['end_ms']) // 2}")
                self.assertEqual([kill["key"] for kill in row["kills"]], [
                    f"kill:{kill['timestamp_ms']}:{kill['victim']}" for kill in row["kills"]])
                self.assertAlmostEqual(row["resolution_ms"], end, delta=250)
                self.assertEqual(row["recording"], "map.mp4")
                # The scoreboard leaves about 4 s after the round, while kills still count.
                reason, = row["unknowns"]
                self.assertIn("not on screen right after this round", reason)
                kill, = row["kills"]
                self.assertAlmostEqual(kill["timestamp_ms"], kill_ms, delta=300)
                self.assertEqual((kill["killer_team"], kill["victim_team"]), ("target_team", "opponent"))
                self.assertTrue(kill["killer"] and kill["victim"])
                clip, = kill["evidence_ids"]
                self.assertEqual(self.built.service().evidence_artifact(clip)[1], "video/mp4")
                # The kill is inside its clip, close to the three seconds of lead-in the clip is cut with.
                self.assertLessEqual(kill["clip_start_ms"], kill["timestamp_ms"])
                self.assertLessEqual(kill["timestamp_ms"] - kill["clip_start_ms"], 3_000)

    def test_nothing_the_app_read_enters_the_reviewed_parts(self):
        report = self.built.dossier()
        self.assertTrue(report["machine_read_rounds"]["rounds"])
        rest = tactical_part(report)
        self.assertEqual(rest["round_explorer"]["rounds"], [])
        kills = [kill for row in report["machine_read_rounds"]["rounds"] for kill in row["kills"]]
        for text in {value for kill in kills for value in (kill["killer"], kill["victim"], *kill["evidence_ids"])}:
            self.assertNotIn(text, json.dumps({key: value for key, value in rest.items() if key != "veto_trends"}))
        for playbook in rest["map_playbooks"]:
            self.assertEqual((playbook["round_count"], playbook["claims"]), (0, []))
            self.assertEqual(playbook["combat_summary"]["ordinary_kill_count"], 0)
        self.assertTrue(report["partial"])
        self.assertIn(NOT_REVIEWED, report["unknowns"])

    def test_the_other_team_of_the_same_recording_gets_its_own_view_of_the_scores(self):
        self.assertEqual(self.built.run(team="KOI")["sources"][0]["status"], "completed")
        first, second = self.rounds("KOI")
        self.assertEqual((first["target_team"], first["opponent"]), ("Movistar KOI", "FNATIC"))
        self.assertEqual((first["winner"], second["winner"]), ("opponent", "target_team"))
        self.assertEqual(first["score_after"], {"target_team": 0, "opponent": 1})
        self.assertEqual({kill["killer_team"] for row in (first, second) for kill in row["kills"]}, {"opponent"})
        self.assertEqual([row["winner"] for row in self.rounds()], ["target_team", "opponent"])

    def test_a_round_whose_clip_was_changed_is_withheld_with_a_reason(self):
        service = self.built.service()
        report = lambda: service.dossier(target_team="Fnatic", meta_window_id=self.built.window)["machine_read_rounds"]
        clip = report()["rounds"][1]["kills"][0]["evidence_ids"][0]
        path = service.evidence_artifact(clip)[0]
        content = path.read_bytes()
        reason = ("Ascent round 2 is not shown, because the clip of a kill in it is missing or was changed "
                  "after it was saved.")
        others = report()["unknowns"]
        for name, damage in (
            ("same size", lambda: path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))), ("missing", path.unlink),
        ):
            with self.subTest(clip=name):
                damage()
                try:
                    damaged = report()
                finally:
                    path.write_bytes(content)
                self.assertEqual([row["round_number"] for row in damaged["rounds"]], [1])
                self.assertEqual(damaged["unknowns"], [reason, *others])
                for claim in damaged["claims"]:
                    self.assertEqual([[row["round_number"] for row in claim[name]] for name in ("rounds", "against", "left_out")],
                                     [[1], [], [2]])
                    self.assertIn("no clip", claim["left_out"][0]["reason"])
                self.assertEqual([row["round_number"] for row in report()["rounds"]], [1, 2])

    def test_unchanged_clips_are_read_once(self):
        service = self.built.service()
        service.dossier(target_team="Fnatic", meta_window_id=self.built.window)
        with mock.patch("wayfinder.artifacts.file_sha256", side_effect=AssertionError("a clip was read again")):
            report = service.dossier(target_team="Fnatic", meta_window_id=self.built.window)
        self.assertEqual(len(report["machine_read_rounds"]["rounds"]), 2)


class MissingFactsTests(unittest.TestCase):
    def test_what_was_not_shown_stays_unknown_and_its_reason_is_with_its_round(self):
        with app() as built:
            built.recognize = recognize(KILL_ROWS, hidden=((4, 7.5), (12.5, 16)))
            built.analysis()
            report = built.dossier()
            first, second = report["machine_read_rounds"]["rounds"]
            self.assertIsNone(first["live_start_ms"])
            self.assertIsNone(first["resolution_ms"])
            self.assertTrue(any("the moment this round went live is unknown." in text for text in first["unknowns"]))
            self.assertTrue(any("the moment this round ended is unknown." in text for text in first["unknowns"]))
            reason, = second["unknowns"]
            self.assertIn("not on screen right after this round", reason)
            self.assertFalse([text for text in report["unknowns"] if "Ascent round" in text])

    def test_a_killfeed_row_that_is_not_counted_is_named_with_its_round(self):
        rows = ((2.4, 3.8), (10, 13))
        target, opponent = players()
        with app() as built:
            write_video(built.source, rows)
            built.digest = hashlib.sha256(built.source.read_bytes()).hexdigest()
            layout_file(built.layouts, built.digest)
            built.recognize = recognize(rows, hidden=((4, 7.5),))
            built.analysis()
            report = built.dossier()
            first, second = report["machine_read_rounds"]["rounds"]
            self.assertEqual([(row["killer"], row["victim"]) for row in first["kills"]], [(target[1], opponent[1])])
            named = [text for text in first["unknowns"] if "left out" in text]
            self.assertEqual(len(named), 1, first["unknowns"])
            self.assertIn(f"{target[0]} killing {opponent[0]} at 0:00:02", named[0])
            self.assertFalse([text for text in (*second["unknowns"], *report["unknowns"]) if "left out" in text])

    def test_a_round_without_kills_says_why(self):
        with app() as built, mock.patch("wayfinder.extraction.vision.roster", return_value=((), None)), mock.patch(
            "backend.workflow.roster", return_value=((), None)
        ):
            built.analysis()
            part = built.dossier()["machine_read_rounds"]
            self.assertEqual([row["kills"] for row in part["rounds"]], [[], []])
            self.assertIn(
                "Ascent: no kills were read, because the ten players of this map are not known. If no GRID key is saved, save "
                "one so that the app can look up the official match, then run it again.", part["unknowns"]
            )

    def test_a_recording_without_rounds_gives_only_its_reason(self):
        with app() as built:
            layout_file(built.layouts, "0" * 64)
            built.analysis()
            report = built.dossier()
            reason = UNKNOWN_LAYOUT
            self.assertEqual(report["machine_read_rounds"], {"rounds": [], "read_again": [], "unknowns": [reason]})
            self.assertNotIn(reason, report["unknowns"])

    def test_a_team_without_any_report_has_an_empty_part(self):
        with app() as built:
            self.assertEqual(built.dossier()["machine_read_rounds"], {"rounds": [], "read_again": [], "unknowns": []})


class CorrectedReportTests(unittest.TestCase):
    @contextmanager
    def reviewed_and_machine_read(self, **options):
        with app() as built:
            built.analysis()
            add_reviewed_recording(built, **options)
            yield built

    def test_a_correction_to_another_map_keeps_the_rounds_in_the_rebuilt_report(self):
        with self.reviewed_and_machine_read() as built:
            before = built.dossier()
            self.assertEqual(len(before["machine_read_rounds"]["rounds"]), 2)
            game_id = games(built)[OTHER_SERIES]
            with built.store.session() as session:
                round_id = session.scalar(select(Round.id).where(Round.map_game_id == game_id, Round.number == 1))
            correct(built, "side", game_id, round_id, {"side": "defense"})
            after = built.dossier()
            self.assertEqual([row["side"] for row in after["round_explorer"]["rounds"]], ["defense", "attack"])
            self.assertEqual({row["map_game_id"] for row in after["round_explorer"]["rounds"]}, {str(game_id)})
            self.assertEqual(after["machine_read_rounds"], before["machine_read_rounds"])

    def test_a_correction_to_the_map_itself_no_longer_hides_the_report(self):
        with app() as built:
            built.analysis()
            before = built.dossier()["machine_read_rounds"]["rounds"]
            game_id, = games(built).values()
            correct(built, "map_revision", game_id, game_id, {"official_map": "Bind"})
            report = built.dossier()
            self.assertIn(str(game_id), report["effective_ground_truth"])
            self.assertEqual(report["machine_read_rounds"]["rounds"], [{**row, "official_map": "Bind", "map_label": "Bind"} for row in before])
            readiness = ReviewService(built.store, built.artifacts).readiness(game_id)
            self.assertEqual((readiness.ready, readiness.blocking_review_item_keys), (False, ()))
            opponent = correct(built, "identity", game_id, game_id, {"opponent": "KOI Academy"})["id"]
            self.assertEqual({row["opponent"] for row in built.dossier()["machine_read_rounds"]["rounds"]}, {"KOI Academy"})
            correct(built, "identity", game_id, game_id, {"opponent": "FNC"}, supersedes_id=opponent)
            self.assertEqual(built.dossier()["machine_read_rounds"], {"rounds": [], "read_again": [], "unknowns": [
                "Bind: the rounds the app read are not shown, because a person changed which teams play on this map."]})

    def test_a_review_item_that_can_be_resolved_still_holds_a_corrected_report_back(self):
        with app() as built:
            built.analysis()
            game_id, = games(built).values()
            correct(built, "map_revision", game_id, game_id, {"official_map": "Bind"})
            with built.store.session() as session:
                game = session.get(MapGame, game_id)
                game.metadata_json = {**game.metadata_json, "identity_conflicts": [
                    {"code": "team_identity", "message": "Two names were read", "correction_kind": "identity"}]}
            report = built.dossier()
            self.assertEqual(report["blocking_map_game_ids"], [game_id])
            self.assertEqual(report["machine_read_rounds"], {"rounds": [], "read_again": [], "unknowns": []})

    def test_a_map_a_person_reviewed_on_another_recording_shows_only_the_reviewed_rounds(self):
        with self.reviewed_and_machine_read(series=SERIES, opponent="koi") as built:
            report = built.dossier()
            self.assertEqual(len(report["round_explorer"]["rounds"]), 2)
            self.assertEqual(report["machine_read_rounds"], {"rounds": [], "read_again": [], "unknowns": [
                "Ascent: the app also read this map from map.mp4. Those rounds are not shown, "
                "because a person has reviewed this map."]})

    def test_a_finished_map_nobody_reviewed_is_not_ready(self):
        with app() as built:
            built.analysis()
            game_id, = games(built).values()
            with built.store.session() as session:
                session.get(MapGame, game_id).completed = True
            readiness = ReviewService(built.store, built.artifacts).readiness(game_id)
            self.assertEqual((readiness.ready, readiness.blocking_review_item_keys), (False, ()))
            report = built.dossier()
            self.assertIn(NOT_REVIEWED, report["unknowns"])
            self.assertEqual((report["partial"], report["blocking_map_game_ids"]), (True, [game_id]))


class KillListTests(unittest.TestCase):
    def test_only_kills_are_listed_in_order_and_an_unread_team_stays_unknown(self):
        from backend.machine_read import _kills

        def seen(id_, timestamp_ms, kind, **value):
            return {"id": id_, "timestamp_ms": timestamp_ms, "evidence_ids": [id_ * 64],
                    "attributes": {"vision_kind": kind, "vision_value": value}}

        rows = _kills({"observations": [
            seen("c", 9_000, "kill", killer="Boaster", victim="Filu", killer_role="target_team", victim_role="opponent"),
            seen("b", 9_000, "trade", killer="Boaster", victim="Filu"),
            seen("a", 4_000, "kill", killer="flyuh", victim="kaajak", killer_role="unknown", victim_role=None),
        ]})
        self.assertEqual([(row["id"], row["killer"], row["killer_team"], row["victim_team"]) for row in rows],
                         [("a", "flyuh", None, None), ("c", "Boaster", "target_team", "opponent")])


class ScoreNameTests(unittest.TestCase):
    """Scores are saved left then right. The report may name them only when the picture proves the order."""

    @staticmethod
    def named(rows):
        from backend.machine_read import name_scores

        return name_scores(rows, "fnatic")

    @staticmethod
    def row(before, after, winner):
        return {"score_before": before, "score_after": after, "winner": winner}

    def test_known_boards(self):
        score = lambda target, opponent: {"target_team": target, "opponent": opponent}
        row = self.row
        for name, rows, expected in (
            ("target on the right", [row([3, 5], [3, 6], "fnatic")], [(score(5, 3), score(6, 3))]),
            ("target on the left", [row([3, 5], [3, 6], "koi")], [(score(3, 5), score(3, 6))]),
            ("a round without a winner follows the rest of the map",
             [row([0, 0], [0, 1], "fnatic"), row([0, 1], None, None)],
             [(score(0, 0), score(1, 0)), (score(1, 0), None)]),
            ("nothing proves the order", [row([4, 2], None, None)], [(None, None)]),
            ("equal scores need no order", [row([4, 4], None, None)], [(score(4, 4), None)]),
            ("the teams changed places, so a round without a winner stays unnamed",
             [row([0, 1], [0, 2], "fnatic"), row([2, 0], None, None), row([2, 0], [3, 0], "fnatic")],
             [(score(1, 0), score(2, 0)), (None, None), (score(2, 0), score(3, 0))]),
            ("nothing was read", [row(None, None, None)], [(None, None)]),
        ):
            with self.subTest(name):
                self.assertEqual(self.named(rows), expected)

    def test_a_named_score_is_always_the_true_one(self):
        named_any = 0
        for seed in range(300):
            choice = random.Random(seed)
            target_left, swap_at = choice.random() < 0.5, choice.choice((None, 12))
            truth, rows, score = [], [], [0, 0]
            for number in range(1, 21):
                left = target_left != (swap_at is not None and number > swap_at)
                shown = lambda value: list(value) if left else [value[1], value[0]]
                before, won = list(score), choice.random() < 0.5
                score[0 if won else 1] += 1
                truth.append((before, list(score)))
                hide = lambda value: None if choice.random() < 0.4 else value
                rows.append(self.row(hide(shown(before)), hide(shown(score)), hide("fnatic" if won else "koi")))
            # A swap that no round on one side of it proves cannot be told from no swap.
            proved = [index < 12 for index, row in enumerate(rows) if all(row.values())]
            if swap_at is not None and len(set(proved)) < 2:
                continue
            for (before, after), names in zip(truth, self.named(rows), strict=True):
                for (target, opponent), name in zip((before, after), names):
                    if name is not None:
                        named_any += 1
                        self.assertEqual(name, {"target_team": target, "opponent": opponent}, seed)
        self.assertGreater(named_any, 1_000)


if __name__ == "__main__":
    unittest.main()
