"""A target team can be typed as people write it, and a name that fits no team or two teams is never guessed."""
from __future__ import annotations

import unittest
from dataclasses import replace
from unittest import mock

from tests.scoreboard_video import app


class TeamNameTests(unittest.TestCase):
    def test_a_recording_analyzed_under_a_written_name_is_the_report_of_the_recorded_team(self):
        for typed, others in (("FNC", ("fnatic", "Fnatic", "fnc")), ("Movistar KOI", ("KOI", "mkoi", "movistar koi"))):
            with self.subTest(typed=typed), app() as built:
                batch = built.run(team=typed)
                self.assertEqual(batch["sources"][0]["status"], "completed", batch["sources"][0]["error"])
                self.assertEqual(len(batch["map_games"]), 1)
                reports = [built.service().dossier(target_team=name, meta_window_id=built.window)
                           for name in (typed, *others)]
                self.assertEqual(len(reports[0]["machine_read_rounds"]["rounds"]), 2)
                self.assertEqual(reports[1:], reports[:1] * len(others))

    def test_the_batch_and_the_rounds_show_the_recorded_name(self):
        with app() as built:
            self.assertEqual(built.run(team="mkoi")["target_team_name"], "Movistar KOI")
            rows = built.service().dossier(target_team="mkoi", meta_window_id=built.window)["machine_read_rounds"]["rounds"]
            self.assertEqual({(row["target_team"], row["opponent"]) for row in rows}, {("Movistar KOI", "FNATIC")})

    def test_an_unknown_name_says_that_it_matches_no_team(self):
        with app() as built:
            analysis = built.run(team="Fnatix")["sources"][0]["result"]["analysis"]
            self.assertEqual(analysis["machine_read_rounds"], [])
            self.assertTrue(any("Fnatix does not play in the match shown there" in text for text in analysis["unknowns"]))
            report = built.service().dossier(target_team="Fnatix", meta_window_id=built.window)
            self.assertIn('"Fnatix" matches no team in the recorded match data.', report["unknowns"])

    def test_a_name_two_teams_share_is_refused_with_both_teams(self):
        with app() as built:
            service = built.service()
            metadata = service.recorded_context.metadata
            shared = replace(metadata, aliases={**metadata.aliases, "fnc": ("fnatic", "giantx")})
            reason = '"FNC" can mean FNATIC or GIANTX. Type the full team name.'
            with mock.patch.object(service.recorded_context, "metadata", shared):
                with self.assertRaises(ValueError) as refused:
                    service.submit_batch(sources=["map.mp4"], target_team="FNC", meta_window_id=built.window)
                self.assertEqual(str(refused.exception), reason)
                self.assertIn(reason, service.dossier(target_team="FNC", meta_window_id=built.window)["unknowns"])

    def test_a_recorded_key_with_punctuation_keeps_its_spelling(self):
        with app() as built:
            service = built.service()
            metadata = service.recorded_context.metadata
            dashed = replace(metadata, aliases={"teamliquid": ("team-liquid",)})
            with mock.patch.object(service.recorded_context, "metadata", dashed):
                catalog = service._metadata_catalog({}, "Team Liquid", "0" * 64)
            self.assertEqual(catalog.resolve_team("Team Liquid"), "team-liquid")


if __name__ == "__main__":
    unittest.main()
