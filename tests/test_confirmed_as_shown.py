"""A person confirms only what the report showed, and reads a recording again only when it is the same one."""
from __future__ import annotations

import json
import unittest

from sqlalchemy import select

from tests.parts import OPPONENT, TARGET, PartCase, round_, save_rounds
from tests.scoreboard_video import app
from tests.test_machine_read_report import correct, games
from tests.test_official_workflow import setup
from tests.test_reader_version_maps import OTHER_READER, TwoMaps
from wayfinder.domain import Artifact, SourcePublication


def publish(built, change):
    """Save the published analysis again with a change, as another run of the app would."""

    with built.store.session() as session:
        saved = session.get(Artifact, session.scalars(select(SourcePublication)).one().result_artifact_id)
        result, media_type = json.loads(built.artifacts.resolve(saved).read_bytes()), saved.media_type
    change(result["analysis"])
    artifact = built.store.register_artifact(built.artifacts.put_bytes(json.dumps(result, sort_keys=True).encode(), media_type))
    with built.store.session() as session:
        session.scalars(select(SourcePublication)).one().result_artifact_id = artifact.id


class ConfirmedTests(PartCase):
    def confirm(self, saw):
        row = self.part()["rounds"][0]
        self.built.service().correct_reading(map_game_id=int(row["map_game_id"]), key=row["key"], change={"complete": True},
                                             author="Ana", reason="Seen.", saw=saw, from_page=True)

    def start(self):
        self.built = self.enterContext(setup())
        self.built.window = self.built.run()["meta_window_id"]

    def test_a_winner_that_the_report_does_not_show_is_not_confirmed(self):
        def filled(analysis):
            first = analysis["machine_read_rounds"][0]
            first["official"] = {**first["official"], "winner": first["winner"], "differences": []}
            first["winner"] = None

        self.start()
        publish(self.built, filled)
        self.assertEqual(self.part()["rounds"][0]["winner"], "target_team")
        game_id = games(self.built).popitem()[1]
        correct(self.built, "map_revision", game_id, game_id, {"official_map": "Bind"})
        self.assertIsNone(self.part()["rounds"][0]["winner"])
        self.confirm(self.part()["rounds"][0]["state"])
        self.assertTrue(self.part()["rounds"][0]["reviewed"])
        self.assertEqual([row["round_number"] for row in self.claim("rounds_won")["left_out"]], [1])

    def test_who_has_not_seen_what_the_record_says_against_a_round_cannot_confirm_it(self):
        self.start()
        saw = self.part()["rounds"][0]["state"]
        publish(self.built, lambda analysis: analysis["machine_read_rounds"][0]["official"].update(differences=["The record differs"]))
        with self.assertRaisesRegex(ValueError, "has changed"):
            self.confirm(saw)
        self.confirm(self.part()["rounds"][0]["state"])


class LateKillTests(PartCase):
    def test_a_confirmed_round_still_says_that_the_time_of_a_kill_can_be_late(self):
        self.built = self.enterContext(app())
        self.built.analysis()
        game_id, = save_rounds(self.built, ("Ascent", [round_(1, kills=((3, TARGET[0], OPPONENT[0]), (5, OPPONENT[1], TARGET[1])),
                                                              notices=(("kill_time_late", "a time can be late"),))]))
        self.correct(game_id, self.key(1), {"complete": True})
        self.assertIn("a time can be late", self.part()["rounds"][0]["unknowns"])


class SameSizeTests(TwoMaps):
    def test_another_file_of_the_same_size_is_not_read_again(self):
        service, row = self.built.service(), self.report()["machine_read_rounds"]["rounds"][0]
        service.correct_reading(map_game_id=self.ascent, key=row["key"], change={"winner": "opponent"}, author="Ana", reason="Seen.")
        other = bytearray(self.built.source.read_bytes())
        other[12:16] = b"\1\2\3\4"
        self.built.source.write_bytes(bytes(other))
        before = self.published()[0]
        with self.version(2, OTHER_READER):
            batch = service.read_again(self.ascent)
            service.run_batch(batch["id"])
            source, = service.batch(batch["id"])["sources"]
        self.assertEqual(source["status"], "failed")
        self.assertIn("Another file is now where", source["error"])
        self.assertEqual(self.published()[0], before)


if __name__ == "__main__":
    unittest.main()
