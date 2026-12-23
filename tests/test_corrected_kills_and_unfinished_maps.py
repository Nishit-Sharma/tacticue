"""How a corrected kill is counted and shown again, and what a map that was not read to its end says."""
from __future__ import annotations

import unittest
from unittest import mock

from sqlalchemy import select

from tests.killfeed_video import analyzed, players, text_reader
from tests.test_review_list import _map_with_kills
from wayfinder.domain import Observation
from wayfinder.review import ReviewService


def review_list(service, **scope):
    return ReviewService(service.store, service.artifacts).review_list(include_resolved=True, **scope)


class TradeTests(unittest.TestCase):
    def test_a_corrected_killfeed_row_does_not_turn_the_trade_built_on_it_into_another_kill(self):
        # ace kills theirs, and three seconds later avenger kills ace. That trades the first kill.
        (ace, second, *_), (theirs, avenger, *_others) = players()
        reader = text_reader(((ace, theirs), (avenger, ace)))
        with analyzed(rows=((8, 11.9), (11, 11.9)), recognize=reader) as (service, batch, report):
            self.assertEqual(batch["status"], "completed", batch)
            window, items = report["meta_window_id"], review_list(service)
            facts = [{"correction_kind": item.correction_kind, "target_id": item.target_id, "review_item_key": item.key, **fact}
                     for item in items if item.kind == "vision_observation" for fact in item.competing_facts]
            observations = [fact for fact in facts if fact["correction_kind"] == "observation"]
            self.assertEqual(sorted(fact["original"]["kind"] for fact in observations), ["kill", "kill", "trade"])
            game_id = items[0].map_game_id

            def decide(fact, **replacement):
                service.apply_correction(
                    correction_kind=fact["correction_kind"], map_game_id=game_id, target_id=fact["target_id"], replacement=replacement,
                    reason="Seen on the recording.", author="analyst", review_item_key=fact["review_item_key"])

            def shown():
                rounds = service.dossier(target_team="Fnatic", meta_window_id=window)
                rows = [row for round_ in rounds["round_explorer"]["rounds"] for row in round_["observations"]
                        if row["attributes"].get("vision_kind")]
                return rounds, sorted(row["attributes"]["vision_kind"] for row in rows)

            for fact in observations:
                decide(fact, decision="accept")
            report, kinds = shown()
            self.assertEqual(kinds, ["kill", "kill", "trade"])
            self.assertEqual(report["map_playbooks"][0]["combat_summary"]["ordinary_kill_count"], 2)
            row = next(fact for fact in facts if fact["correction_kind"] == "detection"
                       and fact["original"]["output_json"]["value"]["killer"] == ace)
            value = {**row["original"]["output_json"]["value"], "killer": second}
            decide(row, decision="edit", output_json={**row["original"]["output_json"], "value": value})
            report, kinds = shown()
            self.assertIn(second, [player["player"] for player in report["map_playbooks"][0]["combat_summary"]["players"]])
            self.assertEqual(report["map_playbooks"][0]["combat_summary"]["ordinary_kill_count"], 2)
            self.assertEqual(kinds, ["kill", "kill", "trade"])
            other = next(fact for fact in facts if fact["correction_kind"] == "detection"
                         and fact["original"]["output_json"]["value"]["killer"] == avenger)
            decide(other, decision="reject")
            self.assertEqual(shown()[1], ["kill"])


class ReviewPageTests(unittest.TestCase):
    def test_editing_a_kill_starts_from_a_correction_that_changed_only_its_label(self):
        for name, field in (("detection", "label"), ("observation", "kind")):
            with self.subTest(name), _map_with_kills([(5_000, "Alfajer", "nataNk")]) as (service, game_id, _round):
                item, = service.review_list(map_game_id=game_id)
                fact = next(row for row in item.competing_facts if row["correction_kind"] == name)
                service.apply_correction(
                    correction_kind=name, map_game_id=game_id, target_id=fact["target_id"], replacement={"decision": "edit", field: "objective"},
                    reason="It was the spike.", author="analyst", review_item_key=fact["review_item_key"])
                kill = service.review_list(map_game_id=game_id, include_resolved=True)[0].competing_facts[0]
                self.assertEqual(kill.get("current", kill["original"])["kind"], "objective")

    def test_editing_a_killfeed_row_without_a_kill_starts_from_its_correction(self):
        for changes, value in (({"label": "objective"}, {}),
                               ({"output_json": {"value": {"killer": "Alfajer", "victim": "Filu"}}}, {"killer": "Alfajer", "victim": "Filu"})):
            with self.subTest(changes), _map_with_kills([(5_000, "Alfajer", "nataNk")]) as (service, game_id, _round):
                with service.store.session() as session:
                    session.delete(session.scalars(select(Observation)).one())
                item, = service.review_list(map_game_id=game_id)
                self.assertNotIn("current", item.competing_facts[0])
                service.apply_correction(
                    correction_kind="detection", map_game_id=game_id, target_id=item.target_id, replacement={"decision": "edit", **changes},
                    reason="Seen on the recording.", author="analyst", review_item_key=item.key)
                fact, = service.review_list(map_game_id=game_id, include_resolved=True)[0].competing_facts
                self.assertEqual((fact["current"]["label"], fact["current"]["output_json"]["value"]), (changes.get("label", "kill"), value))
                self.assertEqual(fact["original"], item.competing_facts[0]["original"])

    def test_a_map_that_was_not_read_to_its_end_is_not_told_as_a_video_that_did_not_open(self):
        stopped = lambda _root, _source: mock.patch(
            "wayfinder.extraction.vision.visit_selective", side_effect=OSError("the decoder stopped")).start()
        with analyzed(rows=((8, 12),), patches=(stopped,)) as (service, _batch, _report):
            said = [item.message for item in review_list(service) if item.kind == "vision_coverage"]
            self.assertEqual(len([item for item in review_list(service) if item.kind == "vision_coverage"]), 1)
        self.assertTrue(said)
        self.assertIn("The app could not finish reading this map, so kills, plants, defuses and abilities may be missing", said[0])
        self.assertIn("Run it again.", said[0])
        self.assertNotIn("could not open the video", " ".join(said))


if __name__ == "__main__":
    unittest.main()
