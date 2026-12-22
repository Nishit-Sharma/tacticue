import random
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from backend.main import workflow_review
from tests.test_vision_workflow import NOT_READ, _coverage_row, _map_with_coverage
from wayfinder.domain import Detection, MapGame, Observation, RawSample, Round, Segment, Series, Source, StateInterval
from wayfinder.review import ReviewService, coverage_spans
from wayfinder.store import WayfinderStore

UNREADABLE = "killfeed ROI or OCR unreadable"


@contextmanager
def _map_with_kills(kills, *, round_number=4, round_metadata=None):
    """Save a map with one Round. Each kill is (time, killer, victim, other observations as (kind, time, value))."""
    with tempfile.TemporaryDirectory() as directory:
        store = WayfinderStore(Path(directory) / "wayfinder.sqlite3")
        with store.session() as session:
            segment = Segment(source=Source(kind="local_file", locator="match.mp4", content_sha256="a" * 64),
                              start_ms=0, end_ms=9_000_000)
            game = MapGame(series=Series(segment=segment, target_team="Fnatic", opponent="MKOI"), ordinal=1,
                           official_map="Ascent", completed=True, metadata_json={"meta_window_id": "window-a"})
            # The Round's row id is not its number.
            for number in (90, round_number):
                round_ = Round(map_game=game, number=number, setup_start_ms=0, live_start_ms=1_000,
                               resolution_ms=8_000_000, metadata_json=round_metadata or {})
                session.add(round_)
                session.flush()
            interval = StateInterval(segment=segment, round=round_, start_ms=1_000, end_ms=8_000_000,
                                     broadcast_state="live_observer_feed", game_state="official_round")
            for time_ms, killer, victim, *others in kills:
                value = {"killer": killer, "victim": victim}
                detection = Detection(
                    raw_sample=RawSample(state_interval=interval, timestamp_ms=time_ms, payload_json={"coverage": "visible"}),
                    detector_key="killfeed-roi@1.0", label="kill", detector_confidence=0.9,
                    output_json={"fact_id": f"fact-{time_ms}", "value": value})
                rows = [("kill", time_ms, value), *others]
                session.add_all([detection, *(Observation(
                    detection=detection, kind=kind, source_timestamp_ms=start_ms,
                    value_json={"value": row, "end_ms": start_ms + 4_000}) for kind, start_ms, row in rows)])
                session.flush()
            game_id, round_id = game.id, round_.id
        try:
            yield ReviewService(store), game_id, round_id
        finally:
            store.close()


class KillTests(unittest.TestCase):
    def decide(self, service, game_id, fact, decision):
        return service.apply_correction(
            correction_kind=fact["correction_kind"], map_game_id=game_id, target_id=fact["target_id"],
            replacement={"decision": decision}, reason="Checked in the clip.", author="analyst",
            review_item_key=fact["review_item_key"])

    def test_a_kill_is_one_item_with_everything_both_entries_had(self):
        with _map_with_kills([(487_900, "Alfajer", "nataNk")]) as (service, game_id, _round):
            detection, kill = service.review_items(map_game_id=game_id)
            item, = service.review_list(map_game_id=game_id)
            self.assertEqual((item.key, item.keys, item.critical), (kill.key, (kill.key, detection.key), True))
            self.assertEqual([fact["original"] for fact in item.competing_facts],
                             [kill.competing_facts[0]["original"], detection.competing_facts[0]["original"]])
            self.assertEqual({row["id"] for row in item.source_evidence},
                             {row["id"] for row in (*kill.source_evidence, *detection.source_evidence)})
            with patch("backend.main.store", service.store):
                shown = workflow_review(map_game_id=game_id)
            self.assertEqual([(row["key"], row["keys"], row["round_number"]) for row in shown["items"]],
                             [(kill.key, [kill.key, detection.key], 4)])
            self.assertEqual(shown["critical_count"], 1)

    def test_a_correction_can_name_either_entry_and_the_kill_is_settled_by_the_one_that_blocks(self):
        for names in (("detection",), ("observation",), ("detection", "observation")):
            with self.subTest(names), _map_with_kills([(5_000, "Boaster", "flyuh")]) as (service, game_id, _round):
                item, = service.review_list(map_game_id=game_id)
                for name in names:
                    fact = next(row for row in item.competing_facts if row["correction_kind"] == name)
                    self.assertIn(fact["review_item_key"], item.keys)
                    saved = self.decide(service, game_id, fact, "accept")
                    self.assertEqual(saved.review_item_key, fact["review_item_key"])
                settled = "observation" in names
                blocking = service.readiness(game_id).blocking_review_item_keys
                self.assertEqual(item.key in blocking, not settled)
                self.assertEqual([row.key for row in service.review_list(map_game_id=game_id)], [] if settled else [item.key])
                everything = service.review_list(map_game_id=game_id, include_resolved=True)
                self.assertEqual([row.key for row in everything], [item.key])

    def test_a_title_names_who_took_part_the_round_and_the_time(self):
        trade = {"traded_victim": "nataNk", "traded_player": "Alfajer", "trader": "baddyG"}
        kills = [
            (487_900, "Alfajer", "nataNk", ("trade", 489_100, trade)),
            (600_000, None, "Filu"),
            (601_000, "trader", " "),
            (4_087_000, 7, None),
        ]
        expected = [
            "Alfajer killed nataNk, round 4, 8:07",
            "Trade: baddyG killed Alfajer, who had killed nataNk, round 4, 8:09",
            "Someone (name unread) killed Filu, round 4, 10:00",
            "trader killed someone (name unread), round 4, 10:01",
            "Someone (name unread) killed someone (name unread), round 4, 1:08:07",
        ]
        for metadata in ({}, {"machine_read": True}):
            with self.subTest(metadata), _map_with_kills(kills, round_metadata=metadata) as (service, game_id, _round):
                items = service.review_list(map_game_id=game_id)
                self.assertEqual([item.message for item in items], expected)
                self.assertEqual((items[1].start_ms, items[1].end_ms), (489_100, 493_100))

    def test_a_title_uses_the_corrected_round_number(self):
        with _map_with_kills([(5_000, "Boaster", "flyuh")]) as (service, game_id, round_id):
            service.apply_correction(correction_kind="round", map_game_id=game_id, target_id=round_id,
                                     replacement={"number": 5}, reason="Counted again.", author="analyst")
            item, = service.review_list(map_game_id=game_id)
            self.assertEqual((item.message, item.round_number), ("Boaster killed flyuh, round 5, 0:05", 5))


class SpanTests(unittest.TestCase):
    def test_unreadable_frames_are_listed_as_spans_with_their_frames(self):
        def frames(times, reason=UNREADABLE, lane="killfeed", coverage="unreadable"):
            return [_coverage_row(time_ms, lane, coverage, reason) for time_ms in times]

        rows = sorted((
            *frames(range(0, 6_000, 600)),
            *frames((6_000,), "reviewed killfeed ROI sampled", coverage="visible"),
            *frames(range(6_600, 9_000, 601)),
            *frames((9_004, 9_605), "roster OCR unavailable"),
            # Two samples are missing here.
            *frames(range(11_400, 12_700, 600), "roster OCR unavailable"),
            *frames(range(0, 3_000, 600), "no unique reviewed layout match", "objective", "unknown_layout"),
            *(_coverage_row(time_ms, "round_ownership", "visible", "look", review_candidate=True) for time_ms in (0, 600)),
        ), key=lambda row: (row["timestamp_ms"], row["lane"]))
        with _map_with_coverage(rows) as (store, game_id):
            service = ReviewService(store)
            items = [item for item in service.review_list(map_game_id=game_id) if item.code not in NOT_READ]
            self.assertEqual([(item.code, item.message, item.start_ms, item.end_ms, item.frame_count) for item in items], [
                ("killfeed", UNREADABLE, 0, 5_401, 10),
                ("objective", "no unique reviewed layout match", 0, 2_401, 5),
                ("round_ownership", "look", 0, 1, 1),
                ("round_ownership", "look", 600, 601, 1),
                ("killfeed", UNREADABLE, 6_600, 8_404, 4),
                ("killfeed", "roster OCR unavailable", 9_004, 9_606, 2),
                ("killfeed", "roster OCR unavailable", 11_400, 12_601, 3),
            ])
            self.assertEqual([bool(item.not_correctable) for item in items], [item.code != "round_ownership" for item in items])
            self.assertEqual(service.readiness(game_id).blocking_review_item_keys, ())

    def test_a_row_that_already_holds_several_frames_counts_them_all(self):
        rows = [{**_coverage_row(start_ms, "killfeed", "unreadable", UNREADABLE), "end_ms": end_ms}
                for start_ms, end_ms in ((0, 5_001), (5_100, 9_901), (12_000, 12_001))]
        spans = coverage_spans(rows)
        self.assertEqual([(len(span), frames) for span, frames in spans], [(2, 51 + 49), (1, 1)])

    def test_spans_hold_exactly_the_saved_frames_and_break_only_where_something_changed(self):
        for seed in range(300):
            rng = random.Random(seed)
            step, time_ms, rows, joined = rng.choice((200, 600, 1_700)), 0, [], []
            before = dict.fromkeys(("killfeed", "objective"))
            for _ in range(40):
                gap = not rows or rng.random() < 0.15
                time_ms += step * rng.randint(2, 9) if gap else step + rng.randint(-20, 20)
                for lane in before:
                    says = rng.choice((("visible", "read"), ("unreadable", "a"), ("unreadable", "a"), ("unreadable", ["b"])))
                    joined.append(not gap and says == before[lane])
                    before[lane] = says
                    rows.append(_coverage_row(time_ms, lane, *says))
            with self.subTest(seed):
                spans = coverage_spans(rows)
                self.assertCountEqual([id(row) for span, _frames in spans for row in span], [id(row) for row in rows])
                self.assertEqual([frames for _span, frames in spans], [len(span) for span, _frames in spans])
                starts = {id(span[0]) for span, _frames in spans}
                self.assertEqual([id(row) not in starts for row in rows], joined)


if __name__ == "__main__":
    unittest.main()
