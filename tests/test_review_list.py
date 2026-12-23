import importlib
import os
import random
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from backend.workflow import _actionable_map_ambiguity, _actionable_round_ambiguity
from tests.test_vision_workflow import NOT_READ, _coverage_row, _map_with_coverage
from wayfinder.domain import Detection, MapGame, Observation, RawSample, Round, Segment, Series, Source, StateInterval
from wayfinder.review import ReviewService, coverage_spans
from wayfinder.review_text import CHECK_FIRST, coverage_text
from wayfinder.store import WayfinderStore

UNREADABLE = "killfeed ROI or OCR unreadable"
UNREADABLE_TEXT = "The app could not read the killfeed here, so kills may be missing."
NO_READER_TEXT = "The app had no text reader for the killfeed here, so kills may be missing."
MACHINE_READ = "The app read this round itself. Correct it in the report of its team, under “Rounds read by the app”."


def _main():
    """The app, without opening the default database: another test process may be creating it."""
    if "backend.main" not in sys.modules:
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                "WAYFINDER_DB_PATH": str(Path(directory) / "app.sqlite3"),
                "WAYFINDER_ARTIFACTS_PATH": str(Path(directory) / "artifacts")}):
            importlib.import_module("backend.main")
    return sys.modules["backend.main"]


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
    def decide(self, service, game_id, fact, decision, **changes):
        return service.apply_correction(
            correction_kind=fact["correction_kind"], map_game_id=game_id, target_id=fact["target_id"],
            replacement={"decision": decision, **changes}, reason="Checked in the clip.", author="analyst",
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
            main = _main()
            with patch.object(main, "store", service.store):
                shown = main.workflow_review(map_game_id=game_id)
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

    def test_a_kill_shows_what_was_already_decided_about_its_detection(self):
        trade = {"traded_victim": "nataNk", "traded_player": "Alfajer", "trader": "baddyG"}
        first_read = "Alfajer killed nataNk, round 4, 0:05"
        cases = (
            ("accept", {}, first_read, "was already accepted.", "was already accepted."),
            ("reject", {}, first_read, "was already rejected, so the report leaves this kill out.",
             "was already rejected, so the report leaves this trade out."),
            ("edit", {"output_json": {"value": {"killer": "Alfajer", "victim": "Filu"}}},
             "Alfajer killed Filu, round 4, 0:05",
             "was already corrected. The title shows the corrected version.",
             "was already corrected. The names here may be out of date."),
        )
        for decision, changes, title, note, trade_note in cases:
            with self.subTest(decision), _map_with_kills(
                    [(5_000, "Alfajer", "nataNk", ("trade", 6_000, trade))]) as (service, game_id, _round):
                before, _trade = service.review_list(map_game_id=game_id)
                self.assertEqual((before.message, before.note, [fact["decision"] for fact in before.competing_facts]),
                                 (first_read, None, [None, None]))
                saved = self.decide(service, game_id, before.competing_facts[1], decision, **changes)
                item, traded = service.review_list(map_game_id=game_id)
                self.assertEqual((item.key, item.message, item.critical), (before.key, title, True))
                self.assertEqual(item.note, f"The killfeed row behind this kill {note}")
                self.assertEqual(traded.note, f"The killfeed row behind this trade {trade_note}")
                self.assertEqual("leaves it out either way" in item.effect, decision == "reject")
                kill, row = item.competing_facts
                self.assertEqual([(fact["decision"], fact["resolved_by_correction_id"]) for fact in (kill, row)],
                                 [(None, None), (decision, saved.id)])
                # What the app first read stays, and editing the kill starts from the corrected names.
                self.assertEqual([fact["original"] for fact in (kill, row)],
                                 [fact["original"] for fact in before.competing_facts])
                self.assertEqual("current" in kill, decision == "edit")
                if decision == "edit":
                    self.decide(service, game_id, kill, "edit", value_json=kill["current"]["value_json"])
                    settled = service.review_list(map_game_id=game_id, include_resolved=True)[0]
                    self.assertEqual((settled.message, settled.resolved), (title, True))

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


class NoticeTests(unittest.TestCase):
    def test_no_notice_says_both_that_it_cannot_be_settled_and_that_it_changes_something(self):
        open_rounds = [_actionable_round_ambiguity({"code": code, "message": message, "start_ms": 5_000, "end_ms": 5_001}, 1)
                       for code, message in (("missing_live_start", "Live start is not corroborated."),
                                             ("lost_game_state", "replay_transition interrupts official live-play evidence."))]
        for machine_read, expected in (
            (True, [(MACHINE_READ, "Not counted in the report.", choices, None) for choices in (1, 0)]),
            (False, [(None, "Updates this map and its report.", 1, CHECK_FIRST),
                     (None, "Holds this map back until it is settled.", 0, None)]),
        ):
            metadata = {"critical_ambiguities": open_rounds, **({"machine_read": True} if machine_read else {})}
            with self.subTest(machine_read), _map_with_kills([], round_metadata=metadata) as (service, game_id, round_id):
                items = [item for item in service.review_list(map_game_id=game_id) if item.round_id == round_id]
                self.assertEqual([(item.not_correctable, item.effect, len(item.competing_facts),
                                   next((row.get("observation") for row in item.source_evidence), None))
                                  for item in items], expected)
                self.assertEqual([item.message for item in items],
                                 ["The moment this round went live is not confirmed.",
                                  "The live game was off screen during this round (replay transition)."])
                self.assertEqual([item.critical for item in items], [not machine_read] * 2)

    def test_the_notice_about_rounds_the_app_read_says_where_to_correct_them(self):
        row = _actionable_map_ambiguity({"code": "machine_read_rounds", "message": "The app read these rounds.",
                                         "start_ms": 0, "end_ms": 1})
        with _map_with_coverage((), {"critical_ambiguities": [row]}) as (store, game_id):
            item, = ReviewService(store).review_list(map_game_id=game_id)
            self.assertIn("Correct them in the report", item.not_correctable)
            self.assertEqual((item.effect, item.source_evidence, item.critical), ("Not counted in the report.", (), False))

    def test_every_reason_a_reader_saves_has_plain_words_and_an_unknown_one_is_kept(self):
        def text(reason, lane="killfeed", coverage="unreadable"):
            return coverage_text(_coverage_row(0, lane, coverage, reason))

        self.assertEqual(text("no canonical live Round owner", coverage="non_live"),
                         "No round was live here, so the app did not read the killfeed.")
        self.assertEqual(text("reviewed objective ROI sampled", "objective", "hidden"),
                         "The spike was not on screen here, so plants and defuses may be missing.")
        self.assertEqual(text("selective vision decode failed closed: no such file"),
                         "The app could not finish reading this map, so kills, plants, defuses and abilities may be missing. "
                         "Run it again. If it says the same, check that the video plays to the end, or get it again. "
                         "Saved reason: no such file")
        self.assertEqual(text("reviewed layout or map revision is unavailable: no file"),
                         "The app could not prepare this map, so it did not read the killfeed and kills may be missing. "
                         "Saved reason: no file")
        self.assertEqual(text("something new"), f"{UNREADABLE_TEXT} Saved reason: something new")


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
                ("killfeed", UNREADABLE_TEXT, 0, 5_401, 10),
                ("objective", "The app does not know this broadcast layout, so it did not read the spike here "
                 "and plants and defuses may be missing.", 0, 2_401, 5),
                ("round_ownership", "Picture saved so that a person can check which round it belongs to.", 0, 1, 1),
                ("round_ownership", "Picture saved so that a person can check which round it belongs to.", 600, 601, 1),
                ("killfeed", UNREADABLE_TEXT, 6_600, 8_404, 4),
                ("killfeed", NO_READER_TEXT, 9_004, 9_606, 2),
                ("killfeed", NO_READER_TEXT, 11_400, 12_601, 3),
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
