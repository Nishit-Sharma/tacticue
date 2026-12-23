"""Saved results are found by the version of the readers, not by the text of their source files."""
from __future__ import annotations

import hashlib
import json
import unittest
from unittest import mock

from sqlalchemy import select

from backend import workflow
from tests.recognized_video import LEAGUE, TYPES, unlisted_app
from tests.test_scoreboard_rounds import COLORS, board, play
from wayfinder import artifacts, reader_version
from wayfinder.domain import StageRun
from wayfinder.extraction import vision
from wayfinder.game_state import reconstruct_game_state
from wayfinder.scoreboard_rounds import read_timeline

OLD = {name: hashlib.sha256(name.encode()).hexdigest() for name in (
    "scoreboard", "layout_recognition", "contract", "abilities", "killfeed", "champions_killfeed")}


def vision_input(**changed):
    files = {**OLD, **changed}
    return {"source_sha256": "a" * 64, "contract_hash": files["contract"],
            "detector_hashes": {name: files[name] for name in ("abilities", "killfeed")},
            "template_hashes": {"killfeed_reader": files["killfeed"], "runtime_manifest": "b" * 64}}


class VersionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(reader_version.LAST_RELEASE, OLD, clear=True))

    def test_a_number_says_who_read_a_result(self):
        with mock.patch.object(reader_version, "READER_VERSION", 3):
            self.assertEqual([reader_version.read_by({"reader_version": number}) for number in (2, 3, 4)],
                             ["older", "current", "newer"])

    def test_a_number_this_app_does_not_know_is_newer(self):
        for number in (2, 99, "2", "3-beta", 1.5, None, -1, [2]):
            with self.subTest(number=number):
                self.assertEqual(reader_version.read_by({**vision_input(), "reader_version": number}), "newer")

    def test_the_hashes_of_the_last_release_count_as_version_1(self):
        champions = {**vision_input(), "template_hashes": {"killfeed_reader": OLD["champions_killfeed"],
                                                           "killfeed_base": OLD["killfeed"]}}
        for saved in (vision_input(), champions, {"reader_sha256": OLD["scoreboard"]},
                      {"reader_sha256": OLD["scoreboard"], "rule_sha256": OLD["layout_recognition"]}):
            with self.subTest(saved=saved):
                self.assertEqual(reader_version.read_by(saved), "current")
                with mock.patch.object(reader_version, "READER_VERSION", 2):
                    self.assertEqual(reader_version.read_by(saved), "older")

    def test_any_other_hash_counts_as_older(self):
        other = "f" * 64
        for saved in (vision_input(contract=other), vision_input(abilities=other), vision_input(killfeed=other),
                      {"reader_sha256": other}, {"reader_sha256": OLD["scoreboard"], "rule_sha256": other},
                      {**vision_input(), "detector_hashes": {"unknown": other}}, {}):
            with self.subTest(saved=saved):
                self.assertEqual(reader_version.read_by(saved), "older")

    def test_a_score_or_time_that_only_a_message_names_is_a_reading(self):
        """The rounds of a map that ends with two readings of one score: neither is saved, and only the message has them."""
        last = max(row.timestamp_ms for row in play(0, (0, 0, 1)))

        def state(*scores):
            rows = [row for row in play(0, (0, 0, 1)) if row.round_number != 3 or row.timer_seconds is not None]
            rows += [board(last / 1_000 + number, 3, scores[number >= 8], None) for number in range(16)]
            timeline = read_timeline(rows, start_ms=0, end_ms=rows[-1].timestamp_ms + 1_000, side_colors=COLORS,
                                     resolve_team={"AAA": "alpha", "BBB": "beta"}.get, match_teams=("alpha", "beta"),
                                     target="alpha")
            return reconstruct_game_state(timeline.intervals, timeline.signals, gaps=timeline.gaps).to_dict()

        first, second = state((2, 1), (3, 0)), state((3, 0), (2, 1))
        self.assertIn("winner_not_shown", json.dumps(first))
        self.assertTrue(reader_version.same_readings(first, state((2, 1), (3, 0))))
        self.assertFalse(reader_version.same_readings(first, second))
        said = lambda message: [{"code": "winner_not_shown", "message": message}]
        self.assertTrue(reader_version.same_readings(said("Read as 3:0 at 0:12."), said("At last 3:0, seen at 0:12, was read")))
        self.assertFalse(reader_version.same_readings(said("Read as 3:0 at 0:12."), said("Read as 3:0 at 0:13.")))

    def test_the_reason_of_a_sample_is_a_reading(self):
        rows = [[{"timestamp_ms": 1, "coverage": "unreadable", "reason": reason}] for reason in (
            vision.KILLFEED_UNREADABLE, vision.NO_ABILITY_READER)]
        self.assertFalse(reader_version.same_readings(*rows))

    def test_words_are_no_readings_but_codes_and_times_are(self):
        gap = {"code": "round_not_shown", "message": "The round is not shown.", "start_ms": 1, "round_number": 2}
        saved = {"rounds": [{"number": 2, "winner": None, "critical_ambiguities": [gap]}]}
        for change, same in (({"message": "Not on screen."}, True), ({"code": "side_not_shown"}, False),
                             ({"start_ms": 2}, False)):
            new = {"rounds": [{**saved["rounds"][0], "critical_ambiguities": [{**gap, **change}]}]}
            with self.subTest(change=change):
                self.assertEqual(reader_version.same_readings(saved, new), same)


class SavedScoreboardTests(unittest.TestCase):
    """The keys of the scoreboard and of its place on screen."""

    STAGES = ("scoreboard_layout", "scoreboard_readings")

    def setUp(self):
        self.built = self.enterContext(unlisted_app(regions=TYPES[LEAGUE]))
        self.reads = []
        for name in ("recognize_layout", "read_scoreboard"):
            real = getattr(workflow, name)
            self.enterContext(mock.patch.object(workflow, name, lambda *args, _name=name, _real=real, **options: (
                self.reads.append(_name), _real(*args, **options))[1]))

    def saved(self):
        with self.built.store.session() as session:
            return [(run.stage_key, run.idempotency_key, dict(run.input_json)) for run in session.scalars(
                select(StageRun).where(StageRun.stage_key.in_((*self.STAGES, "broadcast_index"))).order_by(StageRun.id))]

    def save_as_the_last_release(self, files):
        """Give both results the hashes and the keys they had before versions."""
        with self.built.store.session() as session:
            for run in session.scalars(select(StageRun).where(StageRun.stage_key.in_(self.STAGES))):
                inputs = {key: value for key, value in run.input_json.items() if key != "reader_version"}
                inputs["reader_sha256"] = files["scoreboard"]
                if run.stage_key == "scoreboard_layout":
                    inputs["rule_sha256"] = files["layout_recognition"]
                run.input_json = inputs
                keyed = {key: value for key, value in inputs.items() if key != "source_id"}
                run.idempotency_key = (f"{run.stage_key.replace('_', '-')}:"
                                       + hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest())

    def test_a_comment_in_a_reader_reads_nothing_again(self):
        self.built.analysis()
        saved, self.reads[:] = self.saved(), []
        real = artifacts.file_sha256
        edited = lambda path: "e" * 64 if str(path).endswith(("scoreboard.py", "layout_recognition.py")) else real(path)
        with mock.patch.object(workflow, "file_sha256", edited):
            self.built.analysis()
        self.assertEqual((self.reads, self.saved()), ([], saved))

    def test_a_result_of_the_last_release_is_used_and_any_other_is_read_again(self):
        self.built.analysis()
        for files, reads in ((OLD, []), ({**OLD, "scoreboard": "f" * 64}, ["recognize_layout", "read_scoreboard"])):
            with self.subTest(reads=reads), mock.patch.dict(reader_version.LAST_RELEASE, OLD, clear=True):
                self.save_as_the_last_release(files)
                before, self.reads[:] = self.saved(), []
                self.built.analysis()
                self.assertEqual(self.reads, reads)
                self.assertEqual([row for row in self.saved() if row in before], before)
                self.assertEqual(len([row for row in self.saved() if row[0] in self.STAGES]), 2 + len(reads))

    def test_a_raised_version_reads_again(self):
        self.built.analysis()
        self.reads.clear()
        with mock.patch.object(reader_version, "READER_VERSION", 2):
            self.built.analysis()
        self.assertEqual(self.reads, ["recognize_layout", "read_scoreboard"])


if __name__ == "__main__":
    unittest.main()
