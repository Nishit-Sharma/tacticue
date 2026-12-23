"""Analyzing a recording again replaces its unreviewed Rounds as a whole, and nothing a person saved."""
from __future__ import annotations

import json
import os
import random
import unittest
from contextlib import contextmanager
from unittest import mock

from sqlalchemy import func, select

from backend import workflow
from backend.report import Report
from tests.scoreboard_video import KILL_ROWS, app, board_at, layout_file, recognize
from tests.test_end_to_end import _reviewed_manifest
from wayfinder import domain
from wayfinder.domain import (
    Detection,
    GroundTruthCorrection,
    MapGame,
    Observation,
    RawSample,
    Round,
    Segment,
    StageRun,
    StateInterval,
)
from wayfinder.extraction.automatic_broadcast import AutomaticCandidateStream
from wayfinder.extraction.broadcast_signals import BroadcastSample
from wayfinder.extraction.hud import HUDSignal
from wayfinder.indexer import IndexSample
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


def other_winner(second):
    shown = board_at(second)
    if shown is None:
        return None
    number, score, clock = shown
    return number, {(0, 1): (1, 0), (1, 1): (2, 0)}.get(score, score), clock


# What each version of the scoreboard reader sees, and the rounds it must give: number, live start, end, winner.
READERS = {
    "plain": ({}, [(1, 6, 14, "fnatic"), (2, 22, 30, "koi")]),
    # The same kills in other rounds: the same facts have to be saved again for the new rounds.
    "other winner": ({"board": other_winner}, [(1, 6, 14, "koi"), (2, 22, 30, "koi")]),
    "hidden start": ({"hidden": ((4, 7.5),)}, [(1, None, 14, "fnatic"), (2, 22, 30, "koi")]),
    # The map starts later, so it also gets another key.
    "late": ({"hidden": ((0, 19),)}, [(2, 22, 30, "koi")]),
    # The plain reader on a run where macOS fails to read the text of some frames.
    "failed text": ({"failed": ((5, 15),)}, [(1, None, None, "fnatic"), (2, 22, 30, "koi")]),
}
KILLS = {"failed text": {2: 1}, "plain": {1: 1, 2: 1}, "other winner": {1: 1, 2: 1}, "hidden start": {1: 1, 2: 1}, "late": {2: 1}}
SAVED = (Segment, domain.Series, MapGame, Round, StateInterval, RawSample, Detection, Observation)


class Crash(BaseException):
    """The process is gone: nothing may catch this, and a running stage stays marked as running."""


class Recording:
    """One generated recording that is read once per reader."""

    def __init__(self, built, memo):
        self.built, self.stores, self.memo, self.reader = built, 0, memo, "plain"

    def start(self):
        built, self.stores = self.built, self.stores + 1
        built.store.close()
        built.store = WayfinderStore(built.root / f"{self.stores}.sqlite3")

    def remember(self, name, real, key):
        def call(*args, **kwargs):
            value = (name, *key(*args, **kwargs))
            if value not in self.memo:
                self.memo[value] = real(*args, **kwargs)
            return self.memo[value]
        return call

    @contextmanager
    def reading(self, reader):
        self.reader, self.built.recognize = self.will_see(reader), recognize(KILL_ROWS, **READERS[reader][0])
        with mock.patch.object(workflow, "SCOREBOARD_READER_VERSION", f"scoreboard@{'plain' if reader == 'failed text' else reader}"):
            yield

    def analyze(self, reader="plain"):
        with self.reading(reader):
            return self.built.run()["sources"][0]

    def analyze_as_the_old_code(self):
        """Save the map the way the code before the scoreboard reader did: found, with no rounds."""

        def samples(_stream):
            for second in range(36):
                hud = HUDSignal(second * 1_000, overlay_present=True, confidence=1.0)
                yield IndexSample(BroadcastSample(second * 1_000, hud=hud, observer_feed=second > 1, confidence=1.0))

        self.reader = "old code"
        layout_file(self.built.layouts, self.built.digest, cells=False)
        try:
            with mock.patch.object(AutomaticCandidateStream, "__iter__", samples):
                source = self.built.run()["sources"][0]
            with self.built.store.session() as session:
                for game in session.scalars(select(MapGame)):
                    game.metadata_json = {key: value for key, value in game.metadata_json.items() if key != "machine_state"}
            return source
        finally:
            layout_file(self.built.layouts, self.built.digest)

    def crash(self, reader, sessions):
        """Analyze until the database has been opened this many times. Return whether that stopped it."""
        opened, real = 0, WayfinderStore.session

        def session(store):
            nonlocal opened
            opened += 1
            if opened > sessions:
                raise Crash
            return real(store)

        with mock.patch.object(WayfinderStore, "session", session):
            try:
                self.analyze(reader)
            except Crash:
                return True
        return False

    def games(self):
        with self.built.store.session() as session:
            return list(session.scalars(select(MapGame.id).order_by(MapGame.id)))

    def rounds(self):
        with self.built.store.session() as session:
            return [(row.number, row.live_start_ms, row.resolution_ms, row.winner)
                    for row in session.scalars(select(Round).order_by(Round.number))]

    def kills(self):
        with self.built.store.session() as session:
            return dict(session.execute(
                select(Round.number, func.count()).select_from(Observation).join(Detection).join(RawSample)
                .join(StateInterval).join(Round).group_by(Round.number)).tuples().all())

    def rows(self, *, rebuilt_reports=True):
        """Everything saved about maps, with the stages that belong to one."""
        with self.built.store.session() as session:
            stages = list(session.scalars(select(StageRun.input_json).where(StageRun.map_game_id.is_not(None))))
            return [session.scalar(select(func.count()).select_from(model)) for model in SAVED] + [
                sum(rebuilt_reports or "correction_id" not in (inputs or {}) for inputs in stages)]

    def published(self):
        with self.built.store.session() as session:
            return session.scalar(select(domain.SourcePublication.result_artifact_id))

    def will_see(self, reader):
        """The reader whose rounds an analysis gives. A full reading is saved, so later text failures do not touch it."""
        if reader != "failed text":
            return reader
        with self.built.store.session() as session:
            read = [row.input_json["reader"] for row in session.scalars(select(StageRun).where(
                StageRun.stage_key == "scoreboard_readings", StageRun.status == "completed"))]
        return "plain" if "scoreboard@plain" in read else reader

    def corrections(self):
        with self.built.store.session() as session:
            return [(row.id, row.map_game_id, row.target_type, row.target_id, dict(row.replacement_json))
                    for row in session.scalars(select(GroundTruthCorrection).order_by(GroundTruthCorrection.id))]

    def correct(self, number):
        game_id, = self.games()
        earlier = [row[0] for row in self.corrections() if "map_revision" in row[4]]
        self.built.service().apply_correction(
            correction_kind="map_revision", map_game_id=game_id, target_id=game_id,
            replacement={"map_revision": f"revision-{number}"} if number else {"official_map": "Bind"},
            # The same fact changed again takes the place of the earlier correction, as the app asks for.
            supersedes_id=earlier[-1] if number and earlier else None,
            reason="checked on the recording", author="analyst",
        )


class ReanalysisCase(unittest.TestCase):
    # What the readers saw, for all tests of a process: the recording is the same in each.
    seen = {}

    def setUp(self):
        self.recording = recording = Recording(self.enterContext(app()), self.seen)
        for name, key in (
            ("read_scoreboard", lambda *_args, **_kwargs: (recording.reader,)),
            ("extract_vision_candidate", lambda *_args, **kwargs: (recording.reader, kwargs["game_id"], kwargs["candidate"])),
        ):
            self.enterContext(mock.patch.object(workflow, name, recording.remember(name, getattr(workflow, name), key)))
        self.recording.start()

    def matches(self, reader):
        expected = READERS[reader][1]
        saved = self.recording.rounds()
        return len(saved) == len(expected) and all(
            number == row[0] and winner == row[3] and all(
                (seen is None) == (want is None) and (want is None or abs(seen - want * 1_000) <= 250)
                for seen, want in zip(row[1:3], (live, end)))
            for (number, live, end, winner), row in zip(expected, saved))

    def assert_finished(self, source, reader):
        self.assertEqual(source["status"], "completed", source["error"])
        self.assertEqual(len(self.recording.games()), 1)
        self.assertTrue(self.matches(reader), (reader, self.recording.rounds()))
        self.assertEqual(self.recording.kills(), KILLS[reader])
        if not self.recording.corrections():
            rounds = source["result"]["analysis"]["machine_read_rounds"]
            self.assertEqual({row["number"]: len(row["observations"]) for row in rounds if row["observations"]}, KILLS[reader])
            unknowns = self.recording.built.dossier()["unknowns"]
            self.assertFalse([text for text in unknowns if "Source analysis is incomplete" in text or "is unknown: its" in text])
            game_id, = self.recording.games()
            built = self.recording.built
            shown = [row for row in ReviewService(built.store, built.artifacts).review_items(map_game_id=game_id)
                     if row.kind == "vision_observation"]
            self.assertEqual(len(shown), len(KILLS[reader]))


class ReanalysisTests(ReanalysisCase):
    def test_a_map_the_old_code_saved_without_rounds_gets_them(self):
        old = self.recording.analyze_as_the_old_code()
        self.assertEqual((old["error"], len(self.recording.games()), self.recording.rounds()), (None, 1, []))
        self.assert_finished(self.recording.analyze(), "plain")
        rows = self.recording.rows()
        self.assertEqual(rows[0], 1)
        self.assertNotIn("does not know where the scoreboard is", " ".join(self.recording.built.dossier()["unknowns"]))
        self.assert_finished(self.recording.analyze(), "plain")
        self.assertEqual(self.recording.rows(), rows)

    def test_a_changed_reader_replaces_the_rounds_and_a_return_to_the_first_one_does_too(self):
        for reader in ("plain", "other winner", "late", "plain", "hidden start", "plain"):
            with self.subTest(reader=reader):
                self.assert_finished(self.recording.analyze(reader), reader)
                rows = self.recording.rows()
                self.assert_finished(self.recording.analyze(reader), reader)
                self.assertEqual(self.recording.rows(), rows)

    def test_a_leftover_map_from_an_earlier_version_is_removed(self):
        # The earlier code kept the empty map and added a second one for the rounds.
        self.recording.analyze_as_the_old_code()
        with mock.patch.object(workflow, "_scope_games", return_value=[]):
            self.recording.analyze()
        self.assertEqual(len(self.recording.games()), 2)
        self.assert_finished(self.recording.analyze(), "plain")

    def test_the_earlier_report_is_served_until_the_new_analysis_is_finished(self):
        published, seen = self.recording.published, set()
        for sessions in range(1, 200, 6):
            with self.subTest(stopped_after=sessions):
                self.recording.start()
                self.recording.analyze()
                before, first = self.recording.built.dossier(), published()
                stopped = self.recording.crash("late", sessions)
                shown, finished = self.recording.built.dossier(), published() != first
                self.assertEqual([row["round_number"] for row in before["machine_read_rounds"]["rounds"]], [1, 2])
                if finished:
                    self.assertEqual([row["round_number"] for row in shown["machine_read_rounds"]["rounds"]], [2])
                    shown = {**shown, "machine_read_rounds": before["machine_read_rounds"]}
                self.assertEqual(shown, before)
                seen.add(finished)
            if not stopped:
                break
        self.assertEqual((seen, stopped), ({False, True}, False))

    def test_no_notice_of_a_new_analysis_is_in_the_earlier_report(self):
        built = self.recording.built
        # The new analysis is saved, and then its report too, but it is not published.
        for owner, moment in ((Report, "_build_dossier"), (WayfinderStore, "set_source_publication")):
            for earlier, new in (("plain", "late"), ("late", "plain")):
                with self.subTest(moment=moment, earlier=earlier):
                    self.recording.start()
                    self.recording.analyze(earlier)
                    before = built.dossier()
                    with mock.patch.object(workflow, "_unmatched_scoreboard", return_value={"A new notice.": ""}):
                        with mock.patch.object(owner, moment, side_effect=Crash), self.assertRaises(Crash):
                            self.recording.analyze(new)
                        self.assertEqual(built.dossier(), before)
                        self.recording.analyze(new)
                    self.assertIn("A new notice.", json.dumps(built.dossier()))

    def test_a_corrected_map_is_left_alone_with_a_plain_reason(self):
        for name, first in (("rounds", self.recording.analyze), ("no rounds", self.recording.analyze_as_the_old_code)):
            with self.subTest(saved=name):
                self.recording.start()
                first()
                self.recording.correct(0)
                before = self.recording.rounds(), self.recording.kills(), self.recording.corrections(), self.recording.rows()
                source = self.recording.analyze("late")
                self.assertEqual(source["status"], "failed")
                self.assertIn("a person has corrected this map.", source["error"])
                self.assertEqual(before, (self.recording.rounds(), self.recording.kills(), self.recording.corrections(),
                                          self.recording.rows()))

    def test_a_reviewed_map_is_left_alone_with_a_plain_reason_when_its_companion_is_gone(self):
        built = self.recording.built
        companion = built.source.with_name(f"{built.source.name}.wayfinder.json")
        companion.write_text(json.dumps(_reviewed_manifest(built.digest)), encoding="utf-8")
        built.match_known = False
        try:
            source = built.run()["sources"][0]
        finally:
            built.match_known = True
            companion.unlink()
        self.assertEqual(source["status"], "completed", source["error"])
        before, rows = self.recording.rounds(), self.recording.rows()
        self.assertTrue(before)
        source = self.recording.analyze()
        self.assertEqual(source["status"], "failed")
        self.assertIn("This recording was reviewed by a person, but its companion file was not found.", source["error"])
        self.assertEqual((self.recording.rounds(), self.recording.rows()), (before, rows))

    def test_a_correction_saved_while_the_kills_are_read_is_kept(self):
        self.recording.analyze()
        real = workflow.LocalWorkflowService._replace_rounds

        def correct_first(service, *args):
            self.recording.correct(0)
            return real(service, *args)

        with mock.patch.object(workflow.LocalWorkflowService, "_replace_rounds", correct_first):
            source = self.recording.analyze("late")
        self.assertIn("a person has corrected this map.", source["error"])
        self.assertTrue(self.matches("plain"))
        self.assertEqual(len(self.recording.corrections()), 1)

    def test_a_map_whose_rounds_were_replaced_but_not_published_cannot_be_corrected(self):
        self.recording.analyze()
        with mock.patch.object(workflow.LocalWorkflowService, "persist_vision_result", side_effect=Crash):
            with self.assertRaises(Crash):
                self.recording.analyze("late")
        self.assertTrue(self.matches("late"))
        with self.assertRaisesRegex(ValueError, "being analyzed again"):
            self.recording.correct(0)
        self.assertEqual(self.recording.corrections(), [])
        self.assert_finished(self.recording.analyze("late"), "late")
        self.recording.correct(0)
        self.assertEqual(len(self.recording.corrections()), 1)

    def test_a_reader_that_finds_no_rounds_does_not_erase_the_saved_ones(self):
        self.recording.analyze()
        with mock.patch.object(workflow, "read_timeline", return_value=mock.Mock(
            intervals=(), signals=(), gaps=(), unknowns=("The reader's reason.",),
        )):
            source = self.recording.analyze("late")
        self.assertEqual(source["status"], "failed")
        self.assertIn("no rounds could be read this time. The reader's reason.", source["error"])
        self.assertTrue(self.matches("plain"))

    def test_failed_text_reads_are_used_once_and_read_again_by_the_next_run(self):
        source = self.recording.analyze("failed text")
        self.assert_finished(source, "failed text")
        said = "Text recognition failed in 14 frames of the scoreboard"
        self.assertIn(said, " ".join(self.recording.built.dossier()["machine_read_rounds"]["unknowns"]))
        self.assert_finished(self.recording.analyze("plain"), "plain")
        self.assertNotIn(said, json.dumps(self.recording.built.dossier()))

    def test_a_run_where_every_text_read_failed_is_repaired_by_the_next_one(self):
        with mock.patch.dict(READERS, {"failed text": ({"failed": ((0, 99),)}, [])}):
            self.recording.memo = {key: value for key, value in self.recording.memo.items() if "failed text" not in key}
            self.assertEqual(self.recording.analyze("failed text")["status"], "completed")
            self.assertEqual(self.recording.rounds(), [])
            self.recording.memo = {key: value for key, value in self.recording.memo.items() if "failed text" not in key}
        self.assert_finished(self.recording.analyze("plain"), "plain")

    def test_failed_text_reads_do_not_replace_a_full_result(self):
        self.recording.analyze("other winner")
        before = self.recording.rounds(), self.recording.kills(), self.recording.rows(), self.recording.built.dossier()
        source = self.recording.analyze("failed text")
        self.assertEqual((source["status"], source["error"]), (
            "failed", "Ascent: the result of the earlier run was kept, because text recognition failed in 14 frames "
            "of the scoreboard this time. Run the analysis again."))
        self.assertEqual(before, (self.recording.rounds(), self.recording.kills(), self.recording.rows(),
                                  self.recording.built.dossier()))
        self.assert_finished(self.recording.analyze("plain"), "plain")


class GeneratedReanalysisTests(ReanalysisCase):
    """Random orders of analyzing, crashing, changing the reader and correcting."""

    # REANALYSIS_SEEDS=100-120 plays other orders.
    SEEDS = range(*map(int, os.environ.get("REANALYSIS_SEEDS", "0-4").split("-")))
    STEPS = 9

    # Two tests, so that they can run at the same time.
    def test_every_order_leaves_one_map_with_the_last_analysis_and_every_correction(self):
        self.play_all(self.SEEDS[::2])

    def test_every_other_order_leaves_one_map_with_the_last_analysis_and_every_correction(self):
        self.play_all(self.SEEDS[1::2])

    def play_all(self, seeds):
        for seed in seeds:
            self.recording.start()
            self.play(seed)

    def play(self, seed):
        recording, choice = self.recording, random.Random(seed)
        finished = crashed = None
        trace, corrections, readers = [], [], sorted(READERS)
        if choice.random() < 0.5:
            recording.analyze_as_the_old_code()
            finished = "nothing"
            trace.append("old code")
        for step in range(self.STEPS):
            action = choice.choices(("analyze", "crash", "correct"), (4, 4, 1))[0]
            reader = recording.will_see(chosen := choice.choice(readers))
            holds = lambda name: recording.rounds() == [] if name in (None, "nothing") else self.matches(name)
            if action == "analyze":
                source = recording.analyze(chosen)
                trace.append(f"analyze {chosen}: {source['status']}")
                if corrections and not (holds(reader) and finished == reader):
                    self.assertEqual(source["status"], "failed", trace)
                    self.assertIn("a person has corrected this map.", source["error"], trace)
                elif reader == "failed text" and recording.rounds() and not holds(reader):
                    self.assertEqual(source["status"], "failed", trace)
                    self.assertIn("the result of the earlier run was kept, because text recognition failed",
                                  source["error"], trace)
                else:
                    with self.subTest(seed=seed, trace=trace):
                        self.assert_finished(source, reader)
                    # A rerun of a corrected map rebuilds its report, which must come out the same.
                    rows, report = recording.rows(rebuilt_reports=False), recording.built.dossier()
                    recording.analyze(chosen)
                    self.assertEqual(recording.rows(rebuilt_reports=False), rows, trace)
                    self.assertEqual(recording.built.dossier(), report, trace)
                    finished, crashed = reader, None
            elif action == "crash":
                sessions, published = choice.randrange(20, 240), recording.published()
                stopped = recording.crash(chosen, sessions)
                trace.append(f"crash {chosen} after {sessions}: {stopped}")
                crashed = reader
                if recording.published() != published:
                    # The analysis was finished before the crash, or the crash came too late to happen.
                    finished, crashed = reader, None
            elif finished is not None:
                try:
                    recording.correct(len(corrections))
                    trace.append("correct")
                except ValueError as error:
                    trace.append(f"correct refused: {error}")
                    # Only between replacing the rounds and publishing them.
                    self.assertIn("being analyzed again", str(error), trace)
                    self.assertFalse(holds(finished) and crashed is None, trace)
                saved = recording.corrections()
                self.assertEqual(saved[:len(corrections)], corrections, trace)
                corrections = saved
            self.assertEqual(recording.corrections(), corrections, trace)
            self.assertLessEqual(len(recording.games()), 1, trace)
            # Never a mix: the rounds are the last finished analysis, or all of the one that was cut short.
            self.assertTrue(holds(finished) or crashed and holds(crashed), (trace, recording.rounds()))


if __name__ == "__main__":
    unittest.main()
