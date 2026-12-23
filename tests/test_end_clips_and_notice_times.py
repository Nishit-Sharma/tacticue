"""Every Round the app read has a clip of its end, and every notice about one says from when to when it holds."""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sqlalchemy import select

from backend import workflow
from tests.scoreboard_video import app, board_at, recognize, show_rows
from tests.test_killfeed_onset import STEP_MS
from tests.test_killfeed_round_window import LIVE_MS
from tests.test_killfeed_returns import row_notices, scene
from tests.test_machine_read_rounds import ALPHA, BRAVO, CHARLIE, DELTA, report, state
from tests.test_scoreboard_rounds import hide, play
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import Artifact, SourceEvidence, SourcePublication
from wayfinder.extraction.clips import ClipRefused, ClipSpec, regenerate_clip
from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.killfeed_onset import LOOK_BACK_MS
from wayfinder.extraction.killfeed_rounds import MAX_ROW_MS
from wayfinder.notices import Notice, NoticeKind
from wayfinder.scoreboard_rounds import KILLS_MISSING

# Two kills in round 1, the second one 1.5 seconds before its end at 0:14. Round 2 ends at 0:30 without any kill.
ROWS = ((8, 12), (12.5, 16))


def a_round_missing(second):
    """The recording goes from round 1 to round 3."""

    shown = board_at(second)
    return (3, tuple(value + (index == 0) for index, value in enumerate(shown[1])), shown[2]) if shown and shown[0] == 2 else shown


class EndClipTests(unittest.TestCase):
    def setUp(self):
        self.built = self.enterContext(app())

    def analyzed(self, rows=ROWS, **read):
        show_rows(self.built, rows, **read)
        return self.built.analysis()

    def spans(self, sha256):
        """What the recording shows in a clip, in its own time. The file has to be there."""

        with self.built.store.session() as session:
            artifact = session.scalar(select(Artifact).where(Artifact.sha256 == sha256))
            self.assertTrue(self.built.artifacts.resolve(artifact).is_file())
            return [tuple(row) for row in session.execute(
                select(SourceEvidence.start_ms, SourceEvidence.end_ms).where(SourceEvidence.artifact_id == artifact.id))]

    def test_a_kill_right_before_the_end_lends_its_clip_and_any_other_round_gets_its_own(self):
        real, cut = workflow.regenerate_clip, []
        with mock.patch.object(workflow, "regenerate_clip",
                               lambda spec, *args, **options: cut.append(spec) or real(spec, *args, **options)):
            first, second = self.analyzed()["machine_read_rounds"]
        self.assertEqual((first["resolution_ms"], second["resolution_ms"]), (14_000, 30_000))
        # The clip of the first kill, up to 0:12, ends before the round does.
        self.assertEqual([row["evidence_ids"] == [first["clip"]] for row in first["observations"]], [False, True])
        self.assertEqual((second["observations"], self.spans(second["clip"])), ([], [(28_000, 32_000)]))
        self.assertEqual(len(cut), 3)

    def test_a_round_that_began_out_of_sight_says_since_when(self):
        analysis = self.analyzed(hidden=((16, 24),))
        first, second = analysis["machine_read_rounds"]
        notice, = (row for row in analysis["notices"].values() if row["kind"] == "live_start_not_shown")
        self.assertEqual((notice["round_number"], notice["since_ms"]), (2, first["end_ms"]))
        self.assertGreater(second["start_ms"], 23_000)

    def test_a_kill_clip_that_ends_right_after_the_end_is_not_lent(self):
        # The clip of a kill at 0:10.5 goes to 0:14.5, so the new score is there for only half a second.
        first = self.analyzed(((10.5, 15),))["machine_read_rounds"][0]
        kill, = first["observations"]
        self.assertEqual(self.spans(*kill["evidence_ids"]), [(7_500, 14_500)])
        self.assertEqual(self.spans(first["clip"]), [(12_000, 16_000)])

    def test_an_end_that_is_not_shown_gets_a_clip_of_the_last_view(self):
        first = self.analyzed(hidden=((13, 17),))["machine_read_rounds"][0]
        self.assertIsNone(first["resolution_ms"])
        (start_ms, end_ms), = self.spans(first["clip"])
        # The scoreboard is back from 0:17 on, and nothing from before that is in the clip.
        self.assertEqual((start_ms, end_ms), (17_000, first["end_ms"]))

    def test_a_round_whose_clip_cannot_be_made_stays_and_says_so(self):
        real = workflow.regenerate_clip

        def refuse(spec, *args, **options):
            if spec.start_ms == 28_000:
                raise ClipRefused("source video does not cover the requested clip interval")
            return real(spec, *args, **options)

        with mock.patch.object(workflow, "regenerate_clip", refuse):
            analysis = self.analyzed()
        self.assertEqual([row["clip"] is None for row in analysis["machine_read_rounds"]], [False, True])
        (text, saved), = ((text, row) for text, row in analysis["notices"].items() if row.get("kind") == "round_without_clip")
        self.assertIn(text, analysis["unknowns"])
        self.assertEqual((saved["round_number"], saved["since_ms"], saved["until_ms"]), (2, 28_000, 32_000))
        shown = self.built.dossier()["machine_read_rounds"]["rounds"][1]
        self.assertEqual((shown["round_number"], shown["winner"]), (2, "opponent"))
        self.assertIn({"kind": "round_without_clip", "line": "The end of the round has no clip", "text": saved["body"]},
                      shown["notices"])

    def without_the_second_end(self, error):
        """Run the recording again where the cutter fails for the end of round 2 only."""

        real = workflow.regenerate_clip

        def cut(spec, *args, **options):
            if spec.start_ms == 28_000:
                raise error
            return real(spec, *args, **options)

        with mock.patch.object(workflow, "regenerate_clip", cut):
            batch = self.built.run()
        source, = batch["sources"]
        self.assertEqual((batch["status"], source["error"]), ("completed", None))
        return source["result"]["analysis"]

    def test_a_cutter_that_fails_costs_no_round_and_names_no_file(self):
        show_rows(self.built, ROWS)
        secret = str(self.built.root)
        for error in (subprocess.CalledProcessError(1, ("ffmpeg", "-i", f"{secret}/map.mp4")),
                      subprocess.TimeoutExpired(("ffmpeg", "-i", f"{secret}/map.mp4"), 60),
                      OSError(28, "No space left on device", f"{secret}/artifacts"),
                      ContractError(f"{secret}/map.mp4: Invalid data")):
            with self.subTest(error=type(error).__name__), self.assertLogs(workflow.logger, "ERROR"):
                analysis = self.without_the_second_end(error)
                self.assertEqual([row["clip"] is None for row in analysis["machine_read_rounds"]], [False, True])
                said, = (text for text, row in analysis["notices"].items() if row["kind"] == "round_without_clip")
                self.assertTrue(said.endswith("could not be made (the video tool failed or took too long, or the disk is full. "
                                              "Run the recording again)"), said)
                self.assertNotIn(secret, json.dumps(self.built.dossier()))
        # Once the cutter works again, so does the clip.
        self.assertTrue(all(row["clip"] for row in self.built.analysis()["machine_read_rounds"]))

    def test_a_failed_cutter_for_a_kill_names_no_file_either(self):
        show_rows(self.built, ROWS)
        failed = subprocess.CalledProcessError(1, ("ffmpeg", "-i", f"{self.built.root}/map.mp4"))
        with mock.patch.object(workflow, "regenerate_clip", side_effect=failed):
            source, = self.built.run()["sources"]
        self.assertIn("the video tool failed", source["error"])
        self.assertNotIn(str(self.built.root), source["error"])

    def test_a_damaged_end_clip_is_made_again(self):
        sha256 = self.analyzed()["machine_read_rounds"][1]["clip"]
        path, _media_type = self.built.service().evidence_artifact(sha256)
        path.write_bytes(b"damaged")
        self.assertEqual(self.built.analysis()["machine_read_rounds"][1]["clip"], sha256)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), sha256)

    def test_only_the_clip_of_an_end_is_made_smaller(self):
        real, options = workflow.regenerate_clip, {}

        def cut(spec, *args, **given):
            options[spec.start_ms] = {key: value for key, value in given.items() if key != "verified_source_sha256"}
            return real(spec, *args, **given)

        with mock.patch.object(workflow, "regenerate_clip", cut):
            self.analyzed()
        self.assertEqual(options, {5_000: {}, 9_500: {}, 28_000: {"max_height": 720, "max_rate": 30, "timeout_s": 60}})

    def test_a_round_that_is_never_shown_has_no_clip_and_one_notice_for_that(self):
        analysis = self.analyzed(board=a_round_missing)
        self.assertEqual([(row["number"], row["clip"] is None) for row in analysis["machine_read_rounds"]],
                         [(1, False), (2, True), (3, False)])
        self.assertEqual({row["kind"] for row in analysis["notices"].values() if row["round_number"] == 2}
                         & {"round_not_shown", "round_without_clip"}, {"round_not_shown"})

    def test_a_result_from_before_the_clips_and_times_opens_the_same_and_a_new_run_adds_them(self):
        new = self.analyzed()
        built, shown = self.built, self.built.dossier()["machine_read_rounds"]
        with built.store.session() as session:
            publication = session.scalars(select(SourcePublication)).one()
            saved = session.get(Artifact, publication.result_artifact_id)
            result = json.loads(built.artifacts.resolve(saved).read_bytes())
            for row in result["analysis"]["machine_read_rounds"]:
                del row["clip"]
            for row in result["analysis"]["notices"].values():
                row.pop("since_ms", None), row.pop("until_ms", None)
        older = built.store.register_artifact(built.artifacts.put_bytes(json.dumps(result, sort_keys=True).encode(), saved.media_type))
        with built.store.session() as session:
            session.scalars(select(SourcePublication)).one().result_artifact_id = older.id
        # Only what the report counts from the rounds may say that a clip is missing.
        opened = built.dossier()["machine_read_rounds"]
        for before, after in zip(opened["rounds"], shown["rounds"], strict=True):
            self.assertLessEqual(before.pop("clip_starts").items(), after.pop("clip_starts").items())
        self.assertEqual((opened["rounds"], opened["unknowns"]), (shown["rounds"], shown["unknowns"]))
        with mock.patch.object(workflow, "read_scoreboard", side_effect=AssertionError("the scoreboard was read again")):
            again = built.analysis()
        self.assertEqual((again["machine_read_rounds"], again["notices"]), (new["machine_read_rounds"], new["notices"]))


class SmallerClipTests(unittest.TestCase):
    def test_a_clip_gets_at_most_the_wanted_lines_and_pictures_and_claims_the_same_time(self):
        for size, rate, lines, pictures in (("1920x1080", 60, "1280,720", 30), ("1280x720", 60, "1280,720", 30),
                                            ("854x480", 25, "854,480", 25), ("1920x1080", 30, "1280,720", 30)):
            with self.subTest(size=size, rate=rate), tempfile.TemporaryDirectory() as directory:
                source, store = Path(directory) / "source.mp4", ArtifactStore(Path(directory) / "artifacts")
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=s={size}:r={rate}:d=3", "-c:v", "libx264",
                                "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(source)], check=True)
                spec = ClipSpec("1", hashlib.sha256(source.read_bytes()).hexdigest(), 1_000, 2_000)
                small = regenerate_clip(spec, source, store, max_height=720, max_rate=30, timeout_s=60)
                self.assertEqual((small.start_ms, small.end_ms), (1_000, 2_000))
                shown = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                                        "stream=width,height,nb_read_frames", "-of", "csv=p=0", str(store.resolve(small))],
                                       capture_output=True, text=True, check=True).stdout.strip()
                self.assertEqual(shown, f"{lines},{pictures}")

    def test_a_video_tool_that_hangs_is_stopped(self):
        with tempfile.TemporaryDirectory() as directory:
            source, hangs = Path(directory) / "source.mp4", Path(directory) / "hangs"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x64:r=10:d=3", str(source)], check=True)
            hangs.write_text("#!/bin/sh\nexec sleep 30\n")
            hangs.chmod(0o755)
            spec = ClipSpec("1", hashlib.sha256(source.read_bytes()).hexdigest(), 1_000, 2_000)
            with self.assertRaises(subprocess.TimeoutExpired):
                regenerate_clip(spec, source, ArtifactStore(Path(directory) / "artifacts"), ffmpeg=str(hangs), timeout_s=0.2)


class NoticeTimeTests(unittest.TestCase):
    def times(self, found, kind):
        """The times of the one notice about a row in a Scene."""

        found.starts()
        notice, = row_notices(found)
        self.assertIs(notice.kind, kind)
        self.assertLess(notice.since_ms, notice.until_ms)
        return notice.since_ms, notice.until_ms

    def test_a_notice_keeps_its_times_under_another_name_and_saves_them_only_when_it_has_any(self):
        notice = Notice(NoticeKind.ROW_UNREAD, "Ascent", "not read", 3, 5_000, 6_000)
        self.assertEqual(notice.at("from 0:01:02 to 0:01:34").saved(7, "there"), {
            "map_game_id": "7", "place": "there", "kind": "killfeed_row_unread", "round_number": 3, "body": "not read",
            "since_ms": 5_000, "until_ms": 6_000})
        self.assertNotIn("since_ms", Notice(NoticeKind.MAP, "Ascent", "no kills").saved(7, ""))

    def test_an_unread_row_counts_from_the_picture_before_it(self):
        # The pictures are 0.8 seconds apart. The row is there from 0:41.0 to 0:46.0 and never read.
        row = ("Alpha", "Charlie", 41_000, 46_000, 99_000)
        since_ms, until_ms = self.times(scene(row), NoticeKind.ROW_UNREAD)
        self.assertTrue(41_000 - STEP_MS < since_ms <= 41_000, since_ms)
        self.assertTrue(46_000 - STEP_MS < until_ms <= 46_000, until_ms)
        # Out of sight in the third picture, it is still the row that came up at 0:41.
        self.assertEqual(self.times(scene(row, options={"spoiled": ((42_800, 43_300),)}), NoticeKind.ROW_UNREAD)[0], since_ms)

    def test_a_row_that_is_there_from_the_first_picture_counts_from_the_start_of_the_live_footage(self):
        found = scene(("Alpha", "Charlie", 41_000, 46_000, 99_000), options={"from_ms": 42_000})
        self.assertLessEqual(self.times(found, NoticeKind.ROW_UNREAD)[0], 41_000)

    def test_failed_text_counts_from_the_picture_before_it(self):
        first = LIVE_MS + 5 * STEP_MS
        found = scene(options={"failed": (first, first + STEP_MS)})
        self.assertEqual(self.times(found, NoticeKind.TEXT_FAILED), (first - STEP_MS + 1, first + STEP_MS + 1))

    def test_a_kill_that_may_be_none_and_a_row_of_two_teammates_name_their_moment(self):
        since_ms, until_ms = self.times(scene(("Alpha", "Delta", 40_000, 45_000, 0, "ring")), NoticeKind.MAY_HAVE_COME_BACK)
        self.assertEqual(until_ms, since_ms + 1)
        self.assertLessEqual(abs(since_ms - 40_000), 100)
        since_ms, until_ms = self.times(scene(("Charlie", "Delta", 40_100, 45_100, 0)), NoticeKind.TEAMMATES_IN_ROW)
        self.assertTrue(40_100 - STEP_MS < since_ms <= 40_100 < until_ms <= 40_100 + STEP_MS, (since_ms, until_ms))

    def test_a_time_that_can_be_late_counts_from_the_earliest_moment(self):
        found = scene(("Alpha", "Charlie", 41_000, 46_000, 43_000), options={"bands": False, "joined": True})
        (_killer, _victim, read_ms), = found.starts()
        self.assertEqual(self.times(found, NoticeKind.KILL_TIME_LATE), (read_ms - LOOK_BACK_MS, read_ms + 1))

    def test_a_row_that_was_left_out_counts_from_the_earliest_moment_of_its_kill(self):
        # It was already there when the scoreboard came back at 0:22, so its kill is at most 5.1 seconds older.
        back = scene(("Alpha", "Charlie", 19_500, 24_400, 0), options={
            "state": state(hide(play(0, [0]), 16, 22)), "from_ms": 22_000, "until_ms": 29_000})
        self.assertEqual(self.times(back, NoticeKind.ROW_LEFT_OUT), (22_000 - MAX_ROW_MS, 22_001))
        # A row that stays too long may hold a second kill, at most so long before its last picture.
        since_ms, until_ms = self.times(scene(("Alpha", "Delta", 40_000, 45_600, 0), Delta="Clove"), NoticeKind.ROW_LEFT_OUT)
        self.assertEqual(until_ms - since_ms, MAX_ROW_MS + 1)
        self.assertTrue(45_600 - STEP_MS <= until_ms <= 45_600, until_ms)
        # Read as a new row at 0:46.0, it is traced back to 0:41.0 and was there already. Its kill is later than the counted one.
        stays = scene(("Alpha", "Delta", 40_000, 47_000, 0), Delta="Clove")
        since_ms, until_ms = self.times(stays, NoticeKind.ROW_LEFT_OUT)
        (_killer, _victim, counted_ms), = stays.starts()
        self.assertEqual(since_ms, counted_ms + 1)
        self.assertTrue(45_600 <= until_ms <= 47_000, until_ms)
        # The second look skips a row this long after the round, so it can have come up before the picture that showed it.
        since_ms, until_ms = self.times(scene(("Alpha", "Charlie", 72_900, 77_800, 0), options={"until_ms": 80_000}),
                                        NoticeKind.ROW_LEFT_OUT)
        self.assertTrue(since_ms <= 72_900 < until_ms, (since_ms, until_ms))
        # After the round. The second look failed, so only the picture in which the row was first read is known.
        late = scene(("Alpha", "Charlie", 67_500, 72_000, 68_500), options={"fails_after": 0})
        late.starts()
        notice, = (row for row in late.unknowns if row.kind is NoticeKind.ROW_LEFT_OUT)
        self.assertEqual(notice.until_ms - notice.since_ms, LOOK_BACK_MS + 1)
        self.assertGreater(notice.until_ms, 68_500)

    def test_a_hidden_scoreboard_counts_from_two_seconds_before_as_its_words_say(self):
        for code, hidden in (("view_interrupted", (16, 22)), ("after_end_not_shown", (32, 38))):
            with self.subTest(code=code):
                self.assert_two_seconds_before(code, state(hide(play(0, [0, 1]), *hidden)).rounds[0])

    def assert_two_seconds_before(self, code, gaps):
        gap, = (row for row in gaps.ambiguities if row.code == code)
        self.assertIn(KILLS_MISSING, gap.message)
        notice, = (row for row in workflow.gap_notices("Ascent", gaps, 0) if row.body == gap.message)
        self.assertEqual((notice.since_ms, notice.until_ms), (gap.start_ms - 2_000, gap.end_ms))

    def test_a_round_that_began_out_of_sight_counts_from_the_last_view_of_the_one_before(self):
        # Round 1 is last seen at 0:32. Round 2 is live from 0:45, and the scoreboard is back at 0:50.
        first, second = state(hide(play(0, [0, 1]), 33, 50)).rounds
        notice, = (row for row in workflow.gap_notices("Ascent", second, first.end_ms) if row.kind is NoticeKind.START_UNKNOWN)
        self.assertEqual((second.start_ms, notice.since_ms), (50_000, 32_001))

    def test_a_kill_line_behind_one_that_just_left_counts_from_when_every_line_was_read(self):
        # The knockdown leaves at 0:44.9, but could still be there until 0:46.8 for all the app knows.
        found = scene(("Alpha", "Echo", 40_000, 44_900, 41_500, "knockdown"), ("Bravo", "Delta", 44_950, 49_850, 99_000),
                      ("Bravo", "Charlie", 45_300, 50_200, 0))
        since_ms, _until_ms = self.times(found, NoticeKind.ROW_UNREAD)
        self.assertLessEqual(since_ms, 44_950)

    def test_every_kill_that_is_missing_lies_within_the_times_of_a_notice(self):
        """Any three kills in each of two rounds, with the scoreboard hidden for any part of them, also around a start."""

        pairs = [(killer, victim) for killer in (ALPHA, BRAVO) for victim in (CHARLIE, DELTA)][:3]
        missing = 0
        for seed in range(250):
            pick = random.Random(seed)
            start = pick.choice((pick.randrange(0, 60), pick.randrange(33, 45)))
            hidden = start, start + pick.randrange(1, 18)
            # Play is from 0:10 to 0:30 in round 1 and from 0:45 to 1:05 in round 2.
            kills = [(number, pair, onset) for number, live_ms in ((1, 10_000), (2, 45_000))
                     for pair, onset in zip(pairs, sorted(pick.sample(range(live_ms + 500, live_ms + 20_000, 500), len(pairs))))]
            rows = hide(play(0, [0, 1]), *hidden)
            found, observations, unknowns = report(rows, *((pair, onset, onset + 5_000) for _number, pair, onset in kills))
            listed = {(row.round_number, row.value.killer, row.value.victim) for row in observations}
            notices, seen_until_ms = list(unknowns), 0
            for round_ in state(rows).rounds:
                notices += workflow.gap_notices("Ascent", round_, seen_until_ms)
                seen_until_ms = round_.end_ms
            for number, (killer, victim), onset in kills:
                if (number, killer.player, victim.player) not in listed:
                    missing += 1
                    times = [(row.since_ms, row.until_ms) for row in notices if row.round_number == number]
                    with self.subTest(seed=seed, hidden=hidden, number=number, onset=onset):
                        self.assertTrue(any(since <= onset < until for since, until in times), times)
        self.assertGreater(missing, 100)

    def test_a_kill_line_that_is_never_read_lies_within_the_times_of_its_notice(self):
        """Lines in front of it are read late, so the app is not sure when they left. One that is read later still would get
        a notice of its own, which can hide the one of the line behind it."""

        named = 0
        for seed in range(30):
            pick = random.Random(seed)
            onset = pick.randrange(44_000, 48_000)
            older = [("Alpha", victim, start, start + 4_900, start + pick.choice((0, 800, 1_500)), *kind)
                     for victim, start, *kind in pick.sample((
                         ("Echo", onset - pick.randrange(4_000, 6_500), "knockdown"),
                         ("Charlie", onset - pick.randrange(4_000, 6_500))), pick.randrange(3))]
            after = onset + pick.randrange(300, 2_000)
            found = scene(*sorted((*older, ("Bravo", "Delta", onset, onset + 4_900, 99_000),
                                   ("Bravo", "Charlie" if len(older) == 0 else "Echo", after, after + 4_900, 0)), key=lambda row: row[2]))
            found.starts()
            for notice in found.unknowns:
                if notice.kind is NoticeKind.ROW_UNREAD:
                    named += 1
                    with self.subTest(seed=seed, older=older, onset=onset, notice=notice):
                        self.assertTrue(notice.since_ms <= onset < notice.until_ms, (notice.since_ms, notice.until_ms))
        self.assertGreater(named, 25)


if __name__ == "__main__":
    unittest.main()
