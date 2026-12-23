"""Every Round the app read has a clip of its end, and every notice about one says from when to when it holds."""
from __future__ import annotations

import json
import random
import unittest
from unittest import mock

from sqlalchemy import select

from backend import workflow
from tests.scoreboard_video import app, board_at, recognize, show_rows
from tests.test_killfeed_onset import STEP_MS
from tests.test_killfeed_round_window import LIVE_MS
from tests.test_killfeed_returns import row_notices, scene
from tests.test_machine_read_rounds import ALPHA, BRAVO, CHARLIE, DELTA, report, state
from tests.test_scoreboard_rounds import hide, play
from wayfinder.domain import Artifact, SourceEvidence, SourcePublication
from wayfinder.extraction.clips import ClipRefused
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

    def analyzed(self, **read):
        show_rows(self.built, ROWS, **read)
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
        # The clip of the first kill ends before the round does.
        self.assertEqual([row["evidence_ids"] == [first["clip"]] for row in first["observations"]], [False, True])
        self.assertEqual((second["observations"], self.spans(second["clip"])), ([], [(28_000, 32_000)]))
        self.assertEqual(len(cut), 3)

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
        self.assertEqual((opened["rounds"], opened["unknowns"]), (shown["rounds"], shown["unknowns"]))
        with mock.patch.object(workflow, "read_scoreboard", side_effect=AssertionError("the scoreboard was read again")):
            again = built.analysis()
        self.assertEqual((again["machine_read_rounds"], again["notices"]), (new["machine_read_rounds"], new["notices"]))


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
        # After the round. The second look failed, so only the picture in which the row was first read is known.
        late = scene(("Alpha", "Charlie", 67_500, 72_000, 68_500), options={"fails_after": 0})
        late.starts()
        notice, = (row for row in late.unknowns if row.kind is NoticeKind.ROW_LEFT_OUT)
        self.assertEqual(notice.until_ms - notice.since_ms, LOOK_BACK_MS + 1)
        self.assertGreater(notice.until_ms, 68_500)

    def test_a_hidden_scoreboard_counts_from_two_seconds_before_as_its_words_say(self):
        gaps = state(hide(play(0, [0, 1]), 16, 22)).rounds[0]
        gap, = (row for row in gaps.ambiguities if row.code == "view_interrupted")
        self.assertIn(KILLS_MISSING, gap.message)
        notice, = (row for row in workflow.gap_notices("Ascent", gaps) if row.body == gap.message)
        self.assertEqual((notice.since_ms, notice.until_ms), (gap.start_ms - 2_000, gap.end_ms))

    def test_every_kill_that_is_missing_lies_within_the_times_of_a_notice(self):
        """The killfeed rows of any four kills, with the scoreboard hidden for any part of the recording."""

        pairs = [(killer, victim) for killer in (ALPHA, BRAVO) for victim in (CHARLIE, DELTA)]
        missing = 0
        for seed in range(60):
            pick = random.Random(seed)
            start = pick.randrange(4, 30)
            hidden = start, start + pick.randrange(1, 10)
            onsets = sorted(pick.sample(range(10_500, 30_000, 500), len(pairs)))
            rows = hide(play(0, [0, 1]), *hidden)
            _found, observations, unknowns = report(rows, *((pair, onset, onset + 5_000) for pair, onset in zip(pairs, onsets)))
            listed = {(row.value.killer, row.value.victim) for row in observations}
            game_state = state(rows)
            gaps = workflow.gap_notices("Ascent", game_state.rounds[0])
            times = [(row.since_ms, row.until_ms) for row in (*unknowns, *gaps) if row.since_ms is not None]
            for (killer, victim), onset in zip(pairs, onsets):
                if (killer.player, victim.player) not in listed:
                    missing += 1
                    with self.subTest(seed=seed, hidden=hidden, onset=onset):
                        self.assertTrue(any(since <= onset < until for since, until in times), times)
        self.assertGreater(missing, 40)


if __name__ == "__main__":
    unittest.main()
