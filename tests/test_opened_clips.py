"""A clip is cut when somebody opens a moment, and kept: over a small recording, and once through the whole app."""
from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from sqlalchemy import select

from backend import opened_clips, screen_readings, workflow
from backend.opened_clips import NoClip, OpenedClips
from backend.screen_readings import ScreenReaders
from backend.workflow import LocalWorkflowService
from tests.test_scoreboard_rounds import COLORS, absent, play
from tests.test_screen_readings import screen_app, spikes, stages
from tests.test_unknown_match import doors, report_of, upload
from wayfinder import artifacts as files
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import SourceEvidence, StageRun
from wayfinder.extraction.clips import ClipRefused, ClipSpec, regenerate_clip
from wayfinder.game_state import reconstruct_game_state
from wayfinder.scoreboard_rounds import read_timeline
from wayfinder.store import WayfinderStore


class OpenedClipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.video = Path(folder.name) / "video.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=640x400:r=30:d=20", "-c:v", "libx264", "-preset",
                        "ultrafast", "-pix_fmt", "yuv420p", str(cls.video)], check=True)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.place = self.root / "video.mp4"
        shutil.copy(self.video, self.place)
        self.store, self.artifacts = WayfinderStore(self.root / "db.sqlite3"), ArtifactStore(self.root / "artifacts")
        self.addCleanup(self.store.close)
        copy = self.artifacts.put_file(self.place, "video/mp4")
        self.store.register_artifact(copy)
        self.sha256, self.copy = copy.sha256, self.artifacts.resolve(copy)
        self.source = self.store.get_or_create_source(kind="local_file", locator=str(self.place), content_sha256=self.sha256)[0].id
        self.opened, self.cut = self.app(), []
        self.stop = lambda spec: None

        def cut(spec, *args, **options):
            self.cut.append((spec.start_ms, spec.end_ms))
            self.stop(spec)
            return regenerate_clip(spec, *args, **options)

        self.enterContext(mock.patch.object(opened_clips, "regenerate_clip", cut))

    def app(self):
        return LocalWorkflowService(self.store, self.artifacts).opened_clips

    def file(self, clip):
        return self.artifacts.root / clip["sha256"][:2] / clip["sha256"][2:4] / clip["sha256"]

    def refused(self, words, *stretch, source=None):
        with self.assertRaises(NoClip) as caught:
            self.opened.clip(source or self.source, *stretch)
        self.assertEqual(str(caught.exception), words)
        self.assertNotIn(str(self.root), words)

    def test_a_clip_is_kept_also_after_a_restart_and_made_again_when_its_file_is_lost_or_damaged(self):
        first = self.opened.clip(self.source, 2_000, 5_000)
        self.assertEqual((first["start_ms"], first["end_ms"]), (2_000, 5_000))
        path = self.file(first)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), first["sha256"])
        self.assertEqual([self.opened.clip(self.source, 2_000, 5_000), self.app().clip(self.source, 2_000, 5_000)], [first] * 2)
        self.assertEqual(self.cut, [(2_000, 5_000)])
        for harm in (path.unlink, lambda: path.write_bytes(b"damaged")):
            for app in (self.opened, self.app()):
                harm()
                self.cut.clear()
                self.assertEqual((app.clip(self.source, 2_000, 5_000), len(self.cut)), (first, 1))
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), first["sha256"])
        # A stretch that differs only a little is another one.
        self.assertEqual(self.opened.clip(self.source, 2_100, 5_000)["start_ms"], 2_100)
        with self.store.session() as session:
            self.assertEqual(sorted(session.execute(select(SourceEvidence.start_ms, SourceEvidence.end_ms)).tuples()),
                             [(2_000, 5_000), (2_100, 5_000)])

    def test_a_clip_that_comes_out_with_other_bytes_takes_the_place_of_the_lost_one(self):
        """Another version of the video tool can write other bytes for the same pictures."""

        first = self.opened.clip(self.source, 2_000, 5_000)
        self.file(first).unlink()
        with mock.patch.object(opened_clips, "regenerate_clip", lambda *args, **options: regenerate_clip(
                *args, **{**options, "max_height": 200})):
            second = self.opened.clip(self.source, 2_000, 5_000)
        self.assertNotEqual(second["sha256"], first["sha256"])
        self.assertEqual((self.app().clip(self.source, 2_000, 5_000), len(self.cut)), (second, 1))

    def test_a_kept_clip_does_not_wait_for_those_that_are_being_cut(self):
        kept = self.opened.clip(self.source, 0, 1_000)
        go_on, started = threading.Event(), threading.Semaphore(0)
        self.stop = lambda _spec: (started.release(), go_on.wait(20))
        with ThreadPoolExecutor(9) as pool:
            for at in range(1, 9):
                pool.submit(self.opened.clip, self.source, at * 1_000, at * 1_000 + 500)
            try:
                self.assertTrue(started.acquire(timeout=10) and started.acquire(timeout=10))
                self.assertEqual(pool.submit(self.opened.clip, self.source, 0, 1_000).result(5), kept)
            finally:
                go_on.set()

    def test_two_stretches_are_cut_side_by_side(self):
        both = threading.Barrier(2, timeout=5)  # It breaks when the second one waits for the first.
        self.stop = lambda _spec: both.wait()
        # Three pairs, because two stretches can share a line by chance.
        met = 0
        for at in range(0, 6_000, 2_000):
            both.reset()
            with ThreadPoolExecutor(2) as pool:
                pairs = [pool.submit(self.opened.clip, self.source, at + more, at + more + 500) for more in (0, 1_000)]
            met += all(pair.exception() is None for pair in pairs)
        self.assertGreater(met, 0)

    def test_the_bytes_are_those_of_the_same_clip_from_a_run(self):
        with tempfile.TemporaryDirectory() as folder:
            spec = ClipSpec(str(self.source), self.sha256, 2_000, 5_000)
            run = regenerate_clip(spec, self.place, ArtifactStore(folder), **workflow._END_CLIP_OPTIONS)
        self.assertEqual(self.opened.clip(self.source, 2_000, 5_000)["sha256"], run.sha256)

    def test_openings_at_once_cut_a_stretch_once_and_never_more_than_two_at_a_time(self):
        now, most, guard = [], [], threading.Lock()

        def wait(spec):
            with guard:
                now.append(spec)
                most.append(len(now))
            time.sleep(0.15)
            with guard:
                now.remove(spec)

        self.stop = wait
        stretches = [(at * 1_000, at * 1_000 + 1_000) for at in range(6)]
        with ThreadPoolExecutor(18) as pool:
            made = list(pool.map(lambda stretch: self.opened.clip(self.source, *stretch), stretches * 3))
        self.assertEqual(sorted(self.cut), stretches)
        self.assertEqual((max(most), made[:6], made[:6]), (2, made[6:12], made[12:]))

    def test_what_cannot_be_a_clip_is_refused_in_plain_words(self):
        longest = opened_clips.LONGEST_MS
        self.assertEqual(self.opened.clip(self.source, 0, longest)["end_ms"], longest)
        self.cut.clear()
        self.refused("A clip can be at most 15 seconds long.", 0, longest + 1)
        for stretch in ((-1, 1_000), (2_000, 2_000), (3_000, 2_000)):
            self.refused("This is not a part of a recording.", *stretch)
        for stretch in ((19_000, 21_000), (2**62, 2**62 + 1_000)):
            self.refused("This part is outside the recording.", *stretch)
        self.refused("The app does not know this recording.", 0, 1_000, source=self.source + 1)
        self.assertEqual(self.cut, [])

    def test_the_recording_is_read_once_and_has_to_be_the_one_that_was_read(self):
        read, real = [], files.file_sha256
        with mock.patch.object(files, "file_sha256", lambda path: read.append(Path(path)) or real(path)):
            for at in (0, 1_000, 2_000):
                self.opened.clip(self.source, at, at + 1_000)
            self.assertEqual(read, [self.copy.resolve()])
        whole = self.copy.read_bytes()
        self.cut.clear()
        self.copy.write_bytes(whole + b"more")
        self.refused(opened_clips._CHANGED, 5_000, 6_000)
        self.copy.unlink()
        self.refused("The app's copy of this recording is missing from its data folder. Run the recording again.", 5_000, 6_000)
        # What was opened before still plays, and the rest comes back with the recording.
        self.assertEqual((self.opened.clip(self.source, 2_000, 3_000)["start_ms"], self.cut), (2_000, []))
        self.copy.write_bytes(whole)
        self.assertEqual(self.opened.clip(self.source, 5_000, 6_000)["start_ms"], 5_000)

    def test_a_recording_that_changes_while_a_clip_is_cut_gives_none(self):
        self.stop = lambda spec: self.copy.write_bytes(self.copy.read_bytes() + b"more")
        self.refused(opened_clips._CHANGED, 0, 1_000)

    def test_a_failure_is_one_plain_sentence_and_the_next_try_works(self):
        failed = "The clip could not be made, because the video tool failed or took too long, or the disk is full."
        secret = str(self.place)
        for error, words in (
            (subprocess.CalledProcessError(1, ("ffmpeg", secret)), failed), (subprocess.TimeoutExpired(("ffmpeg", secret), 30), failed),
            (OSError(28, "No space left on device", secret), failed),
            (ClipRefused(secret), "Pictures are missing in this part of the recording, so there is no clip of it."),
        ):
            def stop(_spec):
                raise error
            self.stop = stop
            with self.subTest(error=type(error).__name__), self.assertLogs(opened_clips.logger, "WARNING"):
                self.refused(words, 0, 1_000)

        def killed(_spec):
            raise KeyboardInterrupt
        self.stop = killed
        with self.assertRaises(KeyboardInterrupt):
            self.opened.clip(self.source, 0, 1_000)
        self.stop = lambda spec: None
        self.assertEqual(self.app().clip(self.source, 0, 1_000)["end_ms"], 1_000)
        with self.store.session() as session:
            self.assertEqual(list(session.scalars(select(StageRun.status))), ["completed"])


class StretchTests(unittest.TestCase):
    def stretch(self, at_s, hidden=(), **more):
        """Of a moment in round 2, which is live from 45 to 65 s, by the views that a run saves with it."""

        rows = [absent(at) if (at := row.timestamp_ms / 1_000) in hidden else row for row in play(0, [0, 1, 0, 1])]
        timeline = read_timeline(rows, start_ms=0, end_ms=rows[-1].timestamp_ms + 1, side_colors=COLORS, resolve_team=lambda name: name,
                                 match_teams={"AAA", "BBB"}, target="AAA")
        round_ = reconstruct_game_state(timeline.intervals, timeline.signals, gaps=timeline.gaps).rounds[1].to_dict()
        found = screen_readings.stretch({"tactical_coverage_basis": {"source_id": 7}, **more}, round_, at_s and at_s * 1_000,
                                        before_ms=5_000, after_ms=3_000)
        return found and (found["source_id"], found["start_ms"], found["end_ms"])

    def test_a_moment_has_a_stretch_only_in_live_play_on_screen_and_only_of_that_view(self):
        for at_s, hidden, expected in (
            (52, (), (7, 47_000, 55_000)),
            (46, (), (7, 41_000, 49_000)),  # The buy phase just before it is the same view.
            (64, (), (7, 59_000, 67_000)),  # So are the seconds after the round.
            (50, range(47, 55), None),  # A replay hides it.
            (52, range(47, 50), (7, 50_000, 55_000)),
            (52, range(54, 58), (7, 47_000, 53_001)),
            (52, (*range(47, 52), *range(53, 58)), None),  # One picture is no clip.
            (40, (), None), (67, (), None), (90, (), None), (None, (), None),
        ):
            with self.subTest(at_s=at_s, hidden=hidden):
                self.assertEqual(self.stretch(at_s, hidden), expected)

    def test_an_analysis_that_lacks_something_offers_no_clip(self):
        self.assertIsNone(self.stretch(52, tactical_coverage_basis=None))
        self.assertIsNone(screen_readings.stretch({"tactical_coverage_basis": {"source_id": 7}}, {}, 52_000, before_ms=1, after_ms=1))


def only_the_spike(built):
    """The player cards take most of a run, and no plant follows from them."""

    return mock.patch.object(built, "screen", ScreenReaders(built.root / "riot", [screen_readings._Spike]))


class WholeApp(unittest.TestCase):
    def test_GUARD_a_run_cuts_nothing_for_a_plant_and_opening_it_in_the_report_plays_it(self):
        """Guards the promise through the app's addresses: the report says where the plant is, and that stretch can be played."""

        real, spans = workflow.regenerate_clip, []
        with (screen_app() as built, only_the_spike(built), doors(built) as ask, mock.patch.object(workflow, "regenerate_clip", lambda spec, *args, **options: (
                spans.append(spec.end_ms - spec.start_ms), real(spec, *args, **options))[1])):
            made = []
            with mock.patch.object(opened_clips, "regenerate_clip", lambda *args, **options: made.append(1) or real(*args, **options)):
                batch = upload(ask, built, "Fnatic", built.window)
                without, planted = spikes(report_of(ask, batch)["machine_read_rounds"])
                self.assertEqual((made, 8_000 in spans, without["stretch"]), ([], False, None))
                with built.store.session() as session:
                    source_id = session.scalar(select(SourceEvidence.source_id).limit(1))
                self.assertEqual(planted["stretch"], {"source_id": source_id, "start_ms": 21_000, "end_ms": 29_000})
                # Nothing about it is saved, so a recording that was read before has it too.
                self.assertNotIn("stretch", json.dumps(built.service().batch(batch["id"])))
                before = stages(built)
                clip = ask("POST", "/workflow/clips", json=planted["stretch"])
                self.assertEqual({"source_id": source_id, "start_ms": clip["start_ms"], "end_ms": clip["end_ms"]}, planted["stretch"])
                self.assertEqual(ask("POST", "/workflow/clips", json=planted["stretch"]), clip)
                self.assertEqual((made, stages(built)), ([1], before))
                path, media_type = built.service().evidence_artifact(clip["sha256"])
                self.assertEqual((media_type, hashlib.sha256(path.read_bytes()).hexdigest()), ("video/mp4", clip["sha256"]))
                # The answers that ask for something else are refused, and the report is as it was.
                client = TestClient(importlib.import_module("backend.main").app, base_url="http://localhost")
                for body, status in (({"json": {**planted["stretch"], "end_ms": 99_000}}, 400), ({"data": "{}"}, 415), ({"json": {}}, 422)):
                    self.assertEqual(client.post("/workflow/clips", **body).status_code, status)
                self.assertEqual(spikes(report_of(ask, batch)["machine_read_rounds"]), [without, planted])


if __name__ == "__main__":
    unittest.main()
