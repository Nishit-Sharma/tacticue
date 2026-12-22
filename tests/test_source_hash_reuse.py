"""The source is hashed when a stage first uses it, and again only after the file changed."""
import os
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from sqlalchemy import select

from backend import workflow
from tests.killfeed_video import analyzed, players, text_reader
from wayfinder import artifacts
from wayfinder.domain import SourceEvidence

THREE_KILLS = ((4, 8), (6, 10), (17, 21))


@contextmanager
def counted_hashes(path):
    """Collect every full read of one file or of its stored copy, whichever module asked for the hash."""

    names = {Path(path).name, artifacts.file_sha256(path)}
    reads, real = [], artifacts.update_file_sha256

    def read(digest, value):
        if Path(value).name in names:
            reads.append(value)
        return real(digest, value)

    with mock.patch.object(artifacts, "update_file_sha256", read):
        yield reads


class ClipStageTests(unittest.TestCase):
    def test_more_clips_do_not_read_the_source_more_often(self):
        with analyzed(rows=THREE_KILLS) as (service, batch, _dossier):
            source = Path(batch["sources"][0]["source"])
            sha256 = artifacts.file_sha256(source)
            specs = [workflow.ClipSpec("1", sha256, start, start + 1_000) for start in range(3_000, 9_000, 1_000)]
            with counted_hashes(source) as reads:
                clips = list(service._evidence_clips(specs, artifacts.VerifiedFile(source)))
            self.assertEqual([(clip.start_ms, clip.end_ms) for clip in clips], [(s.start_ms, s.end_ms) for s in specs])
            self.assertEqual(len(reads), 1)

    def test_kills_and_a_trade_add_no_read_of_the_source_to_a_run(self):
        target, opponent = players()
        trade = text_reader(((target[0], opponent[0]), (opponent[1], target[0])))
        counts = {}
        for name, rows, options in (
            ("one kill", THREE_KILLS[:1], {}),
            ("three kills", THREE_KILLS, {}),
            ("a kill and its trade", ((8, 11.9), (11, 11.9)), {"recognize": trade}),
        ):
            watched = []

            def watch(_root, source):
                watching = counted_hashes(source)
                watched.append(watching.__enter__())
                self.addCleanup(watching.__exit__, None, None, None)

            with analyzed(rows=rows, patches=(watch,), **options) as (_service, batch, _dossier):
                self.assertEqual(batch["status"], "completed", batch)
                counts[name] = len(watched[0])
                found = batch["sources"][0]["result"]["analysis"]["observations"]
        self.assertIn("trade", [row["attributes"].get("vision_kind") for row in found])
        self.assertGreater(counts["one kill"], 0)
        self.assertEqual(len(set(counts.values())), 1, counts)

    def test_clips_are_cut_side_by_side_once_each_and_returned_in_order(self):
        with analyzed(rows=THREE_KILLS[:1]) as (service, batch, _dossier):
            source = Path(batch["sources"][0]["source"])
            sha256 = artifacts.file_sha256(source)
            first, second = (workflow.ClipSpec("1", sha256, start, start + 1_000) for start in (3_000, 4_000))
            alone = workflow.regenerate_clip(first, source, service.artifacts)
            both, cut, real = threading.Barrier(2, timeout=20), [], workflow.regenerate_clip

            def regenerate(spec, *args, **options):
                cut.append(spec)
                both.wait()
                return real(spec, *args, **options)

            with mock.patch.object(workflow, "regenerate_clip", regenerate):
                clips = list(service._evidence_clips([first, second, first], artifacts.VerifiedFile(source)))
        self.assertEqual([clip.start_ms for clip in clips], [3_000, 4_000, 3_000])
        self.assertEqual(clips[0], alone)
        self.assertEqual(len(cut), 2)

    def test_a_source_altered_between_two_clips_of_a_stage_stops_it(self):
        with analyzed(rows=THREE_KILLS[:1]) as (service, batch, _dossier):
            source = Path(batch["sources"][0]["source"])
            sha256, content, stat = artifacts.file_sha256(source), source.read_bytes(), source.stat()
            specs = [workflow.ClipSpec("1", sha256, start, start + 1_000) for start in (3_000, 4_000)]
            clips = service._evidence_clips(specs, artifacts.VerifiedFile(source))
            first = next(clips)
            source.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
            os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            self.assertEqual((source.stat().st_size, source.stat().st_mtime_ns), (stat.st_size, stat.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, "source"):
                next(clips)
            with service.store.session() as session:
                claims = set(session.execute(select(SourceEvidence.start_ms, SourceEvidence.end_ms)).all())
            self.assertIn((first.start_ms, first.end_ms), claims)
            self.assertNotIn((4_000, 5_000), claims)


class VerifiedFileTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "source.mp4"
        self.path.write_bytes(b"first")
        self.file = artifacts.VerifiedFile(self.path)
        self.first = artifacts.file_sha256(self.path)

    def reads_after(self, change):
        self.assertEqual(self.file.sha256(), self.first)
        change()
        with counted_hashes(self.path) as reads:
            value = self.file.sha256()
        self.assertEqual(value, artifacts.file_sha256(self.path))
        return len(reads)

    def test_an_unchanged_file_is_read_once(self):
        self.assertEqual(self.reads_after(lambda: None), 0)

    def test_each_file_starts_with_a_full_read(self):
        self.file.sha256()
        with counted_hashes(self.path) as reads:
            artifacts.VerifiedFile(self.path).sha256()
        self.assertEqual(len(reads), 1)

    def test_a_changed_size_is_read_again(self):
        self.assertEqual(self.reads_after(lambda: self.path.write_bytes(b"longer than before")), 1)

    def test_a_changed_modification_time_is_read_again(self):
        self.assertEqual(self.reads_after(lambda: os.utime(self.path, ns=(1, 1))), 1)

    def test_other_bytes_with_the_old_size_and_time_are_read_again(self):
        def alter():
            before = self.path.stat()
            self.path.write_bytes(b"other")
            os.utime(self.path, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertEqual(self.path.stat().st_mtime_ns, before.st_mtime_ns)

        self.assertEqual(self.reads_after(alter), 1)

    def test_another_file_moved_into_place_is_read_again(self):
        def swap():
            before = self.path.stat()
            other = self.path.with_name("other")
            other.write_bytes(b"other")
            os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
            os.replace(other, self.path)

        self.assertEqual(self.reads_after(swap), 1)

    def test_a_file_that_changed_while_it_was_read_is_read_again(self):
        real = artifacts.update_file_sha256

        def slow(digest, value):
            real(digest, value)
            self.path.write_bytes(b"later")

        with mock.patch.object(artifacts, "update_file_sha256", slow):
            self.assertEqual(self.file.sha256(), self.first)
        self.assertEqual(self.file.sha256(), artifacts.file_sha256(self.path))


if __name__ == "__main__":
    unittest.main()
