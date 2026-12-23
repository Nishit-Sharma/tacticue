"""Where the clips of a round start in the recording, which gives a missed kill its time."""
from __future__ import annotations

import unittest

from sqlalchemy import select

from tests.parts import PartCase
from tests.scoreboard_video import app
from wayfinder.domain import Artifact, SourceEvidence


class ClipStartTests(PartCase):
    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        cls.built.analysis()

    def spans(self):
        with self.built.store.session() as session:
            return {sha: (start, end) for sha, start, end in session.execute(
                select(Artifact.sha256, SourceEvidence.start_ms, SourceEvidence.end_ms)
                .join(SourceEvidence, SourceEvidence.artifact_id == Artifact.id))}

    def test_every_clip_of_a_round_starts_where_the_saved_evidence_says(self):
        spans, rounds = self.spans(), self.part()["rounds"]
        for row in rounds:
            with self.subTest(round=row["round_number"]):
                self.assertTrue(set(row["kills"][0]["evidence_ids"]) <= row["clip_starts"].keys())
                self.assertEqual(row["clip_starts"], {sha: spans[sha][0] for sha in row["clip_starts"]})
        # A round's own clip starts somewhere else than the clip of its kill.
        self.assertGreater(len(set(rounds[0]["clip_starts"].values())), 1)

    def test_a_clip_whose_place_is_not_certain_gives_no_time(self):
        row = self.part()["rounds"][0]
        sha, = row["kills"][0]["evidence_ids"]
        others = row["clip_starts"].keys() - {sha}
        with self.built.store.session() as session:
            known = session.scalar(select(SourceEvidence).join(Artifact, Artifact.id == SourceEvidence.artifact_id)
                                   .where(Artifact.sha256 == sha))
            twice = SourceEvidence(source_id=known.source_id, artifact_id=known.artifact_id, source_sha256=known.source_sha256,
                                   start_ms=known.start_ms + 20_000, end_ms=known.end_ms + 20_000)
            session.add(twice)
            session.flush()
            added = twice.id
        try:
            self.assertEqual(self.part()["rounds"][0]["clip_starts"].keys(), others)
        finally:
            with self.built.store.session() as session:
                session.delete(session.get(SourceEvidence, added))
        # A file that was changed after it was saved shows nobody knows what.
        other, = others
        with self.built.store.session() as session:
            path = self.built.artifacts.resolve(session.scalar(select(Artifact).where(Artifact.sha256 == other)))
        saved = path.read_bytes()
        path.chmod(0o644)
        path.write_bytes(saved + b"changed")
        try:
            self.assertEqual(self.part()["rounds"][0]["clip_starts"].keys(), {sha})
        finally:
            path.write_bytes(saved)


if __name__ == "__main__":
    unittest.main()
