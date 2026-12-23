"""Part "evidence": every counted round has a clip, and a notice says when, so that it blocks no more than it must."""
from __future__ import annotations

import unittest

from sqlalchemy import select

from tests.parts import TARGET, PartCase, waits_for
from tests.scoreboard_video import KILL_ROWS, app, recognize, show_rows
from wayfinder.domain import Artifact, SourceEvidence

SECOND = TARGET[1]


class EvidenceTests(PartCase):
    def analyzed(self, rows, **read):
        """The recording shows these killfeed rows, and only the names in the first ones can be read."""
        self.built = built = self.enterContext(app())
        show_rows(built, rows)
        built.recognize = recognize(rows[: read.pop("readable", len(rows))], **read)
        built.analysis()
        return self.part()

    @waits_for("evidence")
    def test_a_round_without_any_kill_is_counted_with_a_clip_of_its_end(self):
        part = self.analyzed(KILL_ROWS[:1])
        self.assertEqual([len(row["kills"]) for row in part["rounds"]], [1, 0])
        claim = self.claim("rounds_won", part=part)
        self.assertEqual(self.counted(claim)[:4], (1, 2, [1], [2]))
        with self.built.store.session() as session:
            for shown, row in zip((*claim["rounds"], *claim["against"]), part["rounds"]):
                spans = session.execute(select(SourceEvidence.start_ms, SourceEvidence.end_ms).join(
                    Artifact, SourceEvidence.artifact_id == Artifact.id).where(Artifact.sha256 == shown["clip"])).all()
                self.assertTrue(any(start <= row["resolution_ms"] < end for start, end in spans), (shown, spans))

    @waits_for("evidence")
    def test_an_unread_kill_line_after_the_first_kill_leaves_it_counted(self):
        part = self.second_round((25, 29), unread=(27, 29.8))
        self.assertEqual(self.claim("first_kills", player=SECOND, part=part)["count"], 1)

    @waits_for("evidence")
    def test_an_unread_kill_line_before_the_first_kill_leaves_it_unknown(self):
        part = self.second_round((27, 29.9), unread=(22.6, 24.2))
        self.assert_no_first_kill_counted(2, part=part)

    def second_round(self, kill, *, unread):
        part = self.analyzed((KILL_ROWS[0], kill, unread), readable=2)
        second = part["rounds"][1]
        self.assertIn("killfeed_row_unread", [row["kind"] for row in second["notices"]])
        self.assertEqual([kill["killer"] for kill in second["kills"]], [SECOND])
        return part


if __name__ == "__main__":
    unittest.main()
