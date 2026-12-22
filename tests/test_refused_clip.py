"""One detected event without a usable clip is left out and named; reviewed events and altered files still stop."""
import subprocess
import unittest
from dataclasses import replace
from unittest import mock

from backend import workflow
from sqlalchemy import select
from tests.killfeed_video import analyzed, players, text_reader
from wayfinder.domain import Detection


ROWS = ((4, 8), (20, 24))
# Pictures are missing here, inside the clip of the second kill only.
HOLE = "select='not(between(t,18,19.5))'"


def cut_from_a_source_with_a_hole(root, source):
    """Cut every clip from a copy of the source that lost 1.5 seconds of video."""

    real, damaged = workflow.regenerate_clip, root / "damaged.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-vf", HOLE, "-fps_mode", "passthrough",
                    "-c:v", "libx264", "-preset", "ultrafast", "-y", str(damaged)], check=True)
    mock.patch.object(
        workflow, "regenerate_clip",
        lambda spec, _source, artifacts, **options: real(spec, damaged, artifacts, **options),
    ).start()


def second_kill(spec):
    """The clip of the second detected kill starts three seconds before it."""

    return abs(spec.start_ms - 17_000) <= 200


def alter_the_clip(_root, _source):
    real = workflow.regenerate_clip

    def damage(spec, source, artifacts, **options):
        clip = real(spec, source, artifacts, **options)
        if second_kill(spec):
            artifacts.resolve(clip).write_bytes(b"altered")
        return clip

    mock.patch.object(workflow, "regenerate_clip", damage).start()


def expect_another_source(_root, _source):
    real = workflow.regenerate_clip

    def mismatch(spec, source, artifacts, **options):
        if second_kill(spec):
            spec = replace(spec, source_sha256="b" * 64)
        return real(spec, source, artifacts, **options)

    mock.patch.object(workflow, "regenerate_clip", mismatch).start()


def kills(source):
    return [row["value"] for row in source["result"]["analysis"]["observations"] if row["kind"] == "combat"]


class RefusedClipTests(unittest.TestCase):
    def test_only_the_detected_event_without_a_clip_is_left_out_and_named(self):
        target, opponent = players()
        with analyzed(rows=ROWS, patches=(cut_from_a_source_with_a_hole,)) as (service, batch, dossier):
            source = batch["sources"][0]
            self.assertIsNone(source.get("error"))
            self.assertEqual(batch["status"], "completed")
            self.assertEqual(kills(source), [f"{target[0]}->{opponent[0]}"])
            for unknowns in (source["result"]["analysis"]["unknowns"], dossier["unknowns"]):
                notices = [row for row in unknowns if "left out" in row]
                self.assertEqual(len(notices), 1, unknowns)
                self.assertIn("Ascent round 2", notices[0])
                self.assertIn("kill at 0:00:20", notices[0])
                self.assertIn("does not cover", notices[0])
            for row in source["result"]["analysis"]["observations"]:
                for evidence_id in row["evidence_ids"]:
                    self.assertTrue(service.evidence_artifact(evidence_id)[0].is_file())

    def test_two_events_in_one_second_are_named_separately(self):
        target, opponent = players()
        hole = "select='not(between(t,5.8,7.5))'"
        with mock.patch(f"{__name__}.HOLE", hole), analyzed(
            rows=((8, 12), (8.5, 12)), patches=(cut_from_a_source_with_a_hole,)
        ) as (_service, batch, dossier):
            source = batch["sources"][0]
            self.assertEqual(kills(source), [])
            for unknowns in (source["result"]["analysis"]["unknowns"], dossier["unknowns"]):
                notices = [row for row in unknowns if "left out" in row]
                self.assertEqual(len(notices), 2, unknowns)
                for notice, moment, killer, victim in zip(
                    notices, ("0:00:08.000", "0:00:08.500"), target, opponent
                ):
                    self.assertIn(f"kill at {moment} ({killer} killed {victim})", notice)

    def test_a_trade_is_left_out_with_the_kill_it_rests_on(self):
        target, opponent = players()
        pairs = ((target[0], opponent[0]), (opponent[1], target[0]))
        for hole, kept in (("5.2,6.8", ["kill"]), ("50,51", ["kill", "kill", "trade"])):
            with self.subTest(hole=hole), mock.patch(
                f"{__name__}.HOLE", f"select='not(between(t,{hole}))'"
            ), analyzed(
                rows=((8, 11.9), (11, 11.9)), recognize=text_reader(pairs), patches=(cut_from_a_source_with_a_hole,)
            ) as (service, batch, _dossier):
                analysis = batch["sources"][0]["result"]["analysis"]
                self.assertEqual(
                    sorted(row["attributes"]["vision_kind"] for row in analysis["observations"]
                           if row["kind"] == "combat"),
                    kept,
                )
                notices = [row for row in analysis["unknowns"] if "left out" in row]
                self.assertEqual(len(notices), 3 - len(kept), notices)
                if notices:
                    self.assertIn(f"kill at 0:00:08.000 ({target[0]} killed {opponent[0]})", notices[0])
                    self.assertIn("trade at 0:00:11.000", notices[1])
                with service.store.session() as session:
                    clips = [
                        {item for item in row.output_json.get("evidence", ()) if item.startswith("clip-sha256:")}
                        for row in session.scalars(select(Detection))
                        if row.label == "kill"
                    ]
                self.assertEqual([len(row) for row in clips], [1] * kept.count("kill"))

    def test_a_reviewed_event_without_a_clip_stops_the_source(self):
        with analyzed(rows=ROWS[:1], reviewed_ms=20_500, patches=(cut_from_a_source_with_a_hole,)) as (
            _service, batch, _dossier,
        ):
            source = batch["sources"][0]
            self.assertNotEqual(batch["status"], "completed")
            self.assertIn("does not cover", source["error"])
            self.assertIsNone(source["result"])

    def test_a_hash_mismatch_on_a_detected_event_stops_the_source(self):
        for patch, message in ((alter_the_clip, "integrity"), (expect_another_source, "recorded fingerprint")):
            with self.subTest(message=message), analyzed(rows=ROWS, patches=(patch,)) as (_service, batch, _dossier):
                source = batch["sources"][0]
                self.assertNotEqual(batch["status"], "completed")
                self.assertIn(message, source["error"])
                self.assertIsNone(source["result"])


if __name__ == "__main__":
    unittest.main()
