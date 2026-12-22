import subprocess
import tempfile
import unittest
from pathlib import Path

from wayfinder.extraction.automatic_broadcast import AutomaticCandidateStream
from wayfinder.extraction.broadcast_signals import iter_broadcast_intervals
from wayfinder.extraction.decode import DecodePlan
from wayfinder.indexer import MetadataCatalog, SeriesMetadata, SourceBinding


# Regression: ISSUE-001 — automatic sampling planned one frame past the real VOD tail
# Found by /qa on 2026-08-23
# Report: .gstack/qa-reports/qa-report-wayfinder-local-2026-08-23.md
class AutomaticBroadcastTailRegressionTests(unittest.TestCase):
    def test_exact_source_segments_skip_non_map_broadcast_ranges(self):
        stream = AutomaticCandidateStream(
            Path("fixture.mp4"),
            source_sha256="a" * 64,
            duration_ms=60_000,
            metadata=MetadataCatalog(
                aliases={"fnatic": ("fnatic",), "nrg": ("nrg",)},
                series=(SeriesMetadata("final", ("fnatic", "nrg"), ("Ascent",)),),
                source_segments=(
                    SourceBinding(
                        "final",
                        1,
                        "vlr",
                        "match-1",
                        "game-1",
                        "https://vlr.gg/1",
                        start_ms=10_000,
                        end_ms=20_000,
                        segment_review_status="unreviewed_candidate",
                    ),
                ),
            ),
        )

        self.assertEqual(stream.timestamps, tuple(range(10_000, 20_000, 1_000)))

    def test_sampling_stays_inside_the_last_complete_interval(self):
        stream = AutomaticCandidateStream(
            Path("fixture.mp4"),
            source_sha256="a" * 64,
            duration_ms=312_020,
            metadata=MetadataCatalog(aliases={}, series=()),
        )

        last_frame = DecodePlan.requested(
            timestamps_ms=(stream.timestamps[-1],)
        ).frame_indices(30_000 / 1_001)[0]

        self.assertEqual(stream.timestamps[-1], 311_000)
        self.assertLessEqual(last_frame, 9_350)

    def test_missing_video_where_two_chunks_meet_does_not_stop_the_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            recording = Path(directory) / "gap.mp4"
            subprocess.run(
                ("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=20:rate=10:size=320x180",
                 "-vf", "select='not(between(t,4.05,8.95))'", "-fps_mode", "passthrough", "-pix_fmt", "yuv420p",
                 str(recording)),
                check=True,
            )
            stream = AutomaticCandidateStream(
                recording,
                source_sha256="a" * 64,
                duration_ms=20_000,
                metadata=MetadataCatalog(aliases={}, series=()),
                ocr=lambda *_: "",
            )
            seen = []

            def samples():
                for sample in stream:
                    seen.append(sample.broadcast.timestamp_ms)
                    yield sample.broadcast

            list(iter_broadcast_intervals(samples(), end_ms=20_000))

        # One chunk ends at 7 s and the next starts at 8 s. The picture at 9 s is the nearest to both.
        self.assertEqual(stream.chunk_size, 8)
        self.assertEqual(seen, [0, 1_000, 2_000, 3_000, 4_000, *range(9_000, 20_000, 1_000)])


if __name__ == "__main__":
    unittest.main()
