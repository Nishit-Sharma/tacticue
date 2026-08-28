import unittest
from pathlib import Path

from wayfinder.extraction.automatic_broadcast import AutomaticCandidateStream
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


if __name__ == "__main__":
    unittest.main()
