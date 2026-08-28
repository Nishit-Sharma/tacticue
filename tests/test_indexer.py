import tempfile
import unittest
from pathlib import Path

from wayfinder.artifacts import ArtifactStore
from wayfinder.extraction import BroadcastSample, HUDSignal
from wayfinder.indexer import (
    IndexSample,
    MetadataCatalog,
    SeriesMetadata,
    SourceBinding,
    build_broadcast_index,
)
from wayfinder.pipeline import BroadcastIndexPipeline
from wayfinder.store import WayfinderStore


def catalog():
    return MetadataCatalog(
        aliases={
            "fnatic": ("fnatic",),
            "fnc": ("fnatic",),
            "giantx": ("giantx",),
            "gx": ("giantx",),
            "liquid": ("liquid",),
            "navi": ("navi",),
        },
        series=(
            SeriesMetadata("fnatic-giantx", ("fnatic", "giantx"), ("Ascent", "Haven")),
            SeriesMetadata("liquid-navi", ("liquid", "navi"), ("Bind",)),
        ),
    )


def sample(timestamp, state, teams=None, official_map=None, confidence=0.95):
    left, right = teams or (None, None)
    hud = HUDSignal(
        timestamp,
        overlay_present=state == "live",
        left_team_name=left,
        right_team_name=right,
        confidence=confidence,
    )
    markers = {
        "pre": {"map_or_agent_select_slate": True},
        "live": {"observer_feed": True},
        "end": {"post_map_slate": True},
        "replay": {"replay_bug": True},
        "desk": {"desk_layout": True},
    }[state]
    return IndexSample(
        BroadcastSample(timestamp, hud=hud, confidence=confidence, **markers),
        official_map=official_map,
    )


def map_samples(start, teams, official_map, terminal=True):
    rows = [
        sample(start, "pre", teams, official_map),
        sample(start + 1_000, "pre", teams, official_map),
        sample(start + 2_000, "live", teams),
        sample(start + 3_000, "live", teams),
    ]
    if terminal:
        rows.extend(
            [
                sample(start + 4_000, "end"),
                sample(start + 5_000, "end"),
            ]
        )
    return rows


class BroadcastIndexerTests(unittest.TestCase):
    def test_exact_broadcast_segments_require_live_evidence(self):
        metadata = MetadataCatalog(
            aliases=catalog().aliases,
            series=catalog().series,
            source_segments=(
                SourceBinding(
                    "fnatic-giantx",
                    1,
                    "vlr",
                    "match-1",
                    "game-1",
                    "https://vlr.gg/1",
                    start_ms=0,
                    end_ms=2_000,
                    segment_review_status="unreviewed_candidate",
                ),
                SourceBinding(
                    "fnatic-giantx",
                    2,
                    "vlr",
                    "match-1",
                    "game-2",
                    "https://vlr.gg/1",
                    start_ms=4_000,
                    end_ms=6_000,
                    segment_review_status="unreviewed_candidate",
                ),
            ),
        )
        rows = [
            sample(0, "live"),
            sample(1_000, "live"),
            sample(2_000, "desk"),
            sample(3_000, "desk"),
            sample(4_000, "live"),
            sample(5_000, "live"),
            sample(6_000, "live"),
            sample(7_000, "live"),
        ]

        index = build_broadcast_index(
            rows,
            source_key="bound-broadcast",
            end_ms=8_000,
            metadata=metadata,
            target_team="Fnatic",
        )

        self.assertEqual(
            [(row.ordinal, row.official_map) for row in index.selected_map_games],
            [(1, "Ascent"), (2, "Haven")],
        )
        self.assertTrue(
            all(
                "segment_review_status:unreviewed_candidate" in row.identity_evidence
                for row in index.map_games
            )
        )

    def test_exact_map_binding_keeps_audience_interstitial_inside_one_map(self):
        metadata = MetadataCatalog(
            aliases=catalog().aliases,
            series=catalog().series,
            source_binding=SourceBinding(
                "fnatic-giantx", 1, "vlr", "match-1", "game-1", "https://vlr.gg/1"
            ),
        )
        rows = [
            sample(0, "live", ("Fnatic", "GiantX"), confidence=0.6),
            sample(1_000, "live", ("Fnatic", "GiantX"), confidence=0.6),
            sample(2_000, "desk"),
            sample(3_000, "desk"),
            sample(4_000, "live", ("Fnatic", "GiantX"), confidence=0.6),
            sample(5_000, "live", ("Fnatic", "GiantX"), confidence=0.6),
        ]

        index = build_broadcast_index(
            rows,
            source_key="bound-map",
            end_ms=6_000,
            metadata=metadata,
            target_team="Fnatic",
        )

        self.assertEqual(len(index.map_games), 1)
        self.assertTrue(index.map_games[0].selected_for_deep_analysis)
        self.assertEqual(index.map_games[0].confidence, 1.0)
        self.assertEqual((index.map_games[0].start_ms, index.map_games[0].end_ms), (0, 6_000))

    def test_one_map_highlights_and_unrelated_content_stay_auditable(self):
        rows = map_samples(0, ("FNC", "GX"), "Ascent")
        rows.extend(
            [
                sample(6_000, "replay"),
                sample(7_000, "replay"),
                sample(8_000, "live"),
                sample(9_000, "live"),
                sample(10_000, "desk"),
                sample(11_000, "desk"),
            ]
        )

        index = build_broadcast_index(
            rows,
            source_key="one-map",
            end_ms=12_000,
            metadata=catalog(),
            target_team="Fnatic",
        )

        self.assertEqual(len(index.intervals), 6)
        self.assertEqual(len(index.map_games), 2)
        self.assertEqual(index.map_games[0].official_map, "Ascent")
        self.assertTrue(index.map_games[0].selected_for_deep_analysis)
        self.assertFalse(index.map_games[1].selected_for_deep_analysis)
        self.assertIn("team_identity_unresolved", index.map_games[1].ambiguities)

    def test_multi_map_and_later_series_continue_after_each_map_end(self):
        rows = []
        rows.extend(map_samples(0, ("Fnatic", "GiantX"), "Ascent"))
        rows.extend(map_samples(6_000, ("Fnatic", "GiantX"), "Haven"))
        rows.extend(map_samples(12_000, ("Liquid", "NAVI"), "Bind"))

        queued = []
        index = build_broadcast_index(
            rows,
            source_key="broadcast",
            end_ms=18_000,
            metadata=catalog(),
            target_team="Fnatic",
            on_ready=queued.append,
        )

        self.assertEqual(
            [(row.series_key, row.ordinal) for row in index.map_games],
            [("fnatic-giantx", 1), ("fnatic-giantx", 2), ("liquid-navi", 1)],
        )
        self.assertEqual([row.official_map for row in queued], ["Ascent", "Haven"])
        self.assertEqual(len({row.deep_queue_key for row in queued}), 2)

    def test_queue_is_progressive_and_eof_does_not_create_a_complete_map(self):
        seen = []
        ready = []
        progress = []
        rows = map_samples(0, ("Fnatic", "GiantX"), "Ascent")
        rows.extend(map_samples(6_000, ("Fnatic", "GiantX"), "Haven", terminal=False))

        def stream():
            for row in rows:
                seen.append(row.timestamp_ms)
                yield row

        index = build_broadcast_index(
            stream(),
            source_key="progressive",
            end_ms=10_000,
            metadata=catalog(),
            target_team="Fnatic",
            on_ready=lambda row: ready.append((row.end_ms, seen[-1])),
            on_progress=lambda done, total, _found, _ready: progress.append((done, total)),
        )

        self.assertLess(ready[0][1], rows[-1].timestamp_ms)
        self.assertEqual(progress[-1][0], progress[-1][1])
        self.assertFalse(index.map_games[-1].terminal_map_end)
        self.assertTrue(index.map_games[-1].selected_for_deep_analysis)

    def test_nine_hour_work_is_bounded_by_sample_count(self):
        rows = [sample(timestamp, "desk") for timestamp in range(0, 9 * 60 * 60 * 1000, 60_000)]

        index = build_broadcast_index(
            rows,
            source_key="nine-hour",
            end_ms=9 * 60 * 60 * 1000,
            metadata=catalog(),
            target_team="Fnatic",
        )

        self.assertEqual(index.sample_count, 540)
        self.assertEqual(len(index.intervals), 1)
        self.assertEqual(index.map_games, ())

    def test_completed_index_is_reused_after_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = ArtifactStore(root / "artifacts")
            store = WayfinderStore(root / "wayfinder.sqlite3")
            calls = []

            def rows():
                calls.append("sampled")
                return map_samples(0, ("Fnatic", "GiantX"), "Ascent")

            first = BroadcastIndexPipeline(store=store, artifacts=artifacts).run(
                job_key="job",
                source_key="source-sha",
                signal_key="signals-v1",
                end_ms=6_000,
                samples=rows,
                metadata=catalog(),
                target_team="Fnatic",
            )
            store.close()

            reopened = WayfinderStore(root / "wayfinder.sqlite3")
            second = BroadcastIndexPipeline(store=reopened, artifacts=artifacts).run(
                job_key="job",
                source_key="source-sha",
                signal_key="signals-v1",
                end_ms=6_000,
                samples=rows,
                metadata=catalog(),
                target_team="Fnatic",
            )

            self.assertFalse(first.resumed)
            self.assertTrue(second.resumed)
            self.assertEqual(calls, ["sampled"])
            self.assertEqual(first.index, second.index)
            reopened.close()


if __name__ == "__main__":
    unittest.main()
