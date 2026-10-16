import json
import unittest
from unittest import mock
from pathlib import Path

import cv2
import numpy as np

from wayfinder.extraction import (
    BroadcastSample,
    BroadcastState,
    HUDSignal,
    TimerMode,
    annotate_hud_sequence,
    extract_broadcast_intervals,
    iter_broadcast_intervals,
)
from wayfinder.extraction.automatic_broadcast import BroadcastCandidateDetector
from wayfinder.extraction.contract import Frame
from wayfinder.indexer import MetadataCatalog, SeriesMetadata, build_broadcast_index


FIXTURE = Path(__file__).parent / "fixtures" / "broadcast_signals" / "replay_sequence.json"
AUTOMATIC_FIXTURE = (
    Path(__file__).parent
    / "fixtures"
    / "broadcast_signals"
    / "automatic_generated_cases.json"
)


def _metadata():
    return MetadataCatalog(
        aliases={
            "fnatic": ("fnatic",),
            "fnc": ("fnatic",),
            "giantx": ("giantx",),
            "gx": ("giantx",),
        },
        series=(SeriesMetadata("fnatic-giantx", ("fnatic", "giantx"), ("Ascent",)),),
    )


def _generated_pixels(kind):
    height, width = 360, 640
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    if kind in {"colorful_gameplay", "transient_hud_loss"}:
        rows, columns = np.indices((height, width))
        pixels[:, :, 0] = (columns * 3 + rows) % 255
        pixels[:, :, 1] = (columns + rows * 2) % 255
        pixels[:, :, 2] = (columns * 2 + rows * 3) % 255
    elif kind == "desk_digits":
        pixels[:] = (48, 72, 96)
        cv2.rectangle(pixels, (40, 80), (600, 320), (90, 45, 120), -1)
        cv2.putText(
            pixels, "DESK 12 8", (160, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.3,
            (245, 245, 245), 3,
        )
    elif kind in {"valid_hud", "replayed_hud"}:
        cv2.putText(
            pixels, "ROUND 1 0:50", (190, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (255, 255, 255), 2,
        )
        if kind == "replayed_hud":
            cv2.putText(
                pixels, "REPLAY", (480, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2,
            )
    elif kind == "map_slate":
        cv2.putText(
            pixels, "MAP ASCENT", (190, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
            (255, 255, 255), 3,
        )
    elif kind == "agent_select":
        cv2.putText(
            pixels, "AGENT SELECT", (170, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
            (255, 255, 255), 3,
        )
    elif kind in {"final_slate", "victory_slate", "live_terminal", "replay_terminal"}:
        text = {
            "final_slate": "MAP COMPLETE VICTORY",
            "victory_slate": "VICTORY",
            "live_terminal": "MAP COMPLETE",
            "replay_terminal": "MAP COMPLETE REPLAY",
        }[kind]
        cv2.putText(
            pixels, text, (90, 200), cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (255, 255, 255), 3,
        )
        if kind == "live_terminal":
            cv2.putText(
                pixels, "ROUND 1 0:50", (190, 38), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2,
            )
    elif kind == "structural_text":
        cv2.putText(
            pixels, "BROADCAST 12 8", (130, 200), cv2.FONT_HERSHEY_SIMPLEX,
            1.0, (255, 255, 255), 3,
        )
    return pixels


def _frame(kind, timestamp_ms):
    pixels = _generated_pixels(kind)
    return Frame("generated", timestamp_ms, timestamp_ms // 100, 640, 360, pixels)


def _detected(kind, timestamp_ms, *, scoreboard="", context=""):
    def ocr(_pixels, config):
        return scoreboard if "whitelist" in config else context

    detector = BroadcastCandidateDetector(_metadata(), ocr=ocr)
    sample = detector.detect(_frame(kind, timestamp_ms), source_sha256="a" * 64)
    return sample, detector.ocr_calls


class BroadcastSignalTests(unittest.TestCase):
    def test_stalled_broadcast_ocr_has_a_deadline_without_inventing_rounds(self):
        def stalled_read(_pixels, *, timeout=0, **_kwargs):
            self.assertGreater(timeout, 0, "OCR subprocesses need a deadline")
            self.assertLessEqual(timeout, 5)
            raise RuntimeError("Tesseract process timeout")

        detector = BroadcastCandidateDetector(_metadata())
        with mock.patch("pytesseract.image_to_string", side_effect=stalled_read):
            sample = detector.detect(_frame("valid_hud", 1000), source_sha256="a" * 64)
        self.assertGreater(detector.ocr_calls, 0)
        self.assertIsNone(sample.broadcast.hud.timer_seconds)
        self.assertIsNone(sample.official_map)
        self.assertFalse(sample.broadcast.post_map_slate)

    def test_victory_replay_and_live_overlay_banners_are_not_terminal(self):
        cases = (
            ("victory_slate", "", "VICTORY"),
            ("replay_terminal", "", "MAP COMPLETE REPLAY"),
            ("live_terminal", "ROUND 1 0:50", "MAP COMPLETE"),
        )
        for kind, scoreboard, context in cases:
            with self.subTest(kind=kind):
                sample, _calls = _detected(
                    kind, 0, scoreboard=scoreboard, context=context
                )
                self.assertFalse(sample.broadcast.post_map_slate)

        final_score, _calls = _detected(
            "final_slate", 1_000, context="FINAL SCORE 13 8"
        )
        self.assertTrue(final_score.broadcast.post_map_slate)

    def test_generated_layout_negatives_and_ocr_budget_fail_closed(self):
        fixture = json.loads(AUTOMATIC_FIXTURE.read_text(encoding="utf-8"))
        outputs = {
            "colorful_gameplay": ("", ""),
            "desk_digits": ("", "DESK 12 8"),
            "replayed_hud": ("ROUND 1 0:50", "REPLAY"),
            "transient_hud_loss": ("", ""),
            "map_slate": ("", "MAP ASCENT"),
            "agent_select": ("", "AGENT SELECT"),
            "final_slate": ("", "MAP COMPLETE VICTORY"),
        }
        for index, row in enumerate(fixture["cases"]):
            scoreboard, context = outputs[row["kind"]]
            sample, calls = _detected(
                row["kind"], index * 1_000, scoreboard=scoreboard, context=context
            )
            self.assertLessEqual(calls, row["max_ocr_calls"], row["kind"])
            if row["expected"] == "unknown":
                self.assertFalse(sample.broadcast.post_map_slate, row["kind"])
                self.assertFalse(sample.broadcast.map_or_agent_select_slate, row["kind"])
                self.assertFalse(sample.broadcast.observer_feed, row["kind"])
            elif row["expected"] == "replay":
                self.assertTrue(sample.broadcast.replay_bug)
                self.assertFalse(sample.broadcast.observer_feed)
            elif row["expected"] == "pre_map":
                self.assertTrue(sample.broadcast.map_or_agent_select_slate)
            else:
                self.assertTrue(sample.broadcast.post_map_slate)

    def test_structural_text_and_transient_hud_loss_never_end_a_map(self):
        structural, _calls = _detected("structural_text", 0, context="12 8")
        self.assertFalse(structural.broadcast.post_map_slate)

        live_detector = BroadcastCandidateDetector(
            _metadata(),
            ocr=lambda _pixels, config: "ROUND 1 0:50" if "whitelist" in config else "",
        )
        samples = [
            live_detector.detect(_frame("valid_hud", 0), source_sha256="b" * 64),
            live_detector.detect(_frame("valid_hud", 1_000), source_sha256="b" * 64),
            live_detector.detect(_frame("transient_hud_loss", 2_000), source_sha256="b" * 64),
            live_detector.detect(_frame("transient_hud_loss", 3_000), source_sha256="b" * 64),
            live_detector.detect(_frame("valid_hud", 4_000), source_sha256="b" * 64),
            live_detector.detect(_frame("valid_hud", 5_000), source_sha256="b" * 64),
        ]
        intervals = extract_broadcast_intervals(
            [sample.broadcast for sample in samples], end_ms=6_000
        )
        self.assertNotIn(BroadcastState.MAP_END, [row.state for row in intervals])
        self.assertIn(BroadcastState.UNKNOWN, [row.state for row in intervals])

    def test_repeated_explicit_markers_can_finish_only_candidate_truth(self):
        samples = []
        for timestamp in (0, 1_000):
            samples.append(_detected("map_slate", timestamp, context="MAP ASCENT")[0])
        for timestamp in (2_000, 3_000):
            samples.append(
                _detected("valid_hud", timestamp, scoreboard="ROUND 1 0:50")[0]
            )
        for timestamp in (4_000, 5_000):
            samples.append(
                _detected("final_slate", timestamp, context="MAP COMPLETE VICTORY")[0]
            )
        index = build_broadcast_index(
            samples,
            source_key="c" * 64,
            end_ms=6_000,
            metadata=_metadata(),
            target_team="fnatic",
        )
        self.assertEqual(len(index.map_games), 1)
        self.assertTrue(index.map_games[0].terminal_map_end)
        self.assertEqual(index.map_games[0].official_map, "Ascent")

    def test_replay_and_both_wipes_are_intervals_despite_valid_replayed_hud(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        samples = []
        for row in fixture["samples"]:
            hud = HUDSignal(
                timestamp_ms=row["timestamp_ms"],
                overlay_present=row.get("overlay_present"),
                left_score=row.get("left_score"),
                right_score=row.get("right_score"),
                confidence=0.9,
                evidence=("reviewed_sequence_fixture",),
            )
            samples.append(
                BroadcastSample(
                    timestamp_ms=row["timestamp_ms"],
                    hud=hud,
                    observer_feed=row.get("observer_feed"),
                    replay_bug=row.get("replay_bug"),
                    wipe_transition=row.get("wipe_transition"),
                    desk_layout=row.get("desk_layout"),
                    confidence=0.9,
                )
            )

        intervals = extract_broadcast_intervals(samples, end_ms=fixture["end_ms"])
        streamed = tuple(iter_broadcast_intervals(samples, end_ms=fixture["end_ms"]))

        self.assertEqual(
            [(row.start_ms, row.end_ms, row.state.value) for row in intervals],
            [tuple(row) for row in fixture["expected"]],
        )
        self.assertEqual(
            [(row.start_ms, row.end_ms, row.state) for row in streamed],
            [(row.start_ms, row.end_ms, row.state) for row in intervals],
        )
        self.assertEqual(intervals[3].state, BroadcastState.REPLAY)
        self.assertIn("replay_bug", intervals[3].evidence)

    def test_digits_on_desk_and_overlay_loss_do_not_imply_live(self):
        samples = [
            BroadcastSample(
                timestamp_ms=0,
                desk_layout=True,
                observer_feed=False,
                hud=HUDSignal(
                    0,
                    overlay_present=False,
                    left_score=12,
                    right_score=8,
                    confidence=0.8,
                ),
                confidence=0.8,
            ),
            BroadcastSample(
                timestamp_ms=500,
                desk_layout=True,
                observer_feed=False,
                hud=HUDSignal(
                    500,
                    overlay_present=False,
                    left_score=12,
                    right_score=8,
                    confidence=0.8,
                ),
                confidence=0.8,
            ),
            BroadcastSample(
                timestamp_ms=1000,
                observer_feed=True,
                hud=HUDSignal(1000, overlay_present=False, confidence=0.5),
                confidence=0.5,
            ),
            BroadcastSample(
                timestamp_ms=1500,
                observer_feed=True,
                hud=HUDSignal(1500, overlay_present=False, confidence=0.5),
                confidence=0.5,
            ),
        ]

        intervals = extract_broadcast_intervals(samples, end_ms=2000)

        self.assertEqual(intervals[0].state, BroadcastState.DESK_INTERMISSION)
        self.assertIn("hud_values_without_overlay", intervals[0].conflicts)
        self.assertEqual(intervals[1].state, BroadcastState.UNKNOWN)
        self.assertIn("observer_feed_without_hud_overlay", intervals[1].conflicts)

    def test_hud_missing_values_stay_none_and_transitions_are_evidence(self):
        signals = annotate_hud_sequence(
            [
                HUDSignal(
                    0,
                    True,
                    left_score=5,
                    right_score=4,
                    timer_seconds=42,
                    timer_mode=TimerMode.LIVE,
                ),
                HUDSignal(
                    500,
                    True,
                    left_score=None,
                    right_score=4,
                    timer_seconds=None,
                    timer_mode=None,
                ),
                HUDSignal(
                    1000,
                    True,
                    left_score=6,
                    right_score=4,
                    timer_seconds=100,
                    timer_mode=TimerMode.SETUP,
                ),
                HUDSignal(
                    1500,
                    True,
                    left_score=4,
                    right_score=4,
                    timer_seconds=99,
                    timer_mode=TimerMode.LIVE,
                ),
            ]
        )

        self.assertIsNone(signals[1].left_score)
        self.assertIsNone(signals[1].timer_seconds)
        self.assertIsNone(signals[1].timer_mode)
        self.assertIn("left_score_increment", signals[2].evidence)
        self.assertIn("implausible_score_transition", signals[3].conflicts)


if __name__ == "__main__":
    unittest.main()
