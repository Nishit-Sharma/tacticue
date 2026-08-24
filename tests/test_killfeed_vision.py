import unittest
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import numpy as np

from wayfinder.extraction.contract import CoverageState, Frame
from wayfinder.extraction.killfeed import (
    KillfeedIconRead,
    KillfeedReader,
    KillfeedTracker,
    OCRRead,
    RosterPlayer,
    TRADE_RULE_VERSION,
    _structural_presence,
    _tesseract_ocr,
    add_trade_candidates,
)
from wayfinder.extraction.layouts import (
    LayoutProfile,
    LayoutRegion,
    NormalizedROI,
)
from wayfinder.extraction.observations import ObservationKind, TeamRole


def _layout(layout_id="layout-a"):
    return LayoutProfile(
        layout_id,
        "1.0",
        "package-a",
        120,
        60,
        (),
        (LayoutRegion("killfeed", NormalizedROI(0.5, 0.0, 0.5, 1.0)),),
    )


def _frame(timestamp_ms):
    pixels = np.zeros((60, 120, 3), dtype=np.uint8)
    pixels[:, 60:] = 255
    return Frame("source", timestamp_ms, timestamp_ms // 100, 120, 60, pixels)


ROSTER = (
    RosterPlayer("Alpha", TeamRole.TARGET, "Jett"),
    RosterPlayer("Bravo", TeamRole.TARGET, "Sova"),
    RosterPlayer("Charlie", TeamRole.OPPONENT, "Omen"),
    RosterPlayer("Delta", TeamRole.OPPONENT, "Raze"),
)


class KillfeedVisionTests(unittest.TestCase):
    def test_presence_gate_requires_both_broadcast_team_colors(self):
        row = np.zeros((36, 100, 3), dtype=np.uint8)
        row[:, :50] = (80, 80, 210)
        row[:, 50:] = (160, 180, 100)
        self.assertGreater(_structural_presence(row), 0.2)
        self.assertEqual(_structural_presence(np.zeros_like(row)), 0.0)

    def test_default_ocr_keeps_the_longest_name_token_and_its_confidence(self):
        adapter = SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=lambda *_args, **_kwargs: {
                "text": ("FNC", "Alfajer", ""),
                "conf": (80, 44, -1),
            },
        )
        with mock.patch.dict(sys.modules, {"pytesseract": adapter}):
            self.assertEqual(_tesseract_ocr(np.zeros((36, 230, 3)), "killer"), OCRRead("Alfajer", 0.44))

    def test_reader_binds_unique_roster_names_and_only_explicit_icons(self):
        def ocr(_pixels, field):
            return OCRRead("Alpha" if field == "killer" else "Charlie", 0.99)

        reader = KillfeedReader(
            ocr=ocr,
            row_presence=lambda _pixels: 0.98,
            icons=lambda _pixels: KillfeedIconRead(
                confidence=0.97,
                weapon="Vandal",
                headshot=True,
                wallbang=False,
                environmental=False,
                assist_tokens=("Bravo",),
            ),
            row_count=1,
        )

        sample = reader.read(
            _frame(1_000),
            _layout(),
            ROSTER,
            round_id="round-1",
        )

        self.assertEqual(len(sample.rows), 1)
        row = sample.rows[0]
        self.assertEqual((row.killer.player, row.victim.player), ("Alpha", "Charlie"))
        self.assertEqual((row.killer.agent, row.victim.agent), ("Jett", "Omen"))
        self.assertEqual(row.assists, ("Bravo",))
        self.assertTrue(row.icon.headshot)
        self.assertTrue(row.evidence[0].startswith("crop-sha256:"))

    def test_reader_fails_closed_for_ambiguous_or_missing_ocr(self):
        ambiguous = ROSTER + (RosterPlayer("Alphaa", TeamRole.TARGET, "Neon"),)
        reader = KillfeedReader(
            ocr=lambda _pixels, field: OCRRead(
                "Alpha" if field == "killer" else "Charlie", 0.99
            ),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
            match_margin=0.2,
        )
        self.assertFalse(
            reader.read(_frame(1_000), _layout(), ambiguous, round_id="round-1").rows
        )

        no_ocr = KillfeedReader(row_presence=lambda _pixels: 1.0, row_count=1)
        self.assertFalse(
            no_ocr.read(_frame(1_000), _layout(), ROSTER, round_id="round-1").rows
        )

        mismatched = replace(_frame(1_000), width=121)
        result = reader.read(mismatched, _layout(), ROSTER, round_id="round-1")
        self.assertEqual(result.coverage, CoverageState.UNKNOWN_LAYOUT)
        self.assertFalse(result.rows)

    def test_icon_jitter_does_not_duplicate_one_persistent_row(self):
        reads = iter(
            (
                KillfeedIconRead(0.99, weapon="Vandal", headshot=True),
                KillfeedIconRead(0.99, weapon="Vandal", headshot=None),
            )
        )
        reader = KillfeedReader(
            ocr=lambda _pixels, field: OCRRead(
                "Alpha" if field == "killer" else "Charlie", 0.99
            ),
            row_presence=lambda _pixels: 1.0,
            icons=lambda _pixels: next(reads),
            row_count=1,
        )
        tracker = KillfeedTracker()
        first = reader.read(_frame(1_000), _layout(), ROSTER, round_id="round-1")
        second = reader.read(_frame(1_100), _layout(), ROSTER, round_id="round-1")
        tracker.observe(first)
        tracker.observe(second)
        self.assertEqual(tracker.observe(replace(second, timestamp_ms=1_200, rows=())), ())
        facts = tracker.observe(replace(second, timestamp_ms=5_101, rows=()))
        self.assertEqual(len(facts), 1)
        self.assertTrue(facts[0].value.headshot)

    def test_tracker_emits_one_visibility_interval_and_resets_on_replay(self):
        reader = KillfeedReader(
            ocr=lambda _pixels, field: OCRRead(
                "Alpha" if field == "killer" else "Charlie", 0.99
            ),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )
        tracker = KillfeedTracker()

        first = reader.read(_frame(1_000), _layout(), ROSTER, round_id="round-1")
        second = reader.read(_frame(1_100), _layout(), ROSTER, round_id="round-1")
        gone = replace(second, timestamp_ms=1_200, rows=())
        self.assertEqual(tracker.observe(first), ())
        self.assertEqual(tracker.observe(second), ())
        self.assertEqual(tracker.observe(gone), ())
        facts = tracker.observe(replace(gone, timestamp_ms=5_101))

        self.assertEqual(len(facts), 1)
        fact = facts[0]
        self.assertEqual(fact.kind, ObservationKind.KILL)
        self.assertEqual((fact.timestamp_ms, fact.end_ms), (1_000, 1_101))
        self.assertEqual(
            (fact.value.first_seen_ms, fact.value.last_visible_ms), (1_000, 1_100)
        )

        later = replace(first, timestamp_ms=6_000)
        tracker.observe(later)
        replay = replace(later, timestamp_ms=6_150, coverage=CoverageState.REPLAY, rows=())
        self.assertEqual(len(tracker.observe(replay)), 1)
        resumed = replace(later, timestamp_ms=6_200)
        self.assertEqual(tracker.observe(resumed), ())
        self.assertEqual(tracker.observe(replace(resumed, timestamp_ms=6_300, rows=())), ())
        self.assertEqual(tracker.flush(), ())

    def test_round_scoped_trade_keeps_versioned_rule(self):
        tracker = KillfeedTracker(max_gap_ms=0)
        reader = KillfeedReader(
            ocr=lambda _pixels, field: OCRRead(
                "Alpha" if field == "killer" else "Charlie", 0.99
            ),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )
        one = reader.read(_frame(1_000), _layout(), ROSTER, round_id="round-1")
        self.assertEqual(tracker.observe(one), ())
        first = tracker.observe(replace(one, timestamp_ms=1_100, rows=()))[0]
        reverse_reader = KillfeedReader(
            ocr=lambda _pixels, field: OCRRead(
                "Delta" if field == "killer" else "Alpha", 0.99
            ),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )
        two = reverse_reader.read(_frame(2_000), _layout(), ROSTER, round_id="round-1")
        second = tracker.observe(two)
        self.assertEqual(second, ())
        second_fact = tracker.observe(replace(two, timestamp_ms=2_100, rows=()))[0]

        derived = add_trade_candidates(
            (first, second_fact), group_key=lambda _fact: "round-1"
        )
        trade = next(row for row in derived if row.kind == ObservationKind.TRADE)
        self.assertEqual(trade.rule_version, TRADE_RULE_VERSION)
        groups = {first.detection_id: "round-1", second_fact.detection_id: "round-2"}
        self.assertFalse(
            any(
                row.kind == ObservationKind.TRADE
                for row in add_trade_candidates(
                    (first, second_fact), group_key=lambda fact: groups[fact.detection_id]
                )
            )
        )


if __name__ == "__main__":
    unittest.main()
