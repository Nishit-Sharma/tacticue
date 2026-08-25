import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from wayfinder.extraction.contract import CoverageState, Frame
from wayfinder.extraction.killfeed import OCRRead, RosterPlayer
from wayfinder.extraction.layouts import LayoutProfile, LayoutRegion, NormalizedROI
from wayfinder.extraction.objective import (
    ObjectiveIndicator,
    ObjectiveReader,
    ObjectiveTracker,
    SiteRead,
    read_objective_indicator_candidate,
)
from wayfinder.extraction.observations import ObjectiveEvent, TeamRole
from wayfinder.rounds import SpikeState


ROSTER = (
    RosterPlayer("Alpha", TeamRole.TARGET, "Jett"),
    RosterPlayer("Bravo", TeamRole.TARGET, "Sova"),
    RosterPlayer("Charlie", TeamRole.OPPONENT, "Omen"),
)
REAL_VOD = (
    Path(__file__).parents[1]
    / "data"
    / "MKOI vs FNC - VCT EMEA 2025 Stage 2 - W2 D3 - Map 1"
    / "video"
    / "MKOI vs. FNC - VCT EMEA 2025 Stage 2 - W2 D3 - Map 1.mp4"
)


def _layout(layout_id="layout-a"):
    return LayoutProfile(
        layout_id,
        "1.0",
        "package-a",
        100,
        50,
        (),
        (LayoutRegion("objective", NormalizedROI(0.4, 0.0, 0.2, 0.4)),),
    )


def _frame(timestamp_ms):
    return Frame(
        "source",
        timestamp_ms,
        timestamp_ms // 100,
        100,
        50,
        np.full((50, 100, 3), 127, dtype=np.uint8),
    )


def _sample(state, timestamp_ms, *, terminal=None, player="Alpha", site=None):
    reader = ObjectiveReader(
        indicator=lambda _pixels: ObjectiveIndicator(state, 0.999, terminal=terminal),
        ocr=lambda _pixels, _field: OCRRead(player, 0.99),
        site=(lambda _frame, _layout: site),
    )
    return reader.read(_frame(timestamp_ms), _layout(), ROSTER, round_id="round-1")


class ObjectiveVisionTests(unittest.TestCase):
    def test_candidate_indicator_ignores_red_round_clock_and_requires_spike_icon(self):
        red_clock = np.zeros((152, 212, 3), dtype=np.uint8)
        red_clock[10:42, 75:135] = (0, 0, 255)
        planted_bgr = red_clock.copy()
        planted_bgr[58:92, 82:130] = (0, 0, 255)
        planted_rgb = red_clock.copy()
        planted_rgb[58:92, 82:130] = (255, 0, 0)

        self.assertEqual(
            read_objective_indicator_candidate(red_clock).state,
            SpikeState.NOT_PLANTED,
        )
        self.assertEqual(
            read_objective_indicator_candidate(planted_bgr).state,
            SpikeState.PLANTED,
        )
        self.assertEqual(
            read_objective_indicator_candidate(planted_rgb).state,
            SpikeState.PLANTED,
        )

    def test_direct_not_planted_to_planted_transition_emits_plant(self):
        tracker = ObjectiveTracker(confirmations=1)
        tracker.observe(_sample(SpikeState.NOT_PLANTED, 1_000, player=""))

        facts = tracker.observe(_sample(SpikeState.PLANTED, 2_000, player=""))

        self.assertEqual([fact.value.event for fact in facts], [ObjectiveEvent.PLANT])

    @unittest.skipUnless(REAL_VOD.is_file(), "tracked five-minute VOD is unavailable")
    def test_real_vod_low_clock_is_not_a_plant_and_spike_icon_is(self):
        import cv2

        capture = cv2.VideoCapture(str(REAL_VOD))
        states = []
        try:
            for timestamp_ms in (263600, 278000):
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp_ms)
                ok, frame = capture.read()
                self.assertTrue(ok)
                height, width = frame.shape[:2]
                crop = frame[
                    : int(0.14 * height),
                    int(0.445 * width) : int(0.555 * width),
                ]
                states.append(read_objective_indicator_candidate(crop).state)
        finally:
            capture.release()

        self.assertEqual(states, [SpikeState.NOT_PLANTED, SpikeState.PLANTED])

    def test_missing_template_adapter_is_unreadable_not_an_event(self):
        sample = ObjectiveReader().read(
            _frame(500), _layout(), ROSTER, round_id="round-1"
        )
        self.assertEqual(sample.coverage, CoverageState.UNREADABLE)
        self.assertIsNone(sample.state)
        self.assertEqual(ObjectiveTracker(confirmations=1).observe(sample), ())

        mismatched = replace(_frame(500), height=51)
        sample = ObjectiveReader().read(
            mismatched, _layout(), ROSTER, round_id="round-1"
        )
        self.assertEqual(sample.coverage, CoverageState.UNKNOWN_LAYOUT)

    def test_legal_sequence_emits_carrier_pickup_plant_defuse_and_terminal(self):
        tracker = ObjectiveTracker(confirmations=2)
        facts = []
        for state, timestamp, terminal, player in (
            (SpikeState.CARRIED, 1_000, None, "Alpha"),
            (SpikeState.CARRIED, 1_100, None, "Alpha"),
            (SpikeState.DROPPED, 2_000, None, ""),
            (SpikeState.DROPPED, 2_100, None, ""),
            (SpikeState.CARRIED, 3_000, None, "Bravo"),
            (SpikeState.CARRIED, 3_100, None, "Bravo"),
            (SpikeState.PLANTED, 4_000, None, ""),
            (SpikeState.PLANTED, 4_100, None, ""),
            (SpikeState.DEFUSED, 5_000, True, ""),
            (SpikeState.DEFUSED, 5_100, True, ""),
        ):
            facts.extend(
                tracker.observe(
                    _sample(state, timestamp, terminal=terminal, player=player)
                )
            )

        self.assertEqual(
            [fact.value.event for fact in facts],
            [
                ObjectiveEvent.CARRIER,
                ObjectiveEvent.DROP,
                ObjectiveEvent.PICKUP,
                ObjectiveEvent.PLANT,
                ObjectiveEvent.DEFUSE,
                ObjectiveEvent.TERMINAL,
            ],
        )
        self.assertEqual(facts[0].value.player, "Alpha")
        self.assertEqual(facts[2].value.player, "Bravo")
        self.assertTrue(facts[-1].value.terminal)

    def test_site_requires_two_corroborating_evidence_channels(self):
        weak = SiteRead("A", 0.99, ("minimap",))
        strong = SiteRead("A", 0.99, ("minimap", "objective-banner"))
        self.assertIsNone(
            _sample(SpikeState.PLANTED, 1_000, player="", site=weak).site
        )
        self.assertEqual(
            _sample(SpikeState.PLANTED, 1_000, player="", site=strong).site, "A"
        )

    def test_detonation_is_explicit_and_terminal(self):
        tracker = ObjectiveTracker(confirmations=1)
        tracker.observe(_sample(SpikeState.PLANTED, 1_000, player=""))
        facts = tracker.observe(
            _sample(SpikeState.DETONATED, 2_000, terminal=True, player="")
        )
        self.assertEqual(
            [fact.value.event for fact in facts],
            [ObjectiveEvent.DETONATION, ObjectiveEvent.TERMINAL],
        )

    def test_illegal_and_uncertain_terminal_transitions_fail_closed(self):
        tracker = ObjectiveTracker(confirmations=1)
        tracker.observe(_sample(SpikeState.DROPPED, 1_000, player=""))
        self.assertEqual(
            tracker.observe(_sample(SpikeState.PLANTED, 2_000, player="")), ()
        )
        self.assertIn("illegal_objective_transition:dropped->planted", tracker.conflicts)

        terminal = ObjectiveTracker(confirmations=1)
        terminal.observe(_sample(SpikeState.PLANTED, 1_000, player=""))
        self.assertEqual(
            terminal.observe(_sample(SpikeState.DEFUSED, 2_000, terminal=None, player="")),
            (),
        )
        self.assertIn("uncertain_terminal:defused", terminal.conflicts)

    def test_replay_round_and_layout_gaps_reset_without_bridging(self):
        tracker = ObjectiveTracker(confirmations=1)
        tracker.observe(_sample(SpikeState.CARRIED, 1_000))
        replay = replace(
            _sample(SpikeState.DROPPED, 2_000, player=""),
            coverage=CoverageState.REPLAY,
            state=None,
        )
        self.assertEqual(tracker.observe(replay), ())
        self.assertEqual(
            tracker.observe(_sample(SpikeState.DROPPED, 3_000, player="")), ()
        )

        changed_layout = replace(
            _sample(SpikeState.PLANTED, 4_000, player=""),
            layout_id="layout-b",
        )
        self.assertEqual(tracker.observe(changed_layout), ())

        changed_round = replace(
            _sample(SpikeState.DEFUSED, 5_000, terminal=True, player=""),
            round_id="round-2",
        )
        self.assertEqual(tracker.observe(changed_round), ())


if __name__ == "__main__":
    unittest.main()
