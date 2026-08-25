import unittest
from dataclasses import replace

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
    def test_candidate_indicator_separates_white_round_timer_from_red_spike_timer(self):
        carried = np.zeros((152, 212, 3), dtype=np.uint8)
        carried[10:55, 75:135] = 255
        planted = carried.copy()
        planted[10:55, 75:135] = (0, 0, 255)
        planted_rgb = carried.copy()
        planted_rgb[10:55, 75:135] = (255, 0, 0)

        self.assertEqual(
            read_objective_indicator_candidate(carried).state, SpikeState.CARRIED
        )
        self.assertEqual(
            read_objective_indicator_candidate(planted).state, SpikeState.PLANTED
        )
        self.assertEqual(
            read_objective_indicator_candidate(planted_rgb).state,
            SpikeState.PLANTED,
        )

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
