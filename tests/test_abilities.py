import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from wayfinder.extraction import (
    ContractError,
    CoverageState,
    Crop,
    DetectedFact,
    DetectorVersion,
    Frame,
    IdentityBinding,
    ObservationKind,
    TeamRole,
    load_layout_registry,
)
from wayfinder.extraction.abilities import (
    AbilityAbstention,
    AbilityReading,
    AbilityReadResult,
    AbilityRuleSet,
    AbilitySlotReading,
    AbilityTimelineSample,
    AbilityTransitionRule,
    LifeState,
    ability_capabilities,
    read_ability_charge_dots,
    read_ability_slot_candidate,
    read_ability_slots,
    reduce_ability_timeline,
)
from wayfinder.extraction.observations import AbilityState, VisionCapabilityStatus


ROOT = Path(__file__).parents[1]
LAYOUT = load_layout_registry(ROOT / "data" / "vision" / "layouts.json").layouts[0]
DETECTOR = DetectorVersion("ability-rail", "1.0")


def _bindings():
    return {
        slot: IdentityBinding(
            TeamRole.TARGET if slot < 5 else TeamRole.OPPONENT,
            f"roster-{slot}",
            slot % 5,
            f"Player {slot}",
            "Jett",
        )
        for slot in range(10)
    }


def _fact(timestamp_ms, charges, *, layout_id="layout-a", detection_id=None):
    binding = _bindings()[0]
    return DetectedFact(
        detection_id or f"state-{timestamp_ms}-{charges}",
        "source-a",
        timestamp_ms,
        ObservationKind.ABILITY_STATE,
        AbilityState(
            binding.team_role,
            binding.player,
            binding.agent,
            "Cloudburst",
            state=f"charges:{charges}",
            available=charges > 0,
            charges=charges,
        ),
        DETECTOR,
        0.95,
        "side_rail",
        evidence=(f"crop-{timestamp_ms}",),
        layout_id=layout_id,
        layout_version="1.0",
        identity=binding,
        region="side_rail:0",
    )


def _sample(
    timestamp_ms,
    charges=None,
    *,
    round_id="round-1",
    coverage=CoverageState.VISIBLE,
    layout_id="layout-a",
    life_state=LifeState.ALIVE,
):
    facts = () if charges is None else (_fact(timestamp_ms, charges, layout_id=layout_id),)
    return AbilityTimelineSample(
        round_id,
        AbilityReadResult(
            "source-a",
            timestamp_ms,
            coverage,
            layout_id if coverage == CoverageState.VISIBLE else None,
            "1.0" if coverage == CoverageState.VISIBLE else None,
            facts,
            (),
            (("roster-0", life_state),),
        ),
    )


def _agent_sample(timestamp_ms, charges, *, agent, ability, round_id="round-1"):
    sample = _sample(timestamp_ms, charges, round_id=round_id)
    fact = sample.reading.facts[0]
    binding = replace(fact.identity, player="kaajak", agent=agent)
    value = AbilityState(
        binding.team_role,
        binding.player,
        binding.agent,
        ability,
        state=f"charges:{charges}",
        available=charges > 0,
        charges=charges,
    )
    return replace(
        sample,
        reading=replace(
            sample.reading,
            facts=(
                replace(
                    fact,
                    detection_id=f"{agent}-{ability}-{timestamp_ms}-{charges}",
                    identity=binding,
                    value=value,
                ),
            ),
        ),
    )


class AbilityRailReaderTests(unittest.TestCase):
    def test_duplicate_patch_specific_hud_slot_is_rejected(self):
        with self.assertRaisesRegex(ContractError, "cannot reuse one HUD slot"):
            AbilityRuleSet(
                "patch-a",
                "candidate@1",
                (
                    AbilityTransitionRule("Yoru", "Fakeout", 1, hud_slot="C"),
                    AbilityTransitionRule("Yoru", "Blindside", 2, hud_slot="C"),
                ),
                complete_agent_coverage=False,
                coverage_reason="candidate test",
            )

    def test_candidate_charge_reader_maps_c_q_e_dots_to_agent_rules(self):
        import cv2

        pixels = np.zeros((98, 346, 3), dtype=np.uint8)
        for x in (64, 74, 111):
            cv2.circle(pixels, (x, 84), 4, (255, 255, 255), -1)
        binding = replace(_bindings()[0], agent="Omen")
        rules = AbilityRuleSet(
            "patch-a",
            "candidate@1",
            (
                AbilityTransitionRule("Omen", "Shrouded Step", 2, hud_slot="C"),
                AbilityTransitionRule("Omen", "Paranoia", 1, hud_slot="Q"),
                AbilityTransitionRule(
                    "Omen", "Dark Cover", 2, True, hud_slot="E"
                ),
            ),
            complete_agent_coverage=False,
            coverage_reason="candidate test",
        )

        reading = read_ability_slot_candidate(
            Crop("side_rail:0", (0, 0, 346, 98), pixels),
            binding,
            rules,
            life_state=LifeState.ALIVE,
        )

        self.assertEqual(
            tuple(row.value.charges for row in reading.abilities), (2, 1, 0)
        )

    def test_candidate_charge_reader_counts_only_small_white_hud_dots(self):
        import cv2

        pixels = np.zeros((98, 346, 3), dtype=np.uint8)
        for x in (64, 74, 111):
            cv2.circle(pixels, (x, 84), 4, (255, 255, 255), -1)
        pixels[70:95, 140:170] = 255

        self.assertEqual(read_ability_charge_dots(pixels, side="left"), (2, 1, 0))

    def test_candidate_charge_reader_abstains_without_a_reviewed_live_player_state(self):
        pixels = np.zeros((98, 346, 3), dtype=np.uint8)
        binding = replace(_bindings()[0], agent="Yoru")
        rules = AbilityRuleSet(
            "historical-patch",
            "candidate@1",
            (
                AbilityTransitionRule("Yoru", "Fakeout", 1),
                AbilityTransitionRule("Yoru", "Blindside", 2),
                AbilityTransitionRule("Yoru", "Gatecrash", 1),
            ),
            complete_agent_coverage=False,
            coverage_reason="candidate test",
        )

        self.assertIsNone(
            read_ability_slot_candidate(
                Crop("side_rail:0", (0, 0, 346, 98), pixels), binding, rules
            )
        )

    def test_candidate_charge_reader_abstains_without_patch_specific_hud_slots(self):
        pixels = np.zeros((98, 346, 3), dtype=np.uint8)
        binding = replace(_bindings()[0], agent="Harbor")
        rules = AbilityRuleSet(
            "historical-patch",
            "candidate@1",
            (
                AbilityTransitionRule("Harbor", "Cascade", 2),
                AbilityTransitionRule("Harbor", "Cove", 1),
                AbilityTransitionRule("Harbor", "High Tide", 1, True),
            ),
            complete_agent_coverage=False,
            coverage_reason="candidate test",
        )

        self.assertIsNone(
            read_ability_slot_candidate(
                Crop("side_rail:0", (0, 0, 346, 98), pixels),
                binding,
                rules,
                life_state=LifeState.ALIVE,
            )
        )

    def test_patch_rules_can_move_harbor_abilities_between_hud_slots(self):
        import cv2

        pixels = np.zeros((98, 346, 3), dtype=np.uint8)
        for x in (64, 111):
            cv2.circle(pixels, (x, 84), 4, (255, 255, 255), -1)
        crop = Crop("side_rail:0", (0, 0, 346, 98), pixels)
        binding = replace(_bindings()[0], agent="Harbor")
        historical = AbilityRuleSet(
            "historical-patch",
            "candidate@historical",
            (
                AbilityTransitionRule("Harbor", "Cascade", 2, hud_slot="C"),
                AbilityTransitionRule("Harbor", "Cove", 1, hud_slot="Q"),
                AbilityTransitionRule(
                    "Harbor", "High Tide", 1, True, hud_slot="E"
                ),
            ),
            complete_agent_coverage=False,
            coverage_reason="historical Harbor test",
        )
        current = AbilityRuleSet(
            "current-patch",
            "candidate@current",
            (
                AbilityTransitionRule("Harbor", "Storm Surge", 1, hud_slot="C"),
                AbilityTransitionRule("Harbor", "High Tide", 1, hud_slot="Q"),
                AbilityTransitionRule("Harbor", "Cove", 1, True, hud_slot="E"),
            ),
            complete_agent_coverage=False,
            coverage_reason="current Harbor test",
        )

        for rules, names in (
            (historical, ("Cascade", "Cove", "High Tide")),
            (current, ("Storm Surge", "High Tide", "Cove")),
        ):
            with self.subTest(patch=rules.patch_window_id):
                reading = read_ability_slot_candidate(
                    crop, binding, rules, life_state=LifeState.ALIVE
                )
                self.assertEqual(
                    tuple(row.value.ability for row in reading.abilities), names
                )

    def test_duplicate_player_binding_is_rejected(self):
        bindings = _bindings()
        bindings[1] = replace(bindings[1], player=bindings[0].player)
        with self.assertRaisesRegex(ValueError, "uniquely"):
            read_ability_slots(
                Frame(
                    "source-a",
                    1_000,
                    30,
                    1920,
                    1080,
                    np.zeros((1080, 1920, 3), dtype=np.uint8),
                ),
                LAYOUT,
                bindings,
                lambda *_args: None,
            )

    def test_reads_all_ten_reviewed_crops_and_abstains_on_identity_mismatch(self):
        frame = Frame(
            LAYOUT.source_sha256[0],
            1_000,
            30,
            1920,
            1080,
            np.zeros((1080, 1920, 3), dtype=np.uint8),
        )
        visited = []

        def classifier(crop, binding):
            visited.append(crop.region)
            player = "Wrong Player" if crop.region == "side_rail:3" else binding.player
            return AbilitySlotReading(
                player,
                binding.agent,
                LifeState.ALIVE,
                (
                    AbilityReading(
                        AbilityState(
                            binding.team_role,
                            binding.player,
                            binding.agent,
                            "Cloudburst",
                            state="charges:2",
                            available=True,
                            charges=2,
                        ),
                        0.98,
                    ),
                ),
            )

        result = read_ability_slots(
            frame,
            LAYOUT,
            _bindings(),
            classifier,
            detector=DETECTOR,
        )

        self.assertEqual(visited, [f"side_rail:{slot}" for slot in range(10)])
        self.assertEqual(len(result.facts), 9)
        self.assertEqual(len(result.abstentions), 1)
        self.assertIn("identity mismatch", result.abstentions[0].reason)
        self.assertTrue(all(fact.kind == ObservationKind.ABILITY_STATE for fact in result.facts))
        self.assertTrue(all(fact.identity is not None for fact in result.facts))
        self.assertTrue(all(fact.evidence[0].startswith("crop:sha256:") for fact in result.facts))

    def test_replay_never_calls_classifier_or_emits_live_facts(self):
        frame = Frame(
            "source-a",
            1_000,
            30,
            1920,
            1080,
            np.zeros((1080, 1920, 3), dtype=np.uint8),
        )

        def classifier(*_args):
            self.fail("replay crops must not be classified")

        result = read_ability_slots(
            frame,
            LAYOUT,
            _bindings(),
            classifier,
            coverage=CoverageState.REPLAY,
            detector=DETECTOR,
        )

        self.assertEqual(result.coverage, CoverageState.REPLAY)
        self.assertFalse(result.facts)
        self.assertEqual(len(result.abstentions), 10)


class AbilityTimelineTests(unittest.TestCase):
    def setUp(self):
        self.rules = AbilityRuleSet(
            "patch-a",
            "rules@1",
            (AbilityTransitionRule("Jett", "Cloudburst", 2),),
            complete_agent_coverage=False,
            coverage_reason="Only the reviewed test family is registered.",
        )

    def test_debounces_consumption_and_emits_bounded_use_without_target_or_location(self):
        result = reduce_ability_timeline(
            (
                _sample(1_000, 2),
                _sample(1_100, 2),
                _sample(2_000, 1),
                _sample(2_100, 1),
            ),
            self.rules,
            patch_window_id="patch-a",
            confirmations=2,
        )

        self.assertEqual(len(result.states), 2)
        self.assertEqual(len(result.uses), 1)
        use = result.uses[0]
        self.assertEqual((use.timestamp_ms, use.end_ms), (1_100, 2_000))
        self.assertEqual(use.value.before_state, "charges:2")
        self.assertEqual(use.value.after_state, "charges:1")
        self.assertIsNone(use.value.target)
        self.assertIsNone(use.value.location)
        self.assertEqual(
            use.supporting_detection_ids,
            ("state-1100-2", "state-2000-1"),
        )

    def test_recharge_is_legal_but_does_not_become_an_ability_use(self):
        rechargeable = replace(
            self.rules,
            rules=(AbilityTransitionRule("Jett", "Cloudburst", 2, rechargeable=True),),
        )
        result = reduce_ability_timeline(
            (
                _sample(1_000, 1),
                _sample(1_100, 1),
                _sample(2_000, 2),
                _sample(2_100, 2),
            ),
            rechargeable,
            patch_window_id="patch-a",
        )

        self.assertEqual(len(result.states), 2)
        self.assertFalse(result.uses)
        self.assertFalse(result.abstentions)

    def test_round_replay_layout_death_and_revive_boundaries_never_bridge(self):
        unreadable = AbilityTimelineSample(
            "round-1",
            AbilityReadResult(
                "source-a",
                1_500,
                CoverageState.VISIBLE,
                "layout-a",
                "1.0",
                (),
                (
                    AbilityAbstention(
                        CoverageState.UNREADABLE,
                        "slot unreadable",
                        0,
                        "roster-0",
                    ),
                ),
                (("roster-0", LifeState.ALIVE),),
            ),
        )
        boundaries = {
            "round": (_sample(1_500, None, round_id="round-2"), "round-2", "layout-a"),
            "replay": (
                _sample(1_500, None, coverage=CoverageState.REPLAY),
                "round-1",
                "layout-a",
            ),
            "layout": (
                _sample(1_500, None, layout_id="layout-b"),
                "round-1",
                "layout-b",
            ),
            "death": (
                _sample(1_500, None, life_state=LifeState.DEAD),
                "round-1",
                "layout-a",
            ),
            "revive": (
                _sample(1_500, None, life_state=LifeState.REVIVED),
                "round-1",
                "layout-a",
            ),
            "unreadable": (unreadable, "round-1", "layout-a"),
        }
        for name, (boundary, round_id, layout_id) in boundaries.items():
            with self.subTest(boundary=name):
                result = reduce_ability_timeline(
                    (
                        _sample(1_000, 2),
                        _sample(1_100, 2),
                        boundary,
                        _sample(2_000, 1, round_id=round_id, layout_id=layout_id),
                        _sample(2_100, 1, round_id=round_id, layout_id=layout_id),
                    ),
                    self.rules,
                    patch_window_id="patch-a",
                )
                self.assertFalse(result.uses)

    def test_illegal_transition_and_wrong_patch_abstain(self):
        illegal = reduce_ability_timeline(
            (
                _sample(1_000, 1),
                _sample(1_100, 1),
                _sample(2_000, 2),
                _sample(2_100, 2),
            ),
            self.rules,
            patch_window_id="patch-a",
        )
        wrong_patch = reduce_ability_timeline(
            (_sample(1_000, 2), _sample(1_100, 2)),
            self.rules,
            patch_window_id="patch-b",
        )

        self.assertFalse(illegal.uses)
        self.assertTrue(any("illegal transition" in row.reason for row in illegal.abstentions))
        self.assertFalse(wrong_patch.states)
        self.assertTrue(any("patch" in row.reason for row in wrong_patch.abstentions))

    def test_same_agent_uses_patch_specific_charges_and_rejects_impossible_state(self):
        historical = AbilityRuleSet(
            "historical-patch",
            "rules@historical",
            (AbilityTransitionRule("Yoru", "Blindside", 2),),
            complete_agent_coverage=False,
            coverage_reason="historical Yoru coverage",
        )
        current = AbilityRuleSet(
            "current-patch",
            "rules@current",
            (AbilityTransitionRule("Yoru", "Blindside", 1),),
            complete_agent_coverage=False,
            coverage_reason="current Yoru coverage",
        )
        historical_result = reduce_ability_timeline(
            tuple(
                _agent_sample(timestamp, charges, agent="Yoru", ability="Blindside")
                for timestamp, charges in (
                    (1_000, 2),
                    (1_100, 2),
                    (2_000, 1),
                    (2_100, 1),
                )
            ),
            historical,
            patch_window_id="historical-patch",
        )
        current_result = reduce_ability_timeline(
            tuple(
                _agent_sample(timestamp, charges, agent="Yoru", ability="Blindside")
                for timestamp, charges in (
                    (1_000, 1),
                    (1_100, 1),
                    (2_000, 0),
                    (2_100, 0),
                )
            ),
            current,
            patch_window_id="current-patch",
        )
        impossible = reduce_ability_timeline(
            tuple(
                _agent_sample(timestamp, 2, agent="Yoru", ability="Blindside")
                for timestamp in (1_000, 1_100)
            ),
            current,
            patch_window_id="current-patch",
        )

        self.assertEqual(len(historical_result.uses), 1)
        self.assertEqual(len(current_result.uses), 1)
        self.assertFalse(impossible.states)
        self.assertFalse(impossible.uses)
        self.assertTrue(
            any("outside the reviewed rule" in row.reason for row in impossible.abstentions)
        )

    def test_single_frame_charge_jitter_does_not_emit_use(self):
        result = reduce_ability_timeline(
            (
                _sample(1_000, 2),
                _sample(1_100, 2),
                _sample(2_000, 1),
                _sample(2_100, 2),
                _sample(2_200, 2),
            ),
            self.rules,
            patch_window_id="patch-a",
        )

        self.assertFalse(result.uses)

    def test_incomplete_rule_registry_stays_gated(self):
        capabilities = ability_capabilities(self.rules)
        self.assertEqual(
            {capability.status for capability in capabilities},
            {VisionCapabilityStatus.GATED},
        )
        self.assertTrue(all(capability.reason for capability in capabilities))


if __name__ == "__main__":
    unittest.main()
