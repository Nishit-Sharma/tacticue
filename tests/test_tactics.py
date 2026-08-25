import unittest
from unittest.mock import patch

from wayfinder.analysis.aggregate import AnalysisObservation, RoundContext
from wayfinder.analysis.aggregate import aggregate_tendency as real_aggregate_tendency
from wayfinder.analysis.tactics import (
    derive_round_tactics,
    derive_tactical_claims,
    tactical_observations,
)


class TacticalInterpretationTests(unittest.TestCase):
    def test_claim_aggregation_only_receives_matching_observation_kind(self):
        context = RoundContext(
            "patch-a&stage-1", "map-1", 1, 100, "Ascent", "Fnatic", "GiantX", "attack"
        )
        observations = tuple(
            AnalysisObservation(
                str(index),
                context,
                index,
                kind,
                value,
                (f"evidence-{index}",),
                reviewed=True,
            )
            for index, (kind, value) in enumerate(
                (("setup", "default"), ("setup", "stack"), ("pivot", "B"))
            )
        )

        with patch(
            "wayfinder.analysis.tactics.aggregate_tendency",
            wraps=real_aggregate_tendency,
        ) as aggregate:
            derive_tactical_claims(
                observations, (context,), meta_window_id=context.meta_window_id
            )

        self.assertTrue(aggregate.call_args_list)
        for call in aggregate.call_args_list:
            rows = call.args[0]
            self.assertEqual({row.kind for row in rows}, {call.kwargs["kind"]})

    def test_opponent_events_cannot_inflate_target_team_tells(self):
        context = RoundContext(
            "patch-a&stage-1", "map-1", 1, 100, "Ascent", "Fnatic", "GiantX", "attack"
        )
        observations = (
            AnalysisObservation(
                "target", context, 10, "pressure_commitment", "A Main->B Site", ("target-evidence",), reviewed=True
            ),
            AnalysisObservation(
                "opponent-1", context, 20, "pressure_commitment", "A Main->B Site", ("opponent-evidence-1",), team_role="opponent", reviewed=True
            ),
            AnalysisObservation(
                "opponent-2", context, 30, "pressure_commitment", "A Main->B Site", ("opponent-evidence-2",), team_role="opponent", reviewed=True
            ),
            AnalysisObservation(
                "unreviewed-target", context, 40, "pressure_commitment", "A Main->B Site", ("unreviewed-evidence",)
            ),
        )

        claims = derive_tactical_claims(
            observations, (context,), meta_window_id=context.meta_window_id
        )

        self.assertTrue(claims)
        self.assertTrue(all(row.numerator == 1 for row in claims))
        self.assertTrue(all(row.status == "insufficient_evidence" for row in claims))

    def test_resolution_evidence_is_not_projected_into_tactical_time(self):
        context = RoundContext(
            "patch-a&stage-1",
            "map-1",
            1,
            100,
            "Ascent",
            "Fnatic",
            "GiantX",
            "attack",
        )
        before = AnalysisObservation(
            "before", context, 999, "combat", "a->b", ("evidence-before",)
        )
        resolution = AnalysisObservation(
            "resolution", context, 1_000, "combat", "b->a", ("evidence-resolution",)
        )

        self.assertEqual(
            tactical_observations((before, resolution), end_ms=1_000), (before,)
        )

    def test_stages_reaction_and_pivot_are_derived_from_observed_sequence(self):
        context = RoundContext(
            "patch-a&stage-1",
            "map-1",
            1,
            100,
            "Ascent",
            "Fnatic",
            "GiantX",
            "attack",
            roster_revision="fnatic-r1",
        )

        def observed(
            id_, timestamp, kind, location, *, role="target_team", player=None, **attrs
        ):
            return AnalysisObservation(
                id_,
                context,
                timestamp,
                kind,
                kind,
                (f"evidence-{id_}",),
                location,
                player,
                role,
                attrs,
            )

        observations = (
            observed("setup", 5_000, "setup", "A Lobby", player="Boaster"),
            observed("opening", 11_000, "combat", "A Main", player="Derke"),
            observed("opponent-info", 22_000, "utility", "A Main", role="opponent"),
            observed("react", 25_000, "movement", "Middle", player="Boaster"),
            observed(
                "pivot",
                30_000,
                "direction_change",
                "B Main",
                player="Boaster",
                from_location="A Main",
            ),
            observed("commit", 40_000, "execute", "B Site", player="Derke"),
            observed("outcome", 50_000, "round_outcome", "B Site"),
        )

        tactical = derive_round_tactics(
            context,
            observations,
            live_start_ms=10_000,
            end_ms=55_000,
        )

        self.assertEqual(
            [row.stage for row in tactical.stages],
            ["setup", "opening", "mid_round", "commitment", "resolution"],
        )
        self.assertEqual(tactical.reactions[0].opponent_observation_id, "opponent-info")
        self.assertEqual(tactical.reactions[0].target_observation_id, "react")
        self.assertEqual(tactical.pivots[0].from_location, "A Main")
        self.assertEqual(tactical.pivots[0].to_location, "B Main")
        payload = tactical.to_dict()
        self.assertEqual(payload["observations"][0]["record_type"], "observation")
        self.assertNotIn("intent", str(payload).lower())
        self.assertNotIn("caus", str(payload).lower())

    def test_reactions_require_live_measurable_actions_in_the_exact_context(self):
        context = RoundContext(
            "patch-a&stage-1",
            "map-1",
            1,
            100,
            "Ascent",
            "Fnatic",
            "GiantX",
            "attack",
        )
        other_context = RoundContext(
            "patch-b&stage-1",
            "map-1",
            1,
            100,
            "Ascent",
            "Fnatic",
            "GiantX",
            "attack",
        )

        def observed(id_, timestamp, kind, *, role="target_team", selected=context):
            return AnalysisObservation(
                id_,
                selected,
                timestamp,
                kind,
                kind,
                (f"evidence-{id_}",),
                "A Main",
                team_role=role,
            )

        with self.assertRaises(ValueError):
            derive_round_tactics(
                context,
                (observed("wrong-meta", 20_000, "movement", selected=other_context),),
                live_start_ms=10_000,
                end_ms=60_000,
            )

        tactical = derive_round_tactics(
            context,
            (
                observed("opponent-setup", 11_000, "setup", role="opponent"),
                observed(
                    "opponent-pivot", 12_000, "direction_change", role="opponent"
                ),
                observed("target-move", 13_000, "movement"),
            ),
            live_start_ms=10_000,
            end_ms=60_000,
        )
        self.assertEqual(
            tactical.reactions[0].opponent_observation_id, "opponent-pivot"
        )
        self.assertEqual(tactical.stages[0].end_ms, 30_000)


if __name__ == "__main__":
    unittest.main()
