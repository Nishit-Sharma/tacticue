import unittest

from wayfinder.analysis.aggregate import (
    AnalysisObservation,
    RoundContext,
    aggregate_tendency,
)
from wayfinder.analysis.counterplay import rank_counterplay


def round_context(game, number, observed):
    return RoundContext(
        "patch-a&stage-1",
        game,
        number,
        observed,
        "Ascent",
        "Fnatic",
        "GiantX",
        "attack",
        roster_revision="fnatic-r1",
    )


def observed(id_, context, value):
    return AnalysisObservation(
        id_,
        context,
        10_000,
        "pressure_commitment",
        value,
        (f"evidence-{id_}",),
        "A Main",
        attributes={
            "pressure_location": "A Main",
            "commitment_location": value.split("->")[1],
            "pivot_locations": ("Middle", "B Main"),
        },
        reviewed=True,
    )


class CounterplayTests(unittest.TestCase):
    def test_a_pressure_to_b_split_weights_mid_b_and_retains_a_finishes(self):
        rounds = (
            round_context("map-1", 1, 100),
            round_context("map-1", 2, 200),
            round_context("map-2", 1, 300),
            round_context("map-2", 2, 400),
        )
        support = tuple(
            observed(f"support-{index}", rounds[index], "A Main->B Site")
            for index in range(3)
        )
        clean = aggregate_tendency(
            support,
            rounds,
            meta_window_id="patch-a&stage-1",
            kind="pressure_commitment",
            value="A Main->B Site",
            claim_type="tell",
            details=support[0].attributes,
        )
        contradictory = support + (observed("a-finish", rounds[3], "A Main->A Site"),)
        claim = aggregate_tendency(
            contradictory,
            rounds,
            meta_window_id="patch-a&stage-1",
            kind="pressure_commitment",
            value="A Main->B Site",
            claim_type="tell",
            details=support[0].attributes,
        )

        recommendation = rank_counterplay((claim,))[0]

        self.assertIn("mid and B", recommendation.response)
        self.assertIn("A anchor", recommendation.response)
        self.assertEqual(recommendation.contradictory_observation_ids, ("a-finish",))
        self.assertEqual(
            recommendation.contradictory_evidence_ids, ("evidence-a-finish",)
        )
        self.assertLess(claim.confidence, clean.confidence)
        self.assertLess(recommendation.confidence, claim.confidence)
        self.assertEqual(recommendation.inference_id, claim.id)
        self.assertTrue(recommendation.evidence_ids)


if __name__ == "__main__":
    unittest.main()
