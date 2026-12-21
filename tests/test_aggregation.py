import unittest

from wayfinder.analysis.aggregate import (
    AnalysisObservation,
    RoundContext,
    Scope,
    aggregate_tendency,
    partition_observations,
)
from wayfinder.analysis.counterplay import rank_counterplay


def context(game, number, observed, *, meta="patch-a&stage-1", opponent="GiantX"):
    return RoundContext(
        meta,
        game,
        number,
        observed,
        "Ascent",
        "Fnatic",
        opponent,
        "attack",
        ("Jett", "Omen", "Sova", "KAY/O", "Killjoy"),
        "fnatic-r1",
        evidence_ids=(f"outcome-{game}-{number}",),
        players=("Boaster", "Derke"),
    )


def observation(id_, row, value, *, player=None):
    return AnalysisObservation(
        id_,
        row,
        10_000 + row.round_number,
        "pressure_commitment",
        value,
        (f"evidence-{id_}",),
        "A Main",
        player,
        reviewed=True,
    )


class AggregationTests(unittest.TestCase):
    def test_exact_meta_partitions_denominators_and_tell_thresholds(self):
        rounds = (
            context("map-1", 1, 100),
            context("map-1", 2, 200),
            context("map-2", 1, 300),
            context("map-2", 2, 400),
            context("map-3", 1, 500, meta="patch-b&stage-1"),
        )
        observations = (
            observation("support-1", rounds[0], "A Main->B Site", player="Boaster"),
            observation("support-2", rounds[1], "A Main->B Site", player="Boaster"),
            observation("support-3", rounds[2], "A Main->B Site", player="Boaster"),
            observation("contradiction", rounds[3], "A Main->A Site", player="Boaster"),
            observation("other-meta", rounds[4], "A Main->B Site", player="Boaster"),
        )

        claim = aggregate_tendency(
            observations,
            rounds,
            meta_window_id="patch-a&stage-1",
            kind="pressure_commitment",
            value="A Main->B Site",
            scope=Scope(),
            claim_type="tell",
        )

        self.assertEqual(claim.status, "candidate_tell")
        self.assertTrue(any("not a verified occurrence rate" in row for row in claim.unknowns))
        self.assertEqual((claim.numerator, claim.denominator), (3, 4))
        self.assertEqual(len(claim.supporting_rounds), 3)
        self.assertEqual(len({row.map_game_id for row in claim.supporting_rounds}), 2)
        self.assertEqual(claim.contradictory_observation_ids, ("contradiction",))
        self.assertNotIn("other-meta", claim.supporting_observation_ids)
        self.assertIn("evidence-contradiction", claim.contradictory_evidence_ids)
        player_claim = aggregate_tendency(
            observations,
            rounds,
            meta_window_id="patch-a&stage-1",
            kind="pressure_commitment",
            value="A Main->B Site",
            scope=Scope(player="Boaster"),
            claim_type="tell",
        )
        self.assertEqual((player_claim.numerator, player_claim.denominator), (3, 4))
        expected = {
            "official_map": {"Ascent"},
            "opponent": {"GiantX"},
            "side": {"attack"},
            "composition": {"Jett,KAY/O,Killjoy,Omen,Sova"},
            "player": {"Boaster"},
            "roster_revision": {"fnatic-r1"},
        }
        for dimension, groups in expected.items():
            self.assertEqual(
                set(partition_observations(observations, "patch-a&stage-1", dimension)),
                groups,
            )

    def test_sample_size_counts_rounds_and_keeps_every_evidence_id(self):
        rounds = tuple(context(f"map-{number % 2}", number, number * 100) for number in (1, 2, 3))
        rows = [observation(f"row-{row.round_number}", row, "A Main->B Site") for row in rounds]
        rows.append(observation("row-3-again", rounds[2], "A Main->B Site"))
        claim = aggregate_tendency(rows, rounds, meta_window_id="patch-a&stage-1",
            kind="pressure_commitment", value="A Main->B Site", claim_type="tell")
        for payload in (claim.to_dict(), rank_counterplay((claim,))[0].to_dict()):
            with self.subTest(record=payload["record_type"]):
                self.assertEqual((payload["sample_size"], payload["numerator"]), (3, 3))
                self.assertEqual(set(payload["evidence_ids"]), {f"evidence-{row.id}" for row in rows})
                self.assertEqual(set(payload["supporting_observation_ids"]), {row.id for row in rows})

    def test_candidate_tell_requires_distinct_rounds_and_duplicates_do_not_inflate_confidence(self):
        round_ = context("map-1", 1, 100)
        observations = (
            observation("first", round_, "A Main->B Site"),
            observation("second", round_, "A Main->B Site"),
        )
        claim = aggregate_tendency(
            observations,
            (round_,),
            meta_window_id=round_.meta_window_id,
            kind="pressure_commitment",
            value="A Main->B Site",
            claim_type="tell",
        )

        single = aggregate_tendency(observations[:1], (round_,), meta_window_id=round_.meta_window_id,
                                    kind="pressure_commitment", value="A Main->B Site", claim_type="tell")
        self.assertEqual(claim.status, "insufficient_evidence")
        self.assertEqual(claim.confidence, single.confidence)
        self.assertFalse(rank_counterplay((claim,)))
        self.assertEqual((claim.numerator, claim.denominator), (1, 1))
        self.assertIn("fewer than three supporting Rounds", claim.unknowns)
        second_round = context("map-1", 2, 200)
        repeated = aggregate_tendency((*observations, observation("third", second_round, "A Main->B Site")),
                                      (round_, second_round), meta_window_id=round_.meta_window_id,
                                      kind="pressure_commitment", value="A Main->B Site", claim_type="tell")
        self.assertEqual(repeated.status, "candidate_tell")
        self.assertTrue(rank_counterplay((repeated,))[0].requires_review)
        without_duplicate = aggregate_tendency((observations[0], observation("third", second_round, "A Main->B Site")),
                                               (round_, second_round), meta_window_id=round_.meta_window_id,
                                               kind="pressure_commitment", value="A Main->B Site", claim_type="tell")
        self.assertEqual(repeated.recency_weight, without_duplicate.recency_weight)
        self.assertEqual(repeated.confidence, without_duplicate.confidence)


if __name__ == "__main__":
    unittest.main()
