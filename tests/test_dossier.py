import unittest
from dataclasses import replace

from wayfinder.analysis.aggregate import AnalysisObservation, RoundContext
from wayfinder.analysis.counterplay import rank_counterplay
from wayfinder.analysis.dossier import build_dossier
from wayfinder.analysis.tactics import derive_round_tactics, derive_tactical_claims
from wayfinder.competitive import TeamMapProfile


class DossierTests(unittest.TestCase):
    def test_four_surfaces_are_traceable_and_partial_maps_stay_unknown(self):
        contexts = tuple(
            RoundContext(
                "patch-a&stage-1",
                "map-1" if index < 2 else "map-2",
                index + 1 if index < 2 else 1,
                100 + index,
                "Ascent",
                "Fnatic",
                "GiantX",
                "attack",
                ("Jett", "Omen", "Sova", "KAY/O", "Killjoy"),
                "fnatic-r1",
                won=index < 2,
                evidence_ids=(f"outcome-{index}",),
            )
            for index in range(3)
        )
        observations = tuple(
            AnalysisObservation(
                f"pressure-{index}",
                context,
                20_000,
                "pressure_commitment",
                "A Main->B Site",
                (f"pressure-evidence-{index}",),
                "A Main",
                attributes={
                    "pressure_location": "A Main",
                    "commitment_location": "B Site",
                    "pivot_locations": ("Middle", "B Main"),
                },
                reviewed=True,
            )
            for index, context in enumerate(contexts)
        )
        utility = tuple(
            AnalysisObservation(
                f"utility-{index}",
                context,
                25_000,
                "ability_use",
                "Boaster:Dark Cover",
                (f"utility-evidence-{index}",),
                "A Main",
                "Boaster",
                reviewed=True,
            )
            for index, context in enumerate(contexts)
        )
        tactical_rounds = tuple(
            derive_round_tactics(
                context,
                (observation, utility_row),
                live_start_ms=10_000,
                end_ms=60_000,
            )
            for context, observation, utility_row in zip(contexts, observations, utility)
        )
        claims = derive_tactical_claims(
            (*observations, *utility),
            contexts,
            meta_window_id="patch-a&stage-1",
        )
        recommendations = rank_counterplay(claims)

        dossier = build_dossier(
            target_team="Fnatic",
            meta_window_id="patch-a&stage-1",
            rounds=tactical_rounds,
            claims=claims,
            recommendations=recommendations,
            official_maps=("Ascent", "Bind"),
            veto_trends=(
                TeamMapProfile(
                    "fnatic",
                    "Ascent",
                    "patch-a&stage-1",
                    preference=1.0,
                    strength=1.0,
                    opportunities=1,
                ),
            ),
        ).to_dict()

        self.assertEqual(
            set(dossier),
            {
                "target_team",
                "meta_window_id",
                "emergency_brief",
                "map_playbooks",
                "pattern_library",
                "round_explorer",
                "veto_forecast",
                "veto_trends",
                "unknowns",
            },
        )
        self.assertTrue(dossier["emergency_brief"]["tells"])
        self.assertTrue(dossier["emergency_brief"]["ranked_counterplay"])
        self.assertEqual(dossier["veto_trends"][0]["official_map"], "Ascent")
        bind = next(
            row for row in dossier["map_playbooks"] if row["official_map"] == "Bind"
        )
        self.assertEqual(bind["round_count"], 0)
        self.assertIn("no Map Games available for this Official Map", bind["unknowns"])
        claim = dossier["pattern_library"]["claims"][0]
        for field in (
            "evidence_ids",
            "sample_size",
            "denominator",
            "confidence",
            "contradictory_evidence_ids",
            "unknowns",
        ):
            self.assertIn(field, claim)
        self.assertEqual(
            dossier["round_explorer"]["rounds"][0]["observations"][0]["record_type"],
            "observation",
        )
        ascent = next(
            row for row in dossier["map_playbooks"] if row["official_map"] == "Ascent"
        )
        self.assertTrue(ascent["claims"])
        self.assertTrue(ascent["utility_usage"])
        self.assertTrue(ascent["site_pressure"])
        self.assertIn("mid_round_pivots", ascent)
        self.assertIn("setups", ascent)
        self.assertTrue(
            all(row["scope"]["official_map"] == "Ascent" for row in ascent["claims"])
        )
        with self.assertRaises(ValueError):
            build_dossier(
                target_team="Fnatic",
                meta_window_id="patch-a&stage-1",
                rounds=tactical_rounds,
                claims=claims,
                recommendations=(
                    replace(recommendations[0], inference_id="missing"),
                ),
            )


if __name__ == "__main__":
    unittest.main()
