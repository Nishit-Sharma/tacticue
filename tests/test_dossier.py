import unittest
from dataclasses import replace

from wayfinder.analysis.aggregate import AnalysisObservation, RoundContext
from wayfinder.analysis.counterplay import rank_counterplay
from wayfinder.analysis.dossier import build_dossier
from wayfinder.analysis.tactics import derive_round_tactics, derive_tactical_claims
from wayfinder.competitive import TeamMapProfile


class DossierTests(unittest.TestCase):
    def test_unobserved_rounds_never_become_a_tactical_frequency(self):
        contexts = tuple(RoundContext("window", "game", number, number * 1000, "Ascent", "Team", "Rival", "attack") for number in range(1, 4))
        observed = AnalysisObservation("pressure", contexts[0], 100, "pressure_commitment", "A->B", ("clip",), reviewed=True)
        rounds = tuple(derive_round_tactics(row, (observed,) if row == contexts[0] else (), live_start_ms=1, end_ms=10000) for row in contexts)
        claims = derive_tactical_claims((observed,), contexts, meta_window_id="window")
        payload = build_dossier(target_team="Team", meta_window_id="window", rounds=rounds,
                                claims=claims, recommendations=rank_counterplay(claims)).to_dict()
        self.assertFalse(payload["pattern_library"]["claims"])
        self.assertFalse(payload["emergency_brief"]["ranked_counterplay"])
        self.assertEqual(payload["round_explorer"]["rounds"][0]["observations"][0]["id"], "pressure")
        self.assertTrue(any("per-kind Round coverage" in text for text in payload["unknowns"]))

    def test_outcome_claim_links_to_round_and_reports_unknown_coverage(self):
        contexts = tuple(
            RoundContext("window", "game", number, 1000 * number, "Ascent", "Team", "Rival", "attack",
                         won=won, evidence_ids=evidence)
            for number, won, evidence in ((1, True, ("clip-1",)), (2, False, ("clip-2",)),
                                           (3, True, ("clip-3",)), (4, None, ()), (5, True, ()))
        )
        rounds = tuple(derive_round_tactics(row, (), live_start_ms=1, end_ms=10_000) for row in contexts)
        claims = derive_tactical_claims((), contexts, meta_window_id="window")
        dossier = build_dossier(target_team="Team", meta_window_id="window", rounds=rounds,
                                claims=claims, recommendations=()).to_dict()
        claim = next(row for row in dossier["emergency_brief"]["strengths"] if row["scope"]["official_map"] is None and row["scope"]["side"] is None and row["scope"]["opponent"] is None and row["scope"]["roster_revision"] is None)
        self.assertEqual((claim["numerator"], claim["denominator"]), (2, 3))
        self.assertIn("outcome unavailable for 2 Rounds in this scope", claim["unknowns"])
        outcomes = [row["outcome"] for row in dossier["round_explorer"]["rounds"]]
        self.assertEqual({row["id"] for row in outcomes if row and row["value"] == "won"}, set(claim["supporting_observation_ids"]))
        self.assertEqual(outcomes[0]["evidence_ids"], ["clip-1"])
        self.assertIsNone(outcomes[3])
        self.assertIsNone(outcomes[4])

    def test_reviewed_kill_statistics_exclude_spike_deaths_and_unreviewed_rows(self):
        contexts = tuple(
            RoundContext(
                "champions-2025",
                "haven-1",
                number,
                300_000,
                "Haven",
                "NRG",
                "GIANTX",
                "attack",
            )
            for number in (1, 2)
        )
        kills = (
            (1, "brawk", "Cloud", "target_team", "opponent"),
            (1, "brawk", "grubinho", "target_team", "opponent"),
            (1, "brawk", "ara", "target_team", "opponent"),
            (1, "Flickless", "mada", "opponent", "target_team"),
            (1, "Ethan", "westside", "target_team", "opponent"),
            (1, "brawk", "Flickless", "target_team", "opponent"),
            (2, "grubinho", "s0m", "opponent", "target_team"),
            (2, "mada", "westside", "target_team", "opponent"),
        )
        rows = [
            AnalysisObservation(
                f"kill-{index}",
                contexts[round_number - 1],
                10_000 + index,
                "kill",
                f"{killer}>{victim}",
                (f"kill-evidence-{index}",),
                player=killer,
                team_role=killer_role,
                attributes={
                    "killer": killer,
                    "killer_role": killer_role,
                    "victim": victim,
                    "victim_role": victim_role,
                    "ordinary_kill": True,
                },
                reviewed=True,
            )
            for index, (round_number, killer, victim, killer_role, victim_role) in enumerate(kills)
        ]
        rows.extend(
            AnalysisObservation(
                f"spike-{player}",
                contexts[1],
                250_000,
                "spike_detonation_death",
                player,
                (f"spike-evidence-{player}",),
                player=player,
                team_role="opponent",
                attributes={"cause": "spike_detonation", "ordinary_kill": False},
                reviewed=True,
            )
            for player in ("Cloud", "Flickless", "grubinho", "ara")
        )
        rows.append(
            AnalysisObservation(
                "unreviewed-fake",
                contexts[1],
                260_000,
                "kill",
                "fake>Cloud",
                ("fake-evidence",),
                player="fake",
                attributes={"killer": "fake", "victim": "Cloud"},
            )
        )
        tactical = tuple(
            derive_round_tactics(
                context,
                (row for row in rows if row.context == context),
                live_start_ms=1_000,
                end_ms=299_000,
            )
            for context in contexts
        )
        dossier = build_dossier(
            target_team="NRG",
            meta_window_id="champions-2025",
            rounds=tactical,
            claims=(),
            recommendations=(),
            official_maps=("Haven",),
        ).to_dict()
        summary = dossier["map_playbooks"][0]["combat_summary"]
        teams = {row["team_role"]: row for row in summary["teams"]}

        self.assertEqual(summary["ordinary_kill_count"], 8)
        self.assertEqual(summary["spike_detonation_death_count"], 4)
        self.assertEqual(summary["scope"], {"reviewed_round_count": 2, "complete_map_game": False})
        self.assertEqual(teams["target_team"]["ordinary_kills"], 6)
        self.assertEqual(teams["target_team"]["ordinary_deaths"], 2)
        self.assertEqual(teams["opponent"]["ordinary_kills"], 2)
        self.assertEqual(teams["opponent"]["ordinary_deaths"], 6)
        self.assertEqual(teams["opponent"]["spike_detonation_deaths"], 4)
        self.assertNotIn("unreviewed-fake", {row["id"] for row in summary["ordinary_kills"]})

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
        forged = replace(next(row for row in claims if row.claim_type == "tell"), status="confirmed_tell")
        guarded = build_dossier(
            target_team="Fnatic", meta_window_id="patch-a&stage-1", rounds=tactical_rounds,
            claims=(forged,), recommendations=rank_counterplay((forged,)),
        ).to_dict()
        self.assertFalse(guarded["pattern_library"]["claims"])
        self.assertFalse(guarded["emergency_brief"]["ranked_counterplay"])
        forged_strength = replace(forged, claim_type="strength")
        guarded = build_dossier(target_team="Fnatic", meta_window_id="patch-a&stage-1",
                                rounds=tactical_rounds, claims=(forged_strength,), recommendations=()).to_dict()
        self.assertFalse(guarded["emergency_brief"]["strengths"])
        self.assertFalse(guarded["map_playbooks"][0]["claims"])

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
        self.assertFalse(dossier["emergency_brief"]["tells"])
        self.assertFalse(dossier["emergency_brief"]["ranked_counterplay"])
        self.assertTrue(any("per-kind Round coverage" in row for row in dossier["unknowns"]))
        self.assertEqual(dossier["veto_trends"][0]["official_map"], "Ascent")
        bind = next(
            row for row in dossier["map_playbooks"] if row["official_map"] == "Bind"
        )
        self.assertEqual(bind["round_count"], 0)
        self.assertIn("no Map Games available for this Official Map", bind["unknowns"])
        self.assertFalse(dossier["pattern_library"]["claims"])
        claim = dossier["emergency_brief"]["strengths"][0]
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
