import json
import tempfile
import time
import unittest
from pathlib import Path

from sqlalchemy.exc import DatabaseError

from wayfinder.analysis.veto import (
    VetoRules,
    evaluate_forecast,
    forecast_veto,
)
from wayfinder.competitive import TeamMapProfile
from wayfinder.domain import VetoForecastRecord
from wayfinder.store import WayfinderStore

FIXTURES = Path(__file__).parent / "fixtures" / "veto"


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def profiles():
    fixture = load("profiles.json")
    return tuple(
        TeamMapProfile.from_dict({**row, "meta_window_id": fixture["meta_window_id"]})
        for row in fixture["profiles"]
    )


def forecast(name, *, max_sequences=100):
    fixture = load(name)
    return fixture, forecast_veto(
        team_a="fnatic",
        team_b="giantx",
        meta_window_id="patch-stage2&emea-stage2-groups",
        profiles=profiles(),
        rules=VetoRules.from_dict(fixture["rules"]),
        max_sequences=max_sequences,
    )


class VetoForecastTests(unittest.TestCase):
    def test_recorded_bo1_bo3_bo5_rules_only_generate_legal_normalized_sequences(self):
        for fixture_name in ("bo1.json", "bo3.json", "bo5.json"):
            with self.subTest(fixture=fixture_name):
                fixture, result = forecast(fixture_name)
                self.assertTrue(result.sequences)
                self.assertEqual(result.rules.source, fixture["rules"]["source"])
                self.assertEqual(result.rule_confidence, 1.0)
                self.assertEqual(
                    [sequence.probability for sequence in result.sequences],
                    sorted(
                        (sequence.probability for sequence in result.sequences),
                        reverse=True,
                    ),
                )
                for sequence in result.sequences:
                    consumed_maps = [
                        step.map_name
                        for step in sequence.steps
                        if step.action in {"ban", "pick"}
                    ]
                    self.assertEqual(len(consumed_maps), len(set(consumed_maps)))
                    self.assertEqual(
                        sum(step.action == "pick" for step in sequence.steps),
                        result.rules.best_of,
                    )
                    for step in sequence.steps:
                        self.assertAlmostEqual(
                            sum(candidate.probability for candidate in step.candidates),
                            1.0,
                        )
                        if step.team != "automatic":
                            for candidate in step.candidates:
                                self.assertIn("actor", candidate.inputs)
                                self.assertIn("opponent", candidate.inputs)
                                self.assertIn(
                                    "opportunities", candidate.inputs["actor"]
                                )
                                self.assertIn(
                                    "days_since_played", candidate.inputs["opponent"]
                                )
                                self.assertTrue(candidate.reasons)

    def test_missing_rules_and_profiles_are_visible_neutral_fallbacks(self):
        result = forecast_veto(
            team_a="fnatic",
            team_b="giantx",
            meta_window_id="patch-stage2&emea-stage2-groups",
            profiles=(),
            best_of=3,
            map_pool=("Abyss", "Ascent", "Bind", "Haven", "Icebox", "Lotus", "Sunset"),
            max_sequences=5,
        )

        self.assertEqual(result.rules.source, "generic:wayfinder-v1")
        self.assertLess(result.rule_confidence, 1.0)
        self.assertTrue(
            any("exact veto rules unavailable" in row for row in result.warnings)
        )
        self.assertTrue(any("missing profile" in row for row in result.warnings))
        first = result.sequences[0].steps[0]
        self.assertTrue(any(candidate.warnings for candidate in first.candidates))
        with self.assertRaisesRegex(ValueError, "different Meta Windows"):
            forecast_veto(
                team_a="fnatic",
                team_b="giantx",
                meta_window_id="another-window",
                profiles=profiles(),
                rules=result.rules,
            )

    def test_recorded_outcome_reports_accuracy_likelihood_brier_and_calibration(self):
        fixture, result = forecast("bo3.json")
        evaluation = evaluate_forecast(result, fixture["actual"])

        self.assertGreaterEqual(evaluation.top_choice_accuracy, 0.0)
        self.assertLessEqual(evaluation.top_choice_accuracy, 1.0)
        self.assertGreater(evaluation.sequence_likelihood, 0.0)
        self.assertGreaterEqual(evaluation.brier_score, 0.0)
        self.assertEqual(len(evaluation.steps), len(fixture["actual"]))
        self.assertTrue(evaluation.calibration_samples)

    def test_store_separates_pre_match_predictions_from_backfilled_evaluation(self):
        fixture, result = forecast("bo3.json", max_sequences=10)
        with tempfile.TemporaryDirectory() as directory:
            store = WayfinderStore(Path(directory) / "wayfinder.sqlite3")
            pre_match = store.record_veto_forecast(
                series_key="fnatic-giantx:pre", forecast=result
            )
            occurred_at_ms = pre_match.created_at_ms
            while occurred_at_ms <= pre_match.created_at_ms:
                occurred_at_ms = time.time_ns() // 1_000_000
            pre_outcome = store.record_veto_outcome(
                forecast_id=pre_match.id,
                actual_steps=fixture["actual"],
                occurred_at_ms=occurred_at_ms,
            )
            backfill = store.record_veto_forecast(
                series_key="fnatic-giantx:backfill", forecast=result
            )
            backfill_outcome = store.record_veto_outcome(
                forecast_id=backfill.id,
                actual_steps=fixture["actual"],
                occurred_at_ms=backfill.created_at_ms - 1,
            )
            summary = store.veto_evaluation_summary()
            with store.session() as session:
                stored = session.get(VetoForecastRecord, pre_match.id)
                stored.series_key = "post-outcome-mutation"
                with self.assertRaises(DatabaseError):
                    session.flush()
                session.rollback()
            store.close()

        self.assertFalse(pre_outcome.backfilled)
        self.assertTrue(backfill_outcome.backfilled)
        self.assertEqual(
            pre_outcome.evaluation_json["full_sequence_accuracy"],
            evaluate_forecast(result, fixture["actual"]).full_sequence_accuracy,
        )
        self.assertEqual(summary["pre_match"]["forecast_count"], 1)
        self.assertEqual(summary["backfilled"]["forecast_count"], 1)
        self.assertTrue(summary["pre_match"]["calibration"])


if __name__ == "__main__":
    unittest.main()
