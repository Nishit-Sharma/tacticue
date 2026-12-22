import copy
import unittest
from pathlib import Path

from tests.test_end_to_end import _reviewed_manifest
from wayfinder.extraction.contract import ContractError
from wayfinder.reviewed_manifest import load_companion_file, prepare_observations, reviewed_tactical_coverage


class TacticalCoverageTests(unittest.TestCase):
    def setUp(self):
        self.payload = _reviewed_manifest('a' * 64)
        self.rows = prepare_observations(self.payload)
        self.key = ('vct-emea-2025-stage2-fnatic-giantx', 1, 1)
        self.record = dict(series_key=self.key[0], ordinal=1, round_number=1,
                           kind='pressure_commitment', team_role='target_team',
                           start_ms=2400, end_ms=2800, observation_ids=['pressure-r1'],
                           review_references=['coverage:r1'], reviewed=True, status='complete')
        self.windows = {self.key: ((2200, 3500),)}

    def check(self, records, windows=None):
        payload = {**self.payload, 'tactical_coverage': records}
        return reviewed_tactical_coverage(payload, self.rows, self.windows if windows is None else windows)

    def test_complete_and_reviewed_zero_are_distinct_from_unknown(self):
        self.assertEqual(self.check([]), [])
        zero = {**self.record, 'kind': 'utility', 'observation_ids': []}
        self.assertEqual(self.check([self.record, zero]), [self.record, zero])

    def test_rejects_unverified_or_inconsistent_assertions(self):
        cases = [
            {**self.record, 'reviewed': False},
            {**self.record, 'status': 'partial'},
            {**self.record, 'review_references': []},
            {**self.record, 'observation_ids': []},
            {**self.record, 'observation_ids': ['pressure-r1', 'pressure-r1']},
            {**self.record, 'team_role': []},
            {**self.record, 'kind': ' pressure_commitment'},
            {**self.record, 'kind': 'pressure_commmitment', 'observation_ids': []},
            {**self.record, 'start_ms': 3499, 'end_ms': 3600, 'observation_ids': []},
            {**self.record, 'round_number': 99, 'observation_ids': []},
        ]
        for record in cases:
            with self.subTest(record=record), self.assertRaises(ContractError):
                self.check([record])
        with self.assertRaises(ContractError):
            self.check([self.record, copy.deepcopy(self.record)])

    def test_existing_real_companion_does_not_imply_coverage(self):
        path = Path(__file__).resolve().parents[1] / 'data/vision/five-minute-reviewed-companion.json'
        if not path.exists():
            self.skipTest('local reviewed companion unavailable')
        payload = load_companion_file(path, 'f94e75da851303216d40be486882984742dd29ee05501836cd4ca7b46e900f64')
        self.assertEqual(reviewed_tactical_coverage(payload, prepare_observations(payload)), [])

    def test_adjacent_live_windows_are_continuous_but_replay_gaps_are_not(self):
        adjacent = {self.key: ((2200, 2500), (2500, 3500))}
        self.assertEqual(self.check([self.record], adjacent), [self.record])
        gap = {self.key: ((2200, 2500), (2501, 3500))}
        with self.assertRaises(ContractError):
            self.check([self.record], gap)


if __name__ == '__main__':
    unittest.main()
