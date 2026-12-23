"""A companion file may write the same reviewed kill in eight ways. All of them load, and the report counts six of them right."""
import json
import tempfile
import unittest
from pathlib import Path

from wayfinder.analysis.aggregate import RoundContext
from wayfinder.analysis.dossier import _combat_summary
from wayfinder.analysis.tactics import derive_round_tactics
from wayfinder.reviewed_manifest import MANIFEST_VERSION, load_companion_file, prepare_observations, reviewed_observations

FLAT = {'killer': 'Ada', 'victim': 'Bo'}
KILL_FORMS = {
    'plain': {'attributes': FLAT},
    'padded kind': {'kind': 'kill ', 'attributes': FLAT},
    'padded series': {'series_key': ' series ', 'attributes': FLAT},
    'nested value': {'attributes': {'vision_value': FLAT}},
    'combat flat': {'kind': 'combat', 'attributes': {'vision_kind': 'kill', **FLAT}},
    'combat nested': {'kind': 'combat', 'attributes': {'vision_kind': 'kill', 'vision_value': FLAT}},
}
# These load as well, but the report keeps the spaces of a name and does not count a padded vision_kind.
LOADED_ONLY = {
    'padded player': {'attributes': {'killer': ' Ada ', 'victim': 'Bo'}},
    'padded combat': {'kind': ' combat', 'attributes': {'vision_kind': ' kill', 'vision_value': FLAT}},
}


class CompanionKillFormTests(unittest.TestCase):
    def test_a_reviewed_kill_loads_in_every_form_and_is_counted(self):
        context = RoundContext('window', '1', 1, 60_000, 'Haven', 'A', 'B', 'attack')
        for name, form in {**KILL_FORMS, **LOADED_ONLY}.items():
            with self.subTest(form=name), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'companion.json'
                path.write_text(json.dumps({
                    'contract_version': MANIFEST_VERSION, 'review_status': 'reviewed', 'source_sha256': 'a' * 64,
                    'end_ms': 60_000, 'observations': [{
                        'id': 'kill', 'reviewed': True, 'evidence_ids': ['frame'], 'series_key': 'series', 'ordinal': 1,
                        'round_number': 1, 'timestamp_ms': 5_000, 'kind': 'kill', 'value': 'kill', **form}],
                }))
                rows = reviewed_observations(prepare_observations(load_companion_file(path, 'a' * 64)),
                                             {('series', 1, 1): context}, source_sha256='a' * 64)
                self.assertEqual([row.local_id for row in rows], ['kill'])
                if name in LOADED_ONLY:
                    continue
                summary = _combat_summary([derive_round_tactics(context, rows, live_start_ms=0, end_ms=60_000)])
                self.assertEqual(summary['ordinary_kill_count'], 1)
                self.assertEqual([row['player'] for row in summary['players']], ['Ada', 'Bo'])


if __name__ == '__main__':
    unittest.main()
