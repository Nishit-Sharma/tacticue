"""Synthetic integration checks for companion revision ownership and corrections."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sqlalchemy import select

from backend.report import Report
from backend.unfinished import result_damaged, results_missing
from backend.workflow import LocalWorkflowService
from tests.test_end_to_end import _reviewed_manifest, _video
from wayfinder.artifacts import ArtifactReference, ArtifactStore
from wayfinder.domain import GroundTruthCorrection, MapGame, Round, StageRun, StateInterval
from wayfinder.notices import Notice, NoticeKind
from wayfinder.store import WayfinderStore


class CompanionReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / 'match.mp4'
        _video(self.source)
        self.sha = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.manifest = _reviewed_manifest(self.sha)
        self.manifest['unknowns'] = ['Initial analyst note']
        self.manifest['tactical_coverage'] = [dict(
            series_key='vct-emea-2025-stage2-fnatic-giantx', ordinal=1, round_number=1,
            kind='utility', team_role='target_team', start_ms=2500, end_ms=2600,
            observation_ids=[], review_references=['review:zero'], reviewed=True, status='complete')]
        self.companion = Path(f'{self.source}.wayfinder.json')
        self.write_manifest()
        self.store = WayfinderStore(self.root / 'db.sqlite3')
        self.artifacts = ArtifactStore(self.root / 'artifacts')
        self.service = LocalWorkflowService(self.store, self.artifacts)
        self.window = self.service.meta_windows()[0]['id']
        first = self.run_batch()
        self.assertEqual(first['status'], 'completed', first)
        self.game = first['map_games'][0]['id']
        self.analysis = first['sources'][0]['result']['analysis']
        with self.store.session() as session:
            self.rounds = {row.number: row.id for row in session.scalars(select(Round).where(Round.map_game_id == self.game))}

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def write_manifest(self):
        self.companion.write_text(json.dumps(self.manifest))

    def run_batch(self):
        batch = self.service.submit_batch(sources=[str(self.source)], target_team='Fnatic', meta_window_id=self.window)
        self.service.run_batch(batch['id'])
        return self.service.batch(batch['id'])

    def artifact_path(self, artifact_id):
        artifact = self.store.artifact(artifact_id)
        return self.artifacts.resolve(ArtifactReference(artifact.sha256, artifact.relative_path,
                                                        artifact.size_bytes, artifact.media_type))

    def test_notes_revision_preserves_corrections_replay_coverage_and_reload(self):
        obs = next(row for row in self.analysis['observations'] if row['local_id'] == 'pressure-r2')
        label = {'schema_version': 'candidate-1.1', 'source_sha256': self.sha, 'map_game_ordinal': 1,
            'reviewer': 'analyst', 'reviewed_round_scope': {'review_status': 'human_reviewed',
            'round_ids': ['2'], 'round_count': 1, 'killfeed_event_counts': {'2': 0}},
            'killfeed_events': [], 'spike_detonation_deaths': []}
        label_ref = self.artifacts.put_bytes(json.dumps(label).encode(), 'application/vnd.wayfinder.reviewed-labels+json')
        self.store.register_artifact(label_ref)
        correction = self.service.apply_correction(correction_kind='round_observations', map_game_id=self.game,
            target_id=self.rounds[2], replacement={'observations': [dict(id='analyst', timestamp_ms=6500,
                kind='pressure', value='corrected', team_role='target_team', evidence_ids=obs['evidence_ids'],
                attributes={'source_sha256': self.sha})], 'reviewed_scope_complete_round_killfeed': True,
                'reviewed_labels_sha256': label_ref.sha256}, reason='reviewed', author='analyst')
        with self.store.session() as session:
            game = session.get(MapGame, self.game)
            interval = StateInterval(segment_id=game.series.segment_id, round_id=None, start_ms=2400,
                end_ms=2600, broadcast_state='live_observer_feed', game_state='unknown')
            session.add(interval); session.flush(); interval_id = interval.id
        replay = self.service.apply_correction(correction_kind='live_replay', map_game_id=self.game,
            target_id=interval_id, replacement={'broadcast_state': 'replay'}, reason='replay', author='analyst')
        self.manifest['unknowns'] = ['Changed analyst note']
        self.write_manifest()
        for _ in range(2):
            result = self.run_batch()
            self.assertEqual(result['status'], 'completed', result)
            self.assertEqual([row['id'] for row in result['map_games']], [self.game])
            analysis = result['sources'][0]['result']['analysis']
            self.assertIn('Initial analyst note', analysis['unknowns'])
            self.assertIn('Changed analyst note', analysis['unknowns'])
            self.assertEqual(analysis['tactical_coverage_revision']['status'], 'stale')
            self.assertEqual(analysis['effective_tactical_coverage'], [])
            dossier = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
            body = json.dumps(dossier)
            self.assertNotIn('pressure-r1', body)
            self.assertIn('corrected', body)
            self.assertEqual(len(dossier['round_explorer']['rounds']), 2)
        self.manifest['unknowns'] = ['Latest analyst note']
        self.write_manifest()
        latest = self.run_batch()
        self.assertEqual(latest['status'], 'completed', latest)
        self.assertIn('Latest analyst note', latest['sources'][0]['result']['analysis']['unknowns'])
        for note in ('Initial analyst note', 'Changed analyst note', 'Latest analyst note'):
            self.assertIn(note, self.service.dossier(target_team='Fnatic', meta_window_id=self.window)['unknowns'])
        with self.store.session() as session:
            self.assertEqual(list(session.scalars(select(MapGame.id))), [self.game])
            self.assertEqual({row.number: row.id for row in session.scalars(select(Round).where(Round.map_game_id == self.game))}, self.rounds)
            self.assertEqual(list(session.scalars(select(GroundTruthCorrection.id).order_by(GroundTruthCorrection.id))), [correction['id'], replay['id']])
            stored = session.get(GroundTruthCorrection, correction['id']).replacement_json
            self.assertTrue(stored['reviewed_scope_complete_round_killfeed'])
            self.assertEqual(stored['reviewed_labels_sha256'], label_ref.sha256)
        code = '''import json,sys\nfrom sqlalchemy import select\nfrom wayfinder.store import WayfinderStore\nfrom wayfinder.artifacts import ArtifactStore\nfrom wayfinder.domain import MapGame,Round,GroundTruthCorrection\nfrom backend.workflow import LocalWorkflowService\ns=WayfinderStore(sys.argv[1]); w=LocalWorkflowService(s,ArtifactStore(sys.argv[2])); d=w.dossier(target_team="Fnatic",meta_window_id=sys.argv[3]);\nwith s.session() as q: print(json.dumps({"games":list(q.scalars(select(MapGame.id))),"rounds":[[x.number,x.id] for x in q.scalars(select(Round).order_by(Round.number))],"corrections":list(q.scalars(select(GroundTruthCorrection.id).order_by(GroundTruthCorrection.id))),"dossier":d}))\ns.close()'''
        self.store.close()
        result = subprocess.run([sys.executable, '-B', '-c', code, str(self.root / 'db.sqlite3'), str(self.root / 'artifacts'), self.window], check=True, capture_output=True, text=True)
        persisted = json.loads(result.stdout)
        self.assertEqual(persisted['games'], [self.game])
        self.assertEqual(dict(persisted['rounds']), self.rounds)
        self.assertEqual(persisted['corrections'], [correction['id'], replay['id']])
        self.assertIn('corrected', json.dumps(persisted['dossier']))
        self.assertNotIn('pressure-r1', json.dumps(persisted['dossier']))
        for note in ('Initial analyst note', 'Changed analyst note', 'Latest analyst note'):
            self.assertIn(note, persisted['dossier']['unknowns'])
        self.store = WayfinderStore(self.root / 'db.sqlite3')

    def test_uncorrected_revisions_reuse_original_map_and_accumulate_notes(self):
        self.manifest['unknowns'] = ['Uncorrected revision note']
        self.companion.write_text(json.dumps(self.manifest, sort_keys=True, indent=2))
        result = self.run_batch()
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual([row['id'] for row in result['map_games']], [self.game])
        dossier = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertEqual(len(dossier['round_explorer']['rounds']), 2)
        self.assertIn('pressure-r1', json.dumps(dossier))
        self.assertIn('Initial analyst note', dossier['unknowns'])
        self.assertIn('Uncorrected revision note', dossier['unknowns'])
        with self.store.session() as session:
            self.assertEqual(list(session.scalars(select(MapGame.id))), [self.game])

    def test_an_older_analysis_that_does_not_keep_notes_and_gaps_apart_loses_neither(self):
        extract = LocalWorkflowService._extract_candidate_vision

        def with_a_gap(service, **kwargs):
            *rest, unread = extract(service, **kwargs)
            return *rest, (*unread, Notice(NoticeKind.MAP, 'Ascent', 'Earlier gap'))

        for kept_apart in (True, False):
            with self.subTest(kept_apart=kept_apart):
                self.manifest['unknowns'] = [f'Middle note {kept_apart}']
                self.write_manifest()
                with mock.patch.object(LocalWorkflowService, '_extract_candidate_vision', with_a_gap):
                    batch = self.run_batch()
                if not kept_apart:
                    with self.store.session() as session:
                        run = session.scalar(select(StageRun).where(
                            StageRun.job_key == f"batch:{batch['id']}", StageRun.stage_key == 'source:0'))
                        saved = self.service._artifact_json(run.output_artifact_id)
                    del saved['analysis']['companion_revision_artifact_id']
                    older = self.store.register_artifact(self.artifacts.put_bytes(json.dumps(saved).encode(), 'application/json'))
                    with self.store.session() as session:
                        session.get(StageRun, run.id).output_artifact_id = older.id
                self.manifest['unknowns'] = ['Newest note']
                self.write_manifest()
                self.assertEqual(self.run_batch()['status'], 'completed')
                shown = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)['unknowns']
                self.assertLessEqual({'Initial analyst note', f'Middle note {kept_apart}', 'Newest note'}, set(shown))
                self.assertEqual('Ascent: Earlier gap' in shown, not kept_apart)

    def test_a_new_note_waits_until_its_analysis_is_published(self):
        before = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.manifest['unknowns'] = ['Later analyst note']
        self.write_manifest()
        for owner, moment in ((Report, 'build'), (WayfinderStore, 'set_source_publication')):
            with self.subTest(moment=moment):
                with mock.patch.object(owner, moment, side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                    self.run_batch()
                shown = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
                self.assertEqual(shown['unknowns'], before['unknowns'])
        self.run_batch()
        shown = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertLessEqual({'Initial analyst note', 'Later analyst note'}, set(shown['unknowns']))

    def test_unreadable_saved_result_marks_notes_unknown(self):
        self.manifest['unknowns'] = ['Revision note']
        self.write_manifest()
        result = self.run_batch()
        self.assertEqual(result['status'], 'completed', result)
        with self.store.session() as session:
            run = session.scalar(select(StageRun).where(StageRun.job_key == f"batch:{result['id']}",
                StageRun.stage_key == 'source:0'))
            artifact_id = run.output_artifact_id
        path = self.artifact_path(artifact_id)
        original = path.read_bytes()
        name = self.source.name
        for mode in ('tampered', 'missing'):
            if mode == 'tampered':
                path.write_bytes(b'not the source result')
            else:
                path.unlink()
            dossier = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
            # The rounds are still there, so the report has to say where they are from.
            self.assertTrue(dossier['round_explorer']['rounds'])
            damaged, missing = result_damaged(name, copy_shown=True), results_missing([name], copy_shown=True, can_run=True)
            for text in (damaged, missing):
                self.assertTrue(text.endswith(' Until then, the report shows an earlier saved copy.'), text)
            self.assertEqual((damaged in dossier['unknowns'], dossier.get('results_missing')),
                             (True, None) if mode == 'tampered' else (False, missing))
            path.write_bytes(original)

    def test_tampered_cached_revision_is_rejected_on_retry(self):
        self.manifest['unknowns'] = ['Revision note']
        self.write_manifest()
        first = self.run_batch()
        self.assertEqual(first['status'], 'completed', first)
        revision_id = first['sources'][0]['result']['analysis']['companion_revision_artifact_id']
        path = self.artifact_path(revision_id)
        path.write_bytes(b'altered revision')
        retry = self.run_batch()
        self.assertNotEqual(retry['status'], 'completed', retry)
        self.assertIn('revision', retry['sources'][0]['error'].lower())
        with self.store.session() as session:
            self.assertEqual(list(session.scalars(select(MapGame.id))), [self.game])

    def test_tampered_stored_source_rejects_revision_and_preserves_history(self):
        correction = self.service.apply_correction(correction_kind='side', map_game_id=self.game,
            target_id=self.rounds[1], replacement={'side': 'defense'}, reason='reviewed', author='analyst')
        self.manifest['unknowns'] = ['Revision note']
        self.write_manifest()
        stored_source = self.service._source_artifact_path(self.sha)
        content = stored_source.read_bytes()
        stored_source.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
        result = self.run_batch()
        self.assertNotEqual(result['status'], 'completed', result)
        self.assertIn('source bytes changed', result['sources'][0]['error'])
        with self.store.session() as session:
            self.assertEqual(list(session.scalars(select(MapGame.id))), [self.game])
            self.assertEqual(list(session.scalars(select(GroundTruthCorrection.id))), [correction['id']])
            self.assertEqual({row.number: row.id for row in session.scalars(select(Round).where(Round.map_game_id == self.game))}, self.rounds)

    def test_interrupted_source_result_can_retry_without_duplicate_map(self):
        self.manifest['unknowns'] = ['Interrupted revision note']
        self.write_manifest()
        analyze = self.service._analyze_source
        def interrupt_after_analysis(**kwargs):
            analyze(**kwargs)
            raise RuntimeError('simulated interruption before source result')
        with mock.patch.object(self.service, '_analyze_source', side_effect=interrupt_after_analysis):
            failed = self.run_batch()
        self.assertNotEqual(failed['status'], 'completed', failed)
        self.assertNotIn('Interrupted revision note', self.service.dossier(target_team='Fnatic', meta_window_id=self.window)['unknowns'])
        retried = self.run_batch()
        self.assertEqual(retried['status'], 'completed', retried)
        self.assertIn('Interrupted revision note', self.service.dossier(target_team='Fnatic', meta_window_id=self.window)['unknowns'])
        with self.store.session() as session:
            self.assertEqual(list(session.scalars(select(MapGame.id))), [self.game])
            self.assertEqual({row.number: row.id for row in session.scalars(select(Round).where(Round.map_game_id == self.game))}, self.rounds)
        self.manifest['round_signals'][0]['round_number'] = 3
        self.write_manifest()
        self.assertNotEqual(self.run_batch()['status'], 'completed')
        with self.store.session() as session:
            self.assertEqual(list(session.scalars(select(MapGame.id))), [self.game])

    def test_structural_revision_conflicts_leave_existing_corrections_intact(self):
        self.service.apply_correction(correction_kind='side', map_game_id=self.game, target_id=self.rounds[1],
            replacement={'side': 'defense'}, reason='reviewed', author='analyst')
        original = json.loads(json.dumps(self.manifest))
        for mutation in ('round_identity', 'interval', 'observation', 'metadata', 'coverage'):
            self.manifest = json.loads(json.dumps(original))
            if mutation == 'round_identity':
                self.manifest['round_signals'][0]['round_number'] = 3
            elif mutation == 'interval':
                self.manifest['index_samples'][2]['timestamp_ms'] = 2100
            elif mutation == 'observation':
                self.manifest['observations'][0]['value'] = 'different reviewed fact'
            elif mutation == 'metadata':
                self.manifest['metadata']['aliases']['fnc'] = ['other']
            else:
                self.manifest['tactical_coverage'][0]['review_references'] = ['different review']
            self.write_manifest()
            result = self.run_batch()
            self.assertNotEqual(result['status'], 'completed', (mutation, result))
            self.assertTrue(result['sources'][0]['error'], (mutation, result))
            with self.store.session() as session:
                self.assertEqual(list(session.scalars(select(MapGame.id))), [self.game])
                self.assertEqual({row.number: row.id for row in session.scalars(select(Round).where(Round.map_game_id == self.game))}, self.rounds)
                self.assertEqual(len(list(session.scalars(select(GroundTruthCorrection.id)))), 1)
            dossier = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
            self.assertEqual(dossier['effective_ground_truth'][str(self.game)]['rounds'][0]['side'], 'defense')
