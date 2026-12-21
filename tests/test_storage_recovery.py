"""Upgrade, crash and evidence sequences that must never lose or misreport reviewed work."""
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from sqlalchemy import delete, select

from backend.workflow import LocalWorkflowService
from tests.test_end_to_end import _reviewed_manifest, _video
from wayfinder.artifacts import ArtifactStore
from wayfinder.analysis.tactics import TacticalRound
from wayfinder.domain import GroundTruthCorrection, SourceEvidence, SourcePublication, StageRun
from wayfinder.extraction import vision
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


class RecoveryCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.open()
        self.window = self.service.meta_windows()[0]['id']
        self.first = self.source('first.mp4')

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def open(self):
        self.store = WayfinderStore(self.root / 'db.sqlite3')
        self.artifacts = ArtifactStore(self.root / 'artifacts')
        self.service = LocalWorkflowService(self.store, self.artifacts)

    def reopen(self):
        self.store.close()
        self.open()

    def source(self, name, **options):
        path = self.root / name
        _video(path, **options)
        self.companion(path, _reviewed_manifest(hashlib.sha256(path.read_bytes()).hexdigest()))
        return path

    def companion(self, path, manifest=None):
        companion = Path(f'{path}.wayfinder.json')
        if manifest is None:
            return json.loads(companion.read_text())
        companion.write_text(json.dumps(manifest))

    def run_sources(self, *paths):
        batch = self.service.submit_batch(sources=[str(path) for path in paths], target_team='Fnatic',
                                          meta_window_id=self.window)
        self.service.run_batch(batch['id'])
        return self.service.batch(batch['id'])

    def dossier(self):
        return self.service.dossier(target_team='Fnatic', meta_window_id=self.window)

    def readiness(self, game_id=1):
        return ReviewService(self.store, self.artifacts).readiness(game_id)

    def side(self, side='defense', **options):
        return self.service.apply_correction(**{'correction_kind': 'side', 'map_game_id': 1, 'target_id': 1,
            'replacement': {'side': side}, 'reason': 'Reviewed', 'author': 'analyst', **options})

    def correction_ids(self):
        with self.store.session() as session:
            return list(session.scalars(select(GroundTruthCorrection.id).order_by(GroundTruthCorrection.id)))


class LegacyUpgradeTests(RecoveryCase):
    def ingest_legacy(self):
        """Leave the rows a pre-publication release leaves: another vision contract, no saved outcome, no bindings."""
        provenance, to_dict = vision.provenance, TacticalRound.to_dict
        with mock.patch.object(vision, 'provenance', lambda *args: {**provenance(*args), 'contract_hash': 'a' * 64}), \
                mock.patch.object(TacticalRound, 'to_dict',
                                  lambda row: {key: value for key, value in to_dict(row).items() if key != 'outcome'}):
            result = self.run_sources(self.first)
        self.assertEqual(result['status'], 'completed', result)
        self.forget_publication()

    def forget_publication(self):
        with self.store.session() as session:
            session.execute(delete(SourcePublication))
            session.execute(delete(SourceEvidence))

    def publication_statuses(self):
        with self.store.session() as session:
            return [row.status for row in session.scalars(select(SourcePublication))]

    def test_conflicting_rerun_keeps_a_legacy_source_pending_until_one_succeeds(self):
        self.ingest_legacy()
        self.assertFalse(self.readiness().ready)
        original = self.companion(self.first)
        changed = copy.deepcopy(original)
        changed['observations'][0]['value'] = 'different source interpretation'
        self.companion(self.first, changed)
        result = self.run_sources(self.first)
        self.assertEqual(result['status'], 'partial', result)
        self.assertIn('structural conflict', result['sources'][0]['error'])
        self.assertEqual(self.publication_statuses(), ['pending'])
        self.assertEqual(self.readiness().blocking_review_item_keys, ('source_publication_pending',))
        with self.assertRaisesRegex(ValueError, 'source publication is incomplete'):
            self.side()
        self.assertEqual(self.correction_ids(), [])
        self.companion(self.first, original)
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        self.assertEqual(self.publication_statuses(), ['complete'])
        self.assertTrue(self.readiness().ready)

    def test_failed_rerun_of_a_corrected_legacy_source_never_republishes_its_old_report(self):
        self.ingest_legacy()
        with self.store.session() as session:
            session.add(GroundTruthCorrection(correction_kind='side', map_game_id=1, target_type='rounds', target_id=1,
                replacement_json={'side': 'defense'}, reason='legacy review', reviewer='analyst',
                stale_stage_keys=['canonical_game_state', 'tactical_claims', 'dossier']))
        result = self.run_sources(self.first)
        self.assertEqual(result['status'], 'partial', result)
        self.reopen()
        self.assertEqual(self.publication_statuses(), ['pending'])
        self.assertFalse(self.readiness().ready)
        self.assertEqual(self.dossier()['round_explorer']['rounds'], [])
        self.assertEqual(self.correction_ids(), [1])

    def baselines(self, stage_key='tactical_claims'):
        with self.store.session() as session:
            return [row.output_artifact_id for row in session.scalars(select(StageRun).where(
                StageRun.map_game_id == 1, StageRun.stage_key == stage_key).order_by(StageRun.id))
                if not (row.input_json or {}).get('correction_id')]

    def test_correction_after_a_legacy_upgrade_recomputes_and_survives_reopen_and_rerun(self):
        self.ingest_legacy()
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        self.assertEqual(len(set(self.baselines())), 2, 'the upgrade must keep the legacy baseline beside the new one')
        self.assertEqual(len(self.baselines('vision_detections')), 2)
        self.assertTrue(self.readiness().ready)
        self.side()
        for step in ('saved', 'reopened', 'rerun', 'corrected again'):
            with self.subTest(step=step):
                if step == 'reopened':
                    self.reopen()
                elif step == 'rerun':
                    result = self.run_sources(self.first)
                    self.assertEqual(result['status'], 'completed', result)
                elif step == 'corrected again':
                    self.side('attack', target_id=2)
                self.assertTrue(self.readiness().ready)
                dossier = self.dossier()
                self.assertEqual([row['side'] for row in dossier['round_explorer']['rounds']], ['defense', 'attack'])
                self.assertTrue(all(row['outcome'] for row in dossier['round_explorer']['rounds']),
                                'the report must use the upgraded baseline, which has outcomes')
        self.assertEqual(self.correction_ids(), [1, 2])

    def drop_recorded_baselines(self):
        """Publish the same source result as written before results recorded their baselines."""
        with self.store.session() as session:
            publication = session.scalar(select(SourcePublication))
            result = self.service._artifact_json(publication.result_artifact_id)
        result['analysis'].pop('baselines', None)
        artifact = self.store.register_artifact(
            self.artifacts.put_bytes(json.dumps(result, sort_keys=True).encode(), 'application/json'))
        with self.store.session() as session:
            session.scalar(select(SourcePublication)).result_artifact_id = artifact.id

    def test_ambiguous_baseline_is_not_ready_and_refuses_the_correction_before_saving(self):
        self.ingest_legacy()
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        self.drop_recorded_baselines()
        readiness = self.readiness()
        self.assertFalse(readiness.ready)
        self.assertEqual(readiness.blocking_review_item_keys, ('tactical_baseline_ambiguous',))
        with self.assertRaisesRegex(ValueError, 'ambiguous uncorrected baselines'):
            self.side()
        self.assertEqual(self.correction_ids(), [])
        self.assertEqual(self.readiness().stale_stage_keys, ())
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        self.assertTrue(self.readiness().ready)
        self.side()
        self.assertTrue(self.readiness().ready)

    def test_correction_saved_while_a_rerun_changes_the_baseline_keeps_its_published_baseline(self):
        self.ingest_legacy()
        self.store.set_source_publication(1, 'Fnatic', self.window, 'complete',
                                          self.source_result_id(), str(self.artifacts.root))
        publish = self.store.set_source_publication

        def correct_first(*args, **options):
            self.side()
            publish(*args, **options)

        with mock.patch.object(self.store, 'set_source_publication', side_effect=correct_first):
            result = self.run_sources(self.first)
        self.assertEqual(result['status'], 'failed', result)
        self.assertIn('correction was saved', result['error'])
        self.assertTrue(self.readiness().ready)
        self.assertEqual(self.dossier()['round_explorer']['rounds'][0]['side'], 'defense')

    def source_result_id(self):
        with self.store.session() as session:
            return session.scalar(select(StageRun.output_artifact_id).where(StageRun.stage_key == 'source:0'))


class ForkedLockTests(RecoveryCase):
    def in_child(self, probe):
        """Run probe in a forked child while this process keeps its locks; return the child's answer."""
        reader, writer = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                os.write(writer, probe().encode())
            finally:
                os._exit(0)
        os.close(writer)
        with os.fdopen(reader) as stream:
            answer = stream.read()
        os.waitpid(pid, 0)
        return answer

    def attempt(self, key):
        try:
            with self.store.process_lock('batch', key, blocking=False):
                return 'entered'
        except BlockingIOError:
            return 'blocked'

    def test_child_is_refused_on_every_attempt_while_the_parent_holds_the_lock(self):
        with self.store.process_lock('batch', 'a'):
            answer = self.in_child(lambda: ','.join(self.attempt('a') for _ in range(3)))
        self.assertEqual(answer, 'blocked,blocked,blocked')
        self.assertEqual(self.in_child(lambda: self.attempt('a')), 'entered')

    def test_child_leaving_an_inherited_inner_lock_does_not_regain_the_outer_one(self):
        reader, writer = os.pipe()
        with self.store.process_lock('batch', 'outer'):
            with self.store.process_lock('batch', 'inner'):
                pid = os.fork()
            if pid == 0:
                try:
                    os.write(writer, ','.join(self.attempt('outer') for _ in range(2)).encode())
                finally:
                    os._exit(0)
            os.close(writer)
            with os.fdopen(reader) as stream:
                self.assertEqual(stream.read(), 'blocked,blocked')
            os.waitpid(pid, 0)


if __name__ == '__main__':
    unittest.main()
