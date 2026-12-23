"""Upgrade, crash and evidence sequences that must never lose or misreport reviewed work."""
import copy
import hashlib
import importlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from backend import workflow
from backend.workflow import LocalWorkflowService
from tests.generated import decoded_once
from tests.test_end_to_end import _reviewed_manifest, _video
from wayfinder.artifacts import ArtifactStore
from wayfinder.analysis.tactics import TacticalRound
from wayfinder.domain import (
    Artifact,
    Detection,
    GroundTruthCorrection,
    RawSample,
    SourceEvidence,
    SourcePublication,
    StageRun,
    StateInterval,
)
from wayfinder.extraction import vision
from wayfinder.extraction.clips import ClipSpec
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


class RecoveryCase(unittest.TestCase):
    def setUp(self):
        self.enterContext(decoded_once())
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
        self.companion(path, self.manifest(path))
        return path

    def manifest(self, path):
        """Each recording shows its own match, because a map that two of them show would count once."""
        key = 'vct-emea-2025-stage2-fnatic-giantx'
        manifest = json.dumps(_reviewed_manifest(hashlib.sha256(path.read_bytes()).hexdigest()))
        return json.loads(manifest if path == self.root / 'first.mp4' else manifest.replace(key, f'{key}-{path.stem}'))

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
    def ingest_legacy(self, *, read_the_same=False):
        """Leave the rows a pre-publication release leaves: another vision contract, no saved outcome, no bindings.

        Its reader knew one lane less, unless it read the same."""
        provenance, to_dict, extract = vision.provenance, TacticalRound.to_dict, workflow.extract_vision_candidate

        def extract_less(**options):
            result = extract(**options)
            return result if read_the_same else replace(result, coverage=result.coverage[:-1])

        with mock.patch.object(vision, 'provenance', lambda *args: {
                    **provenance(*args), 'temporal_rule_versions': {'killfeed': 'earlier'}}), \
                mock.patch.object(workflow, 'extract_vision_candidate', extract_less), \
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

    def test_a_corrected_legacy_source_whose_readings_did_not_change_is_published_with_its_correction(self):
        self.ingest_legacy(read_the_same=True)
        with self.store.session() as session:
            session.add(GroundTruthCorrection(correction_kind='side', map_game_id=1, target_type='rounds', target_id=1,
                replacement_json={'side': 'defense'}, reason='legacy review', reviewer='analyst',
                stale_stage_keys=['canonical_game_state', 'tactical_claims', 'dossier']))
        detections = self.baselines('vision_detections')
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        self.reopen()
        self.assertEqual(self.publication_statuses(), ['complete'])
        self.assertTrue(self.readiness().ready)
        self.assertEqual([row['side'] for row in self.dossier()['round_explorer']['rounds']], ['defense', 'attack'])
        self.assertEqual((self.correction_ids(), self.baselines('vision_detections')), ([1], detections))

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

    def rewrite_published_result(self, drop):
        """Point the publication at the same source result without the given analysis fields."""
        with self.store.session() as session:
            publication = session.scalar(select(SourcePublication))
            result = self.service._artifact_json(publication.result_artifact_id)
        for key in drop:
            result['analysis'].pop(key, None)
        artifact = self.store.register_artifact(
            self.artifacts.put_bytes(json.dumps(result, sort_keys=True).encode(), 'application/json'))
        with self.store.session() as session:
            session.scalar(select(SourcePublication)).result_artifact_id = artifact.id

    def publish_as_24c07a6(self, *, promoted):
        """24c07a6 recorded no baselines; when it promoted an older result, that had none of its own fields either."""
        self.store.set_source_publication(1, 'Fnatic', self.window, 'complete',
                                          self.source_result_id(), str(self.artifacts.root))
        self.rewrite_published_result(['baselines', *(['companion_revision_artifact_id', 'tactical_coverage_basis',
                                                       'source_manifest_tactical_coverage'] if promoted else [])])

    def test_result_promoted_from_before_publications_is_pending_on_open_and_cannot_be_edited(self):
        self.ingest_legacy()
        self.publish_as_24c07a6(promoted=True)
        self.reopen()
        self.assertEqual(self.readiness().blocking_review_item_keys, ('source_publication_pending',))
        with self.assertRaisesRegex(ValueError, 'source publication is incomplete'):
            self.side()
        self.assertEqual(self.correction_ids(), [])
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        self.side()
        self.assertTrue(self.readiness().ready)

    def test_result_24c07a6_published_itself_stays_ready_and_editable(self):
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        self.publish_as_24c07a6(promoted=False)
        self.reopen()
        self.assertTrue(self.readiness().ready)
        self.side()
        for step in ('edited', 'rerun'):
            with self.subTest(step=step):
                if step == 'rerun':
                    self.assertEqual(self.run_sources(self.first)['status'], 'completed')
                self.assertTrue(self.readiness().ready)
                self.assertEqual([row['side'] for row in self.dossier()['round_explorer']['rounds']],
                                 ['defense', 'attack'])

    def test_a_pending_legacy_recording_never_hides_the_report_of_a_new_one(self):
        self.ingest_legacy()
        with self.store.session() as session:
            session.add(GroundTruthCorrection(correction_kind='side', map_game_id=1, target_type='rounds', target_id=1,
                replacement_json={'side': 'defense'}, reason='legacy review', reviewer='analyst',
                stale_stage_keys=['canonical_game_state', 'tactical_claims', 'dossier']))
        self.assertEqual(self.run_sources(self.first)['status'], 'partial')
        second = self.source('second.mp4', broadcast_text=True)
        for step, sides in (('added', ['attack', 'attack']), ('edited', ['defense', 'attack']),
                            ('both again', ['defense', 'attack']), ('reopened', ['defense', 'attack'])):
            with self.subTest(step=step):
                if step == 'added':
                    self.assertEqual(self.run_sources(second)['status'], 'completed')
                elif step == 'edited':
                    self.side(map_game_id=2, target_id=3)
                elif step == 'both again':
                    self.assertEqual(self.run_sources(self.first, second)['status'], 'partial')
                else:
                    self.reopen()
                dossier = self.dossier()
                self.assertEqual([(row['map_game_id'], row['side']) for row in dossier['round_explorer']['rounds']],
                                 [('2', side) for side in sides])
                self.assertNotIn('blocking_map_game_ids', dossier)
                self.assertIn('first.mp4', ' '.join(dossier['unknowns']))
                self.assertFalse(self.readiness(1).ready)
                self.assertTrue(self.readiness(2).ready)

    def test_ambiguous_baseline_is_not_ready_and_refuses_the_correction_before_saving(self):
        self.ingest_legacy()
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        self.rewrite_published_result(['baselines'])
        readiness = self.readiness()
        self.assertFalse(readiness.ready)
        self.assertEqual(readiness.blocking_review_item_keys, ('tactical_baseline_ambiguous',))
        with self.assertRaisesRegex(ValueError, 'analyzed again without being published; rerun it'):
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


class PublicationMembershipTests(RecoveryCase):
    def test_map_found_by_a_failed_rerun_of_an_empty_scan_is_not_ready_or_editable_until_it_is_published(self):
        reviewed = self.companion(self.first)
        Path(f'{self.first}.wayfinder.json').unlink()
        empty = self.run_sources(self.first)
        self.assertEqual((empty['status'], empty['map_games']), ('completed', []))
        self.companion(self.first, reviewed)
        with mock.patch.object(self.service, '_extract_candidate_vision', side_effect=RuntimeError('no encoder')):
            self.assertEqual(self.run_sources(self.first)['status'], 'partial')
        for step in ('failed', 'reopened'):
            with self.subTest(step=step):
                if step == 'reopened':
                    self.reopen()
                self.assertEqual(self.readiness().blocking_review_item_keys, ('source_publication_pending',))
                with self.assertRaisesRegex(ValueError, 'source publication is incomplete'):
                    self.side()
                self.assertEqual(self.correction_ids(), [])
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        self.assertTrue(self.readiness().ready)
        self.side()
        self.assertEqual([row['side'] for row in self.dossier()['round_explorer']['rounds']], ['defense', 'attack'])

    def test_editing_a_published_map_without_readable_rounds_never_blocks_its_reruns(self):
        scan = self.root / 'scan.mp4'
        _video(scan, broadcast_text=True)
        self.assertEqual(self.run_sources(scan)['status'], 'completed')
        self.side(correction_kind='identity', replacement={'opponent': 'NRG'})
        self.assertEqual(self.readiness().stale_stage_keys, ())
        result = self.run_sources(scan)
        self.assertEqual((result['status'], result['error']), ('completed', None))
        self.assertEqual(result['map_games'][0]['opponent'], 'NRG')

    def result_path(self, source_id):
        with self.store.session() as session:
            publication = session.scalar(select(SourcePublication).where(SourcePublication.source_id == source_id))
            return self.artifacts.root / session.get(Artifact, publication.result_artifact_id).relative_path

    def test_altered_source_result_refuses_an_edit_before_saving_until_it_is_restored(self):
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        path = self.result_path(1)
        original = path.read_bytes()
        path.write_bytes(original[:-1] + b'-')
        self.assertFalse(self.readiness().ready)
        with self.assertRaisesRegex(ValueError, 'source publication is incomplete'):
            self.side()
        self.assertEqual(self.correction_ids(), [])
        path.write_bytes(original)
        self.side()
        self.assertTrue(self.readiness().ready)

    def test_a_corrected_recording_left_out_while_altered_is_never_dropped_silently_once_restored(self):
        second = self.source('second.mp4', broadcast_text=True)
        self.assertEqual(self.run_sources(self.first, second)['status'], 'completed')
        self.side()
        path = self.result_path(1)
        original = path.read_bytes()
        path.write_bytes(original[:-1] + b'-')
        self.side(map_game_id=2, target_id=3)
        dossier = self.dossier()
        self.assertEqual({row['map_game_id'] for row in dossier['round_explorer']['rounds']}, {'2'})
        self.assertIn('first.mp4', ' '.join(dossier['unknowns']))
        path.write_bytes(original)
        for again in (False, True):
            if again:
                self.assertEqual(self.run_sources(self.first)['status'], 'completed')
            self.assertEqual([(row['map_game_id'], row['side']) for row in self.dossier()['round_explorer']['rounds']],
                             [('1', 'defense'), ('2', 'defense'), ('1', 'attack'), ('2', 'attack')])

    def test_readiness_reads_only_the_publications_of_the_requested_map_games(self):
        second = self.source('second.mp4', broadcast_text=True)
        self.assertEqual(self.run_sources(self.first, second)['status'], 'completed')
        read, opened = Path.read_bytes, []
        with mock.patch.object(Path, 'read_bytes', autospec=True,
                               side_effect=lambda path: opened.append(path) or read(path)):
            self.assertTrue(self.readiness(2).ready)
        self.assertIn(self.result_path(2).resolve(), [path.resolve() for path in opened])
        self.assertNotIn(self.result_path(1).resolve(), [path.resolve() for path in opened])


DYING_WORKER = r"""
import os, sys
from pathlib import Path
from backend.workflow import LocalWorkflowService
from wayfinder.artifacts import ArtifactStore
from wayfinder.store import WayfinderStore
root, action = Path(sys.argv[1]), sys.argv[2]
store = WayfinderStore(root / 'db.sqlite3')
service = LocalWorkflowService(store, ArtifactStore(root / 'artifacts'))
complete = store.complete_stage_run
def die_while_publishing(stage_id, *args, **options):
    run = store.stage_run(stage_id)
    final = run.job_key == 'map-game:1' and run.stage_key == 'dossier' and run.idempotency_key.endswith(':baseline:0')
    if final if action == 'publish' else (run.input_json or {}).get('correction_id'):
        os._exit(71)
    return complete(stage_id, *args, **options)
store.complete_stage_run = die_while_publishing
if action == 'publish':
    batch = service.submit_batch(sources=[str(root / 'first.mp4')], target_team='Fnatic',
                                 meta_window_id=service.meta_windows()[0]['id'])
    (root / 'batch').write_text(batch['id'])
    service.run_batch(batch['id'])
else:
    service.apply_correction(correction_kind='side', map_game_id=1, target_id=1, replacement={'side': 'defense'},
                             reason='Reviewed', author='analyst')
"""


class DeadPublisherTests(RecoveryCase):
    def die(self, action):
        process = subprocess.run([sys.executable, '-B', '-c', DYING_WORKER, str(self.root), action],
                                 capture_output=True, text=True, timeout=120)
        self.assertEqual(process.returncode, 71, process.stderr)

    def recover(self):
        batch_id = (self.root / 'batch').read_text()
        self.service.prepare_batch_recovery(batch_id)
        self.service.run_batch(batch_id)
        return self.service.batch(batch_id)

    def assert_published(self, result):
        self.assertEqual((result['status'], result['error']), ('completed', None))
        self.assertTrue(self.readiness().ready)
        self.assertEqual(len(self.dossier()['round_explorer']['rounds']), 2)

    def test_recovery_then_a_fresh_batch_complete_after_death_on_the_final_dossier(self):
        self.die('publish')
        self.assertFalse(self.readiness().ready)
        self.assert_published(self.recover())
        self.assert_published(self.run_sources(self.first))

    def test_a_fresh_batch_then_recovery_complete_after_death_on_the_final_dossier(self):
        self.die('publish')
        self.assert_published(self.run_sources(self.first))
        self.assert_published(self.recover())
        with self.store.session() as session:
            self.assertEqual(list(session.scalars(select(StageRun.id).where(StageRun.status == 'running'))), [])

    def test_resubmitted_correction_completes_after_death_during_its_recomputation(self):
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        self.die('correct')
        self.assertEqual(self.correction_ids(), [1])
        self.assertFalse(self.readiness().ready)
        self.side()
        self.assertEqual(self.correction_ids(), [1])
        self.assertTrue(self.readiness().ready)
        self.assertEqual(self.dossier()['round_explorer']['rounds'][0]['side'], 'defense')

    def test_a_live_publisher_from_another_batch_keeps_its_stage(self):
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        with self.store.session() as session:
            final = session.scalar(select(StageRun).where(StageRun.idempotency_key.endswith(':baseline:0'),
                                                          StageRun.stage_key == 'dossier'))
            key, final_id = final.idempotency_key, final.id
            final.status, final.output_artifact_id = 'pending', None
        publishing, release, results = threading.Event(), threading.Event(), {}
        other = WayfinderStore(self.root / 'db.sqlite3')
        complete = self.store.complete_stage_run

        def pause(stage_id, *args, **options):
            if stage_id == final_id:
                publishing.set()
                release.wait(60)
            return complete(stage_id, *args, **options)

        def run(name, service):
            batch = service.submit_batch(sources=[str(self.first)], target_team='Fnatic', meta_window_id=self.window)
            service.run_batch(batch['id'])
            results[name] = service.batch(batch['id'])

        threads = [threading.Thread(target=run, args=('live', self.service)),
                   threading.Thread(target=run, args=('waiting', LocalWorkflowService(other, self.artifacts)))]
        try:
            with mock.patch.object(self.store, 'complete_stage_run', side_effect=pause):
                threads[0].start()
                self.assertTrue(publishing.wait(60))
                claimed = other.stage_run(final_id).updated_at_ms
                threads[1].start()
                threads[1].join(8)
                self.assertTrue(threads[1].is_alive(), results)
                self.assertEqual((other.stage_run(final_id).status, other.stage_run(final_id).updated_at_ms),
                                 ('running', claimed))
                release.set()
                for thread in threads:
                    thread.join(60)
            self.assertEqual({name: (row['status'], row['error']) for name, row in results.items()},
                             {'live': ('completed', None), 'waiting': ('completed', None)})
            self.assertEqual(other.stage_run(final_id).idempotency_key, key)
        finally:
            release.set()
            other.close()


class CombinedReportTests(RecoveryCase):
    def test_adding_a_recording_to_a_corrected_window_keeps_one_report_for_both(self):
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        self.side()
        second = self.source('second.mp4', broadcast_text=True)
        self.assertEqual(self.run_sources(second)['status'], 'completed')
        for step in ('added', 'reopened', 'added again'):
            with self.subTest(step=step):
                if step == 'reopened':
                    self.reopen()
                elif step == 'added again':
                    self.assertEqual(self.run_sources(second)['status'], 'completed')
                self.assertTrue(self.readiness(1).ready and self.readiness(2).ready)
                rounds = self.dossier()['round_explorer']['rounds']
                self.assertEqual(sorted((row['map_game_id'], row['round_number'], row['side']) for row in rounds),
                                 [('1', 1, 'defense'), ('1', 2, 'attack'), ('2', 1, 'attack'), ('2', 2, 'attack')])
        self.assertEqual(self.correction_ids(), [1])

    def test_an_unfinished_recording_does_not_take_the_report_of_the_others_down(self):
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        self.side()
        third = self.source('third.mp4', terminal=False)
        with third.open('ab') as stream:
            stream.write(b'third-source')
        self.companion(third, self.manifest(third))
        with mock.patch.object(self.service, '_extract_candidate_vision', side_effect=RuntimeError('decoder died')):
            self.assertEqual(self.run_sources(third)['status'], 'partial')
        second = self.source('second.mp4', broadcast_text=True)
        self.assertEqual(self.run_sources(second)['status'], 'completed')
        dossier = self.dossier()
        self.assertEqual({row['map_game_id'] for row in dossier['round_explorer']['rounds']}, {'1', '3'})
        self.assertIn('Source analysis is incomplete; not all Map Games are published', dossier['unknowns'])
        self.assertFalse(self.readiness(2).ready)
        self.assertEqual(self.run_sources(third)['status'], 'completed')
        self.assertEqual({row['map_game_id'] for row in self.dossier()['round_explorer']['rounds']}, {'1', '2', '3'})


class CorrectionEvidenceTests(RecoveryCase):
    EARLY_START = {'target_id': 1, 'replacement': {'setup_start_ms': 2400, 'live_start_ms': 2450}}
    NEXT_ROUND = {'target_id': 2, 'replacement': {'setup_start_ms': 2900, 'live_start_ms': 6200}}

    def setUp(self):
        super().setUp()
        self.assertEqual(self.run_sources(self.first)['status'], 'completed')
        self.sha = hashlib.sha256(self.first.read_bytes()).hexdigest()

    def clip(self, start=2300, end=3000):
        return self.service._materialize_evidence_clip(ClipSpec('1', self.sha, start, end), self.first)

    def observe(self, clip, **options):
        return self.side(correction_kind='round_observations', replacement={'observations': [{
            'id': 'reviewed-event', 'timestamp_ms': 2500, 'kind': 'pressure', 'value': 'A Main',
            'team_role': 'target_team', 'evidence_ids': [clip.sha256],
            'attributes': {'source_sha256': self.sha}}]}, **options)

    def shows_event(self):
        return 'reviewed-event' in json.dumps(self.dossier())

    def boundary_first(self, boundary, inside):
        self.side(correction_kind='round', **boundary)
        with self.assertRaisesRegex(ValueError, 'not bound to this source and live Round'):
            self.observe(self.clip())
        self.assertEqual(self.correction_ids(), [1])
        self.observe(self.clip(*inside))
        self.assertTrue(self.shows_event())
        self.assertTrue(self.readiness().ready)

    def event_first(self, boundary, inside):
        saved = self.observe(self.clip())
        self.assertTrue(self.shows_event())
        with self.assertRaisesRegex(ValueError, 'not bound to this source and live Round'):
            self.side(correction_kind='round', **boundary)
        self.reopen()
        self.assertFalse(self.shows_event())
        self.assertFalse(self.readiness().ready)
        self.assertEqual(self.correction_ids(), [1, 2])
        self.observe(self.clip(*inside), supersedes_id=saved['id'])
        self.assertTrue(self.shows_event())
        self.assertTrue(self.readiness().ready)

    def test_boundary_then_event_refuses_a_clip_from_before_the_round(self):
        self.boundary_first(self.EARLY_START, (2450, 3000))

    def test_boundary_then_event_refuses_a_clip_running_into_the_next_round(self):
        self.boundary_first(self.NEXT_ROUND, (2300, 2900))

    def test_event_then_boundary_withholds_a_clip_from_before_the_round(self):
        self.event_first(self.EARLY_START, (2450, 3000))

    def test_event_then_boundary_withholds_a_clip_running_into_the_next_round(self):
        self.event_first(self.NEXT_ROUND, (2300, 2900))

    def test_companion_evidence_outside_a_corrected_round_is_reported_unverified(self):
        unbound = 'Some historical round or outcome evidence has no verified source binding'
        self.side()
        self.assertNotIn(unbound, self.dossier()['unknowns'])
        self.side(correction_kind='round', **self.EARLY_START)
        self.assertIn(unbound, self.dossier()['unknowns'])

    def test_altered_clip_of_an_accepted_detection_blocks_readiness_but_a_rejected_one_does_not(self):
        clip = self.clip()
        with self.store.session() as session:
            interval = session.scalar(select(StateInterval).where(StateInterval.round_id == 1))
            extraction = session.scalar(select(StageRun).where(StageRun.stage_key == 'vision_detections'))
            detection = Detection(raw_sample=RawSample(state_interval=interval, timestamp_ms=2500,
                                  payload_json={'clip_sha256': clip.sha256, 'provenance': extraction.input_json}), detector_key='fixture@1',
                                  label='utility', output_json={}, detector_confidence=0.9)
            session.add(detection)
            session.flush()
            detection_id = detection.id
        path = self.artifacts.resolve(clip)
        original = path.read_bytes()
        accepted = self.side(correction_kind='detection', target_id=detection_id, replacement={'decision': 'accept'})
        self.assertTrue(self.readiness().ready)
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        self.assertEqual(self.readiness().blocking_review_item_keys, ('correction_evidence_unverified',))
        path.write_bytes(original)
        self.assertTrue(self.readiness().ready)
        self.side(correction_kind='detection', target_id=detection_id, replacement={'decision': 'reject'},
                  supersedes_id=accepted['id'])
        path.unlink()
        self.assertTrue(self.readiness().ready)

    def test_altered_evidence_blocks_every_readiness_path_until_it_is_restored(self):
        clip = self.clip()
        self.observe(clip)
        second = self.source('second.mp4', broadcast_text=True)
        self.assertEqual(self.run_sources(second)['status'], 'completed')
        batch = self.service.submit_batch(sources=[str(self.first), str(second)], target_team='Fnatic',
                                          meta_window_id=self.window)
        self.service.run_batch(batch['id'])
        self.reopen()
        if 'backend.main' not in sys.modules:
            with mock.patch.dict(os.environ, {'WAYFINDER_DB_PATH': str(self.root / 'http.sqlite3'),
                                              'WAYFINDER_ARTIFACTS_PATH': str(self.root / 'http-artifacts')}):
                importlib.import_module('backend.main')
        main = sys.modules['backend.main']

        def paths(client):
            review = ReviewService(self.store, self.artifacts)
            polled = {row['id']: row for row in client.get(f"/workflow/batches/{batch['id']}").json()['map_games']}
            return {
                'service': review.ready_map_games(),
                'batch': [key for key, row in sorted(polled.items()) if row['ready']],
                'reasons': [list(review.readiness(1).blocking_review_item_keys), polled[1]['blocking_review_item_keys']],
            }

        every, blocked = {'service': [1, 2], 'batch': [1, 2], 'reasons': [[], []]}, {
            'service': [2], 'batch': [2], 'reasons': [['correction_evidence_unverified']] * 2}
        path = self.artifacts.resolve(clip)
        original = path.read_bytes()
        with mock.patch.multiple(main, store=self.store, artifact_store=self.artifacts, workflow=self.service), \
                TestClient(main.app, base_url="http://localhost") as client:
            self.assertEqual(paths(client), every)
            path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
            self.assertEqual(paths(client), blocked)
            self.assertFalse(self.shows_event())
            path.unlink()
            self.assertEqual(paths(client), blocked)
            path.write_bytes(original)
            self.assertEqual(paths(client), every)
            self.assertTrue(self.shows_event())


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
