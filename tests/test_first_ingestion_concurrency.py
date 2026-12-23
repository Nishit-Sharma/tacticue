"""Separate-process and crash probes for first-source publication (synthetic media)."""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from sqlalchemy import delete, select

from backend.workflow import LocalWorkflowService
from tests.generated import decoded_once
from tests.test_end_to_end import _reviewed_manifest, _video
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import GroundTruthCorrection, MapGame, RawSample, Round, Source, SourcePublication, StateInterval
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


WORKER = r'''
import json, os, sys, time
from pathlib import Path
from backend.workflow import LocalWorkflowService
from wayfinder.artifacts import ArtifactStore
from wayfinder.store import WayfinderStore
root=Path(sys.argv[1]); source=root/(sys.argv[4] if len(sys.argv) > 4 else 'match.mp4'); mode=sys.argv[2]; label=sys.argv[3]
store=WayfinderStore(root/'db.sqlite3')
service=LocalWorkflowService(store, ArtifactStore(root/'artifacts'), reviewed_companions={str(source):root/(label+'.json')})
window=service.meta_windows()[0]['id']
batch=service.submit_batch(sources=[str(source)],target_team='Fnatic',meta_window_id=window)
(root/(label+'.batch')).write_text(batch['id'])
if mode == 'race':
    original=service.ingestor.ingest
    def synchronized(*args, **kwargs):
        result=original(*args, **kwargs)
        (root/(label+'.ready')).write_text('ready')
        deadline=time.monotonic()+20
        while not (root/'go').exists():
            if time.monotonic()>deadline: raise RuntimeError('test barrier timed out')
            time.sleep(.02)
        return result
    service.ingestor.ingest=synchronized
elif mode == 'crash':
    original=service._persist_game_state
    def crash_after_first(**kwargs):
        result=original(**kwargs)
        os._exit(77)
    service._persist_game_state=crash_after_first
elif mode == 'crash_during_map':
    from sqlalchemy.orm import Session
    from wayfinder.domain import Round
    original=Session.flush
    def crash_after_round_flush(session, *args, **kwargs):
        has_new_round=any(isinstance(row, Round) for row in session.new)
        result=original(session, *args, **kwargs)
        if has_new_round: os._exit(79)
        return result
    Session.flush=crash_after_round_flush
elif mode == 'crash_after_analysis':
    original=service._analyze_source
    def crash_before_source_result(**kwargs):
        original(**kwargs)
        os._exit(78)
    service._analyze_source=crash_before_source_result
elif mode == 'crash_after_publish':
    original=store.set_source_publication
    def crash_after_publish(*args, **kwargs):
        result=original(*args, **kwargs)
        status = kwargs.get('status', args[3] if len(args) > 3 else None)
        if status == 'complete': os._exit(80)
        return result
    store.set_source_publication=crash_after_publish
elif mode == 'crash_after_source_stage':
    original=service.runner.run_stage
    def crash_after_source_stage(*args, **kwargs):
        result=original(*args, **kwargs)
        if kwargs.get('stage_key') == 'source:0': os._exit(81)
        return result
    service.runner.run_stage=crash_after_source_stage
elif mode == 'pause_after_first':
    original=service._persist_game_state
    counter=[0]
    def pause_after_first(**kwargs):
        result=original(**kwargs)
        counter[0] += 1
        if counter[0] == 1:
            (root/'first_map_persisted').write_text('ready')
            deadline=time.monotonic()+30
            while not (root/'resume').exists():
                if time.monotonic()>deadline: raise RuntimeError('test pause timed out')
                time.sleep(.02)
        return result
    service._persist_game_state=pause_after_first
elif mode in ('crash_acquire', 'crash_progressive', 'crash_vision'):
    from wayfinder.jobs import JobRunner
    original=JobRunner.run_stage
    def crash_during_stage(runner, *args, **kwargs):
        stage=kwargs.get('stage_key')
        job=kwargs.get('job_key', '')
        match = ((mode == 'crash_acquire' and stage == 'source_acquire') or
                 (mode == 'crash_progressive' and stage == 'dossier' and job.startswith('progressive:')) or
                 (mode == 'crash_vision' and stage == 'vision_detections'))
        if match:
            operation=kwargs['operation']
            def crash_after_operation():
                operation()
                os._exit({'crash_acquire': 82, 'crash_progressive': 83, 'crash_vision': 84}[mode])
            kwargs['operation']=crash_after_operation
        return original(runner, *args, **kwargs)
    JobRunner.run_stage=crash_during_stage
service.run_batch(batch['id'])
(root/(label+'.result')).write_text(json.dumps(service.batch(batch['id'])))
store.close()
'''


def two_map_manifest(sha):
    manifest = _reviewed_manifest(sha)
    manifest['end_ms'] = 20_000
    manifest['metadata']['series'][0]['maps'] = ['Ascent', 'Bind']
    for row in copy.deepcopy(manifest['index_samples']):
        row['timestamp_ms'] += 10_000
        if row['official_map']:
            row['official_map'] = 'Bind'
        manifest['index_samples'].append(row)
    for row in copy.deepcopy(manifest['round_signals']):
        row['timestamp_ms'] += 10_000
        manifest['round_signals'].append(row)
    for row in copy.deepcopy(manifest['observations']):
        row['timestamp_ms'] += 10_000
        row['ordinal'] = 2
        row['id'] += '-map2'
        manifest['observations'].append(row)
    return manifest


class FirstIngestionTests(unittest.TestCase):
    def setUp(self):
        # The processes that a test starts decode for themselves.
        self.enterContext(decoded_once())
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / 'match.mp4'
        _video(self.source, broadcast_text=True)
        self.sha = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.manifest = two_map_manifest(self.sha)
        for label in ('one', 'two'):
            (self.root / f'{label}.json').write_text(json.dumps(self.manifest))
        self.store = WayfinderStore(self.root / 'db.sqlite3')
        self.artifacts = ArtifactStore(self.root / 'artifacts')
        self.service = LocalWorkflowService(self.store, self.artifacts,
            reviewed_companions={str(self.source): self.root / 'one.json'})
        self.window = self.service.meta_windows()[0]['id']

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def spawn(self, mode, label, source='match.mp4'):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        return subprocess.Popen([sys.executable, '-B', '-c', WORKER, str(self.root), mode, label, source],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

    def finish(self, process, expected=0):
        out, err = process.communicate(timeout=90)
        self.assertEqual(process.returncode, expected, (out, err))

    def race(self, distinct_locators=False):
        processes = [self.spawn('race', label, 'match2.mp4' if distinct_locators and label == 'two' else 'match.mp4') for label in ('one', 'two')]
        try:
            deadline = time.monotonic() + 30
            while not all((self.root / f'{label}.ready').exists() for label in ('one', 'two')):
                if any(p.poll() is not None for p in processes) or time.monotonic() > deadline:
                    self.fail('workers failed to reach source-analysis barrier')
                time.sleep(.02)
            (self.root / 'go').write_text('go')
            for process in processes:
                self.finish(process)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
        return [json.loads((self.root / f'{label}.result').read_text()) for label in ('one', 'two')]

    def assert_two_unique_maps(self):
        with self.store.session() as session:
            games = list(session.scalars(select(MapGame).order_by(MapGame.ordinal)))
            self.assertEqual([game.ordinal for game in games], [1, 2])
            ids = [game.id for game in games]
            rounds = list(session.scalars(select(Round).order_by(Round.map_game_id, Round.number)))
            self.assertEqual([(row.map_game_id, row.number) for row in rounds], [(ids[0], 1), (ids[0], 2), (ids[1], 1), (ids[1], 2)])
        return ids

    def test_two_processes_same_first_companion_create_one_canonical_set(self):
        results = self.race()
        self.assertTrue(all(row['status'] == 'completed' for row in results), results)
        ids = self.assert_two_unique_maps()
        self.assertEqual([sorted(game['id'] for game in result['map_games']) for result in results], [ids, ids])

    def test_two_processes_conflicting_first_companions_do_not_publish_two_baselines(self):
        changed = copy.deepcopy(self.manifest)
        changed['observations'][0]['value'] = 'different source interpretation'
        (self.root / 'two.json').write_text(json.dumps(changed))
        results = self.race()
        self.assertEqual(sorted(row['status'] for row in results), ['completed', 'partial'], results)
        self.assertIn('conflict', next(row for row in results if row['status'] == 'partial')['sources'][0]['error'].lower())
        self.assert_two_unique_maps()

    def test_two_processes_compatible_note_revision_share_one_baseline(self):
        revised = copy.deepcopy(self.manifest)
        revised['unknowns'] = ['Concurrent reviewed note']
        (self.root / 'two.json').write_text(json.dumps(revised))
        results = self.race()
        self.assertTrue(all(row['status'] == 'completed' for row in results), results)
        ids = self.assert_two_unique_maps()
        self.assertEqual([sorted(game['id'] for game in result['map_games']) for result in results], [ids, ids])
        self.assertIn('Concurrent reviewed note', self.service.dossier(target_team='Fnatic', meta_window_id=self.window)['unknowns'])

    def test_identical_source_bytes_via_different_locators_conflict_safely(self):
        shutil.copyfile(self.source, self.root / 'match2.mp4')
        changed = copy.deepcopy(self.manifest)
        changed['observations'][0]['value'] = 'different source interpretation'
        (self.root / 'two.json').write_text(json.dumps(changed))
        results = self.race(distinct_locators=True)
        self.assertEqual(sorted(row['status'] for row in results), ['completed', 'partial'], results)
        self.assertIn('conflict', next(row for row in results if row['status'] == 'partial')['sources'][0]['error'].lower())
        self.assert_two_unique_maps()
        with self.store.session() as session:
            sources = list(session.scalars(select(Source)))
            self.assertEqual(len(sources), 1)
            locators = {row['locator'] for row in sources[0].metadata_json.get('locators', [])}
            self.assertEqual(locators, {str(self.source.resolve()), str((self.root / 'match2.mp4').resolve())})

    def test_process_death_after_first_map_never_publishes_partial_as_ready_and_recovers(self):
        process = self.spawn('crash', 'one')
        self.finish(process, expected=77)
        batch_id = (self.root / 'one.batch').read_text()
        with self.store.session() as session:
            partial_games = list(session.scalars(select(MapGame.id)))
        for game in partial_games:
            self.assertFalse(ReviewService(self.store, self.artifacts).readiness(game).ready)
        before = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertEqual(len(before['round_explorer']['rounds']), 0, before)
        retried = self.service.submit_batch(sources=[str(self.source)], target_team='Fnatic', meta_window_id=self.window)
        self.service.run_batch(retried['id'])
        recovered = self.service.batch(retried['id'])
        self.assertEqual(recovered['status'], 'completed', recovered)
        ids = self.assert_two_unique_maps()
        self.assertTrue(set(partial_games).issubset(ids))
        self.service.prepare_batch_recovery(batch_id)
        self.service.run_batch(batch_id)
        self.assertEqual(self.service.batch(batch_id)['status'], 'completed')
        self.assertEqual(self.assert_two_unique_maps(), ids)
        self.store.close()
        self.store = WayfinderStore(self.root / 'db.sqlite3')
        reopened = LocalWorkflowService(self.store, self.artifacts).dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertEqual(len(reopened['round_explorer']['rounds']), 4, reopened)

    def test_process_death_after_analysis_before_source_result_recovers(self):
        process = self.spawn('crash_after_analysis', 'one')
        self.finish(process, expected=78)
        batch_id = (self.root / 'one.batch').read_text()
        before = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertEqual(len(before['round_explorer']['rounds']), 0, before)
        with self.store.session() as session:
            existing = list(session.scalars(select(MapGame.id)))
        for game in existing:
            self.assertFalse(ReviewService(self.store, self.artifacts).readiness(game).ready)
        retried = self.service.submit_batch(sources=[str(self.source)], target_team='Fnatic', meta_window_id=self.window)
        self.service.run_batch(retried['id'])
        self.assertEqual(self.service.batch(retried['id'])['status'], 'completed')
        ids = self.assert_two_unique_maps()
        self.assertTrue(set(existing).issubset(ids))
        self.service.prepare_batch_recovery(batch_id)
        self.service.run_batch(batch_id)
        self.assertEqual(self.service.batch(batch_id)['status'], 'completed')
        self.assertEqual(self.assert_two_unique_maps(), ids)

    def test_process_death_inside_map_transaction_rolls_back_and_recovers(self):
        process = self.spawn('crash_during_map', 'one')
        self.finish(process, expected=79)
        with self.store.session() as session:
            self.assertEqual(list(session.scalars(select(MapGame.id))), [])
            self.assertEqual(list(session.scalars(select(Round.id))), [])
        before = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertEqual(len(before['round_explorer']['rounds']), 0, before)
        retried = self.service.submit_batch(sources=[str(self.source)], target_team='Fnatic', meta_window_id=self.window)
        self.service.run_batch(retried['id'])
        self.assertEqual(self.service.batch(retried['id'])['status'], 'completed')
        self.assert_two_unique_maps()

    def test_process_death_at_publication_never_exposes_half_a_map_set(self):
        process = self.spawn('crash_after_publish', 'one')
        self.finish(process, expected=80)
        with self.store.session() as session:
            ids = list(session.scalars(select(MapGame.id)))
        ready = [ReviewService(self.store, self.artifacts).readiness(game).ready for game in ids]
        dossier = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        count = len(dossier['round_explorer']['rounds'])
        if any(ready):
            self.assertEqual(len(ids), 2)
            self.assertTrue(all(ready))
            self.assertEqual(count, 4, dossier)
        else:
            self.assertEqual(count, 0, dossier)
        retried = self.service.submit_batch(sources=[str(self.source)], target_team='Fnatic', meta_window_id=self.window)
        self.service.run_batch(retried['id'])
        self.assertEqual(self.service.batch(retried['id'])['status'], 'completed')
        self.assert_two_unique_maps()

    def test_process_death_after_source_stage_before_dossier_remains_pending_and_recovers(self):
        process = self.spawn('crash_after_source_stage', 'one')
        self.finish(process, expected=81)
        batch_id = (self.root / 'one.batch').read_text()
        with self.store.session() as session:
            ids = list(session.scalars(select(MapGame.id)))
        self.assertEqual(len(ids), 2)
        for game in ids:
            self.assertFalse(ReviewService(self.store, self.artifacts).readiness(game).ready)
        before = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertEqual(len(before['round_explorer']['rounds']), 0, before)
        retried = self.service.submit_batch(sources=[str(self.source)], target_team='Fnatic', meta_window_id=self.window)
        self.service.run_batch(retried['id'])
        self.assertEqual(self.service.batch(retried['id'])['status'], 'completed')
        self.assertEqual(self.assert_two_unique_maps(), ids)
        self.service.prepare_batch_recovery(batch_id)
        self.service.run_batch(batch_id)
        self.assertEqual(self.service.batch(batch_id)['status'], 'completed')

    def test_revision_crash_and_retry_preserve_corrected_history(self):
        first = self.service.submit_batch(sources=[str(self.source)], target_team='Fnatic', meta_window_id=self.window)
        self.service.run_batch(first['id'])
        self.assertEqual(self.service.batch(first['id'])['status'], 'completed')
        ids = self.assert_two_unique_maps()
        with self.store.session() as session:
            round_id = session.scalar(select(Round.id).where(Round.map_game_id == ids[0], Round.number == 1))
        correction = self.service.apply_correction(correction_kind='side', map_game_id=ids[0], target_id=round_id,
            replacement={'side': 'defense'}, reason='reviewed', author='analyst')
        revised = copy.deepcopy(self.manifest)
        revised['unknowns'] = ['Revision after correction']
        (self.root / 'one.json').write_text(json.dumps(revised))
        process = self.spawn('crash_after_analysis', 'one')
        self.finish(process, expected=78)
        retried = self.service.submit_batch(sources=[str(self.source)], target_team='Fnatic', meta_window_id=self.window)
        self.service.run_batch(retried['id'])
        self.assertEqual(self.service.batch(retried['id'])['status'], 'completed')
        self.assertEqual(self.assert_two_unique_maps(), ids)
        dossier = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertEqual(dossier['effective_ground_truth'][str(ids[0])]['rounds'][0]['side'], 'defense')
        self.assertIn('Revision after correction', dossier['unknowns'])
        with self.store.session() as session:
            self.assertEqual(list(session.scalars(select(GroundTruthCorrection.id))), [correction['id']])

    def test_correction_cannot_commit_against_partial_first_map_set(self):
        process = self.spawn('pause_after_first', 'one')
        try:
            deadline = time.monotonic() + 25
            while not (self.root / 'first_map_persisted').exists():
                if process.poll() is not None or time.monotonic() > deadline:
                    self.fail('worker did not persist first map')
                time.sleep(.02)
            with self.store.session() as session:
                game_id = session.scalar(select(MapGame.id))
                round_id = session.scalar(select(Round.id).where(Round.map_game_id == game_id))
            outcome = []
            def correct():
                try:
                    outcome.append(self.service.apply_correction(correction_kind='side', map_game_id=game_id,
                        target_id=round_id, replacement={'side': 'defense'}, reason='reviewed', author='analyst'))
                except Exception as error:
                    outcome.append(error)
            thread = threading.Thread(target=correct, daemon=True)
            thread.start()
            thread.join(timeout=1)
            with self.store.session() as session:
                self.assertEqual(list(session.scalars(select(GroundTruthCorrection.id))), [],
                    'correction committed while only one map was persisted')
            (self.root / 'resume').write_text('resume')
            self.finish(process)
            thread.join(timeout=20)
            self.assertFalse(thread.is_alive(), 'correction did not finish after source publication')
            self.assertEqual(len(outcome), 1)
            self.assert_two_unique_maps()
            if not isinstance(outcome[0], Exception):
                dossier = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
                self.assertEqual(dossier['effective_ground_truth'][str(game_id)]['rounds'][0]['side'], 'defense')
        finally:
            (self.root / 'resume').write_text('resume')
            if process.poll() is None:
                process.kill()
                process.communicate()

    def recover_stage_crash(self, mode, exit_code):
        process = self.spawn(mode, 'one')
        self.finish(process, expected=exit_code)
        with self.store.session() as session:
            ids = list(session.scalars(select(MapGame.id)))
        for game in ids:
            self.assertFalse(ReviewService(self.store, self.artifacts).readiness(game).ready)
        before = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertEqual(len(before['round_explorer']['rounds']), 0, before)
        retried = self.service.submit_batch(sources=[str(self.source)], target_team='Fnatic', meta_window_id=self.window)
        self.service.run_batch(retried['id'])
        self.assertEqual(self.service.batch(retried['id'])['status'], 'completed', self.service.batch(retried['id']))
        recovered = self.assert_two_unique_maps()
        self.assertTrue(set(ids).issubset(recovered))
        if mode == 'crash_vision':
            with self.store.session() as session:
                rows = list(session.execute(select(Round.map_game_id, RawSample.payload_json)
                    .join(StateInterval, StateInterval.round_id == Round.id)
                    .join(RawSample, RawSample.state_interval_id == StateInterval.id)))
            keys = [(game_id, payload['sample_key']) for game_id, payload in rows if 'sample_key' in payload]
            self.assertTrue(keys, 'vision fixture should persist coverage samples')
            self.assertEqual(len(keys), len(set(keys)), 'vision retry duplicated sampled coverage')

    def test_dead_acquisition_stage_recovers(self):
        self.recover_stage_crash('crash_acquire', 82)

    def test_dead_progressive_dossier_stage_recovers(self):
        self.recover_stage_crash('crash_progressive', 83)

    def test_dead_vision_detection_stage_recovers(self):
        self.recover_stage_crash('crash_vision', 84)

    def test_unmarked_legacy_early_correction_is_blocked_and_preserved(self):
        process = self.spawn('crash', 'one')
        self.finish(process, expected=77)
        with self.store.session() as session:
            game = session.scalar(select(MapGame))
            self.assertIsNotNone(game.metadata_json.get('signal_manifest_artifact_id'))
            round_id = session.scalar(select(Round.id).where(Round.map_game_id == game.id, Round.number == 1))
            correction = GroundTruthCorrection(correction_kind='side', map_game_id=game.id, target_type='rounds',
                target_id=round_id, replacement_json={'side': 'defense'}, reason='legacy review', reviewer='analyst',
                stale_stage_keys=['canonical_game_state', 'tactical_claims', 'dossier'])
            session.add(correction)
            session.flush()
            correction_id, game_id = correction.id, game.id
            session.execute(delete(SourcePublication))
        self.assertFalse(ReviewService(self.store, self.artifacts).readiness(game_id).ready)
        before = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertTrue(before['partial'])
        self.assertEqual(len(before['round_explorer']['rounds']), 0)
        retried = self.service.submit_batch(sources=[str(self.source)], target_team='Fnatic', meta_window_id=self.window)
        self.service.run_batch(retried['id'])
        result = self.service.batch(retried['id'])
        self.assertEqual(result['status'], 'partial', result)
        self.assertIn('this recording has saved corrections', result['sources'][0]['error'])
        with self.store.session() as session:
            self.assertEqual(list(session.scalars(select(GroundTruthCorrection.id))), [correction_id])
        self.assertFalse(ReviewService(self.store, self.artifacts).readiness(game_id).ready)
        after = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertTrue(after['partial'])
        self.assertEqual(len(after['round_explorer']['rounds']), 0)

    def test_forked_child_does_not_keep_dead_parents_source_lock(self):
        # A fork can sit before exec; a dead owner's lock must not survive in that child.
        code = r'''import os,sys,time
from pathlib import Path
from wayfinder.store import WayfinderStore
root=Path(sys.argv[1]); store=WayfinderStore(root/'db.sqlite3')
with store.process_lock('source','fork-test'):
    pid=os.fork()
    if pid == 0:
        (root/'fork-child').write_text(str(os.getpid()))
        deadline=time.monotonic()+20
        while not (root/'fork-release').exists() and time.monotonic()<deadline: time.sleep(.02)
        os._exit(0)
    while not (root/'fork-child').exists(): time.sleep(.02)
    os._exit(0)
'''
        parent = subprocess.Popen([sys.executable, '-B', '-c', code, str(self.root)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.assertEqual(parent.wait(timeout=15), 0)
            self.assertTrue((self.root / 'fork-child').exists())
            with self.store.process_lock('source', 'fork-test', blocking=False):
                pass
        finally:
            (self.root / 'fork-release').write_text('release')
            if parent.poll() is None:
                parent.kill()
                parent.wait()

    def test_recovery_does_not_reset_other_source_sharing_job_key(self):
        first, _ = self.store.get_or_create_source(kind='local_file', locator='old', content_sha256='a' * 64)
        second, _ = self.store.get_or_create_source(kind='local_file', locator='new', content_sha256='b' * 64)
        stages = []
        for source in (first, second):
            row, _ = self.store.get_or_create_stage_run(job_key='same-locator-job', stage_key='broadcast_index',
                idempotency_key=f'source-{source.id}', input_json={'source_key': source.content_sha256})
            row, acquired = self.store.claim_stage_run(row.id, expected_updated_at_ms=row.updated_at_ms)
            self.assertTrue(acquired)
            stages.append(row.id)
        self.service._recover_source_analysis(first.id, first.content_sha256)
        self.assertEqual(self.store.stage_run(stages[0]).status, 'pending')
        self.assertEqual(self.store.stage_run(stages[1]).status, 'running')


if __name__ == '__main__':
    unittest.main()
