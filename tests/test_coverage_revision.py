import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from sqlalchemy import select

from backend.workflow import LocalWorkflowService
from tests.test_end_to_end import _reviewed_manifest, _video
from wayfinder.artifacts import ArtifactStore
from wayfinder.artifacts import ArtifactReference
from wayfinder.domain import GroundTruthCorrection, MapGame, Round, Segment, Series, Source, StageRun, StateInterval
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


class CoverageRevisionTests(unittest.TestCase):
    def test_corrupt_baseline_cannot_be_published_as_empty_corrected_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'clip.mp4'
            _video(source)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            Path(f'{source}.wayfinder.json').write_text(json.dumps(_reviewed_manifest(digest)))
            store = WayfinderStore(root / 'db.sqlite3')
            service = LocalWorkflowService(store, ArtifactStore(root / 'artifacts'))
            try:
                batch = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=service.meta_windows()[0]['id'])
                service.run_batch(batch['id'])
                snapshot = service.batch(batch['id'])
                self.assertEqual(snapshot['status'], 'completed')
                game_id = snapshot['map_games'][0]['id']
                with store.session() as session:
                    round_id = session.scalar(select(Round.id).where(Round.map_game_id == game_id, Round.number == 1))
                    stage = session.scalar(select(StageRun).where(StageRun.map_game_id == game_id, StageRun.stage_key == 'tactical_claims'))
                    artifact_id = stage.output_artifact_id
                artifact = store.artifact(artifact_id)
                path = service.artifacts.resolve(ArtifactReference(artifact.sha256, artifact.relative_path, artifact.size_bytes, artifact.media_type))
                baseline = json.loads(path.read_bytes())
                path.write_bytes(b'[]' + b' ' * (artifact.size_bytes - 2))
                with self.assertRaisesRegex(ValueError, 'baseline'):
                    service.apply_correction(correction_kind='side', map_game_id=game_id, target_id=round_id,
                        replacement={'side': 'defense'}, reason='Reviewed side', author='analyst')
                incomplete = service.artifacts.put_bytes(json.dumps([row for row in baseline if row['round_number'] != 1]).encode(), 'application/json')
                registered = store.register_artifact(incomplete)
                with store.session() as session:
                    session.get(StageRun, stage.id).output_artifact_id = registered.id
                with self.assertRaisesRegex(ValueError, 'baseline'):
                    service.apply_correction(correction_kind='side', map_game_id=game_id, target_id=round_id,
                        replacement={'side': 'defense'}, reason='Reviewed side', author='analyst')
                with store.session() as session:
                    session.get(StageRun, stage.id).output_artifact_id = artifact_id
                path.unlink()
                with self.assertRaisesRegex(ValueError, 'baseline'):
                    service.apply_correction(correction_kind='side', map_game_id=game_id, target_id=round_id,
                        replacement={'side': 'defense'}, reason='Reviewed side', author='analyst')
                invalid = service.artifacts.put_bytes(b'[{"round_number":999}]', 'application/json')
                registered = store.register_artifact(invalid)
                with store.session() as session:
                    session.get(StageRun, stage.id).output_artifact_id = registered.id
                with self.assertRaisesRegex(ValueError, 'baseline'):
                    service.apply_correction(correction_kind='side', map_game_id=game_id, target_id=round_id,
                        replacement={'side': 'defense'}, reason='Reviewed side', author='analyst')
                self.assertFalse(ReviewService(store).readiness(game_id).ready)
                self.assertEqual(service.dossier(target_team='Fnatic', meta_window_id=batch['meta_window_id'])['round_explorer']['rounds'], [])
            finally:
                store.close()

    def test_interval_and_observation_each_invalidate_fresh_coverage(self):
        for kind in ('interval', 'round_observations'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / 'clip.mp4'
                _video(source)
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                manifest = _reviewed_manifest(digest)
                manifest['tactical_coverage'] = [dict(
                    series_key='vct-emea-2025-stage2-fnatic-giantx', ordinal=1, round_number=1,
                    kind='utility', team_role='target_team', start_ms=2500, end_ms=2600,
                    observation_ids=[], review_references=['review:zero'], reviewed=True, status='complete')]
                Path(f'{source}.wayfinder.json').write_text(json.dumps(manifest))
                store = WayfinderStore(root / 'db.sqlite3')
                service = LocalWorkflowService(store, ArtifactStore(root / 'artifacts'))
                try:
                    batch = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=service.meta_windows()[0]['id'])
                    service.run_batch(batch['id'])
                    snapshot = service.batch(batch['id'])
                    self.assertEqual(snapshot['status'], 'completed', snapshot)
                    analysis = snapshot['sources'][0]['result']['analysis']
                    self.assertEqual(analysis['tactical_coverage_revision']['status'], 'current')
                    self.assertEqual(len(analysis['effective_tactical_coverage']), 1)
                    game_id = snapshot['map_games'][0]['id']
                    with store.session() as session:
                        round_ = session.scalar(select(Round).where(Round.map_game_id == game_id, Round.number == 1))
                        round_id = round_.id
                        interval = session.scalar(select(StateInterval).where(StateInterval.round_id == round_id,
                            StateInterval.start_ms <= 2500, StateInterval.end_ms > 2501))
                        interval_id, start = interval.id, interval.start_ms
                    if kind == 'interval':
                        target_id, replacement = interval_id, {'start_ms': start + 1}
                    else:
                        obs = next(row for row in analysis['observations'] if row.get('local_id') == 'pressure-r1')
                        target_id = round_id
                        replacement = {'observations': [dict(id='revised', timestamp_ms=2500, kind='pressure',
                            value='reviewed', team_role='target_team', evidence_ids=obs['evidence_ids'],
                            attributes={'source_sha256': digest})]}
                    correction = service.apply_correction(correction_kind=kind, map_game_id=game_id,
                        target_id=target_id, replacement=replacement, reason='Reviewed correction', author='analyst')
                    after = service.batch(batch['id'])['sources'][0]['result']['analysis']
                    self.assertEqual(after['tactical_coverage_revision']['status'], 'stale')
                    self.assertEqual(after['tactical_coverage_revision']['current_revision'], correction['id'])
                    self.assertEqual(after['effective_tactical_coverage'], [])
                    self.assertTrue(after['source_baseline_withheld'])
                    self.assertEqual(after['observations'], [])
                    self.assertEqual(after['rounds'], [])
                    if kind == 'interval':
                        with store.session() as session:
                            second_round = session.scalar(select(Round).where(Round.map_game_id == game_id, Round.number == 2))
                            second_interval = session.scalar(select(StateInterval).where(
                                StateInterval.round_id == second_round.id,
                                StateInterval.end_ms - StateInterval.start_ms > 1).order_by(StateInterval.start_ms))
                            second_interval_id, second_start = second_interval.id, second_interval.start_ms
                        with mock.patch('backend.workflow.recompute_correction', side_effect=RuntimeError('simulated failure')):
                            with self.assertRaisesRegex(RuntimeError, 'simulated failure'):
                                service.apply_correction(correction_kind='interval', map_game_id=game_id,
                                    target_id=second_interval_id, replacement={'start_ms': second_start + 1},
                                    reason='Boundary review', author='analyst')
                        self.assertIn('deep_observations', ReviewService(store).readiness(game_id).stale_stage_keys)
                        service.apply_correction(correction_kind='side', map_game_id=game_id, target_id=round_id,
                            replacement={'side': 'defense'}, reason='Side review', author='analyst')
                        self.assertNotIn('deep_observations', ReviewService(store).readiness(game_id).stale_stage_keys)
                    if kind == 'round_observations':
                        with store.session() as session:
                            baseline = session.scalar(select(StageRun).where(StageRun.map_game_id == game_id,
                                StageRun.stage_key == 'vision_observations').order_by(StageRun.id))
                            session.get(GroundTruthCorrection, correction['id']).created_at_ms = baseline.created_at_ms
                        original_readiness = ReviewService.readiness_many
                        injected = []
                        def correction_during_read(review, ids):
                            if not injected:
                                injected.append(ReviewService(store).apply_correction(
                                    correction_kind='side', map_game_id=game_id, target_id=round_id,
                                    replacement={'side': 'defense'}, reason='Concurrent review', author='analyst'))
                            return original_readiness(review, ids)
                        with mock.patch.object(ReviewService, 'readiness_many', correction_during_read):
                            raced = service._report.dossier(target_team='Fnatic', meta_window_id=batch['meta_window_id'])
                        self.assertTrue(injected)
                        self.assertTrue(raced['partial'])
                        self.assertEqual(raced['round_explorer']['rounds'], [])
                        original_persist = service.persist_vision_result
                        def changed_extraction(map_game_id, result):
                            return original_persist(map_game_id, replace(result, coverage=result.coverage[:-1],
                                provenance={**result.provenance, 'temporal_rule_versions': {'killfeed': 'other'}}))
                        changed = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=batch['meta_window_id'])
                        with mock.patch.object(service, 'persist_vision_result', side_effect=changed_extraction):
                            service.run_batch(changed['id'])
                        changed = service.batch(changed['id'])
                        self.assertEqual(changed['status'], 'partial')
                        self.assertIn('this recording has saved corrections', changed['sources'][0]['error'])
                        failed = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=batch['meta_window_id'])
                        def fail_after_new_correction(**kwargs):
                            ReviewService(store).apply_correction(correction_kind='side', map_game_id=game_id,
                                target_id=round_id, replacement={'side': 'defense'}, reason='Concurrent review', author='analyst')
                            raise RuntimeError('simulated recompute failure')
                        with mock.patch('backend.workflow.recompute_correction', side_effect=fail_after_new_correction):
                            service.run_batch(failed['id'])
                        self.assertEqual(service.batch(failed['id'])['status'], 'failed')
                        unavailable = service._report.dossier(target_team='Fnatic', meta_window_id=batch['meta_window_id'])
                        self.assertTrue(unavailable['partial'])
                        self.assertEqual(unavailable['round_explorer']['rounds'], [])
                        self.assertNotIn('pressure-r1', json.dumps(unavailable))
                        self.assertFalse(ReviewService(store).readiness(game_id).ready)
                        rerun = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=batch['meta_window_id'])
                        service.run_batch(rerun['id'])
                        rerun = service.batch(rerun['id'])
                        self.assertEqual(rerun['status'], 'completed', rerun)
                        self.assertEqual(rerun['sources'][0]['result']['analysis']['tactical_coverage_revision']['status'], 'stale')
                        self.assertEqual(rerun['sources'][0]['result']['analysis']['effective_tactical_coverage'], [])
                        dossier = service.dossier(target_team='Fnatic', meta_window_id=batch['meta_window_id'])
                        self.assertIn('revised', json.dumps(dossier))
                        reopened = WayfinderStore(root / 'db.sqlite3')
                        try:
                            reader = LocalWorkflowService(reopened, service.artifacts)
                            self.assertIn('revised', json.dumps(reader.dossier(target_team='Fnatic', meta_window_id=batch['meta_window_id'])))
                            self.assertEqual(reader.batch(rerun['id'])['sources'][0]['result']['analysis']['tactical_coverage_revision']['status'], 'stale')
                        finally:
                            reopened.close()
                        duplicate = service.apply_correction(correction_kind=kind, map_game_id=game_id,
                            target_id=target_id, replacement=replacement, reason='Reviewed correction', author='analyst')
                        self.assertEqual(duplicate['id'], correction['id'])
                        self.assertIn('revised', json.dumps(service.dossier(target_team='Fnatic', meta_window_id=batch['meta_window_id'])))
                        service.runner.run_stage(job_key=f'map-game:{game_id}', stage_key='tactical_claims',
                            idempotency_key='late-raw-stage', map_game_id=game_id, input_json={},
                            operation=lambda: service.artifacts.put_bytes(b'[]', 'application/json'))
                        self.assertIn('tactical_claims', ReviewService(store).readiness(game_id).stale_stage_keys)
                        with store.session() as session:
                            for stage in session.scalars(select(StageRun).where(
                                    StageRun.map_game_id == game_id, StageRun.stage_key == 'vision_observations')):
                                if (stage.input_json or {}).get('correction_id'):
                                    stage.stale = True
                        self.assertIn('vision_observations', ReviewService(store).readiness(game_id).stale_stage_keys)
                        repaired = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=batch['meta_window_id'])
                        service.run_batch(repaired['id'])
                        self.assertEqual(service.batch(repaired['id'])['status'], 'completed')
                        self.assertEqual(ReviewService(store).readiness(game_id).stale_stage_keys, ())
                        self.assertIn('revised', json.dumps(service.dossier(target_team='Fnatic', meta_window_id=batch['meta_window_id'])))
                finally:
                    store.close()

    def test_correction_on_another_map_of_same_source_does_not_affect_other_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = WayfinderStore(root / 'db.sqlite3')
            service = LocalWorkflowService(store, ArtifactStore(root / 'artifacts'))
            try:
                with store.session() as session:
                    sources = [Source(kind='local_file', locator=f'{i}.mp4', content_sha256=str(i) * 64) for i in (1, 2)]
                    for source in sources:
                        segment = Segment(source=source, start_ms=0, end_ms=10000)
                        series = Series(segment=segment, target_team='Fnatic', opponent='Other')
                        for ordinal in (1, 2):
                            game = MapGame(series=series, ordinal=ordinal, official_map='Ascent')
                            session.add(Round(map_game=game, number=1, setup_start_ms=0, live_start_ms=1000, resolution_ms=9000))
                    session.flush()
                    source_ids = [source.id for source in sources]
                    second_game = sources[0].segments[0].series[0].map_games[1]
                    game_id, round_id = second_game.id, second_game.rounds[0].id
                stages = []
                for index, source_id in enumerate(source_ids):
                    result = {'source_id': source_id, 'analysis': {'source_manifest_tactical_coverage': [{'observation_ids': []}],
                        'tactical_coverage_basis': {'source_id': source_id, 'correction_revision': 0}}}
                    stage = service.runner.run_stage(job_key=f'fixture:{index}', stage_key='source:0',
                        idempotency_key=f'fixture:{index}', input_json={'source': f'{index}.mp4'},
                        operation=lambda value=result: service.artifacts.put_bytes(json.dumps(value).encode(), 'application/json'))
                    stages.append(stage.run)
                def status(index):
                    return service._source_payload('fixture', stages[index])['result']['analysis']['tactical_coverage_revision']['status']
                self.assertEqual([status(0), status(1)], ['current', 'current'])
                ReviewService(store).apply_correction(correction_kind='side', map_game_id=game_id, target_id=round_id,
                    replacement={'side': 'defense'}, reason='Reviewed side', author='analyst')
                self.assertEqual([status(0), status(1)], ['stale', 'current'])
            finally:
                store.close()


if __name__ == '__main__':
    unittest.main()
