import hashlib
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

from sqlalchemy import select

from backend.workflow import LocalWorkflowService
from backend.recompute import _apply_vision_corrections
from tests.test_end_to_end import _reviewed_manifest, _video
from wayfinder.analysis import AnalysisObservation, RoundContext, build_dossier, derive_round_tactics
from wayfinder.analysis.dossier import _combat_summary
from wayfinder.artifacts import ArtifactReference, ArtifactStore
from wayfinder.domain import GroundTruthCorrection, MapGame, Round, Segment, Series, Source, StageRun, StateInterval
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore
from wayfinder.corrections import effective_replacement


class RecoveredCorrectionRegressionTests(unittest.TestCase):
    def test_kind_only_spike_death_to_utility_does_not_count_as_spike_death(self):
        context = RoundContext('window', '1', 1, 9000, 'Ascent', 'Fnatic', 'GIANTX', 'attack')
        original = AnalysisObservation('obs', context, 2500, 'spike_detonation_death', 'player', ('evidence',),
            attributes={'stored_observation_id': 7, 'cause': 'spike_detonation', 'ordinary_kill': False,
                        'vision_value': {'cause': 'spike_detonation', 'ordinary_kill': False}})
        correction = SimpleNamespace(id=1, target_type='observations', target_id=7, map_game_id=1,
            correction_kind='observation', review_item_key=None, supersedes_id=None,
            replacement_json={'decision': 'edit', 'kind': 'ability_use'})
        edited = _apply_vision_corrections((original,), [correction])[0]
        self.assertEqual(edited.kind, 'utility')
        summary = _combat_summary([derive_round_tactics(context, [edited], live_start_ms=1000, end_ms=9000)])
        self.assertEqual(summary['spike_detonation_death_count'], 0)

    def test_unowned_replay_correction_filters_overlapping_observation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root / 'clip.mp4'; _video(source)
            Path(f'{source}.wayfinder.json').write_text(json.dumps(_reviewed_manifest(hashlib.sha256(source.read_bytes()).hexdigest())))
            store = WayfinderStore(root / 'db.sqlite3'); service = LocalWorkflowService(store, ArtifactStore(root / 'artifacts'))
            try:
                window = service.meta_windows()[0]['id']
                batch = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=window)
                service.run_batch(batch['id']); snapshot = service.batch(batch['id'])
                self.assertEqual(snapshot['status'], 'completed'); game = snapshot['map_games'][0]['id']
                self.assertIn('pressure-r1', json.dumps(service.dossier(target_team='Fnatic', meta_window_id=window)))
                with store.session() as session:
                    model = session.get(MapGame, game)
                    interval = StateInterval(segment_id=model.series.segment_id, round_id=None, start_ms=2400, end_ms=2600,
                                             broadcast_state='live_observer_feed', game_state='unknown')
                    session.add(interval); session.flush(); interval_id = interval.id
                service.apply_correction(correction_kind='live_replay', map_game_id=game, target_id=interval_id,
                    replacement={'broadcast_state': 'replay'}, reason='Reviewed replay', author='analyst')
                dossier = service.dossier(target_team='Fnatic', meta_window_id=window)
                self.assertNotIn('pressure-r1', json.dumps(dossier))
                self.assertIn('pressure-r2', json.dumps(dossier))
            finally:
                store.close()

    def test_corrupt_supersession_history_hides_batch_identity_after_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root / 'clip.mp4'; _video(source)
            Path(f'{source}.wayfinder.json').write_text(json.dumps(_reviewed_manifest(hashlib.sha256(source.read_bytes()).hexdigest())))
            store = WayfinderStore(root / 'db.sqlite3'); artifacts = ArtifactStore(root / 'artifacts'); service = LocalWorkflowService(store, artifacts)
            try:
                window = service.meta_windows()[0]['id']
                batch = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=window)
                service.run_batch(batch['id']); snapshot = service.batch(batch['id'])
                self.assertEqual(snapshot['status'], 'completed'); game = snapshot['map_games'][0]['id']
                with store.session() as session:
                    parent = GroundTruthCorrection(map_game_id=game, target_type='map_games', target_id=game,
                        correction_kind='identity', replacement_json={'opponent': 'Other'}, reason='fixture', reviewer='analyst')
                    session.add(parent); session.flush()
                    session.add(GroundTruthCorrection(map_game_id=game, target_type='map_games', target_id=game + 999,
                        correction_kind='identity', supersedes_id=parent.id, replacement_json={'opponent': 'Wrong'},
                        reason='corrupt fixture', reviewer='analyst'))
                store.close(); store = WayfinderStore(root / 'db.sqlite3'); service = LocalWorkflowService(store, artifacts)
                result = service.batch(batch['id'])['map_games'][0]
                self.assertEqual(result['identity_status'], 'unavailable')
                self.assertFalse(result['ready'])
                self.assertEqual(result['official_map'], 'Unknown')
                self.assertEqual(result['target_team'], 'Unknown')
            finally:
                store.close()

    def test_failed_observation_recompute_recovers_at_newer_side_revision_and_reruns(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root / 'clip.mp4'; _video(source)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            Path(f'{source}.wayfinder.json').write_text(json.dumps(_reviewed_manifest(digest)))
            store = WayfinderStore(root / 'db.sqlite3'); artifacts = ArtifactStore(root / 'artifacts'); service = LocalWorkflowService(store, artifacts)
            try:
                window = service.meta_windows()[0]['id']
                def run():
                    batch = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=window)
                    service.run_batch(batch['id']); return service.batch(batch['id'])
                first = run(); self.assertEqual(first['status'], 'completed'); game = first['map_games'][0]['id']
                observation = next(row for row in first['sources'][0]['result']['analysis']['observations'] if row['local_id'] == 'pressure-r1')
                with store.session() as session:
                    round_id = session.scalar(select(Round.id).where(Round.map_game_id == game, Round.number == 1))
                replacement = {'observations': [{'id': 'analyst-new', 'timestamp_ms': 2500, 'kind': 'pressure',
                    'value': 'reviewed-update', 'team_role': 'target_team', 'evidence_ids': observation['evidence_ids'],
                    'attributes': {'source_sha256': digest}}]}
                with patch('backend.workflow.recompute_correction', side_effect=RuntimeError('interrupted recompute')):
                    with self.assertRaisesRegex(RuntimeError, 'interrupted recompute'):
                        service.apply_correction(correction_kind='round_observations', map_game_id=game, target_id=round_id,
                            replacement=replacement, reason='Reviewed event', author='analyst')
                later = service.apply_correction(correction_kind='side', map_game_id=game, target_id=round_id,
                    replacement={'side': 'defense'}, reason='Reviewed side', author='analyst')
                self.assertTrue(ReviewService(store, artifacts).readiness(game).ready)
                rerun = run(); self.assertEqual(rerun['status'], 'completed', rerun['sources'][0]['error'])
                store.close(); store = WayfinderStore(root / 'db.sqlite3'); service = LocalWorkflowService(store, artifacts)
                dossier = service.dossier(target_team='Fnatic', meta_window_id=window)
                reviewed = [obs for row in dossier['round_explorer']['rounds'] for obs in row['observations'] if obs.get('local_id') == 'analyst-new']
                self.assertEqual(len(reviewed), 1)
                self.assertEqual(reviewed[0]['value'], 'reviewed-update')
                self.assertEqual(reviewed[0]['evidence_ids'], observation['evidence_ids'])
                self.assertEqual(len(ReviewService(store).corrections(game)), 2)
            finally:
                store.close()

    def test_correction_during_initial_analysis_waits_for_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root / 'clip.mp4'; _video(source)
            Path(f'{source}.wayfinder.json').write_text(json.dumps(_reviewed_manifest(hashlib.sha256(source.read_bytes()).hexdigest())))
            store = WayfinderStore(root / 'db.sqlite3'); service = LocalWorkflowService(store, ArtifactStore(root / 'artifacts'))
            try:
                window = service.meta_windows()[0]['id']
                batch = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=window)
                original = service._extract_candidate_vision; injected = []
                def inject(**kwargs):
                    result = original(**kwargs)
                    game = kwargs['game_id']
                    with store.session() as session:
                        round_id = session.scalar(select(Round.id).where(Round.map_game_id == game, Round.number == 1))
                    with self.assertRaisesRegex(ValueError, 'source publication is incomplete'):
                        ReviewService(store).apply_correction(correction_kind='side', map_game_id=game,
                            target_id=round_id, replacement={'side': 'defense'}, reason='Concurrent review', author='analyst')
                    injected.append((game, round_id))
                    return result
                with patch.object(service, '_extract_candidate_vision', side_effect=inject):
                    service.run_batch(batch['id'])
                snapshot = service.batch(batch['id']); self.assertTrue(injected)
                self.assertEqual(snapshot['status'], 'completed', snapshot)
                game = snapshot['map_games'][0]['id']; self.assertTrue(ReviewService(store).readiness(game).ready)
                service.apply_correction(correction_kind='side', map_game_id=game, target_id=injected[0][1],
                    replacement={'side': 'defense'}, reason='Reviewed after publication', author='analyst')
                dossier = service.dossier(target_team='Fnatic', meta_window_id=window)
                self.assertEqual(len(dossier['round_explorer']['rounds']), 2)
                self.assertEqual(dossier['effective_ground_truth'][str(game)]['rounds'][0]['side'], 'defense')
            finally:
                store.close()

    def test_map_revision_appears_in_summary_and_dossier_after_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root / 'clip.mp4'; _video(source)
            Path(f'{source}.wayfinder.json').write_text(json.dumps(_reviewed_manifest(hashlib.sha256(source.read_bytes()).hexdigest())))
            store = WayfinderStore(root / 'db.sqlite3'); artifacts = ArtifactStore(root / 'artifacts'); service = LocalWorkflowService(store, artifacts)
            try:
                window = service.meta_windows()[0]['id']
                batch = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=window)
                service.run_batch(batch['id']); snapshot = service.batch(batch['id'])
                self.assertEqual(snapshot['status'], 'completed'); game = snapshot['map_games'][0]['id']
                service.apply_correction(correction_kind='map_revision', map_game_id=game, target_id=game,
                    replacement={'official_map': 'Bind'}, reason='Reviewed map', author='analyst')
                store.close(); store = WayfinderStore(root / 'db.sqlite3'); service = LocalWorkflowService(store, artifacts)
                self.assertEqual(service.batch(batch['id'])['map_games'][0]['official_map'], 'Bind')
                dossier = service.dossier(target_team='Fnatic', meta_window_id=window)
                self.assertIn('Bind', {row['official_map'] for row in dossier['map_playbooks']})
                self.assertTrue(dossier['round_explorer']['rounds'])
                self.assertEqual({row['official_map'] for row in dossier['round_explorer']['rounds']}, {'Bind'})
            finally:
                store.close()

    def test_target_team_case_only_is_safe_but_changed_scope_is_rejected_before_save(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root / 'clip.mp4'; _video(source)
            Path(f'{source}.wayfinder.json').write_text(json.dumps(_reviewed_manifest(hashlib.sha256(source.read_bytes()).hexdigest())))
            store = WayfinderStore(root / 'db.sqlite3'); artifacts = ArtifactStore(root / 'artifacts'); service = LocalWorkflowService(store, artifacts)
            try:
                window = service.meta_windows()[0]['id']
                batch = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=window)
                service.run_batch(batch['id']); snapshot = service.batch(batch['id'])
                self.assertEqual(snapshot['status'], 'completed'); game = snapshot['map_games'][0]['id']
                service.apply_correction(correction_kind='identity', map_game_id=game, target_id=game,
                    replacement={'target_team': 'FNATIC'}, reason='Reviewed spelling', author='analyst')
                self.assertEqual(len(service.dossier(target_team='Fnatic', meta_window_id=window)['round_explorer']['rounds']), 2)
                before = len(ReviewService(store).corrections(game))
                with self.assertRaises(ValueError):
                    service.apply_correction(correction_kind='identity', map_game_id=game, target_id=game,
                        replacement={'target_team': 'NRG'}, reason='Change team', author='analyst')
                self.assertEqual(len(ReviewService(store).corrections(game)), before)
                store.close(); store = WayfinderStore(root / 'db.sqlite3'); service = LocalWorkflowService(store, artifacts)
                self.assertEqual(len(service.dossier(target_team='Fnatic', meta_window_id=window)['round_explorer']['rounds']), 2)
            finally:
                store.close()

    def test_concurrent_round_number_edits_cannot_create_duplicate_effective_rounds(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WayfinderStore(Path(directory) / 'db.sqlite3')
            try:
                with store.session() as session:
                    source = Source(kind='local_file', locator='synthetic.mp4', content_sha256='a' * 64)
                    segment = Segment(source=source, start_ms=0, end_ms=20000)
                    series = Series(segment=segment, target_team='Fnatic', opponent='GIANTX')
                    game = MapGame(series=series, ordinal=1, official_map='Ascent')
                    rounds = [Round(map_game=game, number=i, setup_start_ms=(i - 1) * 10000,
                                    live_start_ms=(i - 1) * 10000 + 1000, resolution_ms=i * 10000 - 1000) for i in (1, 2)]
                    session.add_all(rounds); session.flush(); game_id = game.id; round_ids = [row.id for row in rounds]
                barrier = Barrier(2); original = store.apply_correction
                def synchronized(*args, **kwargs):
                    barrier.wait(timeout=10)
                    return original(*args, **kwargs)
                def correct(round_id):
                    try:
                        result = ReviewService(store).apply_correction(correction_kind='round', map_game_id=game_id,
                            target_id=round_id, replacement={'number': 3}, reason='Concurrent review', author='analyst')
                        return ('saved', result.id)
                    except ValueError as error:
                        return ('rejected', str(error))
                with patch.object(store, 'apply_correction', side_effect=synchronized):
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        results = list(pool.map(correct, round_ids))
                self.assertEqual(sorted(result[0] for result in results), ['rejected', 'saved'])
                self.assertEqual(len(ReviewService(store).corrections(game_id)), 1)
            finally:
                store.close()

    def test_concurrent_interval_edits_cannot_create_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WayfinderStore(Path(directory) / 'db.sqlite3')
            try:
                with store.session() as session:
                    source = Source(kind='local_file', locator='synthetic.mp4', content_sha256='b' * 64)
                    segment = Segment(source=source, start_ms=0, end_ms=10000)
                    series = Series(segment=segment, target_team='Fnatic', opponent='GIANTX')
                    game = MapGame(series=series, ordinal=1, official_map='Ascent')
                    round_ = Round(map_game=game, number=1, setup_start_ms=0, live_start_ms=1000, resolution_ms=8500,
                                   metadata_json={'end_ms': 9000})
                    intervals = [StateInterval(segment=segment, round=round_, start_ms=start, end_ms=end,
                                               broadcast_state='live_observer_feed', game_state='official_round')
                                 for start, end in ((1000, 4000), (5000, 8000))]
                    session.add_all(intervals); session.flush(); game_id = game.id; ids = [row.id for row in intervals]
                barrier = Barrier(2); original = store.apply_correction
                def synchronized(*args, **kwargs):
                    barrier.wait(timeout=10)
                    return original(*args, **kwargs)
                def correct(item):
                    target_id, replacement = item
                    try:
                        result = ReviewService(store).apply_correction(correction_kind='interval', map_game_id=game_id,
                            target_id=target_id, replacement=replacement, reason='Concurrent review', author='analyst')
                        return ('saved', result.id)
                    except ValueError as error:
                        return ('rejected', str(error))
                with patch.object(store, 'apply_correction', side_effect=synchronized):
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        results = list(pool.map(correct, ((ids[0], {'end_ms': 4600}), (ids[1], {'start_ms': 4400}))))
                self.assertEqual(sorted(result[0] for result in results), ['rejected', 'saved'])
                self.assertEqual(len(ReviewService(store).corrections(game_id)), 1)
            finally:
                store.close()

    def test_old_interval_request_remains_idempotent_after_supersession_and_other_edit(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WayfinderStore(Path(directory) / 'db.sqlite3')
            try:
                with store.session() as session:
                    source = Source(kind='local_file', locator='synthetic.mp4', content_sha256='c' * 64)
                    segment = Segment(source=source, start_ms=0, end_ms=10000)
                    series = Series(segment=segment, target_team='Fnatic', opponent='GIANTX')
                    game = MapGame(series=series, ordinal=1, official_map='Ascent')
                    round_ = Round(map_game=game, number=1, setup_start_ms=0, live_start_ms=1000,
                                   resolution_ms=8500, metadata_json={'end_ms': 9000})
                    intervals = [StateInterval(segment=segment, round=round_, start_ms=start, end_ms=end,
                                               broadcast_state='live_observer_feed', game_state='official_round')
                                 for start, end in ((1000, 4000), (5000, 8000))]
                    session.add_all(intervals); session.flush(); game_id = game.id; ids = [row.id for row in intervals]
                review = ReviewService(store)
                request = dict(correction_kind='interval', map_game_id=game_id, target_id=ids[0],
                               replacement={'end_ms': 4600}, reason='Initial review', author='analyst')
                first = review.apply_correction(**request)
                leaf = review.apply_correction(correction_kind='interval', map_game_id=game_id, target_id=ids[0],
                    replacement={'end_ms': 4300}, reason='Revised review', author='analyst', supersedes_id=first.id)
                review.apply_correction(correction_kind='interval', map_game_id=game_id, target_id=ids[1],
                    replacement={'start_ms': 4400}, reason='Other interval', author='analyst')
                retried = review.apply_correction(**request)
                self.assertEqual(retried.id, first.id)
                corrections = store.corrections_for_map_game(game_id)
                self.assertEqual(len(corrections), 3)
                self.assertEqual(effective_replacement(corrections, target_type='state_intervals', target_id=ids[0])['end_ms'], 4300)
                self.assertEqual(leaf.supersedes_id, first.id)
            finally:
                store.close()

    def test_kind_only_vision_edit_changes_effective_kind(self):
        context = RoundContext('window', '1', 1, 9000, 'Ascent', 'Fnatic', 'GIANTX', 'attack')
        original = AnalysisObservation('obs', context, 2500, 'combat', 'Old->Victim', ('evidence',),
                                       attributes={'stored_observation_id': 7})
        correction = SimpleNamespace(id=1, target_type='observations', target_id=7, map_game_id=1,
            correction_kind='observation', review_item_key=None, supersedes_id=None,
            replacement_json={'decision': 'edit', 'kind': 'ability_use'})
        edited = _apply_vision_corrections((original,), [correction])[0]
        self.assertEqual(edited.kind, 'utility')
        self.assertTrue(edited.reviewed)

    def test_combat_value_edit_cannot_retain_old_player_statistics(self):
        context = RoundContext('window', '1', 1, 9000, 'Ascent', 'Fnatic', 'GIANTX', 'attack')
        original = AnalysisObservation('obs', context, 2500, 'combat', 'OldKiller->OldVictim', ('evidence',),
            player='OldKiller', attributes={'stored_observation_id': 7, 'vision_kind': 'kill',
                'killer': 'OldKiller', 'victim': 'OldVictim', 'killer_role': 'target_team',
                'victim_role': 'opponent', 'ordinary_kill': True,
                'vision_value': {'killer': 'OldKiller', 'victim': 'OldVictim', 'ordinary_kill': True}})
        correction = SimpleNamespace(id=1, target_type='observations', target_id=7, map_game_id=1,
            correction_kind='observation', review_item_key=None, supersedes_id=None,
            replacement_json={'decision': 'edit', 'value_json': {'value': {
                'killer': 'NewKiller', 'victim': 'NewVictim', 'killer_role': 'target_team',
                'victim_role': 'opponent', 'ordinary_kill': True}}})
        edited = _apply_vision_corrections((original,), [correction])[0]
        self.assertNotEqual(edited.player, 'OldKiller')
        summary = _combat_summary([derive_round_tactics(context, [edited], live_start_ms=1000, end_ms=9000)])
        players = {row['player'] for row in summary['players']}
        self.assertFalse({'OldKiller', 'OldVictim'} & players)
        self.assertEqual(players, {'NewKiller', 'NewVictim'})
        self.assertEqual(original.player, 'OldKiller')

    def test_corrected_local_ids_are_scoped_per_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = WayfinderStore(root / 'db.sqlite3')
            artifacts = ArtifactStore(root / 'artifacts')
            service = LocalWorkflowService(store, artifacts)
            window = service.meta_windows()[0]['id']
            try:
                games, rounds, digests, evidence = [], [], [], []
                with store.session() as session:
                    for index in range(2):
                        digest = hashlib.sha256(f'source-{index}'.encode()).hexdigest()
                        source = Source(kind='local_file', locator=f'{index}.mp4', content_sha256=digest)
                        segment = Segment(source=source, start_ms=0, end_ms=10000)
                        series = Series(segment=segment, target_team='Fnatic', opponent='GIANTX')
                        game = MapGame(series=series, ordinal=1, official_map='Ascent', completed=True, metadata_json={'meta_window_id': window})
                        round_ = Round(map_game=game, number=1, setup_start_ms=0, live_start_ms=1000, resolution_ms=9000, metadata_json={'side': 'attack', 'end_ms': 9500})
                        session.add(StateInterval(segment=segment, round=round_, start_ms=1000, end_ms=9500, broadcast_state='live_observer_feed', game_state='official_round'))
                        session.flush()
                        games.append(game.id); rounds.append(round_.id); digests.append(digest)
                tactical = []
                for index, game in enumerate(games):
                    evidence_ref = artifacts.put_bytes(f'evidence-{index}'.encode(), 'video/mp4')
                    store.register_artifact(evidence_ref); evidence.append(evidence_ref.sha256)
                    # Synthetic provenance fixture; these bytes are not real video.
                    store._record_source_clip(evidence_ref, source_sha256=digests[index], start_ms=2500, end_ms=3500)
                    context = RoundContext(meta_window_id=window, map_game_id=str(game), round_number=1, observed_at_ms=9000, official_map='Ascent', target_team='Fnatic', opponent='GIANTX', side='attack')
                    observation = AnalysisObservation(id=f'baseline:{game}', context=context, timestamp_ms=2500, kind='pressure', value='A', evidence_ids=(evidence_ref.sha256,), reviewed=True)
                    tactical.append(derive_round_tactics(context, [observation], live_start_ms=1000, end_ms=9500))
                dossier = build_dossier(target_team='Fnatic', meta_window_id=window, rounds=tactical, claims=(), recommendations=(), official_maps=('Ascent',)).to_dict()
                for index, game in enumerate(games):
                    for key, value in {'canonical_game_state': {}, 'deep_observations': [], 'tactical_claims': [tactical[index].to_dict()], 'dossier': dossier}.items():
                        service.runner.run_stage(job_key=f'map-game:{game}', stage_key=key, idempotency_key=f'{game}:{key}', map_game_id=game, operation=lambda v=value: artifacts.put_bytes(json.dumps(v).encode(), 'application/json'))
                service.runner.run_stage(job_key='fixture', stage_key='dossier', idempotency_key='fixture:dossier', input_json={'target_team': 'Fnatic', 'meta_window_id': window, 'map_game_ids': games}, operation=lambda: artifacts.put_bytes(json.dumps(dossier).encode(), 'application/json'))
                for index, game in enumerate(games):
                    value = {'id': 'same-analyst-id', 'timestamp_ms': 3000, 'kind': 'pressure', 'value': 'B', 'team_role': 'target_team', 'evidence_ids': [evidence[index]], 'attributes': {'source_sha256': digests[index]}}
                    service.apply_correction(correction_kind='round_observations', map_game_id=game, target_id=rounds[index], replacement={'observations': [value]}, reason='Reviewed', author='analyst')
                store.close()
                store = WayfinderStore(root / 'db.sqlite3')
                service = LocalWorkflowService(store, artifacts)
                result = service.dossier(target_team='Fnatic', meta_window_id=window)
                self.assertEqual(len(result['round_explorer']['rounds']), 2)
                reviewed = [observation for row in result['round_explorer']['rounds'] for observation in row['observations']
                            if observation.get('local_id') == 'same-analyst-id']
                self.assertEqual(len(reviewed), 2)
                self.assertEqual(len({row['id'] for row in reviewed}), 2)
                self.assertTrue(all(ReviewService(store, artifacts).readiness(game).ready for game in games))
            finally:
                store.close()

    def test_companion_note_after_correction_does_not_duplicate_or_lose_rounds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root / 'clip.mp4'; _video(source)
            manifest = _reviewed_manifest(hashlib.sha256(source.read_bytes()).hexdigest())
            companion = Path(f'{source}.wayfinder.json'); companion.write_text(json.dumps(manifest))
            store = WayfinderStore(root / 'db.sqlite3'); service = LocalWorkflowService(store, ArtifactStore(root / 'artifacts'))
            try:
                window = service.meta_windows()[0]['id']
                def run():
                    batch = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=window)
                    service.run_batch(batch['id']); return service.batch(batch['id'])
                first = run(); self.assertEqual(first['status'], 'completed'); game = first['map_games'][0]['id']
                with store.session() as session:
                    round_id = session.scalar(select(Round.id).where(Round.map_game_id == game, Round.number == 1))
                correction = dict(correction_kind='side', map_game_id=game, target_id=round_id, replacement={'side': 'defense'}, reason='Reviewed', author='analyst')
                service.apply_correction(**correction)
                self.assertEqual(len(service.dossier(target_team='Fnatic', meta_window_id=window)['round_explorer']['rounds']), 2)
                manifest['unknowns'] = ['new note']; companion.write_text(json.dumps(manifest))
                result = run()
                self.assertIn(result['status'], ('completed', 'partial'))
                if result['status'] == 'partial':
                    self.assertTrue(result['sources'][0]['error'])
                service.apply_correction(**correction)
                with store.session() as session:
                    self.assertEqual(len(list(session.scalars(select(MapGame)))), 1)
                after = service.dossier(target_team='Fnatic', meta_window_id=window)
                self.assertEqual(len(after['round_explorer']['rounds']), 2)
                self.assertEqual(after['effective_ground_truth'][str(game)]['rounds'][0]['side'], 'defense')
            finally:
                store.close()

    def test_tampered_saved_dossier_is_not_returned(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root / 'clip.mp4'; _video(source)
            Path(f'{source}.wayfinder.json').write_text(json.dumps(_reviewed_manifest(hashlib.sha256(source.read_bytes()).hexdigest())))
            store = WayfinderStore(root / 'db.sqlite3'); artifacts = ArtifactStore(root / 'artifacts'); service = LocalWorkflowService(store, artifacts)
            try:
                window = service.meta_windows()[0]['id']
                batch = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=window)
                service.run_batch(batch['id']); self.assertEqual(service.batch(batch['id'])['status'], 'completed')
                self.assertIn('A Main->B Site', json.dumps(service.dossier(target_team='Fnatic', meta_window_id=window)))
                with store.session() as session:
                    stage = session.scalar(select(StageRun).where(StageRun.stage_key == 'dossier', StageRun.status == 'completed').order_by(StageRun.id.desc()))
                    artifact = store.artifact(stage.output_artifact_id)
                path = artifacts.resolve(ArtifactReference(artifact.sha256, artifact.relative_path, artifact.size_bytes, artifact.media_type))
                payload = path.read_bytes(); self.assertIn(b'A Main->B Site', payload)
                path.write_bytes(payload.replace(b'A Main->B Site', b'Z Main->B Site'))
                result = service.dossier(target_team='Fnatic', meta_window_id=window)
                self.assertFalse('Z Main->B Site' in json.dumps(result), 'tampered dossier was returned')
            finally:
                store.close()


if __name__ == '__main__':
    unittest.main()
