"""Source ownership must come from materialization, not caller-supplied metadata."""
import hashlib
import json
import tempfile
import threading
import unittest
from unittest import mock
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlalchemy import select

from backend.workflow import LocalWorkflowService
from tests.generated import decoded_once
from tests.test_end_to_end import _reviewed_manifest, _video
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import Artifact, GroundTruthCorrection, Round, SourceEvidence, StateInterval
from wayfinder.extraction.clips import ClipSpec, regenerate_clip
from wayfinder.store import WayfinderStore


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EvidenceSourceBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.files = [self.root / 'one.mp4', self.root / 'two.mp4']
        _video(self.files[0])
        _video(self.files[1], broadcast_text=True)
        self.hashes = [digest(path) for path in self.files]
        for path, sha in zip(self.files, self.hashes):
            Path(f'{path}.wayfinder.json').write_text(json.dumps(_reviewed_manifest(sha)))
        self.store = WayfinderStore(self.root / 'db.sqlite3')
        self.artifacts = ArtifactStore(self.root / 'artifacts')
        self.service = LocalWorkflowService(self.store, self.artifacts)
        self.window = self.service.meta_windows()[0]['id']
        batch = self.service.submit_batch(sources=[str(path) for path in self.files],
                                          target_team='Fnatic', meta_window_id=self.window)
        # Only here: the tests are about cutting clips, so they cut their own.
        with decoded_once():
            self.service.run_batch(batch['id'])
        result = self.service.batch(batch['id'])
        self.assertEqual(result['status'], 'completed', result)
        self.source_ids = [row['source_id'] for row in result['sources']]
        self.games = []
        self.rounds = []
        for source_id in self.source_ids:
            game = next(row for row in result['map_games'] if row['map_game_id'] and
                        self._source_for_game(row['id']) == source_id)
            self.games.append(game['id'])
            with self.store.session() as session:
                self.rounds.append(session.scalar(select(Round.id).where(
                    Round.map_game_id == game['id'], Round.number == 1)))

    def _source_for_game(self, game_id):
        from wayfinder.domain import MapGame
        with self.store.session() as session:
            return session.get(MapGame, game_id).series.segment.source_id

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def clip(self, index=0, start=2300, end=3000):
        spec = ClipSpec(str(self.source_ids[index]), self.hashes[index], start, end)
        return self.service._materialize_evidence_clip(spec, self.files[index])

    def request(self, evidence, *, timestamp=2500, index=0):
        return dict(correction_kind='round_observations', map_game_id=self.games[index],
                    target_id=self.rounds[index], replacement={'observations': [{
                        'id': 'reviewed-event', 'timestamp_ms': timestamp, 'kind': 'pressure',
                        'value': 'A Main', 'team_role': 'target_team',
                        'evidence_ids': [evidence], 'attributes': {'source_sha256': self.hashes[index]},
                    }]}, reason='Reviewed event', author='analyst')

    def count(self):
        with self.store.session() as session:
            return len(list(session.scalars(select(GroundTruthCorrection))))

    def reject(self, request):
        count = self.count()
        with self.assertRaises(ValueError):
            self.service.apply_correction(**request)
        self.assertEqual(self.count(), count)

    def test_unbound_and_foreign_artifacts_cannot_be_claimed_by_source(self):
        foreign = self.clip(index=1)
        local_unbound = self.artifacts.put_bytes(b'unbound', 'video/mp4')
        self.store.register_artifact(local_unbound)
        self.assertEqual(self.service.evidence_artifact(local_unbound.sha256)[0].read_bytes(), b'unbound')
        self.reject(self.request(foreign.sha256))
        self.reject(self.request(local_unbound.sha256))

    def test_clip_materialization_rejects_a_forged_source_fingerprint(self):
        spec = ClipSpec(str(self.source_ids[1]), self.hashes[1], 2300, 3000)
        with self.assertRaisesRegex(ValueError, 'source'):
            self.service._materialize_evidence_clip(spec, self.files[0])

    def test_materialization_rechecks_source_bytes_after_cached_clip(self):
        clip = self.clip()
        spec = ClipSpec(str(self.source_ids[0]), self.hashes[0], 2300, 3000)
        original = self.files[0].read_bytes()
        self.files[0].write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, 'source'):
            self.service._materialize_evidence_clip(spec, self.files[0])
        self.assertTrue(self.service.evidence_artifact(clip.sha256)[0].is_file())

    def test_source_mutation_during_encoding_cannot_create_binding(self):
        spec = ClipSpec(str(self.source_ids[0]), self.hashes[0], 2300, 3000)
        def mutate(_spec, source, artifacts, **_kwargs):
            reference = artifacts.put_bytes(b'synthetic-encoded-bytes', 'video/mp4')
            source.write_bytes(source.read_bytes() + b'changed')
            return reference
        with mock.patch('backend.workflow.regenerate_clip', side_effect=mutate):
            with self.assertRaisesRegex(ValueError, 'source changed'):
                self.service._materialize_evidence_clip(spec, self.files[0])

    def test_clip_of_a_swapped_source_is_never_registered_or_reused_by_the_retry(self):
        spec = ClipSpec(str(self.source_ids[0]), self.hashes[0], 2300, 3000)
        original, made = self.files[0].read_bytes(), []

        def swap(spec, source, artifacts, **options):
            source.write_bytes(self.files[1].read_bytes())
            made.append(regenerate_clip(spec, source, artifacts, **options))
            return made[-1]

        with mock.patch('backend.workflow.regenerate_clip', side_effect=swap):
            with self.assertRaisesRegex(ValueError, 'source changed'):
                self.service._materialize_evidence_clip(spec, self.files[0])
        with self.store.session() as session:
            self.assertIsNone(session.scalar(select(Artifact).where(Artifact.sha256 == made[0].sha256)))
            self.assertEqual(list(session.scalars(select(SourceEvidence).where(SourceEvidence.end_ms == 3000,
                                                                               SourceEvidence.start_ms >= 2300))), [])
        self.files[0].write_bytes(original)
        retried = self.service._materialize_evidence_clip(spec, self.files[0])
        self.assertNotEqual(retried.sha256, made[0].sha256)
        self.assertTrue(self.service.apply_correction(**self.request(retried.sha256))['id'])

    def test_rebuilding_a_clip_withdraws_an_older_claim_beyond_its_pictures(self):
        clip = self.clip(end=3000)
        self.store._record_source_clip(clip, source_sha256=self.hashes[0], start_ms=2300, end_ms=3040)
        self.store._record_source_clip(clip, source_sha256=self.hashes[1], start_ms=2300, end_ms=3040)
        self.clip(end=3000)
        with self.store.session() as session:
            spans = [(row.source_sha256, row.start_ms, row.end_ms) for row in session.scalars(select(SourceEvidence)
                     .join(Artifact).where(Artifact.sha256 == clip.sha256).order_by(SourceEvidence.id))]
        self.assertEqual(spans, [(self.hashes[0], 2300, 3000), (self.hashes[1], 2300, 3040)])

    def test_cached_clip_bytes_are_rechecked_before_reuse(self):
        clip = self.clip()
        self.artifacts.resolve(clip).write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            self.clip()

    def test_reviewed_zero_requires_matching_stored_human_label(self):
        def request(label_hash):
            return dict(correction_kind='round_observations', map_game_id=self.games[0], target_id=self.rounds[0],
                replacement={'observations': [], 'reviewed_scope_complete_round_killfeed': True,
                             'reviewed_labels_sha256': label_hash}, reason='Reviewed zero', author='analyst')
        self.reject(request('a' * 64))
        label = {'schema_version': 'candidate-1.1', 'source_sha256': self.hashes[0], 'map_game_ordinal': 1,
                 'reviewer': 'analyst', 'reviewed_round_scope': {'review_status': 'human_reviewed',
                 'round_ids': ['1'], 'round_count': 1, 'killfeed_event_counts': {'1': 0}}, 'killfeed_events': [], 'spike_detonation_deaths': []}
        for bad in ({**label, 'source_sha256': self.hashes[1]},
                    {**label, 'map_game_ordinal': 2},
                    {**label, 'reviewed_round_scope': {**label['reviewed_round_scope'], 'killfeed_event_counts': {'1': 1}}},
                    {**label, 'killfeed_events': [{'round_id': '1', 'timestamp_ms': 2500,
                                                   'killer': 'A', 'victim': 'B', 'review_status': 'unreviewed'}]},
                    {**label, 'killfeed_events': [{'round_id': 1, 'timestamp_ms': 2500,
                                                   'killer': 'A', 'victim': 'B', 'review_status': 'human_reviewed'}]}):
            invalid = self.artifacts.put_bytes(json.dumps(bad).encode(), 'application/vnd.wayfinder.reviewed-labels+json')
            self.store.register_artifact(invalid)
            self.reject(request(invalid.sha256))
        reference = self.artifacts.put_bytes(json.dumps(label).encode(), 'application/vnd.wayfinder.reviewed-labels+json')
        self.store.register_artifact(reference)
        alternate = request(reference.sha256)
        alternate['replacement']['observations'] = [{'id': 'combat', 'timestamp_ms': 2500, 'kind': 'combat',
            'value': 'A>B', 'team_role': 'target_team', 'evidence_ids': [self.clip().sha256],
            'attributes': {'source_sha256': self.hashes[0], 'vision_kind': 'kill'}}]
        self.reject(alternate)
        self.assertGreater(self.service.apply_correction(**request(reference.sha256))['id'], 0)

    def test_verified_clip_includes_half_open_event_time_and_survives_reload(self):
        clip = self.clip()
        self.reject(self.request(clip.sha256, timestamp=2299))
        self.reject(self.request(clip.sha256, timestamp=3000))
        correction = self.service.apply_correction(**self.request(clip.sha256, timestamp=2300))
        self.assertGreater(correction['id'], 0)
        self.store.close()
        self.store = WayfinderStore(self.root / 'db.sqlite3')
        self.service = LocalWorkflowService(self.store, self.artifacts)
        result = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertIn('reviewed-event', json.dumps(result))
        self.assertEqual(self.service.evidence_artifact(clip.sha256)[0].read_bytes(),
                         self.artifacts.resolve(clip).read_bytes())

    def test_missing_and_tampered_evidence_are_rejected_before_saving(self):
        clip = self.clip()
        path = self.artifacts.resolve(clip)
        original = path.read_bytes()
        path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        self.reject(self.request(clip.sha256))
        path.unlink()
        self.reject(self.request(clip.sha256))

    def test_correction_cannot_reuse_clip_after_live_interval_becomes_replay(self):
        clip = self.clip()
        with self.store.session() as session:
            interval = session.scalar(select(StateInterval).where(
                StateInterval.round_id == self.rounds[0], StateInterval.start_ms <= 2500,
                StateInterval.end_ms > 2500))
            interval_id = interval.id
        self.service.apply_correction(correction_kind='live_replay', map_game_id=self.games[0],
            target_id=interval_id, replacement={'broadcast_state': 'replay'},
            reason='Replay', author='analyst')
        self.reject(self.request(clip.sha256))

    def test_clip_that_crosses_replay_is_rejected_even_when_event_is_live(self):
        clip = self.clip()
        with self.store.session() as session:
            from wayfinder.domain import Round
            segment = session.get(Round, self.rounds[0]).map_game.series.segment
            session.add(StateInterval(segment=segment, start_ms=2700, end_ms=2800,
                                      broadcast_state='replay', game_state='none'))
        self.reject(self.request(clip.sha256, timestamp=2500))

    def test_clip_that_crosses_unknown_coverage_is_rejected(self):
        clip = self.clip()
        with self.store.session() as session:
            segment = session.get(Round, self.rounds[0]).map_game.series.segment
            session.add(StateInterval(segment=segment, start_ms=2700, end_ms=2800,
                                      broadcast_state='unknown', game_state='none'))
        self.reject(self.request(clip.sha256, timestamp=2500))

    def test_same_source_binding_for_another_round_is_unverified(self):
        clip = self.clip()
        payload = {'round_explorer': {'rounds': [{'map_game_id': str(self.games[0]), 'round_number': 2,
            'observations': [{'timestamp_ms': 6500, 'evidence_ids': [clip.sha256]}]}]}}
        self.assertTrue(self.service._report._has_unbound_round_evidence(payload))

    def test_legacy_round_evidence_is_explicitly_unknown(self):
        from wayfinder.domain import Artifact, SourceEvidence
        dossier = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        round_ = next(row for row in dossier['round_explorer']['rounds'] if row['observations'])
        sha = round_['observations'][0]['evidence_ids'][0]
        with self.store.session() as session:
            artifact_id = session.scalar(select(Artifact.id).where(Artifact.sha256 == sha))
            for binding in session.scalars(select(SourceEvidence).where(SourceEvidence.artifact_id == artifact_id)):
                session.delete(binding)
        dossier = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertTrue(any('no verified source binding' in message for message in dossier['unknowns']))
        self.assertTrue(dossier['partial'])

    def test_later_replay_correction_withholds_previously_linked_clip(self):
        clip = self.clip()
        self.service.apply_correction(**self.request(clip.sha256, timestamp=2500))
        self.assertIn('reviewed-event', json.dumps(self.service.dossier(
            target_team='Fnatic', meta_window_id=self.window)))
        with self.store.session() as session:
            from wayfinder.domain import Round
            segment = session.get(Round, self.rounds[0]).map_game.series.segment
            interval = StateInterval(segment=segment, start_ms=2700, end_ms=2800,
                                     broadcast_state='live_observer_feed', game_state='none')
            session.add(interval)
            session.flush()
            interval_id = interval.id
        before = self.count()
        with self.assertRaises(ValueError):
            self.service.apply_correction(correction_kind='live_replay', map_game_id=self.games[0],
                target_id=interval_id, replacement={'broadcast_state': 'replay'},
                reason='Replay discovered', author='analyst')
        self.assertEqual(self.count(), before + 1)
        result = self.service.dossier(target_team='Fnatic', meta_window_id=self.window)
        self.assertTrue(result['partial'])
        retained = [observation for round_ in result['round_explorer']['rounds']
                    for observation in round_['observations'] if observation.get('local_id') == 'reviewed-event']
        self.assertEqual(retained, [])

    def test_same_artifact_bytes_need_a_binding_for_each_source(self):
        # The black fixture and its copy produce identical video bytes while the
        # appended container trailers give the sources different fingerprints.
        one, two = self.root / 'black-a.mp4', self.root / 'black-b.mp4'
        _video(one)
        two.write_bytes(one.read_bytes())
        with one.open('ab') as stream:
            stream.write(b'first-source')
        with two.open('ab') as stream:
            stream.write(b'second-source')
        # Registering these as separate Sources exercises the same clip path.
        from wayfinder.domain import Source
        with self.store.session() as session:
            rows = [Source(kind='local_file', locator=str(path), content_sha256=digest(path))
                    for path in (one, two)]
            session.add_all(rows)
            session.flush()
            ids = [row.id for row in rows]
        from wayfinder.domain import Artifact, SourceEvidence
        a = self.service._materialize_evidence_clip(ClipSpec(str(ids[0]), digest(one), 1000, 2000), one)
        with self.store.session() as session:
            artifact_id = session.scalar(select(Artifact.id).where(Artifact.sha256 == a.sha256))
            bindings = list(session.scalars(select(SourceEvidence).where(SourceEvidence.artifact_id == artifact_id)))
        self.assertEqual({row.source_sha256 for row in bindings}, {digest(one)})
        b = self.service._materialize_evidence_clip(ClipSpec(str(ids[1]), digest(two), 1000, 2000), two)
        self.assertEqual(a.sha256, b.sha256)
        with self.store.session() as session:
            bindings = list(session.scalars(select(SourceEvidence).where(SourceEvidence.artifact_id == artifact_id)))
        self.assertEqual({row.source_sha256 for row in bindings}, {digest(one), digest(two)})

    def test_concurrent_cold_materialization_records_one_binding(self):
        from wayfinder.domain import SourceEvidence
        barrier = threading.Barrier(2)
        def materialize(_):
            barrier.wait(timeout=10)
            return self.clip().sha256
        with ThreadPoolExecutor(max_workers=2) as pool:
            hashes = list(pool.map(materialize, range(2)))
        self.assertEqual(hashes[0], hashes[1])
        with self.store.session() as session:
            rows = list(session.scalars(select(SourceEvidence).where(
                SourceEvidence.source_id == self.source_ids[0], SourceEvidence.start_ms == 2300, SourceEvidence.end_ms == 3000)))
        self.assertEqual(len(rows), 1)

    def test_concurrent_duplicate_materialization_records_one_binding(self):
        from wayfinder.domain import Artifact, SourceEvidence
        clip = self.clip()
        with self.store.session() as session:
            artifact_id = session.scalar(select(Artifact.id).where(Artifact.sha256 == clip.sha256))
            for row in session.scalars(select(SourceEvidence).where(
                    SourceEvidence.artifact_id == artifact_id,
                    SourceEvidence.source_id == self.source_ids[0],
                    SourceEvidence.start_ms == 2300, SourceEvidence.end_ms == 3000)):
                session.delete(row)
        barrier = threading.Barrier(2)
        def materialize(_):
            barrier.wait(timeout=10)
            return self.clip().sha256
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(materialize, range(2))), [clip.sha256, clip.sha256])
        with self.store.session() as session:
            bindings = list(session.scalars(select(SourceEvidence).where(
                SourceEvidence.artifact_id == artifact_id, SourceEvidence.source_id == self.source_ids[0],
                SourceEvidence.start_ms == 2300, SourceEvidence.end_ms == 3000)))
        self.assertEqual(len(bindings), 1)


if __name__ == '__main__':
    unittest.main()
