"""A plant and kills that a person reviewed, saved for a Round: team-neutral, bound to their source, and never saved twice."""
import json
import subprocess
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from sqlalchemy import select
from backend.workflow import LocalWorkflowService
from wayfinder.analysis.aggregate import AnalysisObservation, RoundContext
from wayfinder.analysis.tactics import derive_round_tactics, derive_tactical_claims
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import Detection, MapGame, Observation, RawSample, Round, Segment, Series, Source, SourceEvidence, StateInterval
from wayfinder.extraction.clips import evidence_clip
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


class ReviewedPlantTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = WayfinderStore(self.root / 'review.db')
        self.artifacts = ArtifactStore(self.root / 'artifacts')
        self.sha = 'a' * 64
        self.source_path = self.root / 'source.mp4'
        self.source_path.write_bytes(b'synthetic source')
        with self.store.session() as session:
            source = Source(kind='local_file', locator=str(self.source_path), content_sha256=self.sha)
            segment = Segment(source=source, start_ms=0, end_ms=110000)
            series = Series(segment=segment, target_team='NRG', opponent='GIANTX')
            game = MapGame(series=series, ordinal=1, official_map='Haven', metadata_json={
                'competitive_context': {'compositions': {'nrg': {'brawk': 'Sova'}, 'giantx': {'Cloud': 'Sova'}}}})
            round_ = Round(map_game=game, number=1, setup_start_ms=0, live_start_ms=1000,
                resolution_ms=100000, metadata_json={'end_ms': 110000})
            session.add(StateInterval(segment=segment, round=round_, start_ms=0, end_ms=110000,
                broadcast_state='live_observer_feed', game_state='official_round'))
            session.flush()
            self.game_id, self.round_id, self.segment_id = game.id, round_.id, segment.id
        self.label = {'schema_version': 'candidate-1.1', 'source_sha256': self.sha, 'source_offset_ms': 98000,
            'map_game_ordinal': 1, 'reviewer': 'human analyst',
            'reviewed_round_scope': {'review_status': 'human_reviewed', 'round_count': 1,
                'round_ids': ['1'], 'killfeed_event_counts': {'1': 1}},
            'killfeed_events': [{'round_id': '1', 'timestamp_ms': 32900, 'source_timestamp_ms': 130900,
                'killer': 'brawk', 'victim': 'Cloud', 'evidence': 'crop-sha256:' + 'c' * 64,
                'review_status': 'human_reviewed'}], 'spike_detonation_deaths': [],
            'objective_events': [{'round_id': '1', 'event': 'plant', 'timestamp_ms': 82000,
                'source_timestamp_ms': 180000, 'review_status': 'human_reviewed'}]}
        self.review = ReviewService(self.store, self.artifacts)
        def materialize(spec, _path):
            # Synthetic evidence tests binding and round ownership, not video decoding.
            ref = self.artifacts.put_bytes(spec.to_bytes(), 'video/mp4')
            self.store.register_artifact(ref)
            self.store._record_source_clip(ref, source_sha256=spec.source_sha256,
                start_ms=spec.start_ms, end_ms=spec.end_ms)
            return ref
        self.materialize = materialize

    def save_label(self, **changes):
        """Save the reviewed kills and plants of Round 1, each with a clip of its own, and return the correction."""

        label = {**self.label, **changes}
        source_sha256 = label['source_sha256']
        document = self.artifacts.put_bytes(json.dumps(label).encode(), 'application/vnd.wayfinder.reviewed-labels+json')
        self.store.register_artifact(document)
        with self.store.session() as session:
            source_id = session.scalar(select(Source.id))
            end_ms = session.get(Round, self.round_id).metadata_json['end_ms']

        def observation(row, kind, value, **more):
            clip = evidence_clip(source_id=str(source_id), source_sha256=source_sha256, timestamp_ms=row['timestamp_ms'],
                                 interval_start_ms=0, interval_end_ms=end_ms)
            return {'id': f"{kind}-{row['timestamp_ms']}", 'timestamp_ms': row['timestamp_ms'], 'kind': kind, 'value': value,
                    'evidence_ids': [self.materialize(clip, self.source_path).sha256], **more}

        observations = [observation(
            row, 'kill', f"{row['killer']}>{row['victim']}", player=row['killer'], team_role='target_team',
            attributes={'source_sha256': source_sha256, 'killer': row['killer'], 'killer_role': 'target_team',
                        'victim': row['victim'], 'victim_role': 'opponent', 'ordinary_kill': True,
                        'source_timestamp_ms': row['source_timestamp_ms']}) for row in label['killfeed_events']]
        observations += [observation(
            row, 'spike_plant', 'planted', team_role='unknown',
            attributes={'source_sha256': source_sha256, 'reviewed_label_objective': 'plant',
                        'reviewed_labels_sha256': document.sha256, 'source_timestamp_ms': row['source_timestamp_ms']})
            for row in label['objective_events']]
        return self.review.correction_dict(self.review.apply_correction(
            correction_kind='round_observations', map_game_id=self.game_id, target_id=self.round_id,
            replacement={'observations': observations, 'reviewed_scope_complete_round_killfeed': True,
                         'reviewed_labels_sha256': document.sha256},
            reason='Reviewed labels', author=label['reviewer']))

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_a_saved_plant_is_neutral_bound_and_not_tactical_attribution(self):
        self.save_label()
        corrections = self.review.corrections(self.game_id)
        values = corrections[0]['replacement']['observations']
        plant = next(row for row in values if row['kind'] == 'spike_plant')
        self.assertEqual((plant['timestamp_ms'], plant['team_role']), (82000, 'unknown'))
        self.assertNotIn('player', plant)
        self.assertNotIn('location', plant)
        self.assertEqual(plant['attributes']['source_timestamp_ms'], 180000)
        self.review.validate_round_evidence([self.game_id])
        context = RoundContext(meta_window_id='window', map_game_id=str(self.game_id), round_number=1,
            observed_at_ms=100000, official_map='Haven', target_team='NRG', opponent='GIANTX', side='unknown')
        fact = AnalysisObservation(id='plant', context=context, timestamp_ms=82000, kind='spike_plant',
            value='planted', evidence_ids=tuple(plant['evidence_ids']), team_role='unknown',
            attributes=plant['attributes'], reviewed=True)
        self.assertEqual(derive_tactical_claims([fact], [context], meta_window_id='window'), ())
        with_plant = derive_round_tactics(context, [fact], live_start_ms=1000, end_ms=110000)
        without = derive_round_tactics(context, [], live_start_ms=1000, end_ms=110000)
        self.assertEqual([(r.stage, r.start_ms, r.end_ms) for r in with_plant.stages],
                         [(r.stage, r.start_ms, r.end_ms) for r in without.stages])

    def save_kill_from_real_video(self, timestamp_ms):
        """Save one reviewed kill from a 4 s video whose sound runs on for another 3 s."""
        self.materialize = LocalWorkflowService(self.store, self.artifacts)._materialize_evidence_clip
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=blue:s=64x64:r=10:d=4', '-f', 'lavfi',
                        '-i', 'sine=frequency=440:duration=7', '-c:v', 'libx264', '-c:a', 'aac', '-y',
                        str(self.source_path)], check=True)
        source_sha256, end_ms = sha256(self.source_path.read_bytes()).hexdigest(), 4045
        self.store.register_artifact(self.artifacts.put_file(self.source_path, 'video/mp4'))
        with self.store.session() as session:
            round_ = session.get(Round, self.round_id)
            round_.resolution_ms, round_.metadata_json = end_ms - 1, {'end_ms': end_ms}
            segment = session.get(Segment, self.segment_id)
            segment.end_ms, segment.source.content_sha256 = end_ms, source_sha256
            session.scalar(select(StateInterval)).end_ms = end_ms
        return self.save_label(source_sha256=source_sha256, objective_events=[], killfeed_events=[{
            **self.label['killfeed_events'][0], 'timestamp_ms': timestamp_ms,
            'source_timestamp_ms': timestamp_ms + self.label['source_offset_ms']}])

    def test_kill_after_the_last_picture_is_refused_and_nothing_is_saved(self):
        with self.assertRaisesRegex(ValueError, 'not bound to this source and live Round'):
            self.save_kill_from_real_video(4040)
        self.assertEqual(self.review.corrections(self.game_id), [])

    def test_kill_in_the_last_picture_before_an_audio_tail_is_saved(self):
        self.save_kill_from_real_video(3990)
        self.review.validate_round_evidence([self.game_id])
        with self.store.session() as session:
            self.assertEqual([(row.start_ms, row.end_ms) for row in session.scalars(select(SourceEvidence))],
                             [(1000, 4000)])

    def test_a_plant_with_another_time_than_its_label_is_rejected(self):
        first = self.save_label(objective_events=[])
        fake = dict(first['replacement'])
        fake['observations'] = list(fake['observations'])
        plant = {'id': 'forged-plant', 'timestamp_ms': 82000, 'kind': 'spike_plant', 'value': 'planted',
            'team_role': 'unknown', 'evidence_ids': fake['observations'][0]['evidence_ids'],
            'attributes': {'source_sha256': self.sha, 'reviewed_label_objective': 'plant',
                'reviewed_labels_sha256': fake['reviewed_labels_sha256'], 'source_timestamp_ms': 180001}}
        fake['observations'].append(plant)
        with self.assertRaisesRegex(ValueError, 'label provenance'):
            self.review.apply_correction(correction_kind='round_observations', map_game_id=self.game_id,
                target_id=self.round_id, replacement=fake, reason='bad provenance', author='human analyst',
                supersedes_id=first['id'])

    def test_plant_in_replay_is_not_saved(self):
        with self.store.session() as session:
            session.add(StateInterval(segment_id=self.segment_id, start_ms=80000, end_ms=83000,
                broadcast_state='replay', game_state='none'))
        with self.assertRaisesRegex(ValueError, 'outside effective live Round'):
            self.save_label()
        self.assertEqual(self.review.corrections(self.game_id), [])

    def test_later_objective_accept_or_edit_needs_reconciliation_but_kills_and_rejects_work(self):
        initial = self.save_label()
        with self.store.session() as session:
            interval_id = session.scalar(select(StateInterval.id).where(StateInterval.round_id == self.round_id))
            samples = [RawSample(state_interval_id=interval_id, timestamp_ms=82000 + i, payload_json={}) for i in range(6)]
            detections = [Detection(raw_sample=sample, detector_key='synthetic',
                label=('objective' if i in (0, 4) else 'kill'), output_json={}, detector_confidence=0.5)
                for i, sample in enumerate(samples)]
            observation = Observation(detection=detections[1], kind='combat', value_json={}, source_timestamp_ms=82001)
            objective_observation = Observation(detection=detections[5], kind='objective', value_json={}, source_timestamp_ms=82005)
            session.add_all([*detections, observation, objective_observation])
            session.flush()
            ids, observation_id, objective_id = [row.id for row in detections], observation.id, objective_observation.id
        for kind, target, replacement in (
            ('detection', ids[0], {'decision': 'accept'}),
            ('detection', ids[0], {'decision': 'edit', 'label': 'kill'}),
            ('detection', ids[1], {'decision': 'edit', 'label': 'spike_plant'}),
            ('detection', ids[2], {'decision': 'edit', 'output_json': {'value': {'event': 'plant'}}}),
            ('observation', observation_id, {'decision': 'edit', 'kind': 'objective'}),
            ('observation', objective_id, {'decision': 'accept'}),
        ):
            with self.subTest(kind=kind, replacement=replacement), self.assertRaisesRegex(ValueError, 'manual reconciliation'):
                self.review.apply_correction(correction_kind=kind, map_game_id=self.game_id, target_id=target,
                    replacement=replacement, reason='analyst review', author='analyst')
        self.review.apply_correction(correction_kind='detection', map_game_id=self.game_id, target_id=ids[3],
            replacement={'decision': 'accept'}, reason='accept kill', author='analyst')
        self.review.apply_correction(correction_kind='detection', map_game_id=self.game_id, target_id=ids[4],
            replacement={'decision': 'reject'}, reason='reject objective', author='analyst')
        self.assertEqual(len(self.review.corrections(self.game_id)), 3)
        self.assertEqual(self.save_label()['id'], initial['id'])
        self.assertEqual(len(self.review.corrections(self.game_id)), 3)

    def test_objective_vision_in_a_different_round_is_not_blocked(self):
        self.save_label()
        with self.store.session() as session:
            segment = session.get(Segment, self.segment_id)
            segment.end_ms = 210000
            second = Round(map_game_id=self.game_id, number=2, setup_start_ms=110000,
                live_start_ms=111000, resolution_ms=200000, metadata_json={'end_ms': 210000})
            interval = StateInterval(segment=segment, round=second, start_ms=110000, end_ms=210000,
                broadcast_state='live_observer_feed', game_state='official_round')
            detection = Detection(raw_sample=RawSample(state_interval=interval, timestamp_ms=120000, payload_json={}),
                detector_key='synthetic', label='objective', output_json={}, detector_confidence=0.5)
            session.add(detection)
            session.flush()
            detection_id = detection.id
        self.review.apply_correction(correction_kind='detection', map_game_id=self.game_id, target_id=detection_id,
            replacement={'decision': 'accept'}, reason='different Round', author='analyst')
        self.assertEqual(len(self.review.corrections(self.game_id)), 2)
        self.save_label()
        self.assertEqual(len(self.review.corrections(self.game_id)), 2)

    def test_unrelated_kill_review_before_a_plant_is_allowed(self):
        with self.store.session() as session:
            interval_id = session.scalar(select(StateInterval.id).where(StateInterval.round_id == self.round_id))
            detection = Detection(raw_sample=RawSample(state_interval_id=interval_id, timestamp_ms=32900, payload_json={}),
                detector_key='synthetic', label='kill', output_json={'value': {'killer': 'brawk', 'victim': 'Cloud'}},
                detector_confidence=0.5)
            session.add(detection)
            session.flush()
            detection_id = detection.id
        self.review.apply_correction(correction_kind='detection', map_game_id=self.game_id, target_id=detection_id,
            replacement={'decision': 'accept'}, reason='review kill', author='analyst')
        self.save_label()
        self.assertEqual(len(self.review.corrections(self.game_id)), 2)

    def test_inherited_objective_edit_blocks_saved_plant(self):
        with self.store.session() as session:
            interval_id = session.scalar(select(StateInterval.id).where(StateInterval.round_id == self.round_id))
            detection = Detection(raw_sample=RawSample(state_interval_id=interval_id, timestamp_ms=82000, payload_json={}),
                detector_key='synthetic', label='kill', output_json={}, detector_confidence=0.5)
            session.add(detection)
            session.flush()
            detection_id = detection.id
        first = self.review.apply_correction(correction_kind='detection', map_game_id=self.game_id, target_id=detection_id,
            replacement={'decision': 'edit', 'label': 'objective'}, reason='review objective', author='analyst')
        self.review.apply_correction(correction_kind='detection', map_game_id=self.game_id, target_id=detection_id,
            replacement={'decision': 'edit', 'output_json': {'confidence': 0.8}}, reason='review details', author='analyst',
            supersedes_id=first.id)
        with self.assertRaisesRegex(ValueError, 'manual reconciliation'):
            self.save_label()
        self.assertEqual(len(self.review.corrections(self.game_id)), 2)

    def test_later_edit_inherits_objective_kind_and_cannot_bypass_plant_guard(self):
        self.save_label()
        with self.store.session() as session:
            interval_id = session.scalar(select(StateInterval.id).where(StateInterval.round_id == self.round_id))
            detection = Detection(raw_sample=RawSample(state_interval_id=interval_id, timestamp_ms=82000, payload_json={}),
                detector_key='synthetic', label='kill', output_json={}, detector_confidence=0.5)
            session.add(detection)
            session.flush()
            detection_id = detection.id
        # Simulate an earlier persisted objective edit created before the bidirectional guard existed.
        old = self.store.apply_correction(correction_kind='detection', map_game_id=self.game_id,
            target_type='detections', target_id=detection_id, replacement_json={'decision': 'edit', 'label': 'objective'},
            reason='legacy edit', reviewer='analyst', stale_stage_keys=[])
        with self.assertRaisesRegex(ValueError, 'manual reconciliation'):
            self.review.apply_correction(correction_kind='detection', map_game_id=self.game_id, target_id=detection_id,
                replacement={'decision': 'edit', 'output_json': {'confidence': 0.8}}, reason='later edit',
                author='analyst', supersedes_id=old.id)
        self.assertEqual(len(self.review.corrections(self.game_id)), 2)

    def test_inherited_objective_observation_edit_blocks_saved_plant(self):
        with self.store.session() as session:
            interval_id = session.scalar(select(StateInterval.id).where(StateInterval.round_id == self.round_id))
            detection = Detection(raw_sample=RawSample(state_interval_id=interval_id, timestamp_ms=82000, payload_json={}),
                detector_key='synthetic', label='kill', output_json={}, detector_confidence=0.5)
            observation = Observation(detection=detection, kind='combat', value_json={}, source_timestamp_ms=82000)
            session.add(observation)
            session.flush()
            observation_id = observation.id
        first = self.review.apply_correction(correction_kind='observation', map_game_id=self.game_id, target_id=observation_id,
            replacement={'decision': 'edit', 'kind': 'objective'}, reason='review objective', author='analyst')
        self.review.apply_correction(correction_kind='observation', map_game_id=self.game_id, target_id=observation_id,
            replacement={'decision': 'edit', 'value_json': {'confidence': 0.8}}, reason='review details', author='analyst',
            supersedes_id=first.id)
        with self.assertRaisesRegex(ValueError, 'manual reconciliation'):
            self.save_label()
        self.assertEqual(len(self.review.corrections(self.game_id)), 2)

    def test_accept_restores_original_kill_instead_of_inherited_objective_edit(self):
        with self.store.session() as session:
            interval_id = session.scalar(select(StateInterval.id).where(StateInterval.round_id == self.round_id))
            detection = Detection(raw_sample=RawSample(state_interval_id=interval_id, timestamp_ms=32900, payload_json={}),
                detector_key='synthetic', label='kill', output_json={}, detector_confidence=0.5)
            session.add(detection)
            session.flush()
            detection_id = detection.id
        first = self.review.apply_correction(correction_kind='detection', map_game_id=self.game_id, target_id=detection_id,
            replacement={'decision': 'edit', 'label': 'objective'}, reason='first', author='analyst')
        self.review.apply_correction(correction_kind='detection', map_game_id=self.game_id, target_id=detection_id,
            replacement={'decision': 'accept'}, reason='accept original kill', author='analyst', supersedes_id=first.id)
        self.save_label()
        self.assertEqual(len(self.review.corrections(self.game_id)), 3)


if __name__ == '__main__':
    unittest.main()
