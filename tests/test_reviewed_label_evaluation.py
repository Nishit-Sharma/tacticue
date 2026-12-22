"""Synthetic denominator and source-scope checks for reviewed killfeed labels."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tests.test_machine_read_rounds import state as machine_state
from tests.test_scoreboard_rounds import play
from tools.vision import _reviewed_kill_evaluation, _reviewed_label_kill_evaluation, _sampled_round_windows
from wayfinder.extraction.broadcast_signals import BroadcastState, extract_broadcast_intervals
from wayfinder.extraction.decode import DecodePlan
from wayfinder.extraction.vision import compress_coverage, timestamps
from wayfinder.game_state import reconstruct_game_state
from wayfinder.reviewed_manifest import index_samples, load_companion_file, round_signals
from wayfinder.rounds import BroadcastInterval, RoundSignal, RoundSignalKind

DATA = Path(__file__).resolve().parents[1] / 'data' / 'vision'
NRG_MAP = ('valorant-champions-2025-nrg-giantx', 1)
FLAT = {'killer': 'brawk', 'victim': 'ara'}
# Ways the loader accepts the same reviewed kill, as row overrides.
KILL_FORMS = {
    'plain': {'kind': 'kill', 'attributes': FLAT},
    'padded kind': {'kind': 'kill ', 'attributes': FLAT},
    'padded series': {'series_key': f' {NRG_MAP[0]} ', 'attributes': FLAT},
    'padded player': {'attributes': {'killer': ' brawk ', 'victim': 'ara'}},
    'nested value': {'attributes': {'vision_value': FLAT}},
    'combat flat': {'kind': 'combat', 'attributes': {'vision_kind': 'kill', **FLAT}},
    'combat nested': {'kind': 'combat', 'attributes': {'vision_kind': 'kill', 'vision_value': FLAT}},
    'padded combat': {'kind': ' combat', 'attributes': {'vision_kind': ' kill', 'vision_value': FLAT}},
}


def loaded_companion(**overrides):
    """The reviewed NRG companion plus one kill, through the real loader."""
    payload = json.loads((DATA / 'nrg-giantx-haven-reviewed-companion.json').read_text())
    payload['observations'] = [{'id': 'added', 'reviewed': True, 'evidence_ids': ['reviewed-frame'],
        'series_key': NRG_MAP[0], 'ordinal': 1, 'round_number': 1, 'timestamp_ms': 32900,
        'kind': 'kill', 'value': 'kill', **overrides}]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'companion.json'
        path.write_text(json.dumps(payload))
        return load_companion_file(path, payload['source_sha256'])


def label(kills=(), rounds=('1', '2'), ordinal=1):
    return {
        'source_sha256': 'a' * 64,
        'map_game_ordinal': ordinal,
        'reviewed_round_scope': {
            'review_status': 'human_reviewed',
            'round_ids': list(rounds),
            'round_count': len(rounds),
            'killfeed_event_counts': {r: sum(row['round_id'] == r for row in kills) for r in rounds},
        },
        'killfeed_events': list(kills),
    }


def kill(round_id='1', timestamp=1000, killer='Alpha', victim='Bravo'):
    return {'round_id': round_id, 'timestamp_ms': timestamp, 'source_timestamp_ms': timestamp + 98_000,
            'killer': killer, 'victim': victim, 'review_status': 'human_reviewed',
            'evidence': 'crop-sha256:' + 'd' * 64}


def prediction(round_number=1, timestamp=1050, killer='alpha', victim='BRAVO'):
    return {'code': 'kill', 'map_game_ordinal': 1, 'round_number': round_number, 'start_ms': timestamp,
            'output': {'value': {'killer': killer, 'victim': victim}}}


def visible(round_number, start=None, end=None):
    start = (0 if round_number == 1 else 1500) if start is None else start
    end = (1500 if round_number == 1 else 10000) if end is None else end
    return {'lane': 'killfeed', 'coverage': 'visible',
            'timestamp_ms': start, 'end_ms': end}


def evaluate(predictions, labels, *, companion=None, coverage=None, selected_map=('series', 1), map_game_count=1,
             round_windows=None):
    if companion is None:
        companion = {'source_sha256': 'a' * 64, 'observations': []}
    if coverage is None:
        coverage = [visible(1), visible(2)]
    if round_windows is None:
        round_windows = {1: [(0, 1500)], 2: [(1500, 10000)]}
    return _reviewed_label_kill_evaluation(predictions, labels, companion=companion, coverage=coverage,
        selected_map=selected_map, map_game_count=map_game_count, sampling_interval_ms=100,
        round_windows=round_windows)


class ReviewedLabelEvaluationTests(unittest.TestCase):
    def test_only_reviewed_round_predictions_enter_denominator(self):
        labels = label([kill(), kill('2', 2000, 'Charlie', 'Delta')])
        predictions = [prediction(), prediction(2, 2050, 'charlie', 'delta'),
                       prediction(3, 3000, 'extra', 'player')]
        quality, integrity = evaluate(predictions, labels)
        self.assertEqual((quality['truth_count'], quality['prediction_count']), (2, 2))
        self.assertEqual((quality['true_positive'], quality['false_positive'], quality['false_negative']), (2, 0, 0))
        self.assertEqual(integrity['status'], 'gated')
        self.assertIsNone(integrity['wrong_player_critical_events'])

    def test_matching_uses_clip_time_not_parent_source_time(self):
        quality, _ = evaluate([prediction(timestamp=1050)], label([kill()]), coverage=[visible(1), visible(2)])
        self.assertEqual(quality['true_positive'], 1)
        self.assertEqual(quality['timing']['max_error_ms'], 50)

    def test_unreadable_or_missing_coverage_is_not_a_miss(self):
        labels = label([kill()], rounds=('1',))
        for coverage in ([], [{'lane': 'killfeed', 'coverage': 'unreadable', 'round_number': 1,
                               'timestamp_ms': 0, 'end_ms': 2000}],
                         [visible(1), {'lane': 'killfeed', 'coverage': 'replay', 'round_number': 1,
                                       'timestamp_ms': 900, 'end_ms': 1200}]):
            with self.subTest(coverage=coverage):
                quality, _ = evaluate([], labels, coverage=coverage)
                self.assertEqual(quality['status'], 'gated')
                self.assertNotIn('false_negative', quality)

    def test_missing_entire_reviewed_zero_round_is_unavailable(self):
        labels = label([], rounds=('1', '2'))
        quality, _ = evaluate([], labels, coverage=[visible(1)])
        self.assertEqual(quality['status'], 'gated')
        self.assertEqual(quality['truth_count'], 0)
        self.assertNotIn('prediction_count', quality)
        self.assertNotIn('false_positive', quality)

    def test_sparse_and_gapped_sampling_does_not_certify_round(self):
        labels = label([kill(timestamp=500)], rounds=('1',))
        cases = ([visible(1, 500, 501)], [visible(1, 0, 900), visible(1, 1100, 1500)])
        for coverage in cases:
            with self.subTest(coverage=coverage):
                quality, _ = evaluate([prediction(timestamp=500)], labels, coverage=coverage)
                self.assertEqual(quality['status'], 'gated')
                self.assertNotIn('true_positive', quality)
                self.assertNotIn('false_negative', quality)

    def assertWithheld(self, quality, truth_count):
        self.assertEqual(quality['status'], 'gated')
        self.assertEqual(quality['truth_count'], truth_count)
        for field in ('prediction_count', 'true_positive', 'false_positive', 'false_negative',
                      'precision', 'recall', 'f1'):
            self.assertNotIn(field, quality)

    def test_any_interruption_inside_a_live_window_withholds_counts_and_scores(self):
        zero, one = label([], rounds=('1',)), label([kill(timestamp=500)], rounds=('1',))
        for state in ('unreadable', 'replay', 'non_live', 'unknown_layout'):
            interruption = {'lane': 'killfeed', 'coverage': state, 'timestamp_ms': 1000, 'end_ms': 1001}
            # The second case hides the interruption under a visible row that spans it.
            for seen in (visible(1, 0, 901), visible(1, 0, 1001)):
                with self.subTest(state=state, seen=seen['end_ms']):
                    settings = {'coverage': [seen, interruption], 'round_windows': {1: [(0, 1001)]}}
                    self.assertWithheld(evaluate([], zero, **settings)[0], 0)
                    self.assertWithheld(evaluate([prediction(timestamp=500)], one, **settings)[0], 1)

    def test_interruption_outside_the_live_windows_does_not_withhold_the_score(self):
        after = {'lane': 'killfeed', 'coverage': 'replay', 'timestamp_ms': 1500, 'end_ms': 1501}
        quality, _ = evaluate([prediction()], label([kill()], rounds=('1',)), coverage=[visible(1), after])
        self.assertEqual(quality['f1'], 1.0)

    def test_every_live_piece_needs_a_visible_sample(self):
        windows = {1: [(0, 1500), (2000, 2080)]}
        zero, one = label([], rounds=('1',)), label([kill()], rounds=('1',))
        for extra, measured in (([], False), ([visible(1, 2000, 2001)], True)):
            with self.subTest(measured=measured):
                settings = {'coverage': [visible(1), *extra], 'round_windows': windows}
                empty, scored = evaluate([], zero, **settings)[0], evaluate([prediction()], one, **settings)[0]
                if measured:
                    self.assertEqual((empty['prediction_count'], scored['f1']), (0, 1.0))
                else:
                    self.assertWithheld(empty, 0)
                    self.assertWithheld(scored, 1)

    def test_companion_only_scoring_applies_the_same_coverage_rule(self):
        truth = [{'kind': 'kill', 'series_key': 'series', 'ordinal': 1, 'round_number': 1, 'timestamp_ms': 500,
                  'attributes': {'killer': 'Alpha', 'victim': 'Bravo'}}]
        replay = {'lane': 'killfeed', 'coverage': 'replay', 'timestamp_ms': 1000, 'end_ms': 1001}
        def score(coverage, windows):
            return _reviewed_kill_evaluation([prediction(timestamp=500)], truth, coverage=coverage,
                selected_map=('series', 1), sampling_interval_ms=100, round_windows=windows)[0]
        self.assertEqual(score([visible(1)], {1: [(0, 1500)]})['f1'], 1.0)
        for coverage, windows in (([visible(1), replay], {1: [(0, 1500)]}),
                                  ([visible(1)], {1: [(0, 1500), (2000, 2080)]}),
                                  ([visible(1, 0, 900)], {1: [(0, 1500)]}), ([visible(1)], {}), ([], {1: [(0, 1500)]})):
            with self.subTest(coverage=coverage, windows=windows):
                self.assertWithheld(score(coverage, windows), 1)

    def test_wrong_map_or_ambiguous_round_scope_gates(self):
        labels = label([kill()], rounds=('1',))
        for changes in ({'selected_map': ('series', 2)}, {'map_game_count': 2}):
            with self.subTest(changes=changes):
                quality, _ = evaluate([prediction()], labels, **changes)
                self.assertEqual(quality['status'], 'gated')
                self.assertNotIn('true_positive', quality)
        ambiguous = label([kill()], rounds=('1', '01'))
        quality, _ = evaluate([prediction()], ambiguous)
        self.assertEqual(quality['status'], 'gated')
        self.assertNotIn('true_positive', quality)

    def test_unknown_prediction_owner_does_not_disappear(self):
        labels = label([kill()], rounds=('1',))
        quality, _ = evaluate([prediction(round_number=None)], labels, coverage=[visible(1)])
        self.assertEqual(quality['status'], 'gated')
        self.assertNotIn('false_positive', quality)

    def test_wrong_map_prediction_and_outside_live_window_gate(self):
        labels = label([kill()], rounds=('1',))
        wrong_map = prediction()
        wrong_map['map_game_ordinal'] = 2
        unknown_map = prediction()
        del unknown_map['map_game_ordinal']
        for suspect in (wrong_map, unknown_map, prediction(timestamp=1500)):
            with self.subTest(prediction=suspect):
                quality, _ = evaluate([suspect], labels, coverage=[visible(1)])
                self.assertEqual(quality['status'], 'gated')
                self.assertNotIn('false_positive', quality)

    def test_missing_or_wrong_round_window_is_unknown(self):
        labels = label([kill()], rounds=('1',))
        for windows in ({}, {1: [(2000, 3000)]}):
            quality, _ = evaluate([prediction()], labels, coverage=[visible(1)], round_windows=windows)
            self.assertEqual(quality['status'], 'gated')
            self.assertNotIn('true_positive', quality)

    def test_coverage_in_another_reviewed_round_cannot_certify_wrong_owner(self):
        # Round 1's timestamp belongs only to Round 2 even though both are reviewed.
        labels = label([kill(timestamp=2000)])
        quality, _ = evaluate([prediction(timestamp=2050)], labels)
        self.assertEqual(quality['status'], 'gated')
        self.assertNotIn('true_positive', quality)

    def test_overlapping_round_ownership_is_not_silently_chosen(self):
        labels = label([kill()])
        quality, _ = evaluate([prediction()], labels,
                              round_windows={1: [(0, 1500)], 2: [(900, 10000)]})
        self.assertEqual(quality['status'], 'gated')
        self.assertNotIn('true_positive', quality)

    def test_overlapping_negative_window_does_not_certify_complete_round(self):
        quality, _ = evaluate([prediction(timestamp=550)], label([kill(timestamp=500)]),
            round_windows={1: [(0, 1500)], 2: [(900, 10000)]},
            coverage=[visible(1, 0, 10000)])
        self.assertEqual(quality['status'], 'gated')
        self.assertNotIn('true_positive', quality)

    def test_contradictory_companion_truth_is_conflict(self):
        companion = {'source_sha256': 'a' * 64, 'observations': [
            {'kind': 'kill', 'series_key': 'series', 'ordinal': 1, 'round_number': 1,
             'timestamp_ms': 1000, 'attributes': {'killer': 'Alpha', 'victim': 'Other'}}]}
        quality, _ = evaluate([prediction()], label([kill()], rounds=('1',)), companion=companion,
                              coverage=[visible(1)])
        self.assertEqual(quality['status'], 'gated')
        self.assertIn('conflict', quality.get('reason', '').lower())
        self.assertNotIn('true_positive', quality)

    def _score_nrg_labels(self, companion):
        labels = json.loads((DATA / 'nrg-giantx-haven-review-candidate.json').read_text())
        predictions = [prediction(int(row['round_id']), row['timestamp_ms'], row['killer'], row['victim'])
                       for row in labels['killfeed_events']]
        return _reviewed_label_kill_evaluation(predictions, labels, companion=companion,
            coverage=[visible(1, 0, 119000), visible(2, 137000, 260000)],
            selected_map=NRG_MAP, sampling_interval_ms=100,
            round_windows={1: [(0, 119000)], 2: [(137000, 260000)]})[0]

    def test_conflicting_companion_kill_blocks_the_score_in_every_accepted_form(self):
        for name, form in KILL_FORMS.items():
            with self.subTest(form=name):
                quality = self._score_nrg_labels(loaded_companion(**form))
                self.assertIn('conflict', quality['reason'])
                self.assertNotIn('f1', quality)

    def test_agreeing_companion_kill_keeps_the_score_in_every_accepted_form(self):
        def agree(value):
            return ({key: agree(item) for key, item in value.items()} if isinstance(value, dict)
                    else 'Cloud' if value == 'ara' else value)
        for name, form in KILL_FORMS.items():
            with self.subTest(form=name):
                self.assertEqual(self._score_nrg_labels(loaded_companion(**agree(form))).get('f1'), 1.0)

    def test_companion_kill_without_two_clear_players_is_a_conflict(self):
        for attributes in ({}, {'killer': 'brawk'}, {'killer': 'brawk', 'victim': 'Cloud', 'vision_value': FLAT}):
            with self.subTest(attributes=attributes):
                quality = self._score_nrg_labels(loaded_companion(attributes=attributes))
                self.assertIn('conflict', quality['reason'])
                self.assertNotIn('f1', quality)

    def test_companion_only_scoring_reads_every_accepted_form(self):
        def score(companion):
            return _reviewed_kill_evaluation([prediction(1, 32900, 'brawk', 'ara')], companion['observations'],
                coverage=[visible(1, 0, 119000)], selected_map=NRG_MAP, sampling_interval_ms=100,
                round_windows={1: [(0, 119000)]})[0]
        for name, form in KILL_FORMS.items():
            with self.subTest(form=name):
                quality = score(loaded_companion(**form))
                self.assertEqual((quality.get('truth_count'), quality.get('f1')), (1, 1.0))
        unclear = score(loaded_companion(attributes={'killer': 'brawk'}))
        self.assertEqual(unclear['status'], 'gated')
        self.assertNotIn('f1', unclear)

    def test_matching_partial_companion_facts_do_not_claim_complete_truth(self):
        companion = {'source_sha256': 'a' * 64, 'observations': [
            {'kind': 'kill', 'series_key': 'series', 'ordinal': 1, 'round_number': 1,
             'timestamp_ms': 1000, 'attributes': {'killer': 'Alpha', 'victim': 'Bravo'}}]}
        labels = label([kill(), kill('1', 1300, 'Charlie', 'Delta')], rounds=('1',))
        quality, _ = evaluate([prediction(), prediction(timestamp=1320, killer='Charlie', victim='Delta')],
                              labels, companion=companion, coverage=[visible(1)])
        self.assertEqual((quality['truth_count'], quality['true_positive']), (2, 2))

    def test_companion_observations_from_another_map_are_outside_scope(self):
        companion = {'source_sha256': 'a' * 64, 'observations': [
            {'kind': 'kill', 'series_key': 'other', 'ordinal': 2, 'round_number': 1,
             'timestamp_ms': 1000, 'attributes': {'killer': 'Unrelated', 'victim': 'Other'}}]}
        quality, _ = evaluate([prediction()], label([kill()], rounds=('1',)),
                              companion=companion, coverage=[visible(1)])
        self.assertEqual((quality['truth_count'], quality['true_positive']), (1, 1))

    def test_labels_and_companion_must_name_same_source(self):
        companion = {'source_sha256': 'b' * 64, 'observations': []}
        quality, _ = evaluate([prediction()], label([kill()], rounds=('1',)), companion=companion,
                              coverage=[visible(1)])
        self.assertEqual(quality['status'], 'gated')
        self.assertNotIn('true_positive', quality)

    def test_explicit_reviewed_zero_is_not_missing_truth(self):
        quality, _ = evaluate([], label([], rounds=('1',)), coverage=[visible(1)])
        self.assertEqual(quality['status'], 'gated')
        self.assertEqual(quality['truth_count'], 0)
        self.assertEqual(quality['prediction_count'], 0)
        self.assertIsNone(quality.get('recall'))
        self.assertIsNone(quality.get('precision'))
        unavailable, _ = evaluate([], label([], rounds=('1',)), coverage=[])
        self.assertEqual(unavailable['status'], 'gated')
        self.assertEqual(unavailable['truth_count'], 0)
        self.assertNotIn('prediction_count', unavailable)
        unknown, _ = evaluate([], {}, coverage=[visible(1)])
        self.assertEqual(unknown['status'], 'gated')
        self.assertNotIn('truth_count', unknown)

    def test_matching_is_one_to_one_and_wrong_player_is_unmatched(self):
        labels = label([kill()], rounds=('1',))
        predictions = [prediction(timestamp=1010), prediction(timestamp=1020),
                       prediction(timestamp=1030, victim='Wrong')]
        quality, integrity = evaluate(predictions, labels, coverage=[visible(1)])
        self.assertEqual((quality['truth_count'], quality['prediction_count']), (1, 3))
        self.assertEqual((quality['true_positive'], quality['false_positive'], quality['false_negative']), (1, 2, 0))
        self.assertIsNone(integrity['cross_round_duplicates'])
        self.assertIsNone(integrity['wrong_player_critical_events'])


NTSC = 30000 / 1001


def game_state(windows):
    """The parts of a game state that the sampling plan reads, with one continuous live broadcast."""
    end = max(right for pieces in windows.values() for _left, right in pieces)
    return SimpleNamespace(
        sampled_rounds=[SimpleNamespace(intervals=[
            SimpleNamespace(start_ms=left, end_ms=right, kind=SimpleNamespace(value='live')) for left, right in pieces])
            for pieces in windows.values()],
        broadcast_intervals=[SimpleNamespace(start_ms=0, end_ms=end, state=BroadcastState.LIVE_OBSERVER_FEED)])


def scan(windows, requested, fps=30):
    """Killfeed coverage the detector stores when it decodes these times and can read every frame."""
    rows = []
    for index in DecodePlan.requested(requested).frame_indices(fps):
        time = round(index * 1000 / fps)
        owner = next(((number, piece) for number, pieces in windows.items() for piece in pieces
                      if piece[0] <= time < piece[1]), None)
        rows.append({'lane': 'killfeed', 'coverage': 'visible' if owner else 'non_live', 'timestamp_ms': time,
                     'end_ms': time + 1, '_scope': owner})
    return compress_coverage(rows)


def score_both(windows, coverage, truth_ms, found_ms, number=1, interval=1000, plan=None):
    """One reviewed kill and one detected kill, scored with labels and with the companion alone."""
    windows = {key: list(value) for key, value in windows.items()}
    labels = label([kill(str(number), truth_ms)], rounds=(str(number),))
    truth = [{'kind': 'kill', 'series_key': 'series', 'ordinal': 1, 'round_number': number, 'timestamp_ms': truth_ms,
              'attributes': {'killer': 'Alpha', 'victim': 'Bravo'}}]
    settings = {'coverage': coverage, 'selected_map': ('series', 1), 'round_windows': windows,
                'sampling_interval_ms': interval, 'plan': plan}
    found = [prediction(number, found_ms)]
    return (_reviewed_label_kill_evaluation(found, labels, companion=None, **settings)[0],
            _reviewed_kill_evaluation(found, truth, **settings)[0])


class SamplingCompletenessTests(unittest.TestCase):
    # Four Rounds of 100075 ms: 4004 samples at 100 ms, four more than the cap.
    CAPPED = {number: [(start, start + 18033), (start + 18033, start + 96225), (start + 96225, start + 100075)]
              for number, start in ((1, 0), (2, 110000), (3, 220000), (4, 330000))}

    def assertWithheld(self, quality):
        self.assertEqual((quality['status'], quality['truth_count']), ('gated', 1))
        for field in ('prediction_count', 'true_positive', 'false_positive', 'f1'):
            self.assertNotIn(field, quality)

    def test_the_sampling_plan_reaches_the_end_of_every_live_piece_within_the_cap(self):
        for windows, step in ((self.CAPPED, 200), ({1: [(0, 400000)]}, 100), ({1: [(0, 400001)]}, 200),
                              ({1: [(0, 1200000)], 2: [(1300000, 1300050)]}, 400)):
            with self.subTest(step=step, windows=windows):
                times = timestamps(game_state(windows))
                self.assertLessEqual(len(times), 4000)
                self.assertEqual(times[1] - times[0], step)
                for pieces in windows.values():
                    for left, right in pieces:
                        inside = [time for time in times if left <= time < right]
                        self.assertEqual(inside[0], left)
                        self.assertLessEqual(right - inside[-1], step)

    def test_a_plan_cut_at_the_cap_yields_no_count_and_no_score(self):
        every_100_ms = sorted({time for pieces in self.CAPPED.values() for piece in pieces for time in range(*piece, 100)})
        cut = scan(self.CAPPED, every_100_ms[:4000])
        self.assertLess(max(row['end_ms'] for row in cut), 430075 - 800)
        zero = _reviewed_label_kill_evaluation([], label([], rounds=('4',)), companion=None, coverage=cut,
            selected_map=('series', 1), round_windows=self.CAPPED)[0]
        self.assertEqual(zero['truth_count'], 0)
        self.assertNotIn('prediction_count', zero)
        for quality in score_both(self.CAPPED, cut, 331200, 331200, number=4):
            self.assertWithheld(quality)
        for quality in score_both(self.CAPPED, scan(self.CAPPED, timestamps(game_state(self.CAPPED))), 331200, 331200, number=4):
            self.assertEqual(quality['f1'], 1.0)

    def test_any_one_missing_planned_sample_withholds_the_score_on_both_paths(self):
        windows = {1: [(1000, 2033), (2033, 3310)], 2: [(5007, 6100)]}
        planned = [*range(1000, 2033, 100), *range(2033, 3310, 100)]
        others = range(5007, 6100, 100)
        for fps in (30, NTSC, 60, 24):
            for quality in score_both(windows, scan(windows, [*planned, *others], fps), 1510, 1500):
                self.assertEqual(quality['f1'], 1.0)
            for missing in planned:
                with self.subTest(fps=fps, missing=missing):
                    coverage = scan(windows, [time for time in [*planned, *others] if time != missing], fps)
                    for quality in score_both(windows, coverage, 1510, 1500):
                        self.assertWithheld(quality)

    def test_a_live_piece_whose_only_frame_was_read_outside_it_withholds_the_score(self):
        # At 29.97 fps the frame for 2015 starts at 2002, before the piece, where no Round owns it.
        windows = {1: [(0, 1500), (2015, 2080)]}
        for quality in score_both(windows, scan(windows, [*range(0, 1500, 100), 2015], NTSC), 1000, 1000):
            self.assertWithheld(quality)

    def test_five_minute_companion_scores_at_every_common_frame_rate(self):
        payload = load_companion_file(DATA / 'five-minute-reviewed-companion.json',
                                      'f94e75da851303216d40be486882984742dd29ee05501836cd4ca7b46e900f64')
        state = reconstruct_game_state(extract_broadcast_intervals(
            [row.broadcast for row in index_samples(payload)], end_ms=payload['end_ms']), round_signals(payload))
        windows = {row.number: [(part.start_ms, part.end_ms) for part in row.intervals if part.kind.value != 'pause']
                   for row in state.live_owned_rounds}
        kills = [row for row in payload['observations'] if row['kind'] == 'kill']
        selected = (kills[0]['series_key'], kills[0]['ordinal'])
        for fps in (24000 / 1001, 25, NTSC, 30, 60000 / 1001, 60):
            with self.subTest(fps=fps):
                coverage = scan(windows, timestamps(state), fps)
                frames = [round(index * 1000 / fps) for index in DecodePlan.requested(timestamps(state)).frame_indices(fps)]
                found = [prediction(row['round_number'], min(
                    (time for time in frames if any(left <= time < right for left, right in windows[row['round_number']])),
                    key=lambda time: abs(time - row['timestamp_ms'])), row['attributes']['killer'], row['attributes']['victim'])
                    for row in kills]
                quality = _reviewed_kill_evaluation(found, payload['observations'], coverage=coverage, selected_map=selected,
                    round_windows=windows, sampling_interval_ms=payload['observation_sampling_interval_ms'])[0]
                self.assertEqual((quality.get('truth_count'), quality.get('true_positive'), quality.get('f1')), (21, 21, 1.0))

    @staticmethod
    def stored_windows(state, last_frame_ms):
        """The scorer's windows and plan, from the rows the workflow stores for this game state."""
        rounds = [SimpleNamespace(id=row.number + 10, number=row.number, live_start_ms=row.live_start_ms,
                                  resolution_ms=row.resolution_ms, metadata_json=row.to_dict()) for row in state.rounds]
        intervals = [SimpleNamespace(round_id=row.number + 10, start_ms=part.start_ms, end_ms=part.end_ms,
                                     broadcast_state='live_observer_feed') for row in state.rounds for part in row.intervals]
        return _sampled_round_windows(rounds, intervals, last_frame_ms)

    def test_a_round_the_detector_never_samples_does_not_loosen_the_plan(self):
        # Round 2 has no outcome. With its 10 s the map would pass the cap and seem to need a sample every 200 ms only.
        state = reconstruct_game_state((BroadcastInterval(0, 430000, BroadcastState.LIVE_OBSERVER_FEED, 1.0),), [
            RoundSignal(time, kind, 'reviewed', number, reviewed=True) for time, kind, number in (
                (0, RoundSignalKind.SETUP, 1), (1000, RoundSignalKind.LIVE_START, 1),
                (390000, RoundSignalKind.ROUND_OUTCOME, 1), (396000, RoundSignalKind.SETUP, 2),
                (406000, RoundSignalKind.LIVE_START, 2))])
        self.assertEqual([row.number for row in state.live_owned_rounds], [1])
        (windows, plan), planned = self.stored_windows(state, 430000), timestamps(state)
        self.assertEqual(planned[:2], (0, 100))
        for missing, score in ((None, 1.0), (50100, None)):
            coverage = scan(windows, [time for time in planned if time != missing])
            for quality in score_both(windows, coverage, 2000, 2000, plan=plan):
                self.assertEqual(quality.get('f1'), score)

    def test_a_round_the_app_read_itself_has_no_reviewed_window(self):
        read = machine_state(play(0, [0, 1]))
        self.assertEqual([(row.number, row.ambiguities, row.resolution_ms is None) for row in read.rounds],
                         [(1, (), False), (2, (), False)])
        self.assertEqual(self.stored_windows(read, 70000), ({}, {}))

    def test_a_window_that_ends_with_the_video_is_complete_without_a_sample_after_the_last_frame(self):
        state = reconstruct_game_state((BroadcastInterval(0, 6006, BroadcastState.LIVE_OBSERVER_FEED, 1.0),), [
            RoundSignal(time, kind, 'reviewed', 1, reviewed=True) for time, kind in (
                (0, RoundSignalKind.SETUP), (1000, RoundSignalKind.LIVE_START), (5000, RoundSignalKind.ROUND_OUTCOME))])
        planned = timestamps(state)
        self.assertEqual(planned[-1], 6000)
        for last_frame, score in ((5973, 1.0), (5890, None)):
            with self.subTest(last_frame=last_frame):
                windows, plan = self.stored_windows(state, last_frame)
                coverage = scan(windows, [time for time in planned if time <= last_frame], NTSC)
                for quality in score_both(windows, coverage, 2000, 2000, plan=plan):
                    self.assertEqual(quality.get('f1'), score)

    def test_a_complete_scan_scores_when_only_the_time_after_the_last_frame_passes_the_cap(self):
        # 4001 samples at 100 ms up to the container's end, but only 4000 up to the last frame.
        state = reconstruct_game_state((BroadcastInterval(20, 400033, BroadcastState.LIVE_OBSERVER_FEED, 1.0),), [
            RoundSignal(time, kind, 'reviewed', 1, reviewed=True) for time, kind in (
                (20, RoundSignalKind.SETUP), (1020, RoundSignalKind.LIVE_START), (398020, RoundSignalKind.ROUND_OUTCOME))])
        planned = [time for time in timestamps(state) if time <= 400000]
        self.assertEqual(planned[1] - planned[0], 200)
        windows, plan = self.stored_windows(state, 400000)
        for missing, score in ((None, 1.0), (planned[50], None), (planned[-1], None)):
            coverage = scan(windows, [time for time in planned if time != missing])
            for quality in score_both(windows, coverage, 2000, 2000, plan=plan):
                with self.subTest(missing=missing):
                    self.assertEqual(quality.get('f1'), score)

    def test_an_unreadable_round_withholds_only_its_own_score(self):
        windows = {1: [(0, 1500)], 2: [(1500, 3000)]}
        first = visible(1)
        for state in ('unreadable', 'unknown_layout', 'replay', 'non_live'):
            coverage = [first, {'lane': 'killfeed', 'coverage': state, 'timestamp_ms': 1500, 'end_ms': 3000}]
            with self.subTest(state=state):
                for quality in score_both(windows, coverage, 1000, 1050):
                    self.assertEqual(quality['f1'], 1.0)
                for quality in score_both(windows, coverage, 2000, 2050, number=2):
                    self.assertWithheld(quality)

    def test_a_kill_between_two_samples_of_a_complete_400_ms_plan_is_matched(self):
        windows = {number: [((number - 1) * 100000, number * 100000)] for number in range(1, 16)}
        planned = [time for pieces in windows.values() for time in range(*pieces[0], 400)]
        for quality in score_both(windows, scan(windows, planned), 1250, 1200, interval=100):
            self.assertEqual((quality['f1'], quality['timing']['max_error_ms']), (1.0, 50))
        for quality in score_both(windows, scan(windows, [time for time in planned if time != 50000]), 1250, 1200, interval=100):
            self.assertWithheld(quality)


if __name__ == '__main__':
    unittest.main()
