"""Source-specific Champions layout selection and unsupported lane checks."""
import unittest
import tempfile
from dataclasses import replace
from unittest.mock import Mock, patch
from types import SimpleNamespace
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

from tests.test_observations import _game_state
from backend.workflow import LocalWorkflowService, VisionExtractionResult
from wayfinder.artifacts import ArtifactStore, file_sha256
from wayfinder.store import WayfinderStore
from wayfinder.extraction.contract import ContractError, CoverageState, Frame
from wayfinder.extraction.killfeed import KillfeedSample, KillfeedReader, OCRBox, RosterPlayer, _UnreadableOCR
from wayfinder.extraction.champions_killfeed import ChampionsKillfeedReader
from wayfinder.extraction.layouts import crop_region, identify_layout, load_layout_registry
from wayfinder.extraction.observations import (ObservationContext, DetectedFact, DetectorVersion,
    ObservationKind, CombatEvent, TeamRole)
from wayfinder.extraction.vision import extract_visual_facts, extract_candidate, load_production_vision_adapters

NRG = '2de6bf1c56ccae908c55d2fb388ca378e5f2d5344faef7a40197f9ebae8706fc'
EMEA = 'f94e75da851303216d40be486882984742dd29ee05501836cd4ca7b46e900f64'
PROFILE = 'champions-2025-nrg-giantx-clip-killfeed-720p'


def frame(source, width=1280, height=720, timestamp=5000):
    return Frame(source, timestamp, 0, width, height, np.zeros((height, width, 3), dtype=np.uint8))


class ChampionsLayoutTests(unittest.TestCase):
    def setUp(self):
        self.registry = load_layout_registry(Path(__file__).resolve().parents[1] / "data/vision/layouts-champions-nrg.json")
        self.emea_registry = load_layout_registry()

    def test_exact_reviewed_clip_selects_killfeed_without_unsupported_regions(self):
        video_frame = frame(NRG)
        match = identify_layout(video_frame, registry=self.registry, coverage=CoverageState.VISIBLE)
        self.assertEqual(match.coverage, CoverageState.VISIBLE)
        self.assertEqual(match.layout.layout_id, PROFILE)
        self.assertEqual(crop_region(video_frame, match.layout, 'killfeed').source_xywh, (953, 46, 321, 145))
        for region in ('objective', 'side_rail', 'side_rail:0'):
            with self.subTest(region=region):
                with self.assertRaises(ContractError):
                    match.layout.region(region)

    def test_other_source_cannot_spoof_source_only_profile_by_package(self):
        profile = next(row for row in self.registry.layouts if row.layout_id == PROFILE)
        for source in ('unknown', 'b' * 64, EMEA):
            with self.subTest(source=source):
                match = identify_layout(frame(source), registry=self.registry,
                    package_id=profile.package_id, coverage=CoverageState.VISIBLE)
                self.assertIsNone(match.layout)
                self.assertEqual(match.coverage, CoverageState.UNKNOWN_LAYOUT)
        wrong_geometry = identify_layout(frame(NRG, 1920, 1080), registry=self.registry, coverage=CoverageState.VISIBLE)
        self.assertIsNone(wrong_geometry.layout)

    def test_emea_exact_source_and_existing_package_binding_still_work(self):
        exact = identify_layout(frame(EMEA, 1920, 1080), registry=self.emea_registry, coverage=CoverageState.VISIBLE)
        package = identify_layout(frame('unbound', 1920, 1080), registry=self.emea_registry,
            package_id='vct-emea-2025-stage2', coverage=CoverageState.VISIBLE)
        self.assertEqual(exact.layout.layout_id, 'vct-emea-2025-stage2-mapfeed-1080p')
        self.assertEqual(package.layout.layout_id, exact.layout.layout_id)

    def test_replay_and_unknown_never_select_a_live_layout(self):
        for state in (CoverageState.REPLAY, CoverageState.NON_LIVE, CoverageState.UNKNOWN_LAYOUT):
            match = identify_layout(frame(NRG), registry=self.registry, coverage=state)
            self.assertIsNone(match.layout)
            self.assertEqual(match.coverage, state)

    def test_missing_objective_and_ability_regions_stay_unreadable_even_with_adapters(self):
        kill = Mock(side_effect=lambda f, layout, roster, round_id: KillfeedSample(
            f.source_id, f.timestamp_ms, round_id, CoverageState.VISIBLE, layout.layout_id, layout.layout_version, ()))
        objective = Mock(side_effect=AssertionError('unreviewed objective ROI must not run'))
        ability = Mock(side_effect=AssertionError('unreviewed side rail must not run'))
        provenance = {'source_sha256': NRG, 'contract_version': '1.0', 'contract_hash': 'c'*64,
            'layout_registry_hash': 'd'*64, 'detector_hashes': {}, 'template_hashes': {},
            'model_hashes': {}, 'temporal_rule_versions': {}}
        result = extract_visual_facts([frame(NRG)], context=ObservationContext(NRG, NRG, '1', 'Haven',
            'revision', 'NRG', 'GIANTX'), game_state=_game_state(), roster=(), layout_registry=self.registry,
            provenance=provenance, killfeed_reader=SimpleNamespace(read=kill),
            objective_reader=SimpleNamespace(read=objective), ability_classifier=ability,
            ability_rules=object(), rail_bindings={0: object()}, patch_window_id='patch')
        coverage = {row['lane']: row['coverage'] for row in result.coverage}
        self.assertEqual(coverage, {'killfeed': 'visible', 'objective': 'unreadable', 'side_rail': 'unreadable'})
        kill.assert_called_once(); objective.assert_not_called(); ability.assert_not_called()
        self.assertEqual(result.facts, ())

    def test_unresolved_localized_row_preserves_matched_fact_and_cached_coverage(self):
        profile = next(row for row in self.registry.layouts if row.layout_id == PROFILE)
        roster = (RosterPlayer('Alpha', 'target_team'), RosterPlayer('Bravo', 'opponent'),
                  RosterPlayer('Charlie', 'target_team'))
        reads = (OCRBox('Alpha', .99, .1, .06, .15, .05), OCRBox('Bravo', .99, .7, .06, .15, .05),
                 OCRBox('Charlie', .99, .1, .22, .15, .05))
        ocr = Mock(return_value=reads)
        reader = ChampionsKillfeedReader(roi_ocr=ocr, row_presence=lambda _pixels: 1.0)
        def rows(pixels, _row_count):
            return ((pixels[:25], pixels[25:50]), ((0, 25), (25, 50)))
        provenance = {'source_sha256': NRG, 'contract_version': '1.0', 'contract_hash': 'c'*64,
            'layout_registry_hash': 'd'*64, 'detector_hashes': {}, 'template_hashes': {},
            'model_hashes': {}, 'temporal_rule_versions': {}}
        with patch('wayfinder.extraction.killfeed._localized_row_crops', side_effect=rows):
            result = extract_visual_facts([frame(NRG, timestamp=5000), frame(NRG, timestamp=5100)],
                context=ObservationContext(NRG, NRG, '1', 'Haven', 'revision', 'NRG', 'GIANTX'),
                game_state=_game_state(), roster=roster, layout_registry=self.registry,
                provenance=provenance, killfeed_reader=reader)
        self.assertEqual(ocr.call_count, 4, 'the second sample should retry the partial read')
        self.assertEqual(len(result.facts), 1)
        self.assertEqual((result.facts[0].value.killer, result.facts[0].value.victim), ('Alpha', 'Bravo'))
        killfeed = [row for row in result.coverage if row['lane'] == 'killfeed']
        self.assertEqual([row['coverage'] for row in killfeed], ['unreadable'])
        self.assertIn('could not be resolved', killfeed[0]['reason'])

    def test_reader_refuses_a_frame_or_layout_it_is_not_bound_to(self):
        champions, emea = self.registry.layouts[0], self.emea_registry.layouts[0]
        roster = (RosterPlayer('Alpha', 'target_team'), RosterPlayer('Bravo', 'opponent'))
        for source, layout in ((EMEA, emea), ('unbound', champions), (NRG, replace(champions, layout_id='other')),
                               (NRG, emea)):
            with self.subTest(source=source, layout=layout.layout_id):
                ocr = Mock(return_value=())
                reader = ChampionsKillfeedReader(roi_ocr=ocr, row_presence=lambda _: 1.0)
                sample = reader.read(frame(source, layout.width, layout.height), layout, roster, round_id='1')
                self.assertEqual((sample.coverage, sample.rows), (CoverageState.UNKNOWN_LAYOUT, ()))
                ocr.assert_not_called()

    def test_partial_result_is_retried_before_cache_refresh(self):
        profile = self.registry.layouts[0]
        roster = (RosterPlayer('Alpha', 'target_team'), RosterPlayer('Bravo', 'opponent'),
                  RosterPlayer('Charlie', 'target_team'), RosterPlayer('Delta', 'opponent'))
        partial = (OCRBox('Alpha', .99, .1, .06, .15, .05), OCRBox('Bravo', .99, .7, .06, .15, .05),
                   OCRBox('Charlie', .99, .1, .22, .15, .05))
        full = (*partial, OCRBox('Delta', .99, .7, .22, .15, .05))
        ocr = Mock(side_effect=[partial, (), full])
        reader = ChampionsKillfeedReader(roi_ocr=ocr, row_presence=lambda _: 1.0)
        def rows(pixels, _count):
            return ((pixels[:25], pixels[25:50]), ((0, 25), (25, 50)))
        with patch('wayfinder.extraction.killfeed._localized_row_crops', side_effect=rows):
            first = reader.read(frame(NRG), profile, roster, round_id='1')
            second = reader.read(frame(NRG, timestamp=5100), profile, roster, round_id='1')
        self.assertTrue(first.incomplete)
        self.assertEqual(len(first.rows), 1)
        self.assertEqual([(r.killer.player, r.victim.player) for r in second.rows],
                         [('Alpha', 'Bravo'), ('Charlie', 'Delta')])
        self.assertFalse(second.incomplete)
        self.assertEqual(ocr.call_count, 3)

    def test_collapsed_duplicate_rows_remain_coverage_unknown(self):
        profile = next(row for row in self.registry.layouts if row.layout_id == PROFILE)
        roster = (RosterPlayer('Alpha', 'target_team'), RosterPlayer('Bravo', 'opponent'))
        reads = tuple(OCRBox(name, .99, x, y, .15, .05) for y in (.06, .22, .38)
                      for name, x in (('Alpha', .1), ('Bravo', .7)))
        reader = ChampionsKillfeedReader(roi_ocr=lambda *_: reads[:2 * count], row_presence=lambda _: 1.0)
        # Two rows with the same names are two kills of a revived player; a third is collapsed.
        for count, incomplete in ((2, False), (3, True)):
            def rows(pixels, _row_count):
                bounds = tuple((25 * index, 25 * index + 25) for index in range(count))
                return tuple(pixels[start:end] for start, end in bounds), bounds
            with self.subTest(count=count), patch(
                'wayfinder.extraction.killfeed._localized_row_crops', side_effect=rows
            ):
                sample = reader.read(frame(NRG), profile, roster, round_id=str(count))
                self.assertEqual(len(sample.rows), 2)
                self.assertEqual(sample.incomplete, incomplete, 'collapsed duplicate rows cannot establish complete coverage')

    def test_a_band_of_two_colors_read_as_two_teammates_is_incomplete(self):
        profile = self.registry.layouts[0]
        roster = (RosterPlayer('Alpha', 'target_team'), RosterPlayer('Bravo', 'opponent'),
                  RosterPlayer('Charlie', 'target_team'))
        for victim, incomplete in (('Bravo', False), ('Charlie', True)):
            with self.subTest(victim=victim), patch(
                'wayfinder.extraction.killfeed._localized_row_crops',
                side_effect=lambda pixels, _: ((pixels[:25],), ((0, 25),)),
            ):
                reads = (OCRBox('Alpha', .99, .1, .06, .15, .05), OCRBox(victim, .99, .7, .06, .15, .05))
                reader = ChampionsKillfeedReader(roi_ocr=lambda *_: reads, row_presence=lambda _: 1.0)
                sample = reader.read(frame(NRG), profile, roster, round_id='1')
                self.assertEqual([(row.killer.player, row.victim.player) for row in sample.rows], [('Alpha', victim)])
                self.assertEqual(sample.incomplete, incomplete)

    def test_local_row_retry_resolves_missing_name_and_abstains_on_conflict(self):
        profile = self.registry.layouts[0]
        roster = (RosterPlayer('Alpha', 'target_team'), RosterPlayer('Bravo', 'opponent'),
                  RosterPlayer('Charlie', 'opponent'))
        full = (OCRBox('Alpha', .99, .1, .06, .15, .05), OCRBox('unreadable', .99, .7, .06, .15, .05))
        def rows(pixels, _count):
            return ((pixels[:25],), ((0, 25),))
        for retry, expected in (
            ((OCRBox('Bravo', .99, .7, .3, .15, .1),), ('Alpha', 'Bravo')),
            ((OCRBox('Bravo', .99, .7, .3, .15, .1), OCRBox('Charlie', .99, .7, .3, .15, .1)), None),
        ):
            with self.subTest(expected=expected):
                ocr = Mock(side_effect=[full, retry])
                reader = ChampionsKillfeedReader(roi_ocr=ocr, row_presence=lambda _: 1.0)
                with patch('wayfinder.extraction.killfeed._localized_row_crops', side_effect=rows):
                    sample = reader.read(frame(NRG), profile, roster, round_id='1')
                self.assertEqual([(r.killer.player, r.victim.player) for r in sample.rows],
                                 [expected] if expected else [])
                self.assertEqual(sample.incomplete, expected is None)
                if expected:
                    self.assertIn('ocr-crop:full-roi+row-retry', sample.rows[0].evidence)

    def test_failed_row_retry_preserves_other_rows_and_marks_coverage_incomplete(self):
        profile = self.registry.layouts[0]
        roster = (RosterPlayer('Alpha', 'target_team'), RosterPlayer('Bravo', 'opponent'))
        full = (OCRBox('Alpha', .99, .1, .06, .15, .05), OCRBox('Bravo', .99, .7, .06, .15, .05),
                OCRBox('Alpha', .99, .1, .22, .15, .05))
        ocr = Mock(side_effect=[full, _UnreadableOCR('retry failed')])
        reader = ChampionsKillfeedReader(roi_ocr=ocr, row_presence=lambda _: 1.0)
        def rows(pixels, _count):
            return ((pixels[:25], pixels[25:50]), ((0, 25), (25, 50)))
        with patch('wayfinder.extraction.killfeed._localized_row_crops', side_effect=rows):
            sample = reader.read(frame(NRG), profile, roster, round_id='1')
        self.assertEqual([(r.killer.player, r.victim.player) for r in sample.rows], [('Alpha', 'Bravo')])
        self.assertTrue(sample.incomplete)

    def test_retry_clamps_bottom_edge_and_rejects_low_confidence(self):
        profile = self.registry.layouts[0]
        roster = (RosterPlayer('Alpha', 'target_team'), RosterPlayer('Bravo', 'opponent'))
        full = (OCRBox('Alpha', .99, .1, .88, .15, .05),)
        def rows(pixels, _count):
            return ((pixels[121:145],), ((122, 145),))
        for confidence, expected in ((.99, True), (.01, False)):
            with self.subTest(confidence=confidence):
                ocr = Mock(side_effect=[full, (OCRBox('Bravo', confidence, .7, .42, .15, 1-.42),)])
                reader = ChampionsKillfeedReader(roi_ocr=ocr, row_presence=lambda _: 1.0,
                                                  min_ocr_confidence=.9)
                with patch('wayfinder.extraction.killfeed._localized_row_crops', side_effect=rows):
                    sample = reader.read(frame(NRG), profile, roster, round_id='1')
                self.assertEqual(bool(sample.rows), expected)
                self.assertEqual(sample.incomplete, not expected)

    def test_ocr_text_without_localized_rows_is_incomplete(self):
        profile = self.registry.layouts[0]
        roster = (RosterPlayer('Alpha', 'target_team'), RosterPlayer('Bravo', 'opponent'))
        reads = (OCRBox('Alpha', .99, .1, .06, .15, .05),)
        reader = ChampionsKillfeedReader(roi_ocr=lambda *_: reads, row_presence=lambda _: 1.0)
        def no_bounds(pixels, _count):
            return ((pixels,), ())
        with patch('wayfinder.extraction.killfeed._localized_row_crops', side_effect=no_bounds), \
                patch.object(reader, '_read_row', return_value=None):
            sample = reader.read(frame(NRG), profile, roster, round_id='1')
        self.assertTrue(sample.incomplete)
        self.assertEqual(sample.rows, ())

    def test_ocr_boxes_outside_localized_rows_keep_matched_row_but_mark_incomplete(self):
        profile = self.registry.layouts[0]
        roster = (RosterPlayer('Alpha', 'target_team'), RosterPlayer('Bravo', 'opponent'))
        reads = (OCRBox('Alpha', .99, .1, .06, .15, .05), OCRBox('Bravo', .99, .7, .06, .15, .05),
                 OCRBox('unresolved', .99, .2, .7, .15, .05))
        ocr = Mock(return_value=reads)
        reader = ChampionsKillfeedReader(roi_ocr=ocr, row_presence=lambda _: 1.0)
        def rows(pixels, _count):
            return ((pixels[:25],), ((0, 25),))
        with patch('wayfinder.extraction.killfeed._localized_row_crops', side_effect=rows):
            first = reader.read(frame(NRG), profile, roster, round_id='1')
            second = reader.read(frame(NRG, timestamp=5100), profile, roster, round_id='1')
        self.assertEqual(len(first.rows), 1)
        self.assertTrue(first.incomplete)
        self.assertTrue(second.incomplete)
        self.assertEqual(ocr.call_count, 2, 'outside-row uncertainty triggers a fresh read')

    def test_only_builtin_reader_is_replaced_for_the_champions_source(self):
        root = Path(__file__).resolve().parents[1]
        adapters = load_production_vision_adapters(root)
        builtin = adapters['killfeed_reader']
        custom = KillfeedReader(ocr=lambda *_: None)
        recorded = Mock()
        recorded.resolve_window.return_value = SimpleNamespace(start=datetime(2025, 9, 12, tzinfo=timezone.utc), patch_window_id='patch')
        recorded.source_binding.return_value = None
        recorded.map_game_context.return_value = {}
        recorded.metadata.resolve_team.return_value = 'target'
        recorded.maps.resolve.return_value = SimpleNamespace(revision_id='revision')
        candidate = SimpleNamespace(series_key='series', ordinal=1, official_map='Haven',
                                    team_keys=('NRG', 'GIANTX'), start_ms=0, end_ms=10000)
        def execute(source, settings):
            with patch('wayfinder.extraction.vision.roster', return_value=((object(),) * 10, None)), \
                    patch('wayfinder.extraction.vision.timestamps', return_value=(5000,)), \
                    patch('wayfinder.extraction.vision.visit_selective'), \
                    patch('wayfinder.extraction.vision.VisionAccumulator') as accumulator:
                extract_candidate(source_path=root / 'unused.mp4', source_sha256=source, readable_end_ms=10000,
                    candidate=candidate, game_state=_game_state(), game_id=1, target_team='NRG',
                    meta_window_id='window', recorded_context=recorded, adapters=settings)
                return accumulator.call_args.args[5]
        self.assertIsNone(execute(NRG, {**adapters, 'killfeed_reader': custom}),
                          'an explicitly configured standard reader must not be replaced or treated as Champions')
        self.assertIsInstance(execute(NRG, adapters), ChampionsKillfeedReader)
        self.assertIs(execute(EMEA, adapters), builtin, 'the original EMEA reader must remain unchanged')

    def test_cached_row_cannot_certify_changed_unlocalized_killfeed_area(self):
        profile = self.registry.layouts[0]
        roster = (RosterPlayer('Alpha', 'target_team'), RosterPlayer('Bravo', 'opponent'))
        reads = (OCRBox('Alpha', .99, .1, .06, .15, .05), OCRBox('Bravo', .99, .7, .06, .15, .05))
        ocr = Mock(return_value=reads)
        reader = ChampionsKillfeedReader(roi_ocr=ocr, row_presence=lambda _: 1.0)
        def one_localized_row(pixels, _count):
            return ((pixels[:25],), ((0, 25),))
        first_frame = frame(NRG)
        second_frame = frame(NRG, timestamp=5100)
        # Change the killfeed ROI below the localized row while keeping that row identical.
        second_frame.pixels[100:130, 1000:1100] = 255
        with patch('wayfinder.extraction.killfeed._localized_row_crops', side_effect=one_localized_row):
            first = reader.read(first_frame, profile, roster, round_id='1')
            second = reader.read(second_frame, profile, roster, round_id='1')
        self.assertFalse(first.incomplete)
        self.assertEqual(len(first.rows), 1)
        self.assertEqual(second.rows, first.rows)
        self.assertTrue(second.incomplete, 'cached OCR cannot certify unlocalized pixels')
        self.assertEqual(ocr.call_count, 1, 'the second result must use cached OCR')

    def test_source_specific_crop_materialization_and_changed_registry_hash(self):
        candidate_path = Path(__file__).resolve().parents[1] / 'data/vision/layouts-champions-nrg.json'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'synthetic.mp4'
            source.write_bytes(b'synthetic source, hash mocked only for source identity')
            store = WayfinderStore(root / 'analysis.sqlite3')
            service = LocalWorkflowService(store, ArtifactStore(root / 'artifacts'))
            try:
                fact = DetectedFact('nrg-kill', NRG, 5000, ObservationKind.KILL,
                    CombatEvent('Alpha', 'Bravo', TeamRole.TARGET, TeamRole.OPPONENT),
                    DetectorVersion('test-reader', '1'), .9, 'killfeed',
                    layout_id=PROFILE, layout_version='candidate-1.0', region='killfeed')
                provenance = {'source_sha256': NRG, 'contract_version': '1.0', 'contract_hash': 'c'*64,
                    'layout_registry_hash': file_sha256(candidate_path), 'detector_hashes': {},
                    'template_hashes': {}, 'model_hashes': {}, 'temporal_rule_versions': {}}
                result = VisionExtractionResult((fact,), (), (), provenance)
                def source_hash(path):
                    return NRG if Path(path) == source else file_sha256(path)
                def visit(_source, plan, visitor, **_kwargs):
                    for timestamp in plan.timestamps_ms:
                        visitor(frame(NRG, timestamp=timestamp))
                with patch('backend.workflow.file_sha256', side_effect=source_hash), \
                        patch('backend.workflow.visit_selective', side_effect=visit) as decode:
                    materialized = service._materialize_vision_crops(result, source)
                    evidence = materialized.facts[0].evidence
                    self.assertEqual(len(evidence), 1)
                    self.assertTrue(evidence[0].startswith('crop-sha256:'))
                    crop_path, mime = service.evidence_artifact(evidence[0].split(':', 1)[1])
                    self.assertEqual(mime, 'image/png')
                    self.assertEqual(file_sha256(crop_path), evidence[0].split(':', 1)[1])
                    import cv2
                    self.assertEqual(cv2.imread(str(crop_path)).shape[:2], (145, 321))
                    altered = replace(result, provenance={**provenance, 'layout_registry_hash': 'f'*64})
                    with self.assertRaisesRegex(ContractError, 'layout registry changed'):
                        service._materialize_vision_crops(altered, source)
                    self.assertEqual(decode.call_count, 1, 'hash mismatch must fail before decoding')
                    wrong_version = replace(result, facts=(replace(fact, layout_version='candidate-99'),))
                    with self.assertRaisesRegex(ContractError, 'unknown layout'):
                        service._materialize_vision_crops(wrong_version, source)
            finally:
                store.close()


if __name__ == '__main__':
    unittest.main()
