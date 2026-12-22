import tempfile
import unittest
from pathlib import Path

from wayfinder.domain import MapGame, Round, Segment, Series, Source, StateInterval
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


class IntervalOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = WayfinderStore(Path(self.temp.name) / 'test.sqlite3')
        with self.store.session() as session:
            source = Source(kind='local_file', locator='fixture', content_sha256='f' * 64, duration_ms=9_000)
            segment = Segment(source=source, start_ms=1_000, end_ms=10_000)
            series = Series(segment=segment, target_team='Fnatic', opponent='Other')
            game = MapGame(series=series, ordinal=1, official_map='Ascent')
            round_ = Round(map_game=game, number=1, setup_start_ms=2_000, live_start_ms=2_500,
                           resolution_ms=7_000, metadata_json={'end_ms': 8_000})
            interval = StateInterval(segment=segment, round=round_, start_ms=3_000, end_ms=4_000,
                                     broadcast_state='live_observer_feed', game_state='official_round')
            session.add(interval)
            session.flush()
            self.game_id, self.round_id, self.interval_id = game.id, round_.id, interval.id

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def correct(self, replacement):
        return ReviewService(self.store).apply_correction(correction_kind='interval', map_game_id=self.game_id,
            target_id=self.interval_id, replacement=replacement, reason='Reviewed boundary', author='analyst')

    def test_out_of_bounds_rejected_before_save(self):
        for replacement in ({'start_ms': 999}, {'end_ms': 9500}, {'start_ms': 1500}, {'end_ms': 8500}):
            with self.subTest(replacement=replacement), self.assertRaisesRegex(ValueError, 'bound'):
                self.correct(replacement)
        self.assertEqual(ReviewService(self.store).corrections(self.game_id), [])

    def test_valid_interval_persists(self):
        correction = self.correct({'start_ms': 2500, 'end_ms': 7500})
        self.assertEqual(correction.replacement_json, {'start_ms': 2500, 'end_ms': 7500})
        self.assertEqual(len(ReviewService(self.store).corrections(self.game_id)), 1)

    def test_null_live_start_is_rejected_before_saving(self):
        with self.assertRaisesRegex(ValueError, 'cannot be null'):
            ReviewService(self.store).apply_correction(correction_kind='round', map_game_id=self.game_id,
                target_id=self.round_id, replacement={'live_start_ms': None}, reason='Review', author='analyst')
        self.assertEqual(ReviewService(self.store).corrections(self.game_id), [])

    def test_unknown_last_round_end_does_not_allow_unverified_extension(self):
        with self.store.session() as session:
            session.get(Round, self.round_id).metadata_json = {}
        with self.assertRaisesRegex(ValueError, 'bound'):
            self.correct({'end_ms': 4001})
        self.correct({'end_ms': 3999})

    def test_next_effective_round_start_limits_ownership(self):
        with self.store.session() as session:
            game = session.get(MapGame, self.game_id)
            session.get(Round, self.round_id).metadata_json = {}
            next_round = Round(map_game=game, number=2, setup_start_ms=6000, live_start_ms=6100)
            session.add(next_round)
            session.flush()
            next_round_id = next_round.id
        ReviewService(self.store).apply_correction(correction_kind='round', map_game_id=self.game_id,
            target_id=next_round_id, replacement={'setup_start_ms': 5500}, reason='Reviewed setup', author='analyst')
        with self.assertRaisesRegex(ValueError, 'bound'):
            self.correct({'end_ms': 5501})
        self.correct({'end_ms': 5500})

    def test_unowned_broadcast_interval_stays_inside_footage(self):
        with self.store.session() as session:
            segment = session.get(StateInterval, self.interval_id).segment
            replay = StateInterval(segment=segment, start_ms=8000, end_ms=8500,
                                   broadcast_state='replay', game_state='none')
            session.add(replay)
            session.flush()
            replay_id = replay.id
        with self.assertRaisesRegex(ValueError, 'footage bounds'):
            ReviewService(self.store).apply_correction(correction_kind='interval', map_game_id=self.game_id,
                target_id=replay_id, replacement={'end_ms': 9001}, reason='Outside source', author='analyst')


if __name__ == '__main__':
    unittest.main()
