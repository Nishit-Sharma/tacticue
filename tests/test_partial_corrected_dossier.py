"""A corrected incomplete map may expose reviewed rounds without claiming readiness."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from sqlalchemy import select

from backend.workflow import LocalWorkflowService
from tests.test_end_to_end import _reviewed_manifest, _video
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import MapGame, Round, StageRun
from wayfinder.store import WayfinderStore


class PartialCorrectedDossierTests(unittest.TestCase):
    def test_reviewed_rounds_survive_incomplete_map_but_not_stale_or_critical_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'clip.mp4'
            _video(source)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            Path(f'{source}.wayfinder.json').write_text(json.dumps(_reviewed_manifest(digest)))
            store = WayfinderStore(root / 'db.sqlite3')
            service = LocalWorkflowService(store, ArtifactStore(root / 'artifacts'))
            try:
                window = service.meta_windows()[0]['id']
                batch = service.submit_batch(sources=[str(source)], target_team='Fnatic', meta_window_id=window)
                service.run_batch(batch['id'])
                snapshot = service.batch(batch['id'])
                self.assertEqual(snapshot['status'], 'completed', snapshot)
                game_id = snapshot['map_games'][0]['id']
                with store.session() as session:
                    game = session.get(MapGame, game_id)
                    game.completed = False
                    game.truncated = True
                    round_id = session.scalar(select(Round.id).where(Round.map_game_id == game_id, Round.number == 1))
                service.apply_correction(correction_kind='side', map_game_id=game_id, target_id=round_id,
                                         replacement={'side': 'defense'}, reason='reviewed', author='analyst')
                dossier = service.dossier(target_team='Fnatic', meta_window_id=window)
                self.assertTrue(dossier['partial'])
                self.assertEqual(len(dossier['round_explorer']['rounds']), 2)
                self.assertEqual(dossier['effective_ground_truth'][str(game_id)]['rounds'][0]['side'], 'defense')
                self.assertFalse(dossier['emergency_brief']['ranked_counterplay'])
                self.assertFalse(dossier['pattern_library']['claims'])
                with store.session() as session:
                    stage = session.scalar(select(StageRun).where(StageRun.map_game_id == game_id,
                        StageRun.stage_key == 'canonical_game_state', StageRun.stale.is_(False)).order_by(StageRun.id.desc()))
                    stage.stale = True
                unavailable = service._report.dossier(target_team='Fnatic', meta_window_id=window)
                self.assertTrue(unavailable['partial'])
                self.assertEqual(unavailable['round_explorer']['rounds'], [])
                # Opening the page finishes that work first.
                finished = service.dossier(target_team='Fnatic', meta_window_id=window)
                self.assertEqual([row['side'] for row in finished['round_explorer']['rounds']], ['defense', 'attack'])
                with store.session() as session:
                    session.get(StageRun, stage.id).stale = False
                    game = session.get(MapGame, game_id)
                    game.metadata_json = {**game.metadata_json, 'critical_ambiguities': [
                        {'code': 'ambiguous_boundary', 'message': 'Boundary requires review'}]}
                blocked = service.dossier(target_team='Fnatic', meta_window_id=window)
                self.assertTrue(blocked['partial'])
                self.assertEqual(blocked['round_explorer']['rounds'], [])
            finally:
                store.close()


if __name__ == '__main__':
    unittest.main()
