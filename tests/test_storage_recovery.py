"""Upgrade, crash and evidence sequences that must never lose or misreport reviewed work."""
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from sqlalchemy import delete, select

from backend.workflow import LocalWorkflowService
from tests.test_end_to_end import _reviewed_manifest, _video
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import GroundTruthCorrection, MapGame, Round, SourcePublication, StageRun
from wayfinder.extraction.clips import ClipSpec
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore


class RecoveryCase(unittest.TestCase):
    def setUp(self):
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
        self.companion(path, _reviewed_manifest(hashlib.sha256(path.read_bytes()).hexdigest()))
        return path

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
