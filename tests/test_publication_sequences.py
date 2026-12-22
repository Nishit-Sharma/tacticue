"""Random orders of analysis, failure, correction and damage never lose or misreport reviewed work."""
import contextlib
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sqlalchemy import delete, event, select

from backend import workflow
from backend.workflow import LocalWorkflowService
from tests.generated import check_seeds, main
from tests.test_end_to_end import _reviewed_manifest
from wayfinder.analysis.tactics import TacticalRound
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import Artifact, GroundTruthCorrection, MapGame, Round, SourceEvidence, SourcePublication
from wayfinder.extraction import vision
from wayfinder.extraction.clips import EvidenceClip
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore

TEAM = 'Fnatic'
OLD_RELEASE = 0


class WorkerDied(BaseException):
    """Ends a run the way a killed process does: no handler marks its stages failed."""


class SilentRecording:
    """A recording whose automatic scan finds no map."""
    def __init__(self, *_args, **_options):
        self.summary = {'planned_frames': 0}

    def __iter__(self):
        return iter(())


class History:
    """One database driven through random steps, beside a plain record of what must be true of it."""

    def __init__(self, root, rng, log):
        self.root, self.rng, self.log = root, rng, log
        self.release = OLD_RELEASE + 1
        self.published = {}   # recording -> (Map Game ids, result path) the workflow last declared complete
        self.basis = {}       # recording -> (companion, extractor release) its corrections depend on
        self.saved = {}       # correction id -> (Map Game id, kind, target id, replacement)
        self.altered = {}     # path -> original bytes
        self.unbound = set()  # recordings whose published result names no baselines, so a stopped rerun makes them ambiguous
        self.unfinished = set()  # Map Games whose last correction has not been built into the report yet
        # A report built while a recording was unavailable stays withheld until the next clean run or edit.
        self.withheld = False
        self.companions = {}
        for name in ('first.mp4', 'second.mp4', 'third.mp4')[:rng.choice([2, 2, 3])]:
            (root / name).write_bytes(f'recording {name}'.encode())
            self.set_companion(name, rng.choice(['reviewed', 'reviewed', 'missing']))
        self.open()
        self.window = self.service.meta_windows()[0]['id']

    def open(self):
        self.store = WayfinderStore(self.root / 'db.sqlite3')
        # No history here loses power, so waiting for the disk would only slow it down.
        event.listen(self.store.engine, 'connect', lambda connection, _record: connection.execute('PRAGMA synchronous=OFF'))
        self.store.engine.dispose()
        self.artifacts = ArtifactStore(self.root / 'artifacts')
        self.service = LocalWorkflowService(self.store, self.artifacts)
        self.review = ReviewService(self.store, self.artifacts)

    def close(self):
        self.store.close()

    # What the test knows without asking the code under test.

    def sha(self, name):
        return hashlib.sha256((self.root / name).read_bytes()).hexdigest()

    def maps(self):
        """Every Map Game row and the recording it came from."""
        names = {self.sha(name): name for name in self.companions}
        with self.store.session() as session:
            return {game.id: names[game.series.segment.source.content_sha256] for game in session.scalars(select(MapGame))}

    def forget_repaired(self):
        """A rerun writes a deleted file again with the same bytes, which repairs it."""
        for path in [path for path, original in self.altered.items() if path.is_file() and path.read_bytes() == original]:
            del self.altered[path]

    def current_maps(self):
        return {game for games, path in self.published.values() if path not in self.altered for game in games}

    def rounds(self, game):
        with self.store.session() as session:
            return {row.number: row.id for row in session.scalars(select(Round).where(Round.map_game_id == game))}

    def sides(self, game):
        """The side of every Round after the saved corrections."""
        numbers = {target: number for number, target in self.rounds(game).items()}
        sides = {number: 'attack' for number in numbers.values()}
        for owner, kind, target, replacement in self.saved.values():
            if owner == game and kind == 'side':
                sides[numbers[target]] = replacement['side']
        return sides

    def stored_corrections(self):
        with self.store.session() as session:
            return {row.id: (row.map_game_id, row.correction_kind, row.target_id, dict(row.replacement_json))
                    for row in session.scalars(select(GroundTruthCorrection))}

    def corrected(self):
        return {game for game, *_ in self.saved.values()}

    # Steps.

    def set_companion(self, name, variant):
        path = Path(f'{self.root / name}.wayfinder.json')
        self.companions[name] = variant
        if variant == 'missing':
            path.unlink(missing_ok=True)
            return
        manifest = copy.deepcopy(_reviewed_manifest(self.sha(name)))
        if variant == 'other':
            manifest['observations'][0]['value'] = 'A Main->A Site'
        if variant == 'noted':
            manifest['unknowns'] = [*manifest.get('unknowns', []), 'a later note']
        path.write_text(json.dumps(manifest))

    def good_inputs(self, name):
        variant, (companion, release) = self.companions[name], self.basis.get(name, (None, None))
        found = name in self.maps().values()
        return not found or ({'noted': 'reviewed'}.get(variant, variant) == companion
                             and (release == self.release or not any(
                                 self.maps()[game] == name for game in self.corrected())))

    @contextlib.contextmanager
    def interrupted(self, action, at):
        """Do `action` instead of the write number `at` that this work makes."""
        count, store = 0, self.store
        original = {key: getattr(store, key) for key in ('claim_stage_run', 'complete_stage_run', 'set_source_publication')}

        def wrap(key):
            def call(*args, **options):
                nonlocal count
                count += 1
                if count == at and action is not None:
                    self.struck = True
                    action()
                result = original[key](*args, **options)
                if key == 'set_source_publication' and args[3] == 'complete':
                    self.record_publication(args[0], args[4])
                return result
            return call
        self.struck = False
        with contextlib.ExitStack() as stack:
            for key in original:
                stack.enter_context(mock.patch.object(store, key, wrap(key)))
            yield

    def record_publication(self, source_id, artifact_id):
        with self.store.session() as session:
            path = self.artifacts.root / session.get(Artifact, artifact_id).relative_path
        result = json.loads(path.read_bytes())
        name = next(name for name in self.companions if self.sha(name) == result['content_sha256'])
        games = {game for game, owner in self.maps().items() if owner == name} if result['analysis']['rounds'] else set()
        self.published[name] = (games, path)
        self.basis[name] = (self.basis.get(name, (None,))[0], self.release)
        self.just_published.add(name)
        self.unbound.discard(name)

    def analyze(self, names, action=None, at=0):
        found, self.just_published = set(self.maps().values()), set()
        expected = {name for name in names if self.good_inputs(name)}
        batch = self.service.submit_batch(sources=[str(self.root / name) for name in names], target_team=TEAM,
                                          meta_window_id=self.window)
        self.batch_id = batch['id']
        died = False
        with self.interrupted(action, at):
            try:
                self.service.run_batch(batch['id'])
            except WorkerDied:
                died = True
        for name in set(self.maps().values()) - found:
            companion = self.companions[name]
            self.basis[name] = ({'noted': 'reviewed'}.get(companion, companion), self.release)
        status, damaged = self.service.batch(batch['id'])['status'], bool(self.altered)
        self.forget_repaired()
        if self.struck:
            self.unfinished |= {game for game, name in self.maps().items() if name in self.unbound}
        if not self.struck and not damaged:
            assert self.just_published == expected, (
                f'good inputs {sorted(expected)}, published {sorted(self.just_published)}: {self.service.batch(batch["id"])}')
            assert (status == 'completed') == (expected == set(names)), status
            self.unfinished -= {game for game, name in self.maps().items() if name in expected}
            self.withheld = self.withheld and not expected
        elif self.just_published:
            self.withheld = True
        return died

    def payload(self, game):
        rounds = self.rounds(game)
        target = self.rng.choice(sorted(rounds.values()))
        side = {'correction_kind': 'side', 'target_id': target, 'replacement': {'side': self.rng.choice(['attack', 'defense'])}}
        opponent = {'correction_kind': 'identity', 'target_id': game,
                    'replacement': {'opponent': self.rng.choice(['NRG', 'Heretics'])}}
        value = {'map_game_id': game, 'author': 'analyst', 'reason': f'review {self.rng.random()}',
                 **(side if self.rng.random() < 0.8 else opponent)}
        earlier = [key for key, row in self.saved.items()
                   if row[:3] == (game, value['correction_kind'], value['target_id'])]
        return {**value, 'supersedes_id': max(earlier, default=None)}

    def refused(self, game):
        """An edit of a Map Game outside its recording's verified result saves nothing."""
        before = self.stored_corrections()
        try:
            self.service.apply_correction(**self.payload(game))
        except ValueError:
            assert self.stored_corrections() == before, f'a refused edit of Map Game {game} was saved'
        else:
            raise AssertionError(f'unpublished Map Game {game} accepted an edit')

    def record_saved(self, payload):
        added = self.stored_corrections().keys() - self.saved.keys()
        assert len(added) <= 1, added
        for key in added:
            self.saved[key] = (payload['map_game_id'], payload['correction_kind'], payload['target_id'], payload['replacement'])

    def edit(self, game, action=None, at=0):
        payload = self.payload(game)
        self.log(f'  {payload["correction_kind"]} of {payload["target_id"]} becomes {payload["replacement"]}')
        with self.interrupted(action, at):
            try:
                self.service.apply_correction(**payload)
            except (WorkerDied, RuntimeError, ValueError) as error:
                # Without published baselines, a second extraction leaves nothing settled to edit from.
                unsettled = isinstance(error, ValueError) and self.maps()[game] in self.unbound
                if not self.struck and not self.altered and not unsettled:
                    raise
                if self.stored_corrections() != self.saved:
                    assert not unsettled or self.altered, 'a refused edit was saved'
                    self.unfinished.add(game)
            else:
                self.unfinished.discard(game)
                self.withheld = not self.corrected() <= self.current_maps()
        self.record_saved(payload)
        self.forget_repaired()

    def edit_during(self, names, at):
        """Another analyst's edit is saved in the middle of a run and rebuilds the report after it."""
        saved = []

        def save():
            game = self.rng.choice(sorted(self.current_maps()) or [None])
            if game is not None:
                saved.append(self.payload(game))
                self.log(f'  meanwhile {saved[0]["correction_kind"]} of {saved[0]["target_id"]} becomes {saved[0]["replacement"]}')
                try:
                    self.review.apply_correction(**saved[0])
                except ValueError:
                    # Without published baselines, a second extraction leaves nothing settled to edit from.
                    assert self.maps()[game] in self.unbound or self.altered, 'an edit during a run was refused'
                    assert self.stored_corrections() == self.saved, 'a refused edit was saved'
                    saved.clear()
                else:
                    self.unfinished.add(game)
                    self.record_saved(saved[0])
        self.analyze(names, save, at)
        if saved:
            try:
                self.service.apply_correction(**saved[0])
            except (RuntimeError, ValueError):
                if not self.altered:
                    raise
            else:
                self.unfinished.discard(saved[0]['map_game_id'])

    def alter(self, path):
        if path in self.altered or not path.is_file():
            return
        self.altered[path] = original = path.read_bytes()
        if self.rng.random() < 0.3:
            path.unlink()
        else:
            # Often still readable, with another number or name in it.
            at = self.rng.randrange(len(original))
            path.write_bytes(original[:at] + bytes([original[at] ^ 1]) + original[at + 1:])

    def restore(self):
        for path, original in self.altered.items():
            path.write_bytes(original)
        self.altered.clear()

    def begin_as_old_release(self, kind):
        """Leave the rows of a release from before publications, or of the first one, which recorded no baselines."""
        self.set_companion('first.mp4', 'reviewed')
        self.release, to_dict = OLD_RELEASE, TacticalRound.to_dict
        with mock.patch.object(TacticalRound, 'to_dict',
                               lambda row: {key: value for key, value in to_dict(row).items() if key != 'outcome'}):
            self.analyze(['first.mp4'])
        with self.store.session() as session:
            result = session.scalar(select(SourcePublication.result_artifact_id))
            if kind != 'no baselines':
                session.execute(delete(SourcePublication))
                session.execute(delete(SourceEvidence))
            if kind == 'corrected':
                session.add(GroundTruthCorrection(correction_kind='side', map_game_id=1, target_type='rounds', target_id=1,
                    replacement_json={'side': 'defense'}, reason='legacy review', reviewer='analyst',
                    stale_stage_keys=['canonical_game_state', 'tactical_claims', 'dossier']))
        games, _path = self.published.pop('first.mp4')
        if kind == 'corrected':
            self.saved = self.stored_corrections()
        if kind in {'promoted', 'no baselines'}:
            payload = json.loads((self.artifacts.root / self.store.artifact(result).relative_path).read_bytes())
            # A promoted result is an old one that was marked complete because its rerun failed.
            for key in ('baselines', *(('companion_revision_artifact_id', 'tactical_coverage_basis',
                                        'source_manifest_tactical_coverage') if kind == 'promoted' else ())):
                payload['analysis'].pop(key)
            stored = self.store.register_artifact(self.artifacts.put_bytes(json.dumps(payload).encode(), 'application/json'))
            self.store.set_source_publication(1, TEAM, self.window, 'complete', stored.id, str(self.artifacts.root))
            if kind == 'no baselines':
                self.unbound.add('first.mp4')
                self.published['first.mp4'] = (games, self.artifacts.root / stored.relative_path)
        self.release = OLD_RELEASE + 1
        self.close()
        self.open()

    def repair(self):
        """With every input good again, one rerun of every recording publishes, readies and reports every Map Game."""
        self.restore()
        corrected = {name for game, name in self.maps().items() if game in self.corrected()}
        reruns = {}
        for name in sorted(self.companions):
            companion, release = self.basis.get(name, (None, None))
            self.set_companion(name, companion or 'reviewed')
            reruns.setdefault(release if name in corrected else self.release, []).append(name)
        current = self.release
        for self.release, names in sorted(reruns.items()):
            self.analyze(names)
        self.release = current
        assert self.current_maps() == set(self.maps()), 'a rerun with good inputs left a Map Game unpublished'
        self.check()
        if self.corrected():
            shown = {int(row['map_game_id']) for row in self.report()['round_explorer']['rounds']}
            assert shown == set(self.maps()), f'the report after every rerun shows only Map Games {sorted(shown)}'

    # What must hold after every step.

    def report(self):
        return self.service.dossier(target_team=TEAM, meta_window_id=self.window)

    def check(self):
        assert self.stored_corrections() == self.saved, f'saved {self.saved}, stored {self.stored_corrections()}'
        current, maps = self.current_maps(), self.maps()
        ready = {row.map_game_id for row in self.review.readiness_many() if row.ready}
        assert ready <= current, f'ready {sorted(ready)}, but only {sorted(current)} are in a verified result'
        if not self.altered and not self.unfinished:
            assert ready == current, f'ready {sorted(ready)}, but {sorted(current)} are published: {self.review.readiness_many()}'
        polled = {row['id'] for row in self.service.batch(self.batch_id)['map_games'] if row['ready']}
        assert polled <= ready, f'the batch calls {sorted(polled)} ready, the review {sorted(ready)}'
        for game in maps.keys() - current:
            self.refused(game)
        self.check_report(current, maps)

    def check_report(self, current, maps):
        report = self.report()
        shown = {}
        for row in report['round_explorer']['rounds']:
            shown.setdefault(int(row['map_game_id']), {})[row['round_number']] = row['side']
        notes = ' '.join(report['unknowns'])
        if not shown:
            assert report['partial'] and report['unknowns'], 'an empty report does not say it is withheld'
        else:
            blocked = set(report.get('blocking_map_game_ids', ()))
            assert shown.keys() - blocked <= current, f'the report shows unpublished Map Games {sorted(shown.keys() - current)}'
            for game in self.corrected() - shown.keys():
                assert maps[game] in notes, f'the report silently leaves out corrected Map Game {game}'
            for game in shown.keys() - blocked:
                assert shown[game] == self.sides(game), f'Map Game {game} shows {shown[game]}, reviewed {self.sides(game)}'
        if not self.altered and not self.unfinished and not self.withheld and self.corrected() & current:
            assert self.corrected() & current <= shown.keys(), f'the finished report {report["unknowns"]} shows only {sorted(shown)}'

    # The generator.

    def step(self, depth=0):
        rng, names = self.rng, sorted(self.companions)
        some = rng.sample(names, rng.choice([1, 1, 2]))
        kind = rng.choices(['analyze', 'fail', 'die', 'edit', 'edit fails', 'edit during', 'alter result', 'alter any',
                            'restore', 'companion', 'release', 'reopen', 'repair'],
                           [6, 4, 3, 24 if depth else 8, 2, 3, 4, 1, 4 if self.altered else 0, 4, 1, 1, 1])[0]
        at, current = rng.randint(1, 24), sorted(self.current_maps())

        def fail():
            raise RuntimeError('stage failed')

        def die():
            raise WorkerDied
        if kind == 'analyze':
            self.log(f'analyze {some}')
            self.analyze(some)
        elif kind in {'fail', 'die'}:
            self.log(f'analyze {some}, {kind} at write {at}')
            if self.analyze(some, fail if kind == 'fail' else die, at):
                self.close()
                self.open()
        elif kind in {'edit', 'edit fails'} and current:
            game = rng.choice(current)
            self.log(f'{kind}: Map Game {game}')
            self.edit(game, *((rng.choice([fail, die]), rng.randint(1, 8)) if kind == 'edit fails' else ()))
        elif kind == 'edit during':
            self.log(f'analyze {some}, edit at write {at}')
            self.edit_during(some, at)
        elif kind == 'alter result' and self.published and depth < 1:
            reviewed = {name for game, name in self.maps().items() if game in self.corrected()} & self.published.keys()
            name = rng.choice(sorted(reviewed if reviewed and rng.random() < 0.7 else self.published))
            self.log(f'alter the source result of {name}')
            self.alter(self.published[name][1])
            if rng.random() < 0.5:
                self.check()
                while not self.step(depth + 1):
                    pass
                self.check()
                self.log('restore every altered file')
                self.restore()
        elif kind == 'alter any':
            with self.store.session() as session:
                path = self.artifacts.root / rng.choice(list(session.scalars(select(Artifact.relative_path).order_by(Artifact.id))))
            self.log(f'alter artifact {path.name[:8]}')
            self.alter(path)
        elif kind == 'restore' and self.altered:
            self.log('restore every altered file')
            self.restore()
        elif kind == 'companion':
            variant = rng.choice(['reviewed'] if self.companions[some[0]] == 'missing' else ['missing', 'other', 'noted'])
            self.log(f'companion of {some[0]} is {variant}')
            self.set_companion(some[0], variant)
        elif kind == 'release':
            self.release = 3 - self.release
            self.log(f'extractor release {self.release}')
        elif kind == 'reopen':
            self.log('reopen')
            self.close()
            self.open()
        elif kind == 'repair':
            self.log('repair every input and rerun')
            self.repair()
        else:
            return False
        return True


def run(rng, log, steps=6):
    """One random history of about `steps` steps that ends with every input repaired."""
    with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
        root, provenance = Path(directory), {}

        def extract(*, source_sha256, **_options):
            if source_sha256 not in provenance:
                provenance[source_sha256] = vision.provenance(Path(__file__).resolve().parents[1], source_sha256, {})
            return vision.unavailable(source_sha256, {**provenance[source_sha256], 'contract_hash': f'{history.release}' * 64},
                                      2000, 'stub')

        def clip(spec, _source, artifacts, **_options):
            stored = artifacts.put_bytes(spec.to_bytes(), 'video/mp4')
            return EvidenceClip(stored.sha256, stored.relative_path, stored.size_bytes, stored.media_type,
                                spec.start_ms, spec.end_ms)
        for name, value in {'extract_vision_candidate': extract, 'regenerate_clip': clip,
                            'AutomaticCandidateStream': SilentRecording, 'probe_duration_ms': lambda _path: 12_000,
                            'probe_readable_end_ms': lambda _path, **_options: 11_900}.items():
            stack.enter_context(mock.patch.object(workflow, name, value))
        history = History(root, rng, log)
        stack.callback(lambda: history.close())
        beginning = rng.choice(['new', 'new', 'new', 'new', 'unpublished', 'corrected', 'promoted', 'no baselines'])
        log(f'database: {beginning}')
        if beginning == 'new':
            history.analyze(rng.choice([['first.mp4'], ['first.mp4', 'second.mp4']]))
        else:
            history.begin_as_old_release(beginning)
        history.check()
        taken = 0
        while taken < steps:
            if history.step():
                history.check()
                taken += 1
        log('finally, repair every input and rerun')
        history.repair()


class PublicationSequenceTests(unittest.TestCase):
    def test_random_histories_keep_every_correction_and_report_only_verified_maps(self):
        check_seeds(run, [*range(7), 22, 73, 1999])


if __name__ == '__main__':
    main(run)
