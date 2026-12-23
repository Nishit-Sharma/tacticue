"""Random orders of analysis, failure, correction and damage never lose or misreport reviewed work."""
import contextlib
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sqlalchemy import delete, event, select

from backend import workflow
from backend.workflow import LocalWorkflowService, VisionExtractionResult
from tests.generated import check_seeds, main
from tests.test_end_to_end import _reviewed_manifest
from wayfinder.analysis.tactics import TacticalRound
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import (
    Artifact, Detection, GroundTruthCorrection, MapGame, Round, SourceEvidence, SourcePublication,
)
from wayfinder.extraction import vision
from wayfinder.extraction.clips import ClipSpec, EvidenceClip
from wayfinder.extraction.layout_recognition import Recognition
from wayfinder.extraction.observations import (
    CombatEvent, DetectedFact, DetectorVersion, ExtractedObservation, ObservationKind, TeamRole,
)
from wayfinder.review import ReviewService
from wayfinder.store import WayfinderStore

TEAM = 'Fnatic'
SERIES = 'vct-emea-2025-stage2-fnatic-giantx'
OLD_RELEASE = 0


class WorkerDied(BaseException):
    """Ends a run the way a killed process does: no handler marks its stages failed."""


class SilentRecording:
    """A recording whose automatic scan finds no map."""
    def __init__(self, *_args, **_options):
        self.summary = {'planned_frames': 0}

    def __iter__(self):
        return iter(())


def extraction(source, game, names, provenance):
    """An extractor result with one kill per name; the victim carries the name."""
    facts, seen = [], []
    for name, time in zip(names, (2500, 2700)):
        event = CombatEvent('Boaster', name, TeamRole.TARGET, TeamRole.OPPONENT, weapon='Vandal')
        facts.append(DetectedFact(name, source, time, ObservationKind.KILL, event, DetectorVersion('killfeed-roi', '1.0'),
                                  .98, 'killfeed', end_ms=time + 100))
        seen.append(ExtractedObservation(name, source, str(game), 1, 'Ascent', 'rev', ObservationKind.KILL, event, time, time + 100,
                                         ClipSpec('1', source, 2200, 3000), (name,), ('killfeed-roi@1.0',), .98, (), ()))
    coverage = {'timestamp_ms': 2000, 'end_ms': 2800, 'lane': 'killfeed', 'coverage': 'visible'}
    return VisionExtractionResult(tuple(facts), tuple(seen), (coverage,), provenance)


def victim(observation):
    """Whose death a kill in the report shows."""
    return observation['attributes'].get('vision_value', {}).get('victim') or observation['attributes'].get('victim')


class History:
    """One database driven through random steps, beside a plain record of what must be true of it."""

    def __init__(self, root, rng, log):
        self.root, self.rng, self.log = root, rng, log
        self.release = OLD_RELEASE + 1
        self.published = {}   # recording -> (Map Game ids, result path) the workflow last declared complete
        self.reader = {}      # recording -> extractor release of that result
        self.replaced = []    # published analyses with corrections that another analysis replaced
        self.salt = rng.randrange(4)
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

    def read_kills(self, name, release):
        """What one extractor release finds: up to two kills. The first is the same in every release, the second never."""
        return [f'{name[:-4]}-{number and release}-{number}'
                for number in range([1, 2, 0, 1][(len(name) + release + self.salt) % 4])]

    def alike(self, name, release):
        """One name for all releases that find the same kills in a recording. Whichever came first, its rows serve them all."""
        return min(other for other in (OLD_RELEASE, 1, 2) if self.read_kills(name, other) == self.read_kills(name, release))

    def kills(self, game):
        """The kills of the published analysis of a Map Game, each with the extractor release that read it."""
        name = self.maps()[game]
        return [(kill, self.alike(name, self.reader[name])) for kill in self.read_kills(name, self.reader[name])] if game in self.current_maps() else []

    def decisions(self, game):
        """Victims the report must show for a Map Game, and its published kills nobody has decided on."""
        shown, undecided = [], []
        stored = self.stored_kills(game)
        for name, release in self.kills(game):
            latest = {}
            for owner, kind, target, replacement in self.saved.values():
                if stored.get((kind, target)) == (name, release):
                    latest[kind] = replacement
            seen, fact = latest.get('observation'), latest.get('detection', {})
            if seen is None:
                undecided.append(name)
            elif 'reject' not in {seen['decision'], fact.get('decision')}:
                edited = seen.get('value_json') or fact.get('output_json')
                shown.append(edited['value']['victim'] if edited else name)
        return sorted(shown), undecided

    def stored_kills(self, game):
        """Every kill in the database, published or not: (correction kind, row id) -> (name, extractor release)."""
        name = self.maps()[game]

        def release(row):
            return self.alike(name, int(row.raw_sample.payload_json['provenance']['temporal_rule_versions']['release']))
        with self.store.session() as session:
            rows = [row for row in session.scalars(select(Detection))
                    if row.raw_sample.state_interval.round.map_game_id == game]
            return {**{('detection', row.id): (row.output_json['fact_id'], release(row)) for row in rows},
                    **{('observation', seen.id): (seen.value_json['extracted_observation_id'], release(row))
                       for row in rows for seen in row.observations}}

    def queue(self, game):
        """The kills the review page offers: (correction kind, row id) -> (name, review item key)."""
        items = [item for item in self.review.review_items(map_game_id=game, include_resolved=True)
                 if item.kind in {'vision_detection', 'vision_observation'}]
        return {(item.correction_kind, item.target_id): (
            (item.competing_facts[0]['original'].get('value_json') or {}).get('extracted_observation_id')
            or item.competing_facts[0]['original']['output_json']['fact_id'], item.key) for item in items}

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
        # Each recording shows its own match, because a map that two of them show would count once.
        manifest = json.loads(json.dumps(_reviewed_manifest(self.sha(name))).replace(SERIES, f'{SERIES}-{name[:-4]}'))
        if variant == 'other':
            manifest['observations'][0]['value'] = 'A Main->A Site'
        if variant == 'noted':
            manifest['unknowns'] = [*manifest.get('unknowns', []), 'a later note']
        path.write_text(json.dumps(manifest))

    def good_inputs(self, name):
        variant, (companion, release) = self.companions[name], self.basis.get(name, (None, None))
        found = name in self.maps().values()
        return not found or ({'noted': 'reviewed'}.get(variant, variant) == companion
                             and (self.alike(name, release) == self.alike(name, self.release) or not any(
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
        if games & self.corrected() and self.alike(name, self.reader.get(name, self.release)) != self.alike(name, self.release):
            self.replaced.append(f'{name}, reviewed on extractor release {self.reader[name]}, by release {self.release}')
        self.published[name] = (games, path)
        self.basis[name] = (self.basis.get(name, (None,))[0], self.release)
        self.reader[name] = self.release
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
            for source in self.service.batch(batch['id'])['sources']:
                name = Path(source['source']).name
                companion, release = self.basis.get(name, (None, None))
                if name not in expected and self.companions[name] == companion:
                    assert 'this recording has saved corrections' in source['error'], source
            self.unfinished -= {game for game, name in self.maps().items() if name in expected}
            self.withheld = self.withheld and not expected
        elif self.just_published:
            self.withheld = True
        return died

    def payload(self, game):
        offered = self.queue(game)
        if offered and self.rng.random() < 0.7:
            return self.kill_payload(game, *self.rng.choice(sorted(offered.items())))
        rounds = self.rounds(game)
        target = self.rng.choice(sorted(rounds.values()))
        side = {'correction_kind': 'side', 'target_id': target, 'replacement': {'side': self.rng.choice(['attack', 'defense'])}}
        opponent = {'correction_kind': 'identity', 'target_id': game,
                    'replacement': {'opponent': self.rng.choice(['NRG', 'Heretics'])}}
        value = {'map_game_id': game, 'author': 'analyst', 'reason': f'review {self.rng.random()}',
                 **(side if self.rng.random() < 0.8 else opponent)}
        return self.superseding(value)

    def kill_payload(self, game, target, offered, decision=None):
        """A decision on one kill of the review page."""
        (kind, row), (name, key) = target, offered
        replacement = {'decision': decision or self.rng.choice(['accept', 'accept', 'reject', 'edit'])}
        if replacement['decision'] == 'edit':
            replacement['value_json' if kind == 'observation' else 'output_json'] = {
                'value': {'killer': 'Boaster', 'victim': f'{name} edited {self.rng.random()}'}}
        return self.superseding({'map_game_id': game, 'author': 'analyst', 'reason': f'review {self.rng.random()}',
                                 'correction_kind': kind, 'target_id': row, 'replacement': replacement, 'review_item_key': key})

    def superseding(self, value):
        earlier = [key for key, row in self.saved.items()
                   if row[:3] == (value['map_game_id'], value['correction_kind'], value['target_id'])]
        return {**value, 'supersedes_id': max(earlier, default=None)}

    def refused(self, payload):
        """An edit outside a recording's verified result saves nothing."""
        before = self.stored_corrections()
        try:
            self.service.apply_correction(**payload)
        except ValueError as error:
            assert self.stored_corrections() == before, f'a refused edit was saved: {payload}'
            return str(error)
        raise AssertionError(f'an edit outside the published analysis was accepted: {payload}')

    def record_saved(self, payload):
        added = self.stored_corrections().keys() - self.saved.keys()
        assert len(added) <= 1, added
        for key in added:
            self.saved[key] = (payload['map_game_id'], payload['correction_kind'], payload['target_id'], payload['replacement'])

    def edit(self, game, action=None, at=0, payload=None):
        payload = payload or self.payload(game)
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
                    assert not self.review.readiness(game).ready, f'Map Game {game} is ready before its report is rebuilt'
            else:
                self.unfinished.discard(game)
                self.withheld = not self.corrected() <= self.current_maps()
        self.record_saved(payload)
        self.forget_repaired()

    def edit_during(self, names, at):
        """Another analyst's edit is saved in the middle of a run and rebuilds the report at once or after it."""
        saved, at_once = [], self.rng.random() < 0.5

        def save():
            game = self.rng.choice(sorted(self.current_maps()) or [None])
            if game is not None:
                saved.append(self.payload(game))
                self.log(f'  meanwhile {saved[0]["correction_kind"]} of {saved[0]["target_id"]} becomes {saved[0]["replacement"]}')
                try:
                    (self.service if at_once else self.review).apply_correction(**saved[0])
                except ValueError:
                    # Without published baselines, a second extraction leaves nothing settled to edit from.
                    assert self.maps()[game] in self.unbound or self.altered, 'an edit during a run was refused'
                    if self.stored_corrections() == self.saved:
                        saved.clear()
                    else:
                        # The edit was saved, but an altered file stopped its rebuild.
                        assert self.altered, 'a refused edit was saved'
                        self.unfinished.add(game)
                        self.record_saved(saved[0])
                else:
                    if not at_once:
                        self.unfinished.add(game)
                    self.record_saved(saved[0])
                    self.withheld = self.withheld or at_once and not self.corrected() <= self.current_maps()
        self.analyze(names, save, at)
        if saved and not at_once:
            try:
                self.service.apply_correction(**saved[0])
            except (RuntimeError, ValueError):
                if not self.altered:
                    raise
            else:
                self.unfinished.discard(saved[0]['map_game_id'])
                self.withheld = not self.corrected() <= self.current_maps()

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
        """With good inputs and the current extractor, a rerun and a review of every open kill finish the report."""
        self.restore()
        for name in sorted(self.companions):
            self.set_companion(name, self.basis.get(name, (None,))[0] or 'reviewed')
        self.analyze(sorted(self.companions))
        # Corrections made before publications existed cannot be carried to another extractor; the report says so.
        lost = {game for game, name in self.maps().items() if game in self.corrected() and name not in self.published}
        assert self.current_maps() == set(self.maps()) - lost, 'a rerun with good inputs left a Map Game unpublished'
        self.check()
        for game in sorted(self.current_maps()):
            offered = self.queue(game)
            for name in self.decisions(game)[1]:
                target = next(row for row, (found, _key) in offered.items() if found == name and row[0] == 'observation')
                self.edit(game, payload=self.kill_payload(game, target, offered[target]))
        for game in sorted(self.unfinished & self.current_maps()):
            self.edit(game)
        # Known limit: a rerun refused after an extractor update does not rebuild a withheld report, but any edit does.
        if self.withheld and self.current_maps():
            self.edit(min(self.current_maps()))
        self.check()
        if self.corrected() - lost:
            ready = {row.map_game_id for row in self.review.readiness_many() if row.ready}
            assert ready == self.current_maps(), f'after every rerun and review only {sorted(ready)} are ready'
            shown = {int(row['map_game_id']) for row in self.report()['round_explorer']['rounds']}
            assert shown == self.current_maps(), f'the report after every rerun shows only Map Games {sorted(shown)}'

    # What must hold after every step.

    def report(self):
        return self.service.dossier(target_team=TEAM, meta_window_id=self.window)

    def check(self):
        assert self.stored_corrections() == self.saved, f'saved {self.saved}, stored {self.stored_corrections()}'
        assert not self.replaced, f'a corrected analysis was replaced: {self.replaced}'
        current, maps = self.current_maps(), self.maps()
        ready = {row.map_game_id for row in self.review.readiness_many() if row.ready}
        reviewed = {game for game in current if not self.decisions(game)[1]}
        assert ready <= reviewed, f'ready {sorted(ready)}, but only {sorted(reviewed)} are published with every kill reviewed'
        if not self.altered and not self.unfinished:
            assert ready == reviewed, f'ready {sorted(ready)}, but {sorted(reviewed)} are reviewed: {self.review.readiness_many()}'
        polled = {row['id'] for row in self.service.batch(self.batch_id)['map_games'] if row['ready']}
        assert polled <= ready, f'the batch calls {sorted(polled)} ready, the review {sorted(ready)}'
        for game in maps:
            self.check_queue(game, current)
        self.check_report(current, maps)

    def check_queue(self, game, current):
        """The review page offers exactly the kills of the published analysis, and no other kill can be decided on."""
        offered, stored, published = self.queue(game), self.stored_kills(game), self.kills(game)
        expected = {row: kill[0] for row, kill in stored.items() if kill in published}
        if self.maps()[game] not in self.unbound or offered:
            assert {row: name for row, (name, _key) in offered.items()} == expected, (
                f'Map Game {game} offers {offered}, published {expected}')
        if game not in current:
            self.refused(self.payload(game))
        for row, kill in stored.items():
            if kill not in published:
                message = self.refused(self.kill_payload(game, row, (kill[0], None), 'accept'))
                assert game not in current or 'reload' in message or 'rerun' in message, message

    def check_report(self, current, maps):
        report = self.report()
        shown, kills = {}, {}
        for row in report['round_explorer']['rounds']:
            shown.setdefault(int(row['map_game_id']), {})[row['round_number']] = row['side']
            kills.setdefault(int(row['map_game_id']), []).extend(victim(seen) for seen in row['observations'] if seen['kind'] == 'combat')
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
            for game in shown.keys() & current:
                assert sorted(kills[game]) == self.decisions(game)[0], (
                    f'Map Game {game} shows kills {kills[game]}, reviewed {self.decisions(game)}')
        open_kills = any(self.decisions(game)[1] for game in current)
        if not self.altered and not self.unfinished and not self.withheld and not open_kills and self.corrected() & current:
            assert self.corrected() & current <= shown.keys(), f'the finished report {report["unknowns"]} shows only {sorted(shown)}'

    def other_release(self):
        """Update the app, or go back to the version before."""
        self.release = 3 - self.release

    # The generator.

    def step(self, depth=0):
        rng, names = self.rng, sorted(self.companions)
        some = rng.sample(names, rng.choice([1, 1, 2]))
        kind = rng.choices(['analyze', 'fail', 'die', 'edit', 'edit fails', 'edit during', 'alter result', 'alter any',
                            'restore', 'companion', 'release', 'reopen', 'repair'],
                           [6, 5, 3, 24 if depth else 8, 2, 7, 4, 1, 4 if self.altered else 0, 4, 2, 1, 1])[0]
        at, current = rng.randint(1, 24), sorted(self.current_maps())
        during = rng.randint(1, 24 * len(some))

        if kind in {'fail', 'die', 'edit during'} and rng.random() < 0.6:
            # The app was updated since: a published recording gets a second, still unpublished set of kills.
            self.other_release()
            self.log(f'extractor release {self.release}')
            corrected = {name for game, name in self.maps().items() if game in self.corrected()}
            waiting = sorted(self.published.keys() - corrected)
            if waiting:
                some = [rng.choice(waiting), *rng.sample(names, rng.choice([0, 0, 1]))]
                some, at, during = list(dict.fromkeys(some)), rng.randint(4, 24), rng.randint(1, 24)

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
            self.log(f'analyze {some}, edit at write {during}')
            self.edit_during(some, during)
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
            self.other_release()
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


@contextlib.contextmanager
def opened(rng, log):
    """A History whose recordings and extractor are imitated."""
    with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
        root, provenance = Path(directory), {}

        def extract(*, source_sha256, game_id, layout_path=None, **_options):
            if source_sha256 not in provenance:
                repository = Path(__file__).resolve().parents[1]
                provenance[source_sha256] = vision.provenance(
                    source_sha256, {}, layout_path or vision._layout_path(repository, source_sha256))
            return extraction(source_sha256, game_id, history.read_kills(history.maps()[game_id], history.release),
                              {**provenance[source_sha256], 'temporal_rule_versions': {'release': str(history.release)}})

        def clip(spec, _source, artifacts, **_options):
            stored = artifacts.put_bytes(spec.to_bytes(), 'video/mp4')
            return EvidenceClip(stored.sha256, stored.relative_path, stored.size_bytes, stored.media_type,
                                spec.start_ms, spec.end_ms)
        for name, value in {'extract_vision_candidate': extract, 'regenerate_clip': clip,
                            'AutomaticCandidateStream': SilentRecording,
                            'recognize_layout': lambda _path, **_options: Recognition(None, 1920, 1080),
                            'probe_duration_ms': lambda _path: 12_000,
                            'probe_readable_end_ms': lambda _path, **_options: 11_900}.items():
            stack.enter_context(mock.patch.object(workflow, name, value))
        history = History(root, rng, log)
        stack.callback(lambda: history.close())
        yield history


def run(rng, log, steps=6):
    """One random history of about `steps` steps that ends with every input repaired."""
    with opened(rng, log) as history:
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
    # Three tests, so that they can run at the same time.
    def test_random_histories_keep_every_correction_and_report_only_verified_maps(self):
        check_seeds(run, range(4))

    def test_more_random_histories_keep_every_correction_and_report_only_verified_maps(self):
        check_seeds(run, (4, 5, 12))

    def test_histories_that_once_failed_keep_every_correction_and_report_only_verified_maps(self):
        check_seeds(run, (30, 260, 532))

    def test_a_kill_accepted_after_returning_to_an_earlier_analysis_stays_in_the_report(self):
        """Two analyses read the same kill, so the database has it twice."""
        def fail():
            raise RuntimeError('stopped')

        # The second analysis finishes, or stops after its kills are saved.
        for action in (None, fail):
            with self.subTest(second_analysis_stops=bool(action)), opened(random.Random(0), lambda _step: None) as history:
                history.read_kills = lambda _name, release: ['same-kill', 'other-kill'][:release]
                history.set_companion('first.mp4', 'reviewed')
                history.analyze(['first.mp4'])
                history.other_release()
                history.analyze(['first.mp4'], action, 13)
                self.assertEqual(history.reader['first.mp4'], 1 if action else 2)
                history.other_release()
                history.analyze(['first.mp4'])
                history.check()
                self.assertEqual(sorted(history.stored_kills(1).values()), [('other-kill', 2), ('other-kill', 2), (
                    'same-kill', 1), ('same-kill', 1), ('same-kill', 2), ('same-kill', 2)])
                for target, offered in sorted(history.queue(1).items()):
                    history.edit(1, payload=history.kill_payload(1, target, offered, 'accept'))
                    history.check()
                self.assertEqual(history.decisions(1), (['same-kill'], []))


if __name__ == '__main__':
    main(run)
