"""Random maps, frame rates and reading faults: a kill score exists exactly when every planned sample was read."""
import unittest
from bisect import bisect_left
from types import SimpleNamespace

from backend.workflow import _broadcast_state_at
from tests.generated import check_seeds, main
from tests.test_reviewed_label_evaluation import kill, label, prediction
from tools.vision import _reviewed_kill_evaluation, _reviewed_label_kill_evaluation, _sampled_round_windows
from wayfinder.extraction.broadcast_signals import BroadcastState
from wayfinder.extraction.decode import DecodePlan
from wayfinder.extraction.vision import compress_coverage, timestamps
from wayfinder.game_state import reconstruct_game_state
from wayfinder.rounds import BroadcastInterval, RoundSignal, RoundSignalKind

RATES = (24000 / 1001, 24, 25, 30000 / 1001, 30, 50, 60000 / 1001, 60, 120)
CAP = 4_000
# How far a sample's frame may lie from its time, and how long after the last frame a container may end.
EDGE_MS, TAIL_MS = 21, 100
LIVE = BroadcastState.LIVE_OBSERVER_FEED


def random_map(rng, near_cap):
    """Rounds cut by replays and pauses, some without an outcome; `near_cap` moves the end to the sampling cap."""
    count = rng.randint(12, 24) if near_cap else rng.randint(1, 5)
    steps = rng.choice([1, 1, 2, 3])
    # Just under the cap at `steps` x 100 ms, so that the last Round can be stretched to it.
    typical = steps * CAP * 90 // count if near_cap else rng.choice([400, 3_000, 20_000])
    time = rng.choice([0, 0, rng.randint(1, 5_000)])
    broadcast, signals = [], []

    def show(state, length):
        nonlocal time
        broadcast.append(BroadcastInterval(time, time + length, state, 1.0))
        time += length
    for number in range(1, count + 1):
        if rng.random() < 0.3:
            show(rng.choice([BroadcastState.REPLAY, BroadcastState.HALFTIME, BroadcastState.UNKNOWN]), rng.randint(1, 4_000))
        start, length = time, max(60, int(typical * rng.uniform(0.5, 1.2)))
        cuts = sorted(rng.sample(range(1, length), rng.choice([0, 0, 1, 2, 4])))
        for left, right in zip([0, *cuts], [*cuts, length]):
            show(LIVE, right - left)
            if right != length:
                show(rng.choice([BroadcastState.REPLAY, BroadcastState.PAUSE_TIMEOUT, BroadcastState.REPLAY_TRANSITION]),
                     rng.choice([rng.randint(1, 90), rng.randint(100, 8_000)]))
        live_time = [value for row in broadcast if row.state == LIVE and row.start_ms >= start
                     for value in (row.start_ms, (row.start_ms + row.end_ms) // 2, row.end_ms - 1)]
        moments = sorted(rng.choice(live_time) for _ in range(3))
        signals += [RoundSignal(moments[0], RoundSignalKind.SETUP, 'reviewed', number, reviewed=True),
                    RoundSignal(moments[1], RoundSignalKind.LIVE_START, 'reviewed', number, reviewed=True)]
        if rng.random() < 0.9:
            signals.append(RoundSignal(moments[2], RoundSignalKind.ROUND_OUTCOME, 'reviewed', number, reviewed=True))
    state = reconstruct_game_state(tuple(broadcast), signals)
    if near_cap and state.live_owned_rounds and state.live_owned_rounds[-1].end_ms == time:
        step, wanted = steps * 100, CAP + rng.randint(-2, 3)
        missing = wanted - sum(len(range(left, right, step)) for pieces in live_pieces(state).values() for left, right in pieces)
        if missing > 0:
            broadcast[-1] = BroadcastInterval(broadcast[-1].start_ms, time + missing * step, LIVE, 1.0)
            state = reconstruct_game_state(tuple(broadcast), signals)
    return state


def live_pieces(state):
    return {row.number: [(part.start_ms, part.end_ms) for part in row.intervals if part.kind.value != 'pause']
            for row in state.live_owned_rounds}


def scorer_windows(state, last_frame):
    """What the scorer reads back from the rows the workflow stores for this game state."""
    rounds = [SimpleNamespace(id=row.number + 10, number=row.number, live_start_ms=row.live_start_ms,
                              resolution_ms=row.resolution_ms, metadata_json=row.to_dict()) for row in state.rounds]
    intervals = [SimpleNamespace(round_id=row.number + 10, start_ms=part.start_ms, end_ms=part.end_ms,
                                 broadcast_state=_broadcast_state_at(state.broadcast_intervals, part.start_ms))
                 for row in state.rounds for part in row.intervals]
    return _sampled_round_windows(rounds, intervals, last_frame)


class Scan:
    """What a detector read of one map, and which Rounds that fully measures."""

    def __init__(self, rng, log):
        self.rng, self.log = rng, log
        self.near_cap = rng.random() < 0.25
        self.state = random_map(rng, self.near_cap)
        self.pieces = live_pieces(self.state)
        self.fps = rng.choice([*RATES, rng.uniform(24, 144)])
        self.end = self.state.broadcast_intervals[-1].end_ms
        ending = rng.choice(['after', 'tail', 'tail', 'long'])
        until = {'after': self.end + 5_000, 'tail': self.end - 1, 'long': max(0, self.end - rng.randint(101, 3_000))}[ending]
        self.last_frame = round(int(until * self.fps / 1000) * 1000 / self.fps)
        self.planned = timestamps(self.state)
        log(f'{len(self.state.rounds)} Rounds, live pieces {self.pieces if not self.near_cap else "near the cap"}, '
            f'{len(self.planned)} samples, {self.fps:.3f} fps, last frame {self.last_frame} of {self.end}')
        self.readable = [time for time in self.planned if time <= self.last_frame]
        self.frame = {time: round(DecodePlan.requested([time]).frame_indices(self.fps)[0] * 1000 / self.fps)
                      for time in self.readable}
        self.reviewed = sorted(rng.sample(sorted(self.pieces), min(len(self.pieces), rng.choice([1, 1, 2]))))
        self.read = self.drop()
        self.frames = sorted({self.frame[time] for time in self.read})
        self.states = {time: 'visible' if self.owner(time) else 'non_live' for time in self.frames}
        self.spoil()

    def owner(self, time):
        return next(((number, piece) for number, pieces in self.pieces.items() for piece in pieces
                     if piece[0] <= time < piece[1]), None)

    def samples(self, number):
        return [time for time in self.planned if any(left <= time < right for left, right in self.pieces[number])]

    def near(self, times):
        """Mostly a time in a reviewed Round, sometimes any time."""
        inside = [time for time in times if (self.owner(time) or (None,))[0] in self.reviewed]
        return self.rng.choice(inside if inside and self.rng.random() < 0.7 else times)

    def drop(self):
        kind = self.rng.choice(['nothing'] * 5 + ['one', 'one', 'block', 'scattered', 'end'])
        times = self.readable
        if kind == 'nothing' or not times:
            return times
        at = times.index(self.near(times))
        lost = {'one': {times[at]}, 'block': set(times[at:at + self.rng.randint(2, 30)]), 'end': set(times[at:]),
                'scattered': set(self.rng.sample(times, max(1, len(times) // 50)))}[kind]
        self.log(f'drop {kind}: {sorted(lost)[:8]}')
        return [time for time in times if time not in lost]

    def spoil(self):
        if not self.frames or self.rng.random() < 0.6:
            return
        at, state = self.frames.index(self.near(self.frames)), self.rng.choice(['unreadable', 'unknown_layout', 'replay', 'non_live'])
        spoiled = self.frames[at:at + self.rng.choice([1, 1, 5])]
        self.log(f'{state}: {spoiled}')
        self.states.update(dict.fromkeys(spoiled, state))

    def coverage(self):
        return compress_coverage({'lane': 'killfeed', 'coverage': self.states[time], 'timestamp_ms': time, 'end_ms': time + 1,
                                  '_scope': self.owner(time)} for time in self.frames)

    def measured(self, number):
        """True when the Round's kills must be counted, False when they must not be, None at the documented edge."""
        if number not in self.pieces:
            return False
        verdict, read = True, set(self.read)
        for left, right in self.pieces[number]:
            inside = {self.states[time] for time in self.frames if left <= time < right}
            if inside - {'visible'}:
                return False
            if not inside:
                # The one frame of a very short piece can lie beside it, in live play that adjoins it.
                beside = [time for time in self.frames if left - EDGE_MS <= time < right + EDGE_MS]
                if 'visible' not in {self.states[time] for time in beside}:
                    return False
                verdict = None
            for time in (time for time in self.samples(number) if left <= time < right):
                if time in read:
                    frame = self.frame[time]
                    if not left <= frame < right and self.states[frame] not in {'visible', 'non_live', 'replay'}:
                        verdict = None
                    continue
                if time > self.last_frame and right <= self.last_frame + TAIL_MS:
                    continue
                at = bisect_left(self.frames, time)
                if min((abs(frame - time) for frame in self.frames[max(0, at - 1):at + 1]), default=EDGE_MS + 1) > EDGE_MS:
                    return False
                verdict = None
        return verdict

    def check_plan(self):
        """The detector plans a sample at the start of every live piece and at every step after it, by the smallest step within the cap."""
        gaps, tail = set(), 0
        for pieces in self.pieces.values():
            for left, right in pieces:
                inside = [time for time in self.planned if left <= time < right]
                assert inside and inside[0] == left, f'no sample at the start of {left, right}'
                gaps.update(after - before for before, after in zip(inside, inside[1:]))
                tail = max(tail, right - inside[-1])
        assert len(gaps) <= 1 and (not gaps or tail <= max(gaps)), f'steps {gaps}, a piece ends {tail} ms after its last sample'
        assert len(self.planned) <= CAP, len(self.planned)
        pieces = [piece for pieces in self.pieces.values() for piece in pieces]
        # Without a second sample anywhere, the step is at least the longest piece.
        finer = (max(gaps) if gaps else -(-max(right - left for left, right in pieces) // 100) * 100) - 100
        assert not finer or sum(len(range(*piece, finer)) for piece in pieces) > CAP, f'a step of {finer} ms fits the cap too'

    def kills(self):
        """Reviewed kills and detected ones, as (Round, time, killer); each has its own killer."""
        truth, found = [], []
        for number in self.reviewed:
            seen = [time for time in self.frames if self.states[time] == 'visible' and (self.owner(time) or (None,))[0] == number]
            for _ in range(self.rng.choice([0, 1, 1, 3]) if seen else 0):
                time, name = self.rng.choice(seen), f'player{len(truth) + len(found)}'
                left, right = self.owner(time)[1]
                if self.rng.random() < 0.9:
                    truth.append((number, min(max(left, time + self.rng.randint(-40, 40)), right - 1, self.last_frame), name))
                if self.rng.random() < 0.8:
                    found.append((number, time, name))
        return truth, found

    def check(self):
        self.check_plan()
        windows, plan = scorer_windows(self.state, self.last_frame)
        truth, found = self.kills()
        settings = {'coverage': self.coverage(), 'selected_map': ('series', 1), 'round_windows': windows, 'plan': plan}
        self.log(f'reviewed Rounds {self.reviewed}, kills {truth}, found {found}')
        predictions = [prediction(number, time, name, 'Bravo') for number, time, name in found]
        labels = label([kill(str(number), time, name) for number, time, name in truth], rounds=tuple(map(str, self.reviewed)))
        rows = [{'kind': 'kill', 'series_key': 'series', 'ordinal': 1, 'round_number': number, 'timestamp_ms': time,
                 'attributes': {'killer': name, 'victim': 'Bravo'}} for number, time, name in truth]
        by_label = _reviewed_label_kill_evaluation(predictions, labels, companion=None, **settings)[0]
        self.compare('labels', by_label, self.reviewed, truth, found)
        by_companion = _reviewed_kill_evaluation(predictions, rows, **settings)[0]
        if truth:
            self.compare('companion', by_companion, {number for number, *_ in truth + found}, truth, found)
        late = [number for number in self.reviewed for _left, right in self.pieces[number]
                if self.last_frame < right - 1 <= self.last_frame + TAIL_MS]
        if late:
            labels = label([kill(str(late[0]), self.last_frame + 1)], rounds=tuple(map(str, self.reviewed)))
            quality = _reviewed_label_kill_evaluation([], labels, companion=None, **settings)[0]
            assert 'f1' not in quality, f'a kill after the last frame was scored: {quality}'

    def compare(self, path, quality, measured, truth, found):
        verdicts = {self.measured(number) for number in measured}
        counted = 'prediction_count' in quality
        if False in verdicts:
            assert not counted and 'f1' not in quality, f'{path}: scored although not fully measured: {quality}'
        elif None not in verdicts:
            assert counted, f'{path}: withheld although fully measured: {quality["reason"]}'
        if counted:
            assert (quality['truth_count'], quality['prediction_count']) == (len(truth), len(found)), quality
            assert not truth or quality['true_positive'] == len(set(name for *_, name in truth) & set(name for *_, name in found)), quality


def run(rng, log):
    scan = Scan(rng, log)
    if scan.pieces:
        scan.check()


class KillfeedSamplingSequenceTests(unittest.TestCase):
    def test_a_random_scan_is_scored_exactly_when_every_planned_sample_was_read(self):
        check_seeds(run, [*range(150), 13203])


if __name__ == '__main__':
    main(run)
