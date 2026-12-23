"""Random maps, frame rates and reading faults: the plan samples every live moment, and the saved coverage hides no gap."""
import unittest
from bisect import bisect_left
from types import SimpleNamespace

from tests.generated import check_seeds, main
from wayfinder.extraction.broadcast_signals import BroadcastState
from wayfinder.extraction.decode import DecodePlan
from wayfinder.extraction.vision import compress_coverage, timestamps
from wayfinder.game_state import reconstruct_game_state
from wayfinder.rounds import BroadcastInterval, RoundSignal, RoundSignalKind

RATES = (24000 / 1001, 24, 25, 30000 / 1001, 30, 50, 60000 / 1001, 60, 120)
CAP = 4_000
# How far a sample's frame may lie from its time.
EDGE_MS = 21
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


class Scan:
    """What a detector read of one map, and the coverage that is saved for it."""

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

    def check_coverage(self):
        """Every picture that was read keeps its state, and no planned time without a picture near it counts as seen."""
        rows = self.coverage()
        for time in self.frames:
            states = [row['coverage'] for row in rows if row['timestamp_ms'] <= time < row['end_ms']]
            assert states == [self.states[time]], f'the picture at {time} was {self.states[time]}, saved as {states}'
        visible = [(row['timestamp_ms'], row['end_ms']) for row in rows if row['coverage'] == 'visible']
        for time in set(self.planned) - set(self.read):
            at = bisect_left(self.frames, time)
            if min((abs(frame - time) for frame in self.frames[max(0, at - 1):at + 1]), default=EDGE_MS + 1) > EDGE_MS:
                assert not any(start - EDGE_MS <= time < end + EDGE_MS for start, end in visible), f'{time} was not read, but counts as seen'


def run(rng, log):
    scan = Scan(rng, log)
    if scan.pieces:
        scan.check_plan()
        scan.check_coverage()


def game_state(windows):
    """The parts of a game state that the sampling plan reads, with one continuous live broadcast."""
    end = max(right for pieces in windows.values() for _left, right in pieces)
    return SimpleNamespace(
        sampled_rounds=[SimpleNamespace(intervals=[
            SimpleNamespace(start_ms=left, end_ms=right, kind=SimpleNamespace(value='live')) for left, right in pieces])
            for pieces in windows.values()],
        broadcast_intervals=[SimpleNamespace(start_ms=0, end_ms=end, state=BroadcastState.LIVE_OBSERVER_FEED)])


class SamplingPlanTests(unittest.TestCase):
    # Four Rounds of 100075 ms: 4004 samples at 100 ms, four more than the cap.
    CAPPED = {number: [(start, start + 18033), (start + 18033, start + 96225), (start + 96225, start + 100075)]
              for number, start in ((1, 0), (2, 110000), (3, 220000), (4, 330000))}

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


class KillfeedSamplingSequenceTests(unittest.TestCase):
    def test_a_random_scan_covers_every_live_moment_and_shows_its_gaps(self):
        check_seeds(run, [*range(150), 13203])


if __name__ == '__main__':
    main(run)
