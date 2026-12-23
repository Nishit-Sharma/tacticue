"""Random rounds, drawn as pictures and read through the real reader, tracker and second look.

Every kill must be reported once, in its round and at its time, or the report must say why it is not.
Longer runs: python -m tests.test_killfeed_generated FIRST_SEED SECONDS
"""
import random
import sys
import time
import unittest
from dataclasses import dataclass, field

from tests.test_killfeed_onset import Scene
from tests.test_killfeed_round_window import game_state
from wayfinder.extraction import TeamRole
from wayfinder.extraction.killfeed import RosterPlayer


# 20005: a revived player dies to the same opponent again, and the feed freezes on that row.
SEEDS = (*range(10), 20_005)
SETUP_MS = 2_000
# Rows stay up for 4.8 to 5.0 seconds, and the earliest replayed row came 5.0 seconds after an outcome.
LIFE_MS, FIRST_REPLAY_MS = 4_900, 5_000
# The feed is sampled for the second look ten times a second.
NEAR_MS = 100
PLAYERS = {
    name: RosterPlayer(name, role, agent)
    for name, role, agent in (
        ("Bo", TeamRole.TARGET, "KAY/O"), ("Quentin", TeamRole.TARGET, "Sage"), ("Vex", TeamRole.TARGET, "Jett"),
        ("Marlow", TeamRole.TARGET, "Sova"), ("Tiko", TeamRole.TARGET, "Omen"),
        ("Zed", TeamRole.OPPONENT, "KAY/O"), ("Harrow", TeamRole.OPPONENT, "Clove"),
        ("Ina", TeamRole.OPPONENT, "Raze"), ("Dorset", TeamRole.OPPONENT, "Viper"), ("Lumi", TeamRole.OPPONENT, "Fade"),
    )
}


@dataclass
class Match:
    seed: int
    times: tuple
    end_ms: int
    from_ms: int
    step_ms: int
    kills: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    replays: list = field(default_factory=list)
    failed: set = field(default_factory=set)
    missed: set = field(default_factory=set)
    flashes: list = field(default_factory=list)

    @property
    def samples(self):
        return range(self.from_ms, self.end_ms, self.step_ms)

    def __str__(self):
        steps = [
            f"seed {self.seed}: samples every {self.step_ms} ms from {self.from_ms}, rounds {self.times}, end {self.end_ms}",
            *(f"kill in round {number}: {killer} > {victim} at {start}" for number, killer, victim, start in self.kills),
            *(f"row {row}" for row in self.rows),
            *(f"replay row {row}" for row in self.replays),
            f"failed reads {sorted(self.failed)}",
            f"missed names {sorted((ms, row[0], row[1]) for row, ms in self.missed)}",
            f"flashes {self.flashes}",
        ]
        return "\n".join(steps)


def returns_after(rng, victim):
    """Milliseconds until a dead player is back, or None when nobody can bring them back."""

    if victim.agent == "Clove":
        return rng.randrange(1_200, 4_000)
    if victim.team_role == TeamRole.TARGET and victim.agent != "Sage":
        return rng.randrange(3_000, 7_000)
    return None


def generate(seed):
    rng = random.Random(seed)
    live = SETUP_MS + rng.randrange(4_000, 7_000)
    outcome = live + rng.randrange(9_000, 16_000)
    setup = outcome + rng.choice((7_000, rng.randrange(7_000, 10_000)))
    next_live = setup + rng.randrange(6_000, 9_000)
    last = next_live + rng.randrange(6_000, 12_000)
    match = Match(seed, (live, outcome, setup, next_live, last), last + 9_000,
                  SETUP_MS + rng.randrange(800), rng.choice((400, 800, 800)))
    for number, first_ms, outcome_ms in ((1, live, outcome), (2, next_live, last)):
        play(rng, match, number, first_ms, outcome_ms)
    if rng.random() < 0.3:
        # After the last round the feed can freeze.
        still = [row for row in match.rows if row[3] > last + 1_000]
        if len(still) <= 6 and not any(row[2] >= last for row in match.replays):
            match.rows = [row[:3] + (match.end_ms,) + row[4:] if row in still else row for row in match.rows]
    spoil(rng, match)
    return match


def play(rng, match, number, first_ms, outcome_ms):
    back = {name: 0 for name in PLAYERS}
    repeat, mine, returned = None, [], set()
    now = first_ms + rng.randrange(0, 2_500)
    limit = outcome_ms + rng.choice((0, 2_900, 6_900))
    while now <= limit:
        alive = [name for name, since in back.items() if since is not None and since <= now]
        if repeat and repeat[1] in alive and repeat[0] in alive and rng.random() < 0.6:
            killer, victim = repeat
        else:
            victim = rng.choice(alive)
            foes = [name for name in alive if PLAYERS[name].team_role != PLAYERS[victim].team_role]
            if not foes:
                break
            killer = rng.choice(foes)
        if sum(row[3] > now for row in match.rows) >= 5:
            now += 600
            continue
        readable = now + rng.choice((0, 0, 0, rng.randrange(0, 2_500)))
        knocked = PLAYERS[victim].agent == "KAY/O" and rng.random() < 0.7
        match.rows.append((killer, victim, now, now + LIFE_MS, readable, *(("knockdown",) if knocked else ())))
        if knocked:
            # He is finished or revived a little later, by the same opponent or another one.
            back[victim] = now + rng.randrange(900, 4_000)
            repeat = (killer, victim)
        else:
            mine.append((number, killer, victim, now))
            wait = returns_after(rng, PLAYERS[victim]) if rng.random() < 0.6 else None
            if victim in returned:
                # An ultimate brings a player back, and nobody has two of those in one round.
                wait = None
            elif wait is not None:
                returned.add(victim)
            back[victim] = None if wait is None else now + wait
            repeat = (killer, victim) if wait is not None else None
        now += rng.choice((rng.randrange(0, 600), rng.randrange(600, 2_500), rng.randrange(2_500, 6_000)))
        if repeat and rng.random() < 0.6:
            now = max(now, back[repeat[1]])
    match.kills += mine
    if mine and rng.random() < 0.7:
        replay(rng, match, mine, outcome_ms)


def replay(rng, match, mine, outcome_ms):
    """Cut to a part of the round, whose rows come back with their own spacing, and cut back."""

    first = rng.choice(mine)[3] - rng.randrange(0, 1_500)
    start = max(outcome_ms + FIRST_REPLAY_MS, max(row[2] for row in match.rows) + 800) + rng.randrange(0, 4_000)
    # The broadcast is back before the barriers drop; the app allows for a live start marked 2 seconds late.
    back_ms = match.times[3] - 2_000 if mine[0][0] == 1 else match.end_ms
    end = min(start + rng.randrange(1_500, 7_000), back_ms)
    if end <= start:
        return
    shown = [row for row in match.rows if row[3] > first and row[2] < first + end - start]
    match.rows = [row[:3] + (min(row[3], start),) + row[4:] for row in match.rows]
    for row in shown:
        moved = start - first
        match.replays.append((*row[:2], max(start, row[2] + moved), min(end, row[3] + moved), 0, *row[5:]))


def spoil(rng, match):
    """Fail some reads, miss some names and flash some frames, but leave each row one good read."""

    if rng.random() < 0.5:
        for _ in range(rng.randrange(1, 4)):
            start = rng.randrange(match.from_ms, match.end_ms)
            match.failed |= {ms for ms in match.samples if start <= ms < start + rng.randrange(100, 1_800)}
    miss = rng.choice((0, 0.1, 0.3))
    for index, row in enumerate(match.rows):
        seen = [ms for ms in match.samples if max(row[2], row[4]) <= ms < row[3] and ms not in match.failed]
        if not seen:
            row = match.rows[index] = (*row[:4], 0, *row[5:])
            continue
        missed = [ms for ms in seen if rng.random() < miss]
        match.missed |= {(row, ms) for ms in missed if len(missed) < len(seen)}
    if rng.random() < 0.3:
        start = rng.randrange(match.from_ms, match.end_ms)
        match.flashes.append((start, start + 200))


def problems(match):
    """Read the match and return what the report gets wrong without saying so."""

    scene = Scene(
        *sorted(match.rows + match.replays, key=lambda row: row[2]), players=PLAYERS,
        state=game_state(match.times, match.end_ms), from_ms=match.from_ms, until_ms=match.end_ms,
        step_ms=match.step_ms, failed=match.failed, missed=match.missed, spoiled=match.flashes,
    )
    scene.starts()
    left = [(row.round_number, row.value.killer, row.value.victim, row.start_ms) for row in scene.kill_rows]
    wrong = []
    for kill in sorted(match.kills, key=lambda row: row[3]):
        near = NEAR_MS + (200 if match.flashes else 0)
        found = next((row for row in left if row[:3] == kill[:3] and abs(row[3] - kill[3]) <= near), None)
        if found:
            left.remove(found)
        elif not said(match, scene.unknowns, kill):
            wrong.append(f"kill {kill} is missing or at another time")
    return wrong + [f"{row} is not a kill" for row in left]


def said(match, unknowns, kill):
    number, killer, victim, start = kill
    if any(f"round {number}:" in row and f"{killer} killing {victim} at" in row for row in unknowns):
        return True
    # A row that first shows while reads fail cannot be told from an older one; the gap is named instead.
    row = next(row for row in match.rows if row[:3] == (killer, victim, start) and len(row) == 5)
    good = next(ms for ms in match.samples
                if max(start, row[4]) <= ms < row[3] and ms not in match.failed and (row, ms) not in match.missed)
    gap = any(ms in match.failed for ms in match.samples if start <= ms <= good)
    return gap and any("text recognition failed" in row for row in unknowns)


class GeneratedKillfeedTests(unittest.TestCase):
    # Two tests, so that they can run at the same time.
    def test_every_kill_is_reported_once_at_its_time_or_named(self):
        self.check(SEEDS[::2])

    def test_every_kill_of_the_other_seeds_is_reported_once_at_its_time_or_named(self):
        self.check(SEEDS[1::2])

    def check(self, seeds):
        for seed in seeds:
            match = generate(seed)
            wrong = problems(match)
            if wrong:
                self.fail("\n".join((*wrong, str(match))))


if __name__ == "__main__":
    first, seconds = int(sys.argv[1]), float(sys.argv[2])
    seed, bad, kills, stop = first, 0, 0, time.monotonic() + seconds
    while time.monotonic() < stop:
        match = generate(seed)
        kills += len(match.kills)
        if wrong := problems(match):
            bad += 1
            print("\n".join((*wrong, str(match), "")), flush=True)
        seed += 1
    print(f"seeds {first} to {seed - 1}: {seed - first} matches, {kills} kills, {bad} matches with problems")
    sys.exit(bool(bad))
