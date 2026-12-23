"""Made up broadcasts with trouble in them: every fact about the Spike must be right or unknown.

Only the video is made up. The pictures to read, the app's own Rounds and the facts come from the real code.
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest import mock

from wayfinder.extraction import spike
from wayfinder.extraction.hud import HUDSignal
from wayfinder.extraction.killfeed import RosterPlayer, TeamRole
from wayfinder.extraction.spike import SpikeReading
from wayfinder.game_state import reconstruct_game_state
from wayfinder.scoreboard_rounds import edge_timestamps, read_timeline


SITES = {"A": (350.0, 160.0), "B": (110.0, 140.0)}
PLAYERS = (RosterPlayer("Zed", TeamRole.TARGET), RosterPlayer("Boaster", TeamRole.TARGET),
           RosterPlayer("Marteen", TeamRole.OPPONENT))
# Not here: a recording that leaves out a few seconds just before a Round's end, which nothing in it shows.
TROUBLES = ("none", "replay over a plant", "replay", "board away", "clock not read", "clock misread", "end moved",
            "no end", "no winner", "a round left out")
NO_LABEL, SCORE_OF_NOW = "replay over a plant, its round label not read", "replay after an explosion, under the score of now"
CUT = "a cut over the plant"
# Numbers of worlds in which the replay gives a wrong fact as soon as the rule against it is gone.
REPLAYS = {"replay over a plant": (9_000_002, 9_000_019, 9_000_036), NO_LABEL: (9_000_002, 9_000_019, 9_000_036, 9_000_175),
           SCORE_OF_NOW: (9_000_000, 9_000_001, 9_000_002)}


@dataclass
class TrueRound:
    number: int
    buy: int
    live: int
    over: int
    scored: int
    ending: str
    attackers_won: bool
    score: tuple[int, int]
    plant: int | None = None
    site: str | None = None
    planter: str | None = None
    # How long the Spike takes to slide in, and how long it stays after a win by elimination.
    slides_ms: int = 0
    stays_ms: int = 0


def true_rounds(rng):
    rounds, buy, score = [], 5_000, (3, 2)
    for number in (6, 7, 8):
        live, plant = buy + 30_000, None
        if rng.random() < 0.7:
            plant = live + rng.choice((rng.randrange(12_000, 99_800), rng.randrange(80_000, 99_800)))
            ending = rng.choice(("elimination", "defuse", "detonation"))
            over = plant + (45_000 if ending == "detonation" else rng.randrange(7_200, 45_000) if ending == "defuse"
                            else rng.choice((rng.randrange(200, 43_500), rng.randrange(200, 3_000))))
            won = ending != "defuse"
        else:
            ending, won = rng.choice((("elimination", True), ("elimination", False), ("time", False)))
            over = live + (100_000 if ending == "time" else rng.randrange(10_000, 99_600))
        rounds.append(TrueRound(
            number, buy, live, over, over + rng.choice((0, 0, rng.randrange(1_000))), ending, won, score, plant,
            plant and rng.choice("AB"), plant and rng.choice(("Zed", "Boaster")), rng.choice((0, 200, 600, 1_000)),
            rng.randrange(2_000, 6_500)))
        score, buy = (score[0] + won, score[1] + (not won)), over + 7_000
    return rounds


class World:
    def __init__(self, number, trouble):
        self.rng = rng = random.Random(number)
        self.rounds, self.trouble = true_rounds(rng), trouble
        self.end_ms = self.rounds[-1].over + 9_000
        self.clocks_known = 0
        # Where the recording leaves something out, and how much.
        self.cut = 0, 0
        self.away, self.lag_ms, self.unread, self.misread = (0, 0), 0, (0, 0), {}
        row = rng.choice([one for one in self.rounds if one.plant] or self.rounds)
        near = rng.choice((row.over, row.scored, row.plant or row.over)) + rng.randrange(-6_000, 6_000)
        if trouble in ("replay over a plant", NO_LABEL):
            near = (row.plant or row.over) - rng.randrange(6_000)
            self.away = near, (row.plant or row.over) + rng.randrange(500, 6_000)
        elif trouble in ("replay", "board away"):
            self.away = near, near + rng.randrange(1_000, 12_000)
        elif trouble == "clock not read":
            self.unread = near, near + rng.randrange(400, 4_000)
        elif trouble == "clock misread":
            self.misread[near // 1_000 * 1_000] = float(rng.randrange(100))
        elif trouble == CUT and row.plant:
            left_out_ms = rng.randrange(2_000, 40_000)
            self.cut = row.plant - rng.randrange(1, left_out_ms), left_out_ms
            self.end_ms -= left_out_ms
        if trouble.startswith("replay"):
            self.lag_ms = rng.randrange(2_000, 15_000)
        if trouble == SCORE_OF_NOW:
            row = next((one for one in self.rounds if one.ending == "detonation"), row)
            near = row.over + rng.randrange(1_000, 5_000)
            self.away = near, near + rng.randrange(1_500, 7_000)
            self.lag_ms = near - row.over + rng.randrange(1_000, 12_000)

    def played(self, at_ms):
        """The moment of the match that the recording shows at this time."""

        return at_ms + self.cut[1] * (at_ms >= self.cut[0])

    def round_at(self, time_ms):
        return next((row for row in reversed(self.rounds) if row.buy <= time_ms), self.rounds[0])

    def clock(self, time_ms):
        row = self.round_at(time_ms)
        since_ms = time_ms - row.over
        if time_ms < row.live:
            return "running", float((row.live - time_ms) // 1_000)
        if row.plant and time_ms >= row.plant and since_ms < (row.stays_ms if row.ending == "elimination" else 0):
            return ("spike", None) if time_ms >= row.plant + row.slides_ms else (None, None)
        if since_ms < 0:
            left_ms = row.live + 100_000 - time_ms
            return ("running", float(left_ms // 1_000)) if left_ms >= 15_000 else ("low", left_ms / 1_000)
        if row.ending == "defuse":
            return "stopped", (row.plant + 45_000 - row.over) / 1_000
        if row.ending == "detonation" and since_ms < 300:
            return None, None
        return "running", float(max(0, 6_999 - since_ms) // 1_000)

    def reading(self, at_ms):
        away = self.away[0] <= at_ms < self.away[1]
        if away and not self.lag_ms:
            return SpikeReading(at_ms)
        time_ms = self.played(at_ms) - self.lag_ms * away
        row, (clock, seconds) = self.round_at(time_ms), self.clock(time_ms)
        if clock != "spike" and self.unread[0] <= at_ms < self.unread[1]:
            clock = seconds = None
        if seconds is not None:
            seconds = self.misread.get(at_ms, seconds)
        read = SpikeReading(at_ms, clock, seconds)
        if clock == "spike":
            x, y = SITES[row.site]
            read = replace(read, spike_at=((x - 20, y + 20),), sites=SITES)
        if row.plant and row.plant - 3_900 <= time_ms < row.plant:
            read = replace(read, doing="planting", banner=f"TIG {row.planter} PLANTING",
                           filled=1 - (row.plant - time_ms) / 4_000)
        if row.buy + 1_500 < time_ms < row.live and row is not self.rounds[0]:
            last = self.rounds[self.rounds.index(row) - 1]
            read = replace(read, past=last.ending, past_attackers_won=last.attackers_won)
        return read

    def board(self, at_ms):
        if self.away[0] <= at_ms < self.away[1] and self.trouble != SCORE_OF_NOW:
            return HUDSignal(at_ms, overlay_present=None if self.trouble == NO_LABEL else False)
        row, read = self.round_at(self.played(at_ms)), self.reading(at_ms)
        won = self.played(at_ms) >= row.scored
        return HUDSignal(
            at_ms, overlay_present=True, timer_seconds=int(read.seconds) if read.clock == "running" else None,
            left_score=row.score[0] + (won and row.attackers_won),
            right_score=row.score[1] + (won and not row.attackers_won), round_number=row.number,
            left_team_name="TIG", right_team_name="OTH", left_team_color="red", right_team_color="green", confidence=0.85)

    def scoreboard(self):
        rows = [self.board(at_ms) for at_ms in range(0, self.end_ms, 1_000)]
        return tuple(sorted([*rows, *map(self.board, edge_timestamps(rows))], key=lambda row: row.timestamp_ms))

    def saved_rounds(self, scoreboard):
        line = read_timeline(
            scoreboard, start_ms=0, end_ms=self.end_ms + 1, side_colors={"attack": "red", "defense": "green"},
            resolve_team=lambda name: name, match_teams={"TIG", "OTH"}, target="TIG")
        rounds = reconstruct_game_state(line.intervals, line.signals, gaps=line.gaps).rounds if line.signals else ()
        moved_ms = self.rng.randrange(-1_200, 1_200)
        change = {
            "end moved": lambda row: {"resolution_ms": row.resolution_ms and row.resolution_ms + moved_ms},
            "no end": lambda row: {"resolution_ms": None}, "no winner": lambda row: {"winner": None},
        }.get(self.trouble, lambda row: {})
        return [replace(row, **change(row)) for row in rounds
                if not (self.trouble == "a round left out" and row.number == 7)]

    def facts(self, bar=True):
        def visit(_source, plan, visitor, **_):
            for time_ms in plan.timestamps_ms:
                visitor(SimpleNamespace(timestamp_ms=time_ms))

        scoreboard = self.scoreboard()
        with mock.patch.object(spike, "visit_selective", visit), mock.patch.object(
                spike.SpikeReader, "read", lambda _self, _picture, time_ms: self.reading(time_ms)):
            readings = spike.read_spikes("x", source_sha256="x", layout_id="vct-scoreboard-2025-league",
                                         scoreboard=scoreboard, ocr=lambda *_: ())
        if not bar:
            readings = replace(readings, readings=tuple(
                replace(row, past=None, past_attackers_won=None) for row in readings.readings))
        return spike.facts(readings, self.saved_rounds(scoreboard), PLAYERS, target="TIG", site_count=2)

    def compare(self, bar=True):
        """How many facts are known, and every known one that is wrong, as (round, fact, said, true)."""

        known, wrong = 0, []
        for fact in self.facts(bar):
            row = next(row for row in self.rounds if row.number == fact.number)
            for name, true in (("planted", row.plant is not None), ("plant_ms", row.plant), ("site", row.site),
                               ("planter", row.planter), ("ending", row.ending)):
                said = getattr(fact, name).value
                known += said is not None
                right = said == true or name == "plant_ms" and None not in (said, true) and abs(said - true) <= 1_300
                if said is not None and not right:
                    wrong.append((fact.number, name, said, true))
            if fact.left_ms is not None:
                self.clocks_known += 1
                true = row.plant and row.live + 100_000 - row.plant
                if true is None or abs(fact.left_ms - true) > 1_000:
                    wrong.append((fact.number, "left_ms", fact.left_ms, true))
        return known, wrong


class SpikeWorldsTest(unittest.TestCase):
    def test_every_fact_is_right_or_unknown(self):
        known = clocks_known = 0
        for number in range(1_300, 1_450):
            trouble = TROUBLES[number % len(TROUBLES)]
            with self.subTest(number=number, trouble=trouble):
                world = World(number, trouble)
                found, wrong = world.compare()
                known += found
                clocks_known += world.clocks_known
                self.assertEqual([], wrong)
        # Saying nothing would be right as well.
        self.assertGreater(known, 1_500)
        self.assertGreater(clocks_known, 200)

    def test_a_replay_gives_no_wrong_fact(self):
        for trouble, numbers in REPLAYS.items():
            for number in numbers:
                # The bar of past rounds, when it was read, corrects some of these.
                with self.subTest(number=number, trouble=trouble):
                    self.assertEqual([], World(number, trouble).compare(bar=False)[1])

    def test_a_cut_over_the_plant_gives_no_wrong_time_left(self):
        clocks_known = 0
        for number in range(70_000, 70_060):
            with self.subTest(number=number):
                world = World(number, CUT)
                self.assertEqual([], [row for row in world.compare()[1] if row[1] == "left_ms"])
                clocks_known += world.clocks_known
        self.assertGreater(clocks_known, 40)


if __name__ == "__main__":
    unittest.main()
