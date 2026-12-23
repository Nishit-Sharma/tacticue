#!/usr/bin/env python3
"""Made-up matches for wayfinder/analysis/habits.py: how often luck is taken for a habit, and a sample page.

    tools/habits.py luck [--reports N]      reports about teams without any habit: how many highlight something
    tools/habits.py planted [--reports N]   teams with one planted habit: how many maps it takes to find it
    tools/habits.py price [--reports N]     what the findings about the Spike cost the others, and how often they find a habit
    tools/habits.py sample OUT.html         one page about a made-up series of three maps
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from html import escape
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wayfinder.analysis.aggregate import RoundContext  # noqa: E402
from wayfinder.analysis.habits import (  # noqa: E402
    OPPONENT, TARGET, Finding, HabitKill, HabitReport, HabitRound, find_habits,
)
from wayfinder.round_facts import Spike  # noqa: E402

MAPS = ("Ascent", "Haven", "Lotus", "Split", "Sunset", "Icebox", "Bind")
TEAM, OTHER = "Night Owls", "River City"
PLAYERS = {TARGET: ("Kestrel", "moth", "Tawny", "Barn Door", "夜鹰"), OPPONENT: ("Weir", "Lock", "Delta", "Otter", "Silt")}


@dataclass(frozen=True)
class Style:
    """How a made-up team plays. The defaults are a team without any habit; both teams then play alike."""

    attack_first_kill: float | None = None  # Chance to get the first kill when attacking, by itself 0.47.
    answers: float = 0.35  # Chance that a teammate kills the killer within 5 seconds.
    attack_wait_s: float = 0.0  # Seconds the first kill comes later when this team attacks.
    first_kill_player: float | None = None  # Share of the first kills of one player, by itself one in five.
    plants: float | None = None  # Chance to plant where the round leaves it open, by itself 0.85 when won and 0.6 when lost.
    lost_plants: float | None = None  # The same, only for the rounds that this team loses on attack.
    plant_wait_s: float = 0.0  # Seconds its plants come later.
    # Not habits: both teams have these alike.
    defense_edge: float = 1.12
    streak_edge: float = 1.15  # For the winner of the round before, as money gives it.
    day: float = 0.0  # How much better one team is on one map, and the other on the next: 0.43 gives 13 to 7 on average.
    opener_share: float | None = None  # Share of the first kills, and of the first deaths, of one player in each team.


NO_HABIT = Style()
PLANT_HABITS = {
    "plants in 95 % of the attack rounds that leave it open": (Style(plants=0.95), "planted"),
    "plants in 35 % of the attack rounds that leave it open": (Style(plants=0.35), "planted"),
    "seldom plants in the attack rounds it loses, so it wins most of its plants": (Style(lost_plants=0.15), "won_after_plant"),
    "plants 15 seconds later": (Style(plant_wait_s=15.0), "plant_early plant_late"),
}
PLANTED = {
    "first kill in 80 % of attack rounds instead of 47 %": Style(attack_first_kill=0.8),
    "first kill in 70 % of attack rounds instead of 47 %": Style(attack_first_kill=0.7),
    "answers 70 % of deaths instead of 35 %": Style(answers=0.7),
    "first kill 20 seconds later on attack": Style(attack_wait_s=20.0),
    "one player gets 50 % of the first kills instead of 20 %": Style(first_kill_player=0.5),
}


def play_round(rng: random.Random, start: int, attacker: str, style: Style, last_winner: str | None,
               name: str, better: float = 1.0) -> tuple[list[HabitKill], bool, int]:
    """Kills, whether the Target Team won, and when the round was decided. Defence and the last winner have an edge."""

    alive = {role: list(names) for role, names in PLAYERS.items()}
    defender = OPPONENT if attacker == TARGET else TARGET
    kills: list[HabitKill] = []
    now = start + 1000 * min(85.0, rng.lognormvariate(3.1, 0.55) + (style.attack_wait_s if attacker == TARGET else 0))

    def one_of(names: list[str], share: float | None) -> str:
        if kills or share is None:
            return rng.choice(names)
        return names[0] if rng.random() < share else rng.choice(names[1:])

    def kill(killer_role: str, killer: str, at: float) -> str:
        victim_role = OPPONENT if killer_role == TARGET else TARGET
        victim = one_of(alive[victim_role], style.opener_share)
        return add(killer_role, killer, victim_role, victim, at)

    def add(killer_role: str, killer: str, victim_role: str, victim: str, at: float) -> str:
        alive[victim_role].remove(victim)
        key = f"{name}-{len(kills) + 1}"
        kills.append(HabitKill(key, int(at), killer, victim, killer_role, victim_role, evidence_ids=(f"clip-{key}",)))
        return victim

    while alive[TARGET] and alive[OPPONENT]:
        edge = {role: len(alive[role]) * (style.defense_edge if role == defender else 1.0) * (style.streak_edge if role == last_winner else 1.0)
                * (better if role == TARGET else 1.0) for role in alive}
        chance = edge[TARGET] / (edge[TARGET] + edge[OPPONENT])
        if not kills and attacker == TARGET and style.attack_first_kill is not None:
            chance = style.attack_first_kill
        role = TARGET if rng.random() < chance else OPPONENT
        killer = one_of(alive[role], style.first_kill_player if role == TARGET and style.first_kill_player else style.opener_share)
        kill(role, killer, now)
        other = OPPONENT if role == TARGET else TARGET
        if alive[other] and rng.random() < (style.answers if other == TARGET else NO_HABIT.answers):
            now += rng.uniform(600, 4600)
            add(other, rng.choice(alive[other]), role, killer, now)
        if alive[TARGET] and alive[OPPONENT] and rng.random() < 0.06:  # The Spike or the clock decides it.
            ours, theirs = len(alive[TARGET]), len(alive[OPPONENT])
            return kills, rng.random() < ours / (ours + theirs), int(now + rng.uniform(1000, 15000))
        now += rng.expovariate(1 / 8000) + 300
    return kills, bool(alive[TARGET]), kills[-1].time_ms


def play_plant(rng: random.Random, kills: list[HabitKill], won: bool, attacker: str, start: int, end: int, style: Style) -> Spike:
    """A plant, a site and an ending that fit the kills and the winner of a round, or that there was no plant.

    The Spike would explode 45 seconds after the plant. The rounds were made without that, so the times do not keep it.
    """

    ours, attack_won = attacker == TARGET, won == (attacker == TARGET)
    dead = Counter(kill.victim_role for kill in kills)
    attackers_dead, defenders_dead = (dead[role] == len(PLAYERS[role]) for role in (attacker, OPPONENT if ours else TARGET))
    must = attack_won and not defenders_dead  # Without a plant, attackers win only by killing everybody.
    chance = 0.85 if attack_won else 0.6
    if ours:
        chance = style.plants if style.plants is not None else chance
        chance = style.lost_plants if style.lost_plants is not None and not attack_won else chance
    length = end - start
    after = int(1000 * (rng.lognormvariate(3.4, 0.35) + (style.plant_wait_s if ours else 0)))
    share, wanted = rng.uniform(0.5, 0.95), rng.random() < chance
    site = rng.choice("AB")
    if after >= length:  # The round was over by then. A team in a hurry still gets it down in some of these.
        after, wanted = int(share * length), wanted and after < length + 15_000
    if not must and not wanted:
        return Spike(False, ending="elimination" if attack_won or attackers_dead else "time")
    return Spike(True, start + after, site, "defuse" if not attack_won else "detonation" if must else "elimination")


def play_map(rng: random.Random, game: str, official_map: str, attacks_first: bool, style: Style = NO_HABIT, *,
             missed: float = 0.0, hidden_end: float = 0.0, busy_lost: float = 0.0, reviewed: float = 1.0,
             last_round: int | None = None, plants: random.Random | None = None) -> list[HabitRound]:
    """One made-up Map Game to 13, with overtime when it is level at 12.

    `missed` is the share of kills lost, nobody knows where. `hidden_end` is the share of rounds whose picture leaves
    up to 6 seconds before the end. `busy_lost` is the chance, for each kill of a round, that the round's kills are not
    known, so a round in which many die is seldom complete. `plants` draws what the app reads about the Spike. Without it
    the rounds have the same kills and were never read for the Spike.
    """

    rounds: list[HabitRound] = []
    score, last = [0, 0], None
    better = math.exp(rng.gauss(0, style.day)) if style.day else 1.0
    while max(score) < 13 or abs(score[0] - score[1]) < 2:
        number = len(rounds) + 1
        if last_round and number > last_round:
            break
        first_side = attacks_first == ((number - 1) // 12 % 2 == 0) if number <= 24 else attacks_first == (number % 2 == 1)
        if number in (1, 13) or number > 24:
            last = None
        start = number * 140_000
        kills, won, end = play_round(rng, start, TARGET if first_side else OPPONENT, style, last, f"{game}-{number}",
                                    better)
        score[0 if won else 1] += 1
        last = TARGET if won else OPPONENT
        kept = tuple(kill for kill in kills if rng.random() >= missed)
        known = None if len(kept) == len(kills) else 0
        if known is None and hidden_end and rng.random() < hidden_end:
            known = end - rng.randrange(6000)
            kept = tuple(kill for kill in kept if kill.time_ms < known)
        if busy_lost and rng.random() < 1 - (1 - busy_lost) ** len(kills):
            known = 0
        checked = rng.random() < reviewed
        rounds.append(HabitRound(
            RoundContext("made-up", game, number, end, official_map, TEAM, OTHER, "attack" if first_side else "defense",
                         won=won, evidence_ids=(f"score-{game}-{number}",)),
            kept, known, start, end, checked, "agrees" if rng.random() < 0.9 else "not_compared",
            plant=play_plant(plants, kills, won, TARGET if first_side else OPPONENT, start, end, style) if plants else None,
        ))
    return rounds


def play_series(seed: int, maps: int = 3, style: Style = NO_HABIT, *, plants: bool = False, half: bool = False,
                **options: float) -> list[HabitRound]:
    """`half` ends the recording of the last map at half time."""

    rng, drawn = random.Random(seed), random.Random(f"plants {seed}") if plants else None
    start = rng.random() < 0.5
    return [row for at in range(maps)
            for row in play_map(rng, f"map-{at + 1}", MAPS[at % len(MAPS)], start == (at % 2 == 0), style, plants=drawn,
                                last_round=12 if half and at == maps - 1 else None, **options)]


def _highlights(job: tuple[int, int, Style, dict[str, float]]) -> tuple[list[tuple[str, str]], int]:
    seed, maps, style, options = job
    report = find_habits(play_series(seed, maps, style, **options))
    return [(row.kind, row.scope.name) for row in report.highlights], report.rounds


def _all(jobs: list[tuple[int, int, Style, dict[str, float]]]) -> list[tuple[list[tuple[str, str]], int]]:
    with ProcessPoolExecutor(3) as pool:
        return list(pool.map(_highlights, jobs, chunksize=20))


def _luck_cases() -> tuple[tuple[str, int, Style, dict[str, float]], ...]:
    # As one-sided as the six map scores in data/competitive, whose losers won 7.0 rounds on average.
    days = Style(day=0.43)
    uneven, openers = Style(defense_edge=1.4, streak_edge=1.4), Style(opener_share=0.4)
    return (
        ("1 map", 1, NO_HABIT, {}),
        ("3 maps", 3, NO_HABIT, {}),
        ("10 maps", 10, NO_HABIT, {}),
        ("3 maps, 3 % of kills missing", 3, NO_HABIT, {"missed": 0.03}),
        ("3 maps, last seconds unseen in 9 of 10 rounds", 3, NO_HABIT, {"hidden_end": 0.9}),
        ("3 maps, about 6 of 10 rounds complete, fewer when many die", 3, NO_HABIT, {"busy_lost": 0.08}),
        ("3 maps, about 1 of 4 rounds complete, fewer when many die", 3, NO_HABIT, {"busy_lost": 0.2}),
        ("10 maps, about 1 of 4 rounds complete, fewer when many die", 10, NO_HABIT, {"busy_lost": 0.2}),
        ("2 maps, the second only to half time", 2, NO_HABIT, {"half": True}),
        ("3 maps, the last only to half time, one-sided", 3, days, {"half": True}),
        ("1 map, strong defence and long streaks", 1, uneven, {}),
        ("3 maps, strong defence and long streaks", 3, uneven, {}),
        ("1 map, one-sided", 1, days, {}),
        ("3 maps, one-sided", 3, days, {}),
        ("10 maps, one-sided", 10, days, {}),
        ("3 maps, one player of each team opens 40 % of the fights", 3, openers, {}),
        ("3 maps, the same with about 1 of 4 rounds complete", 3, openers, {"busy_lost": 0.2}),
    )


def luck(reports: int) -> None:
    for name, maps, style, options in _luck_cases():
        found = {plants: _all([(seed, maps, style, {**options, "plants": plants}) for seed in range(reports)]) for plants in (False, True)}
        before, wrong = ([kinds for kinds, _ in found[plants] if kinds] for plants in (False, True))
        print(f"{name}: {len(wrong)} of {reports} reports highlight something, {len(before)} without the Spike",
              dict(Counter(kind for kinds in wrong for kind, _ in kinds).most_common(4)), flush=True)


def planted(reports: int) -> None:
    wanted = ("first_kill", "first_kill", "first_death_answered", "first_kill_", "first_kill_by")
    for (name, style), kind in zip(PLANTED.items(), wanted):
        for maps in (3, 6, 10, 15):
            found = _all([(seed, maps, style, {"missed": 0.03}) for seed in range(reports)])
            hits = sum(any(row == kind or (kind.endswith("_") and row in ("first_kill_early", "first_kill_late"))
                           for row, _ in kinds) for kinds, _ in found)
            rounds = sum(count for _, count in found) / reports
            print(f"{name}: {maps:2} maps, about {rounds:.0f} rounds: found in {hits} of {reports}", flush=True)


def price(reports: int) -> None:
    """The same matches before and after: which of today's highlights are gone, and how often a plant habit is found."""

    for name, style in PLANTED.items():
        for maps in (3, 6, 10):
            before, after = (_all([(seed, maps, style, {"missed": 0.03, "plants": plants}) for seed in range(reports)]) for plants in (False, True))
            shown = [row for kinds, _ in before for row in kinds]
            gone = Counter(row[0] for (old, _), (new, _) in zip(before, after) for row in old if row not in new)
            print(f"{name}: {maps:2} maps: {gone.total()} of {len(shown)} highlights are gone", dict(gone.most_common(4)), flush=True)
    for name, (style, kinds) in PLANT_HABITS.items():
        for maps in (3, 6, 10):
            found = _all([(seed, maps, style, {"plants": True}) for seed in range(reports)])
            hits = sum(any(kind in kinds.split() for kind, _ in rows) for rows, _ in found)
            print(f"{name}: {maps:2} maps: found in {hits} of {reports}", flush=True)


STYLE = """
:root{color-scheme:light dark;--bg:#f7f7f5;--card:#fff;--ink:#1d1f23;--soft:#5d636e;--line:#dcdcd6;--mark:#0b6e63}
@media(prefers-color-scheme:dark){:root{--bg:#15171a;--card:#1e2125;--ink:#eceef1;--soft:#a2a9b5;--line:#343940;--mark:#5fd0c0}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,"PingFang SC","Noto Sans CJK SC",sans-serif}
main{max-width:56rem;margin:0 auto;padding:2rem 1rem 4rem}
h1{font-size:1.75rem;line-height:1.2;margin:0 0 .25rem}h2{font-size:1.2rem;margin:2.5rem 0 .75rem}
p{margin:.25rem 0}.soft{color:var(--soft);font-size:.9rem}
ol{list-style:none;padding:0;margin:0;display:grid;gap:.75rem}
li.top{background:var(--card);border:1px solid var(--line);border-radius:.5rem;padding:1rem 1.25rem}
li.top>p:first-child{font-size:1.1rem;font-weight:600}
.advice{border-top:1px solid var(--line);margin-top:.75rem;padding-top:.75rem}.advice b,.tell{color:var(--mark)}
details{background:var(--card);border:1px solid var(--line);border-radius:.5rem;margin:.5rem 0;padding:.6rem 1.25rem}
summary{cursor:pointer;font-weight:600}details li{padding:.6rem 0;border-top:1px solid var(--line)}
details ol{gap:0;margin-top:.5rem}
"""


def page(report: HabitReport, rounds: list[HabitRound]) -> str:
    """One page for a coach. Every text is escaped here, since names come from a recording."""

    games = list(dict.fromkeys((row.context.map_game_id, row.context.official_map) for row in rounds))
    twice = Counter(name for _, name in games)
    titles = {game: f"{name} (map {at})" if twice[name] > 1 else name for at, (game, name) in enumerate(games, 1)}

    def places(refs) -> str:
        by_game: dict[str, list[str]] = {}
        for ref in refs:
            by_game.setdefault(ref.map_game_id, []).append(str(ref.round_number))
        return "; ".join(f"{titles[game]} {', '.join(by_game[game])}" for game in titles if game in by_game)

    def soft(text: str) -> str:
        return f'<p class="soft">{escape(text)}</p>' if text else ""

    def shown(row: Finding, top: bool = False) -> str:
        tell = f'<p class="tell">{escape(row.label)}</p>' if row.label else ""
        left_out = "; ".join(f"{count} because {reason}" for reason, count in row.left_out)
        gaps = "Rounds with deaths left out" if row.unit == "deaths" else "Rounds left out"
        parts = [f"<p>{escape(row.sentence)}</p>", tell, soft(row.comparison), soft(row.sureness)]
        if top:
            parts += [soft(f"Rounds that show it: {places(row.pattern_rounds)}."), soft(row.checked)]
            if row.to_confirm:
                parts.append(soft(f"Open these to confirm it: {places(row.to_confirm)}."))
        parts.append(soft(f"{gaps}: {left_out}." if left_out else ""))
        if row.suggestion:
            parts.append(f'<p class="advice"><b>Suggestion.</b> {escape(row.suggestion)}</p>')
        return f"<li{' class=top' if top else ''}>{''.join(parts)}</li>"

    groups: dict[str, list[Finding]] = {"All maps, both sides": [], "Attack": [], "Defense": []}
    for row in report.findings:
        side = row.scope.side.capitalize() if row.scope.side else ""
        name = ", ".join(filter(None, (row.scope.official_map, side.lower() if row.scope.official_map else side)))
        groups.setdefault(name or "All maps, both sides", []).append(row)
    rest = "".join(
        f"<details{' open' if at == 0 else ''}><summary>{escape(name)}</summary><ol>{''.join(map(shown, rows))}</ol></details>"
        for at, (name, rows) in enumerate(groups.items()) if rows)
    top = "".join(shown(row, True) for row in report.highlights)
    nothing = "<p>Nothing stands out. With this many rounds, everything below could be luck.</p>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(report.team)}: what they do</title><style>{STYLE}</style></head><body><main>
<h1>{escape(report.team)}: what they do</h1>
<p class="soft">Sample page. The teams, players and rounds are made up. {report.rounds} rounds on {report.maps} maps.</p>
<h2>What stands out</h2>{f'<ol>{top}</ol>' if top else nothing}
<p class="soft">{escape(report.rule)} {report.compared} findings had enough rounds to be compared.</p>
<h2>Everything else</h2>{rest}
</main></body></html>
"""


def sample(out: Path) -> None:
    style = Style(answers=0.8, attack_wait_s=14.0, first_kill_player=0.5)
    rounds = play_series(17, 3, style, missed=0.03, reviewed=0.2)
    out.write_text(page(find_habits(rounds), rounds), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("luck", "planted", "price"):
        commands.add_parser(command).add_argument("--reports", type=int, default=1000)
    commands.add_parser("sample").add_argument("out", type=Path)
    given = parser.parse_args()
    if given.command == "sample":
        sample(given.out)
    else:
        {"luck": luck, "planted": planted, "price": price}[given.command](given.reports)
