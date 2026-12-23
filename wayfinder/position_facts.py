"""From minimap readings to what a coach reads: where everybody stood, where the kills were, which site came first.

`save_readings` turns the readings of `wayfinder.positions` into the small form that is kept per recording. It
does not know who died: a dead player has no icon and is "not read" from then on. So a corrected kill or round
never needs the pictures again. `facts` joins the saved readings with the rounds, the kills and the players.
It opens no file and no picture.

Nobody is placed by guessing. A player without a clear place has none, and a fact that an unseen player could
change is unknown and says who and why.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, replace
from typing import Iterable, Mapping, Sequence

import numpy as np

from wayfinder.map_areas import NOWHERE, MapAreas
from wayfinder.positions import (
    KILLS_DISAGREE, LIST_DISAGREES, MAX_SPEED, NO_MINIMAP, NOT_LIVE, NOT_SEEN, SEEN, SIDES, Reading, roster_doubts,
)

READER, VERSION = "positions", 1
STEP_MS = 500
ATTACKER, DEFENDER = SIDES

NOT_SHOWN, COVERED, UNCLEAR, NOT_READ, TEXT_FAILED = "not_shown", "covered", "unclear", "not_read", "text_failed"

UNITS = 1000  # places are kept in thousandths of the plan, about a third of a pixel of the 1080p minimap
STRAIGHT = 2  # a kept line may be this many thousandths off the places it stands for
BLIP = 0.06  # one picture that puts a player this far from where they are before and after is a wrong reading
BLIP_MS = 1500
NEAR_MS = 750  # how far in time a place may be from the moment asked for
STAYED_MS = 1500  # in a site in two pictures no further apart: they did not leave it in between
UNREAD_MS = 1000  # a longer time without any picture was not read
BACK_MS, BACK_PICTURES = 1000, 3  # seen this often, this long after their death, a player is alive
BEFORE_KILL_MS = 1500  # the victim's icon goes before the killfeed shows the row
LATER_MS = 20_000  # the second moment of a round a coach looks at
COMMIT_MS = 5000
RUN = MAX_SPEED / 380 / 1000  # shares of the plan a running player covers in a millisecond
ENOUGH_MOMENTS = 20
TEAM = 5
UNLISTED = " "  # stands before the number of an attacker who is not on the list; no name begins with it

Point = tuple[float, float]


# Saving --------------------------------------------------------------------------------------------


def save_readings(tracks: Sequence[Sequence[tuple[int, Reading]]], step_ms: int = STEP_MS) -> dict:
    """The kept form of the readings of each stretch of live play, in order of time.

    Read every picture with all ten players alive. Each stretch gets, for every player, the corners of their
    path as [picture number, u, v], with null where the path breaks.
    """
    kept, not_read = [], []
    for track in tracks:
        if not track:
            continue
        times = [at for at, _ in track]
        paths, whys = _paths(track)
        kept.append({
            "since_ms": times[0],
            "until_ms": times[-1],
            "phase": "live",
            "after_ms": [two - one for one, two in zip(times, times[1:])],
            "players": {name: {"side": side, "path": _corners(places)} for (name, side), places in paths.items()},
        })
        nobody = [all(rows[index] == NOT_SHOWN for rows in whys.values()) for index in range(len(times))]
        not_read += stretches_of(times, [NOT_SHOWN if gone else "" for gone in nobody], None)
        for (name, _), rows in whys.items():
            not_read += stretches_of(times, ["" if gone else why for why, gone in zip(rows, nobody)], name)
    return {
        "reader": READER, "version": VERSION, "step_ms": step_ms, "readings": kept, "not_read": not_read,
        "doubts": list_doubts(tracks),
    }


def _paths(track: Sequence[tuple[int, Reading]]):
    times = [at for at, _ in track]
    places: dict[tuple[str, str], list[Point | None]] = {}
    whys: dict[tuple[str, str], list[str]] = {}
    for index, (_, reading) in enumerate(track):
        for place in reading.places:
            key = place.player.name, place.player.side
            row = places.setdefault(key, [None] * len(times))
            why = whys.setdefault(key, [NOT_SHOWN] * len(times))
            if place.u is not None:
                row[index], why[index] = (place.u, place.v), ""
            elif place.reason not in (NO_MINIMAP, NOT_LIVE):
                why[index] = COVERED if place.reason == NOT_SEEN else UNCLEAR
    for key, row in places.items():
        for index in _blips(times, row):
            row[index], whys[key][index] = None, UNCLEAR
    return places, whys


def _blips(times: Sequence[int], places: Sequence[Point | None]) -> list[int]:
    known = [index for index, place in enumerate(places) if place]
    found = []
    for before, here, after in zip(known, known[1:], known[2:]):
        one, blip, two = (np.array(places[index]) for index in (before, here, after))
        away = min(np.hypot(*(blip - one)), np.hypot(*(blip - two)))
        if times[after] - times[before] <= 2 * BLIP_MS and away > max(BLIP, 2 * np.hypot(*(two - one))):
            found.append(here)
    return found


def stretches_of(times: Sequence[int], whys: Sequence[str], who: str | None) -> list[dict]:
    """The rows of `not_read`: neighbouring moments with the same reason together, "" for a moment that was read."""
    out: list[dict] = []
    before = ""
    for at, why in zip(times, whys):
        if why and why == before:
            out[-1]["until_ms"] = at
        elif why:
            out.append({"since_ms": at, "until_ms": at, "why": why, "who": who})
        before = why
    return out


def _corners(places: Sequence[Point | None]) -> list:
    rows: list = []
    run: list[tuple[int, int, int]] = []
    for index, place in enumerate((*places, None)):
        if place:
            run.append((index, round(place[0] * UNITS), round(place[1] * UNITS)))
        elif run:
            rows += [None] if rows else []
            rows += [list(run[k]) for k in _bends(run, 0, len(run) - 1)]
            run = []
    return rows


def _bends(run: Sequence[tuple[int, int, int]], first: int, last: int) -> list[int]:
    if last - first < 2:
        return list(range(first, last + 1))
    rows = np.array(run[first : last + 1], float)
    part = ((rows[:, 0] - rows[0, 0]) / (rows[-1, 0] - rows[0, 0]))[:, None]
    off = np.abs(rows[:, 1:] - rows[0, 1:] - part * (rows[-1, 1:] - rows[0, 1:])).max(1)
    worst = int(off.argmax())
    if off[worst] <= STRAIGHT - 0.5:
        return [first, last]
    return _bends(run, first, first + worst)[:-1] + _bends(run, first + worst, last)


def list_doubts(tracks: Sequence[Sequence[tuple[int, Reading]]], enough: int = ENOUGH_MOMENTS) -> list[dict]:
    """Questions about the player list for a person, from the whole match. Never a reason to drop the match.

    Adds to `roster_doubts` the players with too few readable moments, who would look as if all was well.
    A round counts for a player until they were last seen in it, because afterwards they may be dead.
    """
    counted = []
    judged: dict[str, int] = {}
    for track in tracks:
        last: dict[str, int] = {}
        for at, reading in track:
            last |= {place.player.name: at for place in reading.places if place.state == SEEN}
        for at, reading in track:
            places = tuple(p for p in reading.places if at <= last.get(p.player.name, at))
            counted.append(replace(reading, places=places))
            for place in places:
                clear = place.reason not in (NOT_LIVE, NO_MINIMAP, KILLS_DISAGREE, LIST_DISAGREES)
                judged[place.player.name] = judged.get(place.player.name, 0) + clear
    found = roster_doubts(counted)
    return [
        {"kind": "not_on_the_list", "who": None, "agent": agent, "side": side, "moments": count,
         "text": f"The minimap shows {agent} ({side}) {count} times, but nobody on the list plays {agent}. Is the list right?"}
        for side, agent, count in found["not_on_the_list"]
    ] + [
        {"kind": "hardly_seen", "who": name, "moments": judged[name],
         "text": f"{name} is hardly ever found on the minimap. Is the agent right?"}
        for name in found["hardly_seen"]
    ] + [
        {"kind": "too_few_moments", "who": name, "moments": count,
         "text": f"{name} could be looked for in only {count} pictures, too few to check the agent."}
        for name, count in sorted(judged.items()) if count < enough
    ]


# Reading the kept form -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Stretch:
    """One stretch of the kept readings, with every place back to within `STRAIGHT` thousandths."""

    times_ms: tuple[int, ...]
    places: Mapping[str, tuple[Point | None, ...]]
    sides: Mapping[str, str]

    def place(self, player: str, at_ms: int, near_ms: int = NEAR_MS) -> tuple[Point, int] | None:
        """Where the player is at a moment, and the time of the picture that says so.

        Between two places it is on the line between them, or else it is the nearest one.
        """
        places = self.places.get(player)
        if places is None:
            return None
        after = bisect_left(self.times_ms, at_ms)
        around = [i for i in (after - 1, after) if 0 <= i < len(places) and places[i] and abs(self.times_ms[i] - at_ms) <= near_ms]
        if not around:
            return None
        nearest = min(around, key=lambda i: abs(self.times_ms[i] - at_ms))
        if len(around) == 1 or self.times_ms[nearest] == at_ms:
            return places[nearest], self.times_ms[nearest]
        one, two = around
        part = (at_ms - self.times_ms[one]) / (self.times_ms[two] - self.times_ms[one])
        middle = tuple(a + part * (b - a) for a, b in zip(places[one], places[two]))
        return middle, self.times_ms[nearest]

    def last_place(self, player: str, until_ms: int, near_ms: int) -> tuple[Point, int] | None:
        """The last place seen before a moment. For the victim of a kill, who has no place after it."""
        places = self.places.get(player, ())
        for index in range(min(bisect_left(self.times_ms, until_ms), len(places)) - 1, -1, -1):
            if until_ms - self.times_ms[index] > near_ms:
                return None
            if places[index]:
                return places[index], self.times_ms[index]
        return None


def stretch_of(saved: Mapping) -> Stretch:
    """One row of `readings` as places again."""
    times = [saved["since_ms"]]
    for step in saved["after_ms"]:
        times.append(times[-1] + step)
    places = {}
    for name, row in saved["players"].items():
        out: list[Point | None] = [None] * len(times)
        before = None
        for corner in row["path"]:
            if corner and before:
                for index in range(before[0] + 1, corner[0]):
                    part = (index - before[0]) / (corner[0] - before[0])
                    out[index] = tuple((a + part * (b - a)) / UNITS for a, b in zip(before[1:], corner[1:]))
            if corner:
                out[corner[0]] = (corner[1] / UNITS, corner[2] / UNITS)
            before = corner
        places[name] = tuple(out)
    return Stretch(tuple(times), places, {name: row["side"] for name, row in saved["players"].items()})


# Facts ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundPlay:
    """What the facts need of a round. `kills` are (time, killer, victim) rows; `None` is a time that is not known."""

    number: int
    live_start_ms: int | None
    end_ms: int | None
    attackers: str
    kills: tuple[tuple[int, str, str], ...] = ()
    plant_ms: int | None = None


def facts(readings: Mapping, rounds: Sequence[RoundPlay], players: Mapping[str, str], areas: MapAreas | None) -> list[dict]:
    """The facts of each round. `areas` are the names of this map, or None without them.

    `players` gives the team of each name that is sure. `not_listed` in a round says how many of a side's five are
    missing from it. A missing attacker may have been anywhere, so it can leave a site unknown.
    """
    not_read = [row for row in readings["not_read"] if row["why"] != TEXT_FAILED]  # that is about names, not places
    stretches = [stretch_of(row) for row in readings["readings"] if row["phase"] == "live"]
    return [_round_facts(row, _of_round(row, stretches, players), not_read, players, areas) for row in rounds]


def _of_round(row: RoundPlay, stretches: Iterable[Stretch], players: Mapping[str, str]) -> Stretch | None:
    """The pictures of a round's live play, joined when they were read in parts.

    None when nothing in it was read, or with the sides the other way.
    """
    start, end = row.live_start_ms, row.end_ms
    if start is None and end is None:
        return None
    parts = sorted(
        (s for s in stretches if (start is None or s.times_ms[-1] >= start) and (end is None or s.times_ms[0] <= end)),
        key=lambda stretch: stretch.times_ms[0],
    )
    if start is None or end is None:
        parts = parts[-1:] if start is None else parts[:1]
    sides = {name: side for part in parts for name, side in part.sides.items()}
    if any(
        name in players and (players[name] == row.attackers) != (side == ATTACKER)
        for part in parts for name, side in part.sides.items()
    ):
        return None
    rows = [
        (at, {name: places[index] for name, places in part.places.items()})
        for part in parts for index, at in enumerate(part.times_ms)
        if (start is None or at >= start - NEAR_MS) and (end is None or at <= end)
    ]
    if not rows:
        return None
    whole = Stretch(tuple(at for at, _ in rows), {n: tuple(places.get(n) for _, places in rows) for n in sides}, sides)
    died = _died(row, whole)
    return replace(whole, places={
        name: tuple(place if at < died.get(name, np.inf) else None for at, place in zip(whole.times_ms, places))
        for name, places in whole.places.items()
    })


def _died(row: RoundPlay, stretch: Stretch | None) -> dict[str, int]:
    """When each player was gone for good. Somebody seen again well after a kill came back, or was not the victim."""
    died = {victim: at for at, _, victim in sorted(row.kills)}
    seen = stretch.places if stretch else {}
    return {
        name: at for name, at in died.items()
        if sum(bool(place) and t >= at + BACK_MS for t, place in zip(stretch.times_ms if stretch else (), seen.get(name, ()))) < BACK_PICTURES
    }


def _round_facts(row, stretch, not_read, players, areas) -> dict:
    died = _died(row, stretch)

    def why(name: str | None, since: float, until: float) -> str:
        """Why nothing is known of a player from one moment to another."""
        pictures = (-np.inf, *stretch.times_ms, np.inf) if stretch else (-np.inf, np.inf)
        near = [r for r in not_read if r["who"] in (None, name) and r["since_ms"] <= until and r["until_ms"] >= since]
        if any(min(two, until) - max(one, since) > UNREAD_MS for one, two in zip(pictures, pictures[1:])) or any(
            r["why"] == NOT_READ for r in near
        ):
            return NOT_READ
        return max(near, key=lambda r: min(until, r["until_ms"]) - max(since, r["since_ms"]))["why"] if near else UNCLEAR

    def spot(name: str, found: tuple[Point, int] | None, since: float, until: float) -> dict:
        if found is None:
            return {"area": None, "either": None, "part": None, "why": why(name, since, until)}
        (u, v), seen_ms = found
        named = areas.name(u, v) if areas else NOWHERE
        return {
            "area": named.area or None, "either": list(named.either) or None, "part": named.part or None, "u": round(u, 3), "v": round(v, 3), "seen_ms": seen_ms,
        }

    def standing(at_ms: int | None) -> dict | None:
        if at_ms is None or (row.end_ms is not None and at_ms > row.end_ms):
            return None
        return {"at_ms": at_ms, "players": {
            name: spot(name, stretch.place(name, at_ms) if stretch else None, at_ms - NEAR_MS, at_ms + NEAR_MS)
            for name in players if died.get(name, at_ms + 1) > at_ms
        }}

    def at_kill(name: str, at_ms: int, victim: bool) -> dict | None:
        if name not in players:
            return None  # the Spike or the ground
        if stretch is None:
            found = None
        elif victim or died.get(name, at_ms + 1) <= at_ms:
            found = stretch.last_place(name, at_ms, BEFORE_KILL_MS)
        else:
            found = stretch.place(name, at_ms)
        return spot(name, found, at_ms - BEFORE_KILL_MS, at_ms)

    live = row.live_start_ms
    return {
        "round": row.number,
        "not_listed": {
            side: max(0, TEAM - sum((team == row.attackers) == (side == ATTACKER) for team in players.values())) for side in SIDES
        },
        "live_start": standing(live),
        "later": standing(live + LATER_MS if live is not None else None),
        "plant": standing(row.plant_ms),
        "kills": [
            {"at_ms": at, "killer": killer, "victim": victim,
             "killer_at": at_kill(killer, at, killer == victim), "victim_at": at_kill(victim, at, True)}
            for at, killer, victim in row.kills
        ],
        **_sites(row, stretch, died, why, players, areas),
    }


def _sites(row, stretch, died, why, players, areas) -> dict:
    """Which site an attacker entered first, and which one two attackers entered within five seconds of each other."""
    if stretch is None or row.live_start_ms is None or row.end_ms is None or areas is None:
        unknown = {"site": None, "why": UNCLEAR if stretch and areas is None else NOT_READ, "who": None}
        return {"first_site": unknown, "commitment": unknown}
    attackers = [name for name, team in players.items() if team == row.attackers]
    entries = [
        entry for name in attackers
        for entry in site_entries(stretch, name, row.live_start_ms, min(died.get(name, np.inf), row.end_ms), areas)
    ] + [
        Entry(f"{UNLISTED}{number}", site, row.live_start_ms, row.end_ms, False)
        for number in range(len(attackers), TEAM) for site in areas.sites
    ]
    entries.sort(key=lambda entry: (entry.at_ms, entry.player))
    unprinted = areas.little_known.intersection(areas.sites)

    def fact(seen: Entry | None, possible: Iterable[Entry], unprinted: Iterable[str]) -> dict:
        """What was seen, unless something that was not seen may have been earlier and somewhere else."""
        earlier = sorted((e for e in possible if seen is None or e.since_ms <= seen.at_ms), key=lambda e: (e.since_ms, e.sure, e.player))
        told = {"site": seen.site, "at_ms": seen.at_ms, "player": seen.player} if seen else {"site": "none"}
        if seen and seen.site in areas.little_known:
            told["seen_on"] = "planting field"
        other = next((e for e in earlier if seen is None or e.site != seen.site), None)
        if other:
            who = None if other.player.startswith(UNLISTED) else other.player
            reason = why(who, other.since_ms, min(other.at_ms, seen.at_ms) if seen else other.at_ms)
            return {"site": None, "why": reason, "who": who, "seen": told}
        if set(unprinted) - {seen.site if seen else ""}:
            return {"site": None, "why": UNCLEAR, "who": None, "seen": told}
        # From here on the site is sure. The moment or the player may not be.
        fact = dict(told)
        if earlier and earlier[0].since_ms < seen.at_ms:
            fact["maybe_since_ms"] = earlier[0].since_ms
        if len(anybody := sorted({e.player for e in earlier})) > 1:
            # Somebody who is not on the list has no name, so then no list of names is complete.
            fact |= {"player": None, "either": None if anybody[0].startswith(UNLISTED) else anybody, "seen": told}
        return fact

    return {
        "first_site": fact(next((e for e in entries if e.sure), None), entries, unprinted),
        "commitment": fact(commitment(entries), _possible_commitments(entries), () if commitment(entries) else unprinted),
    }


@dataclass(frozen=True)
class Entry:
    """A player came into a site at some moment from `since_ms` to `at_ms`. When it is not `sure`, they may not have."""

    player: str
    site: str
    since_ms: int
    at_ms: int
    sure: bool


def site_entries(stretch: Stretch, name: str, start_ms: int, end_ms: float, areas: MapAreas) -> list[Entry]:
    """Every time a player came into a site, or may have, between two moments.

    Only a place past the border of a site proves it. On the border, or out of sight for long enough to run there,
    they may have been in it.
    """
    found: list[Entry] = []
    maybe: dict[str, tuple[int, int]] = {}  # from when to when they may have come into each site
    surely_in = ""

    def close(but: str = "") -> None:
        for site in [site for site in maybe if site != but]:
            found.append(Entry(name, site, *maybe.pop(site), False))

    before_ms, before = start_ms, None
    known = [(at, place) for at, place in zip(stretch.times_ms, stretch.places.get(name, ())) if place]
    for at_ms, place in (*known, (int(end_ms), None)):
        if at_ms > before_ms:
            stayed = surely_in if place and at_ms - before_ms <= STAYED_MS and areas.on_site(*place) == (surely_in, True) else ""
            for site in areas.sites:
                if site == stayed:
                    continue  # in it in two pictures next to each other
                since = before_ms + (areas.walk(site, *before) / RUN if before else 0)
                until = at_ms - (areas.walk(site, *place) / RUN if place else 0)
                if since <= until:
                    maybe[site] = maybe.get(site, (int(since),))[0], int(until)
        if place:
            site, sure = areas.on_site(*place)
            close(but=site)
            if sure and site != surely_in:
                found.append(Entry(name, site, maybe.pop(site, (at_ms,))[0], at_ms, True))
            elif sure:
                close()
            elif site:
                maybe[site] = maybe.get(site, (at_ms,))[0], at_ms
            surely_in = site if sure or site == surely_in else ""
        before_ms, before = at_ms, place
    close()
    return found


def commitment(entries: Sequence[Entry], within_ms: int = COMMIT_MS) -> Entry | None:
    """The second of the first two attackers who surely came into one site within five seconds of each other."""
    sure = sorted((e for e in entries if e.sure), key=lambda e: e.at_ms)
    for index, two in enumerate(sure):
        for one in sure[:index]:
            apart = max(two.at_ms - one.since_ms, one.at_ms - two.since_ms)
            if one.site == two.site and one.player != two.player and apart <= within_ms:
                return two
    return None


def _possible_commitments(entries: Sequence[Entry]) -> list[Entry]:
    """Whoever may have been the second of a pair, from the earliest moment at which that can have been."""
    found = []
    for index, one in enumerate(entries):
        for two in entries[:index]:
            since = max(one.since_ms, two.since_ms)
            if one.site == two.site and one.player != two.player and since - min(one.at_ms, two.at_ms) <= COMMIT_MS:
                found += [replace(entry, since_ms=since) for entry in (one, two) if entry.at_ms >= since]
    return found
