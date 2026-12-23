"""Which player used which ability and when, from the charges on the player cards.

`facts` joins the saved readings of `player_cards` with the rounds and the players. It opens no file and no picture.

A use is a charge that goes away while its player is alive and play is live. One picture never decides that: the lower
count has to stay in a later clear picture of the same player's life, because a card that fades in or out can look
empty. A charge that comes back needs one picture only, when the whole card is clear: a fading card loses marks and
never gains one, and a smoke or an ultimate can be used again within a second.

An ability is "not used" only when nobody could have used it: its player outlived the round, and as many charges as any
card of the map showed were there in the first picture, stayed there, and were still there in a clear picture just
before the end. The cards are read about once a second, so a use in that last moment stays unseen. All else is "not
seen", with the stretch and the reason.

Nobody sees what a player does between the last clear picture and their death, so an ability of a player who died is
"used" or "not seen", never "not used". What is known is the count in the last clear picture and its time.

What the cards cannot show: a charge gone before the first picture (placed or used while buying, or never bought),
abilities that run on fuel, Astra's stars, what Clove does after death, and which of Reyna's two healing abilities took
a charge from the pool they share. All that is told as "not seen". A charge used and back again, or an ultimate filled
and used, between two pictures next to each other leaves no trace at all.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .player_cards import BULLETS, LEFT, LIVE, NOT_READ, NOT_SHOWN, RIGHT, SLOTS, TEXT_FAILED, MapPlayer

USED, NOT_USED, NOT_SEEN = "used", "not_used", "not_seen"
# Why an ability was not seen, besides the reasons of the saved readings.
UNCLEAR, GONE_BEFORE, NO_CHARGE_SHOWN, AFTER_DEATH = "unclear", "gone_before", "no_charge_shown", "after_death"
BEFORE_DEATH, SHARED_CHARGE, MAYBE_RUNNING = "before_death", "shared_charge", "maybe_running"

# A lower count has to stay this long. The cards are read once a second, give or take some milliseconds.
HOLD_MS = 900
# With clear pictures no further apart than this, a player counts as watched. No charge comes back faster.
WATCHED_MS = 3_100
# A charge that goes at the end of a round has no later picture to show it, so the last clear one has to be this close.
LAST_MS = 1_500
# Shots of the one gun with bullets that are no further apart than this are one use.
SPELL_MS = 6_000
# The picture taken for a moment can be the frame just before it.
FRAME_MS = 50

# Used without the loss of a charge: Viper's wall, Skye's healing, Neon's running. A charge that goes is still a use.
FUEL = {("viper", "ability2"), ("skye", "grenade"), ("neon", "ability2")}
# Abilities that can be taken back in live play, by Riot's descriptions. A second use may be the same device again.
TAKEN_BACK = {
    ("chamber", "grenade"), ("chamber", "ability2"), ("cypher", "grenade"), ("cypher", "ability2"),
    ("deadlock", "ability1"), ("killjoy", "ability1"), ("killjoy", "ability2"), ("veto", "ability2"),
    ("vyse", "ability2"),
}
ACTS_AFTER_DEATH = "clove"
# The ring of these ultimates stays full until they are over, at most this long after they were used.
RUNS_MS = {"phoenix": 15_000, "clove": 5_000}
# Devour and Dismiss take from one pool, so a charge that goes says only that one of the two was used. During Empress
# both take none, so charges that stay say nothing either.
SHARED = {("reyna", "ability1"), ("reyna", "ability2")}


@dataclass(frozen=True)
class RoundSpan:
    """One round's live play. `None` is a time that is not known."""

    number: int
    live_start_ms: int | None
    end_ms: int | None


@dataclass(frozen=True)
class _Look:
    at_ms: int
    card: Mapping[str, Any]


_MISREAD = {"alive": None, "charges": (None,) * len(SLOTS), "ultimate_ready": None}


@dataclass(frozen=True)
class _Step:
    """A count that changed and stayed changed, between the last picture before it and the first one after it."""

    since_ms: int
    at_ms: int
    before: int
    after: int


def facts(readings: Mapping[str, Any], rounds: Iterable[Any], players: Sequence[MapPlayer]) -> list[dict[str, Any]]:
    """What every player used in each round. `rounds` have a number, live_start_ms and end_ms, like `RoundSpan`.

    A card belongs to the player who is sure to have its agent on its side of the screen, wherever the card stands.
    An agent on screen without such a player gets a row with the player None.
    """

    named = {(player.side, player.agent): player.name for player in players if player.sure}
    live = [row for row in readings["readings"] if row["phase"] == LIVE]
    shown = Counter((card["agent"], number, count or 0) for one in live for card in one["cards"] if card["alive"]
                    for number, count in enumerate(card["charges"]))
    stock: Counter[tuple[str, int]] = Counter()
    for (agent, number, count), pictures in shown.items():
        if pictures > 1:  # one picture can be misread, and would silence the whole map
            stock[agent, number] = max(stock[agent, number], count)
    return [_round_facts(row, live, readings["not_read"], named, stock) for row in rounds]


def _round_facts(
    row: Any, live: Sequence[Mapping[str, Any]], not_read: Sequence[Mapping[str, Any]],
    named: Mapping[tuple[str, str], str], stock: Mapping[tuple[str, int], int],
) -> dict[str, Any]:
    start, end = row.live_start_ms, row.end_ms
    known = start is not None and end is not None and start < end
    pictures = [one for one in live if start - FRAME_MS <= one["at_ms"] < end] if known else []
    taken = [max(start, one["at_ms"]) for one in pictures]
    looks: dict[tuple[str, str], list[_Look]] = {key: [] for key in named}
    for at_ms, one in zip(taken, pictures):
        times = Counter((card["side"], card["agent"]) for card in one["cards"])
        for card in one["cards"]:
            key = card["side"], card["agent"]
            if card["agent"] and times[key] == 1:
                looks.setdefault(key, []).append(_Look(at_ms, card))
            elif key in looks:  # a team has every agent once, so one of the two is misread
                looks[key].append(_Look(at_ms, _MISREAD))
    order = {LEFT: 0, RIGHT: 1}
    return {
        "round": row.number,
        "players": [
            {"player": named.get(key), "side": key[0], "agent": key[1],
             **(_Player(key[1], looks[key], start, end, taken, not_read, stock).facts() if known else _nothing())}
            for key in sorted(looks, key=lambda key: (order[key[0]], key[1]))
        ],
    }


def _nothing() -> dict[str, Any]:
    """The facts of a player in a round whose start or end is not known."""

    return {
        "died_ms": None,
        "deaths_ms": [],
        "abilities": {
            slot: {"state": NOT_SEEN, "uses": [], "back_ms": [], "left": None, "last_seen_ms": None,
                   "not_seen": [_unseen(None, None, NOT_READ)]}
            for slot in SLOTS
        },
        "ultimate": {
            "ready_ms": None, "ready_at_start": None, "used_ms": [], "used_since_ms": [], "ready_last": None,
            "last_seen_ms": None, "ready_at_death": None, "not_seen": [_unseen(None, None, NOT_READ)],
        },
    }


class _Player:
    """One player's cards in one round."""

    def __init__(
        self, agent: str, looks: Sequence[_Look], start_ms: int, end_ms: int, taken: Sequence[int],
        not_read: Sequence[Mapping[str, Any]], stock: Mapping[tuple[str, int], int],
    ) -> None:
        self.agent, self.looks, self.start_ms, self.end_ms = agent, looks, start_ms, end_ms
        self.stock = stock  # the most charges any card of the map showed, by agent and ability
        self.taken = taken  # the times of all pictures, also those without this player's card
        self.not_read = [row for row in not_read if row["why"] != TEXT_FAILED]  # that is about names only
        self.lives, self.died_ms, self.hidden = self._lives()

    def facts(self) -> dict[str, Any]:
        return {
            "died_ms": self.died_ms,
            "deaths_ms": [until for _, until in self.lives if until < self.end_ms],  # also those before a player came back
            "abilities": {slot: self._ability(number, slot) for number, slot in enumerate(SLOTS)},
            "ultimate": self._ultimate(),
        }

    def _lives(self) -> tuple[list[tuple[int, int]], int | None, list[tuple[int, int]]]:
        """The stretches in which the player lived, when the last one ended with a death, and where they may have lived.

        A card that is dead in one picture and alive again in the next was covered, so that is no death. The third is
        the time before the first life, because nobody starts a round dead, and the time between the last dead picture
        and the first living one of a player who came back.
        """

        states = [(look.at_ms, look.card["alive"]) for look in self.looks if look.card["alive"] is not None]
        # A living card needs its health bar and its icons, so one picture of it is enough, a dead one needs two.
        changes = _steps([(at, int(alive), alive) for at, alive in states])[0]
        # Dead in the last picture only: nothing later speaks against it, and no use depends on it.
        if states and not states[-1][1] and (changes[-1].after if changes else int(states[0][1])):
            at = states[-1][0]
            changes.append(_Step(at, at, 1, 0))
        alive = bool(states and states[0][1])
        lives, since, died = [], self.start_ms if alive else None, None if alive or not states else states[0][0]
        hidden = []
        for change in changes:
            if change.after and since is None:
                hidden.append((change.since_ms if lives else self.start_ms, change.at_ms))
                since, died = change.at_ms, None
            elif not change.after and since is not None:
                lives.append((since, change.at_ms))
                since, died = None, change.at_ms
        if since is not None:
            lives.append((since, self.end_ms))
        return lives, died, hidden

    def _ability(self, number: int, slot: str) -> dict[str, Any]:
        """The uses of one ability and every stretch in which one could have been missed."""

        steps, unseen, first, last = [], [], None, (None, None)
        for since, until in self.lives:
            looks = [look for look in self.looks if since <= look.at_ms < until]
            clear = [(look.at_ms, look.card["charges"][number], _whole(look.card)) for look in looks]
            clear = [one for one in clear if one[1] is not None]
            # The first count has no picture before it, so it has to come from a whole card.
            while clear and not clear[0][2]:
                del clear[0]
            if len(clear) == 1:  # it may be fading, and nothing says otherwise
                clear = []
                unseen.append(_unseen(since, until, UNCLEAR))
            if since == self.lives[0][0] and clear:
                first = clear[0]
            found, doubtful, last = _steps(clear)
            steps += found
            if until < self.end_ms and last[0] is not None:
                unseen.append(_unseen(last[0], until, BEFORE_DEATH))
                doubtful = [(a, b) for a, b in doubtful if b is not None]
            unseen += [_unseen(a, until if b is None else b, UNCLEAR) for a, b in doubtful]
            unseen += self._gaps([one[0] for one in clear], since, until)
        unseen += [_unseen(since, until, self._why(since, until)) for since, until in self.hidden]
        if not self.lives:
            unseen = self._gaps([], self.start_ms, self.end_ms)
        elif first and not first[1]:
            unseen.append(_unseen(self.start_ms, steps[0].since_ms if steps else self.lives[0][1], GONE_BEFORE))
        elif first and first[1] < self.stock[self.agent, number]:
            unseen.append(_unseen(self.start_ms, first[0], GONE_BEFORE))
        if (self.agent, slot) in FUEL:
            unseen += [_unseen(since, until, NO_CHARGE_SHOWN) for since, until in self.lives]
        if self.agent == ACTS_AFTER_DEATH and self.died_ms is not None:
            unseen.append(_unseen(self.died_ms, self.end_ms, AFTER_DEATH))
        if (self.agent, slot) in SHARED:
            unseen += [_unseen(since, until, SHARED_CHARGE) for since, until in self.lives]
        uses = [] if (self.agent, slot) in SHARED else self._uses(steps, number, slot)
        return {
            "state": USED if uses else NOT_SEEN if unseen else NOT_USED,
            "uses": uses,
            "back_ms": [step.at_ms for step in steps if step.after > step.before],
            "left": last[1],  # in the last clear picture of the player's life, taken at last_seen_ms
            "last_seen_ms": last[0],
            "not_seen": _joined(unseen),
        }

    def _late(self, first_ms: int) -> bool:
        """Whether something could have been used before the first picture. The cards take a moment to slide in."""

        return first_ms > self.start_ms + FRAME_MS

    def _uses(self, steps: Sequence[_Step], number: int, slot: str) -> list[dict[str, Any]]:
        uses: list[dict[str, Any]] = []
        back = False
        for step in steps:
            if step.after > step.before:
                back = True
                continue
            if uses and (self.agent, number) == BULLETS and step.at_ms - uses[-1]["last_ms"] <= SPELL_MS:
                uses[-1].update(
                    last_ms=step.at_ms, charges=uses[-1]["charges"] + step.before - step.after, left=step.after)
                continue
            uses.append({
                "at_ms": step.at_ms,  # the first picture without the charge
                "since_ms": step.since_ms,  # the last picture with it
                "last_ms": step.at_ms,  # the last of several shots
                "charges": step.before - step.after,
                "left": step.after,
                "maybe_same_device": back and (self.agent, slot) in TAKEN_BACK,
            })
        return uses

    def _ultimate(self) -> dict[str, Any]:
        """When the ultimate was ready, when it was used, and whether its player died with it.

        A dead player's card shows it too, and a death can fill it. So it was ready at the death only when the last
        picture before and the first one after both show it ready, and not ready only when neither does.
        """

        clear = [(look.at_ms, look.card["ultimate_ready"], _whole(look.card)) for look in self.looks]
        clear = [(at, int(ready), whole) for at, ready, whole in clear if ready is not None]
        steps, doubtful, (full_ms, full) = _steps(clear)
        unseen = [_unseen(a, self.end_ms if b is None else b, UNCLEAR) for a, b in doubtful]
        living = {look.at_ms for look in self.looks if look.card["alive"]}
        last_ms, last = _steps([one for one in clear if one[0] in living])[2]
        after = next((ready for at, ready, _ in clear if self.died_ms is not None and at >= self.died_ms), None)
        if self.died_ms is not None and last and after is None:
            unseen.append(_unseen(last_ms, self.died_ms, BEFORE_DEATH))
        unseen += self._gaps([one[0] for one in clear], self.start_ms, self.end_ms)
        ready, used, used_since = [], [], []
        runs, filled = RUNS_MS.get(self.agent, 0), self.start_ms
        for step in steps:
            if step.after:
                ready.append(step.at_ms)
                filled = step.since_ms
            elif self.agent == ACTS_AFTER_DEATH or any(a <= step.since_ms and step.at_ms < b for a, b in self.lives):
                used.append(step.at_ms)
                used_since.append(max(filled, step.since_ms - runs))
            else:
                dies = any(a <= step.since_ms < b <= step.at_ms for a, b in self.lives)
                unseen.append(_unseen(max(filled, step.since_ms - runs), step.at_ms, BEFORE_DEATH if dies else UNCLEAR))
        # Phoenix uses it alive and Clove only after death, and may be back when the round ends.
        died = self.died_ms is not None or len(self.lives) > 1
        if runs and full and (died if self.agent == ACTS_AFTER_DEATH else self.died_ms is None):
            unseen.append(_unseen(max(filled, full_ms - runs), self.end_ms, MAYBE_RUNNING))
        at_start = None
        if clear:
            first_ms, first, _ = clear[0]
            if first:
                ready.insert(0, first_ms)
            if not self._late(first_ms) or first and first_ms - self.start_ms < LAST_MS:  # none fills that fast
                at_start = bool(first)
            elif not first:
                unseen.append(_unseen(self.start_ms, first_ms, GONE_BEFORE))
        return {
            "ready_ms": ready[0] if ready else None,
            "ready_at_start": at_start,
            "used_ms": used,  # the first picture without a full ring
            "used_since_ms": used_since,  # for each, the earliest moment it can have been used
            "ready_last": None if last is None else bool(last),  # in the last clear picture of a living player
            "last_seen_ms": last_ms,
            "ready_at_death": bool(last) if last is not None and last == after else None,
            "not_seen": _joined(unseen),
        }

    def _gaps(self, times: Sequence[int], since: int, until: int) -> list[dict[str, Any]]:
        """The stretches without a clear picture that are too long to say that nothing happened."""

        edges = [since, *times, until]
        ends = until == self.end_ms and (self.died_ms is None or self.agent == ACTS_AFTER_DEATH)
        return [_unseen(a, b, self._why(a, b)) for a, b in zip(edges, edges[1:])
                if b - a > (LAST_MS if ends and b == until else WATCHED_MS) or not times]

    def _why(self, since: int, until: int) -> str:
        if any(since < look.at_ms < until for look in self.looks):
            return UNCLEAR
        near = [row for row in self.not_read if row["since_ms"] <= until and row["until_ms"] >= since]
        if near:
            return max(near, key=lambda row: min(until, row["until_ms"]) - max(since, row["since_ms"]))["why"]
        return NOT_SHOWN if any(since < at < until for at in self.taken) else NOT_READ


def _whole(card: Mapping[str, Any]) -> bool:
    return None not in (*card["charges"], card["ultimate_ready"]) or card["alive"] is False


def _unseen(since: int | None, until: int | None, why: str) -> dict[str, Any]:
    return {"since_ms": since, "until_ms": until, "why": why}


def _joined(unseen: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The stretches in order of time, those that overlap for one reason as one."""

    joined: list[dict[str, Any]] = []
    for row in sorted(unseen, key=lambda row: (row["since_ms"], row["until_ms"])):
        same = next((one for one in joined if one["why"] == row["why"] and one["until_ms"] >= row["since_ms"]), None)
        if same:
            same["until_ms"] = max(same["until_ms"], row["until_ms"])
        else:
            joined.append(row)
    return joined


def _steps(
    clear: Sequence[tuple[int, int, bool]],
) -> tuple[list[_Step], list[tuple[int, int | None]], tuple[int | None, int | None]]:
    """The changes of a count that are sure, the stretches with a change that is not, and the last sure count.

    `clear` has the time, the count and whether the whole card was clear. A stretch ends with None when no later
    picture settles it. The last sure count comes with the time of its last picture.
    """

    steps: list[_Step] = []
    doubtful: list[tuple[int, int | None]] = []
    if not clear:
        return steps, doubtful, (None, None)
    last, level, _ = clear[0]
    for index, (at, count, whole) in enumerate(clear[1:], 1):
        if count != level:
            stays = next((k for k in range(index, len(clear)) if clear[k][0] - at >= HOLD_MS), None)
            # A picture long after this one can show a later change.
            if stays is not None and clear[stays][0] - at > WATCHED_MS:
                stays = None
            later = [one[1] for one in clear[index : stays + 1]] if stays is not None else []
            if later and max(later) < level:
                new = max(later)
            elif count > level and whole or later and min(later) > level:
                new = count if whole else min(later)
            else:
                doubtful.append((last, clear[index + 1][0] if index + 1 < len(clear) else None))
                continue
            steps.append(_Step(last, at, level, new))
            level = new
        last = at
    return steps, doubtful, (last, level)
