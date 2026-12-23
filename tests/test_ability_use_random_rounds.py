"""Ability use against made-up rounds whose truth is known: every value that is told as sure has to be right.

Left out on purpose, because one picture a second cannot show it: a charge used and refilled, or an ultimate filled
and used, between two pictures next to each other; a use or a death after the last clear picture of a round; a last
picture in which something covers a card so that it passes for a dead player's.
"""
from __future__ import annotations

import unittest

from hypothesis import given, settings
from hypothesis import strategies as st

from tests.test_ability_use import DEAD, START, card, player, saved
from wayfinder.extraction.ability_use import NOT_USED, RoundSpan, facts
from wayfinder.extraction.player_cards import SLOTS

FULL = {"sova": (1, 2, 1), "omen": (2, 1, 2), "killjoy": (2, 1, 1)}
FADES_MS = 700  # before a death, the marks of a card can already be gone


def at(rows, moment):
    """The value that holds at a moment, of rows of (since, value)."""

    return [value for since, value in rows if since <= max(moment, 0)][-1]


class Truth:
    """One player's round: what they had from which millisecond on."""

    def __init__(self, agent, bought, ready, events):
        self.agent, self.charges, self.ready, self.alive = agent, [(0, bought)], [(0, ready)], [(0, True)]
        self.uses, self.ultimates, self.deaths = [], [], []
        filled = -10_000
        for ms, (what, slot) in sorted(events):
            now, alive, quiet = self.charges[-1][1], self.alive[-1][1], ms - self.ready[-1][0] > 5_000
            if what == "die" and alive:
                self.alive.append((ms, False))
                self.deaths.append(ms)
                if slot and not self.ultimates:  # a death gives a point
                    self.ready.append((ms, True))
            elif what == "return" and not alive and ms - self.deaths[-1] > 3_000:
                self.alive.append((ms, True))
            elif what == "fill" and quiet:
                self.ready.append((ms, True))
            elif what == "ultimate" and alive and self.ready[-1][1] and quiet:
                self.ready.append((ms, False))
                self.ultimates.append(ms)
            elif what in ("use", "refill") and alive and (not self.deaths or ms - self.alive[-1][0] > 1_500):
                used = what == "use"
                if used and now[slot] and ms - filled > 5_000:
                    self.uses.append((ms, slot))
                elif not used and now[slot] < FULL[agent][slot] and ms - self.charges[-1][0] > 5_000:
                    filled = ms
                else:
                    continue
                self.charges.append((ms, tuple(n + (-1 if used else 1) * (i == slot) for i, n in enumerate(now))))


@st.composite
def rounds(draw):
    """The length of a round, its player's truth and the pictures of their card."""

    end, agent = draw(st.integers(12_000, 50_000)), draw(st.sampled_from(sorted(FULL)))
    events = draw(st.lists(st.tuples(st.integers(1_500, end - 1), st.tuples(
        st.sampled_from(["use", "use", "use", "refill", "die", "die", "return", "return", "fill", "ultimate"]),
        st.integers(0, 2))), max_size=9))
    true = Truth(agent, tuple(draw(st.integers(0, most)) for most in FULL[agent]), draw(st.booleans()), events)
    hidden = draw(st.lists(st.tuples(st.integers(0, end - 1), st.integers(500, 25_000)), max_size=2))
    times = sorted({ms for ms in (*range(0, end, 1000), 500)
                    if not any(since <= ms < since + length for since, length in hidden)})
    pictures, spoilt = [], False
    for ms, after in zip(times, [*times[1:], None]):
        look = at(true.charges, ms) if at(true.alive, ms) else DEAD
        near = any(abs(ms - death) < 3_000 for death in true.deaths)
        if look is not DEAD and any(ms < death <= ms + FADES_MS for death in true.deaths):
            look = (0, 0, 0)
        ready = at(true.ready, ms)
        spoil = "no" if spoilt else draw(st.sampled_from(["no"] * 9 + ["unclear", "no ring", "covered"]))
        spoilt = spoil != "no"  # the picture after a spoilt one is clear
        if spoil == "covered" and after is not None and after - ms <= 2_000 and not near:
            look, ready = DEAD, None  # it passes for a dead player's card
        elif spoil in ("unclear", "no ring"):
            look, ready = look if spoil == "no ring" else None, None
        pictures.append((ms / 1000, [card(agent, look, ready=ready)]))
    return end, true, pictures


class RandomRoundTests(unittest.TestCase):
    @settings(max_examples=600, deadline=None, derandomize=True)
    @given(rounds())
    def test_every_sure_fact_is_right(self, made) -> None:
        end, true, pictures = made
        # Another round that shows every ability full, so that a missing charge can be noticed.
        other = [(100 + second, [card(true.agent, FULL[true.agent])]) for second in range(3)]
        (row,) = facts(saved(pictures + other), [RoundSpan(1, START, START + end)], [player("Ann", true.agent)])
        (found,) = row["players"]
        for number, slot in enumerate(SLOTS):
            self.check_ability(true, number, found["abilities"][slot])
        if found["died_ms"] is not None:
            self.assertFalse(at(true.alive, found["died_ms"] - START), "alive when they are said to have died")
        ultimate = found["ultimate"]
        self.assertLessEqual(len(ultimate["used_ms"]), len(true.ultimates))
        for since, used in zip(ultimate["used_since_ms"], ultimate["used_ms"], strict=True):
            self.assertTrue(any(since < START + ms <= used for ms in true.ultimates))
        if ultimate["ready_at_start"] is not None:
            self.assertEqual(ultimate["ready_at_start"], true.ready[0][1], "ready at the start")
        if ultimate["ready_at_death"] is not None:
            before = [ready for since, ready in true.ready if since < true.deaths[-1]]
            self.assertEqual(ultimate["ready_at_death"], before[-1], "ready at the death")

    def check_ability(self, true, number, ability) -> None:
        uses, last = [START + ms for ms, slot in true.uses if slot == number], ability["last_seen_ms"]
        for use in ability["uses"]:
            self.assertGreaterEqual(sum(use["since_ms"] < ms <= use["at_ms"] for ms in uses), use["charges"])
        told = [(use["since_ms"], use["at_ms"]) for use in ability["uses"]]
        told += [(gap["since_ms"], gap["until_ms"]) for gap in ability["not_seen"]]
        for ms in uses:
            self.assertTrue(last is not None and ms > last or any(a <= ms <= b for a, b in told), "a use passed over")
        if ability["state"] == NOT_USED:
            self.assertFalse([ms for ms in true.deaths if START + ms <= last])
        # A card that fades can hide a charge that came back since the picture before.
        if last is not None and not any(last - START < ms <= last - START + FADES_MS for ms in true.deaths):
            self.assertEqual(ability["left"], at(true.charges, last - START)[number], "left")


if __name__ == "__main__":
    unittest.main()
