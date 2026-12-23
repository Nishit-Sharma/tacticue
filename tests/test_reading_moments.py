"""A corrected round or kill is found again in another reading of the same recording, or said to be in doubt."""
from __future__ import annotations

import random
import unittest
from collections import Counter

from wayfinder.reading_moments import Unclear, find, kills_of, moment, surroundings
from wayfinder.round_facts import kill_key, round_key

PLAYERS = [f"player {index}" for index in range(10)]


def kill(at, victim, truth=None, killer="ace"):
    return {"id": f"{at}:{victim}:{truth}", "timestamp_ms": at, "truth": truth,
            "attributes": {"vision_kind": "kill", "vision_value": {"killer": killer, "victim": victim}}}


def row(start, end, kills=(), number=1, truth=()):
    return {"number": number, "start_ms": start, "end_ms": end, "observations": list(kills), "truth": set(truth)}


class Recording:
    """What really happened: rounds, and in each the kills of different players. Readings of it are wrong in many ways."""

    def __init__(self, rng):
        self.rng, self.rounds, at = rng, [], 0
        for index in range(rng.randint(2, 4)):
            start, at = at, at + rng.randint(30_000, 100_000)
            victims, times, second = rng.sample(PLAYERS, rng.randint(0, 7)), [], start + rng.randint(8_000, 12_000)
            for _victim in victims:
                times.append(second)
                second += rng.choice((rng.randint(100, 1_600), rng.randint(1_600, 5_000)))
            at = max(at, second + 7_000)
            self.rounds.append((start, at, [(f"{index}:{victim}", when, victim) for victim, when in zip(victims, times)]))

    def read(self, *, badly):
        """A reading with many errors, or with one wrong kill in a round at most. Times always differ a little."""
        rng, rows, shift = self.rng, [], self.rng.choice((0, 0, 4))
        for index, (start, end, kills) in enumerate(self.rounds):
            seen, wrong = [], rng.randrange(len(kills)) if kills else None
            for place, (truth, when, victim) in enumerate(kills):
                error = rng.choices(("", "missed", "unnamed", "misread", "twice"), (65, 15, 10, 5, 5))[0] if (
                    badly or place == wrong) else ""
                if error == "missed":
                    continue
                name = {"unnamed": None, "misread": f"misread {rng.random()}"}.get(error, victim)
                when += rng.choice((0, rng.randint(-600, 600) if badly else rng.randint(-200, 200)))
                seen.append(kill(when, name, truth))
                if error == "twice":
                    seen.append(kill(when + rng.randint(100, 1_400), rng.choice((name, None)), truth))
            seen.sort(key=lambda item: item["timestamp_ms"])
            what = rng.choices(("whole", "part", "split", "lost", "joined"), (75, 8, 6, 5, 6))[0]
            if what == "lost":
                continue
            if what == "joined" and rows and rows[-1]["end_ms"] == start:
                rows[-1].update(end_ms=end, observations=rows[-1]["observations"] + seen, truth=rows[-1]["truth"] | {index})
                continue
            if what == "part":
                start = rng.randint(start, (start + end) // 2)
            cuts = [start, rng.randint(start + 5_000, end - 5_000), end] if what == "split" else [start, end]
            for since, until in zip(cuts, cuts[1:]):
                rows.append(row(since, until, [item for item in seen if since <= item["timestamp_ms"] < until],
                                index + 1 + shift + len(cuts) * (since != start), {index}))
        return rows


class FoundAgainTests(unittest.TestCase):
    def outcomes(self, *, badly):
        """What became of every correction of the first reading in the second one, and the wrong ones."""
        outcomes, wrong = Counter(), []
        for seed in range(1_500):
            rng = random.Random(seed)
            recording = Recording(rng)
            before, after = recording.read(badly=badly), recording.read(badly=badly)
            for old in before:
                self.follow_round(seed, old, before, after, outcomes)
                for target in kills_of(old):
                    try:
                        self.follow_kill(seed, target, before, after, outcomes)
                    except AssertionError as error:
                        wrong.append(str(error))
        return outcomes, wrong

    def test_with_few_errors_a_correction_never_lands_on_another_round_or_kill(self):
        outcomes, wrong = self.outcomes(badly=False)
        self.assertEqual(wrong, [])
        # It may not be right by giving up: most are found, and few are in doubt.
        for kind, found in (("kill", .8), ("round", .65)):
            total = sum(count for (each, _result), count in outcomes.items() if each == kind)
            self.assertGreater(outcomes[kind, "found"], found * total, outcomes)

    def test_with_an_error_in_every_third_kill_nearly_none_does(self):
        outcomes, wrong = self.outcomes(badly=True)
        self.assertLess(len(wrong), .01 * sum(count for (kind, _result), count in outcomes.items() if kind == "kill"))

    def follow_round(self, seed, old, before, after, outcomes):
        key = round_key(old)
        self.assertIs(find(key, before, around=surroundings(key, before, old))[0], old)
        try:
            found, _none = find(key, after, around=surroundings(key, before, old))
        except Unclear as unclear:
            self.assertTrue(unclear.rows)
            outcomes["round", "unclear"] += 1
            return
        outcomes["round", "found" if found else "gone"] += 1
        if found:
            # The end of a round decides who won it, whatever was read of its beginning.
            self.assertEqual(max(found["truth"]), max(old["truth"]), (seed, key))

    def follow_kill(self, seed, target, before, after, outcomes):
        key = kill_key(target)
        try:
            around = surroundings(key, before, *find(key, before))
        except Unclear:  # Two kills without a name at one moment cannot be told apart, so none can be corrected.
            return
        self.assertIs(find(key, before, around=around)[1], target, (seed, key))
        read_twice = 1 < sum(item["truth"] == target["truth"] for each in before for item in kills_of(each))
        same = not read_twice and [item for each in after for item in kills_of(each) if item["truth"] == target["truth"]]
        try:
            _row, found = find(key, after, around=around)
        except Unclear as unclear:
            outcomes["kill", "unclear"] += 1
            return
        outcomes["kill", "found" if found else "gone"] += 1
        if found and found["truth"] != target["truth"]:
            # Only one that had not been read before, in the place of one that is gone, and one of them has no name. Nothing
            # tells them apart.
            self.assertFalse(same, (seed, key))
            self.assertIn(None, [item["attributes"]["vision_value"]["victim"] for item in (found, target)], (seed, key))
            self.assertNotIn(found["truth"], [item["truth"] for each in before for item in kills_of(each)], (seed, key))
            outcomes["kill", "taken for it"] += 1
        if not found:
            self.assertFalse(same, (seed, key))


class NamedMomentTests(unittest.TestCase):
    def test_a_doubtful_one_is_never_chosen(self):
        two = [row(0, 60_000, [kill(9_000, None), kill(9_000, None)]), row(60_000, 120_000), row(60_000, 120_000, number=2)]
        for name, key in (("two kills without a name at one moment", "kill:9000:"),
                          # The scoreboard never shows either of them, so both are saved with the time between their neighbors.
                          ("two rounds at one time", "round:90000")):
            with self.subTest(name), self.assertRaises(Unclear):
                find(key, two)
        for key in ("nothing", "round:", "round:-5", "kill:9000", "rounds:9000"):
            with self.subTest(key), self.assertRaises(ValueError):
                moment(key)

    def test_a_kill_that_a_person_added_is_found_when_the_app_reads_it_too(self):
        before = [row(0, 60_000, [kill(9_800, "player 2")])]
        key = "kill:9000:"
        around = surroundings(key, before, before[0])
        again = kill(9_300, "player 1")
        for name, kills, expected in (
                ("not read", [kill(9_800, "player 2")], None),
                ("read now", [again, kill(9_800, "player 2")], again)):
            with self.subTest(name):
                self.assertIs(find(key, [row(0, 60_000, kills)], around=around, victim="player 1")[1], expected)

    def test_two_rounds_shown_as_one_and_one_shown_as_two_are_in_doubt(self):
        one, two, both = row(0, 60_000), row(60_000, 120_000, number=2), row(0, 120_000)
        late = [row(0, 105_000), row(105_000, 120_000, number=2)]
        for name, before, after in (("joined", [one, two], [both]), ("split", [both], [one, two]), ("split late", [both], late)):
            with self.subTest(name), self.assertRaises(Unclear) as raised:
                key = round_key(before[0])
                find(key, after, around=surroundings(key, before, before[0]))
            self.assertEqual(raised.exception.rows, after)


if __name__ == "__main__":
    unittest.main()
