"""Random orders of analyzing, correcting, leaving out, failing, damaging and finding a match, against a small model.

The model is written from the rules that a coach was promised, not from the code: every map of every published recording is
in the report, each of its rounds counts once, what a person said comes first, and a recording left out counts nowhere.
Set GROWING_REPORT_RUNS for more orders than the suite tries.
"""
from __future__ import annotations

import os
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest import mock

from hypothesis import HealthCheck, Phase, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, rule, run_state_machine_as_test

from backend.workflow import LocalWorkflowService
from tests.report_desk import SERIES, TEAM, desk
from wayfinder.indexer import SeriesMetadata, SourceBinding
from wayfinder.recorded_context import NOT_KNOWN_WINDOW

US, THEM = "Fnatic", "GiantX"
# Recording: its match, its map, and who won and which side it shows, round by round. a.mp4 and b.mp4 show one map.
REVIEWED = {"a.mp4": ("one", "Ascent", (US, US), ("attack", "attack")), "b.mp4": ("one", "Ascent", (US, THEM), ("defense", "attack")),
            "c.mp4": ("two", "Bind", (THEM, US), ("attack", "defense"))}
# What the app can read of the other recordings. e.mp4 shows a map of d.mp4 too, once its match is known.
READINGS = {"d.mp4": ({"Haven": ("us", "us", "them"), "Split": ("them", "us")}, {"Haven": ("us", "them", "them")}),
            "e.mp4": ({"Haven": ("us", "us", "us", "them")}, {"Haven": ("them", "us", "us")})}
ORDINALS = {"Haven": 1, "Split": 2}
ANY, FILM, PLACE = st.sampled_from((*REVIEWED, *READINGS)), st.sampled_from(tuple(REVIEWED)), st.integers(0, 4)
IN_THE_SUITE = 11
LEAST = {"analyzed again": 3, "side": 1, "winner": 1, "seen": 1, "name": 1, "opponent": 1, "app winner": 1, "clip lost": 1, "said in both": 1, "left out": 5, "taken back": 1, "failed": 2, "damaged": 2,
         "match found": 1, "left out and match found": 1, "same map twice": 3}


def settled(values):
    """One value for a round, from (said by a person, value) of every recording: a person first, and None when they differ."""

    known = [row for row in values if row[1] is not None]
    known = [row for row in known if row[0]] or known
    found = {value for _person, value in known}
    return found.pop() if len(found) == 1 else None


class Growing(RuleBasedStateMachine):
    done: Counter

    @initialize(names=st.sets(ANY, min_size=3), out=st.sets(ANY, max_size=2), talk=st.lists(st.tuples(
        st.sampled_from(("name", "opponent", "side", "winner", "seen")), PLACE, st.integers(0, 1)), max_size=4))
    def begin(self, names, out, talk):
        self.done["orders"] += 1
        self.context = desk()
        self.desk = self.context.__enter__()
        for name, (match, official_map, winners, sides) in REVIEWED.items():
            self.desk.recording(name, match, official_map, winners, sides)
        self.published: dict = {}  # recording: what its newest published result shows
        self.left, self.damaged = set(), {}
        # What people said, in the order they said it: (field, recording, round or None) to (when, value).
        self.said: dict = {}
        self.said_so_far = 0
        self.lost_clips = {}
        # Recordings with a replay where a person had corrected what is seen. The two contradict each other.
        self.stuck = set()
        self.window = {"d.mp4": self.desk.window, "e.mp4": NOT_KNOWN_WINDOW}
        self.games: dict = {}
        for name in sorted(names):
            self.add(name, 0)
        for name in sorted(names & out):
            self.leave(name, True)
        self.check()
        # Left to luck, few orders correct one thing in both recordings of a map.
        for field, place, other in talk:
            {"name": lambda: self.say_name(place, 1 + other), "opponent": lambda: self.say_opponent(place, 1 + other),
             "side": lambda: self.say_side(place, 1, ("attack", "defense")[other]), "winner": lambda: self.say_winner(place, 1, (US, THEM)[other]),
             "seen": lambda: self.say_seen(place, 1, ("B Main", "C Main")[other])}[field]()

    def one_of(self, names, place):
        """One of these recordings that is published, or None. So few steps are lost on one that is not there yet."""

        found = sorted(self.published.keys() & names)
        return found[place % len(found)] if found else None

    def teardown(self):
        if hasattr(self, "context"):
            self.context.__exit__(None, None, None)

    def in_event(self, name):
        return self.window.get(name, self.desk.window) == self.desk.window

    # What people and the app do.

    @rule(name=ANY, reading=st.integers(0, 1))
    def analyze(self, name, reading):
        if name in self.lost_clips or name in self.stuck or name in self.damaged and any(key[1] == name for key in self.said):
            return  # A corrected analysis whose file is damaged is not made again, and that is not about this report.
        self.done["analyzed again"] += name in self.published
        self.add(name, reading)
        self.check()

    def add(self, name, reading):
        if name in REVIEWED:
            batch = self.desk.run(name)
            assert batch["status"] == "completed", batch["sources"][0]["error"]
            assert batch["sources"][0]["left_out"] == (name in self.left)
            self.published[name] = True
        else:
            maps, known = READINGS[name][reading], self.in_event(name)
            ids = self.desk.app_read(name, *(
                ("three", ORDINALS[official_map], official_map, winners) if known else (None, 1, "unknown map 1", winners)
                for official_map, winners in maps.items()), window=self.window[name])
            self.games.update({(name, official_map): game for official_map, game in zip(maps, ids)})
            self.published[name] = maps
        self.damaged.pop(name, None)

    def say(self, field, name, number, value, act):
        """A person says something. What the app refuses to save was never said."""

        count = lambda: self.desk.stored_corrections()
        before = count()
        try:
            act()
        except ValueError:
            if count() == before:
                self.done[f"{field} refused"] += 1
                return
            assert field == "seen", "a correction was saved, and then the app failed"
            self.stuck.add(name)
            self.done["contradiction"] += 1
        self.said_so_far += 1
        self.said[field, name, number] = self.said_so_far, value
        self.done[field] += 1
        twin = {"a.mp4": "b.mp4", "b.mp4": "a.mp4", "d.mp4": "e.mp4", "e.mp4": "d.mp4"}.get(name)
        self.done["said in both"] += (field, twin, number) in self.said
        self.check()

    def whole(self, name=None):
        broken = self.damaged.keys() | self.lost_clips.keys() | self.stuck
        return not broken if name is None else name not in broken

    @rule(place=PLACE, number=st.integers(1, 2), side=st.sampled_from(("attack", "defense")))
    def say_side(self, place, number, side):
        # The side that the recording shows is what a person says who takes an earlier correction back.
        if (name := self.one_of(REVIEWED.keys(), place)) and self.whole(name):
            self.say("side", name, number, side, lambda: self.desk.say(name, "side", number, side=side))

    @rule(place=PLACE, number=st.integers(1, 2), winner=st.sampled_from((US, THEM)))
    def say_winner(self, place, number, winner):
        if (name := self.one_of(REVIEWED.keys(), place)) and self.whole(name):
            self.say("winner", name, number, "us" if winner == US else "them", lambda: self.desk.say(name, "score", number, winner=winner.casefold()))

    @rule(place=PLACE, number=st.integers(1, 2), what=st.sampled_from(("B Main", "C Main", "replay")))
    def say_seen(self, place, number, what):
        if (name := self.one_of(REVIEWED.keys(), place)) and self.whole(name):
            self.say("seen", name, number, what, lambda: self.desk.say(name, "live_replay", number, broadcast_state="replay")
                     if what == "replay" else self.desk.say_seen(name, number, what))

    @rule(place=PLACE, number=st.integers(1, 2), winner=st.sampled_from(("target_team", "opponent")))
    def say_app_winner(self, place, number, winner):
        name = self.one_of(READINGS.keys(), place)
        if name and self.whole(name):
            self.say("app winner", name, number, "us" if winner == "target_team" else "them", lambda: self.desk.service.correct_reading(
                map_game_id=self.games[name, "Haven"], key=f"round:{(2 * number - 1) * 4_500}", change={"winner": winner},
                author="analyst", reason="seen"))

    @rule(place=PLACE, which=st.integers(0, 2))
    def say_name(self, place, which):
        self.say_about_map(place, "name", which)

    @rule(place=PLACE, which=st.integers(0, 2))
    def say_opponent(self, place, which):
        self.say_about_map(place, "opponent", which)

    def say_about_map(self, place, field, which):
        name = self.one_of(self.published.keys(), place)
        if not self.whole(name) or not self.in_event(name):
            return
        shown = REVIEWED[name][1] if name in REVIEWED else "Haven"
        # The first one is what the recording shows, so it takes an earlier correction back.
        value = (shown, f"{shown} North", f"{shown} South")[which] if field == "name" else ("giantx", "Karmine", "Heretics")[which]
        if name in READINGS:
            self.desk.service._rebuild_reports({(TEAM.casefold(), self.desk.window): TEAM})
        self.say(field, name, None, value, lambda: self.desk.say_about(
            name if name in REVIEWED else self.games[name, "Haven"], field, value))

    @rule(place=PLACE)
    def lose_a_clip(self, place):
        name = self.one_of(REVIEWED.keys(), place)
        # Nothing uses the clip of a round that is a replay.
        if name and name not in self.damaged and name not in self.lost_clips and self.said.get(("seen", name, 1), (0, ""))[1] != "replay":
            path = self.desk.clip_file(name)
            self.lost_clips[name] = path, path.read_bytes()
            path.write_bytes(b"other")
            self.done["clip lost"] += 1
            self.check()

    @rule(place=PLACE, again=st.booleans(), twice=st.booleans())
    def choose(self, place, again, twice):
        name = self.one_of(self.published.keys(), place)
        left = (name in self.left) == again  # What they chose already, or the other way.
        for _click in range(1 + twice):
            self.leave(name, left)
        self.check()

    @rule(place=PLACE)
    def take_back(self, place):
        if name := self.one_of(self.left, place):
            self.leave(name, False)
            self.check()

    def leave(self, name, left):
        self.desk.service.leave_out(target_team=TEAM, meta_window_id=self.window.get(name, self.desk.window),
                                    source_id=self.desk.source_id(name), left_out=left)
        self.done["left out"] += left
        self.done["taken back"] += not left and name in self.left
        (self.left.add if left else self.left.discard)(name)

    @rule(name=FILM, stops=st.booleans())
    def fail(self, name, stops):
        error = KeyboardInterrupt() if stops else RuntimeError("the disk is full")
        with mock.patch.object(LocalWorkflowService, "_analyze_source", side_effect=error):
            try:
                self.desk.run(name)
            except KeyboardInterrupt:
                pass
        self.done["failed"] += 1
        self.check()

    @rule(place=PLACE)
    def damage(self, place):
        name = self.one_of(self.published.keys(), place)
        if name not in self.damaged and name not in self.lost_clips and self.in_event(name):
            path = self.desk.result_file(name)
            self.damaged[name] = path, path.read_bytes()
            path.write_bytes(b"{}")
            self.done["damaged"] += 1
            self.check()

    @rule()
    def repair(self):
        if not self.damaged and not self.lost_clips:
            return
        for path, content in (*self.damaged.values(), *self.lost_clips.values()):
            path.write_bytes(content)
        self.damaged.clear()
        self.lost_clips.clear()
        self.check()

    @rule()
    def find_match(self):
        """The app finds that e.mp4 shows the first map of the match of d.mp4."""

        if "e.mp4" not in self.published or self.in_event("e.mp4") or not self.whole():
            return
        service, sha256 = self.desk.service, self.desk.history.sha("e.mp4")
        real = service.recorded_context
        key, window = f"{SERIES}-three", next(row for row in real.windows if row.id == self.desk.window)
        length = 9_000 * 10
        binding = SourceBinding(key, 1, "scoreboard", key, "FNC", "recording", None, 0, length, "unreviewed_candidate")
        context = SimpleNamespace(
            source_window=lambda _sha: window, source_maps=lambda _sha: {(key, 1)}, is_official=lambda _sha: True,
            several_official=lambda _sha: None, source_segments=lambda _sha: (), source_binding=lambda _sha: binding,
            official_record=lambda *_args: None, map_game_context=lambda *_args: {"official_map": "Haven"},
            metadata=SimpleNamespace(series=(SeriesMetadata(key, ("fnatic", "giantx"), ("Haven", "Split")),)))
        service._keep_matches(sha256, context)
        self.window["e.mp4"] = self.desk.window
        self.done["match found"] += 1
        self.done["left out and match found"] += "e.mp4" in self.left
        self.check()

    # What a coach was promised.

    def about(self, field, names, number=None):
        """What people said about this in any recording of a map that nobody left out, the last one last."""

        return [value for _when, value in sorted(self.said[field, name, number] for name in names if (field, name, number) in self.said)]

    def named(self, names, shown):
        """The name and the opponent of a map in these recordings: the newest name, and no opponent out of two."""

        opponents = {value for value in self.about("opponent", names)}
        return (self.about("name", names) or [shown])[-1], "giantx" if not opponents else opponents.pop() if len(opponents) == 1 else "Unknown"

    def check(self):
        self.done["checks"] += 1
        there = {name for name in self.published if name not in self.left and self.in_event(name)}
        counted = there - self.damaged.keys() - self.lost_clips.keys() - self.stuck
        report = self.desk.report()
        self.done["same map twice"] += {"a.mp4", "b.mp4"} <= counted or {"d.mp4", "e.mp4"} <= counted
        listed = {row["name"]: row for row in report["recordings"]}
        for name in self.published:
            if self.in_event(name):
                assert listed[name]["left_out"] == (name in self.left), listed[name]
                assert (listed[name]["state"] == "in_report") == (name in counted), listed[name]
                if name in there and name not in counted and name not in self.damaged:
                    assert "no longer fits" in listed[name]["text"] or name in self.lost_clips and "one of its clips" in listed[name]["text"], listed[name]
            else:
                assert name not in listed, listed[name]
        rows = report["round_explorer"]["rounds"]
        if self.damaged and not counted and not (self.lost_clips.keys() | self.stuck) & there:
            # An earlier saved copy may still be shown then, but only of what is damaged, no round twice, and the list says so.
            matches = {REVIEWED[name][0] for name in self.damaged.keys() & REVIEWED.keys() - self.left}
            assert len(rows) <= 2 * len(matches), "a recording left out is back, or a round counts twice"
            states = {row["state"] for row in report["recordings"] if row["name"] in self.damaged.keys() - self.left}
            assert states <= {"damaged", "failed", "running"}, states
            return
        self.check_reviewed(report, rows, there, counted, listed)
        self.check_app_read(report, there, counted)

    def check_reviewed(self, report, rows, there, counted, listed):
        assert len({(row["map_game_id"], row["round_number"]) for row in rows}) == len(rows), "a round counts twice"
        rounds = {(row["official_map"], row["round_number"]): row for row in rows}
        promised = set()
        proven = 0
        for match in {REVIEWED[name][0] for name in counted & REVIEWED.keys()}:
            names = [name for name in sorted(there & REVIEWED.keys()) if REVIEWED[name][0] == match]
            shows = [name for name in names if name in counted]
            called, opponent = self.named(names, REVIEWED[names[0]][1])
            for name in names:
                assert [(row["official_map"], row["opponent"]) for row in listed[name]["maps"]] in ([], [(called, opponent)]), listed[name]
            for number in (1, 2):
                promised.add((called, number))
                row = rounds.get((called, number))
                assert row is not None, f"round {number} of {called} is missing from {sorted(rounds)}"
                assert row["opponent"] == opponent, row["opponent"]
                side = settled([(True, value) for value in self.about("side", names, number)]
                               or [(False, REVIEWED[name][3][number - 1]) for name in shows]) or "unknown"
                assert row["side"] == side, f"side {row['side']}, promised {side}"
                people = self.about("winner", names, number)
                winner = settled([(True, value) for value in people]
                                 or [(False, "us" if REVIEWED[name][2][number - 1] == US else "them") for name in shows])
                result = (row["outcome"] or {}).get("value")
                seen = [self.said["seen", name, number] for name in shows if ("seen", name, number) in self.said]
                # A result needs a clip that proves it, and the clip of a corrected round or opponent may not.
                assert result in ({None, "won" if winner == "us" else "lost"} if winner else {None}), f"{result}, promised {winner}"
                if not people and not seen and opponent == "giantx" and not self.about("opponent", names):
                    assert (result is None) == (winner is None), f"{result}, promised {winner}"
                proven += result is not None
                values = [one["value"] for one in row["observations"]]
                last = max(seen)[1] if seen else None
                kept = [] if last == "replay" else ["A Main->B Site", *([last] if last else [])]
                assert values == kept, f"seen {values}, promised {kept}"
        assert promised == set(rounds), f"rounds {sorted(rounds)}, promised {sorted(promised)}"
        for claim in report["emergency_brief"]["strengths"] + report["emergency_brief"]["weaknesses"]:
            if "general" in claim["label"]:
                assert claim["denominator"] == proven, claim
        books = {row["official_map"]: (len(row["map_games"]), row["round_count"]) for row in report["map_playbooks"] if row["map_games"]}
        expected = {called: (1, 2) for called, _number in promised}
        for official_map in {official_map for name in counted & READINGS.keys() for official_map in self.published[name]}:
            expected[self.app_name(there, official_map)[0]] = 1, 0
        assert books == expected, f"playbooks {books}, promised {expected}"

    def app_name(self, there, official_map):
        names = [name for name in sorted(there & READINGS.keys()) if (name, official_map) in self.games]
        return self.named(names, official_map) if official_map == "Haven" else (official_map, "giantx")

    def check_app_read(self, report, there, counted):
        promised = {}
        for official_map in {official_map for name in counted & READINGS.keys() for official_map in self.published[name]}:
            shows = [name for name in sorted(counted & READINGS.keys()) if official_map in self.published[name]]
            rounds = [settled([(said is not None, said[1] if said else self.published[name][official_map][number - 1])
                               for name in shows if number <= len(self.published[name][official_map])
                               for said in [self.said.get(("app winner", name, number)) if official_map == "Haven" else None]])
                      for number in range(1, 1 + max(len(self.published[name][official_map]) for name in shows))]
            promised[self.app_name(there, official_map)[0]] = rounds.count("us"), len(rounds) - rounds.count(None)
            called = {(row["official_map"], row["opponent"]) for row in report["machine_read_rounds"]["rounds"]
                      if int(row["map_game_id"]) in {self.games[name, official_map] for name in shows}}
            name, opponent = self.app_name(there, official_map)
            assert {(one, other.casefold()) for one, other in called} == {(name, opponent.casefold())}, (called, name, opponent)
        part = report["machine_read_rounds"]
        found = {row["official_map"]: (row["count"], row["out_of"]) for row in part.get("claims", ())
                 if row["kind"] == "rounds_won" and row["side"] == "attack" and row["official_map"]}
        assert found == promised, f"the app's rounds {found}, promised {promised}"
        assert "unknown_match" not in part, "a map without a match is in the report of an event"


class GrowingReportRandomOrderTests(unittest.TestCase):
    def test_every_order_gives_the_report_that_was_promised(self):
        runs = int(os.environ.get("GROWING_REPORT_RUNS", IN_THE_SUITE))
        machine = type("Orders", (Growing,), {"done": Counter()})
        # One order by hand, because luck can leave these steps out.
        order = machine()
        order.begin({*REVIEWED, *READINGS}, {"e.mp4"}, [("name", 0, 0), ("name", 1, 1)])
        order.find_match()
        order.take_back(0)
        for name in ("a.mp4", "c.mp4", "d.mp4"):
            order.analyze(name, 1)
        order.teardown()
        run_state_machine_as_test(machine, settings=settings(
            max_examples=runs, stateful_step_count=12, deadline=None, database=None, derandomize=runs == IN_THE_SUITE,
            report_multiple_bugs=False,
            # A long run names the first order that fails at once. The short one shortens it to the fewest steps.
            phases=tuple(Phase) if runs == IN_THE_SUITE else (Phase.generate,), suppress_health_check=list(HealthCheck)))
        if runs != IN_THE_SUITE:
            return print(dict(machine.done))
        few = {kind: machine.done[kind] for kind, least in LEAST.items() if machine.done[kind] < least}
        self.assertFalse(few, f"too few steps got through, of at least {LEAST}")


if __name__ == "__main__":
    unittest.main()
