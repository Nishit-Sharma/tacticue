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
IN_THE_SUITE = 14
LEAST = {"analyzed again": 3, "corrected": 3, "app corrected": 3, "left out": 5, "taken back": 1, "failed": 2, "damaged": 2,
         "match found": 1, "left out and match found": 1, "same map twice": 3}


def settled(values):
    """One value for a round, from (said by a person, value) of every recording: a person first, and None when they differ."""

    known = [row for row in values if row[1] is not None]
    known = [row for row in known if row[0]] or known
    found = {value for _person, value in known}
    return found.pop() if len(found) == 1 else None


class Growing(RuleBasedStateMachine):
    done: Counter

    @initialize(names=st.sets(ANY, min_size=3), out=st.sets(ANY))
    def begin(self, names, out):
        self.done["orders"] += 1
        self.context = desk()
        self.desk = self.context.__enter__()
        for name, (match, official_map, winners, sides) in REVIEWED.items():
            self.desk.recording(name, match, official_map, winners, sides)
        self.published: dict = {}  # recording: what its newest published result shows
        self.left, self.damaged = set(), {}
        self.sides, self.winners = {}, {}  # what people said, by recording, map and round
        self.window = {"d.mp4": self.desk.window, "e.mp4": NOT_KNOWN_WINDOW}
        self.games: dict = {}
        for name in sorted(names):
            self.add(name, 0)
        for name in sorted(names & out):
            self.leave(name, True)
        self.check()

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
        if name in self.damaged and any(key[0] == name for key in self.sides):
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

    @rule(place=PLACE, number=st.integers(1, 2), side=st.sampled_from(("attack", "defense")))
    def correct(self, place, number, side):
        name = self.one_of(REVIEWED.keys(), place)
        if name and not self.damaged:
            self.desk.correct(name, number, side=side)
            self.sides[name, number] = side
            self.done["corrected"] += 1
            self.check()

    @rule(place=PLACE, number=st.integers(1, 2), winner=st.sampled_from(("target_team", "opponent")))
    def correct_app(self, place, number, winner):
        name = self.one_of(READINGS.keys(), place)
        if name and name not in self.damaged:
            self.desk.service.correct_reading(map_game_id=self.games[name, "Haven"], key=f"round:{(2 * number - 1) * 4_500}",
                                              change={"winner": winner}, author="analyst", reason="seen")
            self.winners[name, number] = "us" if winner == "target_team" else "them"
            self.done["app corrected"] += 1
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
        if name not in self.damaged and self.in_event(name):
            path = self.desk.result_file(name)
            self.damaged[name] = path, path.read_bytes()
            path.write_bytes(b"{}")
            self.done["damaged"] += 1
            self.check()

    @rule()
    def repair(self):
        if not self.damaged:
            return
        for path, content in self.damaged.values():
            path.write_bytes(content)
        self.damaged.clear()
        self.check()

    @rule()
    def find_match(self):
        """The app finds that e.mp4 shows the first map of the match of d.mp4."""

        if "e.mp4" not in self.published or self.in_event("e.mp4") or self.damaged:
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

    def check(self):
        self.done["checks"] += 1
        counted = {name for name in self.published if name not in self.left and name not in self.damaged and self.in_event(name)}
        report = self.desk.report()
        self.done["same map twice"] += {"a.mp4", "b.mp4"} <= counted or {"d.mp4", "e.mp4"} <= counted

        if self.damaged and not counted:
            # An earlier saved copy may still be shown then, but only of what is damaged, and the list says so.
            damaged = {REVIEWED[name][1] for name in self.damaged.keys() & REVIEWED.keys() - self.left}
            assert {row["official_map"] for row in report["round_explorer"]["rounds"]} <= damaged, "a recording left out is back"
            states = {row["state"] for row in report["recordings"] if row["name"] in self.damaged.keys() - self.left}
            assert states <= {"damaged", "failed", "running"}, states
            return

        expected = {}
        for match in {REVIEWED[name][0] for name in counted & REVIEWED.keys()}:
            shows = [name for name in sorted(counted & REVIEWED.keys()) if REVIEWED[name][0] == match]
            for number in (1, 2):
                side = settled([((name, number) in self.sides, self.sides.get((name, number), REVIEWED[name][3][number - 1])) for name in shows])
                winner = settled([(False, REVIEWED[name][2][number - 1]) for name in shows])
                expected[REVIEWED[shows[0]][1], number] = (side or "unknown", winner and ("won" if winner == US else "lost"))
        rows = report["round_explorer"]["rounds"]
        shown = {(row["official_map"], row["round_number"]): (row["side"], (row["outcome"] or {}).get("value")) for row in rows}
        assert len(shown) == len(rows), "a round counts twice"
        assert shown == expected, f"reviewed rounds {shown}, promised {expected}"
        books = {row["official_map"]: (len(row["map_games"]), row["round_count"]) for row in report["map_playbooks"] if row["map_games"]}
        maps = {official_map for name in counted & READINGS.keys() for official_map in self.published[name]}
        assert books == {**{official_map: (1, 2) for official_map, _number in expected}, **{official_map: (1, 0) for official_map in maps}}, books
        # Every claim of the reviewed part counts out of those rounds and no others.
        for claim in report["emergency_brief"]["strengths"] + report["emergency_brief"]["weaknesses"]:
            if claim["scope"]["official_map"] is None and "general" in claim["label"]:
                assert claim["denominator"] == sum(outcome is not None for _side, outcome in expected.values()), claim

        promised = {}
        for official_map in maps:
            shows = [name for name in sorted(counted & READINGS.keys()) if official_map in self.published[name]]
            rounds = [settled([((name, number) in self.winners and official_map == "Haven",
                                self.winners.get((name, number)) if (name, number) in self.winners and official_map == "Haven"
                                else self.published[name][official_map][number - 1])
                               for name in shows if number <= len(self.published[name][official_map])])
                      for number in range(1, 1 + max(len(self.published[name][official_map]) for name in shows))]
            promised[official_map] = rounds.count("us"), len(rounds) - rounds.count(None)
        part = report["machine_read_rounds"]
        found = {row["official_map"]: (row["count"], row["out_of"]) for row in part.get("claims", ())
                 if row["kind"] == "rounds_won" and row["side"] == "attack" and row["official_map"]}
        assert found == promised, f"the app's rounds {found}, promised {promised}"
        assert "unknown_match" not in part, "a map without a match is in the report of an event"

        listed = {row["name"]: row for row in report["recordings"]}
        for name in self.published:
            if self.in_event(name):
                assert listed[name]["left_out"] == (name in self.left), listed[name]
                assert (listed[name]["state"] == "in_report") == (name in counted), listed[name]
            else:
                assert name not in listed, listed[name]


class GrowingReportRandomOrderTests(unittest.TestCase):
    def test_every_order_gives_the_report_that_was_promised(self):
        runs = int(os.environ.get("GROWING_REPORT_RUNS", IN_THE_SUITE))
        machine = type("Orders", (Growing,), {"done": Counter()})
        run_state_machine_as_test(machine, settings=settings(
            max_examples=runs, stateful_step_count=12, deadline=None, database=None, derandomize=runs == IN_THE_SUITE,
            report_multiple_bugs=False,
            # A long run names the first order that fails at once. The short one shortens it to the fewest steps.
            phases=tuple(Phase) if runs == IN_THE_SUITE else (Phase.generate,), suppress_health_check=list(HealthCheck)))
        if runs != IN_THE_SUITE:
            print(dict(machine.done))
        few = {kind: machine.done[kind] for kind, least in LEAST.items() if machine.done[kind] < least}
        self.assertFalse(few, f"too few steps got through, of at least {LEAST}")


if __name__ == "__main__":
    unittest.main()
