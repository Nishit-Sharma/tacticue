"""Random orders of choosing, searching and restarting, in two running apps, never lose a match that a person chose without saying so.

Hypothesis makes up the orders and shortens one that fails to the fewest steps. Only the scoreboard is read here, once for each
reader version: the steps start no analysis, so what a correction protects is left to tests/test_official_several_maps.py.
"""
from __future__ import annotations

import json
import unittest
from collections import Counter
from functools import cache
from unittest import mock

from hypothesis import HealthCheck, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, rule, run_state_machine_as_test

from backend import workflow
from backend.workflow import LocalWorkflowService
from tests.scoreboard_video import KILL_ROWS, maps_board, recognize
from tests.test_official_several_maps import STARTS, add, choose, maps_of, recap, recording
from tests.test_official_workflow import ELSEWHERE, second_recording
from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.vision import clock_text

APPS, PARTS = st.integers(0, 1), st.integers(0, len(STARTS) - 1)
MATCHES = st.sampled_from(("listed", "twin", "elsewhere", "unreadable"))
EVENTS = st.sampled_from(("none", "nowhere", "elsewhere"))
# Left to luck, few orders choose a map's match again for another map, restart or search while choices wait for a report of
# their own event, choose while a chosen map is not shown, or lose two choices at once.
BEGINNINGS = ("nothing chosen", "one chosen", "one moves", "one waits", "two wait", "one unseen", "two lost")
# The seconds in which a reader version sees no scoreboard. The last one loses two maps in one step.
HIDDEN = {"every map": (), "not the third map": ((119, 170),), "only the first map": ((60, 170),)}
READINGS = st.sampled_from(tuple(HIDDEN))
# How many steps of one whole run have to get through. An app that refuses them loses nothing, and would pass. The numbers are
# far below the usual ones, because every change in the class SavedChoices makes Hypothesis try other orders.
LEAST = {"choice": 25, "choice beside another": 10, "search": 20, "search with a result": 10, "search while one waits": 1,
         "restart with a choice": 15, "restart while one waits": 1}


class World:
    """One recording with three maps, the matches that fit them, and a finished batch for each event."""

    def __init__(self, built):
        self.built, self.version, self.done = built, workflow.SCOREBOARD_READER_VERSION, Counter()
        # The steps need what a batch searched for, not its analysis.
        with mock.patch.object(LocalWorkflowService, "_analyze_source", side_effect=ContractError("not analyzed")):
            self.batches = {"none": built.run()}
            self.first = built.saved.read_bytes()
            self.matches = {"listed": built.series[0], "twin": add(built, *STARTS), "elsewhere": add(built, *STARTS, **ELSEWHERE),
                            "unreadable": add(built, (0, 0), *STARTS[:2])}
            built.grid.states[self.matches["unreadable"]]["games"][0]["map"] = {"name": None}
            (built.root / "official" / "answers").rename(built.root / "official" / "old answers")
            nowhere = self.batches["none"]["meta_window_id"]
            # Another recording keeps the second event known to the app.
            other, _digest = second_recording(built)
            elsewhere = choose(built, built.run(other), 1, self.matches["elsewhere"], 2)["meta_window_id"]
            assert nowhere and elsewhere and nowhere != elsewhere
            for name, built.window in (("nowhere", nowhere), ("elsewhere", elsewhere)):
                self.batches[name] = built.run()
        self.readers = {reading: recognize(KILL_ROWS, board=maps_board(*STARTS, other=recap), hidden=hidden)
                        for reading, hidden in HIDDEN.items()}


def read(built):
    # An app that loses the whole file has lost every choice in it.
    return built.saved.read_bytes() if built.saved.exists() else b'{"maps": [], "left_out": []}'


def choices(saved):
    """What a person chose, with the choices that wait for a report of their own event."""

    rows = [*saved["maps"], *({**row, **row["choice"]} for row in saved["left_out"] if "choice" in row)]
    return [row for row in rows if row["record"]["chosen_by"] == "person"]


def same_map(one, other):
    """Whether two parts share more than half of the shorter one. A map can start later for a reader that sees less of it."""

    shared = min(one["end_ms"], other["end_ms"]) - max(one["start_ms"], other["start_ms"])
    return 2 * shared > min(row["end_ms"] - row["start_ms"] for row in (one, other))


def among(row, rows):
    return any(official(row["record"]) == official(other["record"]) and same_map(row, other) for other in rows)


def official(record):
    return record["series_id"], record["ordinal"]


def names(said, row):
    """Whether the app says of this very map that it lost this very match."""

    record, part = row["record"], f"from {clock_text(row['start_ms'])} to {clock_text(row['end_ms'])}"
    match = f"{record['official_map']} of {' against '.join(record['teams'])} on {record['date']}"
    return f"{part}, {match}" in said or f"{part} lost its match, {match}" in said


class SavedChoices(RuleBasedStateMachine):
    world: World

    @initialize(beginning=st.sampled_from(BEGINNINGS), part=PARTS)
    def begin(self, beginning, part):
        self.must_accept = True
        self.world.built.saved.write_bytes(self.world.first)
        self.apps = [self.world.built.service(), self.world.built.service()]
        if beginning != "nothing chosen":
            self.pick(0, "nowhere", part, "twin", part + 1, "every map")
        if beginning == "one moves":
            self.pick(1, "nowhere", (part + 1) % len(STARTS), "twin", part + 1, "every map")
        for other in {"one waits": (1,), "two lost": (1, 2)}.get(beginning, ()):
            other = (part + other) % len(STARTS)
            event, match = ("elsewhere", "elsewhere") if beginning == "one waits" else ("nowhere", "twin")
            self.pick(0, event, other, match, other + 1, "every map")
        if beginning == "one waits":
            self.restart(0)
            self.search(1, "none", "every map")
            self.search(0, "nowhere", "every map")
        if beginning == "two wait":
            second, third = (part + 1) % len(STARTS), (part + 2) % len(STARTS)
            self.pick(0, "nowhere", second, "twin", second + 1, "every map")
            self.pick(1, "elsewhere", third, "elsewhere", third + 1, "every map")
            self.search(0, "nowhere", "every map")
            self.search(1, "elsewhere", "every map")
            self.pick(0, "nowhere", third, "twin", part + 1, "every map")
        if beginning == "one unseen":
            self.pick(0, "nowhere", 2, "twin", 3, "every map")
            self.pick(1, "nowhere", 0, "twin", 1, "not the third map")
        if beginning == "two lost":
            self.search(1, "nowhere", "only the first map")
        self.must_accept = False

    def step(self, kind, act, reading="every map", picked=None):
        """Do one thing in one app, and compare the saved file before and after it with what the app said."""

        built, before = self.world.built, read(self.world.built)
        built.recognize = self.world.readers[reading]
        with mock.patch.object(workflow, "SCOREBOARD_READER_VERSION", f"{self.world.version}, {reading}"):
            try:
                said = act() or ""
            except ValueError:
                assert read(built) == before, "a refused step changed the saved matches"
                assert not self.must_accept, "the app refused a step that begins an order, and that is always possible"
                return
        before, saved = json.loads(before), json.loads(read(built))
        earlier, now = choices(before), choices(saved)
        self.world.done.update({
            kind: True, f"{kind} with a choice": bool(earlier),
            f"{kind} beside another": bool(picked) and any(row["start_ms"] != picked[0] for row in earlier),
            f"{kind} while one waits": any("choice" in row for row in before["left_out"])})
        known = [official(row["record"]) for row in saved["maps"]] + [
            official(row["choice"]["record"]) for row in saved["left_out"] if "choice" in row]
        assert len(known) == len(set(known)), "one official map is saved for two maps of the recording"
        assert len({row["record"]["event"] for row in saved["maps"]}) <= 1, "the saved matches are from two events"
        new = [row for row in now if picked and (row["start_ms"], official(row["record"])) == picked]
        assert new or not picked, "the choice was accepted, but it is not saved"
        for row in now:
            assert row in new or among(row, earlier), "a match counts as chosen by a person who did not choose it"
        # A new choice replaces the one of its own map. When it covers two of them, the app has to name what is gone.
        replaced = [row for row in earlier if new and same_map(row, new[0])]
        for row in earlier:
            if not among(row, now) and replaced != [row] and not names(said, row):
                raise AssertionError(f"the choice for the map at {clock_text(row['start_ms'])} is gone, and the app only said: {said!r}")

    @rule(app=APPS, event=EVENTS, part=PARTS, match=MATCHES, ordinal=st.integers(1, 3), reading=READINGS)
    def pick(self, app, event, part, match, ordinal, reading):
        batch, service = self.world.batches[event], self.apps[app]
        start_ms, series_id = maps_of(self.world.batches["none"])[part]["start_ms"], self.world.matches[match]

        def act():
            with mock.patch.object(service, "submit_batch", return_value=batch):
                return service.pick_match(batch["id"], 0, series_id, ordinal, start_ms).get("notice")

        self.step("choice", act, reading, (start_ms, (series_id, ordinal)))

    @rule(app=APPS, event=EVENTS, reading=READINGS)
    def search(self, app, event, reading):
        batch, service = self.world.batches[event], self.apps[app]

        def act():
            found = json.loads(service.artifacts.resolve(service._find_match(batch["id"], 0)).read_text())
            self.world.done["search with a result"] += found["reason"] is None
            return found.get("refused")

        self.step("search", act, reading)

    @rule(app=APPS)
    def restart(self, app):
        def act():
            # What the app does at every start. It has nowhere to say that a choice is gone.
            self.apps[app] = self.world.built.service()
            self.apps[app].finish_match_changes()

        self.step("restart", act)


class SavedChoiceRandomOrderTests(unittest.TestCase):
    def test_a_choice_is_kept_or_its_loss_is_named(self):
        # Every step measures the length of the recordings again, which never changes here.
        lengths = {name: cache(getattr(workflow, name)) for name in ("probe_duration_ms", "probe_readable_end_ms")}
        with recording(*STARTS, listed=(STARTS,)) as built, mock.patch.multiple(workflow, **lengths):
            world = World(built)
            machine = type("SavedChoices", (SavedChoices,), {"world": world})
            # Hypothesis can leave a beginning out, so each one is tried once before the random orders.
            for beginning in BEGINNINGS:
                with self.subTest(beginning=beginning):
                    machine().begin(beginning, 0)
            run_state_machine_as_test(machine, settings=settings(
                max_examples=34, stateful_step_count=10, deadline=None, database=None, derandomize=True,
                report_multiple_bugs=False, suppress_health_check=list(HealthCheck)))
        # Only a whole run without a fault comes here, never an order that Hypothesis is shortening.
        few = {kind: world.done[kind] for kind, least in LEAST.items() if world.done[kind] < least}
        self.assertFalse(few, f"the app let too few steps through, of at least {LEAST}")


if __name__ == "__main__":
    unittest.main()
