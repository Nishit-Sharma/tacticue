"""Random orders of choosing and searching, in two running apps, never lose a match that a person chose without saying so.

Hypothesis makes up the orders and shortens one that fails to the fewest steps. Only the scoreboard is read here, once for each
reader version: the steps start no analysis, so what a correction protects is left to tests/test_official_several_maps.py.
"""
from __future__ import annotations

import json
import unittest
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


class World:
    """One recording with three maps, the matches that fit them, and a finished batch for each event."""

    def __init__(self, built):
        self.built, self.version = built, workflow.SCOREBOARD_READER_VERSION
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
        self.readers = {False: built.recognize, True: recognize(
            KILL_ROWS, board=maps_board(*STARTS, other=recap), hidden=((119, 170),))}


def read(built):
    # An app that loses the whole file has lost every choice in it.
    return built.saved.read_bytes() if built.saved.exists() else b'{"maps": [], "left_out": []}'


def choices(saved):
    """What a person chose, by the start of its map, with the choices that wait for a report of their own event."""

    rows = [*saved["maps"], *({**row["choice"], "start_ms": row["start_ms"]} for row in saved["left_out"] if "choice" in row)]
    return {row["start_ms"]: row["record"] for row in rows if row["record"]["chosen_by"] == "person"}


def official(record):
    return record["series_id"], record["ordinal"]


class SavedChoices(RuleBasedStateMachine):
    world: World

    @initialize()
    def begin(self):
        self.world.built.saved.write_bytes(self.world.first)
        self.apps = [self.world.built.service(), self.world.built.service()]

    def step(self, act, misses_a_map, picked=None):
        """Do one thing in one app, and compare the saved file before and after it with what the app said."""

        built, before = self.world.built, read(self.world.built)
        built.recognize = self.world.readers[misses_a_map]
        with mock.patch.object(workflow, "SCOREBOARD_READER_VERSION", "misses a map" if misses_a_map else self.world.version):
            try:
                said = act() or ""
            except ValueError:
                assert read(built) == before, "a refused step changed the saved matches"
                return
        saved = json.loads(read(built))
        earlier, now = choices(json.loads(before)), choices(saved)
        known = [official(row["record"]) for row in saved["maps"]] + [
            official(row["choice"]["record"]) for row in saved["left_out"] if "choice" in row]
        assert len(known) == len(set(known)), "one official map is saved for two maps of the recording"
        assert len({row["record"]["event"] for row in saved["maps"]}) <= 1, "the saved matches are from two events"
        if picked:
            assert picked[0] in now and official(now[picked[0]]) == picked[1], "the choice was accepted, but it is not saved"
        for start_ms, record in now.items():
            assert picked and start_ms == picked[0] or start_ms in earlier and official(record) == official(earlier[start_ms]), (
                "a match counts as chosen by a person who did not choose it")
        for start_ms, record in earlier.items():
            if start_ms not in now and not (clock_text(start_ms) in said and f"{record['official_map']} of" in said):
                raise AssertionError(f"the choice for the map at {clock_text(start_ms)} is gone, and the app only said: {said!r}")

    @rule(app=APPS, event=EVENTS, part=PARTS, match=MATCHES, ordinal=st.integers(1, 3), misses_a_map=st.booleans())
    def pick(self, app, event, part, match, ordinal, misses_a_map):
        batch, service = self.world.batches[event], self.apps[app]
        start_ms, series_id = maps_of(self.world.batches["none"])[part]["start_ms"], self.world.matches[match]

        def act():
            with mock.patch.object(service, "submit_batch", return_value=batch):
                return service.pick_match(batch["id"], 0, series_id, ordinal, start_ms).get("notice")

        self.step(act, misses_a_map, (start_ms, (series_id, ordinal)))

    @rule(app=APPS, event=EVENTS, misses_a_map=st.booleans())
    def search(self, app, event, misses_a_map):
        batch, service = self.world.batches[event], self.apps[app]
        self.step(lambda: json.loads(service.artifacts.resolve(service._find_match(batch["id"], 0)).read_text()).get("refused"),
                  misses_a_map)

    @rule(app=APPS)
    def restart(self, app):
        self.apps[app] = self.world.built.service()


class SavedChoiceRandomOrderTests(unittest.TestCase):
    def test_a_choice_is_kept_or_its_loss_is_named(self):
        # Every step measures the length of the recordings again, which never changes here.
        lengths = {name: cache(getattr(workflow, name)) for name in ("probe_duration_ms", "probe_readable_end_ms")}
        with recording(*STARTS, listed=(STARTS,)) as built, mock.patch.multiple(workflow, **lengths):
            machine = type("SavedChoices", (SavedChoices,), {"world": World(built)})
            run_state_machine_as_test(machine, settings=settings(
                max_examples=40, stateful_step_count=12, deadline=None, database=None, derandomize=True,
                report_multiple_bugs=False, suppress_health_check=list(HealthCheck)))


if __name__ == "__main__":
    unittest.main()
