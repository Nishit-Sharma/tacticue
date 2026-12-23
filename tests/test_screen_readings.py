"""Player cards and the Spike in a normal run of the app, on a drawn recording and with invented readers."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from backend import match_search, screen_readings
from backend.screen_readings import ScreenFacts, ScreenReaders
from backend.workflow import LocalWorkflowService
from tests.killfeed_video import ROOT, players
from tests.official_matches import KEY
from tests.parts import TARGET, first_kill, round_
from tests.scoreboard_video import app, layout_file
from tests.screen_video import AGENTS, LAYOUT, readers_know_the_layout, screen_text, write_screen_video
from tests.test_ability_use import DEAD, card
from tests.test_machine_read_report import correct, games
from tests.test_official_workflow import setup
from tests.test_round_corrections import ReportCase
from tests.test_spike import Round as MadeUp
from tests.test_unknown_match import LEFT, RIGHT, answer, doors, report_of, tagged, upload
from tools import positions
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import StageRun
from wayfinder.extraction import player_cards, spike
from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.decode import visit_selective
from wayfinder.extraction.killfeed import RosterPlayer, TeamRole, TextRecognitionUnavailable
from wayfinder.extraction.vision import load_production_vision_adapters
from wayfinder.jobs import JobRunner
from wayfinder.positions import PositionsUnavailable
from wayfinder.round_facts import RoundFact
from wayfinder.store import WayfinderStore

ELIMINATION = {"value": "elimination", "picture_ms": 13_800, "why": None}


def use(built, **drawn):
    """Give this app the drawn recording with cards and a plant, and the readers for it."""

    write_screen_video(built.source, **drawn)
    built.digest = hashlib.sha256(built.source.read_bytes()).hexdigest()
    layout_file(built.layouts, built.digest)
    built.recognize, built.screen, made = screen_text, ScreenReaders(built.root / "riot"), built.service

    def service():
        ready = made()
        ready.screen = built.screen
        return ready

    built.service = service
    return built


@contextmanager
def screen_app(**drawn):
    with app() as built, readers_know_the_layout():
        yield use(built, **drawn)


def stages(built):
    with built.store.session() as session:
        return {(run.stage_key, run.idempotency_key): (run.status, run.updated_at_ms) for run in session.scalars(select(StageRun))
                if run.stage_key in {"scoreboard_readings", "vision_detections", *screen_readings.STAGE_KEYS}}


def keys(built, stage):
    return {key for name, key in stages(built) if name == stage}


def spikes(part):
    return [row["spike"] for row in part["rounds"]]


def values(fact):
    return {name: fact[name]["value"] for name in ("planted", "plant_ms", "site", "planter", "ending")}


PLANTED = {"planted": True, "plant_ms": 26_000, "site": "A", "planter": "nataNk", "ending": "elimination"}
NO_PLANT = {"planted": False, "plant_ms": None, "site": None, "planter": None, "ending": "elimination"}


class NormalRuns(unittest.TestCase):
    def test_GUARD_an_uploaded_recording_has_its_plant_ending_and_players_in_the_report(self):
        """Guards the whole promise through the app's addresses: upload, run, and facts beside each round with their pictures."""

        target, opponent = players()
        with screen_app() as built, doors(built) as ask:
            batch = upload(ask, built, "Fnatic", built.window)
            self.assertEqual((batch["status"], batch["error"], batch["sources"][0]["error"]), ("completed", None, None))
            part = report_of(ask, batch)["machine_read_rounds"]
            first, second = spikes(part)
            self.assertEqual((values(first), values(second)), (NO_PLANT, PLANTED))
            self.assertEqual((first["ending"], first["disagreement"]), (ELIMINATION, None))
            for name in PLANTED:
                self.assertTrue(22_000 <= second[name]["picture_ms"] <= 34_100, name)
            shown, = part["players"]
            self.assertEqual({(row["name"], row["agent"], row["agent_from"], row["team"]) for row in shown["players"]}, {
                (name, agent, "screen", team) for names, side, team in (
                    (target, "right", "target_team"), (opponent, "left", "opponent")) for name, agent in zip(names, AGENTS[side])})
            self.assertNotIn("screen_readings", part)
            for row in part["rounds"]:
                self.assertEqual({(one["name"], one["agent"], one["team"]) for one in row["abilities"]},
                                 {(one["name"], one["agent"], one["team"]) for one in shown["players"]})

    def test_the_same_recording_again_and_corrections_read_nothing(self):
        with screen_app() as built, doors(built) as ask:
            batch = upload(ask, built, "Fnatic", built.window)
            part, before = report_of(ask, batch)["machine_read_rounds"], stages(built)
            with mock.patch.object(screen_readings, "visit_selective", side_effect=AssertionError("read again")):
                self.assertEqual(report_of(ask, upload(ask, built, "Fnatic", built.window))["machine_read_rounds"], part)
                self.assertEqual(stages(built), before)
                # A person's corrections change the facts.
                game_id, = games(built).values()
                built.service().correct_reading(map_game_id=game_id, key=part["rounds"][1]["key"], change={"side": "attack"},
                                                author="Dana", reason="Seen.")
                turned = spikes(report_of(ask, batch)["machine_read_rounds"])[1]
                self.assertEqual((turned["planted"]["value"], turned["planter"]["value"], turned["ending"]["value"]), (True, None, None))
                # A map with three sites names none before all of its letters were read.
                first_name = correct(built, "map_revision", game_id, game_id, {"official_map": "Bind"})["id"]
                self.assertEqual(spikes(report_of(ask, batch)["machine_read_rounds"])[1]["site"]["value"], "A")
                correct(built, "map_revision", game_id, game_id, {"official_map": "Haven"}, supersedes_id=first_name)
                self.assertIsNone(spikes(report_of(ask, batch)["machine_read_rounds"])[1]["site"]["value"])
                upload(ask, built, "Fnatic", built.window)
                self.assertEqual({key: stages(built)[key] for key in before}, before)

    def test_a_recording_from_before_says_what_is_missing_and_a_new_run_reads_only_that(self):
        with screen_app() as built:
            now, built.screen = built.screen, None
            old = built.analysis()
            part = built.dossier()["machine_read_rounds"]
            self.assertEqual(part["screen_readings"], [{"recording": "map.mp4", "text": (
                "The player cards and the Spike were not read from this recording yet. Run the recording again to add them.")}])
            self.assertTrue(all(row.keys().isdisjoint({"spike", "abilities"}) for row in part["rounds"]))
            self.assertNotIn("players", part)
            before, built.screen = stages(built), now
            new = built.analysis()
            self.assertEqual({key: stages(built)[key] for key in before}, before)
            self.assertEqual({name for name, _ in stages(built).keys() - before.keys()}, screen_readings.STAGE_KEYS)
            # Nothing that was saved before looks any different.
            self.assertEqual(json.dumps({key: value for key, value in new.items() if key != "screen_readings"}, sort_keys=True),
                             json.dumps(old, sort_keys=True))
            later = built.dossier()["machine_read_rounds"]
            self.assertEqual([values(row) for row in spikes(later)], [NO_PLANT, PLANTED])
            self.assertEqual([{key: value for key, value in row.items() if key not in ("spike", "abilities")} for row in later["rounds"]], part["rounds"])
            self.assertTrue(all(len(row["abilities"]) == 10 for row in later["rounds"]))
            # A better reader of the cards reads the cards again, and nothing else.
            before = stages(built)
            with (mock.patch.object(screen_readings._Cards, "version", 2),
                  mock.patch.object(spike, "SpikeReader", side_effect=AssertionError("read again"))):
                built.analysis()
            self.assertEqual([name for name, _ in stages(built).keys() - before.keys()], ["card_readings"])
            self.assertEqual({key: stages(built)[key] for key in before}, before)

    def test_a_stop_inside_a_reader_goes_on_later_and_a_finished_one_stays_finished(self):
        def stopped(reader, picture, time_ms):
            if time_ms > 20_000:
                raise KeyboardInterrupt
            return read(reader, picture, time_ms)

        with screen_app() as built:
            read, service = spike.SpikeReader.read, built.service()
            batch = service.submit_batch(sources=[str(built.source)], target_team="Fnatic", meta_window_id=built.window)
            only_spike = built.screen
            built.screen = ScreenReaders(built.root / "riot", [screen_readings._Spike])
            with mock.patch.object(spike.SpikeReader, "read", stopped), self.assertRaises(KeyboardInterrupt):
                built.service().run_batch(batch["id"])
            self.assertEqual([status for (name, _), (status, _) in stages(built).items() if name == "spike_readings"], ["running"])
            built.screen = only_spike
            service = built.service()
            service.prepare_batch_recovery(batch["id"])
            service.run_batch(batch["id"])
            self.assertEqual(service.batch(batch["id"])["status"], "completed")
            self.assertEqual({status for (name, _), (status, _) in stages(built).items()}, {"completed"})
            self.assertEqual([values(row) for row in spikes(built.dossier()["machine_read_rounds"])], [NO_PLANT, PLANTED])

    def test_a_reader_that_fails_costs_only_its_own_facts(self):
        with screen_app() as built:
            now, built.screen = built.screen, None
            old = built.analysis()
            rounds = built.dossier()["machine_read_rounds"]["rounds"]
            built.screen = now
            with mock.patch.object(player_cards.CardTrack, "read", side_effect=ZeroDivisionError("broken")):
                new = built.analysis()
            self.assertEqual({key: value for key, value in new.items() if key != "screen_readings"}, old)
            part = built.dossier()["machine_read_rounds"]
            self.assertEqual([{key: value for key, value in row.items() if key != "spike"} for row in part["rounds"]], rounds)
            self.assertEqual([values(row)["ending"] for row in spikes(part)], ["elimination"] * 2)
            text, = part["screen_readings"]
            self.assertTrue(text["text"].startswith("The player cards were not read, because "), text)
            self.assertNotIn("players", part)
            # The file of a reader is gone. The report opens, says so, and the next run reads it again.
            row = new["screen_readings"]["files"]["spike"]
            (built.artifacts.root / row["relative_path"]).unlink()
            screen_readings._load.cache_clear()
            part = built.dossier()["machine_read_rounds"]
            self.assertIn("The Spike was read, but the saved file is missing or damaged.", part["screen_readings"][0]["text"])
            screen_readings._this_run.no_icons = PositionsUnavailable("in the run before")
            built.analysis()
            self.assertIsNone(screen_readings._this_run.no_icons)
            part = built.dossier()["machine_read_rounds"]
            self.assertEqual(([values(row) for row in spikes(part)], part.get("screen_readings")), ([NO_PLANT, PLANTED], None))


class WithoutMatch(unittest.TestCase):
    def test_a_map_without_a_match_has_spike_facts_and_they_turn_with_its_teams(self):
        _target, opponent = players()
        with setup(listed=False, key=None) as built, readers_know_the_layout(), doors(use(built)) as ask:
            built.recognize = tagged("MKOI", "FNC", screen_text)
            for team, role in (("FNC", "opponent"), ("MKOI", "target_team")):
                part = report_of(ask, upload(ask, built, team))["machine_read_rounds"]
                # Nobody knows how many sites this map has.
                self.assertEqual([values(row) for row in spikes(part)], [NO_PLANT, {**PLANTED, "site": None}])
                self.assertIn((opponent[0], role), {(row["name"], row["team"]) for row in part["players"][0]["players"]})
                for row in part["rounds"]:
                    self.assertEqual(len(row["abilities"]), 10)
                    self.assertIn((opponent[0], role), {(one["name"], one["team"]) for one in row["abilities"]})

    def test_a_match_found_later_turns_the_facts_and_nothing_is_read_again(self):
        """The Target Team is on the right. Chosen wrongly it attacks, and the planter is one of its own players."""

        _target, opponent = players()
        for tags, chosen, before in (((None, None), LEFT, "target_team"), (("MKOI", "FNC"), None, "opponent")):
            with (self.subTest(tags=tags), setup(key=None) as built, readers_know_the_layout(), doors(use(built)) as ask,
                  mock.patch("wayfinder.official_match._teams_known", return_value=True)):
                built.recognize = tagged(*tags, screen_text)
                batch = upload(ask, built, "Fnatic")
                if chosen:
                    batch = answer(ask, batch, [LEFT, RIGHT], chosen)
                part = report_of(ask, batch)["machine_read_rounds"]
                planter = lambda part: next(row["team"] for row in part["players"][0]["players"] if row["name"] == opponent[0])
                self.assertEqual((spikes(part)[1]["planter"]["value"], planter(part)), (opponent[0], before))
                built.key = KEY
                service = built.service()
                service.find_match_again(built.digest, "Fnatic", "")
                scope = {"target_team": "Fnatic", "meta_window_id": service.recorded_context.source_window(built.digest).id}
                with (doors(built) as ask, mock.patch.object(screen_readings, "visit_selective", side_effect=AssertionError("read again"))):
                    for look in range(2):  # The published result under its new names, then the one of the new run.
                        part = report_of(ask, scope)["machine_read_rounds"]
                        if look or not chosen:
                            self.assertEqual([values(row) for row in spikes(part)], [NO_PLANT, PLANTED])
                            self.assertEqual((planter(part), part.get("screen_readings")), ("opponent", None))
                            self.assertIn((opponent[0], "opponent"), {(one["name"], one["team"]) for one in part["rounds"][1]["abilities"]})
                        match_search.look(built.service())


# Invented readers over a small recording -----------------------------------------------------------


class _Numbers:
    """Asks for its moments in one look after the other, and saves the pictures it got."""

    looks: tuple = ()
    version, step_ms = 1, 1_000

    @classmethod
    def stretches(cls, _scoreboard):
        return []

    def __init__(self, *_):
        self._looks, self.got = list(self.looks), []

    def look(self):
        return self._looks.pop(0) if self._looks else ()

    def read(self, picture):
        self.got.append(picture.timestamp_ms)

    def saved(self):
        return {"readings": self.got, "not_read": []}


def reader(name, *looks, **more):
    return type(name, (_Numbers,), {"name": name, "stage_key": f"{name}_readings", "about": f"the {name}", "looks": looks, **more})


class OnePass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.video = Path(folder.name) / "video.mp4"
        writer = cv2.VideoWriter(str(cls.video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 36))
        for index in range(100):
            writer.write(np.full((36, 64, 3), index * 2, np.uint8))
        writer.release()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.store, self.artifacts = WayfinderStore(self.root / "db.sqlite3"), ArtifactStore(self.root / "artifacts")
        self.addCleanup(self.store.close)

    def read(self, *readers, layout="any", key="k"):
        """Returns what is saved about the recording, what each reader saved, and the pictures of every pass."""

        passes = []

        def visit(source, plan, visitor, **options):
            passes.append([])
            return visit_selective(source, plan, lambda frame: (passes[-1].append(frame.timestamp_ms), visitor(frame)), **options)

        board = SimpleNamespace(seen=True, key=key, readings=(), layout=SimpleNamespace(layout_id=layout, side_colors={}))
        with mock.patch.object(screen_readings, "visit_selective", visit):
            saved = ScreenReaders(self.root / "riot", readers).read(
                JobRunner(self.store), self.artifacts, self.video, source_id=1, source_sha256="0" * 64, job_key="job", scoreboard=board)
        return saved, {name: json.loads((self.artifacts.root / row["relative_path"]).read_text())
                       for name, row in saved["files"].items()}, passes

    def test_a_picture_that_several_readers_want_is_decoded_once_and_each_gets_its_own(self):
        looks = {"cards": ([1_000, 2_000, 3_040],), "spike": ([2_000, 5_000], [4_800, 2_000])}
        saved, together, passes = self.read(*(reader(name, *rows) for name, rows in looks.items()))
        self.assertIsNone(saved["text"])
        self.assertEqual(passes, [[1_000, 2_000, 3_000, 5_000], [2_000, 4_800]])
        self.assertEqual(together["cards"]["readings"], [1_000, 2_000, 3_000])
        self.assertEqual(together["spike"]["readings"], [2_000, 5_000, 2_000, 4_800])
        for name, rows in looks.items():
            self.assertEqual(self.read(reader(name, *rows), key="alone")[1][name], together[name])

    def test_each_reader_keeps_its_own_key(self):
        one, two = reader("cards", [1_000]), reader("spike", [2_000])
        self.assertEqual(self.read(one, two)[2], [[1_000, 2_000]])
        self.assertEqual(self.read(one, two)[2], [])
        self.assertEqual(self.read(reader("cards", [1_000], version=2), two)[2], [[1_000]])
        self.assertEqual(self.read(reader("cards", [1_000], stretches=lambda _: [(0, 9)]), two)[2], [[1_000]])
        # Another reading of the scoreboard can mean other moments for all of them.
        self.assertEqual(self.read(one, two, key="new")[2], [[1_000, 2_000]])

    def test_whatever_fails_in_one_reader_the_others_finish_and_one_text_says_it(self):
        def fails(error):
            def action(*_):
                raise error
            return action

        crash, icons = ZeroDivisionError("division by zero"), PositionsUnavailable("no network")
        for where, error, because in (
            ("stretches", crash, "were not read, because "), ("__init__", crash, "were not read, because "),
            ("look", crash, "were not read, because "), ("read", crash, "were not read, because "),
            ("saved", crash, "were not read, because "),
            ("__init__", icons, "were not read, because Riot's ability icons could not be downloaded. Check the internet connection and "
                                "run the recording again."),
            ("__init__", TextRecognitionUnavailable("Text recognition did not start."), "were not read, because "),
        ):
            with self.subTest(where=where, error=error), self.assertLogs("backend.screen_readings", "WARNING"):
                broken = reader("cards", [1_000], **{where: fails(error)})
                saved, files, _ = self.read(broken, reader("spike", [2_000]), key=f"{where} {error}")
                self.assertEqual(files, {"spike": {"readings": [2_000], "not_read": []}})
                self.assertTrue(saved["text"].startswith(f"The cards {because}"), saved["text"])
                self.assertNotIn("division", saved["text"])
        # It is read the next time, and the other one is not.
        self.assertEqual(self.read(reader("cards", [1_000]), reader("spike", [2_000]), key=f"read {crash}")[2], [[1_000]])

    def test_a_damaged_file_is_written_again(self):
        failed = [{"since_ms": 2_000, "until_ms": 2_000, "why": "text_failed", "who": None}]
        for name, not_read in (("whole", []), ("partly", failed)):
            with self.subTest(name):
                cards = reader(name, [1_000], saved=lambda self: {"readings": self.got, "not_read": not_read})
                path = self.artifacts.root / self.read(cards)[0]["files"][name]["relative_path"]
                whole = path.read_bytes()
                path.write_text("damaged")
                self.assertEqual(self.read(cards)[1][name]["readings"], [1_000])
                self.assertEqual(path.read_bytes(), whole)

    def test_database_trouble_costs_only_the_readers(self):
        with (mock.patch.object(screen_readings, "_finished", side_effect=OperationalError("x", {}, Exception("locked"))),
              self.assertLogs("backend.screen_readings", "WARNING")):
            self.assertIn("were not read", self.read(reader("cards", [1_000]))[0]["text"])

    def test_a_reader_that_was_ready_keeps_its_readings_when_a_later_picture_is_lost(self):
        class Lost(_Numbers):
            def look(self):
                if not self._looks:
                    return ()
                if len(self._looks) == 1:
                    lose.start()
                return super().look()

        lose = mock.patch.object(screen_readings, "_picture_times", side_effect=ContractError("lost"))
        self.addCleanup(mock.patch.stopall)
        spikes = type("Spike", (Lost,), {"name": "spike", "stage_key": "spike_readings", "about": "the spike", "looks": ([2_000], [3_000])})
        with self.assertLogs("backend.screen_readings", "WARNING"):
            saved, files, _ = self.read(reader("cards", [1_000]), spikes)
        self.assertEqual(files, {"cards": {"readings": [1_000], "not_read": []}})
        self.assertTrue(saved["text"].startswith("The spike"), saved["text"])

    def test_an_unexpected_decoder_error_does_not_start_the_whole_reading_again(self):
        with (mock.patch.object(screen_readings, "_picture_times", side_effect=RuntimeError("decoder")) as opened,
              self.assertLogs("backend.screen_readings", "WARNING")):
            self.read(reader("cards", [1_000]), reader("spike", [2_000]))
        self.assertEqual(opened.call_count, 1)

    def test_a_recording_that_cannot_be_decoded_is_said_once_for_all_readers(self):
        with (mock.patch.object(screen_readings, "_picture_times", side_effect=OSError("gone")),
              self.assertLogs("backend.screen_readings", "WARNING")):
            saved, files, _ = self.read(reader("cards", [1_000]), reader("spike", [2_000]))
        self.assertEqual(files, {})
        self.assertEqual(saved["text"].count("were not read"), 1)
        self.assertTrue(saved["text"].startswith("The cards and the spike were not read"), saved["text"])

    def test_pictures_without_text_recognition_are_used_now_and_read_again_next_time(self):
        half = {"readings": [1_000], "not_read": [{"since_ms": 2_000, "until_ms": 2_000, "why": "text_failed", "who": None}]}
        with self.assertLogs("backend.screen_readings", "WARNING"):
            saved, files, _ = self.read(reader("cards", [1_000], saved=lambda self: half))
        self.assertEqual(files["cards"], half)
        self.assertEqual(saved["text"], "The cards were only partly read, because text recognition failed on some pictures. "
                                        "Run the recording again to read the rest.")
        saved, files, passes = self.read(reader("cards", [1_000]))
        self.assertEqual((saved["text"], files["cards"]["readings"], passes), (None, [1_000], [[1_000]]))

    def test_an_unknown_screen_layout_is_one_text_and_no_picture_is_read(self):
        saved, files, passes = self.read(*screen_readings.READERS, layout="other")
        self.assertEqual((passes, set(files)), ([], {"player_cards", "spike"}))
        self.assertEqual(saved["text"], "The player cards and the Spike cannot be read here, because the app does not know this "
                                        "recording's screen layout.")

    def test_the_icons_are_fetched_once_and_nothing_else_of_the_catalog(self):
        asked, ready = [], []

        def fetched(folder):
            if not ready:
                raise PositionsUnavailable("missing")
            return "icons"

        def fetch(folder, version, rows, **_limits):
            asked.append((folder, version, {name: len(kept) for name, kept in rows.items()}))
            ready.append(True)

        with mock.patch.object(player_cards.Icons, "fetched", fetched), mock.patch("tools.positions.fetch", fetch):
            self.assertEqual([screen_readings._icons(self.root) for _ in range(2)], ["icons"] * 2)
        (folder, version, rows), = asked
        self.assertEqual((folder, rows["agents"], rows["maps"], rows["abilities"] > 100), (self.root, 0, 0, True))

    def test_a_silent_icon_server_costs_one_short_wait_in_a_run_and_nothing_else(self):
        cards = reader("cards", [1_000], __init__=lambda self, *_: screen_readings._icons(self_root))
        self_root, asked, stop = self.root / "riot", [], threading.Event()
        with socket.create_server(("127.0.0.1", 0)) as silent:
            silent.settimeout(0.1)

            def accept():
                kept = []
                while not stop.is_set():
                    try:
                        kept.append(silent.accept())
                        asked.append(1)
                    except TimeoutError:
                        pass

            server = threading.Thread(target=accept)
            server.start()
            address = f"http://127.0.0.1:{silent.getsockname()[1]}/{{}}"
            try:
                with (mock.patch.object(positions, "CATALOG", address), mock.patch.dict(os.environ, {"NO_PROXY": "*", "no_proxy": "*"}),
                      self.assertLogs("backend.screen_readings", "WARNING")):
                    screen_readings.new_run()
                    began = time.monotonic()
                    for recording in ("one", "two"):
                        saved, files, _ = self.read(cards, reader("spike", [2_000]), key=recording)
                        self.assertEqual(set(files), {"spike"})
                        self.assertIn("could not be downloaded", saved["text"])
                    self.assertLess(time.monotonic() - began, 9)
                    self.assertEqual(len(asked), 1)
                    # The next run asks again, and the limit for everything ends it even sooner.
                    screen_readings.new_run()
                    with mock.patch.object(screen_readings, "_ICONS_WITHIN_S", 0.5):
                        began = time.monotonic()
                        self.read(cards, key="three")
                        self.assertLess(time.monotonic() - began, 3)
                    self.assertEqual(len(asked), 2)
            finally:
                stop.set()
                server.join()
                screen_readings.new_run()


class MadeUpReadings(unittest.TestCase):
    """The facts of a report from made-up readings, without a run of the app."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.artifacts = ArtifactStore(folder.name)

    def analysis(self, **saved):
        files = {name: self.artifacts.put_bytes(json.dumps(content).encode(), "application/json") for name, content in saved.items()}
        return {"screen_readings": {"readers": ["player_cards", "spike"], "text": None, "files": {
            name: {"sha256": file.sha256, "relative_path": file.relative_path, "version": 1} for name, file in files.items()}}}

    def add(self, analysis, *rounds, won=True, side="attack", place=0, listed=(), official_map="Ascent"):
        rows = [{"number": row.number, "start_ms": row.start_ms, "end_ms": row.end_ms, "live_start_ms": row.live_start_ms,
                 "resolution_ms": row.resolution_ms, "live_play_ms": row.live_play_ms} for row in rounds]
        facts = [RoundFact(key="k", map_game_id="7", map_key=7, official_map=official_map, number=row.number, won=won, side=side,
                           live_start_ms=None, end_ms=None, kills=(), kills_known_until_ms=None) for row in rounds]
        shown = [{"map_game_id": "7", "round_number": row.number, "unknowns": [], "notices": []} for row in rounds]
        facts_of = ScreenFacts(self.artifacts)
        # A side that no picture showed is known only after every map was looked at.
        facts_of.add("a.mp4", analysis, shown, rows, [replace(fact, side=None) for fact in facts], label="Ascent",
                     official_map=official_map, listed=listed, target_place=place)
        return shown, facts_of.make(facts), facts_of.part()


class Facts(MadeUpReadings):
    """One round, which starts at 100 s."""

    def test_the_winner_and_the_side_say_who_won_whatever_the_teams_are_called(self):
        """The defenders win when the time runs out. The attackers can only have won it in another way."""

        round_ = MadeUp(100, attackers_won=False)
        saved = self.analysis(spike=round_.readings.to_dict())
        for won, side, ending in ((True, "defense", "time"), (False, "attack", "time"), (True, "attack", "elimination"),
                                  (None, "attack", None), (True, None, None)):
            with self.subTest(won=won, side=side):
                shown, _, _ = self.add(saved, round_.row, won=won, side=side)
                self.assertEqual(shown[0]["spike"]["ending"]["value"], ending)

    def test_the_number_of_sites_comes_from_the_map_and_from_nothing_else(self):
        round_ = MadeUp(60, plant_s=30, after="spike")
        saved = self.analysis(spike=round_.readings.to_dict())
        for name, site in (("Ascent", "A"), ("HAVEN", None), ("lotus", None), ("unknown map 1", None), ("", None)):
            with self.subTest(name):
                self.assertEqual(self.add(saved, round_.row, official_map=name)[0][0]["spike"]["site"]["value"], site)
        maps = json.loads((ROOT / "data/vision/minimap-positions.json").read_text())["maps"]
        self.assertEqual({row["id"] for row in maps}, set(screen_readings.SITES))

    def test_two_places_on_screen_that_disagree_are_one_question_about_that_round(self):
        for round_, sign, text in (
            (MadeUp(75, plant_s=30), ("elimination", True), "show that it ended by an explosion, but the list of past rounds in the "
             "next buy phase says that it ended by an elimination"),
            (MadeUp(40), ("detonation", True), "show no plant, but the list of past rounds in the next buy phase says that it ended by "
             "an explosion"),
        ):
            with self.subTest(sign=sign):
                round_.then_shows(sign, sign)
                shown, texts, _ = self.add(self.analysis(spike=round_.readings.to_dict()), round_.row, *round_.following)
                text = f"The pictures of this round {text}. Check which is right."
                self.assertEqual((shown[0]["unknowns"], texts), ([text], []))
                self.assertEqual([(row["kind"], row["text"]) for row in shown[0]["notices"]], [("spike_disagrees", text)])
                self.assertIsNone(shown[0]["spike"]["ending"]["value"])
                self.assertEqual(shown[1]["unknowns"], [])

    def cards(self, *names, agents=("sova", "omen"), pictures=30):
        """Two teammates on the left, seen for up to 60 s. A name can be a list of spellings, one picture after the other."""

        return {"readings": [{"at_ms": 100_000 + at * 600, "phase": "live", "cards": [
            {**card(agent, (1, 1, 1), place=place), "name": name if isinstance(name, str) else name[at % len(name)]}
            for place, (name, agent) in enumerate(zip(names, agents))]} for at in range(pictures)], "not_read": [], "doubts": []}

    def planter(self, card, teammate, banner, **more):
        """What the report says about who planted, and its players."""

        round_ = MadeUp(60, plant_s=30, after="spike", banner=banner)
        saved = self.analysis(spike=round_.readings.to_dict(), player_cards=self.cards(card, teammate, pictures=more.pop("pictures", 30)))
        shown, _, part = self.add(saved, round_.row, **more)
        return shown[0]["spike"]["planter"], part["players"][0]["players"]

    def test_without_a_list_the_planter_needs_the_same_name_on_both_places(self):
        for card, banner, place, planter in (
            ("Zed", "TIG Zed PLANTING", 0, "Zed"),
            ("Zed", "TIG Zed PLANTING", 1, None),  # of the defenders
            ("Zed", "TIG Zed PLANTING", None, None),
            (["Zed", "Zed", "Zeb", "Zeb", "Zad", "Zed"], "TIG Zed PLANTING", 0, "Zed"),
            ("f0rsakeN", "TIG f0rsakeN PLANTING", 0, "f0rsakeN"),
            ("f0rsakeN", "TIG fOrsakeN PLANTING", 0, None),
            ("Zedd", "TIG Zed PLANTING", 0, None),
        ):
            with self.subTest(card=card, banner=banner, place=place):
                self.assertEqual(self.planter(card, "Paper", banner, place=place)[0]["value"], planter)

    def test_without_a_list_a_name_that_can_be_misread_is_marked_wherever_it_stands(self):
        def often(**counts):
            return [name.replace("_", "¡") for name, count in counts.items() for _ in range(count)]

        for card, name, marked in (
            ("f0rsakeN", "f0rsakeN", True), ("fOrsakeN", "fOrsakeN", True),
            ("YOU", "YOU", True), ("d4v41", "d4v41", True), ("BerLIN", "BerLIN", True), ("Chronicle", "Chronicle", False),
            ("leaf", "leaf", False), ("MIL", "MIL", False), ("trent", "trent", False),
            (often(jkura=64, jkuro=31), "jkura", True), (often(slowly=84, slawly=5), "slowly", False),
            (often(leaf=74, Teaf=16), "leaf", True), (often(trent=81, trcnt=9), "trent", False),
            (often(trent=80, trcnt=10), "trent", True), (often(Filu=49, _Filu=41), "Filu", False),
            (often(_Filu=49, Filu=41), "¡Filu", True),
            # Ten readings alike can be chance, and a first I can be an l.
            (often(jkura=10), "jkura", True), ("Ieaf", "Ieaf", True),
        ):
            with self.subTest(card=name, marked=marked):
                pictures = len(card) if isinstance(card, list) else 30
                saw = lambda **more: self.planter(card, ["Zed"] * pictures, f"TIG {name} PLANTING", pictures=pictures, **more)
                mark = {"as_read": True} if marked else {}
                planter, shown = saw()
                other = {"as_read": True} if pictures < 30 else {}
                self.assertEqual(planter, {"value": name, "picture_ms": planter["picture_ms"], "why": None, **mark})
                self.assertEqual(shown, [
                    {"name": name, "agent": "sova", "agent_from": "screen", "team": "target_team", **mark},
                    {"name": "Zed", "agent": "omen", "agent_from": "screen", "team": "target_team", **other}])
                listed = (RosterPlayer(name, TeamRole.TARGET, "Sova"), RosterPlayer("Zed", TeamRole.TARGET, "Omen"))
                planter, shown = saw(listed=listed)
                self.assertEqual((planter["value"], planter.keys()), (name, {"value", "picture_ms", "why"}))
                self.assertEqual([row.keys() for row in shown], [{"name", "agent", "agent_from", "team"}] * 2)

    def test_a_name_that_can_be_a_teammate_misread_names_no_planter(self):
        for card, teammate, name in (
            ("jkuro", "jkura", "jkuro"), ("jkuro", "jkura", "jkura"), ("f0x", "fOx", "fOx"), ("mil", "mll", "mil"), ("M8", "MB", "MB"),
            ("leaf", "Teaf", "leaf"),
            # The card of one was once read as the name of the other, so the line can be read like that too.
            ("Zed", ["Ned"] * 9 + ["Zed"], "Zed"), (["Zed"] * 9 + ["Ned"], "Ned", "Ned"),
            (["jkura"] * 6 + ["jkuro"] * 4, ["jkuro"] + [None] * 9, "jkura"),
        ):
            with self.subTest(card=card, teammate=teammate, name=name):
                cards = [row if isinstance(row, list) else [row] * 10 for row in (card, teammate)]
                planter, _ = self.planter(*cards, f"TIG {name} PLANTING", pictures=10)
                self.assertEqual((planter["value"], "as_read" in planter), (None, False))

    def test_an_agent_misread_once_does_not_make_a_player_a_teammate_of_the_same_name(self):
        round_ = MadeUp(60, plant_s=30, after="spike", banner="TIG Zed PLANTING")
        cards = self.cards("Zed", "Trent", pictures=20)
        cards["readings"][3]["cards"][0]["agent"] = "jett"
        saved = self.analysis(spike=round_.readings.to_dict(), player_cards=cards)
        self.assertEqual(self.add(saved, round_.row)[0][0]["spike"]["planter"]["value"], "Zed")

    def test_without_a_list_a_planter_is_named_only_when_the_line_can_mean_no_teammate(self):
        big = ["Big Zed", "Big Zad", "Big Zcd", "Big Zod", "Big Zid", "Big Zed"]  # A name that is not sure.
        for card, teammate, banner, planter in (
            ("Zed", big, "TIG Big Zed PLANTING", None),
            ("Zed", big, "Big Zed PLANTING", None),
            ("Zed", big, "8ig Zed PLANTING", None),
            ("Zed", "Paper", "TIG Big Zed PLANTING", None),  # The card of Big Zed was never read.
            ("Zed", big, "TIG Zed PLANTING", "Zed"),
            ("Zed", big, "Zed PLANTING", "Zed"),
            ("Zed", "Bigfoot", "BIG Zed PLANTING", "Zed"),
            ("Big Zed", ["Zed", "Zad", "Zcd", "Zod", "Zid", "Zed"], "BIG Zed PLANTING", None),
            ("Big Zed", ["Zed", None, None, None, None, None], "BIG Zed PLANTING", None),
            ("Big Zed", "Paper", "BIG Zed PLANTING", None),
            ("Big Zed", "Paper", "BIG Big Zed PLANTING", "Big Zed"),
            ("Zed", ["ZED", None, None, None, None, None], "TIG ZED PLANTING", None),
            ("Zed", "Paper", "TIG Zed正在部署", "Zed"),
        ):
            with self.subTest(card=card, teammate=teammate, banner=banner):
                self.assertEqual(self.planter(card, teammate, banner)[0]["value"], planter)

    def test_names_that_failed_to_be_read_are_no_questions_about_who_played(self):
        cards = self.cards(*[[None] * 6] * 2)
        listed = (RosterPlayer("Zed", TeamRole.TARGET, "Sova"), RosterPlayer("Bo", TeamRole.OPPONENT, "Omen"))
        asked = lambda: self.add(self.analysis(player_cards=cards), MadeUp(60).row, listed=listed)[1]
        self.assertEqual(len(asked()), 2)
        cards["not_read"] = [{"since_ms": 100_000, "until_ms": 105_000, "why": "text_failed", "who": None}]
        self.assertEqual(asked(), [])
        cards["not_read"][0].update(since_ms=500_000, until_ms=505_000)  # on another map
        self.assertEqual(len(asked()), 2)

    def test_the_large_files_of_many_recordings_are_not_kept_or_read_twice(self):
        saved = [self.analysis(player_cards=self.cards(f"Zed{number}", "Paper")) for number in range(20)]
        look = lambda: [self.add(analysis, MadeUp(60).row)[2] for analysis in saved]
        first = look()
        self.assertLessEqual(screen_readings._load.cache_info().currsize, 2)
        with mock.patch.object(screen_readings.json, "loads", side_effect=AssertionError("read twice")):
            self.assertEqual(look(), first)
        # A file that changes later is seen, even one that was only just used.
        row = saved[-1]["screen_readings"]["files"]["player_cards"]
        (self.artifacts.root / row["relative_path"]).write_text("damaged")
        self.assertIn("missing or damaged", look()[-1]["screen_readings"][0]["text"])

    def test_the_agent_on_screen_wins_over_the_list_and_the_difference_is_one_question(self):
        listed = (RosterPlayer("Zed", TeamRole.TARGET, "Omen"), RosterPlayer("Paper", TeamRole.TARGET, "Sova"),
                  RosterPlayer("Bench", TeamRole.OPPONENT, "Sage"))
        _, texts, part = self.add(self.analysis(player_cards=self.cards("Zed", "Paper")), MadeUp(60).row, listed=listed)
        self.assertEqual([(row["name"], row["agent"], row["agent_from"], row["team"]) for row in part["players"][0]["players"]], [
            ("Zed", "sova", "screen", "target_team"), ("Paper", "omen", "screen", "target_team"), ("Bench", "Sage", "match", "opponent")])
        self.assertEqual(len(texts), 2, texts)
        self.assertTrue(texts[0].startswith("Ascent: the match data says that Zed plays Omen and Paper plays Sova"), texts)
        self.assertEqual(texts[1], "Ascent: the player cards never show the name Bench. Check whether Bench played.")

    def test_a_map_that_never_shows_a_card_says_so_once(self):
        never = {"readings": [], "not_read": [{"since_ms": 100_000, "until_ms": 160_000, "why": "not_shown", "who": None}], "doubts": []}
        _, texts, part = self.add(self.analysis(player_cards=never), MadeUp(60).row)
        self.assertEqual(texts, ["Ascent: the app did not find the player cards on screen."])
        self.assertNotIn("players", part)
        # A picture of another shape, or a map without a known time of live play.
        for not_read in ([{**never["not_read"][0], "why": "not_read"}], []):
            unread = {**never, "not_read": not_read}
            self.assertEqual(self.add(self.analysis(player_cards=unread), MadeUp(60).row)[1:],
                             (["Ascent: the app did not read the player cards on this map."], {}))
            # An unknown screen layout is already said once for the recording.
            unread["doubts"] = [{"what": player_cards.NO_PLACES}]
            self.assertEqual(self.add(self.analysis(player_cards=unread), MadeUp(60).row)[1:], ([], {}))



class Abilities(MadeUpReadings):
    """Who used what, from made-up cards. A look is (agent, charges or DEAD or None, ultimate ready), one a second from 100 s on."""

    def watch(self, looks, *rounds, names=("Zed",), side="left", more=(), name_pictures=40, **options):
        """looks has one row of cards for each second. Pictures before the first round name every player often enough."""

        second = lambda at, cards: {"at_ms": 100_000 + round(1_000 * at), "phase": "live", "cards": cards}
        named = [second(-40 + at / 2, [{**card(look[0], (None,) * 3, ready=None, side=side, place=place), "name": name}
                                        for place, (look, name) in enumerate(zip(looks[0], names))]) for at in range(name_pictures)]
        played = [second(at, [card(look[0], look[1], ready=look[2], side=side, place=place) for place, look in enumerate(row)])
                  for at, row in enumerate(looks)]
        rounds = rounds or (self.round(len(looks)),)
        first, *others = rounds
        rounds = (replace(first, start_ms=first.start_ms - 20_000), *others)
        saved = self.analysis(player_cards={"readings": [*named, *played, *more], "not_read": [], "doubts": []})
        return self.add(saved, *rounds, **options)[0]

    def round(self, seconds, number=1, start=100_000, **changed):
        return replace(MadeUp(seconds).row, number=number, start_ms=start - 30_000, live_start_ms=start, live_play_ms=start,
                       resolution_ms=start + 1_000 * seconds, end_ms=start + 1_000 * seconds + 5_000, **changed)

    def one(self, agent, looks, *rounds, ready=(), **more):
        """The entry of one player, second by second."""

        ready = [*ready, *[False] * (len(looks) - len(ready))]
        entry, = self.watch([[(agent, look, full)] for look, full in zip(looks, ready)], *rounds, **more)[0]["abilities"]
        return entry

    def test_every_pinned_agent_has_four_names(self):
        agents = {row["id"] for row in json.loads((ROOT / "data/vision/minimap-positions.json").read_text())["agents"]}
        self.assertEqual(set(screen_readings.ABILITIES), agents)
        self.assertTrue(all(len(set(names.values())) == 4 for names in screen_readings.ABILITIES.values()))

    def test_a_use_has_the_name_of_the_ability_and_what_is_empty_is_left_out(self):
        looks = [(1, 2, 1)] * 3 + [(1, 1, 1)] * 3
        self.assertEqual(self.one("sova", looks), {
            "name": "Zed", "team": "target_team", "agent": "sova",
            "uses": [{"ability": "Shock Bolt", "since_ms": 102_000, "at_ms": 103_000}]})
        # Two at once, several shots of one gun, and a device that can be the same one again.
        self.assertEqual(self.one("fade", [(2, 1, 1)] * 2 + [(0, 1, 1)] * 3)["uses"][0]["charges"], 2)
        shots = self.one("chamber", [(1, 8, 1)] * 3 + [(1, 7, 1)] * 3 + [(1, 5, 1)] * 3)["uses"]
        self.assertEqual(shots, [{"ability": "Headhunter", "since_ms": 102_000, "at_ms": 103_000, "charges": 3, "last_ms": 106_000}])
        turret = self.one("killjoy", [(2, 1, 1)] * 3 + [(2, 1, 0)] * 3 + [(2, 1, 1)] * 3 + [(2, 1, 0)] * 3)["uses"]
        self.assertEqual([(use["ability"], use.get("maybe_same_device")) for use in turret], [("TURRET", None), ("TURRET", True)])

    def test_what_was_left_at_a_death_and_no_time_of_the_death_itself(self):
        entry = self.one("breach", [(1, 2, 1)] * 3 + [(1, 2, 0)] * 3 + [None] + [DEAD] * 3, ready=[True] * 10)
        self.assertEqual(entry["left"], [{
            "at_ms": 105_000, "charges": {"Aftershock": 1, "Flashpoint": 2, "Fault Line": 0}}])
        self.assertEqual(entry["ultimate"]["ready_at_death"], True)
        self.assertNotIn("not_seen", entry)
        self.assertNotIn("ultimate", self.one("breach", [(1, 2, 1)] * 5 + [DEAD] * 3))
        self.assertIs(self.one("breach", [(1, 2, 1)] * 6 + [DEAD] * 3, ready=[True] * 2)["ultimate"]["ready_at_death"], False)
        for agent in ("breach", "clove", "viper", "reyna", "phoenix"):
            with self.subTest(agent):
                entry = self.one(agent, [(1, 1, 1)] * 3 + [None] * 4 + [DEAD] * 3, ready=[True] * 10)
                self.assertNotIn("died", json.dumps(entry))
                self.assertNotIn("107000", json.dumps(entry))
        # Who lives has nothing left at a death.
        self.assertNotIn("left", self.one("breach", [(1, 2, 1)] * 5))

    def test_a_player_who_came_back_has_no_time_of_the_first_death(self):
        """The first life has a single clear picture, so no row of it says that it ended with a death."""

        entry = self.one("sova", [(1, 2, 1)] + [None] * 3 + [DEAD] * 3 + [(1, 2, 1)] * 5)
        self.assertNotIn("104000", json.dumps(entry))
        self.assertIn({"since_ms": 100_000, "why": "unclear"}, [
            {name: value for name, value in row.items() if name != "abilities"} for row in entry["not_seen"]])

    def test_only_three_ultimates_have_a_proven_time_of_use(self):
        for agent, proven in (("sova", False), ("raze", False), ("phoenix", True), ("kayo", True)):
            with self.subTest(agent):
                entry = self.one(agent, [(1, 1, 1)] * 24, ready=[True] * 18)["ultimate"]
                self.assertEqual((entry["ready_ms"], entry["ready_at_start"]), (100_000, True))
                use, = entry["uses"]
                self.assertEqual((use["at_ms"], use.get("time_proven")), (118_000, True if proven else None))
                # The ring of Phoenix stays full while he is back at the start.
                self.assertEqual(use["since_ms"], 102_000 if agent == "phoenix" else 117_000)
        clove = self.one("clove", [(1, 1, 1)] * 3 + [DEAD] * 4 + [(1, 1, 1)] * 5, ready=[True] * 6)["ultimate"]
        self.assertEqual([use["time_proven"] for use in clove["uses"]], [True])

    def test_whether_an_ultimate_was_ready_at_the_start_is_yes_no_or_not_known(self):
        full, late = [(1, 2, 1)] * 6, [None] * 2 + [(1, 2, 1)] * 5
        hidden = replace(self.round(6), live_start_ms=None)
        for title, looks, rounds, ready, expected in (
            ("ready", full, (), [True] * 6, {"ready_ms": 100_000, "ready_at_start": True}),
            ("filled in play", full, (), [False] * 3 + [True] * 3, {"ready_ms": 103_000, "ready_at_start": False}),
            ("the start was not shown", full, (hidden,), [True] * 6, {"ready_ms": 100_000}),
            ("filled after a start that was not shown", full, (hidden,), [False] * 3 + [True] * 3, {"ready_ms": 103_000}),
            ("the first clear picture is late", late, (), [None] * 2 + [True] * 5, {"ready_ms": 102_000}),
        ):
            with self.subTest(title):
                self.assertEqual(self.one("sova", looks, *rounds, ready=ready)["ultimate"], {"ability": "Hunter's Fury", **expected})

    def test_every_reason_reaches_the_report(self):
        full = [(1, 2, 1)] * 6
        whys = lambda agent, looks, **more: {
            row["why"] for row in self.one(agent, looks, **more).get("not_seen", ())}
        self.assertEqual(whys("sova", full), set())
        self.assertIn("gone_before", whys("sova", [(0, 2, 1)] * 6))
        self.assertIn("no_charge_shown", whys("viper", full))
        # `left` already says it for the abilities that it has.
        self.assertEqual(whys("sova", full + [DEAD] * 3), set())
        self.assertIn("before_death", whys("viper", full + [DEAD] * 3))
        self.assertIn("after_death", whys("clove", full + [DEAD] * 3))
        self.assertIn("maybe_running", whys("phoenix", full, ready=[True] * 6))
        self.assertIn("unclear", whys("sova", full[:2] + [None] * 5 + full[:2]))
        self.assertIn("not_read", {row["why"] for row in self.one("sova", full, self.round(20))["not_seen"]})
        gone = self.watch([[("sova", (1, 2, 1), False)]] * 3 + [[]] * 6 + [[("sova", (1, 2, 1), False)]] * 3)[0]["abilities"][0]
        self.assertEqual(gone["not_seen"], [{"since_ms": 102_000, "until_ms": 109_000, "why": "not_shown"}])
        for looks in ([(1, 2, 2)] * 6, [(1, 2, 2)] * 3 + [(1, 1, 1)] * 5, [(1, 2, 2)] * 3 + [DEAD] * 4):
            entry = self.one("reyna", looks)
            self.assertNotIn("uses", entry)
            self.assertIn({"Devour", "Dismiss"}, [set(row["abilities"]) for row in entry["not_seen"] if row["why"] == "shared_charge"])
            self.assertFalse({"Devour", "Dismiss"} & {name for row in entry.get("left", ()) for name in row["charges"]})

    def test_names_teams_and_a_card_without_a_sure_player(self):
        looks = [[("sova", (1, 2, 1), False), ("omen", (2, 1, 2), False)]] * 5
        who = lambda **more: [(row["name"], row.get("as_read"), row["team"], row["agent"]) for row in self.watch(looks, **more)[0]["abilities"]]
        for place, side, team in ((0, "left", "target_team"), (1, "left", "opponent"), (0, "right", "opponent"), (None, "left", None)):
            with self.subTest(place=place, side=side):
                self.assertEqual(who(names=("f0x", "Trent"), place=place, side=side),
                                 [("Trent", None, team, "omen"), ("f0x", True, team, "sova")])
        listed = (RosterPlayer("f0x", TeamRole.TARGET, "Sova"), RosterPlayer("Trent", TeamRole.TARGET, "Omen"))
        self.assertEqual(who(names=("f0x", "Trent"), listed=listed), [
            ("Trent", None, "target_team", "omen"), ("f0x", None, "target_team", "sova")])
        # The name of Trent's card was never read.
        self.assertEqual(who(names=("Zed", None)), [(None, None, "target_team", "omen"), ("Zed", None, "target_team", "sova")])

    def test_an_agent_misread_for_a_moment_is_nobody(self):
        zed = [[("sova", (1, 2, 1), False)]] * 9
        agents = lambda looks, **more: [row["agent"] for row in self.watch(looks, **more)[0]["abilities"]]
        self.assertEqual(agents([*zed[:7], [("sova", (1, 2, 1), False), ("jett", (1, 1, 1), False)]] + zed[:1]), ["sova"])
        team = [[(agent, (1, 1, 1), False) for agent in ("sova", "omen", "sage", "raze", "jett")]]
        looks = [*team * 2, *[[*team[0], ("skye", (1, 1, 1), False)]] * 8]
        for names in (("Ann", "Bob", "Cid", "Dan", "Eve"), ("Ann", "Bob", "Cid", "Dan", None)):  # or one player is not sure
            with self.subTest(names=names):
                self.assertEqual(agents(looks, names=names), ["jett", "omen", "raze", "sage", "sova"])
        # A list with a sixth player of one side leaves no place for a card without one either.
        names = ("Ann", "Bob", "Cid", "Dan", "Eve", "Fay")
        found = agents([[*team[0], ("skye", (1, 1, 1), False), ("breach", (1, 1, 1), False), ("yoru", (1, 1, 1), False)]] * 8, names=names,
                       listed=tuple(RosterPlayer(name, TeamRole.TARGET, None) for name in names))
        self.assertEqual(found, ["jett", "omen", "raze", "sage", "skye", "sova"])

    def test_a_player_without_a_name_who_was_hidden_for_a_round_has_an_entry_that_says_so(self):
        both = [("sova", (1, 2, 1), False), ("omen", (2, 1, 2), False)]
        first, second = self.watch([both] * 6 + [both[:1]] * 5, self.round(5), self.round(5, number=2, start=106_000), names=("Zed", None))
        self.assertEqual([(row["name"], row["agent"]) for row in second["abilities"]], [(None, "omen"), ("Zed", "sova")])
        self.assertNotIn("not_seen", first["abilities"][0])
        self.assertEqual(second["abilities"][0]["not_seen"], [{"since_ms": 106_000, "until_ms": 111_000, "why": "not_shown"}])

    def test_a_start_or_an_end_that_was_not_shown_is_not_taken_for_nothing_happened(self):
        looks = [(1, 2, 1)] * 6
        entry = self.one("sova", looks, replace(self.round(6), live_start_ms=None), ready=[True] * 6)
        self.assertEqual(entry["not_seen"], [{"until_ms": 100_000, "why": "not_read"}])
        self.assertEqual(entry["ultimate"], {"ability": "Hunter's Fury", "ready_ms": 100_000})
        used = [(1, 2, 1)] * 3 + [(1, 1, 1)] * 3
        entry = self.one("sova", used, replace(self.round(20), resolution_ms=None))
        self.assertEqual([use["at_ms"] for use in entry["uses"]], [103_000])
        self.assertEqual(entry["not_seen"], [{"since_ms": 105_001, "why": "not_read"}])
        entry = self.one("sova", used, replace(self.round(6), live_start_ms=None, live_play_ms=None))
        self.assertEqual(entry, {"name": "Zed", "team": "target_team", "agent": "sova", "not_seen": [{"why": "not_read"}]})

    def test_what_comes_after_the_round_was_decided_is_no_use(self):
        """The cards are still there, and the row of a round ends later than its play."""

        looks = [(1, 2, 1)] * 5 + [(0, 0, 0)] * 3
        self.assertNotIn("uses", self.one("sova", looks, replace(self.round(5), end_ms=112_000)))

    def test_a_charge_that_only_another_map_shows_is_not_taken_for_not_used(self):
        """How many charges an agent can have does not depend on the map. What was used there stays there."""

        looks = [(1, 1, 1)] * 5
        other = [{"at_ms": 900_000 + 1_000 * at, "phase": "live", "cards": [card("sova", (1, 2 if at < 5 else 0, 1), ready=at < 5)]}
                 for at in range(10)]
        alone = self.one("sova", looks)
        self.assertEqual(alone, {"name": "Zed", "team": "target_team", "agent": "sova"})
        self.assertEqual(self.one("sova", looks, more=other), {
            **alone, "not_seen": [{"abilities": ["Shock Bolt"], "since_ms": 100_000, "until_ms": 100_000, "why": "gone_before"}]})

    def test_a_corrected_round_turns_the_facts_without_reading(self):
        looks = [[("sova", (1, 2, 1), False)]] * 3 + [[("sova", (1, 1, 1), False)]] * 7
        uses = lambda *rounds: [len(row["abilities"][0].get("uses", ())) for row in self.watch(looks, *rounds)]
        with mock.patch.object(screen_readings, "visit_selective", side_effect=AssertionError("read")):
            self.assertEqual(uses(self.round(5), self.round(4, number=2, start=106_000)), [1, 0])
            self.assertEqual(uses(self.round(2), self.round(7, number=2, start=102_000)), [0, 1])

    def test_a_failure_costs_only_the_abilities(self):
        round_ = MadeUp(60, plant_s=30, after="spike")
        cards = {"readings": [{"at_ms": 100_000 + 1_000 * at, "phase": "live", "cards": [{**card("sova", (1, 2, 1)), "name": "Zed"}]}
                              for at in range(60)], "not_read": [], "doubts": []}
        saved = self.analysis(spike=round_.readings.to_dict(), player_cards=cards)
        whole, _, players = self.add(saved, round_.row)
        self.assertEqual(whole[0]["abilities"][0]["name"], "Zed")
        screen_readings._ability_facts.cache_clear()
        with (mock.patch.object(screen_readings.ability_use, "facts", side_effect=ZeroDivisionError("broken")),
              self.assertLogs("backend.screen_readings", "ERROR")):
            shown, texts, part = self.add(saved, round_.row)
        self.assertEqual((shown[0]["spike"], part), (whole[0]["spike"], players))
        self.assertNotIn("abilities", shown[0])
        self.assertEqual(texts, ["Ascent: the app could not work out who used which ability."])

    def test_the_facts_are_made_once_and_one_report_cannot_change_the_next(self):
        looks = [(1, 2, 1)] * 3 + [(1, 1, 1)] * 3
        first = self.one("sova", looks)
        expected = copy.deepcopy(first)
        first["uses"].clear()
        with mock.patch.object(screen_readings.ability_use, "facts", side_effect=AssertionError("made twice")):
            self.assertEqual(self.one("sova", looks), expected)


class FilledSides(ReportCase):
    def test_a_side_from_the_rest_of_its_half_is_the_one_that_the_facts_use(self):
        self.start(*(round_(number, kills=first_kill(TARGET[0]), side=None if number == 4 else "attack") for number in (1, 2, 3, 4)))
        with mock.patch.object(ScreenFacts, "make", return_value=[]) as make:
            self.part()
        self.assertEqual([fact.side for fact in make.call_args.args[0]], ["attack"] * 4)


class PlayerQuestions(unittest.TestCase):
    def test_a_name_that_can_be_misread_is_not_stated_as_what_the_cards_show(self):
        two = lambda *seen: {"what": "two_agents", "player": "jkura", "seen": [[*row, 4] for row in seen]}
        for doubt, text in (
            (two(("left", "sova"), ("left", "kayo")), "a player read as jkura with Sova and KAY/O. Check which agent is right."),
            (two(("left", "sova"), ("right", "sova")), "a player read as jkura with Sova in both teams. Check which team this player "
                                                       "played for."),
            ({"what": "two_agents", "players": ["Zed", "jkura"], "seen": "sova"},
             "Sova for both Zed and a player read as jkura. Check who plays Sova."),
            ({"what": "few_pictures", "player": "jkura", "listed": None, "seen": []},
             "a player read as jkura in too few pictures to be sure of the agent."),
        ):
            with self.subTest(text):
                self.assertEqual(screen_readings._questions([doubt], frozenset({"jkura"})), [f"the player cards show {text}"])

    def test_every_doubt_is_one_question_and_a_swap_is_one_too(self):
        other = lambda player, listed, seen: {"what": "other_agent", "player": player, "listed": listed, "seen": seen}
        for doubts, expected in (
            ([other("Zed", "Sova", "sage"), other("Ana", "Sage", "sova")], [
                "the match data says that Zed plays Sova and Ana plays Sage, but on the player cards it is the other way round. "
                "Check who plays which agent."]),
            ([other("Zed", "KAY/O", "sage")], [
                "the match data says that Zed plays KAY/O, but the player cards show Sage. "
                "Check which agent is right."]),
            ([{"what": "not_seen", "player": "Zed", "listed": "Sova"}, {"what": "not_listed", "name": "Bo", "side": "left", "seen": "sova"}],
             ["the match data lists Zed with Sova, but the player cards show the name Bo with that agent. Check who played."]),
            ([{"what": "not_listed", "name": "Bo", "side": "left", "seen": "sova"}],
             ["the player cards show Bo with Sova, who is not in the match data. Check who played."]),
            ([{"what": "not_seen", "player": "Zed", "listed": None}],
             ["the player cards never show the name Zed. Check whether Zed played."]),
            ([{"what": "two_agents", "player": "Zed", "seen": [["left", "sova", 4], ["left", "kayo", 4]]}],
             ["the player cards show Zed with Sova and KAY/O. Check which agent is right."]),
            ([{"what": "two_agents", "player": "Zed", "seen": [["left", "sova", 4], ["right", "sova", 4]]}],
             ["the player cards show Zed with Sova in both teams. Check which team Zed played for."]),
            ([{"what": "two_agents", "players": ["Zed", "Ana"], "seen": "sova"}],
             ["the player cards show Sova for both Zed and Ana. Check who plays Sova."]),
            ([{"what": "few_pictures", "player": "Zed", "listed": "Sova", "seen": []}],
             ["the player cards show Zed in too few pictures to be sure of the agent."]),
            ([{"what": "other_side", "player": "Zed", "side": "left", "seen": "sova"}],
             ["the player cards show Zed in the other team. Check which team Zed played for."]),
        ):
            for order in (doubts, doubts[::-1]):
                with self.subTest(doubts=order):
                    found = screen_readings._questions(copy.deepcopy(order))
                    self.assertEqual(len(found), len(expected))
                    if order is doubts:
                        self.assertEqual(found, expected)
