"""The real backend over a recording drawn for these tests, for a browser that uses the page as a person would.

Only the text recognition and the rounds of the map are invented. A request to /_test changes the scene, or makes the next
answers slow or wrong. Every team and player gets an invented name on the way out, and its real one on the way in.
"""
from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.environ.get("ROOT_UNDER_TEST", str(Path(__file__).resolve().parents[2])))

import uvicorn
from fastapi import Request
from sqlalchemy import select
from starlette.responses import Response

from backend import machine_read, screen_readings
from backend.workflow import _KEPT_FOR_CORRECTION
from tests.parts import OPPONENT, TARGET, round_, save_rounds
from tests.scoreboard_video import app as recording
from wayfinder.domain import Artifact, GroundTruthCorrection, MapGame, Series, Source, SourceEvidence, SourcePublication
from wayfinder.extraction import spike
from wayfinder.unknown_match import SERIES

US, THEM = ["Kestrel", "Juno", "Tamsin", "Bramble", "Oslo"], ["Quill", "Vesper", "Marrow", "Pike", "Dune"]
PLAYERS = [*zip(TARGET, US), *zip(OPPONENT, THEM)]
NAMES = [("FNATIC", "Harbor Foxes"), ("Fnatic", "Harbor Foxes"), ("Movistar KOI", "River City"), *PLAYERS, ("KOI", "River City")]
NO_WINNER = (("winner_not_shown", "its winner is unknown."),)
NO_SIDE = (("side_not_shown", "the side is unknown."),)
LATE = (("kill_time_late", "the times of its kills can be up to 5 seconds late."),)
UNREAD = (("killfeed_row_unread", "a kill line could not be read, so a kill may be missing."),)


def invented(text: str) -> str:
    for real, made in NAMES:
        text = text.replace(real, made)
    return text


def real(text: str) -> str:
    text = text.replace("Harbor Foxes", "Fnatic").replace("River City", "KOI")
    for name, made in PLAYERS:
        text = text.replace(made, name)
    return text


def small(first=((2, TARGET[0], OPPONENT[0]), (5, OPPONENT[1], TARGET[1])), second=None, fourth="us", fifth=None):
    return [
        round_(1, "us", kills=first),
        round_(2, second, kills=((3, TARGET[1], OPPONENT[0]),), notices=() if second else NO_WINNER),
        round_(3, "them", kills=((2.5, OPPONENT[0], TARGET[0]), (4, TARGET[2], OPPONENT[3])), notices=UNREAD),
        round_(4, fourth, "defense", kills=((3, TARGET[0], OPPONENT[2]),)),
        round_(5, "us", fifth, kills=((3, TARGET[3], OPPONENT[2]),), notices=() if fifth else NO_SIDE)]


def many(rounds: int, often: int, wins_after: bool = False):
    """Three maps in which the scouted team has the first kill in `often` of ten rounds, and with wins_after wins all those."""

    maps = []
    for place, name in enumerate(("Ascent", "Bind", "Haven")):
        rows = []
        for number in range(1, rounds + 1):
            ours = (number * 7 + place) % 10 < often
            killer, victim = (TARGET[number % 5], OPPONENT[number % 4]) if ours else (OPPONENT[number % 5], TARGET[number % 4])
            winner, notices = "us" if number % 2 or wins_after and ours else "them", ()
            if number % 6 == 5:
                winner, notices = None, NO_WINNER
            rows.append(round_(number, winner, "attack" if (number <= 12) == (place != 1) else "defense",
                               ((3, killer, victim), (5, TARGET[4], OPPONENT[4])), (), notices))
        maps.append((name, rows))
    return maps


def spike_(planted=None, second=None, site=None, planter=None, ending=None, why=spike.NOT_SHOWN, disagreement=None):
    """The Spike facts of a round, given its first moment. What is None is unknown for the reason `why`."""

    def fact(value, asked=True):
        return spike.Fact(value, 0) if value is not None else spike.Fact(why=why if asked else None)

    def at(number, start_ms):
        asked = planted is not False
        # Every invented round is played from its first second on.
        return spike.SpikeFacts(number, fact(planted), fact(second and start_ms + second * 1_000, asked), fact(site, asked),
                                fact(planter, asked), fact(ending), disagreement,
                                100_000 - (second - 1) * 1_000 if second and not disagreement else None)
    return at


# The rounds of the small scene start with a kill on attack, and the third one is lost.
SPIKES = {
    "spikes": {
        1: spike_(True, 5, "A", TARGET[0], spike.DETONATION), 2: spike_(False, ending=spike.TIME),
        3: spike_(True, 4, planter=None, why=spike.COVERED, ending=spike.DEFUSE), 4: spike_(why=spike.TEXT_FAILED),
        5: spike_(True, 5, "B", TARGET[1], disagreement=spike.Disagreement("planted", True, 0, spike.TIME, 0))},
    "spikes unknown": {1: spike_(True, 5, "A", TARGET[0], spike.ELIMINATION), 2: spike_(), 3: spike_(),
                       4: spike_(why=spike.UNCLEAR), 5: spike_()},
}


class Scenes:
    def __init__(self, built) -> None:
        self.built, self.state, self.twins, self.ids, self.spikes = built, {}, False, [], {}
        with built.store.session() as session:
            self.read = session.scalars(select(SourcePublication)).one().result_artifact_id
            self.clips = set(session.scalars(select(SourceEvidence.id)))

    def clear(self) -> None:
        with self.built.store.session() as session:
            for row in session.scalars(select(GroundTruthCorrection).order_by(GroundTruthCorrection.id.desc())):
                session.delete(row)
                session.flush()
            source = session.scalars(select(Source)).one()
            source.metadata_json = {name: value for name, value in source.metadata_json.items() if name != "left_out_of"}
        self.state, self.twins = {"delay": 0, "fail": None, "posts": 0}, False
        self.spikes = {}

    def show(self, name: str) -> None:
        self.clear()
        same = [round_(1, "us", kills=((3, TARGET[0], OPPONENT[0]),)), round_(2, "us", kills=((3, TARGET[1], OPPONENT[1]),))]
        other = [round_(1, "them", kills=((3, OPPONENT[0], TARGET[0]),)), round_(2, "them", kills=((3, TARGET[1], OPPONENT[1]),))]
        maps = {
            "small": lambda: [("Ascent", small())], **dict.fromkeys(SPIKES, lambda: [("Ascent", small())]), "big": lambda: many(24, 5), "habit": lambda: many(24, 9),
            "wins after": lambda: many(24, 5, True),
            "one name": lambda: [("Ascent", same), ("Ascent", other)], "two recordings": lambda: [("Ascent", same), ("Ascent", other)],
            "match not known": lambda: [("Ascent", same), ("unknown map 2", small())],
            "sides": lambda: [("Ascent", [round_(
                number, "us" if number % 2 else "them", None if number in (2, 5) else "attack", ((3, TARGET[number % 5], OPPONENT[0]),),
                (("side_not_shown", 0, 9),) if number in (2, 5) else ()) for number in range(1, 7)])],
            "late": lambda: [("Ascent", [
                round_(1, "us", kills=((3, TARGET[0], OPPONENT[0]), (4, OPPONENT[1], TARGET[1])), notices=LATE),
                round_(2, "us", kills=((3, TARGET[0], OPPONENT[0]), (4, TARGET[2], OPPONENT[1]), (5, OPPONENT[2], TARGET[1])), notices=LATE),
                round_(3, "them", kills=((3, TARGET[1], OPPONENT[0]),))])],
            "one moment": lambda: [("Ascent", [round_(1, kills=((3, TARGET[0], OPPONENT[0]), (3, OPPONENT[1], TARGET[1])))])],
        }[name]()
        self.twins, self.spikes = name == "two recordings", SPIKES.get(name, {})
        self.ids = save_rounds(self.built, *maps)
        with self.built.store.session() as session:
            first, second = (session.get(MapGame, int(self.ids[place])) for place in (0, len(self.ids) - 1))
            if name == "match not known":
                second.series = Series(external_id=f"{SERIES}test:2", target_team=first.series.target_team, opponent="KOI",
                                       segment=first.series.segment, metadata_json={})
                second.metadata_json = {**second.metadata_json, "identity_evidence": ["provider_game_id:FXS"]}
            else:
                for game in session.scalars(select(MapGame)):
                    game.series = first.series

    def as_read(self) -> None:
        """The rounds and clips that the app itself made from the recording, without invented ones."""

        self.clear()
        with self.built.store.session() as session:
            session.scalars(select(SourcePublication)).one().result_artifact_id = self.read
            for row in session.scalars(select(SourceEvidence).where(SourceEvidence.id.not_in(self.clips))):
                session.delete(row)
            # Every scene gives the maps other names.
            session.scalars(select(MapGame).order_by(MapGame.id)).first().official_map = "Ascent"

    def spike_facts(self, _path, _sha256, rounds, *_players):
        return tuple(self.spikes[row.number](row.number, row.start_ms) for row in rounds)

    def read_again(self) -> None:
        """Another reading of the small scene, in which corrected kills have other names or are gone."""

        save_rounds(self.built, ("Ascent", small(((2, TARGET[4], OPPONENT[0]),), "us", "them", "defense")))

    def change_analysis(self, change) -> None:
        with self.built.store.session() as session:
            publication = session.scalars(select(SourcePublication)).one()
            saved = session.get(Artifact, publication.result_artifact_id)
            result = json.loads(self.built.artifacts.resolve(saved).read_bytes())
        change(result["analysis"])
        artifact = self.built.store.register_artifact(
            self.built.artifacts.put_bytes(json.dumps(result, sort_keys=True).encode(), saved.media_type))
        with self.built.store.session() as session:
            session.scalars(select(SourcePublication)).one().result_artifact_id = artifact.id

    def older_reader(self, analysis) -> None:
        analysis["reader_version"] = 0
        text = f"Ascent: {_KEPT_FOR_CORRECTION}"
        analysis["unknowns"].append(text)
        analysis["notices"][text] = {"map_game_id": str(self.ids[0]), "place": "", "kind": "whole_map", "round_number": None,
                                     "body": _KEPT_FOR_CORRECTION}

    def differs(self, differences):
        def change(analysis):
            for row in analysis["machine_read_rounds"]:
                if found := differences.get(str(row["number"])):
                    row["official"] = {"winner": None, "score_before": None, "score_after": None, "unread": [], "differences": found}
        return change

    def answer(self, query) -> bytes:
        if query.get("scene") == "as read":
            self.as_read()
        elif "scene" in query:
            self.show(query["scene"])
        if "read_again" in query:
            self.read_again()
        if "older_reader" in query:
            self.change_analysis(self.older_reader)
        if "differs" in query:
            self.change_analysis(self.differs(json.loads(query["differs"])))
        self.state.update({name: json.loads(query[name]) for name in ("delay", "fail", "posts") if name in query})
        return json.dumps({**self.state, "window": self.built.window}).encode()


def serve(port: int) -> None:
    with recording() as built, tempfile.TemporaryDirectory() as folder:
        built.window = built.run()["meta_window_id"]
        os.environ.update(WAYFINDER_DB_PATH=f"{folder}/app.sqlite3", WAYFINDER_ARTIFACTS_PATH=f"{folder}/artifacts")
        main = importlib.import_module("backend.main")
        main.workflow = built.service()
        scenes = Scenes(built)
        scenes.show("small")
        map_key, file_of = machine_read._map_key, screen_readings.ScreenFacts._file

        def file(facts, analysis, reader):
            if reader is screen_readings._Spike and scenes.spikes:
                return Path(), ""
            return file_of(facts, analysis, reader)

        async def outer(scope, receive, send):
            if scope["type"] != "http":
                return await main.app(scope, receive, send)
            request = Request(scope, receive)
            path = request.url.path
            if path == "/_test":
                return await Response(scenes.answer(dict(request.query_params)))(scope, receive, send)
            if path.startswith("/workflow/evidence/"):
                return await main.app(scope, receive, send)
            body = real((await request.body()).decode()).encode()
            if request.method == "POST" and "/readings/" in path and "x-second" not in request.headers:
                scenes.state["posts"] += 1
                await asyncio.sleep(scenes.state["delay"])
                if scenes.state["fail"]:
                    return await Response("broken", status_code=scenes.state["fail"])(scope, receive, send)
            headers = [row for row in scope["headers"] if row[0] != b"content-length"]
            scope = {**scope, "path": real(path), "raw_path": real(path).encode(),
                     "headers": [*headers, (b"content-length", str(len(body)).encode())]}
            start, chunks, given = {}, [], []

            async def receive_body():
                if given:
                    return {"type": "http.disconnect"}
                given.append(True)
                return {"type": "http.request", "body": body, "more_body": False}

            async def collect(message):
                if message["type"] == "http.response.start":
                    start.update(message)
                else:
                    chunks.append(message.get("body", b""))

            await main.app(scope, receive_body, collect)
            answer = Response(invented(b"".join(chunks).decode()), status_code=start["status"], media_type="application/json")
            return await answer(scope, receive, send)

        # Two recordings of one map need two files. Here, two parts of one recording stand for them.
        with mock.patch.object(machine_read, "_map_key", lambda game: (
                ("one map", game.official_map) if scenes.twins and game is not None else map_key(game))), \
                mock.patch.object(screen_readings.ScreenFacts, "_file", file), \
                mock.patch.object(screen_readings, "_spike_facts", scenes.spike_facts):
            uvicorn.run(outer, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    serve(int(sys.argv[1]))
