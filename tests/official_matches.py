"""Invented official matches in the shape of the service's answers, and a stand-in for the service itself."""
from __future__ import annotations

import json
import random

from wayfinder.official_data import MATCHES_URL, OfficialData

KEY = "invented-key-0123456789"
MAPS = ("ascent", "bind", "haven", "lotus", "sunset", "pearl")
AGENTS = ("sova", "omen", "jett", "killjoy", "kay/o")
_LETTERS = "bcdfglmnprstvz"


def team(rng: random.Random, number: int) -> dict:
    tag = "".join(rng.sample(_LETTERS, 3)).upper()
    players = tuple("".join(rng.choices(_LETTERS + "aeiou", k=rng.randint(5, 9))) + f"{number}{slot}" for slot in range(5))
    return {"id": str(number), "name": f"Team {''.join(rng.sample(_LETTERS, 6)).title()}", "tag": tag, "players": players}


def winners(rng: random.Random, start=()) -> list[int]:
    """The winning team of every round of a finished map."""

    rows, score = [], [0, 0]
    strength = rng.uniform(0.35, 0.65)
    while max(score) < 13 or abs(score[0] - score[1]) < 2:
        winner = start[len(rows)] if len(rows) < len(start) else int(rng.random() > strength)
        rows.append(winner)
        score[winner] += 1
    return rows


def game(rng: random.Random, teams, ordinal: int, *, name=None, won=None, kills=()) -> dict:
    """One finished map. kills lists (killer, victim) pairs for the first rounds, and the others are invented."""

    won = won or winners(rng)
    rounds = []
    for number, winner in enumerate(won, 1):
        pairs = kills[number - 1] if number <= len(kills) else [
            (rng.choice(teams[side]["players"]), rng.choice(teams[1 - side]["players"]))
            for side in (rng.randint(0, 1) for _ in range(rng.randint(3, 9)))]
        first_attacks = (number <= 12) == (ordinal % 2 == 1)
        rounds.append({"type": "round", "sequenceNumber": number, "finished": True, "teams": [
            {"id": row["id"], "side": "attacker" if (place == 0) == first_attacks else "defender", "won": place == winner,
             "players": [{"name": player, "kills": sum(killer == player for killer, _victim in pairs),
                          "deaths": sum(victim == player for _killer, victim in pairs)} for player in row["players"]]}
            for place, row in enumerate(teams)]})
    return {"sequenceNumber": ordinal, "finished": True, "map": {"name": name or rng.choice(MAPS)}, "segments": rounds,
            "teams": [{"id": row["id"], "name": row["name"], "score": won.count(place), "won": won.count(place) == max(
                won.count(0), won.count(1)), "players": [
                    {"name": player, "character": {"name": agent}} for player, agent in zip(row["players"], AGENTS)]}
                for place, row in enumerate(teams)]}


class Service:
    """Answers the app's questions from invented series, and counts them."""

    def __init__(self):
        self.series: dict[str, dict] = {}
        self.states: dict[str, dict] = {}
        self.teams: dict[str, dict] = {}
        self.asked = 0
        self.fault = None

    def add(self, teams, games, *, event="VCT Nowhere - Stage 2 2031 (Regular Season: Group B)",
            date="2031-07-25T17:00:00Z") -> str:
        series_id = str(9_000 + len(self.series))
        info = [{"id": row["id"], "name": row["name"], "nameShortened": row["tag"]} for row in teams]
        self.teams.update({row["id"]: row for row in info})
        self.series[series_id] = {"id": series_id, "startTimeScheduled": date, "teams": [{"baseInfo": row} for row in info],
                                  "tournament": {"id": "1", "name": event}}
        self.states[series_id] = {"id": series_id, "finished": True, "games": games}
        return series_id

    def post(self, url: str, key: str, body: bytes) -> tuple[int, bytes]:
        self.asked += 1
        if self.fault == "timeout":
            raise TimeoutError
        if self.fault == "offline":
            raise OSError(f"no route, key {key}")
        if key != KEY or self.fault == "refused":
            return 200, json.dumps({"errors": [{"message": f"bad key {key}", "extensions": {
                "errorType": "UNAUTHENTICATED"}}]}).encode()
        if self.fault is not None:
            return self.fault
        asked = json.loads(body)
        query, values = asked["query"], asked["variables"]
        if url != MATCHES_URL:
            state = self.states.get(values["id"])
            if "titleVersion" in query:
                state = {"finished": True, "games": [{"titleVersion": {"name": "31.07"}}]}
            data = {"seriesState": state}
        elif "teams(first" in query:
            (field, how), = ((name, rule) for name, rule in values["filter"].items() if name != "titleId")
            text = next(iter(how.values())).casefold()
            data = {"teams": {"edges": [{"node": row} for row in self.teams.values()
                                       if (text in row[field].casefold() if "contains" in how else text == row[field].casefold())]}}
        elif "$event" in query:
            dates = sorted(row["startTimeScheduled"] for row in self.series.values() if values["event"] in row["tournament"]["name"])
            date = dates[0 if values["direction"] == "ASC" else -1:][:1]
            data = {"allSeries": {"edges": [{"node": {"startTimeScheduled": value}} for value in date]}}
        else:
            rows = [row for row in self.series.values()
                    if {team["baseInfo"]["id"] for team in row["teams"]} & set(values["teams"])]
            data = {"allSeries": {"pageInfo": {"hasNextPage": False, "endCursor": None}, "edges": [{"node": row} for row in rows]}}
        return 200, json.dumps({"data": data}).encode()

    def data(self, folder, key=KEY) -> OfficialData:
        return OfficialData(folder, key=lambda: key, post=self.post, sleep=lambda _seconds: None)
