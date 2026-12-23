"""Tests written before the parts that make them pass, and what they share: a saved report with invented rounds.

A test marked waits_for("claims") is an expected failure until that part is built. The builder takes the mark away.
TACTICUE_PARTS=claims (several with commas, or all) runs the tests of that part as usual ones, to see how they fail.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import unittest

from sqlalchemy import select

from tests.killfeed_video import players
from wayfinder.domain import Artifact, MapGame, Source, SourceEvidence, SourcePublication

TARGET, OPPONENT = players()
_RUN_AS_USUAL = set(filter(None, os.environ.get("TACTICUE_PARTS", "").split(",")))
# Every invented round lasts this long and is played from its first second to its eighth. The recording holds four of them.
ROUND_MS = 9_000


def waits_for(part: str):
    def mark(test):
        test.waits_for = part
        return test if _RUN_AS_USUAL & {part, "all"} else unittest.expectedFailure(test)
    return mark


def round_(number, winner="us", side="attack", kills=(), gaps=(), notices=()):
    """kills are (second, killer, victim), gaps are (kind, from second, to second), notices are (kind, words)."""
    return {"number": number, "winner": winner, "side": side, "kills": kills, "gaps": gaps, "notices": notices}


def first_kill(killer, second=3, victim=None):
    return ((second, killer, victim or (OPPONENT if killer in TARGET else TARGET)[0]),)


def save_rounds(built, *maps):
    """Publish an analysis whose maps are these invented (name, rounds), in the form in which the app saves it.

    The first map is the one that was analyzed. The others are added after it, in the same recording and series.
    """
    with built.store.session() as session:
        publication = session.scalars(select(SourcePublication)).one()
        saved = session.get(Artifact, publication.result_artifact_id)
        content = built.artifacts.resolve(saved).read_bytes()
        original = built.__dict__.setdefault("first_result", content)
        result = json.loads(original)
        analysis = result["analysis"]
        template = analysis["machine_read_rounds"][0]
        kill = next(row for row in template["observations"] if row["attributes"]["vision_kind"] == "kill")
        source = session.get(Source, publication.source_id)
        clip = session.scalar(select(Artifact).where(Artifact.sha256 == kill["evidence_ids"][0]))
        length = sum(len(rounds) for _name, rounds in maps) * ROUND_MS
        if not session.scalar(select(SourceEvidence.id).where(SourceEvidence.end_ms == length, SourceEvidence.start_ms == 0)):
            session.add(SourceEvidence(source_id=source.id, artifact_id=clip.id, source_sha256=source.content_sha256,
                                       start_ms=0, end_ms=length))
        games = list(session.scalars(select(MapGame).order_by(MapGame.id)))
        for ordinal in range(len(games) + 1, len(maps) + 1):
            games.append(MapGame(series=games[0].series, ordinal=ordinal, official_map="", metadata_json=dict(games[0].metadata_json)))
            session.add(games[-1])
        session.flush()
        analysis.update(machine_read_rounds=[], unknowns=[], notices={}, official_record=[])
        start_ms = 0
        for game, (name, rounds) in zip(games, maps):
            game.official_map = name
            analysis["baselines"].setdefault(str(game.id), {})
            for row in rounds:
                analysis["machine_read_rounds"].append(_saved(template, kill, game.id, name, row, start_ms))
                for kind, words in row["notices"]:
                    text = f"{name} round {row['number']}: {words}"
                    analysis["unknowns"].append(text)
                    analysis["notices"][text] = {"map_game_id": str(game.id), "place": "", "kind": kind,
                                                 "round_number": row["number"], "body": words}
                start_ms += ROUND_MS
        reference = built.artifacts.put_bytes(json.dumps(result, sort_keys=True).encode(), saved.media_type)
        ids = [game.id for game in games[:len(maps)]]
    artifact = built.store.register_artifact(reference)
    with built.store.session() as session:
        session.scalars(select(SourcePublication)).one().result_artifact_id = artifact.id
    return ids


def _saved(template, kill, game_id, name, row, start_ms):
    saved = copy.deepcopy(template)
    moment = lambda second: int(start_ms + second * 1_000)
    winner = {"us": "fnatic", "them": "koi", None: None}[row["winner"]]
    saved.update(
        id=f"round-{row['number']}", number=row["number"], start_ms=start_ms, end_ms=moment(9), live_start_ms=moment(1),
        live_play_ms=moment(1), resolution_ms=moment(8), score_before=None, score_after=None, side=row["side"], winner=winner,
        overtime=row["number"] >= 25, stages=[], state_intervals=[],
        critical_ambiguities=[{"code": kind, "message": f"Invented gap ({kind}).", "start_ms": moment(since),
                               "end_ms": moment(until), "round_number": row["number"]} for kind, since, until in row["gaps"]])
    if any(kind == "live_start_not_shown" for kind, *_times in row["gaps"]):
        saved["live_start_ms"] = None
    for field in ("official", "clip"):
        saved.pop(field, None)
    saved["context"].update(map_game_id=str(game_id), official_map=name, round_number=row["number"], side=row["side"] or "unknown",
                            observed_at_ms=moment(8), won=None if winner is None else winner == "fnatic")
    saved["observations"] = []
    for second, killer, victim in row["kills"]:
        ours = killer in TARGET or victim in OPPONENT
        entry = copy.deepcopy(kill)
        entry.update(id=hashlib.sha256(f"{game_id}:{moment(second)}:{killer}:{victim}".encode()).hexdigest(), timestamp_ms=moment(second),
                     map_game_id=str(game_id), round_number=row["number"], player=killer)
        entry["attributes"]["vision_value"].update(
            killer=killer, victim=victim, killer_role="target_team" if ours else "opponent",
            victim_role="opponent" if ours else "target_team")
        saved["observations"].append(entry)
    return saved


class PartCase(unittest.TestCase):
    """What every part's tests ask of a report. The shapes are the ones the plan gives."""

    built = None

    def part(self, **scope):
        built = self.built
        report = built.service().dossier(target_team=scope.get("team", "Fnatic"), meta_window_id=scope.get("window", built.window))
        return report["machine_read_rounds"]

    def claims(self, kind, *, side=None, player=None, official_map=None, part=None):
        part = part or self.part()
        self.assertTrue(part["rounds"], "the report lists no rounds, so this test proves nothing")
        self.assertIn("claims", part, "the report counts nothing from the rounds that the app read")
        return [row for row in part["claims"] if row["kind"] == kind and side in (None, row["side"])
                and player in (None, row["player"]) and official_map in (None, row["official_map"])]

    def claim(self, kind, **which):
        found = self.claims(kind, **which)
        self.assertEqual(len(found), 1, (kind, which, found))
        return found[0]

    def counted(self, claim):
        """Its count, out of how many, and the numbers of the rounds for it, against it and left out."""
        return (claim["count"], claim["out_of"], *(
            [row["round_number"] for row in claim[name]] for name in ("rounds", "against", "left_out")))

    def assert_no_first_kill_counted(self, number, *, part=None):
        """The round is nowhere counted, and it is named with a reason wherever it could have been."""
        claims = self.claims("first_kills", part=part)
        self.assertTrue(claims, "nothing says that the first kills are unknown")
        for claim in claims:
            self.assertNotIn(number, [row["round_number"] for row in (*claim["rounds"], *claim["against"])], claim)
        reasons = [row["reason"] for claim in claims for row in claim["left_out"] if row["round_number"] == number]
        self.assertTrue(reasons and all(reasons), (number, claims))

    def correct(self, game_id, key, change, *, built=None):
        """Change what the app read at one moment, or take that change back with None."""
        service = (built or self.built).service()
        self.assertTrue(hasattr(service, "correct_reading"), "nobody can correct what the app read")
        return service.correct_reading(map_game_id=game_id, key=key, change=change, author="analyst", reason="Seen on the recording.")

    def key(self, number, kill=None, *, official_map=None, game_id=None, part=None):
        """What a correction names: a round, or one of its kills, as the report gives it."""
        row, = (row for row in (part or self.part())["rounds"] if row["round_number"] == number
                and official_map in (None, row["official_map"]) and game_id in (None, int(row["map_game_id"])))
        row = row if kill is None else row["kills"][kill]
        self.assertIn("key", row, "the report gives nothing that a correction could name")
        return row["key"]
