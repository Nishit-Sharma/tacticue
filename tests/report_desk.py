"""A coach's desk for tests of a report that grows: reviewed recordings of invented matches, analyzed by the real app.

The recordings are a few bytes, and what is read from their pictures is imitated, so one analysis takes a moment.
"""
from __future__ import annotations

import hashlib
import json
import random
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import func, select

from tests.test_end_to_end import _reviewed_manifest
from tests.test_publication_sequences import TEAM, opened
from wayfinder import reader_version
from wayfinder.indexer import _identity
from wayfinder.domain import GroundTruthCorrection, MapGame, Round, Segment, Series, Source, SourceEvidence, SourcePublication, StateInterval

SERIES = "vct-emea-2025-stage2-fnatic-giantx"
ROUND_MS = 9_000
# When something is seen in each reviewed round.
SEEN_AT = {1: 2_500, 2: 6_500}


class Desk:
    def __init__(self, history):
        self.history, self.root = history, history.root
        history.companions.clear()
        history.read_kills = lambda _name, _release: []
        self.window = history.window
        self.matches = {}

    store = property(lambda self: self.history.store)
    service = property(lambda self: self.history.service)
    artifacts = property(lambda self: self.history.artifacts)

    def recording(self, name, match="one", official_map="Ascent", winners=("Fnatic", "Fnatic"), sides=("attack", "attack"), team=TEAM):
        """A file with two reviewed rounds of this match. Two recordings of one match show the same official map."""

        (self.root / name).write_bytes(f"recording {name}".encode())
        manifest = json.loads(json.dumps(_reviewed_manifest(self.history.sha(name))).replace(SERIES, f"{SERIES}-{match}")
                              .replace("Ascent", official_map))
        manifest["veto"]["map_pool"] = ["Ascent", "Bind", "Haven"]
        for row in manifest["round_signals"]:
            number = row.get("round_number")
            if number in (1, 2):
                if row.get("winner"):
                    row["winner"] = winners[number - 1]
                if row.get("side"):
                    row["side"] = sides[number - 1]
        written = json.dumps(manifest)
        if team != TEAM:
            manifest["metadata"]["aliases"][_identity(team)] = ["fnatic"]
            written = json.dumps(manifest)
            # A team of which the app has no recorded data: its typed name is the key.
            key = team.casefold()
            written = written.replace('"Fnatic"', json.dumps(team)).replace('"FNC"', json.dumps(team)).replace('"fnatic"', json.dumps(key))
        Path(f"{self.root / name}.wayfinder.json").write_text(written)
        self.history.companions[name] = "reviewed"
        self.matches[name] = match
        return name

    def app_read(self, name, *maps, window=None, clips=1, clip_bytes=64):
        """Publish what the app read itself of a recording: maps are (match or None, ordinal, official map, winners).

        Without a match, the map is one whose match nobody knows. winners are "us", "them" or None, round by round."""

        window = window or self.window
        (self.root / name).write_bytes(f"recording {name}".encode())
        self.history.companions[name] = "missing"
        source, _new = self.store.get_or_create_source(kind="local_file", locator=str(self.root / name), content_sha256=self.history.sha(name),
                                                       duration_ms=sum(len(row[3]) for row in maps) * ROUND_MS)
        manifest = self.store.register_artifact(self.artifacts.put_bytes(b'{"review_status": "unavailable"}', "application/json"))
        analysis = {"review_status": "unavailable", "reader_version": reader_version.READER_VERSION, "manifest_artifact_id": manifest.id,
                    "companion_revision_artifact_id": manifest.id, "official_maps": [row[2] for row in maps], "official_record": [],
                    "rounds": [], "observations": [], "machine_read_rounds": [], "notices": {}, "unknowns": [], "veto": None, "baselines": {}}
        ids, start_ms = [], 0
        for match, ordinal, official_map, winners in maps:
            key = f"no-match:{name}:{ordinal}" if match is None else f"{SERIES}-{match}"
            with self.store.session() as session:
                game = next((game for game in session.scalars(select(MapGame).join(Series).join(Segment).where(
                    Segment.source_id == source.id, Series.external_id == key, MapGame.ordinal == ordinal))
                    if game.metadata_json["meta_window_id"] == window), None)
                if game is None:
                    game = MapGame(ordinal=ordinal, official_map=official_map, completed=True, series=Series(
                        external_id=key, target_team=TEAM, opponent="giantx", segment=Segment(
                            source=session.get(Source, source.id), start_ms=start_ms, end_ms=start_ms + max(1, len(winners)) * ROUND_MS)),
                        metadata_json={"meta_window_id": window, "signal_manifest_artifact_id": manifest.id, "identity_evidence": []})
                    session.add(game)
                    session.flush()
                ids.append(game.id)
            analysis["baselines"][str(ids[-1])] = {}
            for number, winner in enumerate(winners, 1):
                kills = [self._clip(source, start_ms + 3_000 + 100 * kill, clip_bytes) for kill in range(clips)]
                analysis["machine_read_rounds"].append(_app_round(ids[-1], official_map, number, winner, start_ms, kills, window))
                start_ms += ROUND_MS
        result = self.store.register_artifact(self.artifacts.replace_damaged(json.dumps(
            {"source_id": source.id, "content_sha256": source.content_sha256, "meta_window_id": window, "analysis": analysis},
            sort_keys=True).encode(), "application/json"))
        self.store.set_source_publication(source.id, TEAM, window, "complete", result.id, str(self.artifacts.root))
        return ids

    def _clip(self, source, timestamp_ms, size):
        content = f"{source.id}:{timestamp_ms}:".encode()
        clip = self.artifacts.put_bytes(content * max(1, size // len(content)), "video/mp4")
        saved = self.store.register_artifact(clip)
        with self.store.session() as session:
            if not session.scalar(select(SourceEvidence.id).where(SourceEvidence.artifact_id == saved.id)):
                session.add(SourceEvidence(source_id=source.id, artifact_id=saved.id, source_sha256=source.content_sha256,
                                           start_ms=timestamp_ms - 1_000, end_ms=timestamp_ms + 1_000))
        return timestamp_ms, clip.sha256

    def run(self, *names, team=TEAM):
        batch = self.service.submit_batch(sources=[str(self.root / name) for name in names], target_team=team, meta_window_id=self.window)
        self.service.run_batch(batch["id"])
        return self.service.batch(batch["id"])

    def report(self, service=None):
        return (service or self.service).dossier(target_team=TEAM, meta_window_id=self.window)

    def source_id(self, name):
        with self.store.session() as session:
            return session.scalar(select(Source.id).where(Source.content_sha256 == self.history.sha(name)))

    def game(self, name):
        return next(game for game, recording in self.history.maps().items() if recording == name)

    def leave_out(self, name, left=True, service=None):
        (service or self.service).leave_out(target_team=TEAM, meta_window_id=self.window, source_id=self.source_id(name), left_out=left)

    def correct(self, name, number=1, **replacement):
        game = self.game(name)
        with self.store.session() as session:
            target = session.scalar(select(Round.id).where(Round.map_game_id == game, Round.number == number))
            kind = "side" if "side" in replacement else "winner"
            earlier = session.scalar(select(func.max(GroundTruthCorrection.id)).where(
                GroundTruthCorrection.target_type == "rounds", GroundTruthCorrection.target_id == target,
                GroundTruthCorrection.correction_kind == kind))
        return self.service.apply_correction(correction_kind=kind, map_game_id=game, target_id=target, replacement=replacement,
                                             reason="seen on the recording", author="analyst", supersedes_id=earlier)

    def say(self, name, kind, number=None, game=None, **replacement):
        """What a person says on the Review page about a map, or about one of its rounds. A second time replaces the first."""

        game = game or self.game(name)
        with self.store.session() as session:
            target, target_type = game, "map_games"
            if number is not None:
                target, target_type = session.scalar(select(Round.id).where(Round.map_game_id == game, Round.number == number)), "rounds"
            if kind == "live_replay":
                target_type, target = "state_intervals", session.scalar(select(StateInterval.id).where(
                    StateInterval.round_id == target, StateInterval.start_ms <= SEEN_AT[number], StateInterval.end_ms > SEEN_AT[number]))
            earlier = session.scalar(select(func.max(GroundTruthCorrection.id)).where(
                GroundTruthCorrection.target_type == target_type, GroundTruthCorrection.target_id == target,
                GroundTruthCorrection.correction_kind == kind))
        return self.service.apply_correction(correction_kind=kind, map_game_id=game, target_id=target, replacement=replacement,
                                             reason="seen on the recording", author="analyst", supersedes_id=earlier)

    def say_about(self, which, field, value):
        """Correct the name or the opponent of a map, given by its recording or its Map Game."""

        name = which if isinstance(which, str) else self.history.maps()[which]
        kind, field = ("map_revision", "official_map") if field == "name" else ("identity", "opponent")
        return self.say(name, kind, game=None if isinstance(which, str) else which, **{field: value})

    def stored_corrections(self):
        with self.store.session() as session:
            return session.scalar(select(func.count()).select_from(GroundTruthCorrection))

    def say_seen(self, name, number, value):
        """Correct what happens in a round. It takes the same way as its kills."""

        return self.say(name, "round_observations", number, observations=[{
            "id": f"seen {value}", "timestamp_ms": SEEN_AT[number], "kind": "pressure", "value": value, "team_role": "target_team",
            "evidence_ids": self.clips(name, number), "attributes": {"source_sha256": self.history.sha(name)}}])

    def clips(self, name, number):
        analysis = json.loads(self.result_file(name).read_bytes())["analysis"]
        return next(row["evidence_ids"] for row in analysis["observations"] if row["round_number"] == number)

    def clip_file(self, name, number=1):
        return self.service.evidence_artifact(self.clips(name, number)[0])[0]

    def result_file(self, name):
        with self.store.session() as session:
            saved = session.scalar(select(SourcePublication.result_artifact_id).where(SourcePublication.source_id == self.source_id(name)))
        return self.artifacts.root / self.store.artifact(saved).relative_path

    def rounds(self, report=None):
        """What the reviewed part counts: (Map Game, round number) with its side and its outcome."""

        return {(int(row["map_game_id"]), row["round_number"]): (row["side"], (row["outcome"] or {}).get("value"))
                for row in (report or self.report())["round_explorer"]["rounds"]}

    def listed(self, report=None):
        return {row["name"]: row for row in (report or self.report())["recordings"]}


def _app_round(game_id, official_map, number, winner, start_ms, kills, window):
    team = {"us": "fnatic", "them": "giantx", None: None}[winner]
    return {
        "id": f"round-{number}", "number": number, "start_ms": start_ms, "end_ms": start_ms + ROUND_MS, "live_start_ms": start_ms + 1_000,
        "live_play_ms": start_ms + 1_000, "resolution_ms": start_ms + 8_000, "score_before": None, "score_after": None,
        "side": "attack" if number <= 12 else "defense", "winner": team, "critical_ambiguities": [], "machine_read": True,
        "clip": kills[0][1] if kills else None,
        "context": {"composition": [], "evidence_ids": [], "map_game_id": str(game_id), "meta_window_id": window, "players": [],
                    "observed_at_ms": start_ms + 8_000, "official_map": official_map, "opponent": "giantx", "roster_revision": "unknown",
                    "round_number": number, "side": "attack" if number <= 12 else "defense", "target_team": TEAM,
                    "won": None if team is None else winner == "us"},
        "observations": [{
            "id": hashlib.sha256(f"{game_id}:{moment}".encode()).hexdigest(), "map_game_id": str(game_id), "round_number": number,
            "timestamp_ms": moment, "kind": "combat", "value": "Ours->Theirs", "player": "Ours", "team_role": "target_team",
            "evidence_ids": [clip], "attributes": {"vision_kind": "kill", "vision_value": {
                "killer": f"Ours {place % 5}", "victim": f"Theirs {place % 5}", "killer_role": "target_team", "victim_role": "opponent"}}}
            for place, (moment, clip) in enumerate(kills)]}


@contextmanager
def desk():
    with opened(random.Random(0), lambda _text: None) as history:
        yield Desk(history)
