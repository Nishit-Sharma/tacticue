"""What a recording shows beside its scoreboard and killfeed: the ten player cards, and the Spike.

`ScreenReaders.read` runs once for each recording, after its rounds and kills, and saves what each reader in READERS read.
Nothing saved names a team, a match or a side of the map: a reading says only what was on the left, on the right, and when.
`ScreenFacts` makes the facts of a report from it, each time with the rounds as people corrected them and the match as it
is known now. A reader that cannot work costs only its own facts, and the report says so in one text for each recording.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import threading
import time
from collections import Counter
from dataclasses import asdict, replace
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from sqlalchemy import delete, select

from backend import unfinished
from wayfinder.artifacts import ArtifactReference, ArtifactStore, file_sha256
from wayfinder.domain import StageRun
from wayfinder.extraction import ability_use, player_cards, spike
from wayfinder.extraction.contract import ContractError, Frame
from wayfinder.extraction.decode import DecodePlan, _picture_times, visit_selective
from wayfinder.extraction.hud import HUDSignal
from wayfinder.extraction.killfeed import (
    MAX_WRONG_LETTERS, RosterPlayer, TeamRole, _identity, _wrong_letters, prove_text_recognition,
)
from wayfinder.extraction.layouts import frame_pixel_array
from wayfinder.game_state import reconstruct_game_state
from wayfinder.jobs import JobRunner
from wayfinder.notices import NoticeKind, line_of
from wayfinder.official_match import shown_maps
from wayfinder.positions import MANIFEST, PositionsUnavailable
from wayfinder.round_facts import OPPONENT, TARGET, RoundFact
from wayfinder.rounds import ConfidenceState, OfficialRound, RoundIntervalKind, RoundSide
from wayfinder.scoreboard_rounds import read_timeline

logger = logging.getLogger(__name__)

# Abilities show at once when a round goes live, and some are used before the next whole second.
_AFTER_START_MS = 500
_TEXT_FAILED = "text_failed"
# The rounds and kills wait for Riot's icons no longer than this. What came until then is kept for the next run.
_ICONS_WITHIN_S = 60
_this_run = threading.local()  # A run reads all of its recordings in one thread.


# Reading ---------------------------------------------------------------------------------------


class _Cards:
    """The player cards, once a second in live play."""

    name, stage_key, about = "player_cards", "card_readings", "the player cards"
    version, step_ms = player_cards.VERSION, player_cards.STEP_MS

    @staticmethod
    def stretches(scoreboard: Any) -> list[tuple[int, int]]:
        live = live_play(scoreboard.readings, dict(scoreboard.layout.side_colors))
        early = [(start + _AFTER_START_MS, start + _AFTER_START_MS + 1) for start, end in live if start + _AFTER_START_MS < end]
        return sorted([*live, *early])

    def __init__(self, scoreboard: Any, stretches: Sequence[tuple[int, int]], pictures: Path) -> None:
        self._asked = player_cards._asked(stretches)
        known = scoreboard.layout.layout_id in player_cards.STYLES
        self._times = self._left = [time_ms for stretch in self._asked for time_ms in stretch] if known else []
        if self._left:
            prove_text_recognition()
        self._track = player_cards.CardTrack(scoreboard.layout.layout_id, _icons(pictures) if known else None)

    def look(self) -> Sequence[int]:
        times, self._left = self._left, []
        return times

    def read(self, picture: Frame) -> None:
        # Where pictures are missing, the nearest one can be far away, even outside live play.
        if player_cards._nearest(self._times, picture.timestamp_ms, self.step_ms) is None:
            return
        pixels = frame_pixel_array(picture)
        # The Mac's own decoder gives red first, OpenCV blue first.
        self._track.read(pixels[..., ::-1] if picture.pixel_format == "rgb24" else pixels, picture.timestamp_ms)

    def saved(self) -> dict[str, Any]:
        return self._track.saved(asked=self._asked)


class _Spike:
    """The Spike, where the scoreboard shows no clock, and then closer around each plant and end."""

    name, stage_key, about = "spike", "spike_readings", "the Spike"
    version, step_ms = spike.VERSION, spike.CLOSER_MS

    @staticmethod
    def stretches(_scoreboard: Any) -> list[tuple[int, int]]:
        return []  # What it looks at follows from the scoreboard readings, and their key is in its own.

    def __init__(self, scoreboard: Any, _stretches: Sequence[tuple[int, int]], _pictures: Path) -> None:
        self._board, self._layout_id = scoreboard.readings, scoreboard.layout.layout_id
        self._known = self._layout_id in spike._BOARDS
        self._found: dict[int, spike.SpikeReading] = {}
        self._looks = 0
        if self._known:
            prove_text_recognition()
            self._reader = spike.SpikeReader(self._layout_id)

    def look(self) -> Sequence[int]:
        self._looks += 1
        if not self._known or self._looks > 2:
            return ()
        if self._looks == 1:
            return spike.times_to_read(self._board)
        closer = spike.closer_times(spike.join_readings(self._board, self._found.values()).readings)
        return [time_ms for time_ms in closer if not spike._board_away(self._board, time_ms)]

    def read(self, picture: Frame) -> None:
        self._found[picture.timestamp_ms] = self._reader.read(picture, picture.timestamp_ms)

    def saved(self) -> dict[str, Any]:
        if not self._known:
            return spike.read_spikes("", source_sha256="", layout_id=self._layout_id, scoreboard=self._board).to_dict()
        return spike.join_readings(self._board, self._found.values()).to_dict()


# A new reader is one more entry here.
READERS: tuple[Any, ...] = (_Cards, _Spike)
STAGE_KEYS = frozenset(reader.stage_key for reader in READERS)


class _TextFailed(RuntimeError):
    """Readings with pictures whose text could not be read. This run uses them, and the next one reads again."""

    def __init__(self, pictures: int, reference: ArtifactReference) -> None:
        super().__init__(f"text recognition failed in {pictures} stretches")
        self.reference = reference


class _NobodyLeft(Exception):
    """Every reader of this pass has failed, so no other picture is needed."""


class ScreenReaders:
    def __init__(self, pictures: Path | str, readers: Sequence[Any] = READERS) -> None:
        """pictures is the folder for Riot's icons. They are downloaded the first time that a reader needs them."""

        self.pictures, self.readers = Path(pictures), tuple(readers)

    def read(self, runner: JobRunner, artifacts: ArtifactStore, source_path: Path, *, source_id: int, source_sha256: str,
             job_key: str, scoreboard: Any) -> dict[str, Any]:
        """Read what was not read yet, and say what an analysis saves about it. Raises nothing for a reader that failed."""

        saved: dict[str, Any] = {"readers": [reader.name for reader in self.readers], "files": {}, "text": None}
        if not scoreboard.seen:
            return saved
        failed: dict[str, Exception] = {}
        asked: dict[str, tuple[str, list[tuple[int, int]]]] = {}
        missing: list[Any] = []
        for reader in self.readers:
            try:
                stretches = reader.stretches(scoreboard)
                asked[reader.name] = _digest([reader.name, reader.version, source_sha256, scoreboard.layout.layout_id,
                                              reader.step_ms, stretches, scoreboard.key]), stretches
                if not _finished(runner, artifacts, reader.stage_key, f"{reader.stage_key}:{asked[reader.name][0]}"):
                    missing.append(reader)
            except Exception as error:
                failed[reader.name] = error
        results: dict[str, dict[str, Any] | Exception] = {}

        def result(reader: Any) -> ArtifactReference:
            if not results:  # The first of the missing readers reads for all of them.
                results.update(_read_together(missing, asked, source_path, source_sha256, scoreboard, self.pictures))
            found = results[reader.name]
            if isinstance(found, Exception):
                raise found
            save = lambda: artifacts.put_bytes(json.dumps(found, sort_keys=True).encode(), f"application/vnd.wayfinder.{reader.stage_key}+json")
            reference = save()
            if file_sha256(path := artifacts.resolve(reference)) != reference.sha256:
                path.unlink(missing_ok=True)  # The store leaves a file that is there as it is, also a damaged one.
                save()
            if unread := sum(row["why"] == _TEXT_FAILED for row in found["not_read"]):
                runner.store.register_artifact(reference)
                raise _TextFailed(unread, reference)
            return reference

        for reader in self.readers:
            if reader.name in failed:
                continue
            key = asked[reader.name][0]
            try:
                reference = runner.run_stage(
                    job_key=job_key, stage_key=reader.stage_key, idempotency_key=f"{reader.stage_key}:{key}",
                    input_json={"source_id": source_id, "source_sha256": source_sha256, "version": reader.version},
                    operation=lambda reader=reader: result(reader)).artifact
            except _TextFailed as error:
                failed[reader.name], reference = error, error.reference
            except Exception as error:
                failed[reader.name] = error
                continue
            saved["files"][reader.name] = {"sha256": reference.sha256, "relative_path": reference.relative_path,
                                           "version": reader.version}
        for name, error in failed.items():
            logger.warning("the reader %s did not finish source %s: %r", name, source_id, error)
        unknown = [reader for reader in self.readers if reader.name in saved["files"] and not _places_known(reader, scoreboard)]
        saved["text"] = _what_is_missing(self.readers, failed, unknown)
        return saved


def live_play(readings: Sequence[HUDSignal], side_colors: Mapping[str, str]) -> list[tuple[int, int]]:
    """When rounds were played, by the scoreboard alone.

    No match, no team name that a person typed and no correction is in it, so none of them makes anything be read again.
    """

    found = []
    shown = shown_maps(readings) if readings else ()
    for row in shown:
        since, until = (row.start_ms, row.end_ms) if len(shown) > 1 else (0, readings[-1].timestamp_ms + 1)
        timeline = read_timeline(
            readings, start_ms=since, end_ms=until, side_colors=side_colors, resolve_team=lambda name: name,
            match_teams=set(row.tags), target=row.tags[0] or "")
        for played in reconstruct_game_state(timeline.intervals, timeline.signals, gaps=timeline.gaps).rounds:
            start = played.live_start_ms if played.live_start_ms is not None else played.live_play_ms
            end = played.resolution_ms
            if start is not None and end is None:
                # Where the end is not shown, play went on for as long as the old score was.
                end = max((one.timestamp_ms for one in readings if start < one.timestamp_ms < played.end_ms
                           and one.score and sum(one.score) == played.number - 1), default=None)
            if None not in (start, end) and start < end:
                found.append((start, end))
    return sorted(found)


def _read_together(readers: Sequence[Any], asked: Mapping[str, tuple[str, list[tuple[int, int]]]], source_path: Path,
                   source_sha256: str, scoreboard: Any, pictures: Path) -> dict[str, dict[str, Any] | Exception]:
    """What each reader read, or why it could not. A picture that several of them want is decoded once.

    Each one gets the pictures that it would get on its own: the nearest one to every moment that it asked for."""

    results: dict[str, dict[str, Any] | Exception] = {}
    tracks: dict[str, Any] = {}

    def attempt(name: str, action: Any) -> Any:
        try:
            return action()
        except Exception as error:
            results[name] = error
            tracks.pop(name, None)
            return None

    for reader in readers:
        track = attempt(reader.name, lambda: reader(scoreboard, asked[reader.name][1], pictures))
        if track is not None:
            tracks[reader.name] = track
    looks: dict[str, Sequence[int]] = {}
    try:
        while tracks:
            looks = {name: times for name, track in list(tracks.items()) if (times := attempt(name, track.look))}
            if not looks:
                break
            shown = _picture_times(source_path)
            wanted = {name: set(shown.nearest(DecodePlan.requested(times))) for name, times in looks.items()}

            def visit(picture: Frame) -> None:
                for name, places in wanted.items():
                    if name in tracks and picture.frame_index in places:
                        attempt(name, lambda: tracks[name].read(picture))
                if tracks.keys().isdisjoint(wanted):
                    raise _NobodyLeft

            try:
                visit_selective(source_path, DecodePlan.requested([at for times in looks.values() for at in times]), visit,
                                source_id=source_sha256)
            except _NobodyLeft:
                pass
    except Exception as error:  # The recording itself could not be read.
        for name in tracks.keys() & looks.keys():  # A reader that wanted no more pictures has all of its own.
            results[name] = error
            del tracks[name]
    for name, track in list(tracks.items()):
        if (found := attempt(name, track.saved)) is not None:
            results[name] = found
    return results


def _finished(runner: JobRunner, artifacts: ArtifactStore, stage_key: str, key: str) -> bool:
    """Whether these readings are saved. Without their file, or with a changed one, they have to be read again."""

    with runner.store.session() as session:
        run = session.scalar(select(StageRun).where(
            StageRun.stage_key == stage_key, StageRun.idempotency_key == key, StageRun.status == "completed"))
    if run is None:
        return False
    artifact = runner.store.artifact(run.output_artifact_id)
    try:
        if artifact and file_sha256(artifacts.root / artifact.relative_path) == artifact.sha256:
            return True
    except OSError:
        pass
    with runner.store.session() as session:
        session.execute(delete(StageRun).where(StageRun.id == run.id))
    return False


def new_run() -> None:
    """Try to download the icons once more. Without this, one failure counts for every later recording."""

    _this_run.no_icons = None


def _icons(folder: Path) -> player_cards.Icons:
    """Riot's ability icons, each checked against its pinned hash. The other pictures of the catalog are not fetched."""

    try:
        return player_cards.Icons.fetched(folder)
    except PositionsUnavailable:
        from tools.positions import fetch

        if error := getattr(_this_run, "no_icons", None):
            raise error
        try:
            pins = json.loads(MANIFEST.read_text())
            fetch(folder, pins["catalog_version"], {"agents": [], "maps": [], "abilities": pins["abilities"]},
                  tries=1, until=time.monotonic() + _ICONS_WITHIN_S)
            return player_cards.Icons.fetched(folder)
        except Exception as error:
            _this_run.no_icons = error
            raise


def _places_known(reader: Any, scoreboard: Any) -> bool:
    places = {_Cards: player_cards.STYLES, _Spike: spike._BOARDS}.get(reader)
    return places is None or scoreboard.layout.layout_id in places


def _what_is_missing(readers: Sequence[Any], failed: Mapping[str, Exception], unknown: Sequence[Any]) -> str | None:
    """One text about everything of this recording that could not be read, or nothing."""

    reasons: dict[tuple[str, str], list[str]] = {}
    for reader in readers:
        error = failed.get(reader.name)
        if isinstance(error, _TextFailed):
            because = "were only partly read, because text recognition failed on some pictures", "Run the recording again to read the rest."
        elif isinstance(error, PositionsUnavailable):
            because = ("were not read, because Riot's ability icons could not be downloaded",
                       "Check the internet connection and run the recording again.")
        elif error is not None:
            because = f"were not read, because {unfinished.reason_of(error)}", "Run the recording again."
        elif reader in unknown:
            because = "cannot be read here, because the app does not know this recording's screen layout", ""
        else:
            continue
        reasons.setdefault(because, []).append(reader.about)
    texts = [_sentence(abouts, what, advice) for (what, advice), abouts in reasons.items()]
    return " ".join(texts) or None


def _sentence(abouts: Sequence[str], what: str, advice: str) -> str:
    if abouts == [_Spike.about]:
        what = re.sub("^were ", "was ", what)
    text = f"{unfinished._listed(abouts)} {what}."
    return f"{text[0].upper()}{text[1:]} {advice}".rstrip()


def _digest(parts: Sequence[Any]) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


# Facts -----------------------------------------------------------------------------------------

# How many sites a map has. One that is not here only gets its sites when A, B and C are all read.
SITES = {"abyss": 2, "ascent": 2, "bind": 2, "breeze": 2, "corrode": 2, "fracture": 2, "haven": 3, "icebox": 2, "lotus": 3,
         "pearl": 2, "split": 2, "summit": 2, "sunset": 2}
_ENDINGS = {spike.ELIMINATION: "an elimination", spike.DEFUSE: "a defuse", spike.DETONATION: "an explosion",
            spike.TIME: "the time running out"}
_UNKNOWN = spike.Fact(why=spike.UNCLEAR)
_TEAMS = {TeamRole.TARGET: TARGET, TeamRole.OPPONENT: OPPONENT}
# When a name is not certain without a list, by about 100 to 170 readings of each of 40 players.
# A 0 was read as an O in 313 of 314 readings on three maps, with no other spelling beside it.
_ALWAYS_IN_DOUBT = re.compile("[0O]")
# These were never mistaken for each other in the commonest spelling, but in a name such as BerLIN nothing would show it.
_IN_DOUBT_WHEN_MIXED = re.compile("[1lI]")
# Other errors split the readings: jkuro was read 64 times as jkura and 31 times right. No right name had less than 0.94.
_SAME_SPELLING = 0.9
# With fewer readings chance hides that split: of 10 readings of jkuro, 9 or 10 are jkura in one recording of ten.
_ENOUGH_READINGS = 30
# What a clip of a plant shows: the four seconds that planting takes, and that the Spike lies there.
_BEFORE_PLANT_MS, _AFTER_PLANT_MS = 5_000, 3_000
_SHORTEST_CLIP_MS = 1_000
# Letters and digits read for each other, in small letters. Teammates whose names differ only by them can be mixed up.
_SAME_LOOK = str.maketrans("0a1it8", "oolllb")
# Riot's English names in the pinned catalog 13.11, in the order of the card, the ultimate last.
ABILITIES = {agent: dict(zip((*player_cards.SLOTS, player_cards.ULTIMATE), names, strict=True)) for agent, names in {
    "astra": ("Gravity Well", "Nova Pulse", "Nebula", "Cosmic Divide"),
    "breach": ("Aftershock", "Flashpoint", "Fault Line", "Rolling Thunder"),
    "brimstone": ("Stim Beacon", "Incendiary", "Sky Smoke", "Orbital Strike"),
    "chamber": ("Trademark", "Headhunter", "Rendezvous", "Tour De Force"),
    "clove": ("Pick-me-up", "Meddle", "Ruse", "Not Dead Yet"),
    "cypher": ("Trapwire", "Cyber Cage", "Spycam", "Neural Theft"),
    "deadlock": ("Barrier Mesh", "Sonic Sensor", "GravNet", "Annihilation"),
    "fade": ("Prowler", "Seize", "Haunt", "Nightfall"),
    "gekko": ("Mosh Pit", "Wingman", "Dizzy", "Thrash"),
    "harbor": ("Storm Surge", "High Tide", "Cove", "Reckoning"),
    "hush": ("Flow", "Flashbulb", "Displacement", "Suspension"),
    "iso": ("Contingency", "Undercut", "Double Tap", "Kill Contract"),
    "jett": ("Cloudburst", "Updraft", "Tailwind", "Blade Storm"),
    "kayo": ("FRAG/ment", "FLASH/drive", "ZERO/point", "NULL/cmd"),
    "killjoy": ("Nanoswarm", "ALARMBOT", "TURRET", "Lockdown"),
    "miks": ("M-pulse", "Harmonize", "Waveform", "Bassquake"),
    "neon": ("Fast Lane", "Relay Bolt", "High Gear", "Overdrive"),
    "omen": ("Shrouded Step", "Paranoia", "Dark Cover", "From the Shadows"),
    "phoenix": ("Blaze", "Hot Hands", "Curveball", "Run it Back"),
    "raze": ("Boom Bot", "Blast Pack", "Paint Shells", "Showstopper"),
    "reyna": ("Leer", "Devour", "Dismiss", "Empress"),
    "sage": ("Barrier Orb", "Slow Orb", "Healing Orb", "Resurrection"),
    "skye": ("Regrowth", "Trailblazer", "Guiding Light", "Seekers"),
    "sova": ("Owl Drone", "Shock Bolt", "Recon Bolt", "Hunter's Fury"),
    "tejo": ("Stealth Drone", "Special Delivery", "Guided Salvo", "Armageddon"),
    "veto": ("Crosscut", "Chokehold", "Interceptor", "Evolution"),
    "viper": ("Snake Bite", "Poison Cloud", "Toxic Screen", "Viper's Pit"),
    "vyse": ("Razorvine", "Shear", "Arc Rose", "Steel Garden"),
    "waylay": ("Saturate", "Lightspeed", "Refract", "Convergent Paths"),
    "yoru": ("FAKEOUT", "BLINDSIDE", "GATECRASH", "DIMENSIONAL DRIFT"),
}.items()}
# The ring of every other agent's ultimate can empty some time after the use, so it only says that the ultimate was gone by then.
_ULTIMATE_TIME_PROVEN = frozenset({"clove", "kayo", "phoenix"})


class ScreenFacts:
    """The facts for one report, and what is missing for them."""

    def __init__(self, artifacts: ArtifactStore) -> None:
        self._artifacts = artifacts
        self._maps: list[dict[str, Any]] = []
        self._players: list[dict[str, Any]] = []
        self._texts: dict[str, str] = {}

    def _note(self, recording: str, analysis: Mapping[str, Any]) -> None:
        """Keep one text about what a recording lacks. An analysis from before a reader existed was not read by it."""

        saved = analysis.get("screen_readings") or {}
        new = [reader.about for reader in READERS if reader.name not in saved.get("readers", ())]
        texts = [saved.get("text"), new and _sentence(new, "were not read from this recording yet", "Run the recording again to add them.")]
        for reader in READERS:
            if reader.name in saved.get("files", {}) and self._file(analysis, reader) is None:
                texts.append(_sentence([reader.about], "were read, but the saved file is missing or damaged",
                                       "Run the recording again."))
        if text := " ".join(filter(None, texts)):
            self._texts[recording] = text

    def add(self, recording: str, analysis: Mapping[str, Any], shown: Sequence[dict[str, Any]], rows: Sequence[Mapping[str, Any]],
            facts: Sequence[RoundFact], *, label: str, official_map: str, listed: Sequence[RosterPlayer],
            target_place: int | None) -> None:
        """Take in one map. rows are its rounds as people corrected them, with one fact for each.

        target_place is 0 when the Target Team is on the left of the screen, 1 on the right."""

        self._note(recording, analysis)
        self._maps.append({"analysis": analysis, "shown": shown, "rows": rows, "facts": facts, "label": label,
                           "official_map": official_map, "listed": listed, "target_place": target_place})

    def make(self, facts: Iterable[RoundFact]) -> list[str]:
        """Put the facts beside the shown rounds of every map. Returns what somebody has to check about the players.

        facts has the winner and the side of each round from its best source, also a side that no picture showed."""

        best = {(fact.map_game_id, fact.key): fact for fact in facts}
        return [text for row in self._maps for text in self._make(**{
            **row, "facts": [best.get((fact.map_game_id, fact.key), fact) for fact in row["facts"]]})]

    def _make(self, analysis: Mapping[str, Any], shown: Sequence[dict[str, Any]], rows: Sequence[Mapping[str, Any]],
              facts: Sequence[RoundFact], label: str, official_map: str, listed: Sequence[RosterPlayer],
              target_place: int | None) -> list[str]:
        rounds = tuple(_round(row, fact) for row, fact in zip(rows, facts, strict=True))
        texts: list[str] = []
        as_read: frozenset[str] = frozenset()  # The names that can be misread.
        players: tuple[player_cards.MapPlayer, ...] = ()
        others: tuple[tuple[str, frozenset[str]], ...] = ()
        if cards := self._file(analysis, _Cards):
            players, doubts, others, missing = _players(*cards, rounds[0].start_ms, rounds[-1].end_ms, tuple(listed))
            as_read = frozenset() if listed else frozenset(row.name for row in players if not _certain(row))
            if missing is None:
                texts = [f"{label}: {text}" for text in _questions(doubts, as_read)]
                self._players.append({
                    "map_game_id": shown[0]["map_game_id"] if shown else facts[0].map_game_id, "map_label": label,
                    "players": [{**_player(row, listed, target_place), **_mark(row.name, as_read)} for row in players]})
            elif missing:
                texts = [f"{label}: {missing}"]
            if missing is None:
                try:
                    _add_abilities(shown, _ability_facts(*cards, rounds, players), {
                        row.name: _player(row, listed, target_place)["team"] for row in players}, target_place, as_read)
                except Exception:
                    logger.exception("no abilities for %s", label)
                    texts.append(f"{label}: the app could not work out who used which ability.")
        if file := self._file(analysis, _Spike):
            known = tuple(listed) or _sure_players(players, target_place)
            found = {row.number: row for row in _spike_facts(
                *file, rounds, known, SITES.get(official_map.casefold()), others, as_read)}
            by_number = {row["number"]: row for row in rows}
            for row in shown:
                if (fact := found.get(row["round_number"])) is not None:
                    _add_spike(row, fact, as_read)
                    row["spike"]["stretch"] = stretch(analysis, by_number[row["round_number"]], fact.plant_ms.value,
                                                      before_ms=_BEFORE_PLANT_MS, after_ms=_AFTER_PLANT_MS)
        return texts

    def part(self) -> dict[str, Any]:
        return {**({"players": self._players} if self._players else {}),
                **({"screen_readings": [{"recording": name, "text": text} for name, text in self._texts.items()]}
                   if self._texts else {})}

    def _file(self, analysis: Mapping[str, Any], reader: Any) -> tuple[Path, str] | None:
        row = ((analysis.get("screen_readings") or {}).get("files") or {}).get(reader.name)
        if row is None:
            return None
        file = self._artifacts.root / row["relative_path"], row["sha256"]
        try:
            state = file[0].stat()
            return file if _whole(*file, (state.st_size, state.st_mtime_ns)) else None
        except OSError:
            return None


def stretch(analysis: Mapping[str, Any], round_: Mapping[str, Any], at_ms: int | None, *, before_ms: int, after_ms: int
            ) -> dict[str, int] | None:
    """The part of the recording that shows a moment of live play, for a clip that is cut when somebody opens it.

    It ends where the scoreboard goes away, because a replay or another camera can follow there. A moment that was only
    worked out, while the recording showed something else, has none."""

    source_id = (analysis.get("tactical_coverage_basis") or {}).get("source_id")
    parts = round_.get("state_intervals") or ()
    if at_ms is None or source_id is None or not any(
            part["state"] == RoundIntervalKind.LIVE and part["start_ms"] <= at_ms < part["end_ms"] for part in parts):
        return None
    start_ms = end_ms = at_ms
    for part in sorted(parts, key=lambda part: part["start_ms"]):  # Parts of one view follow each other without a gap.
        if part["start_ms"] <= end_ms < part["end_ms"]:
            end_ms = part["end_ms"]
    for part in sorted(parts, key=lambda part: -part["start_ms"]):
        if part["start_ms"] < start_ms <= part["end_ms"]:
            start_ms = part["start_ms"]
    start_ms, end_ms = max(start_ms, at_ms - before_ms), min(end_ms, at_ms + after_ms)
    return {"source_id": source_id, "start_ms": start_ms, "end_ms": end_ms} if end_ms - start_ms >= _SHORTEST_CLIP_MS else None


@lru_cache(maxsize=256)
def _whole(path: Path, sha256: str, _state: tuple[int, int]) -> bool:
    return file_sha256(path) == sha256


# The facts made from a file are kept, so the file itself, which is far larger, is not.
@lru_cache(maxsize=2)
def _load(path: Path, sha256: str) -> Mapping[str, Any]:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError("the saved readings were changed")
    return json.loads(content)


@lru_cache(maxsize=256)
def _spike_facts(path: Path, sha256: str, rounds: tuple[OfficialRound, ...], players: tuple[RosterPlayer, ...],
                 site_count: int | None, others: tuple[tuple[str, frozenset[str]], ...],
                 as_read: frozenset[str]) -> tuple[spike.SpikeFacts, ...]:
    readings = spike.SpikeReadings.from_dict(_load(path, sha256))
    facts = lambda known: spike.facts(readings, rounds, known, target=TARGET, site_count=site_count)
    if not others:
        return facts(players)
    lines = {row.time_ms: row.banner or "" for row in readings.readings}
    others_of = dict(others)
    checked = lambda known: tuple(
        replace(row, planter=_UNKNOWN) if row.planter.value is not None and not _names_only(
            lines.get(row.planter.picture_ms, ""), str(row.planter.value), others_of[str(row.planter.value)])
        else row for row in facts(known))
    found = checked(tuple(row for row in players if row.player not in as_read))
    if as_read.isdisjoint(row.player for row in players):
        return found
    # A name that can be misread takes no planter away from one that cannot.
    return tuple(row if row.planter.value is not None else more for row, more in zip(found, checked(players), strict=True))


@lru_cache(maxsize=256)
def _ability_facts(path: Path, sha256: str, rounds: tuple[OfficialRound, ...], players: tuple[player_cards.MapPlayer, ...]
                   ) -> Mapping[int, list[dict[str, Any]]]:
    """What the players of one map used in each round, by the side of the screen. Copy it before changing it."""

    saved = _load(path, sha256)
    here = [row for row in saved["readings"] if rounds[0].start_ms <= row["at_ms"] <= rounds[-1].end_ms]
    spans = [_span(row, here) for row in rounds]
    named = {(row.side, row.agent) for row in players if row.sure}
    seen = Counter((card["side"], card["agent"]) for one in here for card in one["cards"] if card["agent"])
    # A card without a player can be a misread one, so a team gets no more of them than it lacks players, the most often seen first.
    unnamed = [player_cards.MapPlayer(None, agent, side, True, count, 0) for side in (player_cards.LEFT, player_cards.RIGHT)
               for (_, agent), count in [row for row in seen.most_common() if row[0][0] == side and row[0] not in named
                                         and row[1] >= player_cards.MIN_PICTURES][:max(0, 5 - sum(key[0] == side for key in named))]]
    known = named | {(row.side, row.agent) for row in unnamed}
    # All maps of the recording count for how many charges an agent can have. The uses come from the time of each round only.
    facts = ability_use.facts(saved, spans, (*players, *unnamed))
    return {row.number: [
        _abilities_of(one, None if row.live_start_ms is not None else span.live_start_ms,
                      None if row.resolution_ms is not None else span.end_ms)
        for one in found["players"] if (one["side"], one["agent"]) in known]
        for row, span, found in zip(rounds, spans, facts, strict=True)}


def _span(row: OfficialRound, readings: Iterable[Mapping[str, Any]]) -> ability_use.RoundSpan:
    """The live play of a round, or as much of it as was shown."""

    start = row.live_start_ms if row.live_start_ms is not None else row.live_play_ms
    end = row.resolution_ms
    if start is not None and end is None:
        last = max((one["at_ms"] for one in readings if start <= one["at_ms"] <= row.end_ms), default=None)
        end = None if last is None else last + 1
    return ability_use.RoundSpan(row.number, start, end)


def _abilities_of(found: Mapping[str, Any], shown_from: int | None, shown_until: int | None) -> dict[str, Any]:
    """One player in one round. shown_from and shown_until are set where the start or the end of the round was not shown.

    An ability in none of `uses`, `left` and `not_seen` was not used. `left` has what a player who died still had in the last
    clear picture before it. What they used between that picture and the death, nobody saw, and no row of `not_seen` repeats it.
    A row of `not_seen` without `abilities` is about all four, and one without a time begins or ends with something that has
    no exact time here, such as a death: the cards show it late, and the kills of the round have its time.
    An ultimate without `ready_ms` was never seen ready, so not at a death either. With it, no `ready_at_start` means that
    nobody knows. A use of it without `time_proven` says only that it was gone by `at_ms`."""

    agent, slots, ultimate = found["agent"], found["abilities"], found["ultimate"]
    names = ABILITIES[agent]
    unseen: dict[tuple[int | None, int | None, str], list[str]] = {}
    everything = [(slot, one["not_seen"]) for slot, one in (*slots.items(), (player_cards.ULTIMATE, ultimate))]
    deaths = {found["died_ms"], *found["deaths_ms"]}
    for slot, rows in everything:
        for row in rows:
            since, until = (None if at in deaths else at for at in (row["since_ms"], row["until_ms"]))
            unseen.setdefault((since, until, row["why"]), []).append(names[slot])
        if shown_from is not None:
            unseen.setdefault((None, shown_from, player_cards.NOT_READ), []).append(names[slot])
        if shown_until is not None:
            unseen.setdefault((shown_until, None, player_cards.NOT_READ), []).append(names[slot])
    uses = [{"ability": names[slot], "since_ms": use["since_ms"], "at_ms": use["at_ms"],
             **({"charges": use["charges"]} if use["charges"] > 1 else {}),
             **({"last_ms": use["last_ms"]} if use["last_ms"] != use["at_ms"] else {}),
             **({"maybe_same_device": True} if use["maybe_same_device"] else {})}
            for slot, one in slots.items() for use in one["uses"]]
    left: dict[int, dict[str, int]] = {}
    for slot, one in slots.items():
        at = one["last_seen_ms"]
        if found["died_ms"] is not None and at is not None and (agent, slot) not in ability_use.FUEL | ability_use.SHARED:
            left.setdefault(at, {})[names[slot]] = one["left"]
            about = unseen.get((at, None, ability_use.BEFORE_DEATH), [])
            if names[slot] in about:
                about.remove(names[slot])
    ready = {}
    if ultimate["ready_ms"] is not None:
        ready = {"ready_ms": ultimate["ready_ms"], "ready_at_start": ultimate["ready_at_start"] if shown_from is None else None,
                 "uses": [{"since_ms": since, "at_ms": at, **({"time_proven": True} if agent in _ULTIMATE_TIME_PROVEN else {})}
                          for since, at in zip(ultimate["used_since_ms"], ultimate["used_ms"], strict=True)],
                 "ready_at_death": ultimate["ready_at_death"]}
        ready = {name: value for name, value in ready.items() if value not in (None, [])}
    not_seen = [{**({"abilities": about} if len(about) < len(names) else {}),
                 **{name: at for name, at in (("since_ms", since), ("until_ms", until)) if at is not None}, "why": why}
                for (since, until, why), about in sorted(unseen.items(), key=lambda row: (row[0][0] or 0, row[0][1] or 0, row[0][2])) if about]
    return {"name": found["player"], "side": found["side"], "agent": agent,
            **({"uses": sorted(uses, key=lambda use: use["at_ms"])} if uses else {}),
            **({"ultimate": {"ability": names[player_cards.ULTIMATE], **ready}} if ready else {}),
            **({"left": [{"at_ms": at, "charges": left[at]} for at in sorted(left)]} if left else {}),
            **({"not_seen": not_seen} if not_seen else {})}


def _add_abilities(shown: Iterable[dict[str, Any]], found: Mapping[int, Sequence[Mapping[str, Any]]], teams: Mapping[str, str | None],
                   target_place: int | None, as_read: frozenset[str]) -> None:
    for row in shown:
        if (entries := found.get(row["round_number"])) is not None:
            row["abilities"] = [
                {"name": one["name"], **_mark(one["name"], as_read),
                 "team": teams[one["name"]] if one["name"] is not None else _TEAMS.get(_role_of(one["side"], target_place)),
                 **{name: copy.deepcopy(value) for name, value in one.items() if name not in ("name", "side")}} for one in entries]


def _names_only(line: str, name: str, others: Iterable[str]) -> bool:
    """Whether a line such as `TIG Zed PLANTING` names this player, spelled as on the card, and can name nobody else.

    The first word is the team, and sometimes it is not read. others is every text that was read as a name on another
    player's card. One that differs from this name only by letters that are easily misread can be the name in the line."""

    said = re.split("[\u4e00-\u9fff]|PLANTING", line, maxsplit=1, flags=re.IGNORECASE)[0]
    found = re.fullmatch(rf"\W*(?:(\w+)\W+)?{re.escape(name)}\W*", said, re.IGNORECASE)
    if not found or any(_look(other) == _look(name) for other in others):
        return False
    first, whole = _identity(found[1] or ""), _identity(said)
    if not first:
        return len(name.split()) == 1  # In BIG Zed, the first word of Big Zed can be the team of Zed.
    return not any(
        _wrong_letters(first, _identity(other)[:len(first)], unlike=MAX_WRONG_LETTERS + 1) <= MAX_WRONG_LETTERS - 1
        and SequenceMatcher(None, whole, _identity(other)).ratio() >= player_cards.MIN_SAME_NAME for other in others)


def _look(name: str) -> str:
    return _identity(name).translate(_SAME_LOOK)


def _on_other_cards(player: player_cards.MapPlayer, readings: Iterable[Mapping[str, Any]]) -> frozenset[str]:
    """What was read as a name on the cards of everybody else.

    One of this player's own spellings counts too when the picture shows the player on another card of the team."""

    own, spelled, found = (player.side, player.agent), dict(player.spellings), set()
    for row in readings:
        here = any((card["side"], card["agent"]) == own for card in row["cards"])
        found.update(card["name"] for card in row["cards"] if card["name"] and (card["side"], card["agent"]) != own
                     and (card["name"] not in spelled or here and card["side"] == player.side))
    return frozenset(found)


@lru_cache(maxsize=256)
def _players(path: Path, sha256: str, since_ms: int, until_ms: int, listed: tuple[RosterPlayer, ...]
             ) -> tuple[tuple[player_cards.MapPlayer, ...], tuple[dict[str, Any], ...],
                        tuple[tuple[str, frozenset[str]], ...], str | None]:
    """The players of one map, the doubts about them, what other cards show as names, and what to say when no card was read.

    With a list, the names on other cards do not matter."""

    saved = _load(path, sha256)
    readings = [row for row in saved["readings"] if since_ms <= row["at_ms"] <= until_ms]
    why = {row["why"] for row in saved["not_read"] if row["since_ms"] <= until_ms and row["until_ms"] >= since_ms}
    if not readings:
        missing = "the app did not find the player cards on screen."
        if player_cards.NOT_SHOWN not in why:
            # An unknown screen layout is said once for the whole recording.
            unknown = any(row["what"] == player_cards.NO_PLACES for row in saved["doubts"])
            missing = "" if unknown else "the app did not read the player cards on this map."
        return (), (), (), missing
    players, doubts = player_cards.decide_players(readings, listed)
    if _TEXT_FAILED in why:  # Then a name can be missing because nobody could read it.
        doubts = tuple(row for row in doubts if row["what"] not in (player_cards.NOT_SEEN, player_cards.FEW_PICTURES))
    named = [row for row in readings if any(card["name"] for card in row["cards"])]
    return players, doubts, () if listed else tuple((row.name, _on_other_cards(row, named)) for row in players), None


def _round(row: Mapping[str, Any], fact: RoundFact) -> OfficialRound:
    return OfficialRound(
        number=row["number"], start_ms=row["start_ms"], end_ms=row["end_ms"], live_start_ms=row["live_start_ms"],
        resolution_ms=row["resolution_ms"], score_before=None, score_after=None, side=fact.side and RoundSide(fact.side),
        winner=None if fact.won is None else TARGET if fact.won else OPPONENT, spike_state=None,
        confidence=ConfidenceState.OBSERVED, evidence=(), conflicts=(), ambiguities=(), intervals=(), machine_read=True,
        live_play_ms=row.get("live_play_ms"))


def _certain(player: player_cards.MapPlayer) -> bool:
    """Whether the name can be trusted without a list, as far as the cards alone can say."""

    name, counts = player.name, Counter()
    for text, count in player.spellings:
        counts[_without_signs(text)] += count
    if counts.total() < _ENOUGH_READINGS:
        return False
    mixed = name[0] == "I" or name not in (name.lower(), name.upper(), name.capitalize()) or re.search(r"\d", name)
    return (name == _without_signs(name) and counts[name] >= _SAME_SPELLING * counts.total()
            and not _ALWAYS_IN_DOUBT.search(name) and not (mixed and _IN_DOUBT_WHEN_MIXED.search(name)))


def _without_signs(text: str) -> str:
    """The name without what was read around it, as in ¡Filu."""

    return re.sub(r"^\W+|\W+$", "", text)


def _mark(name: str | None, as_read: frozenset[str]) -> dict[str, bool]:
    return {"as_read": True} if name in as_read else {}


def _sure_players(players: Iterable[player_cards.MapPlayer], target_place: int | None) -> tuple[RosterPlayer, ...]:
    """The players whose agent and side are sure, with their names as read."""

    if target_place is None:
        return ()
    return tuple(RosterPlayer(row.name, _role_of(row.side, target_place), row.agent) for row in players if row.sure)


def _role_of(side: str | None, target_place: int | None) -> TeamRole:
    if side is None or target_place is None:
        return TeamRole.UNKNOWN
    return TeamRole.TARGET if (side == player_cards.LEFT) == (target_place == 0) else TeamRole.OPPONENT


def _player(row: player_cards.MapPlayer, listed: Sequence[RosterPlayer], target_place: int | None) -> dict[str, Any]:
    entry = next((one for one in listed if one.player == row.name), None)
    role = entry.team_role if entry else _role_of(row.side, target_place)
    agent, source = (row.agent, "screen") if row.sure else (entry.agent, "match") if entry and entry.agent else (None, None)
    return {"name": row.name, "agent": agent, "agent_from": source,
            "team": _TEAMS.get(role)}


def _add_spike(row: dict[str, Any], fact: spike.SpikeFacts, as_read: frozenset[str]) -> None:
    row["spike"] = {name: value for name, value in asdict(fact).items() if name != "number"}
    row["spike"]["planter"].update(_mark(fact.planter.value, as_read))
    if (doubt := fact.disagreement) is None:
        return
    says = _ENDINGS[doubt.past_says]
    pictures = (f"show {'a planted Spike' if doubt.pictures_say else 'no plant'}" if doubt.about == "planted"
                else f"show that it ended by {_ENDINGS[doubt.pictures_say]}")
    text = (f"The pictures of this round {pictures}, but the list of past rounds in the next buy phase says that it ended by "
            f"{says}. Check which is right.")
    kind = NoticeKind.SPIKE_DISAGREES.value
    row["unknowns"].append(text)
    if "notices" in row:
        row["notices"].append({"kind": kind, "line": line_of(kind, text), "text": text})


def _questions(doubts: Iterable[Mapping[str, Any]], as_read: frozenset[str] = frozenset()) -> list[str]:
    """The doubts about the players of one map in words. Two that are one question are one text."""

    left, texts = list(doubts), []
    called = lambda name: f"a player read as {name}" if name in as_read else name

    def take(what: str, **fields: Any) -> Mapping[str, Any] | None:
        found = next((row for row in left if row["what"] == what and all(
            _plain(row.get(name)) == _plain(value) for name, value in fields.items())), None)
        if found is not None:
            left.remove(found)
        return found

    while left:
        row = left.pop(0)
        what, player = row["what"], row.get("player")
        if what == player_cards.OTHER_AGENT:
            listed, seen = _agent(row["listed"]), _agent(row["seen"])
            if other := take(what, listed=row["seen"], seen=row["listed"]):
                texts.append(f"the match data says that {player} plays {listed} and {other['player']} plays {seen}, but on the player "
                             "cards it is the other way round. Check who plays which agent.")
            else:
                texts.append(f"the match data says that {player} plays {listed}, but the player cards show {seen}. "
                             "Check which agent is right.")
        elif what == player_cards.NOT_SEEN:
            if other := take(player_cards.NOT_LISTED, seen=row["listed"]):
                texts.append(f"the match data lists {player} with {_agent(row['listed'])}, but the player cards show the name "
                             f"{other['name']} with that agent. Check who played.")
            else:
                texts.append(f"the player cards never show the name {player}. Check whether {player} played.")
        elif what == player_cards.NOT_LISTED:
            if other := take(player_cards.NOT_SEEN, listed=row["seen"]):
                left.insert(0, other)
                left.append(row)
            else:
                texts.append(f"the player cards show {row['name']} with {_agent(row['seen'])}, who is not in the match data. Check who played.")
        elif what == player_cards.FEW_PICTURES:
            texts.append(f"the player cards show {called(player)} in too few pictures to be sure of the agent.")
        elif what == player_cards.OTHER_SIDE:
            texts.append(f"the player cards show {player} in the other team. Check which team {player} played for.")
        elif "players" in row:
            texts.append(f"the player cards show {_agent(row['seen'])} for both {unfinished._listed([called(name) for name in row['players']])}. Check who plays {_agent(row['seen'])}.")
        else:
            agents = list(dict.fromkeys(_agent(agent) for _side, agent, _count in row["seen"]))
            texts.append(f"the player cards show {called(player)} with {' and '.join(agents)}. Check which agent is right." if len(agents) > 1
                         else f"the player cards show {called(player)} with {agents[0]} in both teams. "
                              f"Check which team {'this player' if player in as_read else player} played for.")
    return texts


def _plain(agent: str | None) -> str:
    return re.sub(r"[^a-z]", "", (agent or "").lower())


def _agent(name: str | None) -> str:
    return {"kayo": "KAY/O", "": "an unknown agent"}.get(_plain(name), (name or "").capitalize())
