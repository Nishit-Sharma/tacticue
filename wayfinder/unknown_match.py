"""Maps whose official match nobody knows: a recording without a GRID key, or a scrim.

Their rounds are saved under the two team names that the scoreboard shows. The series, the event and the map get names
that say that they are not known, in the same tables as a known match. Nothing here guesses a team, a map or an event.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .extraction.hud import HUDSignal
from .extraction.vision import VisionExtractionResult, clock_text, provenance, unavailable
from .indexer import MetadataCatalog, SeriesMetadata, SourceBinding, _identity
from .official_match import MIN_READS, _plain, same_part, shown_maps
from .recorded_context import NO_MATCH_WINDOWS, NOT_KNOWN_WINDOW, SCRIM_WINDOW

# How the key of a series begins that nobody knows.
SERIES = "no-match:"
CHOICE = {"id": SCRIM_WINDOW, "name": NO_MATCH_WINDOWS[SCRIM_WINDOW], "patch_window_id": "", "competition_phase_id": "", "start": None, "end": None,
          "roster_revisions": []}

NOT_KNOWN = "The match is not known. Teams are named as on the scoreboard."
SCRIM = "You chose \"No official match\", so the app did not look for one"
_NO_NAMES = "that needs the names of the players, which the app cannot read yet."
_SCOUTED = "provider_game_id:"
# On a map whose match was found after its rounds were saved, until the analysis with the match is published.
NOT_READ_YET = "not_read_with_match"
READ_NEXT = "the match of this map is known now, but its kills were not read yet. They are read when this recording is analyzed again."


@dataclass(frozen=True)
class UnknownMap:
    key: str
    # Its place among the maps of the recording, from 1.
    place: int
    start_ms: int
    end_ms: int
    # The teams on the left and on the right, as a report names them.
    names: tuple[str, str]
    # The same teams as the rounds name their winner. The scouted one has its key.
    teams: tuple[str, str]
    scouted: int

    def resolve(self, name: str) -> str | None:
        return next((team for shown, team in zip(self.names, self.teams) if _plain(shown) == _plain(name)), None)

    def name_of(self, team: str) -> str:
        return dict(zip(self.teams, self.names)).get(team, team)


@dataclass(frozen=True)
class UnknownMaps:
    maps: tuple[UnknownMap, ...]
    # Where the typed name does not settle the scouted team: the two names, and the one that a person chose.
    questions: tuple[Mapping[str, Any], ...]
    # Why a map is not saved, and where it is in the recording.
    left_out: Mapping[str, str]
    readings: tuple[HUDSignal, ...]

    def added_to(self, catalog: MetadataCatalog) -> MetadataCatalog:
        """The same recorded data, with these maps as parts of the recording."""

        series = tuple(SeriesMetadata(row.key, row.teams, tuple(f"unknown map {place}" for place in range(1, row.place + 1)))
                       for row in self.maps)
        parts = (SourceBinding(row.key, row.place, "scoreboard", row.key, row.names[row.scouted], "recording", None,
                               row.start_ms, row.end_ms, "unreviewed_candidate") for row in self.maps)
        # A team that is not recorded has no key of its own, so its typed name is the key.
        aliases = {_identity(row.teams[row.scouted]): (row.teams[row.scouted],) for row in self.maps}
        return replace(catalog, aliases={**catalog.aliases, **aliases}, series=catalog.series + series,
                       source_segments=tuple(sorted((*catalog.source_segments, *parts), key=lambda row: row.start_ms)))

    def named(self, series_key: str | None) -> UnknownMap | None:
        return next((row for row in self.maps if row.key == series_key), None)


def is_unknown(series_key: str | None) -> bool:
    return (series_key or "").startswith(SERIES)


def without_kills(candidate: Any, *, source_sha256: str, adapters: Mapping[str, Any], layout_path: Path) -> VisionExtractionResult:
    """What the kill reader gives for an unknown map: one sentence that says why there are no kills.

    A kill is read only with the names of the ten players. Once the app reads those names from the picture, they go to
    extract_candidate from here, and this function goes."""

    return unavailable(source_sha256, provenance(source_sha256, adapters, layout_path), candidate.start_ms,
                       "the players of this map are not known", candidate.official_map, _NO_NAMES)


def scouted_name(identity_evidence: Iterable[str]) -> str | None:
    """How the scoreboard names the scouted team, from what is saved with an unknown map."""

    return next((text.removeprefix(_SCOUTED) for text in identity_evidence if text.startswith(_SCOUTED)), None)


def still_unknown(saved: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    """The maps of a recording with some known matches whose own match is not known. One of another event is known."""

    return [row for row in (saved or {}).get("left_out", ()) if "choice" not in row and not row.get("other_event")]


def fits(typed: str, shown: str, catalog: MetadataCatalog) -> bool:
    """Whether a typed team name clearly is the one on the scoreboard: the same name, or two recorded names of one team."""

    team = catalog.resolve_team(typed)
    return _plain(typed) == _plain(shown) or bool(team) and team in catalog.teams_named(shown)


def unknown_maps(readings: Sequence[HUDSignal], catalog: MetadataCatalog, *, source_sha256: str, end_ms: int,
                 target_team: str, answers: Mapping[frozenset[str], str], saved: Mapping[str, Any] | None = None) -> UnknownMaps:
    """The maps of a recording without a known match, each with its two teams.

    saved are the known matches of the other maps. answers are the teams that a person chose, each by the names offered."""

    shown = shown_maps(readings)
    parts = still_unknown(saved)
    key = catalog.resolve_team(target_team) or ""
    target = key if key.casefold() == target_team.casefold() else target_team
    found, undecided, known, left_out = [], [], set(), {}
    questions: dict[frozenset[str], dict[str, Any]] = {}
    for place, row in enumerate(shown, 1):
        since, until = (row.start_ms, min(row.end_ms, end_ms)) if len(shown) > 1 else (0, end_ms)
        where = f"from {clock_text(since)} to {clock_text(until)}"
        seen = set(row.seen_ms)
        rows = [reading for reading in readings if reading.timestamp_ms in seen]
        tags = tuple(_tag(getattr(reading, side) for reading in rows) for side in ("left_team_name", "right_team_name"))
        if saved and not any(same_part(row, part["start_ms"], part["end_ms"]) for part in parts):
            known.update(filter(None, tags))
            continue
        if tags[0] and tags[0] == tags[1] and not any(reading.left_team_name == reading.right_team_name for reading in rows):
            left_out[f"The scoreboard was read {where}, but {tags[0]} is the only team name that could be read there, on both "
                     "sides. The teams may have changed places, so nobody can tell who won, and no rounds were saved from "
                     "that part."] = where
            continue
        fitting = [side for side, tag in enumerate(tags) if tag and fits(target_team, tag, catalog)]
        names = _names(tags, alike=len(fitting) == 2)
        if names != tags:
            readings = [_renamed(reading, names, tags) if since <= reading.timestamp_ms < until else reading for reading in readings]
        answer = None if len(fitting) == 1 else answers.get(frozenset(names))
        if answer:
            questions[frozenset(names)] = {"names": list(names), "chosen": answer}
        scouted = names.index(answer) if answer else fitting[0] if len(fitting) == 1 else None
        if scouted is None:
            undecided.append((where, names, bool(fitting) or None in tags))
            continue
        known.update(names)
        teams = (target, names[1]) if scouted == 0 else (names[0], target)
        found.append(UnknownMap(f"{SERIES}{source_sha256}:{place}", place, since, until, names, teams, scouted))
    for where, names, may_play in undecided:
        # Beside a map of the scouted team, two other names are another match. With one of its two, a name was misread.
        if (found or saved) and not may_play and known.isdisjoint(names):
            left_out[f"The scoreboard was read {where}, but it shows {names[0]} and {names[1]}, not {target_team}, so no "
                     "rounds or kills were saved from that part."] = where
            continue
        questions[frozenset(names)] = {"names": list(names), "chosen": None}
        left_out[f"The scoreboard was read {where}, but the app does not know whether {names[0]} or {names[1]} is the team "
                 "you want to scout. Choose it on the page of this batch, and the rounds are saved."] = where
    return UnknownMaps(tuple(found), tuple(questions.values()), left_out, tuple(readings))


def _tag(read: Iterable[str | None]) -> str | None:
    """The name that most readings agree on. A single letter is the rest of a name that was not read."""

    found = Counter(name.strip() for name in read if name and len(name.strip()) > 1)
    name, count = found.most_common(1)[0] if found else (None, 0)
    return name if count >= MIN_READS and 2 * count > found.total() else None


def _names(tags: Sequence[str | None], *, alike: bool) -> tuple[str, str]:
    """A name for each team. Where both have the same one, or none, or two names of one recorded team, their side is added."""

    names = tuple(tag or "unknown team" for tag in tags)
    return names if not alike and _plain(names[0]) != _plain(names[1]) else (f"{names[0]} on the left", f"{names[1]} on the right")


def _renamed(reading: HUDSignal, names: tuple[str, str], tags: Sequence[str | None]) -> HUDSignal:
    if not reading.overlay_present:
        return reading
    left, right = (name if name != tag else shown for name, tag, shown in zip(
        names, tags, (reading.left_team_name, reading.right_team_name)))
    return replace(reading, left_team_name=left, right_team_name=right)
