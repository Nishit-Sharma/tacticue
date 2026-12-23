"""The part of a report that lists the Rounds the app read itself and nobody has reviewed.

It is made from each recording's published result every time a report is opened, so a report rebuilt after a
correction has it too, and no saved copy of it can go out of date.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Any, Callable, Collection, Iterable, Mapping, NamedTuple, Sequence

from sqlalchemy import select

from wayfinder import reader_version
from backend import unfinished
from backend.round_findings import round_findings
from backend.screen_readings import ScreenFacts
from wayfinder.artifacts import ArtifactStore
from wayfinder.analysis.round_claims import round_claims, rounds_text as _rounds
from wayfinder.corrections import effective_replacement
from wayfinder.domain import Artifact, GroundTruthCorrection, MapGame, Source, SourceEvidence, SourcePublication, StageRun
from wayfinder.extraction.vision import NO_KILLS, NOT_LOOKED_AT, clock_text, roster
from wayfinder.notices import NoticeKind, line_of
from wayfinder.official_match import check_rounds
from wayfinder.recorded_context import RecordedContext
from wayfinder.review import _published_analysis, report_scope_games
from wayfinder.reviewed_manifest import NO_COMPANION
from wayfinder.round_corrections import READING_CORRECTION, changes_for, both_in_doubt, corrected, first_in_doubt, state_of, with_side
from wayfinder.round_facts import (
    HALF, RECORD, RoundFact, kill_key, one_per_round, round_facts, round_key, with_sides_of_halves, with_spikes,
)
from wayfinder.scoreboard_rounds import KILLS_MISSING
from wayfinder.unknown_match import NOT_KNOWN, NOT_READ_YET, READ_NEXT, is_unknown, scouted_name

_ROLES = ("target_team", "opponent")
# What can still be said about a round after a person said that it is right and that no kill is missing.
_AFTER_CONFIRMING = {kind.value for kind in (
    NoticeKind.WINNER_UNKNOWN, NoticeKind.SIDE_UNKNOWN, NoticeKind.SCORE_WITHOUT_TEAMS, NoticeKind.OFFICIAL_WINNER,
    NoticeKind.OFFICIAL_SCORE, NoticeKind.KILL_TIME_LATE)}
Score = Mapping[str, int] | None


class MachineReadReport(NamedTuple):
    part: dict[str, list[Any]]
    # What the report's own list says instead of a notice as it was saved. Nothing, when the part has it.
    said_as: Mapping[str, list[str]]
    # The name of each reviewed map that shares its name with another map, by its Map Game.
    reviewed_labels: Mapping[int, str]


def machine_read_report(
    session: Any,
    context: RecordedContext,
    *,
    target_team: str,
    meta_window_id: str,
    reviewed_game_ids: Iterable[int],
    intact: Callable[[set[str]], set[str]],
    recording_names: Mapping[int, str],
    persons_notes: Callable[[Mapping[str, Any]], Collection[str] | None],
    has_recording: Callable[[Source], bool],
    artifacts: ArtifactStore,
    left_out: Collection[int] = (),
    withheld: Collection[int] = (),
    people: tuple[Mapping[int, Mapping[str, str]], Sequence[RoundFact]] = ({}, ()),
) -> MachineReadReport:
    """Return the part itself, and what the rest of the report has to say differently because of it.

    intact is asked for the clips that still match their recorded hash. recording_names has a name of its own for every
    recording. has_recording tells whether a recording can still be read. persons_notes gives what a person wrote into an analysis, or None when that cannot be told.
    left_out are the sources that a person left out of this report, and withheld the Map Games that it cannot show now.
    people is what they said about the maps, by Map Game, and about the winners and sides of rounds, in any recording.
    """
    games = {game.id: game for game in report_scope_games(session, target_team, meta_window_id) if game.id not in withheld}
    reviewed_ids = set(reviewed_game_ids)
    reviewed_maps = {key for game_id in reviewed_ids if (key := _map_key(session.get(MapGame, game_id)))}
    recordings: list[_Recording] = []
    reviewed_recordings: list[_Recording] = []
    # Whether every published result can be read, and the maps in them without a round that is shown.
    all_here, absent = True, set(withheld)
    for publication in session.scalars(select(SourcePublication).where(
            SourcePublication.target_team == target_team.casefold(),
            SourcePublication.meta_window_id == meta_window_id, SourcePublication.source_id.not_in(left_out)).order_by(SourcePublication.id)):
        analysis = _published_analysis(session, publication)
        if analysis is None:
            all_here = False
            continue
        app_read = isinstance(analysis.get("machine_read_rounds"), list)
        by_game = _rounds_by_game(analysis)
        said = _said(analysis, by_game)
        if not app_read:
            notes, known = persons_notes(analysis), analysis.get("notices") or {}
            said = [row for row in said if (row.text in known if notes is None else row.text not in notes)]
        # A map without any round is known only by what is said about it.
        ids = dict.fromkeys([*by_game, *(row.game_id for row in said if row.game_id is not None),
                             # With neither, a person's corrections still have to be named.
                             *(game_id for game_id in (sorted(games) if app_read else ()) if changes_for(session, game_id))])
        teams_of = {game_id: _teams(session, context, game, target_team, people[0].get(game_id, {})) for game_id in ids
                    if (game := games.get(game_id)) and game.series.segment.source_id == publication.source_id}
        (recordings if app_read else reviewed_recordings).append(_Recording(
            recording_names[publication.source_id], analysis, by_game, said, teams_of))
    # Every map counts, with rounds or without, so that no text can be taken for one about another map with its name.
    names = Counter(name for row in recordings for name in row.map_names())
    # A map that the app and a person read from two recordings is one map.
    read_too = {key for row in recordings for game_id in row.teams_of if (key := _map_key(games[game_id]))}
    names.update(name for row in reviewed_recordings for name in row.map_names(
        skip={game_id for game_id in row.teams_of if _map_key(games[game_id]) in read_too}))
    several = len(recordings) + len(reviewed_recordings) > 1

    rounds: list[dict[str, Any]] = []
    unknowns: list[str] = []
    official: list[dict[str, Any]] = []
    facts: list[RoundFact] = []
    opponents: dict[str, str] = {}
    scouted: dict[str, str] = {}
    to_check: list[dict[str, Any]] = []
    # The corrected maps that a newer reader can read again.
    read_again: list[dict[str, Any]] = []
    # Maps without an official match are a group of their own. Nothing counts them together with official ones.
    unmatched: list[RoundFact] = []
    shown_of: dict[str, set[int]] = defaultdict(set)
    recorded_twice: dict[frozenset[str], set[str]] = defaultdict(set)
    # What the rounds of a map say about a side that could not be read.
    no_side: dict[tuple[str, int], set[str]] = {}
    screen = ScreenFacts(artifacts)
    for source in recordings:
        recording = source.name
        # The maps of each recording that stand in the report, but not those that a stopped run left without kills.
        lacking_kills = {row["map_game_id"] for row in (source.analysis.get("stopped") or {}).get("missing", ())}
        records = {str(row["map_game_id"]): row for row in source.analysis.get("official_record", ())}
        for game_id, teams in source.teams_of.items():
            game, rows = games[game_id], source.by_game.get(game_id, [])
            own = [row for row in source.said if row.game_id == game_id]
            shown_map = teams["official_map"]
            label = source.label(game_id, names)
            changes = changes_for(session, game_id)
            laid = corrected(rows, changes, target_key=teams["key"], opponent_key=teams["opponent_key"],
                             record_shown=not teams["corrected"])
            for key, text in {**laid.lost, **laid.doubtful}.items():
                unknowns.append(f"{label}: {text}")
                to_check.append({"map_game_id": str(game_id), "map_label": label, "key": key, "text": text,
                                 "state": str(changes[key]["id"]), **({"about": "first"} if text == first_in_doubt(key) else {})})
            if changes and older_reader(session, source.analysis, game_id) is not None and not has_other_corrections(
                    session, game_id) and has_recording(game.series.segment.source):
                read_again.append({"map_game_id": str(game_id), "map_label": label})
            if not rows:
                unknowns.extend(row.about(label, teams) for row in own)
                continue
            if game_id in reviewed_ids or _map_key(game) in reviewed_maps:
                unknowns.append(f"{label}: the app also read this map from {recording}. Those rounds are not shown, "
                                "because a person has reviewed this map.")
                continue
            if teams["changed"]:
                absent.add(game_id)
                unknowns.append(f"{label}: the rounds the app read are not shown, because a person changed which "
                                "teams play on this map.")
                continue
            read, record = rows, records.get(str(game_id))
            played = None if teams["corrected"] else _official_map(context, game, record)
            rows = laid.rows
            if changes and played:
                # A person's version is held against the record, not what the app had read.
                target_key = next((team for team in played["team_keys"] if team.casefold() == teams["key"]), teams["key"])
                compared, summary = check_rounds(rows, played, target_key, kills_read=record["kills_compared"], name_of={
                    key: context.team_name(key) for key in played["team_keys"]})
                rows, record = compared, {**record, **summary, "kills_compared": record["kills_compared"]}
            if record:
                if teams["corrected"]:
                    unknowns.append(f"{label}: the comparison with the official record is not shown, because a person "
                                    "corrected this map.")
                else:
                    official.append({
                        "map_game_id": str(game_id), "official_map": record["official_map"], "recording": recording,
                        "teams": record["teams"], "event": record["event"], "date": record["date"],
                        "complete": len(record["agreed"]) == record["rounds"], "text": _agreement(record),
                    })
            shown, gaps, known = _map_rounds(
                session, game, read, rows, [state_of(row) for row in laid.rows], own, teams, label, recording, intact,
                kinds_known="notices" in source.analysis,
                record=played, unplaced=source.unplaced(read[0]["context"]["official_map"]))
            places = {place for row in read if (place := _target_place(row, teams["key"])) is not None}
            screen.add(
                recording, source.analysis, shown, rows, known, label=label, official_map=teams["official_map"],
                # A person who corrected the map or the other team says that the match is not this one.
                listed=() if teams["corrected"] else roster(
                    context.map_game_context(game.series.external_id, game.ordinal), teams["key"])[0],
                target_place=next(iter(places)) if len(places) == 1 else None)
            rounds.extend(shown)
            if not shown:
                absent.add(game_id)
            for fact in known:
                if fact.first_in_doubt and (said := laid.lost.get(fact.key)):
                    # The confirmation is not used either, and one sentence names both.
                    unknowns[unknowns.index(f"{label}: {said}")] = f"{label}: {both_in_doubt(fact.key)}"
                    next(row for row in to_check if (row["map_game_id"], row["key"]) == (str(game_id), fact.key))["text"] = both_in_doubt(fact.key)
                elif fact.first_in_doubt:
                    unknowns.append(f"{label}: {first_in_doubt(fact.key)}")
                    to_check.append({"map_game_id": str(game_id), "map_label": label, "key": fact.key, "text": first_in_doubt(fact.key),
                                     "state": str(changes[fact.key]["id"]), "about": "first"})
            if shown and game_id not in lacking_kills:
                shown_of[recording].add(game_id)
            no_side.update({(str(game_id), row["number"]): {
                _renamed(gap["message"], teams) for gap in row["critical_ambiguities"] if gap["code"] == NoticeKind.SIDE_UNKNOWN.value}
                for row in rows})
            if game.metadata_json.get(NOT_READ_YET):
                unknowns.append(f"{label}: {READ_NEXT}")
            (unmatched if teams["unknown"] else facts).extend(known)
            if teams["unknown"]:
                recorded_twice[frozenset((teams["target_team"], teams["opponent"]))].add(recording)
            opponents[str(game_id)], scouted[str(game_id)] = teams["opponent"], teams["target_team"]
            unknowns.extend(gaps)
        for row in source.said:
            if row.game_id in source.teams_of:
                continue
            unknowns.append(source.named(row, names, several))
    unread, elsewhere = zip(*(unfinished.not_in_report(source.analysis) for source in recordings)) if recordings else ((), ())
    not_read = [_with_its_map(source, row, names, several) for source, texts in zip(recordings, unread) for row in source.said
                if row.text == (source.analysis.get("stopped") or {}).get("text")
                or row.text in texts and not (several and unfinished.only_starts(row.text))]
    # What the counts lack. A map that one recording lacks can stand in the report from another one of the same match.
    whole = {source.name: {_map_key(games[game_id]) for game_id in shown_of[source.name]} - {None} for source in recordings}
    every_map = True
    for source, texts in zip(recordings, unread):
        others = set().union(*(keys for name, keys in whole.items() if name != source.name))
        missing = [session.get(MapGame, row["map_game_id"]) for row in (source.analysis.get("stopped") or {}).get("missing", ())]
        if any(_map_key(game) not in others for game in missing) or any(
                not (several and unfinished.only_starts(text)) for text in texts):
            every_map = False
    # Such a map is not missing when another recording of the same match shows it.
    present = reviewed_maps.union(*whole.values())
    all_here = all_here and all(_map_key(session.get(MapGame, game_id)) in present for game_id in absent)
    # A recording that cannot be shown now says nothing here but what people said about its map. That counts for a half too.
    here, maps_here = {fact.map_game_id for fact in facts}, {fact.map_key for fact in facts}
    said_elsewhere = [fact for fact in people[1] if fact.map_game_id not in here and fact.map_key in maps_here]
    facts, unmatched = with_sides_of_halves([*facts, *said_elsewhere])[:len(facts)], with_sides_of_halves(unmatched)
    not_read_there = {(fact.map_game_id, fact.number): fact for fact in (*facts, *unmatched) if fact.side_from in (HALF, RECORD)}
    for row in rounds:
        place = row["map_game_id"], row["round_number"]
        if row["side"] is None and (fact := not_read_there.get(place)):
            _show_side(row, fact, no_side[place])
    unknowns.extend(screen.make([*facts, *unmatched]))
    facts = with_spikes(facts, rounds)
    part: dict[str, Any] = {"rounds": rounds, "unknowns": list(dict.fromkeys(unknowns)), "read_again": read_again}
    if rounds:
        shown_rounds = {(fact.map_key, fact.number) for fact in facts}
        once = one_per_round([*facts, *(fact for fact in said_elsewhere if (fact.map_key, fact.number) in shown_rounds)])
        part["claims"] = round_claims(once, every_map=every_map, all_here=all_here, other_event=any(elsewhere))
    if facts and rounds:
        # As the notices say it: the team's full name where the match is known. Every round of a map can be withheld.
        part["findings"] = round_findings(once, target_team=scouted[facts[0].map_game_id], opponents=opponents, meta_window_id=meta_window_id)
    if unmatched:
        part["unknown_match"] = {
            "text": NOT_KNOWN, "map_game_ids": list(dict.fromkeys(fact.map_game_id for fact in unmatched)),
            "claims": round_claims(one_per_round(unmatched), every_map=every_map, all_here=all_here)}
        part["unknowns"] += [
            f"{' and '.join(sorted(names))} show the same two teams, and their matches are not known. If they show the same map, "
            "its rounds are in this report more than once." for names in recorded_twice.values() if len(names) > 1]
    if to_check:
        part["corrections_to_check"] = to_check
    if not_read:
        part["maps_not_read"] = not_read
    if any(source.analysis.get("official_record") for source in recordings):
        part["official_record"] = official
    part.update(screen.part())
    said_as: dict[str, list[str]] = {row.text: [] for source in recordings for row in source.said}
    reviewed_labels: dict[int, str] = {}
    for source in reviewed_recordings:
        # A correction can take the name of another map away from this one, and its notices were saved with that name.
        shared = {game_id for game_id, teams in source.teams_of.items() if names[teams["official_map"]] > 1
                  or teams["official_map"] != games[game_id].official_map and names[games[game_id].official_map]}
        reviewed_labels.update((game_id, source.label(game_id, names)) for game_id in shared if game_id in source.by_game)
        for row in source.said:
            text = row.text if row.game_id in source.teams_of else source.named(row, names, several)
            if row.game_id in shared:
                text = row.about(source.label(row.game_id, names), source.teams_of[row.game_id])
            said_as.setdefault(row.text, []).append(text)
    return MachineReadReport(part, said_as, reviewed_labels)


@dataclass(frozen=True)
class _Said:
    """One notice of a saved analysis, and what it is about."""

    # As it was saved, with the name of its map in front.
    text: str
    kind: str | None = None
    game_id: int | None = None
    round_number: int | None = None
    # Without that name.
    body: str = ""
    # The part of the recording it is about.
    place: str = ""
    # When it is about, up to but not including the end. An analysis can lack it.
    since_ms: int | None = None
    until_ms: int | None = None

    def about(self, label: str, teams: Mapping[str, Any]) -> str:
        """The notice under the name that its map has in this report."""

        where = label if self.round_number is None else f"{label} round {self.round_number}"
        return f"{where}: {_renamed(self.body, teams)}"


@dataclass(frozen=True)
class _Recording:
    name: str
    analysis: Mapping[str, Any]
    by_game: Mapping[int, list[Mapping[str, Any]]]
    said: list[_Said]
    teams_of: Mapping[int, Mapping[str, Any]]

    def map_names(self, skip: Collection[int] = ()) -> list[str]:
        # An analysis from before notices had kinds names a map without rounds only in its text.
        unlisted = {name for row in self.said if row.game_id is None and (name := _without_kills(row.text))}
        return [*(teams["official_map"] for game_id, teams in self.teams_of.items() if game_id not in skip), *unlisted]

    def label(self, game_id: int, names: Mapping[str, int]) -> str:
        """The name of a map in this report, with its recording and place where another map has the same one."""

        name, rows = self.teams_of[game_id]["official_map"], self.by_game.get(game_id)
        if names[name] <= 1:
            return name
        place = map_place(rows) if rows else next(
            (row.place for row in self.said if row.game_id == game_id), "")
        return f"{name} in {self.name} {place}".rstrip()

    def unplaced(self, name: str) -> list[_Said]:
        """Notices of an older analysis that fit several maps with this name. Each of the maps may be meant.

        The gaps of a round are saved with it as well, so they are not in doubt."""

        gaps = {(row["number"], gap["message"]) for rows in self.by_game.values() for row in rows for gap in row["critical_ambiguities"]}
        found = [replace(row, round_number=about[1] and int(about[1]), body=row.text[about.end():]) for row in self.said
                 if row.game_id is None and (about := re.match(rf"{re.escape(name)}(?: round (\d+))?: ", row.text))]
        return [row for row in found if (row.round_number, row.body) not in gaps]

    def named(self, row: _Said, names: Mapping[str, int], several: bool) -> str:
        """A notice about no map that this report lists, with its recording where the report has several."""

        if not several:
            return row.text
        if row.game_id is None and row.place:
            return row.text.replace(row.place, f"in {self.name} {row.place}", 1)
        about = next((name for name in (_without_kills(row.text), *self.analysis.get("official_maps", ()))
                      if name and re.match(rf"{re.escape(name)}(?: from [\d:]+ to [\d:]+)?(?: round \d+)?: ", row.text)), None)
        if about is None and row.game_id is None:
            return f"{self.name}: {row.text}"
        return row.text.replace(": ", f" in {self.name}: ", 1) if names[about] > 1 else row.text


def _with_its_map(source: _Recording, row: _Said, names: Mapping[str, int], several: bool) -> str:
    """A notice as the list of what is unknown has it, whether or not it is about a map of this report."""

    if teams := source.teams_of.get(row.game_id):
        return row.about(source.label(row.game_id, names), teams)
    return source.named(row, names, several)


def _rounds_by_game(analysis: Mapping[str, Any]) -> dict[int, list[Mapping[str, Any]]]:
    by_game: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    rows = analysis.get("machine_read_rounds")
    for row in rows if isinstance(rows, list) else (
            {**row, "start_ms": row["live_start_ms"]} for row in analysis.get("rounds") or ()):
        by_game[int(row["context"]["map_game_id"])].append(row)
    return by_game


def saved_notices(analysis: Mapping[str, Any]) -> list[_Said]:
    """The notices of a saved analysis, each with the map it is about."""

    return _said(analysis, _rounds_by_game(analysis))


def _said(analysis: Mapping[str, Any], by_game: Mapping[int, list[Mapping[str, Any]]]) -> list[_Said]:
    texts = [text for text in analysis.get("unknowns", []) if text != NO_COMPANION]
    saved = analysis.get("notices")
    if saved is not None:
        rows = []
        for text in texts:
            fact = saved.get(text, {})
            game_id = fact.get("map_game_id")
            rows.append(_Said(text, fact.get("kind"), None if game_id is None else int(game_id), fact.get("round_number"),
                              fact.get("body", ""), fact.get("place", ""), fact.get("since_ms"), fact.get("until_ms")))
        return rows
    # Older analyses say what a notice is about only in its first words.
    found: dict[str, _Said] = {}
    shown = Counter(rows[0]["context"]["official_map"] for rows in by_game.values())
    for game_id, rows in by_game.items():
        name, place = rows[0]["context"]["official_map"], map_place(rows)
        # With its place, where the recording shows two maps with that name.
        if any(text.startswith(f"{name} {place}") for text in texts):
            name = f"{name} {place}"
        elif shown[name] > 1:
            continue
        for text in texts:
            if text not in found and (about := re.match(rf"{re.escape(name)}(?: round (\d+))?: ", text)):
                found[text] = _Said(text, None, game_id, about[1] and int(about[1]), text[about.end():], place)
    return [found.get(text) or _Said(text) for text in texts]


def _renamed(text: str, teams: Mapping[str, Any]) -> str:
    """The scores in a notice under the name of the other team that a person corrected."""

    read, shown = teams["read_opponent"], teams["opponent"]
    return text if read == shown else re.sub(rf"(?<!\w){re.escape(read)}(?= \d+\b)", lambda _found: shown, text)


def map_place(rows: Sequence[Mapping[str, Any]]) -> str:
    """Where the Rounds of one map are in the recording. It tells maps with one name apart."""
    return f"from {clock_text(rows[0]['start_ms'])} to {clock_text(rows[-1]['end_ms'])}"


def _without_kills(text: str) -> str:
    """The map that this text gives as one without any kills, or nothing."""
    name, found, _cause = text.partition(f": {NO_KILLS}")
    return name if found else ""


def _agreement(record: Mapping[str, Any]) -> str:
    """How well the app's readings of one map match its official record, in plain words."""

    parts = [f"{len(record['agreed'])} of {record['rounds']} rounds match the official record."]
    if record["differ"]:
        parts.append(f"{_rounds(record['differ'])} {'differs' if len(record['differ']) == 1 else 'differ'}.")
    if record["filled"]:
        parts.append(f"{_rounds(record['filled'])}: the recording does not show the winner, so it is from the official record.")
    if record["partly_read"]:
        parts.append(f"{_rounds(record['partly_read'])}: part of the play is hidden, so not every kill was read.")
    if record["not_read"]:
        parts.append(f"{_rounds(record['not_read'])}: not read from this recording.")
    if not record["kills_compared"]:
        parts.append("Kills were not compared.")
    if record["chosen_by"] == "person":
        parts.append("A person chose this match.")
    return " ".join(parts)


def name_scores(rows: Sequence[Mapping[str, Any]], target_key: str) -> list[tuple[Score, Score]]:
    """Say which team has which number in each Round's saved scores, or None when that is not proven.

    Scores are saved in the scoreboard's order, left then right. The winner's number goes up by one, so a Round with
    both scores and a winner proves the order. Another Round takes it over only when every proof on the map agrees.
    """
    proofs = [_target_place(row, target_key) for row in rows]
    agreed = {place for place in proofs if place is not None}
    result = []
    for row, proof in zip(rows, proofs):
        place = proof if proof is not None else next(iter(agreed)) if len(agreed) == 1 else None
        result.append((_named(row["score_before"], place), _named(row["score_after"], place)))
    return result


def _target_place(row: Mapping[str, Any], target_key: str) -> int | None:
    before, after, winner = row["score_before"], row["score_after"], row["winner"]
    if before is None or after is None or winner is None:
        return None
    step = (after[0] - before[0], after[1] - before[1])
    if step not in ((1, 0), (0, 1)):
        return None
    winner_place = step.index(1)
    return winner_place if winner.casefold() == target_key.casefold() else 1 - winner_place


def _named(score: Sequence[int] | None, target_place: int | None) -> Score:
    if score is None or (target_place is None and score[0] != score[1]):
        return None
    place = target_place or 0
    return {"target_team": score[place], "opponent": score[1 - place]}


def _map_key(game: MapGame | None) -> tuple[str, int] | None:
    """The same map in any recording of its series."""
    return (game.series.external_id, game.ordinal) if game is not None and game.series.external_id else None


def opponent_name(context: RecordedContext, game: MapGame, target_key: str) -> str:
    """The other team's full name when the match is known, or else what was read."""

    recorded = next((row.teams for row in context.metadata.series if row.key == game.series.external_id), ())
    others = [team for team in recorded if team.casefold() != target_key]
    return context.team_name(others[0]) if len(recorded) == 2 and len(others) == 1 else game.series.opponent


def _official_map(context: RecordedContext, game: MapGame, summary: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The official map that this one was compared with, or None when another one has taken its place since."""

    record = summary and context.official_record(game.series.segment.source.content_sha256, game.series.external_id, game.ordinal)
    if not record or len(record["rounds"]) != summary["rounds"] or any(
            record[name] != summary[name] for name in ("official_map", "teams", "event", "date")):
        return None
    return {**record, "kills_compared": summary["kills_compared"]}


def _teams(session: Any, context: RecordedContext, game: MapGame, target_team: str, said: Mapping[str, str] = {}) -> dict[str, Any]:
    """said is what people said about this map in any recording of it. Without it, only their corrections here count."""

    corrected = {**effective_replacement(
        session.scalars(select(GroundTruthCorrection).where(GroundTruthCorrection.map_game_id == game.id)),
        target_type="map_games", target_id=game.id), **said}
    key = lambda name: (context.metadata.resolve_team(name) or name).casefold()
    target_key = key(target_team)
    if is_unknown(game.series.external_id):
        scouted, other = scouted_name(game.metadata_json.get("identity_evidence") or ()) or target_team, game.series.opponent
        if game.metadata_json.get("teams_changed"):
            scouted, other = other, scouted  # Until the new analysis is published, the report has the rounds of the old answer.
        return {
            "key": target_key, "opponent_key": other, "unknown": True, "target_team": scouted,
            "opponent": corrected.get("opponent", other), "read_opponent": other,
            "official_map": corrected.get("official_map", game.official_map),
            "corrected": not corrected.keys().isdisjoint({"opponent", "official_map"}),
            "changed": "opponent" in corrected and key(corrected["opponent"]) == target_key,
        }
    recorded = next((row.teams for row in context.metadata.series if row.key == game.series.external_id), ())
    read_opponent = opponent_name(context, game, target_key)
    return {
        "key": target_key,
        "unknown": False,
        # Nothing, when the app does not know the team: then every other winner is taken for it.
        "opponent_key": context.metadata.resolve_team(read_opponent),
        "target_team": context.team_name(target_key) if target_key in recorded else target_team,
        "opponent": corrected.get("opponent", read_opponent),
        "read_opponent": read_opponent,
        "official_map": corrected.get("official_map", game.official_map),
        # With the target team itself named as the opponent, nothing says whose rounds and kills these are.
        "corrected": not corrected.keys().isdisjoint({"opponent", "official_map"}),
        "changed": "opponent" in corrected and key(corrected["opponent"]) == target_key,
    }


def older_reader(session: Any, published: Mapping[str, Any], game_id: int) -> int | None:
    """The version of the reader that read this map of a published analysis, or None when it is not an older one."""

    stages = (published.get("baselines") or {}).get(str(game_id))
    if stages is None:
        return None
    kept = published.get("kept_maps") or {}
    if str(game_id) in kept:
        saved = {"reader_version": kept[str(game_id)]}
    elif "reader_version" in published:
        saved = published
    else:
        run = session.get(StageRun, stages.get("vision_detections", 0))
        saved = run.input_json if run is not None else {}
    return reader_version.version_of(saved) if reader_version.read_by(saved) == "older" else None


def has_other_corrections(session: Any, map_game_id: int) -> bool:
    """Whether a person corrected more on this map than what the app read. Then it cannot be read again."""

    return session.scalar(select(GroundTruthCorrection.id).where(
        GroundTruthCorrection.map_game_id == map_game_id,
        GroundTruthCorrection.correction_kind != READING_CORRECTION).limit(1)) is not None


def team_keys(session: Any, context: RecordedContext, game: MapGame) -> tuple[str, str | None, dict[str, str], bool]:
    """The keys of the Target Team and its opponent, as the saved Rounds name them, and their full names by role."""

    teams = _teams(session, context, game, game.series.target_team)
    return teams["key"], teams["opponent_key"], {role: teams[role] for role in _ROLES}, not teams["corrected"]


def _with_clips(session: Any, game: MapGame, row: Mapping[str, Any], intact: Callable[[set[str]], set[str]]) -> Mapping[str, Any]:
    """The round, where a kill that only a person says and whose clip is gone gets another clip of the same moment.

    A clip that is made again can have other bytes, and so another name than the one in the correction. The correction stays."""

    kills = []
    for kill in row["observations"]:
        if kill.get("only_said") and intact(set(kill["evidence_ids"])) != set(kill["evidence_ids"]):
            source, ms = game.series.segment.source, kill["timestamp_ms"]
            clips = list(session.scalars(select(Artifact.sha256).join(SourceEvidence, SourceEvidence.artifact_id == Artifact.id).where(
                SourceEvidence.source_id == source.id, SourceEvidence.source_sha256 == source.content_sha256,
                SourceEvidence.start_ms >= row["start_ms"], SourceEvidence.start_ms <= ms,
                SourceEvidence.end_ms > ms, SourceEvidence.end_ms <= row["end_ms"]).order_by(SourceEvidence.id.desc())))
            whole = intact(set(clips))
            kill = {**kill, "evidence_ids": [sha for sha in clips if sha in whole][:1] or kill["evidence_ids"]}
        kills.append(kill)
    return {**row, "observations": kills}


def _map_rounds(
    session: Any, game: MapGame, read: list[Mapping[str, Any]], rows: list[Mapping[str, Any]], states: list[str],
    said: list[_Said], teams: Mapping[str, Any], label: str, recording: str, intact: Callable[[set[str]], set[str]], *, kinds_known: bool,
    record: Mapping[str, Any] | None, unplaced: Sequence[_Said],
) -> tuple[list[dict[str, Any]], list[str], list[RoundFact]]:
    """read are the Rounds as the app saved them, and rows the same ones with a person's corrections. states name what a
    person sees of each."""

    rows = [_with_clips(session, game, row, intact) for row in rows]
    # The winners that the app read prove which team has which number, and a person's would turn that around.
    scores = name_scores(read, teams["key"])
    kills = [_kills(row) for row in rows]
    clips = {sha for found in kills for kill in found for sha in kill["evidence_ids"]}
    clips |= {row["clip"] for row in rows if row.get("clip")}
    unchanged = intact(clips)
    bounds: dict[str, list[tuple[int, int]]] = defaultdict(list)
    source = game.series.segment.source
    for sha, start_ms, end_ms in session.execute(
            select(Artifact.sha256, SourceEvidence.start_ms, SourceEvidence.end_ms)
            .join(SourceEvidence, SourceEvidence.artifact_id == Artifact.id)
            .where(SourceEvidence.source_id == source.id, SourceEvidence.source_sha256 == source.content_sha256)):
        bounds[sha].append((start_ms, end_ms))
    # Where each clip starts in the recording. The same pictures at two places say nothing about which one a clip shows.
    starts = {sha: spans[0][0] for sha, spans in bounds.items() if sha in unchanged and len({start for start, _end in spans}) == 1}
    shown, unknowns = [], []
    withheld: set[int] = set()
    # When the killfeed of the whole map was not looked at, a round that says "may be missing" sounds as if the rest was.
    unread = any(row.body.startswith(NOT_LOOKED_AT) for row in said)
    for row, found, (before, after), state in zip(rows, kills, scores, states):
        number, person = row["number"], row.get("person") or {}
        official = None if teams["corrected"] else row.get("official")
        filled = official and "winner" not in person and official["winner"]
        # The kind of each notice, by its text.
        notices: dict[str, str | None] = {_renamed(gap["message"], teams): gap["code"] for gap in row["critical_ambiguities"]}
        for notice in said:
            if notice.round_number == number:
                notices.setdefault(_renamed(notice.body, teams), notice.kind)
        settled = {kind.value for name, kind in (("winner", NoticeKind.WINNER_UNKNOWN), ("side", NoticeKind.SIDE_UNKNOWN))
                   if name in person or name == "winner" and filled}
        notices = {text: kind for text, kind in notices.items()
                   if kind not in settled and (not person.get("complete") or kind in _AFTER_CONFIRMING)}
        if unread:
            notices = {text.replace(f" {KILLS_MISSING}", ""): kind for text, kind in notices.items()}
        for kill in found:
            covering = [span for sha in kill["evidence_ids"] if sha in unchanged for span in bounds[sha]
                        if span[0] <= kill["timestamp_ms"] < span[1]]
            kill["clip_start_ms"] = max(covering)[0] if covering else None
        if any(kill["clip_start_ms"] is None or not unchanged.issuperset(kill["evidence_ids"]) for kill in found):
            unknowns.append(f"{label} round {number} is not shown, because the clip of a kill in it is missing or "
                            "was changed after it was saved.")
            withheld.add(number)
            continue
        unnamed = [f"{score[0]}:{score[1]}" for score, name in (
            (row["score_before"], before), (row["score_after"], after)) if score is not None and name is None]
        if unnamed:
            notices[f"The app read the score {' and then '.join(unnamed)}, in the order on screen, for this round, but not "
                    "which team has which number."] = NoticeKind.SCORE_WITHOUT_TEAMS.value
        winner = row["winner"]
        if filled:
            winner = filled
            notices["The recording does not show who won this round. The winner is from the official record."] = (
                NoticeKind.OFFICIAL_WINNER.value)
        if official and official["unread"]:
            notices[f"Not read, because the recording hides part of this round: {', '.join(official['unread'])} in the "
                    "official record."] = NoticeKind.PLAY_HIDDEN.value
        if official and (official["score_before"] or official["score_after"]):
            before = before or _official_score(official["score_before"], teams["key"])
            after = after or _official_score(official["score_after"], teams["key"])
            notices["The recording does not show the whole score of this round. What is missing is from the official "
                    "record."] = NoticeKind.OFFICIAL_SCORE.value
        shown.append({
            "key": round_key(row),
            "map_game_id": str(game.id),
            "official_map": teams["official_map"],
            # With its recording and place, where the report has another map with that name.
            "map_label": label,
            "recording": recording,
            "target_team": teams["target_team"],
            "opponent": teams["opponent"],
            "round_number": number,
            "side": row["side"] if row["side"] in ("attack", "defense") else None,
            "winner": _role(winner, teams["key"]),
            "score_before": before,
            "score_after": after,
            "start_ms": row["start_ms"],
            "live_start_ms": row["live_start_ms"],
            "resolution_ms": row["resolution_ms"],
            "end_ms": row["end_ms"],
            "reviewed": bool(person.get("complete")),
            "corrected": "correction_id" in row or bool(row.get("rejected_kills")) or any(kill["corrected"] for kill in found),
            # What the app read, where a person said something else.
            "read": {name: _role(value, teams["key"]) if name == "winner" else value
                     for name, value in person.items() if name != "complete"},
            "rejected_kills": row.get("rejected_kills", []),
            "state": state,
            "kills": found,
            # Only the clips whose place is saved. A moment in one of them is a moment in the recording.
            "clip_starts": {sha: starts[sha] for sha in (row.get("clip"), *(sha for kill in found for sha in kill["evidence_ids"]))
                            if sha in starts},
            "unknowns": list(notices),
            # Older analyses did not save the kinds, so their report stays as it was.
            **({"notices": [{"kind": kind, "line": line_of(kind, text, killfeed_read=not unread), "text": text}
                            for text, kind in notices.items()],
                # The scoreboard leaves right after most rounds. Of 69 rounds with only this notice that were checked, 66 had
                # every kill right, and no kill was lost after the end of the other three.
                "partly_read": bool(set(notices.values()) - {NoticeKind.AFTER_END.value})} if kinds_known else {}),
            "official": official and {
                "differences": official["differences"],
                "used_for": [name for name in ("winner", "score_before", "score_after") if official[name]],
            },
        })
    facts = round_facts(
        [{**row, "clip": sha if (sha := row.get("clip")) in unchanged else None} for row in rows],
        said=[*said, *unplaced], record=record, target_key=teams["key"], opponent_key=teams["opponent_key"],
        # Two maps without a match are never one, so each is counted under the name that only it has.
        map_key=_map_key(game), official_map=label if teams["unknown"] else teams["official_map"])
    # A round that is not shown is not counted either, for want of a clip that proves it.
    facts = [replace(fact, clip=None) if fact.number in withheld else fact for fact in facts]
    about_first = {fact.key: fact for fact in facts}
    for row in shown:
        fact = about_first[row["key"]]
        # The kill that a person called the first one, those that can have been it, and whether a person has to say which one was.
        row["first_said"] = next((kill.key for kill in fact.kills if kill.id == fact.first_said), None)
        row["can_be_first"], row["asks_first"] = list(fact.can_be_first), fact.asks_first
    # What is left is about the whole map, whose name a person may have corrected since.
    numbers = {row["number"] for row in rows}
    return shown, [*unknowns, *(row.about(label, teams) for row in said if row.round_number not in numbers)], facts


def _show_side(round_: dict[str, Any], fact: RoundFact, no_side: set[str]) -> None:
    """Give a shown round the side that it counts with, and say where it is from instead of that it is unknown."""

    text, kind = ("The side is from the other rounds of this half.", NoticeKind.SIDE_OF_HALF.value) if fact.side_from == HALF else (
        "The side is from the official record.", NoticeKind.OFFICIAL_SIDE.value)
    round_["side"], round_["side_from"] = fact.side, fact.side_from
    round_["state"] = with_side(round_["state"], fact.side)
    round_["unknowns"] = [*(one for one in round_["unknowns"] if one not in no_side), text]
    if "notices" in round_:
        round_["notices"] = [*(one for one in round_["notices"] if one["text"] not in no_side),
                             {"kind": kind, "line": line_of(kind), "text": text}]


def _role(winner: str | None, target_key: str) -> str | None:
    return None if winner is None else _ROLES[winner.casefold() != target_key]


def _official_score(score: Mapping[str, int] | None, target_key: str) -> Score:
    return score and {_ROLES[key.casefold() != target_key]: number for key, number in score.items()}


def _kills(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The kills of one Round in order. The killfeed gives other observations too, such as trades, which are not kills."""
    kills = []
    for observation in sorted(row["observations"], key=lambda item: (item["timestamp_ms"], item["id"])):
        if observation["attributes"].get("vision_kind") != "kill":
            continue
        value = observation["attributes"]["vision_value"]
        kills.append({
            "key": kill_key(observation),
            "id": observation["id"],
            "timestamp_ms": observation["timestamp_ms"],
            "killer": value.get("killer"),
            "victim": value.get("victim"),
            "killer_team": role if (role := value.get("killer_role")) in _ROLES else None,
            "victim_team": role if (role := value.get("victim_role")) in _ROLES else None,
            "evidence_ids": list(observation["evidence_ids"]),
            "corrected": "correction_id" in observation,
            **({"read": observation["read"]} if "correction_id" in observation else {}),
        })
    return kills
