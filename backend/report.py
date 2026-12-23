"""The report of one team in one Meta Window: building it, checking a saved one, and opening the newest that still holds."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cache
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, NamedTuple, Sequence

from sqlalchemy import select

from wayfinder.analysis import (
    RoundContext,
    build_dossier,
    derive_round_tactics,
    derive_tactical_claims,
    rank_counterplay,
    tactical_observations,
)
from wayfinder.analysis.dossier import STRENGTHS_NOT_CHECKED
from wayfinder.analysis.tactics import _outcome_claims
from wayfinder.artifacts import ArtifactStore, file_sha256, is_sha256
from wayfinder.corrections import effective_replacement
from wayfinder.domain import (
    Artifact,
    Detection,
    GroundTruthCorrection,
    MapGame,
    Observation,
    Round,
    Segment,
    Series,
    Source,
    SourceEvidence,
    SourcePublication,
    StageRun,
)
from wayfinder.extraction.contract import ContractError
from wayfinder.ingest import recording_path
from wayfinder.recorded_context import NO_MATCH_WINDOWS, RecordedContext
from wayfinder.review import (
    ReportPublication,
    ReviewService,
    _clip_certifies,
    _effective_interval_rows,
    _published_analysis,
    _round_clip_bounds,
    games_of_teams,
    report_publication,
    report_scope_games,
    result_file,
)
from wayfinder.reviewed_manifest import reviewed_veto
from wayfinder.store import WayfinderStore
from wayfinder.unknown_match import is_unknown
from backend.machine_read import MachineReadReport, _map_key, machine_read_report
from backend import unfinished
from backend.left_out import recordings_left_out
from backend.recompute import effective_rounds_of, ground_truth, list_map_games, reviewed_rows
from backend.reviewed_rounds import ReviewedMap, ReviewedRound, once_per_map, rounds_of
from backend.said_by_people import SaidByPeople, said_by_people


logger = logging.getLogger(__name__)

_STILL_TO_CHECK = "a person corrected it, and Review still has a question about it. Answer it there"
_NOT_FINISHED = "the work after a correction of it was not finished. Run the recording again"
_EVIDENCE_LOST = "a correction of it no longer fits the clips or the live time of its round"
_CLIP_LOST = "one of its clips is missing or was changed"
_CANNOT_BE_READ = "what was saved about it cannot be read"


# What holds a map back without a question in Review.
_NOT_FROM_REVIEW = {"source_publication_pending": _NOT_FINISHED, "tactical_baseline_ambiguous": _NOT_FINISHED,
                    "correction_evidence_unverified": _EVIDENCE_LOST}


class _Withheld(ValueError):
    """Why a map cannot be shown, in words that follow "because"."""


class _Published(NamedTuple):
    found: ReportPublication
    # It changes with every new result and every choice to leave a recording out.
    version: tuple
    # A note per recording whose analysis is not finished, or is from before results were published.
    unpublished: list[str]
    # The recordings that were finished, but whose result is not in the data folder, or was changed there.
    gone: list[int]
    damaged: list[int]
    names: Mapping[int, str]
    left_out: frozenset[int]


class _Candidate(NamedTuple):
    """One report that dossier() can open."""

    payload: dict[str, Any]
    map_game_ids: list[int]
    # The Map Games whose corrections it must have.
    scope_ids: set[int]
    # The last correction it has.
    revision: int
    made_now: bool = False
    # Why it lacks a published Map Game, in the words that it says itself.
    lost: Mapping[int, str] = MappingProxyType({})
    # The recording whose rounds are counted instead of the ones of this Map Game, because it shows the same map.
    instead: Mapping[int, str] = MappingProxyType({})
    people: SaidByPeople = SaidByPeople({}, [], [])


class Opened(NamedTuple):
    payload: dict[str, Any]
    # Every Map Game in it, also one that counts under another recording of the same map.
    map_game_ids: list[int]
    lost: Mapping[int, str]
    instead: Mapping[int, str]
    found: ReportPublication
    names: Mapping[int, str]
    people: SaidByPeople
    gone: Collection[int] = ()
    damaged: Collection[int] = ()
    # The report could not be made from its recordings. What is shown is an earlier saved copy, or nothing.
    not_made: bool = False
    # Those of gone whose recording can still be read.
    can_run: Collection[int] = ()

    def shows_copy_of(self, source_id: int) -> bool:
        """Whether rounds of this recording are shown, when they can only be from an earlier saved copy of the report."""

        shown = {int(row["map_game_id"]) for row in self.payload["round_explorer"]["rounds"]}
        return any(game.id in shown for game in self.found.games if game.series.segment.source_id == source_id)


@dataclass(frozen=True)
class Report:
    """Builds and opens reports. The app's workflow gives it the two ways to read a saved file."""

    store: WayfinderStore
    artifacts: ArtifactStore
    recorded_context: RecordedContext
    intact_evidence: Callable[[Collection[str]], set[str]]
    _artifact_json: Callable[..., Any]

    def other_spellings(self, target_team: str, meta_window_id: str, corrected_source: int | None = None) -> str:
        """The other names this team's Map Games are saved under. Older releases saved a name as it was typed.

        With corrected_source, only the Map Games of that recording that a person corrected count.
        """
        team = self.recorded_context.report_team
        with self.store.session() as session:
            corrected = set(session.scalars(select(GroundTruthCorrection.map_game_id)))
            names = {game.series.target_team for game in games_of_teams(session, lambda name: (
                         name.casefold() != target_team.casefold() and team(name).casefold() == team(target_team).casefold()))
                     if game.metadata_json.get("meta_window_id") == meta_window_id
                     and (corrected_source is None
                          or game.id in corrected and game.series.segment.source_id == corrected_source)}
        return " and ".join(f'"{name}"' for name in sorted(names))

    def _publication_state(self, target_team: str, meta_window_id: str) -> _Published:
        with self.store.session() as session:
            hidden = recordings_left_out(session, target_team, meta_window_id)
            found = report_publication(session, target_team, meta_window_id, hidden)
            version = tuple(session.execute(select(SourcePublication.id, SourcePublication.status,
                SourcePublication.result_artifact_id).where(SourcePublication.target_team == target_team.casefold(),
                SourcePublication.meta_window_id == meta_window_id).order_by(SourcePublication.id)).tuples())
            names = _recording_names(session, target_team, meta_window_id)
            results = {row.source_id: row for row in session.scalars(select(SourcePublication).where(
                SourcePublication.source_id.in_(source.id for source in found.missing), SourcePublication.status == "complete",
                SourcePublication.target_team == target_team.casefold(), SourcePublication.meta_window_id == meta_window_id))
                if found.analyses.get(row.source_id) is None}
            wrong = {source_id: _what_is_wrong(session, row) for source_id, row in results.items()}
            unpublished = [f"Recording {names[source.id]} is unknown: its analysis is incomplete or unverified"
                           for source in found.missing if not wrong.get(source.id)]
        return _Published(found, (version, tuple(hidden)), unpublished, *(
            [source_id for source_id, what in wrong.items() if what == each] for each in ("gone", "damaged")), names, frozenset(hidden))

    def _reports(self, runs: list[StageRun], target_team: str, meta_window_id: str,
                 published: set[int], hidden: set[int]) -> Iterator[_Candidate]:
        """Saved reports, newest first. One that covers only published Map Games comes before any other.

        None that has a Map Game of a recording that a person left out."""
        for verified in (True, False):
            for run in runs:
                payload = self._artifact_json(run.output_artifact_id, verify=True)
                if not _valid_dossier_payload(payload, target_team, meta_window_id):
                    continue
                map_game_ids = dossier_map_game_ids(payload)
                if hidden.isdisjoint(map_game_ids) and (bool(map_game_ids) and published.issuperset(map_game_ids)) == verified:
                    revision = (run.input_json or {}).get("correction_id")
                    yield _Candidate(payload, map_game_ids, {*map_game_ids, *published}, revision if type(revision) is int else 0)

    def _grown(self, state: _Published, target_team: str, meta_window_id: str) -> Iterator[_Candidate | None]:
        """The report made now, from the published result of every recording in it.

        A map that cannot be shown costs only itself. Nothing when no recording has a result that can be read, or when what was
        saved before results were published is all there is: only then a saved report is opened. None when it could not be
        made. When a person corrects something meanwhile, whoever asks takes the next one."""

        for _attempt in range(3):
            try:
                made = self._make(state, target_team, meta_window_id)
            except Exception as error:
                logger.warning("the report of %s was not made from its recordings: %s: %s", target_team, type(error).__name__, error)
                yield None
                return
            if made is None:
                return
            yield made

    def _make(self, state: _Published, target_team: str, meta_window_id: str) -> _Candidate | None:
        analyses = {source_id: analysis for source_id, analysis in state.found.analyses.items() if analysis}
        lost: dict[int, str] = {}
        maps: list[ReviewedMap] = []
        truth: dict[str, Any] = {}
        names: dict[int, str] = {}
        with self.store.session() as session:
            games = [session.get(MapGame, game.id) for game in state.found.games if game.id in state.found.published]
            if not games or any(game.series.segment.source_id not in analyses for game in games):
                return None
            # A name can be typed in capitals once and in small letters the next time. The newest map gives the one that is shown.
            target_team = games[-1].series.target_team
            people = said_by_people(session, self.recorded_context, [session.get(MapGame, game.id) for game in state.found.games],
                                    state.found.analyses, state.names, target_team)
            corrections = self.store.report_corrections(game.id for game in games)
            readiness = self._readiness([game.id for game in games])
            for game in games:
                source_id, own = game.series.segment.source_id, [row for row in corrections if row.map_game_id == game.id]
                rounds, intervals = reviewed_rows(session, game)
                try:
                    waits = readiness.get(game.id)
                    if own and waits is None:
                        raise _Withheld(_CANNOT_BE_READ)
                    if own and (keys := waits.blocking_review_item_keys):
                        raise _Withheld(next((_STILL_TO_CHECK for key in keys if key not in _NOT_FROM_REVIEW), _NOT_FROM_REVIEW.get(keys[0])))
                    if own and waits.stale_stage_keys:
                        raise _Withheld(_NOT_FINISHED)
                    try:
                        ReviewService(self.store, self.artifacts).validate_round_evidence([game.id])
                    except ValueError as error:
                        raise _Withheld(_EVIDENCE_LOST) from error
                    if own:
                        truth[str(game.id)] = ground_truth(game, rounds, intervals, own)
                        found = self._corrected_rounds(session, game, rounds, intervals, own, target_team, meta_window_id)
                    else:
                        found = [row if row.context.target_team == target_team else row.of(replace(row.context, target_team=target_team))
                                 for row in rounds_of([analyses[source_id]]) if row.context.map_game_id == str(game.id)]
                    if not self._intact(found):
                        raise _Withheld(_CLIP_LOST)
                except Exception as error:  # Whatever is wrong with one map, the others are shown.
                    logger.warning("Map Game %s is not in its report: %s: %s", game.id, type(error).__name__, error)
                    text = str(error) if isinstance(error, _Withheld) else _CANNOT_BE_READ
                    name = people.maps.get(game.id, {}).get("official_map", game.official_map)
                    lost[game.id] = f"{name} in {state.names[source_id]} is not in this report, because {text}."
                    truth.pop(str(game.id), None)
                    continue
                said = people.maps.get(game.id, {})
                names[game.id] = said.get("official_map", game.official_map)
                maps.append(ReviewedMap(game.id, _map_key(game) or game.id, names[game.id], state.names[source_id], [
                    _as_said(row, names[game.id], said.get("opponent")) for row in found]))
            shown = {game.series.segment.source_id for game in games if game.id in names}
            renamed = {game.series.segment.source_id for game in games if names.get(game.id, game.official_map) != game.official_map}
        once = once_per_map(maps, people.rounds)
        veto, said = self._veto([(state.names[source_id], analyses[source_id].get("veto")) for source_id in sorted(shown, reverse=True)],
                                target_team, meta_window_id)
        payload = json.loads(json.dumps(self._assemble(
            once.rounds, veto=veto, target_team=target_team, meta_window_id=meta_window_id,
            official_maps=[*(str(name) for source_id in sorted(shown - renamed) for name in analyses[source_id].get("official_maps", [])),
                           *(veto.rules.map_pool if veto is not None else ()), *names.values()])))
        list_map_games(payload, {once.stands_for[game_id]: name for game_id, name in names.items()})
        for row in payload["round_explorer"]["rounds"]:
            if own_id := once.taken_from.get((row["map_game_id"], row["round_number"])):
                row["recorded_as"] = own_id
        if truth:
            payload["effective_ground_truth"] = truth
        payload["unknowns"] = [*payload["unknowns"], *lost.values(), *people.notes, *once.said, *said]
        ids = sorted(names)
        return _Candidate(payload, ids, set(ids), max((row.id for row in corrections), default=0), made_now=True, lost=lost,
                          instead=once.instead, people=people)

    def _corrected_rounds(self, session: Any, game: MapGame, rounds: list[Round], intervals: list[Any],
                          corrections: list[GroundTruthCorrection], target_team: str, meta_window_id: str) -> list[ReviewedRound]:
        touched = _touched(session, corrections, rounds, intervals)
        return [ReviewedRound(row.context, row.values["live_start_ms"], row.end_ms, row.reviewed, touched.get(row.values["id"], 0))
                for row in effective_rounds_of(self.store, self.artifacts, game, rounds, intervals, corrections,
                                               target_team=target_team, meta_window_id=meta_window_id)]

    def _intact(self, rounds: Iterable[ReviewedRound]) -> bool:
        clips = {sha for row in rounds for part in (row.context, *row.observations) for sha in part.evidence_ids}
        return all(map(is_sha256, clips)) and self.intact_evidence(clips) == clips

    def _readiness(self, map_game_ids: list[int]) -> dict[int, Any]:
        """What each Map Game still waits for. One whose saved work cannot be read has no entry."""

        review = ReviewService(self.store, self.artifacts)
        try:
            return {row.map_game_id: row for row in review.readiness_many(map_game_ids)}
        except ValueError:
            found = {}
            for map_game_id in map_game_ids if len(map_game_ids) > 1 else ():
                found.update(self._readiness([map_game_id]))
            return found

    def _veto(self, given: Iterable[tuple[str, Any]], target_team: str, meta_window_id: str) -> tuple[Any, list[str]]:
        """The forecast from the recording that was added last, and what the report says when others give another one."""

        forecast, used, said = None, None, []
        for name, value in given:
            if value is None or used is not None and value == used[1]:
                continue
            if used is not None:
                said.append(f"The Veto Forecast is the one of {used[0]}. {name} has another one, which is not shown.")
                continue
            try:
                forecast = reviewed_veto([{"veto": value}], meta_window_id=meta_window_id, target_team=target_team,
                                         resolve=self.recorded_context.report_team)
                used = name, value
            except ContractError as error:
                logger.warning("the veto of %s cannot be used: %s", name, error)
                said.append(f"The veto saved with {name} cannot be used.")
        return forecast, said

    def dossier(self, *, target_team: str, meta_window_id: str) -> dict[str, Any]:
        return self.open(target_team=target_team, meta_window_id=meta_window_id).payload

    def open(self, *, target_team: str, meta_window_id: str) -> Opened:
        opened = self._open(target_team=target_team, meta_window_id=meta_window_id)
        said = [unfinished.result_damaged(opened.names[source_id], copy_shown=opened.shows_copy_of(source_id)) for source_id in opened.damaged]
        first = [unfinished.report_not_made(copy_shown=bool(opened.map_game_ids))] if opened.not_made else []
        opened.payload["unknowns"] = [*first, *opened.payload["unknowns"], *said]
        opened.payload["partial"] = opened.payload["partial"] or opened.not_made
        if opened.gone:
            with self.store.session() as session:
                opened = opened._replace(can_run={source_id for source_id in opened.gone
                                                  if can_run_again(self.store, self.artifacts, session.get(Source, source_id))})
            # The page has this on top, so it is not among the unknowns.
            opened.payload["results_missing"] = unfinished.results_missing(
                [opened.names[source_id] for source_id in opened.gone], copy_shown=any(map(opened.shows_copy_of, opened.gone)),
                can_run=len(opened.can_run) == len(opened.gone))
        return opened

    def _open(self, *, target_team: str, meta_window_id: str) -> Opened:
        # A team without an official match does not have to be one of the recorded teams.
        doubt = [text] if meta_window_id not in NO_MATCH_WINDOWS and (text := self.recorded_context.team_doubt(target_team)) else []
        target_team = self.recorded_context.report_team(target_team)
        elsewhere = (f"Some work for this team and Meta Window is saved under another name of the team: {names}. "
                     "This version does not open it, and nothing in it was changed."
                     if (names := self.other_spellings(target_team, meta_window_id)) else None)
        state = self._publication_state(target_team, meta_window_id)
        published, unpublished = set(state.found.published), state.unpublished
        with self.store.session() as session:
            runs = list(
                session.scalars(
                    select(StageRun)
                    .where(
                        StageRun.stage_key == "dossier",
                        StageRun.status == "completed",
                        StageRun.stale.is_(False),
                    )
                    .order_by(StageRun.id.desc())
                )
            )
        stale_map_game_ids, lost, people = set(), {}, SaidByPeople({}, [], [])
        unverified_round_evidence = saved_twice = not_made = False
        runs = [run for run in runs if run.output_artifact_id is not None
                and str((run.input_json or {}).get("target_team", "")).casefold() == target_team.casefold()
                and (run.input_json or {}).get("meta_window_id") == meta_window_id]
        with self.store.session() as session:
            in_scope = report_scope_games(session, target_team, meta_window_id)
            hidden = {game.id for game in in_scope if game.series.segment.source_id in state.left_out}
            official = {game.id: _map_key(game) for game in in_scope if _map_key(game)}
        for candidate in chain(self._grown(state, target_team, meta_window_id),
                               self._reports(runs, target_team, meta_window_id, published, hidden)):
            if candidate is None:
                not_made = True
                continue
            payload, map_game_ids, scope_ids, revision, made_now, lost, instead, people = candidate
            if made_now and not map_game_ids:
                # Every map is held back, and an earlier saved copy would hide why.
                break
            # Only when this one is not shown, the loop goes on.
            not_made = not_made or made_now
            counted = [official[game_id] for game_id in map_game_ids if game_id in official]
            if not made_now and len(counted) > len(set(counted)):
                # Older versions counted a map twice when two recordings show it. An even older copy can lack what this one has.
                saved_twice = True
                break
            if stale_map_game_ids and not stale_map_game_ids.issubset(map_game_ids):
                continue
            corrected = {row.map_game_id: row.id for row in self.store.report_corrections(scope_ids)}
            if corrected and (revision < max(corrected.values()) or not corrected.keys() <= set(map_game_ids)):
                if not made_now:
                    stale_map_game_ids.update(map_game_ids)
                continue
            payload = _project_dossier_evidence(payload)
            if self._dossier_evidence_resolves(payload):
                try:
                    ReviewService(self.store, self.artifacts).validate_round_evidence(scope_ids)
                except ValueError:
                    unverified_round_evidence = True
                    stale_map_game_ids.update(scope_ids)
                    continue
                try:
                    has_unbound_evidence = self._has_unbound_round_evidence(payload)
                except (KeyError, TypeError, ValueError):
                    has_unbound_evidence = True
                if has_unbound_evidence:
                    payload["unknowns"] = list(dict.fromkeys([*payload["unknowns"],
                        "Some historical round or outcome evidence has no verified source binding"]))
                readiness = self._readiness(map_game_ids)
                blocked = [
                    map_game_id for map_game_id in map_game_ids
                    if map_game_id not in readiness or not readiness[map_game_id].ready
                ]
                unsafe = [map_game_id for map_game_id in blocked if map_game_id not in readiness
                    or readiness[map_game_id].blocking_review_item_keys or readiness[map_game_id].stale_stage_keys]
                final_correction = max((row.id for row in self.store.report_corrections(scope_ids)), default=None)
                machine_read, said_as, reviewed_labels = self._machine_read_part(
                    target_team, meta_window_id, payload, state.left_out, lost, people)
                source_unknowns, not_published = self._reconciled_source_unknowns(scope_ids, target_team, meta_window_id)
                final = self._publication_state(target_team, meta_window_id)
                unpublished = list(dict.fromkeys([*unpublished, *final.unpublished]))
                pending_publication = bool(unpublished) or state.version != final.version
                if final_correction and (revision < final_correction or unsafe and not made_now):
                    if not made_now:
                        stale_map_game_ids.update(scope_ids)
                    continue
                payload["machine_read_rounds"] = machine_read
                # A map without a match is no official map, whatever name a person gave it.
                payload["map_playbooks"] = self._official_playbooks(payload["map_playbooks"], target_team, meta_window_id)
                if not_read := machine_read.get("maps_not_read"):
                    # What was found, or not found, is not about the whole series.
                    for place in (payload["emergency_brief"], payload["pattern_library"]):
                        place["unknowns"] = list(dict.fromkeys([*not_read, *place["unknowns"]]))
                for row in payload["round_explorer"]["rounds"]:
                    if label := reviewed_labels.get(int(row.get("recorded_as") or row["map_game_id"])):
                        row["map_label"] = label
                if any(row.id == meta_window_id for row in self.recorded_context.windows):
                    # A recording can get its match, or another one, after this report was saved.
                    payload["veto_trends"] = [
                        row.to_dict() for row in self.recorded_context.team_map_profiles(meta_window_id)]
                payload["saved_elsewhere"] = elsewhere
                payload["unknowns"] = list(dict.fromkeys([
                    *(shown for text in (*payload["unknowns"], *source_unknowns) if text not in not_published
                      for shown in said_as.get(text, (text,))),
                    *(["Source analysis is incomplete; not all Map Games are published"] if pending_publication else []),
                    *unpublished,
                    *(doubt if not payload["round_explorer"]["rounds"] else []),
                ]))
                shown = map_game_ids
                if not_made := not_made and not made_now:
                    # The rounds that the app read are not from the copy, which can lack their maps.
                    shown = sorted({*map_game_ids, *(int(row["map_game_id"]) for row in machine_read["rounds"])})
                if blocked:
                    unknowns = list(payload["unknowns"])
                    machine_read_ids = {game_id for game_id in blocked if self.has_machine_read_rounds([game_id])}
                    if unsafe:
                        unknowns.append("Critical review or recomputation is still required for one or more Map Games")
                    elif not machine_read_ids.issuperset(blocked):
                        unknowns.append("One or more Map Games are incomplete; reviewed Round evidence is partial")
                    if machine_read_ids:
                        unknowns.append(
                            "The app read the rounds of one or more Map Games itself, and nobody has reviewed them")
                    return Opened({
                        **payload,
                        "unknowns": list(dict.fromkeys(unknowns)),
                        "blocking_map_game_ids": blocked,
                        "partial": True,
                    }, shown, lost, instead, state.found, state.names, people, state.gone, state.damaged, not_made)
                return Opened({
                    **payload,
                    "partial": _dossier_has_unknowns(payload) or any(machine_read.values()) or elsewhere is not None,
                }, shown, lost, instead, state.found, state.names, people, state.gone, state.damaged, not_made)
        return Opened({
            "target_team": target_team,
            "meta_window_id": meta_window_id,
            **({"blocking_map_game_ids": ids} if (ids := sorted({*stale_map_game_ids, *lost})) else {}),
            "emergency_brief": {
                "strengths": [],
                "weaknesses": [],
                "tells": [],
                "ranked_counterplay": [],
                "veto_forecast": None,
                "unknowns": ["No completed evidence-backed dossier is available"],
            },
            "map_playbooks": [],
            "pattern_library": {"claims": [], "unknowns": ["No reviewed patterns available"]},
            "round_explorer": {"rounds": [], "unknowns": ["No reviewed rounds available"]},
            "machine_read_rounds": {"rounds": [], "unknowns": [], "read_again": []},
            "saved_elsewhere": elsewhere,
            "veto_forecast": None,
            "veto_trends": [],
            "unknowns": [*doubt, *lost.values(), *(
                    ["Every recording of this report was left out"] if state.left_out and not state.found.analyses else
                    [] if not_made or (state.gone or state.damaged) and not unpublished and not lost else
                    ["Analysis is incomplete or awaiting critical review"])] +
                (["Reviewed round evidence is unbound, altered, or no longer wholly live"] if (
                    unverified_round_evidence or any(text.endswith(f"{_EVIDENCE_LOST}.") for text in lost.values())) else []) +
                (["Source analysis is incomplete; not all Map Games are published", *unpublished] if unpublished else []) +
                (["An earlier saved copy of this report is not shown, because it counts a map twice"] if saved_twice else []),
            "partial": True,
        }, [], lost, {}, state.found, state.names, people, state.gone, state.damaged, not_made)

    def _reconciled_source_unknowns(
        self, map_game_ids: set[int], target_team: str, meta_window_id: str
    ) -> tuple[list[str], set[str]]:
        """The notices of the saved analyses, and those that only an analysis has which is not published yet."""

        with self.store.session() as session:
            games = list(session.scalars(select(MapGame).join(Series).join(Segment).where(MapGame.id.in_(map_game_ids))))
            owners = {(game.series.segment.source_id, game.metadata_json.get("signal_manifest_artifact_id")) for game in games}
            runs = list(session.scalars(select(StageRun).where(
                StageRun.stage_key.like("source:%"), StageRun.status == "completed",
                StageRun.output_artifact_id.is_not(None)).order_by(StageRun.id)))
            results = {row.source_id: (row.result_artifact_id, _published_analysis(session, row)) for row in session.scalars(
                select(SourcePublication).where(
                    SourcePublication.target_team == target_team.casefold(), SourcePublication.meta_window_id == meta_window_id))}
        # The report names the recording of a published result that cannot be read, so one more sentence says nothing new.
        named = {artifact_id for artifact_id, analysis in results.values() if not analysis}
        published = {source_id: row for source_id, row in results.items() if row[1]}
        served = {artifact_id for artifact_id, _analysis in published.values()}
        latest = {run.output_artifact_id: run.id for run in runs}
        unknowns = []
        not_published: set[str] = set()
        newest: dict[tuple[Any, Any], list[str]] = {}
        for run in runs:
            inputs = run.input_json or {}
            team, window, source = str(inputs.get("target_team", "")), inputs.get("meta_window_id"), None
            # A run that started without an event has none in its input, but its result has the one that the app found.
            if not window and self.recorded_context.report_team(team).casefold() == target_team.casefold():
                source = self._artifact_json(run.output_artifact_id, verify=True)
                team, window = target_team, source.get("meta_window_id") if isinstance(source, Mapping) else None
            if run.output_artifact_id not in served and (team.casefold() != target_team.casefold() or window != meta_window_id):
                continue
            source = source or self._artifact_json(run.output_artifact_id, verify=True)
            if not isinstance(source, Mapping):
                if run.output_artifact_id in named or self._nothing_lost_with(
                        run, {source_id for source_id, _manifest_id in owners} & published.keys()):
                    continue
                unknowns.append("A saved source result is unavailable or altered; companion notes may be incomplete")
                continue
            analysis = source.get("analysis") if isinstance(source, Mapping) else None
            if (not isinstance(analysis, Mapping) or
                    (source.get("source_id"), analysis.get("manifest_artifact_id")) not in owners):
                continue
            # The earlier report is served until a new analysis is published, so nothing of the new one belongs in it.
            if run.id > latest.get(published.get(source["source_id"], (None,))[0], run.id):
                not_published.update(row for row in analysis.get("unknowns") or () if isinstance(row, str))
                continue
            revision_id = analysis.get("companion_revision_artifact_id")
            revision = self._artifact_json(revision_id, verify=True) if type(revision_id) is int else None
            if revision_id is not None and not isinstance(revision, Mapping):
                unknowns.append("A saved companion revision is unavailable or altered; its notes are unverified")
            values = analysis.get("unknowns")
            if isinstance(values, list):
                values = [row for row in values if isinstance(row, str)]
                if analysis.get("review_status") == "reviewed":
                    # Every note of a person stays. Without the file that holds them, nothing tells them from the app's gaps.
                    unknowns.extend(revision.get("unknowns") or () if isinstance(revision, Mapping) else values)
                # A new analysis replaces the earlier one, so only its own gaps are still true.
                newest[source.get("source_id"), analysis["manifest_artifact_id"]] = values
        unknowns.extend(row for values in newest.values() for row in values)
        # What a published analysis says stays, also when a newer one says it too.
        kept = {str(row) for _artifact_id, analysis in published.values() for row in analysis.get("unknowns") or ()}
        return unknowns, not_published.difference(unknowns, kept)

    def _nothing_lost_with(self, run: StageRun, shown: set[int]) -> bool:
        """Whether an earlier result is gone, but every file with a person's notes on the recordings shown is there.

        Without the result, nothing says which recording it was of: another one can be at its place now."""

        if not shown or (self.artifacts.root / self.store.artifact(run.output_artifact_id).relative_path).exists():
            return False
        with self.store.session() as session:
            notes = [row.output_artifact_id for row in session.scalars(select(StageRun).where(
                StageRun.stage_key.in_(("reviewed_override_manifest", "reviewed_companion_revision")), StageRun.status == "completed"))
                if (row.input_json or {}).get("source_id") in shown]
        return all(self._artifact_json(artifact_id, verify=True) is not None for artifact_id in notes)

    def _dossier_evidence_resolves(self, payload: Mapping[str, Any]) -> bool:
        records = [
            *payload["emergency_brief"].get("strengths", []),
            *payload["emergency_brief"].get("weaknesses", []),
            *payload["emergency_brief"].get("tells", []),
            *payload["emergency_brief"].get("ranked_counterplay", []),
            *payload["pattern_library"].get("claims", []),
        ]
        for playbook in payload.get("map_playbooks", []):
            records.extend(playbook.get("claims", []))
            records.extend(playbook.get("ranked_counterplay", []))
            for key in (
                "setups",
                "site_pressure",
                "utility_usage",
                "mid_round_pivots",
                "reactions",
            ):
                records.extend(playbook.get(key, []))
            combat = playbook.get("combat_summary", {})
            records.extend(combat.get("ordinary_kills", []))
            records.extend(combat.get("spike_detonation_deaths", []))
        for round_ in payload.get("round_explorer", {}).get("rounds", []):
            if round_.get("outcome"):
                records.append(round_["outcome"])
            records.extend(round_.get("observations", []))
            records.extend(round_.get("reactions", []))
            records.extend(round_.get("pivots", []))
        try:
            evidence_ids = set()
            for record in records:
                for field in ("evidence_ids", "contradictory_evidence_ids"):
                    for evidence_id in record.get(field, []):
                        if not is_sha256(evidence_id):
                            return False
                        evidence_ids.add(evidence_id)
            return self.intact_evidence(evidence_ids) == evidence_ids
        except (AttributeError, TypeError, ValueError):
            return False

    def _has_unbound_round_evidence(self, payload: Mapping[str, Any]) -> bool:
        with self.store.session() as session:
            @cache
            def of_map(game_id: Any) -> tuple[Any, list[Any], list[GroundTruthCorrection], dict[str, list[SourceEvidence]]]:
                """One map with its live times, its corrections and the clips of its recording, read once for all its rounds."""

                game = session.get(MapGame, int(game_id)) if str(game_id).isdigit() else None
                if game is None:
                    return None, [], [], {}
                source, clips = game.series.segment.source, defaultdict(list)
                for binding, sha in session.execute(select(SourceEvidence, Artifact.sha256).join(Artifact).where(
                        SourceEvidence.source_id == source.id, SourceEvidence.source_sha256 == source.content_sha256)):
                    clips[sha].append(binding)
                return game, _effective_interval_rows(session, game.series.segment_id), list(session.scalars(
                    select(GroundTruthCorrection).where(GroundTruthCorrection.map_game_id == game.id).order_by(GroundTruthCorrection.id))), clips

            for round_ in payload.get("round_explorer", {}).get("rounds", []):
                game, intervals, corrections, clips = of_map(round_.get("recorded_as") or round_.get("map_game_id"))
                owned = [row for row in game.rounds if effective_replacement(corrections, target_type="rounds", target_id=row.id).get("number", row.number) == round_.get("round_number")] if game else []
                bounds = _round_clip_bounds(game.rounds, corrections, owned[0]) if len(owned) == 1 else None
                rows = list(round_.get("observations", []))
                if isinstance(round_.get("outcome"), Mapping):
                    rows.append(round_["outcome"])
                for row in rows:
                    for sha in row.get("evidence_ids", []):
                        timestamp = row.get("timestamp_ms")
                        if bounds is None or type(timestamp) is not int or not any(
                                _clip_certifies(binding, timestamp, owned[0].id, bounds, intervals) for binding in clips.get(sha, ())):
                            return True
        return False

    def _machine_read_part(
        self, target_team: str, meta_window_id: str, payload: Mapping[str, Any], left: Collection[int], withheld: Collection[int],
        people: SaidByPeople,
    ) -> MachineReadReport:
        reviewed = {int(row["map_game_id"]) for row in payload["round_explorer"]["rounds"]}
        with self.store.session() as session:
            return machine_read_report(
                session, self.recorded_context, target_team=target_team, meta_window_id=meta_window_id,
                reviewed_game_ids=reviewed, intact=self.intact_evidence, persons_notes=self._persons_notes,
                has_recording=self._has_recording, artifacts=self.artifacts,
                recording_names=_recording_names(session, target_team, meta_window_id), left_out=left, withheld=withheld,
                people=(people.maps, people.rounds),
            )

    def _official_playbooks(self, playbooks: list[dict[str, Any]], target_team: str, meta_window_id: str) -> list[dict[str, Any]]:
        with self.store.session() as session:
            unknown = {str(game.id) for game in report_scope_games(session, target_team, meta_window_id)
                       if is_unknown(game.series.external_id)}
        rows = [{**row, "map_games": [game_id for game_id in row["map_games"] if str(game_id) not in unknown]} for row in playbooks]
        return [row for row, before in zip(rows, playbooks) if row["map_games"] or not before["map_games"]]

    def _has_recording(self, source: Source) -> bool:
        try:
            return bool(recording_path(self.store, self.artifacts, source.locator, source.content_sha256))
        except (OSError, ValueError):
            return False

    def _persons_notes(self, analysis: Mapping[str, Any]) -> set[str] | None:
        """The notes in a saved analysis that a person wrote, or None when the file that holds them cannot be read."""

        if analysis.get("review_status") != "reviewed":
            return set()
        saved = [self._artifact_json(artifact_id, verify=True) for name in (
            "manifest_artifact_id", "companion_revision_artifact_id") if type(artifact_id := analysis.get(name)) is int]
        if not saved or not all(isinstance(row, Mapping) for row in saved):
            return None
        return {str(text) for row in saved for text in row.get("unknowns") or ()}

    def has_machine_read_rounds(self, map_game_ids: list[int]) -> bool:
        with self.store.session() as session:
            return any(
                (row or {}).get("machine_read")
                for row in session.scalars(select(Round.metadata_json).where(Round.map_game_id.in_(map_game_ids)))
            )

    @staticmethod
    def progressive(
        *,
        game_id: int,
        candidate: Any,
        target_team: str,
        meta_window_id: str,
        index_progress: Mapping[str, object],
    ) -> dict[str, Any]:
        official_map = candidate.official_map or "Unknown"
        payload = {
            "target_team": target_team,
            "meta_window_id": meta_window_id,
            "emergency_brief": {
                "strengths": [],
                "weaknesses": [],
                "tells": [],
                "ranked_counterplay": [],
                "veto_forecast": None,
                "unknowns": ["Deep analysis is still running"],
            },
            "map_playbooks": [
                {
                    "official_map": official_map,
                    "map_games": [str(game_id)],
                    "round_count": 0,
                    "setups": [],
                    "mid_round_pivots": [],
                    "utility_usage": [],
                    "site_pressure": [],
                    "reactions": [],
                    "combat_summary": {
                        "ordinary_kill_count": 0,
                        "spike_detonation_death_count": 0,
                        "scope": {"reviewed_round_count": 0, "complete_map_game": False},
                        "teams": [],
                        "players": [],
                        "ordinary_kills": [],
                        "spike_detonation_deaths": [],
                    },
                    "claims": [],
                    "ranked_counterplay": [],
                    "unknowns": ["Official Rounds or reviewed observations are not ready"],
                }
            ],
            "pattern_library": {"claims": [], "unknowns": ["Deep analysis is still running"]},
            "round_explorer": {"rounds": [], "unknowns": ["No reviewed Rounds are ready"]},
            "veto_forecast": None,
            "veto_trends": [],
            "unknowns": ["Progressive dossier; later Series continue indexing"],
            "source_index_progress": dict(index_progress),
        }
        return payload

    def build(
        self,
        sources: list[dict[str, Any]],
        *,
        target_team: str,
        meta_window_id: str,
        map_games: Iterable[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        analyses = [source["analysis"] for source in sources if isinstance(source.get("analysis"), Mapping)]
        # Two recordings of different matches can each have a veto, and that is no reason to refuse both.
        veto, _said = self._veto((("a recording", row.get("veto")) for row in reversed(analyses)), target_team, meta_window_id)
        known_map_games = tuple(map_games)
        payload = self._assemble(
            rounds_of(analyses), veto=veto, target_team=target_team, meta_window_id=meta_window_id,
            official_maps=[*(str(name) for row in analyses for name in row.get("official_maps", [])),
                           *(veto.rules.map_pool if veto is not None else ()),
                           *(str(row["official_map"]) for row in known_map_games)])
        list_map_games(payload, {row["id"]: row["official_map"] for row in known_map_games})
        payload["unknowns"] = list(dict.fromkeys(
            [*payload["unknowns"], *(str(text) for row in analyses for text in row.get("unknowns", []))]))
        return payload

    def _assemble(self, rounds: Sequence[ReviewedRound], *, veto: Any, target_team: str, meta_window_id: str,
                  official_maps: Iterable[str]) -> dict[str, Any]:
        # In the order of the round explorer. A claim made from another order is not the one that build_dossier checks it against,
        # and the times of two recordings overlap.
        rounds = sorted(rounds, key=lambda row: (row.context.observed_at_ms, row.context.ref))
        contexts = [row.context for row in rounds]
        seen = [tactical_observations(row.observations, end_ms=row.end_ms) for row in rounds]
        claims = derive_tactical_claims(
            (row for rows in seen for row in rows), contexts, meta_window_id=meta_window_id)
        return build_dossier(
            target_team=target_team,
            meta_window_id=meta_window_id,
            rounds=tuple(derive_round_tactics(row.context, rows, live_start_ms=row.live_start_ms, end_ms=row.end_ms)
                         for row, rows in zip(rounds, seen)),
            claims=claims,
            recommendations=rank_counterplay(claims),
            official_maps=tuple(dict.fromkeys(official_maps)),
            veto_forecast=veto,
            veto_trends=self.recorded_context.team_map_profiles(meta_window_id),
        ).to_dict()


def _as_said(row: ReviewedRound, official_map: str, opponent: str | None) -> ReviewedRound:
    """One round under the name and the opponent that a person gave its map, maybe in another recording."""

    context = row.context
    if opponent is not None and opponent.casefold() != context.opponent.casefold():
        # As in the recording where the opponent was corrected: no clip proves a result against another team.
        context = replace(context, opponent=opponent, evidence_ids=())
    if official_map != context.official_map:
        context = replace(context, official_map=official_map)
    return row if context is row.context else row.of(context)


def _touched(session: Any, corrections: Iterable[GroundTruthCorrection], rounds: Iterable[Round], intervals: Iterable[Any]) -> dict[int, int]:
    """The last correction of what is seen in each Round: its kills, its other events, its live time or a replay."""

    times = {row.id: row for row in intervals}
    spans = {row.id: (min(part.start_ms for part in own), max(part.end_ms for part in own)) for row in rounds
             if (own := [part for part in times.values() if part.round_id == row.id])}
    found: dict[int, int] = {}
    for row in sorted(corrections, key=lambda row: row.id):
        about: list[int] = []
        if row.target_type == "rounds" and row.replacement_json.keys() - {"winner", "side", "score_before", "score_after"}:
            about = [row.target_id]
        elif row.target_type == "state_intervals" and (part := times.get(row.target_id)):
            about = [part.round_id] if part.round_id else [
                round_id for round_id, (start_ms, end_ms) in spans.items() if part.start_ms < end_ms and start_ms < part.end_ms]
        elif row.target_type in ("detections", "observations"):
            seen = session.get(Detection if row.target_type == "detections" else Observation, row.target_id)
            detection = seen.detection if isinstance(seen, Observation) else seen
            about = [detection.raw_sample.state_interval.round_id] if detection is not None else []
        found.update(dict.fromkeys(about, row.id))
    return found


def can_run_again(store: WayfinderStore, artifacts: ArtifactStore, source: Source) -> bool:
    """Whether a person can add this recording again: it is at its own place, or on the web. The app's copy is not enough."""

    try:
        return recording_path(store, artifacts, source.locator, source.content_sha256) == source.locator
    except (OSError, ValueError):
        return False


def _what_is_wrong(session: Any, publication: SourcePublication) -> str | None:
    """Why the result of a finished analysis cannot be used. Nothing for one that is whole, but from before results were published."""

    path = result_file(session, publication)
    if path is None:
        return None
    try:
        return "damaged" if file_sha256(path) != session.get(Artifact, publication.result_artifact_id).sha256 else None
    except FileNotFoundError:
        return "gone"
    except OSError:
        return "damaged"


def _recording_names(session: Any, target_team: str, meta_window_id: str) -> dict[int, str]:
    """A name of its own for every recording of one report, by its source."""

    ids = {game.series.segment.source_id for game in report_scope_games(session, target_team, meta_window_id)}
    ids.update(session.scalars(select(SourcePublication.source_id).where(
        SourcePublication.target_team == target_team.casefold(), SourcePublication.meta_window_id == meta_window_id)))
    alike: dict[str, list[Source]] = {}
    for source in session.scalars(select(Source).where(Source.id.in_(ids)).order_by(Source.id)):
        web = source.locator.startswith(("http://", "https://"))
        alike.setdefault(source.locator if web else Path(source.locator).name, []).append(source)
    names = {}
    for name, sources in alike.items():
        folders = [Path(source.locator).parent.name for source in sources]
        for number, (source, folder) in enumerate(zip(sources, folders), 1):
            # Another file can take the place of an earlier one, and then the folder does not tell them apart.
            names[source.id] = (name if len(sources) == 1 else f"{folder}/{name}" if len(set(folders)) == len(folders)
                                else f"{name} (file {number} of {len(sources)} with this name)")
    return names


def _dossier_has_unknowns(payload: Mapping[str, Any]) -> bool:
    return bool(
        payload.get("unknowns")
        or payload.get("emergency_brief", {}).get("unknowns")
        or payload.get("pattern_library", {}).get("unknowns")
        or payload.get("round_explorer", {}).get("unknowns")
        or any(row.get("unknowns") for row in payload.get("map_playbooks", []))
    )


def _valid_dossier_payload(
    payload: Any, target_team: str, meta_window_id: str
) -> bool:
    if not isinstance(payload, Mapping):
        return False
    if str(payload.get("target_team", "")).casefold() != target_team.casefold():
        return False
    if payload.get("meta_window_id") != meta_window_id:
        return False
    brief = payload.get("emergency_brief")
    patterns = payload.get("pattern_library")
    rounds = payload.get("round_explorer")
    playbooks = payload.get("map_playbooks")
    veto_trends = payload.get("veto_trends")
    if not all(
        (
            isinstance(brief, Mapping),
            isinstance(patterns, Mapping),
            isinstance(rounds, Mapping),
            isinstance(playbooks, list),
            isinstance(veto_trends, list),
            isinstance(payload.get("unknowns"), list),
        )
    ):
        return False
    claim_groups = (
        brief.get("strengths"),
        brief.get("weaknesses"),
        brief.get("tells"),
        patterns.get("claims"),
    )
    recommendation_groups = (brief.get("ranked_counterplay"),)
    if not all(isinstance(rows, list) for rows in claim_groups + recommendation_groups):
        return False
    if not isinstance(brief.get("unknowns"), list) or not isinstance(
        patterns.get("unknowns"), list
    ):
        return False
    if not isinstance(rounds.get("rounds"), list) or not isinstance(
        rounds.get("unknowns"), list
    ):
        return False
    for row in rounds["rounds"]:
        if (not isinstance(row, Mapping)
                or isinstance(row.get("map_game_id"), bool)
                or not isinstance(row.get("map_game_id"), (str, int))
                or not str(row["map_game_id"])
                or isinstance(row.get("round_number"), bool)
                or not isinstance(row.get("round_number"), int)
                or row["round_number"] < 1):
            return False
    for playbook in playbooks:
        if not isinstance(playbook, Mapping):
            return False
        if not all(
            isinstance(playbook.get(key), list)
            for key in (
                "map_games",
                "setups",
                "mid_round_pivots",
                "utility_usage",
                "site_pressure",
                "reactions",
                "claims",
                "ranked_counterplay",
                "unknowns",
            )
        ):
            return False
        combat = playbook.get("combat_summary")
        if not isinstance(combat, Mapping) or not all(
            isinstance(combat.get(key), list)
            for key in ("teams", "players", "ordinary_kills", "spike_detonation_deaths")
        ):
            return False
        claim_groups += (playbook["claims"],)
        recommendation_groups += (playbook["ranked_counterplay"],)
    return all(_valid_claim(row) for rows in claim_groups for row in rows) and all(
        _valid_recommendation(row) for rows in recommendation_groups for row in rows
    )


def _project_dossier_evidence(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Withhold unsupported tactical claims and validate saved outcome claims."""
    result = deepcopy(payload)
    outcomes = {}
    duplicates = set()
    incomplete = False
    for row in result["round_explorer"]["rounds"]:
        if not isinstance(row, dict):
            continue
        ref = (str(row.get("map_game_id")), row.get("round_number"))
        value = row.get("outcome")
        expected = f"outcome:{ref[0]}:{ref[1]}"
        if (isinstance(value, dict) and value.get("id") == expected
                and isinstance(value.get("value"), str) and value["value"] in {"won", "lost"}
                and isinstance(value.get("evidence_ids"), list)
                and value["evidence_ids"] and all(is_sha256(x) for x in value["evidence_ids"])):
            if ref in outcomes or ref in duplicates:
                outcomes.pop(ref, None)
                duplicates.add(ref)
                row["outcome"] = None
                incomplete = True
            else:
                outcomes[ref] = value
        else:
            if "outcome" not in row or value is not None:
                incomplete = True
            row["outcome"] = None

    for row in result["round_explorer"]["rounds"]:
        if isinstance(row, dict) and (str(row.get("map_game_id")), row.get("round_number")) in duplicates:
            row["outcome"] = None

    contexts = []
    try:
        for row in result["round_explorer"]["rounds"]:
            outcome = row.get("outcome")
            contexts.append(RoundContext(
                meta_window_id=str(row["meta_window_id"]), map_game_id=str(row["map_game_id"]),
                round_number=row["round_number"], observed_at_ms=outcome["timestamp_ms"] if outcome else row["end_ms"],
                official_map=row["official_map"], target_team=row["target_team"], opponent=row["opponent"],
                side=row["side"], composition=tuple(row.get("composition", ())),
                roster_revision=row["roster_revision"], won=(outcome["value"] == "won") if outcome else None,
                evidence_ids=tuple(outcome["evidence_ids"]) if outcome else (),
            ))
        expected = {row.id: row.to_dict() for row in _outcome_claims(contexts, result["meta_window_id"])}
    except (KeyError, TypeError, ValueError):
        expected = {}

    removed = set()
    def keep(claim: Mapping[str, Any]) -> bool:
        nonlocal incomplete
        ids = claim["supporting_observation_ids"]
        if claim.get("claim_type") not in {"strength", "weakness"} or not ids or any(not isinstance(item, str) or not item.startswith("outcome:") for item in ids):
            removed.add(claim["id"])
            return False
        refs = claim["supporting_rounds"]
        selected = [outcomes.get((str(ref.get("map_game_id")), ref.get("round_number"))) for ref in refs if isinstance(ref, Mapping)]
        details = claim.get("details")
        valid = (expected.get(claim["id"]) == claim and len(selected) == len(refs) and bool(selected) and all(selected)
                 and isinstance(details, Mapping)
                 and set(ids) == {row["id"] for row in selected}
                 and set(claim["evidence_ids"]) == {item for row in selected for item in row["evidence_ids"]}
                 and all(row["value"] == details.get("outcome") for row in selected))
        if not valid:
            removed.add(claim["id"])
            incomplete = True
        return valid

    brief = result["emergency_brief"]
    groups = [(brief, key) for key in ("strengths", "weaknesses", "tells")]
    groups += [(result["pattern_library"], "claims")]
    groups += [(row, "claims") for row in result["map_playbooks"]]
    for container, key in groups:
        if key == "tells" or container is result["pattern_library"]:
            container[key] = []
        else:
            expected_type = {"strengths": "strength", "weaknesses": "weakness"}.get(key)
            container[key] = [claim for claim in container[key]
                              if (expected_type is None or claim.get("claim_type") == expected_type)
                              and (key != "claims" or (isinstance(container.get("official_map"), str) and bool(container["official_map"]) and isinstance(claim.get("scope"), Mapping) and claim["scope"].get("official_map") == container["official_map"]))
                              and keep(claim)]
    for container in [brief, *result["map_playbooks"]]:
        if container["ranked_counterplay"]:
            container["ranked_counterplay"] = []
        else:
            container["ranked_counterplay"] = [row for row in container["ranked_counterplay"] if row["inference_id"] not in removed]
    if incomplete:
        result["unknowns"].append("Some saved round outcomes lack linked evidence; reprocess the source to refresh them")
    warning = "Tactical tendencies and counterplay are unavailable until per-kind Round coverage is reviewed"
    outdated = {"no repeated pattern supports counterplay", "no evidence-backed tells", "no evidence-backed counterplay",
                "no evidence-backed patterns in this Meta Window", "no evidence-backed map tendencies",
                "no repeated map pattern supports counterplay"}
    if not result["round_explorer"]["rounds"]:
        # Older saved reports say this as if somebody had looked.
        as_found = ("no evidence-backed strengths", "no evidence-backed weaknesses")
        if any(row in as_found for row in brief["unknowns"]):
            brief["unknowns"] = [STRENGTHS_NOT_CHECKED, *(row for row in brief["unknowns"] if row not in as_found)]
    for container in [result, brief, result["pattern_library"], *result["map_playbooks"]]:
        container["unknowns"] = [row for row in container["unknowns"] if not isinstance(row, str) or row not in outdated]
        if not any(isinstance(row, str) and "per-kind Round coverage" in row for row in container["unknowns"]):
            container["unknowns"].append(warning)
    return result


def _valid_claim(value: Any) -> bool:
    return _valid_evidence_record(value, "inference") and isinstance(
        value.get("label"), str
    )


def _valid_recommendation(value: Any) -> bool:
    return _valid_evidence_record(value, "recommendation") and all(
        isinstance(value.get(key), str) and value[key]
        for key in ("inference_id", "trigger", "proposed_response", "expected_tradeoff")
    )


def _valid_evidence_record(value: Any, record_type: str) -> bool:
    if not isinstance(value, Mapping) or value.get("record_type") != record_type:
        return False
    if not isinstance(value.get("id"), str) or not value["id"]:
        return False
    if not all(
        isinstance(value.get(key), list)
        for key in (
            "supporting_observation_ids",
            "evidence_ids",
            "supporting_rounds",
            "contradictory_evidence_ids",
            "unknowns",
        )
    ):
        return False
    if any(not isinstance(item, str) or not item for key in ("supporting_observation_ids", "evidence_ids", "contradictory_evidence_ids") for item in value[key]):
        return False
    if any(not isinstance(ref, Mapping) or isinstance(ref.get("map_game_id"), bool)
           or not isinstance(ref.get("map_game_id"), (str, int)) or not str(ref["map_game_id"])
           or isinstance(ref.get("round_number"), bool) or not isinstance(ref.get("round_number"), int)
           or ref["round_number"] < 1 for ref in value["supporting_rounds"]):
        return False
    confidence = value.get("confidence")
    return (
        isinstance(value.get("sample_size"), int)
        and not isinstance(value["sample_size"], bool)
        and value["sample_size"] > 0
        and isinstance(value.get("denominator"), int)
        and not isinstance(value["denominator"], bool)
        and value["denominator"] > 0
        and isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and 0 <= confidence <= 1
        and bool(value["supporting_observation_ids"])
        and bool(value["evidence_ids"])
    )


def dossier_map_game_ids(payload: Mapping[str, Any]) -> list[int]:
    values = []
    for playbook in payload.get("map_playbooks", []):
        values.extend(playbook.get("map_games", []))
    values.extend(
        row.get("map_game_id") for row in payload["round_explorer"].get("rounds", [])
    )
    return sorted(
        {
            int(value)
            for value in values
            if (isinstance(value, int) and not isinstance(value, bool))
            or (isinstance(value, str) and value.isdigit())
        }
    )
