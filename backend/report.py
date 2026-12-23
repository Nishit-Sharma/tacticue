"""The report of one team in one Meta Window: building it, checking a saved one, and opening the newest that still holds."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

from sqlalchemy import select

from wayfinder.analysis import (
    AnalysisObservation,
    RoundContext,
    build_dossier,
    derive_round_tactics,
    derive_tactical_claims,
    rank_counterplay,
    tactical_observations,
)
from wayfinder.analysis.dossier import STRENGTHS_NOT_CHECKED
from wayfinder.analysis.tactics import _outcome_claims
from wayfinder.artifacts import ArtifactStore, is_sha256
from wayfinder.corrections import effective_replacement
from wayfinder.domain import (
    Artifact,
    GroundTruthCorrection,
    MapGame,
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
    ReviewService,
    _clip_certifies,
    _effective_interval_rows,
    _published_analysis,
    _round_clip_bounds,
    games_of_teams,
    report_publication,
    report_scope_games,
)
from wayfinder.reviewed_manifest import collapse_repeated_observations, reviewed_veto
from wayfinder.store import WayfinderStore
from wayfinder.unknown_match import is_unknown
from backend.machine_read import MachineReadReport, machine_read_report
from backend.recompute import list_map_games


# Checking a clip reads the whole file, which is mostly waiting for the disk.
_HASH_WORKERS = 8


@dataclass(frozen=True)
class Report:
    """Builds and opens reports. The app's workflow gives it the two ways to read a saved file."""

    store: WayfinderStore
    artifacts: ArtifactStore
    recorded_context: RecordedContext
    evidence_artifact: Callable[[str], tuple[Path, str]]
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

    def _publication_state(self, target_team: str, meta_window_id: str) -> tuple[set[int], tuple, list[str]]:
        """Published Map Games of one report, a version of that answer, and a note per recording it leaves out."""
        with self.store.session() as session:
            published, missing = report_publication(session, target_team, meta_window_id)
            version = tuple(session.execute(select(SourcePublication.id, SourcePublication.status,
                SourcePublication.result_artifact_id).where(SourcePublication.target_team == target_team.casefold(),
                SourcePublication.meta_window_id == meta_window_id).order_by(SourcePublication.id)).tuples())
            names = _recording_names(session, target_team, meta_window_id)
            unpublished = [f"Recording {names[source.id]} is unknown: its analysis is incomplete or unverified"
                           for source in missing]
        return published, version, unpublished

    def _reports(self, runs: list[StageRun], target_team: str, meta_window_id: str,
                 published: set[int]) -> Iterator[tuple[StageRun, dict[str, Any], list[int]]]:
        """Saved reports, newest first. One that covers only published Map Games comes before any other."""
        for verified in (True, False):
            for run in runs:
                payload = self._artifact_json(run.output_artifact_id, verify=True)
                if not _valid_dossier_payload(payload, target_team, meta_window_id):
                    continue
                map_game_ids = dossier_map_game_ids(payload)
                if (bool(map_game_ids) and published.issuperset(map_game_ids)) == verified:
                    yield run, payload, map_game_ids

    def dossier(self, *, target_team: str, meta_window_id: str) -> dict[str, Any]:
        # A team without an official match does not have to be one of the recorded teams.
        doubt = [text] if meta_window_id not in NO_MATCH_WINDOWS and (text := self.recorded_context.team_doubt(target_team)) else []
        target_team = self.recorded_context.report_team(target_team)
        elsewhere = (f"Some work for this team and Meta Window is saved under another name of the team: {names}. "
                     "This version does not open it, and nothing in it was changed."
                     if (names := self.other_spellings(target_team, meta_window_id)) else None)
        published, publication_version, unpublished = self._publication_state(target_team, meta_window_id)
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
        stale_map_game_ids = set()
        unverified_round_evidence = False
        runs = [run for run in runs if run.output_artifact_id is not None
                and str((run.input_json or {}).get("target_team", "")).casefold() == target_team.casefold()
                and (run.input_json or {}).get("meta_window_id") == meta_window_id]
        for run, payload, map_game_ids in self._reports(runs, target_team, meta_window_id, published):
            if stale_map_game_ids and not stale_map_game_ids.issubset(map_game_ids):
                continue
            scope_ids = {*map_game_ids, *published}
            corrected = {row.map_game_id: row.id for row in self.store.report_corrections(scope_ids)}
            revision = (run.input_json or {}).get("correction_id")
            if corrected and (type(revision) is not int or revision < max(corrected.values())
                              or not corrected.keys() <= set(map_game_ids)):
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
                with self.store.session() as session:
                    existing_ids = list(session.scalars(
                        select(MapGame.id).where(MapGame.id.in_(map_game_ids))
                    )) if map_game_ids else []
                try:
                    readiness = {
                        row.map_game_id: row
                        for row in ReviewService(self.store, self.artifacts).readiness_many(existing_ids)
                    }
                except ValueError:
                    readiness = {}
                blocked = [
                    map_game_id for map_game_id in map_game_ids
                    if map_game_id not in readiness or not readiness[map_game_id].ready
                ]
                unsafe = [map_game_id for map_game_id in blocked if map_game_id not in readiness
                    or readiness[map_game_id].blocking_review_item_keys or readiness[map_game_id].stale_stage_keys]
                final_correction = max((row.id for row in self.store.report_corrections(scope_ids)), default=None)
                machine_read, said_as, reviewed_labels = self._machine_read_part(target_team, meta_window_id, payload)
                source_unknowns, unfinished = self._reconciled_source_unknowns(scope_ids, target_team, meta_window_id)
                _, final_version, final_unpublished = self._publication_state(target_team, meta_window_id)
                unpublished = list(dict.fromkeys([*unpublished, *final_unpublished]))
                pending_publication = bool(unpublished) or publication_version != final_version
                if final_correction and (type(revision) is not int or revision < final_correction or unsafe):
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
                    if label := reviewed_labels.get(int(row["map_game_id"])):
                        row["map_label"] = label
                if any(row.id == meta_window_id for row in self.recorded_context.windows):
                    # A recording can get its match, or another one, after this report was saved.
                    payload["veto_trends"] = [
                        row.to_dict() for row in self.recorded_context.team_map_profiles(meta_window_id)]
                payload["saved_elsewhere"] = elsewhere
                payload["unknowns"] = list(dict.fromkeys([
                    *(shown for text in (*payload["unknowns"], *source_unknowns) if text not in unfinished
                      for shown in said_as.get(text, (text,))),
                    *(["Source analysis is incomplete; not all Map Games are published"] if pending_publication else []),
                    *unpublished,
                    *(doubt if not payload["round_explorer"]["rounds"] else []),
                ]))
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
                    return {
                        **payload,
                        "unknowns": list(dict.fromkeys(unknowns)),
                        "blocking_map_game_ids": blocked,
                        "partial": True,
                    }
                return {
                    **payload,
                    "partial": _dossier_has_unknowns(payload) or any(machine_read.values()) or elsewhere is not None,
                }
        return {
            "target_team": target_team,
            "meta_window_id": meta_window_id,
            **({"blocking_map_game_ids": sorted(stale_map_game_ids)} if stale_map_game_ids else {}),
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
            "unknowns": [*doubt, "Analysis is incomplete or awaiting critical review"] +
                (["Reviewed round evidence is unbound, altered, or no longer wholly live"] if unverified_round_evidence else []) +
                (["Source analysis is incomplete; not all Map Games are published", *unpublished] if unpublished else []),
            "partial": True,
        }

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
            published = {row.source_id: (row.result_artifact_id, analysis) for row in session.scalars(select(SourcePublication).where(
                SourcePublication.target_team == target_team.casefold(), SourcePublication.meta_window_id == meta_window_id))
                if (analysis := _published_analysis(session, row))}
        served = {artifact_id for artifact_id, _analysis in published.values()}
        latest = {run.output_artifact_id: run.id for run in runs}
        unknowns = []
        unfinished: set[str] = set()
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
                unknowns.append("A saved source result is unavailable or altered; companion notes may be incomplete")
                continue
            analysis = source.get("analysis") if isinstance(source, Mapping) else None
            if (not isinstance(analysis, Mapping) or
                    (source.get("source_id"), analysis.get("manifest_artifact_id")) not in owners):
                continue
            # The earlier report is served until a new analysis is published, so nothing of the new one belongs in it.
            if run.id > latest.get(published.get(source["source_id"], (None,))[0], run.id):
                unfinished.update(row for row in analysis.get("unknowns") or () if isinstance(row, str))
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
        return unknowns, unfinished.difference(unknowns, kept)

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
            for evidence_id in evidence_ids:
                self.evidence_artifact(evidence_id)
        except (AttributeError, TypeError, ValueError):
            return False
        return True

    def _has_unbound_round_evidence(self, payload: Mapping[str, Any]) -> bool:
        with self.store.session() as session:
            for round_ in payload.get("round_explorer", {}).get("rounds", []):
                game_id = round_.get("map_game_id")
                game = session.get(MapGame, int(game_id)) if str(game_id).isdigit() else None
                intervals = _effective_interval_rows(session, game.series.segment_id) if game else []
                corrections = list(session.scalars(select(GroundTruthCorrection).where(
                    GroundTruthCorrection.map_game_id == game.id).order_by(GroundTruthCorrection.id))) if game else []
                owned = [row for row in game.rounds if effective_replacement(corrections, target_type="rounds", target_id=row.id).get("number", row.number) == round_.get("round_number")] if game else []
                bounds = _round_clip_bounds(game.rounds, corrections, owned[0]) if len(owned) == 1 else None
                rows = list(round_.get("observations", []))
                if isinstance(round_.get("outcome"), Mapping):
                    rows.append(round_["outcome"])
                for row in rows:
                    for sha in row.get("evidence_ids", []):
                        timestamp = row.get("timestamp_ms")
                        bindings = list(session.scalars(select(SourceEvidence).join(Artifact).where(
                            SourceEvidence.source_id == game.series.segment.source_id,
                            SourceEvidence.source_sha256 == game.series.segment.source.content_sha256,
                            Artifact.sha256 == sha))) if game else []
                        if bounds is None or type(timestamp) is not int or not any(
                                _clip_certifies(binding, timestamp, owned[0].id, bounds, intervals) for binding in bindings):
                            return True
        return False

    def _intact_evidence(self, sha256s: set[str]) -> set[str]:
        def intact(sha256: str) -> bool:
            try:
                self.evidence_artifact(sha256)
            except ValueError:
                return False
            return True

        with ThreadPoolExecutor(_HASH_WORKERS) as pool:
            return {sha256 for sha256, valid in zip(sha256s, pool.map(intact, sha256s)) if valid}

    def _machine_read_part(
        self, target_team: str, meta_window_id: str, payload: Mapping[str, Any]
    ) -> MachineReadReport:
        reviewed = {int(row["map_game_id"]) for row in payload["round_explorer"]["rounds"]}
        with self.store.session() as session:
            return machine_read_report(
                session, self.recorded_context, target_team=target_team, meta_window_id=meta_window_id,
                reviewed_game_ids=reviewed, intact=self._intact_evidence, persons_notes=self._persons_notes,
                has_recording=self._has_recording, artifacts=self.artifacts,
                recording_names=_recording_names(session, target_team, meta_window_id),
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
        contexts = []
        contexts_by_key: dict[tuple[str, int], RoundContext] = {}
        bounds: dict[tuple[str, int], tuple[int, int]] = {}
        observations = []
        official_maps = []
        veto_inputs = []
        unknowns = []
        for source in sources:
            analysis = source.get("analysis")
            if not isinstance(analysis, Mapping):
                continue
            unknowns.extend(str(row) for row in analysis.get("unknowns", []))
            official_maps.extend(str(row) for row in analysis.get("official_maps", []))
            if analysis.get("veto") is not None:
                veto_inputs.append({"veto": analysis["veto"]})
            context_index: dict[tuple[str, int], RoundContext] = {}
            for row in analysis.get("rounds", []):
                if not isinstance(row, Mapping) or not isinstance(row.get("context"), Mapping):
                    continue
                value = dict(row["context"])
                for field in ("composition", "evidence_ids", "players"):
                    value[field] = tuple(value.get(field, []))
                context = RoundContext(**value)
                key = (context.map_game_id, context.round_number)
                context_bounds = (int(row["live_start_ms"]), int(row["end_ms"]))
                previous = contexts_by_key.get(key)
                if previous is not None:
                    if previous != context or bounds[key] != context_bounds:
                        raise ContractError(
                            "repeated canonical Round context disagrees across sources"
                        )
                    context_index[key] = previous
                    continue
                contexts.append(context)
                contexts_by_key[key] = context
                context_index[key] = context
                bounds[key] = context_bounds
            for row in analysis.get("observations", []):
                if not isinstance(row, Mapping):
                    continue
                key = (str(row.get("map_game_id", "")), int(row.get("round_number", 0)))
                context = context_index.get(key)
                if context is None:
                    continue
                observations.append(
                    AnalysisObservation(
                        id=str(row["id"]),
                        local_id=row.get("local_id"),
                        context=context,
                        timestamp_ms=int(row["timestamp_ms"]),
                        kind=str(row["kind"]),
                        value=str(row["value"]),
                        evidence_ids=tuple(row["evidence_ids"]),
                        location=row.get("location"),
                        player=row.get("player"),
                        team_role=str(row["team_role"]),
                        attributes=dict(row.get("attributes", {})),
                        reviewed=bool(row.get("reviewed")),
                    )
                )
        observations = [
            row for row in collapse_repeated_observations(observations) if row.reviewed
        ]
        tactical_inputs = [
            (
                context,
                tactical_observations(
                    (row for row in observations if row.context == context),
                    end_ms=bounds[(context.map_game_id, context.round_number)][1],
                ),
            )
            for context in contexts
        ]
        tactical_rounds = tuple(
            derive_round_tactics(
                context,
                rows,
                live_start_ms=bounds[(context.map_game_id, context.round_number)][0],
                end_ms=bounds[(context.map_game_id, context.round_number)][1],
            )
            for context, rows in tactical_inputs
        )
        claims = derive_tactical_claims(
            (row for _context, rows in tactical_inputs for row in rows),
            contexts,
            meta_window_id=meta_window_id,
        )
        recommendations = rank_counterplay(claims)
        veto = reviewed_veto(
            veto_inputs,
            meta_window_id=meta_window_id,
            target_team=target_team,
            resolve=self.recorded_context.report_team,
        )
        if veto is not None:
            official_maps.extend(veto.rules.map_pool)
        known_map_games = tuple(map_games)
        official_maps.extend(str(row["official_map"]) for row in known_map_games)
        payload = build_dossier(
            target_team=target_team,
            meta_window_id=meta_window_id,
            rounds=tactical_rounds,
            claims=claims,
            recommendations=recommendations,
            official_maps=tuple(dict.fromkeys(official_maps)),
            veto_forecast=veto,
            veto_trends=self.recorded_context.team_map_profiles(meta_window_id),
        ).to_dict()
        list_map_games(payload, {row["id"]: row["official_map"] for row in known_map_games})
        payload["unknowns"] = list(dict.fromkeys(payload["unknowns"] + unknowns))
        return payload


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
