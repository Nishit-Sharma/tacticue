from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, NamedTuple

from sqlalchemy import select
from sqlalchemy.orm import contains_eager, joinedload, selectinload

from .artifacts import ArtifactReference, ArtifactStore, file_sha256, is_sha256

from .domain import (
    Artifact,
    Detection,
    GroundTruthCorrection,
    MapGame,
    Observation,
    RawSample,
    Round,
    Series,
    Source,
    SourceEvidence,
    SourcePublication,
    StageRun,
    StateInterval,
)
from .extraction.contract import CoverageState
from .extraction.vision import NO_READER_REASONS
from .pipeline import downstream_stages_for_correction, recompute_keys
from .review_text import CHECK_FIRST, NOT_COUNTED, UNKNOWN_STRETCH, UPDATES_THE_REPORT, coverage_text, map_not_finished, plain, plain_row
from .stage_input import StageInput
from .store import WayfinderStore
from .corrections import (
    correction_policy,
    effective_correction_leaves,
    effective_replacement,
    replacement_for_revision,
)


RESULT_REPLACED = ("This map was analyzed again after you opened this page, so your correction was not saved. "
                   "Copy what you wrote, reload the page and check the new result.")


@dataclass(frozen=True)
class ReviewItem:
    key: str
    map_game_id: int
    round_id: int | None
    kind: str
    code: str
    message: str
    start_ms: int | None
    end_ms: int | None
    critical: bool
    resolved_by_correction_id: int | None = None
    correction_kind: str | None = None
    target_id: int | None = None
    source_evidence: tuple[dict[str, Any], ...] = ()
    competing_facts: tuple[dict[str, Any], ...] = ()
    effect: str | None = None
    # Why no correction to this item can be saved.
    not_correctable: str | None = None
    round_number: int | None = None
    # How many frames an item about unreadable frames covers.
    frame_count: int | None = None
    # Every key that names this item: its own, and that of the detection joined into a kill.
    keys: tuple[str, ...] = ()
    # The item of the detection that a kill was made from.
    detection_key: str | None = None
    # What was already decided about the detection this was made from, and what the report does with it.
    note: str | None = None
    # Names the result that this item is from. A correction gives it back, so that it never lands on another one.
    shown_result: str | None = None

    @property
    def resolved(self) -> bool:
        return self.resolved_by_correction_id is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "map_game_id": self.map_game_id,
            "round_id": self.round_id,
            "kind": self.kind,
            "code": self.code,
            "message": self.message,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "critical": self.critical,
            "resolved": self.resolved,
            "resolved_by_correction_id": self.resolved_by_correction_id,
            "correction_kind": self.correction_kind,
            "target_id": self.target_id,
            "source_evidence": list(self.source_evidence),
            "competing_facts": list(self.competing_facts),
            "effect": self.effect,
            "not_correctable": self.not_correctable,
            "round_number": self.round_number,
            "frame_count": self.frame_count,
            "keys": list(self.keys or (self.key,)),
            "note": self.note,
            "shown_result": self.shown_result,
        }


@dataclass(frozen=True)
class MapGameReadiness:
    map_game_id: int
    ready: bool
    blocking_review_item_keys: tuple[str, ...]
    stale_stage_keys: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_game_id": self.map_game_id,
            "ready": self.ready,
            "blocking_review_item_keys": list(self.blocking_review_item_keys),
            "stale_stage_keys": list(self.stale_stage_keys),
        }


class ReviewService:
    def __init__(self, store: WayfinderStore, artifacts: ArtifactStore | None = None):
        self.store = store
        self.artifacts = artifacts

    def review_items(
        self, *, map_game_id: int | None = None, include_resolved: bool = False
    ) -> list[ReviewItem]:
        """One item for each saved row that a correction can name."""
        return [item for item in self._all_items(map_game_id) if include_resolved or not item.resolved]

    def review_list(
        self, *, map_game_id: int | None = None, include_resolved: bool = False
    ) -> list[ReviewItem]:
        """What a person goes through: the review items with each kill once."""
        # Joined before the resolved ones are left out, so a decided kill does not come back as its detection.
        return [item for item in _join_kills(self._all_items(map_game_id)) if include_resolved or not item.resolved]

    def _all_items(self, map_game_id: int | None) -> list[ReviewItem]:
        with self.store.session() as session:
            return _review_items(session, *_review_scope(
                session, [map_game_id] if map_game_id is not None else None))

    def validate_round_evidence(self, map_game_ids: Iterable[int]) -> None:
        with self.store.session() as session:
            for game in session.scalars(select(MapGame).where(MapGame.id.in_(set(map_game_ids)))):
                _validate_reviewed_rounds(session, game, list(session.scalars(select(GroundTruthCorrection).where(
                    GroundTruthCorrection.map_game_id == game.id).order_by(GroundTruthCorrection.id))), self.artifacts)

    def apply_correction(
        self,
        *,
        correction_kind: str,
        map_game_id: int,
        target_id: int,
        replacement: Mapping[str, Any],
        reason: str,
        author: str,
        review_item_key: str | None = None,
        supersedes_id: int | None = None,
        shown_result: str | None = None,
    ) -> GroundTruthCorrection:
        """shown_result is the one of the review item that the person saw. A replaced result is not corrected."""
        target_type = correction_policy(correction_kind).target_type
        if not reason.strip() or not author.strip():
            raise ValueError("correction reason and author are required")
        replacement_json = dict(replacement)
        _validate_replacement(correction_kind, replacement_json)

        if shown_result is not None:
            with self.store.session() as session:
                try:
                    _load_target(session, "map_games", map_game_id)
                    _load_target(session, target_type, target_id)
                except ValueError:
                    raise ValueError(RESULT_REPLACED) from None

        def validate_locked(session: Any) -> None:
            game = session.get(MapGame, map_game_id)
            if game is None:
                raise ValueError(f"map game {map_game_id} does not exist")
            scope = report_scope_games(session, game.series.target_team, game.metadata_json.get("meta_window_id"))
            published = published_maps(session, [game, *scope])
            if game.id not in published:
                raise ValueError("source publication is incomplete; correction is not yet available")
            built_from = session.get(StageRun, published[game.id].get("vision_detections", 0))
            if ((built_from.input_json if built_from else {}).get("rounds_revision", 0)
                    != (game.metadata_json.get("machine_state") or {}).get("revision", 0)):
                raise ValueError("This map is being analyzed again. Correct it when that analysis has finished.")
            if shown_result is not None and shown_result != _result_name(game, published[game.id]):
                raise ValueError(RESULT_REPLACED)
            target = _load_target(session, target_type, target_id)
            _validate_scope(session, game, target_type, target)
            corrections = list(session.scalars(select(GroundTruthCorrection).where(
                GroundTruthCorrection.map_game_id == map_game_id).order_by(GroundTruthCorrection.id)))
            # The first correction settles which extraction every rerun must repeat. One of a reading does not.
            if all(row.correction_kind == "reading" for row in corrections) or correction_kind in {"detection", "observation"}:
                extraction = published_extraction(published[game.id], session.scalars(
                    select(StageRun).where(StageRun.map_game_id == game.id).order_by(StageRun.id)))
                if correction_kind in {"detection", "observation"} and not _extracted_by(
                        extraction, [target if correction_kind == "detection" else target.detection]):
                    raise ValueError("this detection is not part of the published analysis; "
                                     "reload the review page and review the detection shown there")
            # Recomputation reads every corrected Map Game in the report, so none may be ambiguous.
            for scoped in scope:
                if scoped.id in published and (scoped.id == game.id or self.store.report_corrections([scoped.id])):
                    tactical_baseline(session, scoped)
            reviewed_replacement = replacement_for_revision(
                corrections, supersedes_id=supersedes_id, replacement=replacement_json)
            if review_item_key is not None:
                review_item = next((item for item in _review_items(session, *_review_scope(session, [map_game_id]))
                                    if item.key == review_item_key), None)
                if review_item is None:
                    raise ValueError("this review item is no longer open for this Map Game; reload the review page")
                if not _matches_review_fact(review_item, correction_kind, target_id, reviewed_replacement):
                    raise ValueError("correction does not match a supported fact for the review item")
            if (correction_kind == "round_observations" and any(
                    isinstance(row, Mapping) and row.get("kind") == "spike_plant" and row.get("team_role") == "unknown"
                    for row in replacement_json.get("observations", []))
                    and _has_objective_vision_corrections(session, corrections, round_ids={target.id})):
                raise ValueError("reviewed plant needs manual reconciliation with existing vision corrections")
            if correction_kind in {"detection", "observation"} and replacement_json.get("decision") in {"accept", "edit"}:
                detection = target if correction_kind == "detection" else target.detection
                round_id = detection.raw_sample.state_interval.round_id
                effective_round = effective_replacement(corrections, target_type="rounds", target_id=round_id)
                has_reviewed_plant = any(isinstance(row, Mapping) and row.get("kind") == "spike_plant"
                    and row.get("team_role") == "unknown" and isinstance(row.get("attributes"), Mapping)
                    and row["attributes"].get("reviewed_label_objective") == "plant"
                    for row in effective_round.get("observations", []))
                effective_edit = {**effective_replacement(corrections, target_type=target_type, target_id=target_id), **replacement_json}
                if effective_edit.get("decision") == "accept":
                    effective_edit = {}
                if has_reviewed_plant and _is_objective_vision_fact(target, detection, effective_edit):
                    raise ValueError("objective vision correction needs manual reconciliation with the reviewed plant")
            _validate_values(correction_kind, target, replacement_json,
                effective_replacement(corrections, target_type=target_type, target_id=target_id),
                session=session, game=game, artifacts=self.artifacts)

        def validate(session: Any) -> None:
            try:
                validate_locked(session)
            except (AttributeError, KeyError, TypeError) as error:
                # A list where a word belongs, for example. The checks above expect the right kind of value.
                raise ValueError("A value of this correction is of the wrong kind for its field.") from error

        return self.store.apply_correction(
            correction_kind=correction_kind,
            map_game_id=map_game_id,
            target_type=target_type,
            target_id=target_id,
            replacement_json=replacement_json,
            reason=reason.strip(),
            reviewer=author.strip(),
            stale_stage_keys=downstream_stages_for_correction(correction_kind),
            review_item_key=review_item_key,
            supersedes_id=supersedes_id,
            validate=validate,
        )

    def corrections(self, map_game_id: int) -> list[dict[str, Any]]:
        """Those of the Review page. The report itself shows the ones of a round that the app read."""

        with self.store.session() as session:
            if session.get(MapGame, map_game_id) is None:
                raise ValueError(f"map game {map_game_id} does not exist")
        rows = self.store.report_corrections([map_game_id])
        return [self.correction_dict(row) for row in rows]

    def correction_dict(self, correction: GroundTruthCorrection) -> dict[str, Any]:
        with self.store.session() as session:
            target = _load_target(session, correction.target_type, correction.target_id)
            original = _original_value(correction.target_type, target)
        return {
            "id": correction.id,
            "correction_kind": correction.correction_kind,
            "map_game_id": correction.map_game_id,
            "target_type": correction.target_type,
            "target_id": correction.target_id,
            "original": original,
            "replacement": correction.replacement_json,
            "reason": correction.reason,
            "author": correction.reviewer,
            "created_at_ms": correction.created_at_ms,
            "review_item_key": correction.review_item_key,
            "supersedes_id": correction.supersedes_id,
            "stale_stage_keys": correction.stale_stage_keys,
            "recompute_keys": list(
                recompute_keys(correction.map_game_id, correction.correction_kind)
                if correction.map_game_id is not None
                else ()
            ),
        }

    def readiness(self, map_game_id: int) -> MapGameReadiness:
        return self.readiness_many([map_game_id])[0]

    def readiness_many(
        self, map_game_ids: Iterable[int] | None = None
    ) -> list[MapGameReadiness]:
        with self.store.session() as session:
            games, runs, corrections = _review_scope(session, map_game_ids)
            if not games:
                return []
            blocking = defaultdict(list)
            published = published_maps(session, games)
            for game in games:
                if game.id not in published:
                    blocking[game.id].append("source_publication_pending")
                try:
                    tactical_baseline(session, game, [run for run in runs if run.map_game_id == game.id])
                except ValueError:
                    blocking[game.id].append("tactical_baseline_ambiguous")
                owned = [row for row in corrections if row.map_game_id == game.id]
                try:
                    _validate_reviewed_rounds(session, game, owned, self.artifacts)
                    _validate_accepted_vision_clips(session, owned, self.artifacts)
                except ValueError:
                    blocking[game.id].append("correction_evidence_unverified")
            for item in _review_items(session, games, runs, corrections, published):
                if item.critical and not item.resolved:
                    blocking[item.map_game_id].append(item.key)
            # A later attempt that did not finish leaves the last completed stage in force.
            completed = defaultdict(dict)
            for run in runs:
                if run.status == "completed" and not run.stale:
                    completed[run.map_game_id][run.stage_key] = run
            required = defaultdict(dict)
            for correction in self.store.report_corrections(game.id for game in games):
                for key in correction.stale_stage_keys:
                    required[correction.map_game_id][key] = max(
                        correction.id, required[correction.map_game_id].get(key, 0)
                    )
            result = []
            for game in games:
                stages = completed[game.id]
                stale = tuple(sorted(
                    key for key, revision in required[game.id].items()
                    if key not in stages
                    or type((stages[key].input_json or {}).get("correction_id")) is not int
                    or stages[key].input_json["correction_id"] < revision
                ))
                keys = tuple(blocking[game.id])
                result.append(MapGameReadiness(
                    game.id,
                    game.completed and not keys and not stale and not any(map(_is_machine_read, game.rounds)),
                    keys, stale
                ))
            return result

    def ready_map_games(self) -> list[int]:
        return [row.map_game_id for row in self.readiness_many() if row.ready]


def _validate_reviewed_rounds(session: Any, game: MapGame, corrections: list[GroundTruthCorrection],
                              artifacts: ArtifactStore | None) -> None:
    """Recheck the evidence of every effective reviewed observation against the corrected Map Game."""
    if not any("observations" in row.replacement_json for row in corrections):
        return
    for round_ in game.rounds:
        replacement = effective_replacement(corrections, target_type="rounds", target_id=round_.id)
        if "observations" not in replacement:
            continue
        values = {key: replacement[key] for key in ("observations", "reviewed_scope_complete_round_killfeed", "reviewed_labels_sha256") if key in replacement}
        effective = {**round_.metadata_json, "setup_start_ms": round_.setup_start_ms,
                     "live_start_ms": round_.live_start_ms, "resolution_ms": round_.resolution_ms, **replacement}
        _validate_round_observations(session, game, round_, values, effective, artifacts)


def _validate_accepted_vision_clips(session: Any, corrections: list[GroundTruthCorrection],
                                    artifacts: ArtifactStore | None) -> None:
    for row in effective_correction_leaves(corrections):
        if (row.correction_kind not in {"detection", "observation"}
                or row.replacement_json.get("decision") not in {"accept", "edit"}):
            continue
        target = _load_target(session, row.target_type, row.target_id)
        detection = target if row.correction_kind == "detection" else target.detection
        clip = (detection.raw_sample.payload_json or {}).get("clip_sha256")
        artifact = session.scalar(select(Artifact).where(Artifact.sha256 == clip)) if clip else None
        if clip and not _artifact_is_intact(artifacts, artifact):
            raise ValueError("accepted vision evidence failed integrity verification")


def _artifact_is_intact(store: ArtifactStore | None, artifact: Artifact | None) -> bool:
    if store is None or artifact is None:
        return False
    try:
        path = store.resolve(ArtifactReference(artifact.sha256, artifact.relative_path, artifact.size_bytes, artifact.media_type))
        return path.is_file() and path.stat().st_size == artifact.size_bytes and file_sha256(path) == artifact.sha256
    except (OSError, ValueError):
        return False


def published_maps(session: Any, games: Iterable[MapGame]) -> dict[int, dict[str, int]]:
    """The given Map Games that are part of their source's verified published result.

    Each value names the baseline stages the result was built from, and is empty when it recorded none. The answer
    comes from the hash-verified result itself: source, team and Meta Window also match Map Games that only an
    unfinished rerun has found.
    """
    games = list(games)
    wanted = {_publication_scope(game) for game in games}
    return _published_members(session, games, {
        scope: _published_analysis(session, row)
        for row in session.scalars(select(SourcePublication).where(
            SourcePublication.source_id.in_({source_id for source_id, _, _ in wanted})))
        if (scope := (row.source_id, row.target_team, row.meta_window_id)) in wanted})


class ReportPublication(NamedTuple):
    """What is published for one report, without the recordings that a person left out of it."""

    games: list[MapGame]
    # The stages that each published Map Game was built from.
    published: dict[int, dict[str, int]]
    # The sources that the report is still missing something from.
    missing: list[Source]
    # The verified analysis of each source, or None when it is unfinished or cannot be trusted.
    analyses: dict[int, Mapping[str, Any] | None]


def report_publication(session: Any, target_team: str, meta_window_id: str,
                       left_out: Collection[int] = ()) -> ReportPublication:
    games = [game for game in report_scope_games(session, target_team, meta_window_id)
             if game.series.segment.source_id not in left_out]
    results = {(row.source_id, row.target_team, row.meta_window_id): _published_analysis(session, row)
               for row in session.scalars(select(SourcePublication).where(
                   SourcePublication.target_team == target_team.casefold(),
                   SourcePublication.meta_window_id == meta_window_id).order_by(SourcePublication.id))
               if row.source_id not in left_out}
    published = _published_members(session, games, results)
    missing = {scope[0] for scope, analysis in results.items() if analysis is None}
    # A result that names the maps it lacks says so itself.
    named = {row["map_game_id"] for analysis in results.values() for row in ((analysis or {}).get("stopped") or {}).get("missing", ())}
    missing.update(game.series.segment.source_id for game in games if game.id not in published and game.id not in named)
    return ReportPublication(games, published, list(session.scalars(
        select(Source).where(Source.id.in_(missing)).order_by(Source.id))), {scope[0]: row for scope, row in results.items()})


def _published_members(session: Any, games: Iterable[MapGame],
                       results: Mapping[tuple, Mapping[str, Any] | None]) -> dict[int, dict[str, int]]:
    published = {}
    for game in games:
        manifest_id, scope = game.metadata_json.get("signal_manifest_artifact_id"), _publication_scope(game)
        if manifest_id is None and scope not in results:
            # Rows without a manifest identity were not made by the workflow and have no publication to wait for.
            published[game.id] = {}
            continue
        analysis = results.get(scope) or {}
        baselines = analysis.get("baselines")
        if isinstance(baselines, Mapping):
            stages = baselines.get(str(game.id))
            if isinstance(stages, Mapping):
                published[game.id] = dict(stages)
        elif analysis and manifest_id == analysis.get("manifest_artifact_id") and _owns_game_state(
                session, game, analysis.get("game_state_artifact_ids")):
            published[game.id] = {}
    return published


def _publication_scope(game: MapGame) -> tuple[int, str, Any]:
    return game.series.segment.source_id, game.series.target_team.casefold(), game.metadata_json.get("meta_window_id")


def result_file(session: Any, publication: SourcePublication) -> Path | None:
    """Where the result of a publication is, in the data folder that the app has open now.

    The folder that was saved with it is only for a session that knows no other, because a data folder can be moved."""
    artifact = session.get(Artifact, publication.result_artifact_id) if publication.result_artifact_id else None
    if artifact is None or not publication.artifact_root:
        return None
    root = Path(session.info.get("artifact_root") or publication.artifact_root).resolve()
    path = (root / artifact.relative_path).resolve()
    return path if root in path.parents else None


def _published_analysis(session: Any, publication: SourcePublication) -> Mapping[str, Any] | None:
    """The analysis in a complete publication's hash-verified result, or None when it cannot be trusted."""
    if publication.status != "complete" or (path := result_file(session, publication)) is None:
        return None
    artifact = session.get(Artifact, publication.result_artifact_id)
    try:
        content = path.read_bytes()
        if len(content) != artifact.size_bytes or hashlib.sha256(content).hexdigest() != artifact.sha256:
            return None
        result = json.loads(content)
    except (OSError, ValueError):
        return None
    if (not isinstance(result, Mapping) or result.get("source_id") != publication.source_id
            or result.get("meta_window_id") != publication.meta_window_id):
        return None
    analysis = result.get("analysis")
    # Every release that publishes results records the companion revision. A result without one is older, and was
    # only marked complete because a rerun of it failed.
    if not isinstance(analysis, Mapping) or type(analysis.get("companion_revision_artifact_id")) is not int:
        return None
    return analysis


def _owns_game_state(session: Any, game: MapGame, artifact_ids: Any) -> bool:
    """Membership in a result from before baselines were recorded, which lists only its maps' game states."""
    return isinstance(artifact_ids, list) and session.scalar(select(StageRun.id).where(
        StageRun.map_game_id == game.id, StageRun.stage_key == "canonical_game_state",
        StageRun.output_artifact_id.in_([value for value in artifact_ids if type(value) is int])).limit(1)) is not None


def tactical_baseline_runs(session: Any, game: MapGame, runs: Iterable[StageRun] | None = None) -> list[StageRun]:
    if runs is None:
        runs = session.scalars(select(StageRun).where(StageRun.map_game_id == game.id).order_by(StageRun.id))
    return [run for run in runs if run.stage_key in {"tactical_claims", "tactical_baseline"}
            and run.status == "completed" and "correction_id" not in (run.input_json or {})]


def tactical_baseline(session: Any, game: MapGame, runs: Iterable[StageRun] | None = None) -> StageRun | None:
    """The one uncorrected tactical stage that corrections to this Map Game are recomputed from."""
    rows = tactical_baseline_runs(session, game, runs)
    if len({run.output_artifact_id for run in rows}) > 1:
        published = published_maps(session, [game]).get(game.id, {}).get("tactical")
        rows = [run for run in rows if run.id == published]
        if not rows:
            raise ValueError("ambiguous uncorrected baselines require review before recomputation")
    return rows[-1] if rows else None


def published_extraction(stages: Mapping[str, int], runs: Iterable[StageRun]) -> StageRun | None:
    """The detector run that the review queue, corrections and reruns of one published Map Game all refer to.

    stages is the Map Game's entry in published_maps, and runs are its own stages. A result that names no detector
    run must leave only one choice, and a run in progress is a second one. None means the Map Game has no detector run.
    """
    named = stages.get("vision_detections")
    rows = [run for run in runs if run.stage_key == "vision_detections" and (
        run.id == named if named is not None else run.status in {"completed", "running"} and not run.stale)]
    if len(rows) > 1 or (named is not None and not rows):
        raise ValueError("this recording was analyzed again without being published; rerun it before correcting it")
    return rows[0] if rows else None


def _extracted_by(extraction: StageRun | None, detections: Iterable[Detection]) -> list[Detection]:
    """The detections that this detector run saved. Without a run nothing tells them apart, so all of them count."""
    rows = list(detections)
    if extraction is None or not rows:
        return rows
    stage_input = StageInput(extraction.input_json)
    return [row for row in rows if stage_input.saved((row.raw_sample.payload_json or {}).get("provenance"))]


def report_scope_games(session: Any, target_team: str, meta_window_id: Any) -> list[MapGame]:
    return [game for game in games_of_teams(session, lambda team: team.casefold() == target_team.casefold())
            if game.metadata_json.get("meta_window_id") == meta_window_id]


def games_of_teams(session: Any, wanted: Callable[[str], bool]) -> list[MapGame]:
    """The Map Games of the wanted Target Teams with their recordings, in one query, because a database holds thousands."""

    teams = [team for team in session.scalars(select(Series.target_team).distinct()) if wanted(team)]
    return list(session.scalars(select(MapGame).join(MapGame.series).where(Series.target_team.in_(teams))
                                .options(contains_eager(MapGame.series).joinedload(Series.segment)).order_by(MapGame.id)))


def _review_scope(
    session: Any, map_game_ids: Iterable[int] | None
) -> tuple[list[MapGame], list[StageRun], list[GroundTruthCorrection]]:
    ids = set(map_game_ids) if map_game_ids is not None else None
    query = select(MapGame).options(selectinload(MapGame.rounds)).order_by(MapGame.id)
    if ids is not None:
        query = query.where(MapGame.id.in_(ids))
    games = list(session.scalars(query))
    if ids is not None:
        missing = ids - {game.id for game in games}
        if missing:
            raise ValueError(f"map game {min(missing)} does not exist")
    game_ids = [game.id for game in games]
    runs = list(session.scalars(
        select(StageRun).where(StageRun.map_game_id.in_(game_ids)).order_by(StageRun.id)
    )) if game_ids else []
    # Supersession is evaluated over the complete append-only correction history.
    corrections = list(session.scalars(
        select(GroundTruthCorrection).order_by(GroundTruthCorrection.id)
    )) if game_ids else []
    return games, runs, corrections


def _review_items(
    session: Any,
    games: list[MapGame],
    runs: list[StageRun],
    corrections: list[GroundTruthCorrection],
    published: Mapping[int, Mapping[str, int]] | None = None,
) -> list[ReviewItem]:
    if not games:
        return []
    if published is None:
        published = published_maps(session, games)
    resolved = {
        correction.review_item_key: correction.id
        for correction in effective_correction_leaves(corrections)
        if correction.review_item_key is not None
    }
    runs_by_game, detections = defaultdict(list), defaultdict(list)
    for run in runs:
        runs_by_game[run.map_game_id].append(run)
    rows = session.execute(
        select(Detection, Round.map_game_id)
        .join(RawSample, Detection.raw_sample_id == RawSample.id)
        .join(StateInterval, RawSample.state_interval_id == StateInterval.id)
        .join(Round, StateInterval.round_id == Round.id)
        .where(Round.map_game_id.in_([game.id for game in games]))
        .options(
            joinedload(Detection.raw_sample).joinedload(RawSample.state_interval),
            joinedload(Detection.raw_sample).joinedload(RawSample.artifact),
            selectinload(Detection.observations),
        )
        .order_by(Detection.id)
    )
    for detection, game_id in rows:
        detections[game_id].append(detection)
    artifact_sha256 = set(session.scalars(select(Artifact.sha256)))
    round_numbers = _round_numbers(games, corrections)
    items = []
    for game in games:
        items.extend(_metadata_items(game.id, None, game.metadata_json, resolved))
        for round_obj in sorted(game.rounds, key=lambda row: row.number):
            items.extend(_metadata_items(game.id, round_obj.id, round_obj.metadata_json, resolved))
        if game.id not in published:
            continue
        try:
            extraction = published_extraction(published[game.id], runs_by_game[game.id])
        except ValueError as error:
            if detections[game.id]:
                items.append(ReviewItem(_item_key(game.id, "vision_extraction"), game.id, None, "vision_extraction",
                                        "analysis_unsettled", str(error), None, None, True))
            continue
        # A person may have entered abilities and the spike on a reviewed map, whatever the app could read.
        if not _is_reviewed_by_a_person(game):
            items.extend(_not_read_items(game.id, extraction))
        items.extend(_vision_items(
            game.id, resolved, extraction, _extracted_by(extraction, detections[game.id]), artifact_sha256, round_numbers,
            corrections,
        ))
    names = {game.id: _result_name(game, published.get(game.id)) for game in games}
    return [replace(item, round_number=round_numbers.get(item.round_id), shown_result=names[item.map_game_id]) for item in items]


def _result_name(game: MapGame, stages: Mapping[str, int] | None) -> str:
    """One name for the published result of a map: which match and Rounds it has, and the stages it was built from.

    The database can give the number of a removed map to another one, so the number alone does not tell them apart.
    """
    state = game.metadata_json.get("machine_state") or {}
    return _item_key(game.id, game.series.external_id, game.ordinal, state.get("sha256"), state.get("revision"),
                     None if stages is None else sorted(stages.items()))


def _round_numbers(games: Iterable[MapGame], corrections: list[GroundTruthCorrection]) -> dict[int, int]:
    """The number of every Round, as corrected."""
    renumbered = {row.target_id for row in corrections if row.target_type == "rounds" and "number" in row.replacement_json}
    return {round_.id: effective_replacement(corrections, target_type="rounds", target_id=round_.id)["number"]
            if round_.id in renumbered else round_.number for game in games for round_ in game.rounds}


def _join_kills(items: list[ReviewItem]) -> list[ReviewItem]:
    """Show a kill and the detection it was made from as one item.

    The kill leads, because it is what the report counts and what holds a map back: the item is open until the kill
    itself is decided. A correction can still name either one.
    """
    found = {item.key: item for item in items if item.kind == "vision_detection"}
    kills: dict[str, ReviewItem] = {}
    for item in items:
        if item.detection_key in found:
            kills.setdefault(item.detection_key, item)
    joined = {kill.key for kill in kills.values()}
    result = []
    for item in items:
        kill = kills.get(item.key)
        if kill is not None:
            result.append(_joined_kill(kill, item))
        elif item.key not in joined:
            result.append(item)
    return result


def _joined_kill(kill: ReviewItem, detection: ReviewItem) -> ReviewItem:
    evidence = {row["id"]: row for row in (*kill.source_evidence, *detection.source_evidence)}
    return replace(
        kill,
        source_evidence=tuple(evidence.values()),
        competing_facts=tuple(
            {**fact, "label": label, "correction_kind": item.correction_kind, "target_id": item.target_id,
             "review_item_key": item.key, "resolved_by_correction_id": item.resolved_by_correction_id}
            for item, label in ((kill, "Kill"), (detection, "Killfeed row it was read from"))
            for fact in item.competing_facts
        ),
        keys=(kill.key, detection.key),
    )


def _metadata_items(
    map_game_id: int,
    round_id: int | None,
    metadata: Mapping[str, Any],
    resolved: Mapping[str | None, int],
) -> list[ReviewItem]:
    items: list[ReviewItem] = []
    nested = metadata.get("map_game")
    if isinstance(nested, dict):
        metadata = {**metadata, **nested}
    stored_identity_rows = metadata.get("identity_conflicts", [])
    identity_rows = list(stored_identity_rows) if isinstance(stored_identity_rows, list) else []
    stored_ambiguities = metadata.get("ambiguities", [])
    if isinstance(stored_ambiguities, list):
        identity_rows.extend(
            row
            for row in stored_ambiguities
            if "identity"
            in (str(row.get("code", "")) if isinstance(row, dict) else str(row))
        )
    groups = (
        ("critical_boundary", metadata.get("critical_ambiguities", []), True),
        ("identity_conflict", identity_rows, True),
    )
    for kind, rows, critical in groups:
        if not isinstance(rows, list):
            continue
        for row in rows:
            value = row if isinstance(row, dict) else {"code": str(row), "message": str(row)}
            code = str(value.get("code", kind))
            # Nobody can resolve what is open about Rounds the app read itself, so it holds nothing back.
            blocks = critical and not metadata.get("machine_read") and code != "machine_read_rounds"
            message = plain(str(value.get("message", code)))
            start_ms = _optional_int(value.get("start_ms"))
            end_ms = _optional_int(value.get("end_ms"))
            key = _item_key(map_game_id, round_id, kind, code, start_ms, end_ms)
            evidence = tuple(map(plain_row, _mapping_rows(value.get("source_evidence", value.get("evidence", [])))))
            choices = tuple(map(plain_row, _mapping_rows(value.get("competing_facts", value.get("candidates", [])))))
            effect = _optional_text(value.get("effect"))
            effect = plain(effect) if effect else None
            not_correctable = (_MACHINE_READ if metadata.get("machine_read") else
                               _MACHINE_READ_MAP if code == "machine_read_rounds" else None)
            if not_correctable:
                # There is nothing to decide, so a moment without a picture says no more than the item's own times.
                evidence = tuple(row for row in evidence if row.get("clip_url") or row.get("frame_url"))
                effect = NOT_COUNTED
            elif not choices:
                evidence = tuple({name: text for name, text in row.items() if text != CHECK_FIRST} for row in evidence)
                if effect == UPDATES_THE_REPORT:
                    effect = "Holds this map back until it is settled."
            items.append(
                ReviewItem(
                    key,
                    map_game_id,
                    round_id,
                    kind,
                    code,
                    message,
                    start_ms,
                    end_ms,
                    blocks,
                    resolved.get(key),
                    _optional_text(value.get("correction_kind")),
                    _optional_int(value.get("target_id")),
                    evidence,
                    choices,
                    effect,
                    not_correctable,
                )
            )
    return items


def _item_key(*parts: Any) -> str:
    encoded = json.dumps(parts, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _optional_text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _mapping_rows(value: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(value, list):
        return ()
    return tuple(dict(row) for row in value if isinstance(row, Mapping))


# Samples are at least this far apart, and only samples this close are saved as one row.
_SHORTEST_STEP_MS = 100
# No map is long enough to be sampled more thinly than this.
_LONGEST_STEP_MS = 2_000


def coverage_spans(rows: Iterable[Mapping[str, Any]]) -> list[tuple[list[Mapping[str, Any]], int]]:
    """Join neighbouring frames of one lane that say the same, and count the frames of each span.

    Expects every sampled frame of a map in time order, because a frame that says something else ends a span, as does a
    stretch without samples. A frame picked out for a person, or one without a time, stays alone.
    """
    lanes = defaultdict(list)
    for row in rows:
        lanes[json.dumps(row.get("lane"))].append(row)
    # The step is not saved, so the most common one counts. Pictures are a few milliseconds off, hence the rounding.
    steps = Counter()
    for lane in lanes.values():
        steps[_SHORTEST_STEP_MS] += sum(_frame_count(row) - 1 for row in lane)
        for gap in map(_gap_ms, lane, lane[1:]):
            if gap is not None:
                steps[max(1, round(gap / _SHORTEST_STEP_MS)) * _SHORTEST_STEP_MS] += 1
    step = min(min(steps, key=lambda value: (-steps[value], value), default=_SHORTEST_STEP_MS), _LONGEST_STEP_MS)
    spans = []
    for lane in lanes.values():
        previous = None
        for row in lane:
            gap = None if previous is None else _gap_ms(previous, row)
            if (gap is not None and gap < step * 1.5 and not row.get("review_candidate")
                    and not previous.get("review_candidate")
                    and all(row.get(key) == previous.get(key) for key in ("coverage", "reason"))):
                spans[-1].append(row)
            else:
                spans.append([row])
            previous = row
    return [(span, sum(map(_frame_count, span))) for span in spans]


def _last_frame_ms(row: Mapping[str, Any]) -> int | None:
    start_ms, end_ms = _optional_int(row.get("timestamp_ms")), _optional_int(row.get("end_ms"))
    return start_ms if start_ms is None or end_ms is None else max(start_ms, end_ms - 1)


def _gap_ms(before: Mapping[str, Any], after: Mapping[str, Any]) -> int | None:
    last_ms, next_ms = _last_frame_ms(before), _optional_int(after.get("timestamp_ms"))
    return None if last_ms is None or next_ms is None or next_ms < last_ms else next_ms - last_ms


def _frame_count(row: Mapping[str, Any]) -> int:
    last_ms = _last_frame_ms(row)
    return 1 if last_ms is None else 1 + round((last_ms - row["timestamp_ms"]) / _SHORTEST_STEP_MS)


def _needs_attention(row: Mapping[str, Any]) -> bool:
    """Whether a coverage row asks for a look, or names a stretch that could not be read.

    A readable frame says only that nothing was found in it, and a lane without a reader says so in every frame.
    """
    if row.get("review_candidate") is True:
        return True
    return row.get("coverage") != CoverageState.VISIBLE.value and not _had_no_reader(row)


def _had_no_reader(row: Mapping[str, Any]) -> bool:
    reason = row.get("reason")
    return isinstance(reason, str) and reason in NO_READER_REASONS


# What to say about a lane that was read on no frame of a map, and about one read on some frames only.
_NOT_READ = {
    "side_rail": (
        "abilities_not_read",
        "Abilities were not read on this map, so the app can't say which were used.",
        "Abilities were read on only part of this map, so some that were used may be missing.",
    ),
    "objective": (
        "spike_not_read",
        "The spike was not read on this map.",
        "The spike was read on only part of this map, so plants and defuses may be missing.",
    ),
}


def _is_reviewed_by_a_person(game: MapGame) -> bool:
    return game.metadata_json.get("reviewed_override_artifact_id") is not None or any(
        not _is_machine_read(round_) for round_ in game.rounds)


def _not_read_items(map_game_id: int, extraction: StageRun | None) -> list[ReviewItem]:
    """Name each lane without a reader once, so that finding nothing there never reads as nothing happened."""
    rows = [row for row in (extraction.input_json.get("coverage", ()) if extraction else ()) if isinstance(row, Mapping)]
    items = []
    for lane, (code, never, partly) in _NOT_READ.items():
        frames = [row for row in rows if row.get("lane") == lane]
        unread = [row for row in frames if _had_no_reader(row)]
        if not unread:
            continue
        was_read = any(row.get("coverage") == CoverageState.VISIBLE.value for row in frames)
        starts = [value for row in unread if (value := _optional_int(row.get("timestamp_ms"))) is not None]
        ends = [value for row in unread if (value := _optional_int(row.get("end_ms"))) is not None]
        items.append(ReviewItem(
            _item_key(map_game_id, None, "vision_coverage", code), map_game_id, None, "vision_coverage", code,
            partly if was_read else never, min(starts, default=None), max(ends, default=None), False,
            effect="Does not hold this map back.",
            not_correctable="The app had nothing to read this with, so there is nothing to correct.",
        ))
    return items


def _vision_items(
    map_game_id: int,
    resolved: Mapping[str | None, int],
    extraction: StageRun | None,
    detections: list[Detection],
    artifact_sha256: set[str],
    round_numbers: Mapping[int, int],
    corrections: list[GroundTruthCorrection],
) -> list[ReviewItem]:
    decided = {(target_type, target_id): effective_replacement(corrections, target_type=target_type, target_id=target_id)
               for target_type, target_id in {(row.target_type, row.target_id) for row in corrections}
               if target_type in {"detections", "observations"}}
    index, rows = {}, []
    for number, row in enumerate(extraction.input_json.get("coverage", ()) if extraction else ()):
        if isinstance(row, Mapping):
            index[id(row)] = number
            rows.append(row)
    spans = [(index[id(span[0])], span, frames) for span, frames in coverage_spans(rows) if _needs_attention(span[0])]
    unfinished = [span for span in spans if map_not_finished(span[1][0])]
    # The same thing is saved for every lane, and a person needs to read it once.
    spans = [span for span in spans if span not in unfinished or span is unfinished[0]]
    items = [_coverage_item(map_game_id, number, span, frames, artifact_sha256)
             for number, span, frames in sorted(spans, key=lambda value: value[0])]
    for detection in detections:
        items.append(
            _vision_item(
                detection,
                map_game_id=map_game_id,
                round_id=detection.raw_sample.state_interval.round_id,
                kind="vision_detection",
                correction_kind="detection",
                code=detection.label,
                original={
                    "label": detection.label,
                    "output_json": dict(detection.output_json),
                },
                confidence=detection.detector_confidence,
                resolved=resolved,
                critical=False,
                artifact_sha256=artifact_sha256,
                round_numbers=round_numbers,
                decided=decided,
            )
        )
        detection_key = items[-1].key if detection.label == "kill" else None
        for observation in detection.observations:
            items.append(
                _vision_item(
                    observation,
                    map_game_id=map_game_id,
                    round_id=detection.raw_sample.state_interval.round_id,
                    kind="vision_observation",
                    correction_kind="observation",
                    code=observation.kind,
                    original={
                        "kind": observation.kind,
                        "value_json": dict(observation.value_json),
                    },
                    confidence=detection.detector_confidence,
                    resolved=resolved,
                    critical=observation.kind in {"ability_use", "kill", "objective"},
                    artifact_sha256=artifact_sha256,
                    round_numbers=round_numbers,
                    decided=decided,
                    detection_key=detection_key if observation.kind == "kill" else None,
                )
            )
    return items


def _coverage_item(
    map_game_id: int, index: int, span: list[Mapping[str, Any]], frames: int, artifact_sha256: set[str]
) -> ReviewItem:
    """One stretch of neighbouring frames. Its key is that of its first frame, whose place in the saved list is index."""
    first = span[0]
    return ReviewItem(
        _item_key(map_game_id, None, "vision_coverage", index, first.get("timestamp_ms"), first.get("lane")),
        map_game_id,
        None,
        "vision_coverage",
        str(first.get("lane", "unknown")),
        coverage_text(first),
        _optional_int(first.get("timestamp_ms")),
        _optional_int(span[-1].get("end_ms")),
        False,
        source_evidence=tuple(
            {
                "id": f"frame:{digest}",
                "label": "Picture from the recording",
                "role": "frame",
                "timestamp_ms": row.get("timestamp_ms"),
                "frame_url": f"/api/workflow/evidence/{digest}",
            }
            for row in span
            if isinstance(digest := row.get("frame_sha256"), str) and digest in artifact_sha256 and is_sha256(digest)
        ),
        effect=UNKNOWN_STRETCH,
        # A frame picked out for a person has something to look at.
        not_correctable=None if first.get("review_candidate") else
        "The app could not read this, so there is nothing to correct.",
        frame_count=frames,
    )


def _player(value: Any, unread: str = "someone (name unread)") -> str:
    return _optional_text(value) or unread


def _fact_title(kind: str, value: Any, round_number: int | None, timestamp_ms: int, *, detection: bool = False) -> str:
    """Name a kill or trade by who took part, and anything else by its kind, with its Round and time in the recording."""
    value = value if isinstance(value, Mapping) else {}
    if kind == "kill":
        who = f"{_player(value.get('killer'), 'Someone (name unread)')} killed {_player(value.get('victim'))}"
    elif kind == "trade":
        who = (f"Trade: {_player(value.get('trader'))} killed {_player(value.get('traded_player'))}, "
               f"who had killed {_player(value.get('traded_victim'))}")
    else:
        who = f"{_noun(kind).capitalize()}{' as first read' if detection else ''}"
    minutes, seconds = divmod(timestamp_ms // 1_000, 60)
    hours, minutes = divmod(minutes, 60)
    clock = f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"
    return ", ".join([who, *([f"round {round_number}"] if round_number is not None else []), clock])


def _noun(kind: str) -> str:
    return "spike event" if kind == "objective" else kind.replace("_", " ")


def _edited(kind: str, saved: Mapping[str, Any], edit: Mapping[str, Any]) -> tuple[str, Mapping[str, Any]]:
    """The kind and saved value after a decision about it, read as recomputation reads it."""
    if edit.get("decision") != "edit":
        return kind, saved
    payload = edit.get("value_json", edit.get("output_json"))
    payload = payload if isinstance(payload, Mapping) else None
    before = kind
    kind = str(edit.get("kind", edit.get("label", (payload or {}).get("kind", (payload or {}).get("label")))) or kind)
    if payload is not None:
        return kind, {**saved, "kind": kind, "value": payload.get("value", payload)}
    # The names of a kill say nothing about another kind of event, so the report drops them too.
    return kind, saved if kind == before else {**saved, "kind": kind, "value": {}}


def _decided_note(kind: str, decisions: set[Any]) -> str | None:
    """Say what was already decided about the detection an observation was made from."""
    noun = _noun(kind)
    source = f"The {'killfeed row' if kind in {'kill', 'trade'} else 'reading'} behind this {noun} was already"
    if "reject" in decisions:
        return f"{source} rejected, so the report leaves this {noun} out."
    if "edit" in decisions:
        return f"{source} corrected. " + (
            "The names here may be out of date." if kind == "trade" else "The title shows the corrected version.")
    return f"{source} accepted." if "accept" in decisions else None


def _vision_item(
    target: Detection | Observation,
    *,
    map_game_id: int,
    round_id: int | None,
    kind: str,
    correction_kind: str,
    code: str,
    original: dict[str, Any],
    confidence: float,
    resolved: Mapping[str | None, int],
    critical: bool,
    artifact_sha256: set[str],
    round_numbers: Mapping[int, int],
    decided: Mapping[tuple[str, int], Mapping[str, Any]],
    detection_key: str | None = None,
) -> ReviewItem:
    sample = target.raw_sample if isinstance(target, Detection) else target.detection.raw_sample
    key = _item_key(map_game_id, round_id, kind, target.id)
    payload = sample.payload_json or {}
    evidence = []
    for field, role in (
        ("clip_sha256", "clip"),
        ("before_crop_sha256", "before"),
        ("after_crop_sha256", "after"),
        ("crop_sha256", "crop"),
    ):
        digest = payload.get(field)
        if isinstance(digest, str) and digest in artifact_sha256 and is_sha256(digest):
            evidence.append(
                {
                    "id": f"{role}:{digest}",
                    "label": {"clip": "Clip", "crop": "Picture"}.get(role, f"Picture {role}"),
                    "role": role,
                    "timestamp_ms": sample.timestamp_ms,
                    "clip_url" if role == "clip" else "frame_url": (
                        f"/api/workflow/evidence/{digest}"
                    ),
                }
            )
    if sample.artifact is not None and all(
        row.get("frame_url") != f"/api/workflow/evidence/{sample.artifact.sha256}"
        for row in evidence
    ):
        evidence.append(
            {
                "id": f"sample:{sample.artifact.sha256}",
                "label": "Picture",
                "role": "crop",
                "timestamp_ms": sample.timestamp_ms,
                "frame_url": f"/api/workflow/evidence/{sample.artifact.sha256}",
            }
        )
    start_ms, end_ms = sample.timestamp_ms, int(payload.get("end_ms", sample.timestamp_ms + 1))
    if isinstance(target, Observation):
        # A trade happens at its second kill, up to seconds after the kill whose sample it is saved with.
        start_ms, end_ms = target.source_timestamp_ms, _optional_int(target.value_json.get("end_ms")) or end_ms
    coverage = payload.get("coverage")
    machine_read = _is_machine_read(sample.state_interval.round)
    shown_kind, note, current = code, None, {}
    effect = NOT_COUNTED if machine_read else UPDATES_THE_REPORT
    if isinstance(target, Observation):
        shown = saved = original["value_json"]
        # The report leaves an observation out when any detection behind it was rejected.
        ids = saved.get("supporting_detection_row_ids")
        behind = [decided["detections", row_id]
                  for row_id in dict.fromkeys([target.detection_id, *(ids if isinstance(ids, list) else ())])
                  if ("detections", row_id) in decided]
        decisions = {row.get("decision") for row in behind}
        note = _decided_note(code, decisions)
        if "reject" in decisions:
            effect = f"Settles this {_noun(code)}. The report leaves it out either way."
        # The edit of a kill's detection holds the names of that kill, not those of a trade it was part of.
        for edit in [*(behind if code != "trade" else ()), decided.get(("observations", target.id), {})]:
            shown_kind, shown = _edited(shown_kind, shown, edit)
        if shown is not saved:
            current = {"current": {"kind": shown_kind, "value_json": dict(shown)}}
    else:
        saved = original["output_json"]
        shown_kind, shown = _edited(code, saved, decided.get(("detections", target.id), {}))
        if shown is not saved:
            current = {"current": {"label": shown_kind, "output_json": dict(shown)}}
    message = _fact_title(shown_kind, shown.get("value"), round_numbers.get(round_id), start_ms,
                          detection=isinstance(target, Detection))
    return ReviewItem(
        key,
        map_game_id,
        round_id,
        kind,
        code,
        message,
        start_ms,
        end_ms,
        critical and not machine_read,
        resolved.get(key),
        correction_kind,
        target.id,
        tuple(evidence),
        (
            {
                "id": f"{correction_kind}:{target.id}",
                "label": "What the app read",
                "replacement": {"decision": "accept"},
                "original": original,
                **current,
                "decision": decided.get((target.__tablename__, target.id), {}).get("decision"),
                "confidence": confidence,
                "coverage": coverage,
            },
        ),
        effect,
        _MACHINE_READ if machine_read else None,
        detection_key=detection_key,
        note=note,
    )


def _matches_review_fact(
    item: ReviewItem,
    correction_kind: str,
    target_id: int,
    replacement: Mapping[str, Any],
) -> bool:
    if correction_kind in {"detection", "observation"}:
        return item.correction_kind == correction_kind and item.target_id == target_id
    if not item.competing_facts:
        return (
            item.correction_kind == correction_kind
            and item.target_id == target_id
        )
    for fact in item.competing_facts:
        fact_replacement = fact.get("replacement")
        if not isinstance(fact_replacement, Mapping):
            continue
        if (
            _optional_text(fact.get("correction_kind")) or item.correction_kind
        ) != correction_kind:
            continue
        if (_optional_int(fact.get("target_id")) or item.target_id) != target_id:
            continue
        if dict(fact_replacement) == dict(replacement):
            return True
    return False


def _load_target(session: Any, target_type: str, target_id: int) -> Any:
    models = {
        "state_intervals": StateInterval,
        "map_games": MapGame,
        "rounds": Round,
        "detections": Detection,
        "observations": Observation,
    }
    model = models.get(target_type)
    target = session.get(model, target_id) if model is not None else None
    if target is None:
        raise ValueError(f"{target_type} {target_id} does not exist")
    return target


_MACHINE_READ = "The app read this round itself. Correct it in the report of its team, under “Rounds read by the app”."
_MACHINE_READ_MAP = "The app read these rounds itself. Correct them in the report of their team, under “Rounds read by the app”."


def _is_machine_read(round_: Round | None) -> bool:
    return round_ is not None and bool((round_.metadata_json or {}).get("machine_read"))


def _refuse_machine_read(target_type: str, target: Any) -> None:
    """A Round the app read itself has no reviewed baseline that a correction could be applied to."""
    if target_type in {"detections", "observations"}:
        detection = target if target_type == "detections" else target.detection
        target = detection.raw_sample.state_interval
    round_ = target if target_type == "rounds" else getattr(target, "round", None)
    if _is_machine_read(round_):
        raise ValueError(_MACHINE_READ)


def _validate_scope(session: Any, game: MapGame, target_type: str, target: Any) -> None:
    if target_type == "map_games" and target.id != game.id:
        raise ValueError("correction target does not belong to the affected Map Game")
    if target_type == "rounds" and target.map_game_id != game.id:
        raise ValueError("correction target does not belong to the affected Map Game")
    if target_type == "state_intervals":
        if target.round_id is not None and target.round.map_game_id != game.id:
            raise ValueError("correction target does not belong to the affected Map Game")
        segment_id = session.scalar(
            select(Series.segment_id).where(Series.id == game.series_id)
        )
        if target.segment_id != segment_id:
            raise ValueError("correction target does not belong to the affected Map Game")
    if target_type in {"detections", "observations"}:
        detection = target if target_type == "detections" else target.detection
        interval = detection.raw_sample.state_interval
        if interval.round_id is None or interval.round.map_game_id != game.id:
            raise ValueError("correction target does not belong to the affected Map Game")
    _refuse_machine_read(target_type, target)


def _validate_replacement(correction_kind: str, replacement: Mapping[str, Any]) -> None:
    if not replacement:
        raise ValueError("correction replacement cannot be empty")
    unknown = set(replacement) - correction_policy(correction_kind).fields
    if unknown:
        raise ValueError(f"unsupported {correction_kind} fields: {', '.join(sorted(unknown))}")


def _is_objective_vision_fact(target: Any, detection: Detection, replacement: Mapping[str, Any]) -> bool:
    objective = {"objective", "objective_hud", "objective_terminal", "spike_plant", "spike_planted", "plant", "planted"}
    def contains(value: Any) -> bool:
        pending, visited = [value], set()
        while pending:
            row = pending.pop()
            if isinstance(row, str) and row.casefold() in objective:
                return True
            if isinstance(row, Mapping) and id(row) not in visited:
                visited.add(id(row))
                pending.extend(row.get(key) for key in (
                    "kind", "label", "event", "spike_state", "vision_kind", "channel", "value", "vision_value", "output_json", "value_json"))
        return False
    return any(contains(value) for value in (
        getattr(target, "kind", None), detection.label, detection.output_json,
        getattr(target, "value_json", None), replacement,
    ))


def _has_objective_vision_corrections(session: Any, corrections: Iterable[GroundTruthCorrection],
                                      *, round_ids: set[int] | None = None) -> bool:
    corrections = tuple(corrections)
    for row in effective_correction_leaves(corrections):
        if row.correction_kind not in {"detection", "observation"} or row.replacement_json.get("decision") not in {"accept", "edit"}:
            continue
        target = session.get(Detection if row.correction_kind == "detection" else Observation, row.target_id)
        if target is None:
            return True
        detection = target if row.correction_kind == "detection" else target.detection
        owner = detection.raw_sample.state_interval.round_id
        if owner is None:
            return True
        if round_ids is not None and owner not in round_ids:
            continue
        effective_edit = effective_replacement(corrections, target_type=row.target_type, target_id=row.target_id)
        if effective_edit.get("decision") == "accept":
            effective_edit = {}
        if _is_objective_vision_fact(target, detection, effective_edit):
            return True
    return False


def _validate_values(
    correction_kind: str,
    target: Any,
    replacement: Mapping[str, Any],
    effective: Mapping[str, Any],
    *,
    session: Any,
    game: MapGame,
    artifacts: ArtifactStore | None,
) -> None:
    if correction_kind in {"detection", "observation"}:
        decision = replacement.get("decision")
        if decision not in {"accept", "edit", "reject"}:
            raise ValueError("vision decision must be accept, edit, or reject")
        edit_fields = set(replacement) - {"decision"}
        if decision != "edit" and edit_fields:
            raise ValueError("accept and reject decisions cannot edit detector output")
        if decision == "edit" and not edit_fields:
            raise ValueError("edit decisions require a replacement fact")
        if "label" in replacement and (
            not isinstance(replacement["label"], str) or not replacement["label"].strip()
        ):
            raise ValueError("detection label must be non-empty text")
        if "kind" in replacement and (
            not isinstance(replacement["kind"], str) or not replacement["kind"].strip()
        ):
            raise ValueError("observation kind must be non-empty text")
        for field in ("output_json", "value_json"):
            if field in replacement and not isinstance(replacement[field], Mapping):
                raise ValueError(f"{field} must be an object")
            if any(not isinstance(replacement.get(field, {}).get(name), str | None) for name in ("kind", "label")):
                raise ValueError(f"the kind and label in {field} must be text")
    elif correction_kind == "interval":
        start = replacement.get("start_ms", effective.get("start_ms", target.start_ms))
        end = replacement.get("end_ms", effective.get("end_ms", target.end_ms))
        if not _is_non_negative_int(start) or not _is_non_negative_int(end) or end <= start:
            raise ValueError("corrected interval must have non-negative start_ms < end_ms")
        _validate_effective_intervals(session, target, replacement)
        segment = target.segment
        duration = segment.source.duration_ms
        if (start < segment.start_ms or end > segment.end_ms
                or (duration is not None and (not _is_non_negative_int(duration) or end > duration))):
            raise ValueError("corrected interval exceeds owning footage bounds")
        if target.round_id is not None:
            rounds = list(session.scalars(select(Round).where(Round.map_game_id == game.id)))
            corrections = list(session.scalars(select(GroundTruthCorrection).where(
                GroundTruthCorrection.map_game_id == game.id).order_by(GroundTruthCorrection.id)))
            round_start, round_end = _effective_round_span(rounds, corrections, target.round)
            if not _is_non_negative_int(round_start):
                raise ValueError("corrected interval requires known Round bounds")
            declared_end = (target.round.metadata_json or {}).get("end_ms")
            if declared_end is not None and (not _is_non_negative_int(declared_end) or declared_end <= round_start):
                raise ValueError("corrected interval requires valid Round bounds")
            if round_end is None:
                # shortcut: no known final Round end, upgrade when reviewed bounds exist.
                round_end = target.end_ms
            if start < round_start or end > round_end:
                raise ValueError("corrected interval exceeds owning Round bounds")
    elif correction_kind == "live_replay":
        if replacement.get("broadcast_state") not in {
            "live_observer_feed",
            "replay",
            "replay_transition",
        }:
            raise ValueError("live/replay correction requires a canonical broadcast_state")
    elif correction_kind in {"identity", "map_revision"}:
        if any(not isinstance(value, str) or not value.strip() for value in replacement.values()):
            raise ValueError(f"{correction_kind} values must be non-empty strings")
        if (correction_kind == "identity" and "target_team" in replacement
                and replacement["target_team"].strip().casefold() != game.series.target_team.strip().casefold()):
            raise ValueError("changing the target team requires a separate correction-aware dossier scope")
    elif correction_kind == "score":
        for key in ("score_before", "score_after"):
            value = replacement.get(key)
            if value is not None and (
                not isinstance(value, (list, tuple))
                or len(value) != 2
                or any(not _is_non_negative_int(score) for score in value)
            ):
                raise ValueError(f"{key} must contain two non-negative integers")
        winner = replacement.get("winner")
        if winner is not None and (not isinstance(winner, str) or not winner.strip()):
            raise ValueError("winner must be a non-empty string")
    elif correction_kind == "round":
        if "live_start_ms" in replacement and replacement["live_start_ms"] is None:
            raise ValueError("a corrected live Round boundary cannot be null")
        if "number" in replacement and (
            not _is_non_negative_int(replacement["number"]) or replacement["number"] < 1
        ):
            raise ValueError("round number must be positive")
        if "number" in replacement:
            sibling_rounds = list(
                session.scalars(
                    select(Round).where(Round.map_game_id == game.id).order_by(Round.id)
                )
            )
            round_corrections = list(
                session.scalars(
                    select(GroundTruthCorrection)
                    .where(GroundTruthCorrection.map_game_id == game.id)
                    .order_by(GroundTruthCorrection.id)
                )
            )
            numbers = []
            for sibling in sibling_rounds:
                number = effective_replacement(
                    round_corrections, target_type="rounds", target_id=sibling.id
                ).get("number", sibling.number)
                numbers.append(replacement["number"] if sibling.id == target.id else number)
            if len(numbers) != len(set(numbers)):
                raise ValueError("corrected Round numbers must be unique within a Map Game")
        for key in ("setup_start_ms", "live_start_ms", "resolution_ms"):
            value = replacement.get(key)
            if value is not None and not _is_non_negative_int(value):
                raise ValueError(f"{key} must be a non-negative integer or null")
        setup = replacement.get(
            "setup_start_ms", effective.get("setup_start_ms", target.setup_start_ms)
        )
        live = replacement.get(
            "live_start_ms", effective.get("live_start_ms", target.live_start_ms)
        )
        resolution = replacement.get(
            "resolution_ms", effective.get("resolution_ms", target.resolution_ms)
        )
        if live is not None and setup is not None and live < setup:
            raise ValueError("live_start_ms cannot precede setup_start_ms")
        if resolution is not None and live is not None and resolution < live:
            raise ValueError("resolution_ms cannot precede live_start_ms")
        winner = replacement.get("winner")
        if winner is not None and (not isinstance(winner, str) or not winner.strip()):
            raise ValueError("winner must be a non-empty string")
    elif correction_kind == "round_observations":
        _validate_round_observations(
            session,
            game,
            target,
            replacement,
            effective,
            artifacts,
        )
    elif correction_kind == "side" and replacement.get("side") not in {"attack", "defense"}:
        raise ValueError("side must be attack or defense")


def _validate_round_observations(
    session: Any,
    game: MapGame,
    target: Round,
    replacement: Mapping[str, Any],
    effective: Mapping[str, Any],
    artifact_store: ArtifactStore | None,
) -> None:
    values = replacement.get("observations")
    complete_killfeed = replacement.get("reviewed_scope_complete_round_killfeed")
    reviewed_labels_sha256 = replacement.get("reviewed_labels_sha256")
    if not isinstance(values, list) or (not values and complete_killfeed is not True):
        raise ValueError("round observations must be non-empty unless the reviewed killfeed is complete")
    if complete_killfeed is not None and (
        complete_killfeed is not True or not is_sha256(reviewed_labels_sha256)
    ):
        raise ValueError("complete reviewed killfeed requires its reviewed label hash")
    if complete_killfeed is True:
        _validate_reviewed_label_provenance(session, game, target, values, reviewed_labels_sha256, artifact_store, effective)
    allowed = {
        "id",
        "timestamp_ms",
        "kind",
        "value",
        "evidence_ids",
        "player",
        "team_role",
        "location",
        "attributes",
    }
    setup_start_ms = effective.get("setup_start_ms", target.setup_start_ms)
    round_end_ms = effective.get(
        "end_ms", target.metadata_json.get("end_ms", target.resolution_ms)
    )
    intervals = _effective_interval_rows(session, game.series.segment_id)
    clip_bounds = _round_clip_bounds(game.rounds, list(session.scalars(select(GroundTruthCorrection).where(
        GroundTruthCorrection.map_game_id == game.id).order_by(GroundTruthCorrection.id))), target)
    source_sha256 = game.series.segment.source.content_sha256
    evidence_ids = {
        evidence_id
        for value in values
        if isinstance(value, Mapping)
        for evidence_id in value.get("evidence_ids", [])
        if isinstance(evidence_id, str)
    }
    artifacts = {row.sha256: row for row in session.scalars(select(Artifact).where(Artifact.sha256.in_(evidence_ids)))}
    source_artifacts = set(
        session.scalars(
            select(Source.content_sha256).where(Source.content_sha256.in_(evidence_ids))
        )
    )
    if set(artifacts) != evidence_ids or source_artifacts:
        raise ValueError("round observation evidence must resolve to non-source artifacts")
    if evidence_ids and artifact_store is None:
        raise ValueError("source-bound evidence verification requires an artifact store")
    bindings = list(session.scalars(select(SourceEvidence).where(
        SourceEvidence.source_id == game.series.segment.source_id,
        SourceEvidence.source_sha256 == source_sha256,
        SourceEvidence.artifact_id.in_([row.id for row in artifacts.values()])))) if evidence_ids else []
    ids = []
    intact: set[str] = set()
    for value in values:
        if not isinstance(value, Mapping) or set(value) - allowed:
            raise ValueError("round observations contain unsupported fields")
        identifier = value.get("id")
        timestamp_ms = value.get("timestamp_ms")
        kind = value.get("kind")
        evidence = value.get("evidence_ids")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("round observations require an id")
        if not _is_non_negative_int(timestamp_ms):
            raise ValueError("round observation timestamps must be non-negative")
        if setup_start_ms is not None and timestamp_ms < setup_start_ms:
            raise ValueError("round observation precedes its owning Round")
        if isinstance(round_end_ms, int) and timestamp_ms >= round_end_ms:
            raise ValueError("round observation must precede its owning Round end")
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("round observations require a kind")
        if not isinstance(value.get("value"), str) or not value["value"].strip():
            raise ValueError("round observations require a value")
        if value.get("team_role") not in {"target_team", "opponent"} and not (
                value.get("team_role") == "unknown" and kind == "spike_plant"
                and complete_killfeed is True and value.get("player") is None and value.get("location") is None
                and value.get("value") == "planted" and isinstance(value.get("attributes"), Mapping)
                and set(value["attributes"]) == {"source_sha256", "reviewed_label_objective", "reviewed_labels_sha256", "source_timestamp_ms"}
                and value["attributes"].get("reviewed_label_objective") == "plant"
                and value["attributes"].get("reviewed_labels_sha256") == reviewed_labels_sha256
                and _is_non_negative_int(value["attributes"].get("source_timestamp_ms"))):
            raise ValueError("round observation team_role must be target_team, opponent, or a label-bound neutral spike plant")
        if not isinstance(evidence, list) or not evidence or any(
            not isinstance(row, str) or not row.strip() for row in evidence
        ):
            raise ValueError("round observations require evidence identifiers")
        if not isinstance(value.get("attributes", {}), Mapping):
            raise ValueError("round observation attributes must be an object")
        attributes = value.get("attributes", {})
        if "reviewed_label_objective" in attributes and not (
                value.get("team_role") == "unknown" and kind == "spike_plant"):
            raise ValueError("label-bound plant must remain team-neutral")
        if attributes.get("source_sha256") != source_sha256:
            raise ValueError("round observation evidence does not match its Map Game source")
        if not _timestamp_is_live(timestamp_ms, target.id, intervals):
            raise ValueError("round observation is outside effective live Round evidence")
        for evidence_id in evidence:
            artifact = artifacts[evidence_id]
            matched = artifact.media_type == "video/mp4" and any(binding.artifact_id == artifact.id
                and _clip_certifies(binding, timestamp_ms, target.id, clip_bounds, intervals) for binding in bindings)
            if not matched:
                raise ValueError("evidence is not bound to this source and live Round interval")
            if evidence_id not in intact and not _artifact_is_intact(artifact_store, artifact):
                raise ValueError("source-bound evidence failed integrity verification")
            intact.add(evidence_id)
        spike_death = (
            kind == "spike_detonation_death"
            or attributes.get("cause") == "spike_detonation"
            or attributes.get("ordinary_kill") is False
        )
        if kind == "kill" and spike_death:
            raise ValueError("spike detonation deaths cannot be ordinary kills")
        if kind == "spike_detonation_death" and not (
            attributes.get("cause") == "spike_detonation"
            and attributes.get("ordinary_kill") is False
        ):
            raise ValueError("spike detonation deaths require an explicit non-kill cause")
        ids.append(identifier)
    if len(ids) != len(set(ids)):
        raise ValueError("round observation ids must be unique")


def _validate_reviewed_label_provenance(session: Any, game: MapGame, target: Round, values: list,
                                        label_hash: str, artifact_store: ArtifactStore | None, effective: Mapping[str, Any]) -> None:
    artifact = session.scalar(select(Artifact).where(Artifact.sha256 == label_hash))
    if artifact_store is None or artifact is None or artifact.media_type not in {"application/vnd.wayfinder.reviewed-labels+json", "application/json"}:
        raise ValueError("complete reviewed killfeed requires a stored source-bound reviewed label document")
    try:
        path = artifact_store.resolve(ArtifactReference(artifact.sha256, artifact.relative_path, artifact.size_bytes, artifact.media_type))
        content = path.read_bytes()
        if len(content) != artifact.size_bytes or hashlib.sha256(content).hexdigest() != artifact.sha256:
            raise ValueError("label hash mismatch")
        label = json.loads(content)
        if not isinstance(label, Mapping):
            raise ValueError("label must be an object")
        scope = label.get("reviewed_round_scope", {})
        round_number = str(effective.get("number", target.number))
        kills = label.get("killfeed_events")
        deaths = label.get("spike_detonation_deaths")
        if (label.get("schema_version") != "candidate-1.1" or label.get("source_sha256") != game.series.segment.source.content_sha256
                or label.get("map_game_ordinal") != game.ordinal or not isinstance(label.get("reviewer"), str)
                or not label["reviewer"].strip() or not isinstance(scope, Mapping)
                or scope.get("review_status") != "human_reviewed" or not isinstance(scope.get("round_ids"), list)
                or any(not isinstance(value, str) or not value.isdigit() or value != str(int(value)) or int(value) < 1 for value in scope["round_ids"])
                or len(scope["round_ids"]) != len(set(scope["round_ids"]))
                or scope.get("round_count") != len(scope["round_ids"]) or round_number not in scope["round_ids"]
                or not isinstance(kills, list) or not isinstance(deaths, list)
                or any(not isinstance(row, Mapping) for row in (*kills, *deaths))):
            raise ValueError("label scope mismatch")
        counts = scope.get("killfeed_event_counts")
        if (not isinstance(counts, Mapping) or set(counts) != set(scope["round_ids"])
                or any(type(count) is not int or count < 0 for count in counts.values())
                or Counter(row.get("round_id") for row in kills) != Counter({key: count for key, count in counts.items() if count})
                or any(row.get("round_id") not in scope["round_ids"] for row in deaths)
                or any(not isinstance(row, Mapping) or not isinstance(row.get("attributes", {}), Mapping)
                       or type(row.get("timestamp_ms")) is not int for row in values)):
            raise ValueError("label or correction rows are invalid")
        if any(row.get("kind") == "combat" or (row.get("attributes", {}).get("vision_kind") == "kill" and row.get("kind") != "kill")
               or (row.get("attributes", {}).get("cause") == "spike_detonation" and row.get("kind") != "spike_detonation_death") for row in values):
            raise ValueError("complete labels require canonical combat kinds")
        if (any(row.get("review_status") != "human_reviewed" or type(row.get("timestamp_ms")) is not int
                or row["timestamp_ms"] < 0 or type(row.get("source_timestamp_ms")) is not int or row["source_timestamp_ms"] < 0
                or not isinstance(row.get("evidence"), str) or not row["evidence"].startswith("crop-sha256:")
                or not is_sha256(row["evidence"].removeprefix("crop-sha256:"))
                or any(not isinstance(row.get(key), str) or not row[key].strip() for key in ("killer", "victim"))
                for row in kills)
                or any(row.get("review_status") != "human_reviewed" or row.get("cause") != "spike_detonation"
                       or row.get("ordinary_kills") is not False or type(row.get("start_ms")) is not int
                       or type(row.get("end_ms")) is not int or row["start_ms"] < 0 or row["end_ms"] <= row["start_ms"]
                       or type(row.get("source_start_ms")) is not int or type(row.get("source_end_ms")) is not int
                       or row["source_start_ms"] < 0 or row["source_end_ms"] <= row["source_start_ms"]
                       or not isinstance(row.get("tactical_interpretation"), str) or not row["tactical_interpretation"].strip()
                       or not isinstance(row.get("players"), list) or not row["players"]
                       or any(not isinstance(player, str) or not player.strip() for player in row["players"])
                       for row in deaths)):
            raise ValueError("label events are not reviewed")
        expected_kills = Counter((row["timestamp_ms"], row["killer"], row["victim"]) for row in kills if row.get("round_id") == round_number and row.get("review_status") == "human_reviewed")
        actual_kills = Counter((row["timestamp_ms"], row.get("attributes", {}).get("killer"), row.get("attributes", {}).get("victim")) for row in values if isinstance(row, Mapping) and row.get("kind") == "kill")
        expected_deaths = Counter((row["start_ms"], player) for row in deaths if row.get("round_id") == round_number and row.get("review_status") == "human_reviewed" and row.get("cause") == "spike_detonation" and row.get("ordinary_kills") is False for player in row["players"])
        actual_deaths = Counter((row["timestamp_ms"], row.get("player")) for row in values if isinstance(row, Mapping) and row.get("kind") == "spike_detonation_death")
        objectives = label.get("objective_events", [])
        if not isinstance(objectives, list) or any(not isinstance(row, Mapping) for row in objectives):
            raise ValueError("objective labels are invalid")
        expected_plants = Counter((row.get("timestamp_ms"), row.get("source_timestamp_ms")) for row in objectives
            if row.get("round_id") == round_number and row.get("event") == "plant" and row.get("review_status") == "human_reviewed"
            and type(row.get("timestamp_ms")) is int and row["timestamp_ms"] >= 0
            and type(row.get("source_timestamp_ms")) is int and row["source_timestamp_ms"] >= 0
            and ("source_offset_ms" not in label or (type(label["source_offset_ms"]) is int
                and label["source_offset_ms"] >= 0 and row["source_timestamp_ms"] == row["timestamp_ms"] + label["source_offset_ms"])))
        actual_plants = Counter((row["timestamp_ms"], row.get("attributes", {}).get("source_timestamp_ms")) for row in values
            if row.get("team_role") == "unknown" and row.get("kind") == "spike_plant")
        if actual_plants - expected_plants:
            raise ValueError("plant does not match its reviewed label")
        if counts[round_number] != sum(expected_kills.values()) or expected_kills != actual_kills or expected_deaths != actual_deaths:
            raise ValueError("label events do not match the correction")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ValueError("complete reviewed killfeed label provenance is invalid") from error


def _effective_round_span(rounds: Iterable[Round], corrections: list[GroundTruthCorrection], round_: Round) -> tuple[Any, Any]:
    """Corrected setup start and the end of a Round, which the next corrected setup may bring forward."""
    starts = {row.id: effective_replacement(corrections, target_type="rounds", target_id=row.id).get(
        "setup_start_ms", row.setup_start_ms) for row in rounds}
    start, end = starts[round_.id], (round_.metadata_json or {}).get("end_ms")
    later = [value for value in starts.values()
             if _is_non_negative_int(start) and _is_non_negative_int(value) and value > start]
    return start, min([*later, *([end] if _is_non_negative_int(end) else [])], default=end)


def _round_clip_bounds(rounds: Iterable[Round], corrections: list[GroundTruthCorrection],
                       round_: Round) -> tuple[int | None, int | None]:
    """Footage a clip must stay inside to certify this Round; None where the Round has no known bound."""
    start, end = _effective_round_span(rounds, corrections, round_)
    effective = effective_replacement(corrections, target_type="rounds", target_id=round_.id)
    if start is None:
        start = effective.get("live_start_ms", round_.live_start_ms)
    if not _is_non_negative_int((round_.metadata_json or {}).get("end_ms")):
        resolution = effective.get("resolution_ms", round_.resolution_ms)
        end = min((value for value in (end, resolution) if _is_non_negative_int(value)), default=None)
    return start, end


def _clip_certifies(binding: SourceEvidence, timestamp_ms: int, round_id: int,
                    bounds: tuple[int | None, int | None], intervals: list[dict[str, Any]]) -> bool:
    start, end = bounds
    return ((start is None or binding.start_ms >= start) and (end is None or binding.end_ms <= end)
            and binding.start_ms <= timestamp_ms < binding.end_ms
            and _clip_is_live(binding.start_ms, binding.end_ms, round_id, intervals))


def _clip_is_live(start: int, end: int, round_id: int, intervals: list[dict[str, Any]]) -> bool:
    if any(row["broadcast_state"] != "live_observer_feed"
           and row["start_ms"] < end and row["end_ms"] > start for row in intervals):
        return False
    cursor = start
    for row in sorted(intervals, key=lambda item: item["start_ms"]):
        if row["round_id"] == round_id and row["broadcast_state"] == "live_observer_feed" and row["start_ms"] <= cursor < row["end_ms"]:
            cursor = max(cursor, row["end_ms"])
            if cursor >= end:
                return True
    return False


def _effective_interval_rows(
    session: Any,
    segment_id: int,
    corrections: list[GroundTruthCorrection] | None = None,
) -> list[dict[str, Any]]:
    intervals = list(
        session.scalars(
            select(StateInterval)
            .where(StateInterval.segment_id == segment_id)
            .order_by(StateInterval.start_ms, StateInterval.id)
        )
    )
    interval_ids = [row.id for row in intervals]
    if corrections is None:
        corrections = list(
            session.scalars(
                select(GroundTruthCorrection)
                .where(
                    GroundTruthCorrection.target_type == "state_intervals",
                    GroundTruthCorrection.target_id.in_(interval_ids),
                )
                .order_by(GroundTruthCorrection.id)
            )
        )
    rows = []
    for interval in intervals:
        value = {
            "id": interval.id,
            "round_id": interval.round_id,
            "start_ms": interval.start_ms,
            "end_ms": interval.end_ms,
            "broadcast_state": interval.broadcast_state,
        }
        value.update(
            effective_replacement(
                corrections, target_type="state_intervals", target_id=interval.id
            )
        )
        rows.append(value)
    return rows


def _validate_effective_intervals(
    session: Any, target: StateInterval, replacement: Mapping[str, Any]
) -> None:
    rows = _effective_interval_rows(session, target.segment_id)
    for row in rows:
        if row["id"] == target.id:
            row.update(replacement)
    previous_end = -1
    for row in sorted(rows, key=lambda value: (value["start_ms"], value["end_ms"], value["id"])):
        if row["start_ms"] < previous_end:
            raise ValueError("corrected broadcast intervals must not overlap")
        previous_end = row["end_ms"]


def _timestamp_is_live(
    timestamp_ms: int, round_id: int, intervals: list[dict[str, Any]]
) -> bool:
    live = any(
        row["round_id"] == round_id
        and row["broadcast_state"] == "live_observer_feed"
        and row["start_ms"] <= timestamp_ms < row["end_ms"]
        for row in intervals
    )
    replay = any(
        row["broadcast_state"] in {"replay", "replay_transition"}
        and row["start_ms"] <= timestamp_ms < row["end_ms"]
        for row in intervals
    )
    return live and not replay


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _original_value(target_type: str, target: Any) -> dict[str, Any]:
    if target_type == "detections":
        return {
            "label": target.label,
            "output_json": target.output_json,
            "detector_key": target.detector_key,
            "detector_confidence": target.detector_confidence,
        }
    if target_type == "observations":
        return {
            "kind": target.kind,
            "value_json": target.value_json,
            "source_timestamp_ms": target.source_timestamp_ms,
            "reviewed": target.reviewed,
        }
    if target_type == "state_intervals":
        return {
            "start_ms": target.start_ms,
            "end_ms": target.end_ms,
            "broadcast_state": target.broadcast_state,
            "game_state": target.game_state,
            "round_stage": target.round_stage,
            "evidence": target.evidence_json,
        }
    if target_type == "map_games":
        return {
            "official_map": target.official_map,
            "metadata": target.metadata_json,
            "target_team": target.series.target_team,
            "opponent": target.series.opponent,
        }
    return {
        "number": target.number,
        "setup_start_ms": target.setup_start_ms,
        "live_start_ms": target.live_start_ms,
        "resolution_ms": target.resolution_ms,
        "winner": target.winner,
        "metadata": target.metadata_json,
    }
