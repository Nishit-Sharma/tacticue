from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, NamedTuple, Sequence

from sqlalchemy import Integer, LargeBinary, cast, delete, func, select, text, update
from sqlalchemy.exc import OperationalError

from wayfinder import reader_version
from wayfinder.analysis import (
    AnalysisObservation,
    RoundContext,
    build_dossier,
    derive_round_tactics,
    derive_tactical_claims,
    rank_counterplay,
    tactical_observations,
)
from wayfinder.analysis.aggregate import round_won
from wayfinder.analysis.dossier import STRENGTHS_NOT_CHECKED
from wayfinder.analysis.tactics import _outcome_claims
from wayfinder.artifacts import ArtifactReference, ArtifactStore, VerifiedFile, file_sha256, is_sha256
from wayfinder.domain import (
    Artifact,
    Detection,
    GroundTruthCorrection,
    MapGame,
    Observation,
    RawSample,
    Round,
    Segment,
    Series,
    Source,
    SourceEvidence,
    SourcePublication,
    StageRun,
    StateInterval,
    now_ms,
)
from wayfinder.corrections import effective_replacement
from wayfinder.extraction.automatic_broadcast import AutomaticCandidateStream
from wayfinder.extraction.broadcast_signals import (
    BroadcastInterval,
    BroadcastSample,
    BroadcastState,
    extract_broadcast_intervals,
)
from wayfinder.extraction.clips import ClipRefused, ClipSpec, EvidenceClip, evidence_clip, regenerate_clip
from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.decode import (
    DecodePlan,
    probe_duration_ms,
    probe_readable_end_ms,
    visit_selective,
)
from wayfinder.extraction.hud import HUDSignal
from wayfinder.extraction.killfeed import TextRecognitionUnavailable
from wayfinder.extraction.layouts import LayoutProfile, crop_region, frame_pixel_array, load_layout_registry
from wayfinder.extraction.observations import ExtractedObservation, ObservationKind
from wayfinder.extraction.layout_recognition import LAYOUT_RULE_VERSION, SCOREBOARD_TYPES, SIZES, recognize_layout
from wayfinder.extraction.scoreboard import (
    SCOREBOARD_READER_VERSION,
    TEXT_FAILED,
    ScoreboardUnavailable,
    read_scoreboard,
    supports_scoreboard,
)
from wayfinder.extraction.vision import (
    VisionExtractionResult,
    analysis_value,
    clock_text,
    event_text,
    detected_fact_dict,
    evidence_payload,
    extract_candidate as extract_vision_candidate,
    jsonable,
    load_production_vision_adapters,
    roster,
    stable_digest,
    validate_provenance,
    _layout_path,
)
from wayfinder.game_state import reconstruct_game_state
from wayfinder.ingest import Ingestor
from wayfinder.jobs import JobRunner
from wayfinder.indexer import IndexSample, MetadataCatalog, build_broadcast_index
from wayfinder.notices import Notice, NoticeKind
from wayfinder.pipeline import BroadcastIndexPipeline
from wayfinder.reviewed_manifest import (
    NO_COMPANION,
    collapse_repeated_observations,
    index_samples,
    load_companion,
    load_companion_file,
    manifest_digest,
    metadata_catalog,
    prepare_observations,
    reviewed_observations,
    reviewed_tactical_coverage,
    reviewed_veto,
    round_signals,
    unavailable_manifest,
    validate_media_bounds,
    validate_observation_windows,
)
from wayfinder.review import (
    ReviewService,
    _clip_certifies,
    _effective_interval_rows,
    _extracted_by,
    _published_analysis,
    _round_clip_bounds,
    coverage_spans,
    games_of_teams,
    published_extraction,
    published_maps,
    report_publication,
    report_scope_games,
    tactical_baseline,
    tactical_baseline_runs,
)
from wayfinder.official_data import OfficialData, OfficialDataUnavailable, remove_key, save_key, tidy_key
from wayfinder.official_match import (
    TRY_LATER,
    Match,
    NoMatch,
    SavedMatch,
    ShownMap,
    check_rounds,
    chosen_again,
    event_facts,
    event_name,
    find_match,
    killfeed_texts,
    left_out,
    map_part,
    match_file,
    matches_file,
    of_event,
    one_event,
    picked,
    recorded_series,
    same_part,
    settle,
    shown_again,
    shown_maps,
)
from wayfinder.recorded_context import RecordedContext, default_recorded_context, waiting_choices
from backend.machine_read import MachineReadReport, machine_read_report, map_place, opponent_name, saved_notices
from backend.recompute import list_map_games, recompute_correction, saved_observation
from wayfinder.rounds import CompletionStatus, MapGameState, OfficialRound
from wayfinder.scoreboard_rounds import EDGE_STEP_MS, NOTHING_READ, SAMPLE_MS, read_timeline
from wayfinder.stage_input import StageInput
from wayfinder.store import WayfinderStore


logger = logging.getLogger(__name__)
_EVIDENCE_MEDIA_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "video/mp4",
    "video/webm",
    "video/x-matroska",
}
# Each encoder already uses several cores, so a few at a time keep the machine busy.
_CLIP_WORKERS = 4
# Checking a clip reads the whole file, which is mostly waiting for the disk.
_HASH_WORKERS = 8
# The type of a saved search result that names something from GRID.
_FROM_GRID = "application/vnd.wayfinder.official-match+json"
_OTHER_EVENT = "The official match that fits belongs to another event than the one you chose"
_KEPT = "{}: the result of the earlier run was kept, because"
_KEPT_FOR_CORRECTION = ("a person corrected this map, so it keeps the readings that the corrections were made on. "
                        "A newer version of the reader exists.")
_CORRECTED_MAP_LOST = ("{} a person corrected this map, and the newer version of the reader does not find it as the same map in "
                       "the same part of the recording")
_CORRECTED_MAP_SHARED = "{} a person corrected this map, and the newer version of the reader finds another map in a part of it"
# A map that a newer reader finds may start or end this much earlier or later. That is less than any round lasts.
_SAME_MAP_MS = 10_000
_NEWER_READER = ("A newer version of the app has read this recording, so its result was kept. "
                 "Update this app, then run the recording again")
_CORRECTED_ANALYSIS_KEPT = ("this recording has saved corrections, so its report keeps the analysis they were made on; "
                            "the new analysis read it differently and was not used")


@dataclass(frozen=True)
class _Scoreboard:
    """What the app read from a recording's scoreboard, and the plain reasons for what it could not."""

    readings: tuple[HUDSignal, ...] = ()
    layout: LayoutProfile | None = None
    # The layout file that was used, when it is not the one for the recording's hash.
    layout_path: Path | None = None
    key: str = ""
    summary: Mapping[str, object] = field(default_factory=dict)
    unknowns: tuple[str, ...] = ()
    unread_frames: int = 0

    @property
    def seen(self) -> bool:
        return any(row.overlay_present for row in self.readings)

    def index_samples(self) -> Iterator[IndexSample]:
        for row in self.readings:
            yield IndexSample(BroadcastSample(
                row.timestamp_ms, hud=row, observer_feed=row.overlay_present, confidence=row.confidence
            ))


class _IncompleteReadings(RuntimeError):
    """Scoreboard readings with frames whose text could not be read. This run may use them, but none may reuse them."""

    def __init__(self, message: str, saved: Mapping[str, Any]):
        super().__init__(message)
        self.saved = saved


class _MatchInUse(RuntimeError):
    """A person's work belongs to the match a recording has, so it cannot get another one."""


class _UnreadPictures(RuntimeError):
    """Text recognition failed where it could have changed the decision, so the decision is not saved."""


class LocalWorkflowService:
    """Local workflow API over the existing durable Wayfinder services."""

    def __init__(
        self,
        store: WayfinderStore,
        artifacts: ArtifactStore,
        recorded_context: RecordedContext | None = None,
        vision_adapters: Mapping[str, Any] | None = None,
        reviewed_companions: Mapping[str, Path] | None = None,
        official: OfficialData | None = None,
    ):
        """Without official, the app looks for no match itself and asks no service."""

        self.official = official
        # The searches that run now, by batch and recording, with how many matches they have looked at.
        self._searched: dict[tuple[str, int], tuple[int, int] | None] = {}
        self._context_lock = threading.Lock()
        self.store = store
        self.artifacts = artifacts
        self.runner = JobRunner(store)
        self.ingestor = Ingestor(store=store, artifacts=artifacts)
        self._evidence_clip_cache: dict[str, EvidenceClip] = {}
        self._evidence_files: dict[str, VerifiedFile] = {}
        self._result_sources: dict[int | None, int] = {}
        self._shown: tuple[Any, dict[tuple[str, str], set[int]]] = None, {}
        self.recorded_context = recorded_context or default_recorded_context(
            Path(__file__).resolve().parents[1], official.matches if official else None
        )
        self.vision_adapters = dict(vision_adapters or {})
        self.reviewed_companions = {
            str(Path(source).expanduser().resolve()): Path(path).expanduser().resolve()
            for source, path in dict(reviewed_companions or {}).items()
        }

    @classmethod
    def production(
        cls,
        store: WayfinderStore,
        artifacts: ArtifactStore,
        *,
        root: Path,
        manifest_path: Path | None = None,
        manifest_sha256: str | None = None,
        cache_root: Path | None = None,
        reviewed_companions: Mapping[str, Path] | None = None,
        official: OfficialData | None = None,
    ) -> "LocalWorkflowService":
        return cls(
            store,
            artifacts,
            vision_adapters=load_production_vision_adapters(
                root,
                manifest_path=manifest_path,
                manifest_sha256=manifest_sha256,
                cache_root=cache_root,
            ),
            reviewed_companions=reviewed_companions,
            official=official,
        )

    def _other_spellings(self, target_team: str, meta_window_id: str, corrected_source: int | None = None) -> str:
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

    def meta_windows(self) -> list[dict[str, Any]]:
        return self.recorded_context.choices()

    def submit_batch(
        self, *, sources: Iterable[str], target_team: str, meta_window_id: str, match_known: bool = False,
        lost: Mapping[int, str] | None = None,
    ) -> dict[str, Any]:
        """lost names, for a source, the matches that a person's choice took away. Its report says so."""

        rows = [str(source).strip() for source in sources if str(source).strip()]
        if not rows:
            raise ValueError("Add at least one local path or supported video URL")
        if len(rows) > 100:
            raise ValueError("A batch can contain at most 100 sources")
        team = " ".join(target_team.split())
        window = " ".join(meta_window_id.split())
        if not team or not window and self.official is None:
            raise ValueError("Target Team and Meta Window are required")
        if len(team) > 128:
            raise ValueError("Target Team must be 128 characters or fewer")
        if len(window) > 256:
            raise ValueError("Meta Window must be 256 characters or fewer")
        # Without a window, the match that the app finds gives it.
        if window:
            self.recorded_context.resolve_window(window)
        elif not match_known and not self.official.has_key():
            if self.official.key_saved():
                raise ValueError("The saved GRID key cannot be read. Unlock the Keychain, or choose the event in Meta Window")
            raise ValueError("Choose the event in Meta Window, or save a GRID key so that the app can find it")
        if len(self.recorded_context.metadata.teams_named(team)) > 1:
            raise ValueError(self.recorded_context.team_doubt(team))
        team = self.recorded_context.report_team(team)

        batch_id = str(uuid.uuid4())
        job_key = self._batch_key(batch_id)
        common = {"target_team": team, "meta_window_id": window}
        self.store.get_or_create_stage_run(
            job_key=job_key,
            stage_key="batch",
            idempotency_key=job_key,
            input_json={**common, "sources": rows},
        )
        for index, source in enumerate(rows):
            self.store.get_or_create_stage_run(
                job_key=job_key,
                stage_key=f"source:{index}",
                idempotency_key=f"{job_key}:source:{index}:{_digest(source)}",
                input_json={**common, "source": source, "index": index, **({"lost": lost[index]} if lost and index in lost else {})},
            )
        return self.batch(batch_id)

    def recoverable_batch_ids(self) -> list[str]:
        with self.store.session() as session:
            job_keys = list(
                session.scalars(
                    select(StageRun.job_key)
                    .where(
                        StageRun.stage_key == "batch",
                        StageRun.status.in_(("pending", "running")),
                        StageRun.stale.is_(False),
                    )
                    .order_by(StageRun.id)
                )
            )
        return [job_key.removeprefix("batch:") for job_key in job_keys]

    def prepare_batch_recovery(self, batch_id: str) -> int:
        try:
            with self.store.process_lock("batch", batch_id, blocking=False):
                return self._prepare_batch_recovery_locked(batch_id)
        except BlockingIOError:
            return 0

    def _prepare_batch_recovery_locked(self, batch_id: str) -> int:
        job_key = self._batch_key(batch_id)
        runs = self.store.stage_runs_for_job(job_key)
        batch_run = next((row for row in runs if row.stage_key == "batch"), None)
        if batch_run is None:
            raise ValueError("Batch not found")
        if batch_run.status not in {"pending", "running"}:
            return 0
        return self.store.reset_running_stage_runs(job_key)

    def _begin_source_publication(self, source_id: int, target_team: str, meta_window_id: str) -> None:
        team = target_team.casefold()
        with self.store.session() as session:
            existing = session.scalar(select(SourcePublication).where(
                SourcePublication.source_id == source_id, SourcePublication.target_team == team,
                SourcePublication.meta_window_id == meta_window_id))
        # A published source keeps serving its last good result while a rerun is unfinished.
        if existing is None:
            self.store.set_source_publication(source_id, target_team, meta_window_id, "pending")

    def _refuse_lost_maps(self, keep: Collection[int], candidates: Iterable[Any]) -> None:
        """Stop when a newer reader no longer finds each map to keep where the older one found it, as the same map."""
        others, kept = list(candidates), []
        with self.store.session() as session:
            for game in session.scalars(select(MapGame).where(MapGame.id.in_(keep))):
                saved = game.series.segment
                same = next((row for row in others
                             if (row.series_key, row.ordinal or 1) == (game.series.external_id, game.ordinal)
                             and max(abs(row.start_ms - saved.start_ms), abs(row.end_ms - saved.end_ms)) <= _SAME_MAP_MS), None)
                if same is None:
                    raise RuntimeError(_CORRECTED_MAP_LOST.format(_KEPT.format(game.official_map)))
                others.remove(same)
                # Between two maps lies a part without play, and where it is divided can move a little.
                played = session.execute(select(func.min(StateInterval.start_ms), func.max(StateInterval.end_ms)).join(
                    Round, StateInterval.round_id == Round.id).where(Round.map_game_id == game.id)).one()
                kept.append((game.official_map, *(played if None not in played else (saved.start_ms, saved.end_ms))))
        # The rounds of a kept map stay where the older reader found them, so a newly read map must not share a part of them.
        for official_map, start_ms, end_ms in kept:
            if any(row.start_ms < end_ms and start_ms < row.end_ms for row in others):
                raise RuntimeError(_CORRECTED_MAP_SHARED.format(_KEPT.format(official_map)))

    @staticmethod
    def _published(session: Any, source_id: int, target_team: str, meta_window_id: str) -> Mapping[str, Any]:
        """The published analysis of a recording for one report, or nothing."""
        publication = session.scalar(select(SourcePublication).where(
            SourcePublication.source_id == source_id, SourcePublication.target_team == target_team.casefold(),
            SourcePublication.meta_window_id == meta_window_id))
        return publication and _published_analysis(session, publication) or {}

    def _refuse_publication(self, session: Any, source_id: int, target_team: str, meta_window_id: str,
                            baselines: Mapping[int, Mapping[str, int]]) -> None:
        """Runs in the step that publishes, so nothing can change between this look and the new result."""
        self._refuse_newer_result(session, source_id, target_team, meta_window_id)
        _refuse_changed_corrected_baseline(session, baselines)
        for game_id in baselines:
            game = session.get(MapGame, game_id)
            if game is not None and (state := game.metadata_json.get("machine_state")):
                # Kept beside the result, so that it still counts when the file of the result is damaged.
                game.metadata_json = {**game.metadata_json, "machine_state": {
                    **state, "reader_version": reader_version.READER_VERSION}}

    @staticmethod
    def _refuse_newer_result(session: Any, source_id: int, target_team: str, meta_window_id: str) -> None:
        """Stop when a newer reader has read this recording for this report, also when nothing else of its result can be read."""
        publication = session.scalar(select(SourcePublication).where(
            SourcePublication.source_id == source_id, SourcePublication.target_team == target_team.casefold(),
            SourcePublication.meta_window_id == meta_window_id))
        if publication is not None and publication.result_artifact_id and publication.artifact_root:
            path = Path(publication.artifact_root) / session.get(Artifact, publication.result_artifact_id).relative_path
            try:
                analysis = json.loads(path.read_bytes())["analysis"]
            except (OSError, ValueError, KeyError, TypeError):
                analysis = {}
            _refuse_newer(analysis if isinstance(analysis, Mapping) else {})
        for game in session.scalars(select(MapGame).join(Series).join(Segment).where(Segment.source_id == source_id)):
            if (game.series.target_team.casefold(), game.metadata_json.get("meta_window_id")) == (
                    target_team.casefold(), meta_window_id):
                _refuse_newer(game.metadata_json.get("machine_state") or {})

    def _recover_source_analysis(self, source_id: int, source_sha256: str) -> None:
        # The source lock proves these baseline workers no longer own this source.
        with self.store.session() as session:
            game_ids = set(session.scalars(select(MapGame.id).join(Series).join(Segment).where(Segment.source_id == source_id)))
            runs = list(session.scalars(select(StageRun).where(StageRun.status == "running")))
            source_stages = {"reviewed_override_manifest", "reviewed_companion_revision", "scoreboard_layout", "scoreboard_readings", "broadcast_index", "automatic_broadcast_index"}
            map_stages = {"canonical_game_state", "deep_observations", "tactical_claims", "tactical_baseline", "vision_detections", "vision_observations"}
            for run in runs:
                inputs = run.input_json or {}
                source_owned = (run.stage_key in source_stages and (inputs.get("source_key") == source_sha256 or inputs.get("source_id") == source_id)) or (
                    run.stage_key == "dossier" and run.job_key.startswith(f"progressive:{source_sha256}:"))
                baseline_owned = run.map_game_id in game_ids and not inputs.get("correction_id") and (
                    run.stage_key in map_stages or (run.stage_key == "dossier" and inputs.get("map_game_ids") == [run.map_game_id]))
                if source_owned or baseline_owned:
                    session.execute(update(StageRun).where(StageRun.id == run.id, StageRun.status == "running", StageRun.updated_at_ms == run.updated_at_ms).values(
                        status="pending", error=None, updated_at_ms=max(now_ms(), run.updated_at_ms + 1)))

    def _refresh_corrected_report(self, batch: Mapping[str, Any], map_game_ids: Iterable[int],
                                  baselines: Mapping[int, Mapping[str, int]]) -> None:
        """Extend the report of a window corrected on an earlier recording to the ones just analyzed."""
        with self.store.session() as session:
            published = published_maps(session, [
                game for game in report_scope_games(session, batch["target_team"], batch["meta_window_id"])
                if game.id not in map_game_ids])
            latest = session.scalar(select(GroundTruthCorrection).where(
                GroundTruthCorrection.map_game_id.in_([*published, *map_game_ids])
            ).order_by(GroundTruthCorrection.id.desc()).limit(1))
        if latest is None or latest.map_game_id not in published:
            return
        try:
            recompute_correction(store=self.store, artifacts=self.artifacts, runner=self.runner, correction=latest,
                                 veto_trends=self.recorded_context.team_map_profiles(batch["meta_window_id"]),
                                 baselines=baselines)
        except Exception as error:
            # The earlier recording is at fault, so the new one still publishes and the shared report stays withheld.
            logger.warning("report for corrected Map Game %s was not refreshed: %s", latest.map_game_id, error)

    def run_batch(self, batch_id: str) -> None:
        with self.store.process_lock("batch", batch_id):
            self._run_batch_locked(batch_id)

    def _find_matches(self, batch_id: str) -> list[str]:
        """Look for the official match of every recording, before the analysis needs its teams and event.

        Returns what went wrong with a recording that could not be read."""

        problems = []
        job_key = self._batch_key(batch_id)
        for source in self.batch(batch_id)["sources"]:
            index = source["index"]
            try:
                self.runner.run_stage(
                    job_key=job_key,
                    stage_key=f"official_match:{index}",
                    idempotency_key=f"{job_key}:official_match:{index}",
                    operation=lambda: self._find_match(batch_id, index),
                )
            except Exception as error:
                # With an event chosen, the analysis meets the same trouble and reports it for this recording.
                logger.warning("no official match was looked for in source %s: %s", index, type(error).__name__)
                problems.append(f"Source {index + 1} could not be read: {str(error).rstrip('.')}.")
            finally:
                self._searched.pop((batch_id, index), None)
        return problems

    def _find_match(self, batch_id: str, index: int) -> ArtifactReference:
        inputs = self._source_inputs(batch_id, index)
        raw_source, team = str(inputs["source"]), str(inputs["target_team"])
        job_key = self._source_job_key(batch_id, index)
        source = self.ingestor.ingest(raw_source, target_team_hint=team, job_key=job_key)
        sha256, result = source.content_sha256, _nothing_found(None)
        reviewed = not raw_source.startswith(("http://", "https://")) and (
            str(Path(raw_source).expanduser().resolve()) in self.reviewed_companions or load_companion(raw_source, sha256))
        known = self.recorded_context.official_record(sha256)
        if reviewed:
            result = _nothing_found("A person has reviewed this recording")
        elif known and not self.recorded_context.is_official(sha256):
            with self.store.process_lock("source", sha256):
                result = self._kept(sha256, self.recorded_context)
        else:
            path = self._source_artifact_path(sha256)
            with self.store.process_lock("source", sha256):
                self._recover_source_analysis(source.source_id, sha256)
                scoreboard = self._read_scoreboard(
                    source_path=path, source_id=source.source_id, source_sha256=sha256, job_key=job_key,
                    readable_end_ms=probe_readable_end_ms(path, duration_ms=probe_duration_ms(path)))
            if scoreboard.seen:
                if self.official.has_key():
                    self._searched[batch_id, index] = None

                def checked(done: int, total: int) -> None:
                    # Without a key, the app only looks through answers that are already saved.
                    if (batch_id, index) in self._searched:
                        self._searched[batch_id, index] = done, total

                try:
                    with self.store.process_lock("source", sha256):
                        result = self._save_match(
                            path, sha256, scoreboard, team, str(inputs["meta_window_id"]), checked=checked)
                except OfficialDataUnavailable as error:
                    result = _nothing_found(str(error))
            elif known:
                with self.store.process_lock("source", sha256):
                    result = self._kept(sha256, self.recorded_context)
            else:
                result = _nothing_found(" ".join(scoreboard.unknowns))
        result.pop("lost", None)
        if lost := inputs.get("lost"):
            result["refused"] = ". ".join(filter(None, (lost, result.get("refused"))))
        window = None if result.get("unused") else self.recorded_context.source_window(sha256)
        found = {"source_sha256": sha256, "meta_window_id": window.id if window else None, **result}
        official = _closest(result) or self.recorded_context.has_official(sha256)
        return self.artifacts.put_bytes(json.dumps(found, sort_keys=True).encode(),
                                        _FROM_GRID if official else "application/json")

    def _save_match(self, path: Path, sha256: str, scoreboard: _Scoreboard, team: str, window_id: str, *,
                    choice: tuple[str, int, int | None] | None = None, before: Mapping[str, Any] | None = None,
                    checked: Callable[[int, int], None] = lambda done, total: None) -> dict[str, Any]:
        """Save the official match of a recording, or of each of its maps.

        Returns why a match is missing, and the closest ones. choice is the map a person chose for the part of the recording
        that starts at a moment, and before is what the search had found. The caller holds the lock of the recording."""

        # A map that is the only one has no part of its own yet. It is the part that shows its scoreboard.
        shown = [row if row.end_ms else replace(row, start_ms=min(row.seen_ms, default=0), end_ms=max(row.seen_ms, default=0) + 1)
                 for row in shown_maps(scoreboard.readings)]
        with self._context_lock:
            # Another running app can have saved what a person chose.
            self.recorded_context = context = self.recorded_context.reloaded()
        file, record = context.several_official(sha256), context.official_record(sha256)
        saved, lost, refused = [None] * len(shown), [], None
        # The app can know the chosen event only from the matches that are refused now.
        window = context.resolve_window(window_id) if window_id else None
        if file:
            again = shown_again(shown, file["maps"])
            chosen, gone = chosen_again(shown, (*file["maps"], *waiting_choices(file)))
            saved = [row or choice_kept for row, choice_kept in zip(again or chosen, chosen)]
            if not again:
                refused = "The saved official matches of this recording do not agree with the maps it shows"
                lost = [(_lost_choice(row), False) for row in gone]
        elif record and len(shown) > 1 and context.is_official(sha256):
            refused = "The saved official match of this recording is for one map, but it shows several"
            again = choice and choice[:2] == (record["series_id"], record["ordinal"])
            lost = [(_lost_choice({"record": record}), False)] if record["chosen_by"] == "person" and not again else []
        elif record and not choice:
            return self._kept(sha256, context)
        elif len(shown) > 1 and sha256 in context.refused_matches:
            refused = "The saved official matches of this recording could not be used"
            lost = [("A match that a person chose for one of its maps has to be chosen again", False)]
        names = tuple(dict.fromkeys((context.team_name(context.metadata.resolve_team(team) or team), team)))
        if len(shown) > 1 or context.source_segments(sha256):
            result = self._save_matches(path, sha256, scoreboard, shown, names, window, choice, before or {}, checked, saved)
        else:
            result = self._save_only_match(path, sha256, scoreboard, shown[0], names, window, choice, before or {}, checked)
        lost = result.get("lost", lost)
        said = [f"{refused}, so the app looked for them again"] if refused else []
        if not said and not lost:
            return result
        # The refused matches stay saved until others take their place, but nothing is compared with them.
        unused = {"unused": True} if refused and result["reason"] and (file or record) else {}
        return {**result, "lost": lost, "refused": ". ".join((*said, *(text for text, _again in lost))), **unused}

    def _kept(self, sha256: str, context: RecordedContext, saved: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """What a search ends with when it keeps the known match of a recording with one map, or saves a new one."""

        try:
            self._keep_matches(sha256, context, saved)
        except _MatchInUse as error:
            return _nothing_found(str(error))
        return _nothing_found(None)

    def _look_for(self, path: Path, sha256: str, scoreboard: _Scoreboard, shown: ShownMap, names: tuple[str, ...],
                  checked: Callable[[int, int], None], known: dict[str, Any] | None = None
                  ) -> tuple[ShownMap, Match | NoMatch]:
        """The official match of one map, and what it shows with the names in its killfeed when they were needed."""

        found = find_match(self.official, shown, names, checked, known)
        # Beside other maps, the names can settle which of several fitting matches it is.
        if isinstance(found, NoMatch) and (found.needs_names or known is not None and found.fitting and None in shown.tags):
            shown = replace(shown, names=killfeed_texts(
                path, source_sha256=sha256, layout=scoreboard.layout, times=shown.seen_ms))
            found = find_match(self.official, shown, names, checked, known)
        return shown, found

    def _save_only_match(self, path: Path, sha256: str, scoreboard: _Scoreboard, shown: ShownMap, names: tuple[str, ...],
                         window: Any, choice: tuple[str, int, int | None] | None, before: Mapping[str, Any],
                         checked: Callable[[int, int], None]) -> dict[str, Any]:
        """Save the match of a recording with one map."""

        context = self.recorded_context
        if choice:
            found = picked(self.official, shown, *choice[:2], names)
        else:
            shown, found = self._look_for(path, sha256, scoreboard, shown, names, checked)
        if isinstance(found, NoMatch):
            return _nothing_found(found.reason, found.closest)
        binding = context.source_binding(sha256)
        if binding is not None and not context.is_official(sha256):
            if not self._is_recorded_as(found, binding):
                return _nothing_found("The official match that fits the scores is not the match recorded for this recording")
        elif window is not None and (outside := self._outside(found, window)):
            return _nothing_found(outside, (found.official,))
        saved = match_file(sha256, found, shown, data=self.official, context=context, window=window,
                           closest=before.get("closest") or [row.to_dict() for row in found.closest])
        changed = context.reloaded(saved)
        if changed.official_record(sha256) is None:
            return _nothing_found("The official match of this recording could not be used")
        return self._kept(sha256, changed, saved)

    def _save_matches(self, path: Path, sha256: str, scoreboard: _Scoreboard, maps: list[ShownMap],
                      names: tuple[str, ...], window: Any, choice: tuple[str, int, int | None] | None,
                      before: Mapping[str, Any], checked: Callable[[int, int], None],
                      saved: list[Mapping[str, Any] | None]) -> dict[str, Any]:
        """Save the match of every map in a recording, and list the maps that are left out with the reason.

        A map that has its match in saved keeps it. The others are looked for again."""

        context = self.recorded_context
        if context.source_binding(sha256) is not None and not context.is_official(sha256):
            return _nothing_found("This recording is listed with one map, but its scoreboards show several")
        reviewed = () if context.is_official(sha256) else context.source_segments(sha256)
        file = context.several_official(sha256)
        if reviewed:
            window = context.source_window(sha256)
        # The matches of another event do not count now, but what a person chose for it stays saved.
        events = [row and context.series_window(row["binding"]["series_key"]) for row in saved]
        event_now = window or context.source_window(sha256)
        if window is None and event_now not in events:
            event_now = next(filter(None, events), None)
        waiting = [row if row and not reviewed and event != event_now else None for row, event in zip(saved, events)]
        saved = [None if other else row for row, other in zip(saved, waiting)]
        waiting = [row if row and row["record"]["chosen_by"] == "person" else None for row in waiting]
        earlier = {row["start_ms"]: row for row in before.get("maps") or ()}
        place = None
        if choice:
            place = next((number for number, shown in enumerate(maps) if shown.start_ms == choice[2]), None)
            if place is None:
                raise ValueError("Choose the match for one of the maps in this recording")

        before_text = lambda shown: earlier.get(shown.start_ms, {}).get("reason") or "The app has not looked for its match yet"
        found, known, trouble = [], {}, None
        for number, shown in enumerate(maps):
            if number == place:
                match = picked(self.official, shown, *choice[:2], names)
            elif row := saved[number]:
                match = SavedMatch(row["record"]["series_id"], row["record"]["ordinal"], row["record"]["chosen_by"])
            elif row := waiting[number]:
                match = NoMatch(f"The match that a person chose for this map, {_match_text(row['record'])}, is from "
                                f"{row['record']['event']}, and this report covers another event")
            elif choice or trouble:
                # The batch starts again after a choice, and then it looks for the others.
                match = NoMatch(trouble or before_text(shown))
            else:
                try:
                    maps[number], match = self._look_for(path, sha256, scoreboard, shown, names, checked, known)
                except OfficialDataUnavailable as error:
                    # The next maps would only wait for the same trouble.
                    match = NoMatch(trouble := str(error))
            found.append(match)
        segments = [next((row for row in reviewed if same_part(shown, row.start_ms, row.end_ms)), None) for shown in maps]
        found = settle(maps, found)
        if reviewed:
            found = [left_out(row, "The official match that fits the scores is not the match recorded for this part")
                     if isinstance(row, Match) and not (segment and self._is_recorded_as(row, segment)) else row
                     for row, segment in zip(found, segments)]
        else:
            found = self._of_one_event(found, saved, window, place)
        if choice and isinstance(found[place], NoMatch):
            return _nothing_found(found[place].reason)

        if window is None:
            series = [row["binding"]["series_key"] for row, match in zip(saved, found) if row and isinstance(match, SavedMatch)]
            series += [recorded_series(row.official, context) for row in found if isinstance(row, Match)]
            window = next((known_window for key in series if key and (known_window := context.series_window(key))), None)
        new = [row.official for row in found if isinstance(row, Match)]
        event = cache(lambda: event_facts(self.official, new, window))
        parts, snapshots = [], list(file["snapshots"]) if file else []
        for number, (shown, row, old) in enumerate(zip(maps, found, (row or other for row, other in zip(saved, waiting)))):
            offered = old["record"]["closest"] if old else earlier.get(shown.start_ms, {}).get("closest", ())
            if isinstance(row, Match):
                try:
                    part, snapshot = map_part(
                        row, shown, data=self.official, context=context, event=event, reviewed=segments[number],
                        closest=offered if number == place and offered else [match.to_dict() for match in row.closest])
                    parts.append(part)
                    snapshots += [snapshot] if snapshot else []
                    continue
                except OfficialDataUnavailable as error:
                    if number == place:
                        return _nothing_found(str(error))
                    row = left_out(row, str(error))
            if isinstance(row, SavedMatch):
                parts.append({**old, "start_ms": shown.start_ms, "end_ms": shown.end_ms})
            else:
                kept = {"choice": {name: old[name] for name in ("binding", "record")}} if (
                    old and number != place and old["record"]["chosen_by"] == "person") else {}
                parts.append({"start_ms": shown.start_ms, "end_ms": shown.end_ms, "reason": row.reason,
                              "closest": [match.to_dict() for match in row.closest] or list(offered), **kept})
        matched, others = ([row for row in parts if ("record" in row) == wanted] for wanted in (True, False))
        taken = {_official_id(row) for row in matched}
        for row in others:
            if "choice" in row and _official_id(row["choice"]) in taken:
                # A person's newest choice took this official map for another map of the recording.
                del row["choice"]
                row["reason"] = "A person now chose its official map for another map of this recording"
        result = {"reason": None if matched else _one_reason(others), "closest": [], "maps": [
            {"start_ms": row["start_ms"], "end_ms": row["end_ms"], "reason": row.get("reason"),
             "closest": row["closest"] if "reason" in row else []} for row in parts]}
        if not matched:
            return result
        payload = matches_file(sha256, matched, others, snapshots)
        changed = context.reloaded(payload)
        if changed.several_official(sha256) is None:
            return _nothing_found("The official matches of this recording contradict each other, so none was used")
        try:
            self._keep_matches(sha256, changed, None if payload == file else payload)
        except _MatchInUse as error:
            return {**result, "reason": str(error), "maps": [
                {**row, "reason": row["reason"] or str(error)} for row in result["maps"]]}
        return {**result, "lost": _lost_matches(file, payload, maps, maps[place] if choice else None)} if file else result

    def _of_one_event(self, found: list[Any], saved: Sequence[Mapping[str, Any] | None], window: Any,
                      place: int | None) -> list[Any]:
        """The matches of the event this report covers: the one of the batch, of the map a person just chose a match for,
        of the saved matches, or the one with the most maps."""

        context = self.recorded_context
        if window is not None:
            result = []
            for row in found:
                if isinstance(row, Match):
                    key = recorded_series(row.official, context)
                    reason = (self._outside(row, window) if key is None or context.series_window(key) == window
                              else _OTHER_EVENT)
                    row = left_out(row, reason) if reason else row
                result.append(row)
            return result
        events = [None if isinstance(row, NoMatch) else event_name(
            row.official.event if isinstance(row, Match) else old["record"]["event"]) for row, old in zip(found, saved)]
        chosen = {event for event, row in zip(events, found) if isinstance(row, SavedMatch)}
        if place is not None and events[place] is not None and events[place] not in chosen:
            chosen = {events[place]}
        return one_event(found, chosen, events)

    def _outside(self, found: Match, window: Any) -> str | None:
        """Why this match does not belong to the event a person chose, or None when it does."""

        date = found.official.date[:10]
        if not window.start.isoformat()[:10] <= date <= window.end.isoformat()[:10]:
            return f"The official match that fits was played on {date}, outside the event you chose"
        # Two events can have the same dates. The names of reviewed events are not those of GRID, so they cannot be compared.
        by_name = window.id in self.recorded_context.official_windows
        return _OTHER_EVENT if by_name and not of_event(found.official, window) else None

    def _is_recorded_as(self, found: Match, binding: Any) -> bool:
        """Whether a reviewed file names this official map, for its recording or a part of it."""

        context, official = self.recorded_context, found.official
        game = context.map_game_context(binding.series_key, binding.map_ordinal) or {}
        keys = [context.metadata.resolve_team(name) for name in official.teams]
        return (game.get("official_map"), game.get("scores")) == (official.official_map, dict(zip(keys, official.scores[-1])))

    def _keep_matches(self, sha256: str, context: RecordedContext, saved: Mapping[str, Any] | None = None) -> None:
        """Take every other match of this recording out of all reports, and save the new ones, all of it or nothing.

        Raises _MatchInUse, and changes nothing, when a person has corrected or reviewed a map of another match."""

        reports: dict[tuple[str, str], str] = {}
        with self.store.session() as session:
            session.execute(text("BEGIN IMMEDIATE"))
            source_id = session.scalar(select(Source.id).where(Source.content_sha256 == sha256))
            window, maps = context.source_window(sha256), context.source_maps(sha256)
            if context.is_official(sha256):
                games = list(session.scalars(select(MapGame).join(Series).join(Segment).where(Segment.source_id == source_id)))
                report = lambda game: (game.series.target_team.casefold(), str(game.metadata_json.get("meta_window_id", "")))
                others = [game for game in games
                          if (game.series.external_id, game.ordinal) not in maps]
                parts = {(row.series_key, row.map_ordinal): row for row in context.source_segments(sha256)}
                # The new analysis would read the rounds of such a map from another part of the recording.
                moved = [game for game in games if (part := parts.get((game.series.external_id, game.ordinal)))
                         and not same_part(part, game.series.segment.start_ms, game.series.segment.end_ms)]
                for game in (*others, *moved):
                    try:
                        _refuse_reviewed(session, game)
                    except RuntimeError:
                        raise _MatchInUse(f"The match was not changed, because a person has corrected or reviewed "
                                          f"{game.official_map} in the match this recording had until now") from None
                reports.update({report(game): game.series.target_team for game in others})
                kept = {report(game) for game in games if game not in others}
                for row in list(session.scalars(select(SourcePublication).where(SourcePublication.source_id == source_id))):
                    scope = row.target_team, row.meta_window_id
                    if scope in reports or (row.meta_window_id != window.id and scope not in kept):
                        session.delete(row)
                removed = [game.id for game in others]
                if removed:
                    # Saved reports name the removed maps, and their ids can be given to other maps.
                    for run in list(session.scalars(select(StageRun).where(StageRun.stage_key == "dossier"))):
                        inputs = run.input_json or {}
                        scope = str(inputs.get("target_team", "")).casefold(), inputs.get("meta_window_id")
                        if scope in reports and not set(removed).isdisjoint(self._reported_maps(run)):
                            session.delete(run)
                    session.flush()
                    self._delete_games(session, removed, sha256)
            if saved is not None:
                session.flush()
                self.official.save(self.official.matches / f"{sha256}.json", saved)
        if saved is not None:
            with self._context_lock:
                # Another recording can have got its match since context was made, so all of them are read again.
                self.recorded_context = context.reloaded()
        for (_key, event), team in reports.items():
            try:
                self._rebuild_report(team, event)
            except Exception as error:
                # The match is right already. The next run of any recording in that report makes it again.
                logger.warning("a report without the earlier match was not made: %s", error)

    def finish_match_changes(self) -> None:
        """Take earlier matches out of the reports where the app stopped between saving a match and doing so."""

        for path in sorted(self.official.matches.glob("*.json")) if self.official is not None else ():
            try:
                # Another running app that holds the recording finishes its own change.
                with self.store.process_lock("source", path.stem, blocking=False):
                    if self.recorded_context.is_official(path.stem):
                        self._keep_matches(path.stem, self.recorded_context)
            except Exception as error:
                logger.warning("an earlier match of a recording was not taken out of its reports: %s", error)
                if isinstance(error, OperationalError) and "database is locked" in str(error.orig):
                    # Every other match would wait as long for the same program. The next start goes through them all.
                    return

    def _reported_maps(self, run: StageRun) -> list[int]:
        payload = self._artifact_json(run.output_artifact_id)
        listed = (run.input_json or {}).get("map_game_ids") or ()
        try:
            return [*listed, *_dossier_map_game_ids(payload)]
        except (AttributeError, KeyError, TypeError):
            return list(listed)

    def _rebuild_report(self, target_team: str, meta_window_id: str) -> None:
        """Make a report again from the recordings that are still in it."""

        with self.store.session() as session:
            results = {row.source_id: row.result_artifact_id for row in session.scalars(select(SourcePublication).where(
                SourcePublication.target_team == target_team.casefold(),
                SourcePublication.meta_window_id == meta_window_id, SourcePublication.status == "complete"))}
        sources = [payload for artifact_id in results.values()
                   if isinstance(payload := self._artifact_json(artifact_id, verify=True), dict)
                   and isinstance(payload.get("analysis"), dict)]
        games = self._map_games([{"source_id": row["source_id"], "signal_manifest_artifact_id": row["analysis"].get(
            "manifest_artifact_id")} for row in sources], target_team=target_team, meta_window_id=meta_window_id)
        if not games:
            return
        ids = sorted(row["id"] for row in games)
        dossier = self._build_dossier(sources, target_team=target_team, meta_window_id=meta_window_id, map_games=games)
        key = f"report:{uuid.uuid4()}"
        self.runner.run_stage(
            job_key=key, stage_key="dossier", idempotency_key=key,
            input_json={"target_team": target_team, "meta_window_id": meta_window_id, "map_game_ids": ids},
            operation=lambda: self.artifacts.put_bytes(
                json.dumps(dossier, sort_keys=True).encode(), "application/vnd.wayfinder.dossier+json"))
        with self.store.session() as session:
            latest = session.scalar(select(GroundTruthCorrection).where(
                GroundTruthCorrection.map_game_id.in_(ids)).order_by(GroundTruthCorrection.id.desc()).limit(1))
        if latest is not None:
            recompute_correction(store=self.store, artifacts=self.artifacts, runner=self.runner, correction=latest,
                                 veto_trends=self.recorded_context.team_map_profiles(meta_window_id))

    def pick_match(self, batch_id: str, index: int, series_id: str, ordinal: int,
                   start_ms: int | None = None) -> dict[str, Any]:
        """Take the official map that a person chose for one recording, and start its batch again.

        With several maps in the recording, start_ms names the one it is chosen for."""

        batch, inputs = self.batch(batch_id, include_results=False), self._source_inputs(batch_id, index)
        match = next(row["official_match"] for row in batch["sources"] if row["index"] == index)
        if self.official is None or batch["status"] in {"pending", "processing"}:
            raise ValueError("Wait until this batch has finished, and then choose the match")
        if match is None:
            raise ValueError("This recording could not be read, so no match can be chosen for it")
        raw_source = str(inputs["source"])
        if any(run.stage_key.startswith("source:") and run.input_json.get("source") == raw_source
               for other in self.recoverable_batch_ids() for run in self.store.stage_runs_for_job(self._batch_key(other))):
            raise ValueError("Wait until the other batch with this recording has finished, and then choose the match")
        sha256 = match["source_sha256"]
        with self.store.session() as session:
            source_id = session.scalar(select(Source.id).where(Source.content_sha256 == sha256))
        path = self._source_artifact_path(sha256)
        with self.store.process_lock("source", sha256):
            scoreboard = self._read_scoreboard(
                source_path=path, source_id=source_id, source_sha256=sha256, job_key=self._source_job_key(batch_id, index),
                readable_end_ms=probe_readable_end_ms(path, duration_ms=probe_duration_ms(path)))
            try:
                result = self._save_match(path, sha256, scoreboard, str(inputs["target_team"]), str(inputs["meta_window_id"]),
                                          choice=(series_id, ordinal, start_ms), before=match)
            except OfficialDataUnavailable as error:
                result = _nothing_found(str(error))
        if result["reason"]:
            raise ValueError(f"{result['reason']}.")
        lost = result.get("lost") or ()
        batch = self.submit_batch(sources=[row["source"] for row in batch["sources"]], target_team=str(inputs["target_team"]),
                                  meta_window_id=str(inputs["meta_window_id"]), match_known=True,
                                  lost={index: ". ".join(text for text, _again in lost)} if lost else None)
        return {**batch, "notice": " ".join(f"{text}." + (
            " The app now looks for another one, and you can choose it yourself when this batch has finished." if again else "")
            for text, again in lost) or None}

    def shows_official_data(self) -> bool:
        """Whether a page can show something from GRID, which then needs its credit and notice.

        Saved matches name events and teams on every page. A result keeps such names after those files are deleted."""

        if self.official is not None and any(self.official.matches.glob("*.json")):
            return True
        with self.store.session() as session:
            return session.scalar(select(Artifact.id).where(Artifact.media_type == _FROM_GRID).limit(1)) is not None

    def enter_key(self, key: str) -> None:
        """Try a GRID key, and keep it in this computer's private place when it works."""

        if self.official is None:
            raise ValueError("Official match data is switched off")
        key = tidy_key(key)
        try:
            self.official.check_key(key)
        except OfficialDataUnavailable as error:
            raise ValueError(f"The key was not saved. {error}.") from None
        save_key(key)

    def remove_key(self) -> bool:
        """Forget the GRID key. False when none was saved. Matches that were found with it stay."""

        if self.official is None:
            raise ValueError("Official match data is switched off")
        return remove_key()

    def _run_batch_locked(self, batch_id: str) -> None:
        problems = self._find_matches(batch_id) if self.official is not None else []
        batch = self.batch(batch_id)
        job_key = self._batch_key(batch_id)

        def run_all() -> ArtifactReference:
            if not batch["meta_window_id"]:
                searches = [row["official_match"] for row in batch["sources"] if row["official_match"]]
                reasons = [reason.rstrip(".") for row in searches for reason in (row.get("refused"), row["reason"]) if reason]
                if any(map(_closest, searches)):
                    advice = ["Choose the match under its recording, or choose the event yourself and start again."]
                elif reasons and not problems and all(reason.endswith(TRY_LATER) for reason in reasons):
                    advice = []
                else:
                    advice = ["Choose the event yourself and start again."]
                raise ContractError(" ".join(dict.fromkeys(
                    ["The app could not find out which match and event this is.",
                     *(f"{reason}." for reason in reasons), *problems, *advice])))
            outcomes = []
            analyzed_sources = []
            publications = []
            for source in batch["sources"]:
                index = source["index"]
                raw_source = source["source"]
                stage_key = f"source:{index}"
                source_job_key = self._source_job_key(batch_id, index)
                if source["status"] == "failed":
                    outcomes.append({"index": index, "error": source["error"]})
                    continue

                unchecked = self._unchecked(source["official_match"]) if self.official is not None else {}

                def ingest_one() -> ArtifactReference:
                    if (match := source["official_match"]) and match.get("unused"):
                        raise ContractError(f"{match['refused']}. {match['reason'].rstrip('.')}. Its report was not changed.")
                    result = self.ingestor.ingest(
                        raw_source,
                        target_team_hint=batch["target_team"],
                        job_key=source_job_key,
                    )
                    with self.store.process_lock("source", result.content_sha256):
                        # A person can choose another match until this recording is locked.
                        window = self.recorded_context.source_window(result.content_sha256)
                        if (self.recorded_context.is_official(result.content_sha256) and window is not None
                                and window.id != batch["meta_window_id"]):
                            raise ContractError("This recording is from another event than the one of this report. "
                                                "Analyze it in its own batch.")
                        if names := self._other_spellings(batch["target_team"], batch["meta_window_id"], result.source_id):
                            raise ContractError(
                                "A person has already corrected this recording's map. That work is saved under another "
                                f"name of the team: {names}. This version does not open it. The recording was not "
                                "analyzed again, and nothing was changed.")
                        self._begin_source_publication(result.source_id, batch["target_team"], batch["meta_window_id"])
                        self._recover_source_analysis(result.source_id, result.content_sha256)
                        analysis = self._analyze_source(
                            raw_source=raw_source,
                            source_path=self._source_artifact_path(result.content_sha256),
                            source_id=result.source_id,
                            source_sha256=result.content_sha256,
                            target_team=batch["target_team"],
                            meta_window_id=batch["meta_window_id"],
                            job_key=source_job_key,
                            unchecked=unchecked,
                        )
                        reference = self.artifacts.put_bytes(json.dumps({
                            **asdict(result), "meta_window_id": batch["meta_window_id"], "analysis": analysis,
                        }, sort_keys=True).encode(), "application/json")
                        return reference

                try:
                    result = self.runner.run_stage(
                        job_key=job_key,
                        stage_key=stage_key,
                        idempotency_key=f"{job_key}:source:{index}:{_digest(raw_source)}",
                        operation=ingest_one,
                        input_json={
                            "source": raw_source,
                            "index": index,
                            "target_team": batch["target_team"],
                            "meta_window_id": batch["meta_window_id"],
                        },
                    )
                    payload = self._artifact_json(result.artifact.id, verify=True)
                    if not isinstance(payload, dict) or type(payload.get("source_id")) is not int or not isinstance(payload.get("analysis"), dict):
                        raise RuntimeError("saved source result is unavailable or altered")
                    analyzed_sources.append(payload)
                    publications.append((payload["source_id"], result.artifact.id, {
                        int(game_id): stages for game_id, stages in payload["analysis"].get("baselines", {}).items()}))
                    outcomes.append({"index": index, "artifact_id": result.artifact.id})
                except Exception as error:  # One bad VOD must not stop a bulk batch.
                    outcomes.append({"index": index, "error": str(error)})

            scoped_sources = [
                {
                    "source_id": source.get("source_id"),
                    "signal_manifest_artifact_id": source.get("analysis", {}).get(
                        "manifest_artifact_id"
                    ),
                }
                for source in analyzed_sources
            ]
            map_games = self._map_games(
                scoped_sources,
                target_team=batch["target_team"],
                meta_window_id=batch["meta_window_id"],
            )
            map_game_ids = sorted(row["id"] for row in map_games)
            dossier_result = None
            if analyzed_sources:
                dossier_result = self.runner.run_stage(
                    job_key=job_key,
                    stage_key="dossier",
                    idempotency_key=f"{job_key}:dossier:v1",
                    input_json={
                        "target_team": batch["target_team"],
                        "meta_window_id": batch["meta_window_id"],
                        "progressive": True,
                        "map_game_ids": map_game_ids,
                        "source_artifact_ids": [
                            row["artifact_id"] for row in outcomes if "artifact_id" in row
                        ],
                    },
                    operation=lambda: self.artifacts.put_bytes(
                        json.dumps(
                            self._build_dossier(
                                analyzed_sources,
                                target_team=batch["target_team"],
                                meta_window_id=batch["meta_window_id"],
                                map_games=map_games,
                            ),
                            sort_keys=True,
                        ).encode(),
                        "application/vnd.wayfinder.dossier+json",
                    ),
                )
                for map_game_id in map_game_ids:
                    baseline_watermark = self._correction_watermark(map_game_id)
                    if baseline_watermark:
                        continue
                    with self.store.report_lock(batch["target_team"], batch["meta_window_id"]):
                        self.runner.run_stage(
                            job_key=f"map-game:{map_game_id}",
                            stage_key="dossier",
                            idempotency_key=(
                                f"map-game:{map_game_id}:dossier:"
                                f"{dossier_result.artifact.sha256}:baseline:{baseline_watermark}"
                            ),
                            map_game_id=map_game_id,
                            input_json={
                                "target_team": batch["target_team"],
                                "meta_window_id": batch["meta_window_id"],
                            },
                            recover_abandoned=True,
                            operation=lambda artifact=dossier_result.artifact: ArtifactReference(
                                artifact.sha256,
                                artifact.relative_path,
                                artifact.size_bytes,
                                artifact.media_type,
                            ),
                        )
            baselines = {game_id: stages for _, _, source_baselines in publications
                         for game_id, stages in source_baselines.items()}
            if map_game_ids:
                with self.store.session() as session:
                    corrections = list(
                        session.scalars(
                            select(GroundTruthCorrection)
                            .where(GroundTruthCorrection.map_game_id.in_(map_game_ids))
                            .order_by(GroundTruthCorrection.id)
                        )
                    )
                latest = {row.map_game_id: row for row in corrections}
                for correction in latest.values():
                    recompute_correction(
                        store=self.store,
                        artifacts=self.artifacts,
                        runner=self.runner,
                        correction=correction,
                        veto_trends=self.recorded_context.team_map_profiles(
                            batch["meta_window_id"]
                        ),
                        baselines=baselines,
                    )
                self._refresh_corrected_report(batch, map_game_ids, baselines)
            superseded = []
            for source_id, artifact_id, source_baselines in publications:
                try:
                    self.store.set_source_publication(
                        source_id, batch["target_team"], batch["meta_window_id"], "complete", artifact_id,
                        str(self.artifacts.root),
                        validate=lambda session, source=source_id, value=source_baselines: self._refuse_publication(
                            session, source, batch["target_team"], batch["meta_window_id"], value))
                except ValueError as error:
                    superseded.append(str(error))
            if superseded:
                raise RuntimeError("; ".join(superseded))
            return self.artifacts.put_bytes(
                json.dumps(
                    {
                        "sources": outcomes,
                        "dossier_artifact_id": (
                            dossier_result.artifact.id if dossier_result else None
                        ),
                    },
                    sort_keys=True,
                ).encode(),
                "application/json",
            )

        try:
            self.runner.run_stage(
                job_key=job_key,
                stage_key="batch",
                idempotency_key=job_key,
                operation=run_all,
                input_json={
                    "sources": [row["source"] for row in batch["sources"]],
                    "target_team": batch["target_team"],
                    "meta_window_id": batch["meta_window_id"],
                },
            )
        except Exception:
            # JobRunner has already recorded the actionable error for polling clients.
            return

    def batch(self, batch_id: str, *, include_results: bool = True) -> dict[str, Any]:
        job_key = self._batch_key(batch_id)
        runs = self.store.stage_runs_for_job(job_key)
        batch_run = next((run for run in runs if run.stage_key == "batch"), None)
        if batch_run is None:
            raise ValueError("Batch not found")

        source_runs = sorted(
            (run for run in runs if run.stage_key.startswith("source:")),
            key=lambda run: int(run.stage_key.split(":", 1)[1]),
        )
        searches = {int(run.stage_key.split(":", 1)[1]): run for run in runs if run.stage_key.startswith("official_match:")}
        sources = [
            {**self._source_payload(batch_id, run, include_result=include_results,
                                    search=searches.get(int(run.stage_key.split(":", 1)[1]))),
             "official_match": self._official_match(searches.get(int(run.stage_key.split(":", 1)[1])))}
            for run in source_runs
        ]
        terminal = sum(row["status"] in {"completed", "failed"} for row in sources)
        status = _batch_status(batch_run.status, [row["status"] for row in sources], bool(searches))
        team, window = self._batch_scope(batch_run.input_json, (row["official_match"] for row in sources))
        return {
            "id": batch_id,
            "status": status,
            "progress": round(100 * terminal / len(sources)) if sources else 100,
            "target_team": team,
            "target_team_name": self.recorded_context.team_name(
                self.recorded_context.metadata.resolve_team(team) or team),
            "meta_window_id": window,
            "meta_window_name": self.recorded_context.window_name(window),
            "partial": status == "partial",
            "sources": sources,
            "map_games": self._map_games(
                sources,
                target_team=team,
                meta_window_id=window,
            ),
            "error": batch_run.error,
        }

    def _batch_scope(self, inputs: Mapping[str, Any], matches: Iterable[Mapping[str, Any] | None]) -> tuple[str, str]:
        """The team and Meta Window of a batch. Without a chosen window, the first official match with one gives it."""

        team, window = str(inputs.get("target_team", "")), str(inputs.get("meta_window_id", ""))
        if window:
            return team, window
        window = next((match["meta_window_id"] for match in matches if match and match["meta_window_id"]), "")
        return self.recorded_context.report_team(team), window

    def recent_batches(self, limit: int) -> dict[str, Any]:
        """The newest batches first, each with its state and how many of its recordings are finished."""

        # A damaged row does not hide the others: its text is read with a mark for each bad byte, and its inputs as bytes.
        with self.store.session() as session, _damaged_text(session):
            total = session.scalar(select(func.count()).select_from(StageRun).where(StageRun.stage_key == "batch"))
            batches = session.execute(
                select(StageRun.job_key, StageRun.status, StageRun.created_at_ms,
                       cast(StageRun.input_json, LargeBinary).label("inputs"))
                .where(StageRun.stage_key == "batch").order_by(StageRun.id.desc()).limit(limit)).all()
            parts: dict[str, list[Any]] = {row.job_key: [] for row in batches}
            for part in session.execute(
                    select(StageRun.job_key, StageRun.stage_key, StageRun.status, StageRun.output_artifact_id,
                           cast(StageRun.input_json, LargeBinary).label("inputs"))
                    .where(StageRun.job_key.in_(parts), StageRun.stage_key != "batch").order_by(StageRun.id)):
                parts[part.job_key].append(part)
        team_name = cache(lambda team: self.recorded_context.team_name(self.recorded_context.metadata.resolve_team(team) or team))
        window_name = cache(self.recorded_context.window_name)
        items = []
        for row in batches:
            item = {"id": row.job_key.removeprefix("batch:"),
                    "started_at_ms": row.created_at_ms if type(row.created_at_ms) is int else None}
            try:
                self._batch_key(item["id"])
                inputs = _saved_inputs(row.inputs)
                if inputs is None or any(_saved_inputs(part.inputs) is None for part in parts[row.job_key]) or not (
                        {row.status, *(part.status for part in parts[row.job_key])} <= {"pending", "running", "completed", "failed"}):
                    raise ValueError("The batch cannot be read")
                recordings = [part for part in parts[row.job_key] if part.stage_key.startswith("source:")]
                states = [part.status for part in recordings]
                searches = sorted((part for part in parts[row.job_key] if part.stage_key.startswith("official_match:")),
                                  key=lambda part: int(part.stage_key.split(":", 1)[1]))
                team, window = self._batch_scope(inputs, map(self._official_match, searches))
                own = {self._result_source_id(part.output_artifact_id) for part in recordings
                       if part.status == "completed" and part.output_artifact_id} - {None}
                listed = {
                    **item, "readable": True, "status": _batch_status(row.status, states, bool(searches)),
                    "target_team": team, "target_team_name": team_name(team),
                    "meta_window_id": window, "meta_window_name": window_name(window),
                    "recordings": {"total": len(states), "done": states.count("completed"), "failed": states.count("failed")},
                    "has_dossier": self._links_to_dossier(own, team_name(team) or team, window),
                }
                json.dumps(listed, ensure_ascii=False).encode()  # Half a character in a name cannot be sent.
                items.append(listed)
            except (AttributeError, KeyError, TypeError, ValueError):
                items.append({**item, "readable": False})
        return {"items": items, "total": total}

    def _result_source_id(self, artifact_id: int | None) -> int | None:
        """The recording that a saved result is about. A result never changes, so it is opened once."""

        if artifact_id not in self._result_sources:
            result = self._artifact_json(artifact_id)
            source_id = result.get("source_id") if isinstance(result, dict) else None
            if type(source_id) is not int:
                return None
            self._result_sources[artifact_id] = source_id
        return self._result_sources[artifact_id]

    def _shown_sources(self, target_team: str, meta_window_id: str) -> set[int]:
        """The recordings with a map in the report that dossier() opens. Only dossier() decides what that is.

        The answer is kept until a publication, a correction, a report or a step of any map's analysis is saved or
        withdrawn. A file changed on disk alone does not renew it."""

        with self.store.session() as session:
            version = (
                session.execute(select(func.count(), func.max(StageRun.id), func.max(StageRun.updated_at_ms),
                                       func.sum(cast(StageRun.stale, Integer)),
                                       func.sum(cast(StageRun.status == "completed", Integer)))
                                .where(StageRun.map_game_id.is_not(None) | (StageRun.stage_key == "dossier"))).one(),
                session.execute(select(SourcePublication.id, SourcePublication.status, SourcePublication.result_artifact_id)
                                .order_by(SourcePublication.id)).all(),
                session.scalar(select(func.max(GroundTruthCorrection.id))))
        kept = self._shown
        if kept[0] != version:
            kept = self._shown = version, {}
        scope = target_team, meta_window_id
        if scope not in kept[1]:
            report = self.dossier(target_team=target_team, meta_window_id=meta_window_id)
            maps = {int(game_id) for playbook in report["map_playbooks"] for game_id in playbook["map_games"]}
            maps |= {int(row["map_game_id"]) for part in ("round_explorer", "machine_read_rounds") for row in report[part]["rounds"]}
            with self.store.session() as session:
                kept[1][scope] = set(session.scalars(select(Segment.source_id).join(Series, Series.segment_id == Segment.id)
                                                     .join(MapGame, MapGame.series_id == Series.id).where(MapGame.id.in_(maps))))
        return kept[1][scope]

    def _links_to_dossier(self, own: set[int], target_team: str, meta_window_id: str) -> bool:
        try:
            return bool(own and meta_window_id) and not own.isdisjoint(self._shown_sources(target_team, meta_window_id))
        except Exception as error:  # The page of the dossier fails the same way, so there is nothing to link to.
            logger.warning("the dossier of %s does not open: %s", target_team, error)
            return False

    def _official_match(self, search: StageRun | None) -> dict[str, Any] | None:
        """What the search for a recording's match found, with the match the recording has now."""

        found = self._artifact_json(search.output_artifact_id) if search and search.output_artifact_id is not None else None
        if not isinstance(found, dict):
            return None
        unused = found.get("unused")
        if not unused and (several := self.recorded_context.several_official(found["source_sha256"])):
            maps = [*({**part, "reason": None, "match": _short(part["record"]), "closest": part["record"]["closest"]}
                      for part in several["maps"]), *({**part, "match": None} for part in several["left_out"])]
        else:
            maps = [{**part, "match": None} for part in found.get("maps") or ()]
        if maps:
            fields = ("start_ms", "end_ms", "reason", "match", "closest")
            # Without a reviewed file, only the official match tells which map a part shows, so no other one is in a report.
            in_report = bool(unused) or not self.recorded_context.is_official(found["source_sha256"])
            return {**found, "match": None, "closest": [], "in_report": in_report, "maps": [
                {name: part[name] for name in fields} for part in sorted(maps, key=lambda part: part["start_ms"])]}
        record = self.recorded_context.official_record(found["source_sha256"])
        if record is None or unused:
            return {**found, "match": None}
        return {**found, "match": _short(record), "closest": record.get("closest") or found["closest"]}

    def _unchecked(self, match: Mapping[str, Any] | None) -> dict[str, str]:
        """What a report says about a recording, or maps in it, without an official match, and where such a map is."""

        if match is None:
            match = {"reason": "The app could not look for its match"}
        notes = {f"{refused}.": ""} if (refused := match.get("refused")) else {}
        if match["reason"]:
            return {**notes,
                    f"The app did not compare this recording with the official record: {match['reason'].rstrip('.')}.": ""}
        text = ("The app did not compare the map {} with the official record: {}." if match.get("in_report", True) else
                "The map {} is not in this report: {}.")
        return notes | {text.format(_part_text(part), part["reason"].rstrip(".")): _part_text(part)
                        for part in match.get("maps") or () if part["reason"]}

    def _search_text(self, batch_id: str, index: int) -> str | None:
        """How far the search for the official match is, or None while the app does not search.

        Its stage also covers fetching the video and reading the scoreboard, and it runs without a key too."""

        if (batch_id, index) not in self._searched:
            return None
        parts = []
        if counted := self._searched[batch_id, index]:
            done, total = counted
            parts.append(f"{done} of {total} {'match' if total == 1 else 'matches'} checked")
        if self.official is not None and self.official.waiting:
            parts.append(self.official.waiting)
        return ". ".join(parts) + "." if parts else ""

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
                map_game_ids = _dossier_map_game_ids(payload)
                if (bool(map_game_ids) and published.issuperset(map_game_ids)) == verified:
                    yield run, payload, map_game_ids

    def dossier(self, *, target_team: str, meta_window_id: str) -> dict[str, Any]:
        doubt = [text] if (text := self.recorded_context.team_doubt(target_team)) else []
        target_team = self.recorded_context.report_team(target_team)
        elsewhere = (f"Some work for this team and Meta Window is saved under another name of the team: {names}. "
                     "This version does not open it, and nothing in it was changed."
                     if (names := self._other_spellings(target_team, meta_window_id)) else None)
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
            with self.store.session() as session:
                corrected = dict(session.execute(
                    select(GroundTruthCorrection.map_game_id, func.max(GroundTruthCorrection.id))
                    .where(GroundTruthCorrection.map_game_id.in_(scope_ids))
                    .group_by(GroundTruthCorrection.map_game_id)).tuples().all())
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
                with self.store.session() as session:
                    final_correction = session.scalar(
                        select(GroundTruthCorrection.id)
                        .where(GroundTruthCorrection.map_game_id.in_(scope_ids))
                        .order_by(GroundTruthCorrection.id.desc()).limit(1)
                    ) if scope_ids else None
                machine_read, said_as, reviewed_labels = self._machine_read_part(target_team, meta_window_id, payload)
                source_unknowns, unfinished = self._reconciled_source_unknowns(scope_ids, target_team, meta_window_id)
                _, final_version, final_unpublished = self._publication_state(target_team, meta_window_id)
                unpublished = list(dict.fromkeys([*unpublished, *final_unpublished]))
                pending_publication = bool(unpublished) or publication_version != final_version
                if final_correction and (type(revision) is not int or revision < final_correction or unsafe):
                    stale_map_game_ids.update(scope_ids)
                    continue
                payload["machine_read_rounds"] = machine_read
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
                    machine_read_ids = {game_id for game_id in blocked if self._has_machine_read_rounds([game_id])}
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
            "machine_read_rounds": {"rounds": [], "unknowns": []},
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

    def evidence_artifact(self, sha256: str) -> tuple[Path, str]:
        if not is_sha256(sha256):
            raise ValueError("Evidence artifact not found")
        with self.store.session() as session:
            artifact = session.scalar(select(Artifact).where(Artifact.sha256 == sha256))
            is_source = session.scalar(
                select(Source.id).where(Source.content_sha256 == sha256).limit(1)
            )
        if artifact is None or is_source is not None or artifact.media_type not in _EVIDENCE_MEDIA_TYPES:
            raise ValueError("Evidence artifact not found")
        path = self.artifacts.resolve(
            ArtifactReference(
                artifact.sha256,
                artifact.relative_path,
                artifact.size_bytes,
                artifact.media_type,
            )
        )
        try:
            valid = (
                path.is_file()
                and path.stat().st_size == artifact.size_bytes
                and self._evidence_files.setdefault(sha256, VerifiedFile(path)).sha256() == sha256
            )
        except OSError as error:
            raise ValueError("Evidence artifact not found") from error
        if not valid:
            raise ValueError("Evidence artifact not found")
        return path, artifact.media_type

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
                recording_names=_recording_names(session, target_team, meta_window_id),
            )

    def _persons_notes(self, analysis: Mapping[str, Any]) -> set[str] | None:
        """The notes in a saved analysis that a person wrote, or None when the file that holds them cannot be read."""

        if analysis.get("review_status") != "reviewed":
            return set()
        saved = [self._artifact_json(artifact_id, verify=True) for name in (
            "manifest_artifact_id", "companion_revision_artifact_id") if type(artifact_id := analysis.get(name)) is int]
        if not saved or not all(isinstance(row, Mapping) for row in saved):
            return None
        return {str(text) for row in saved for text in row.get("unknowns") or ()}

    def apply_correction(self, **payload: Any) -> dict[str, Any]:
        review = ReviewService(self.store, self.artifacts)
        correction = review.apply_correction(**payload)
        history = self.store.corrections_for_map_game(correction.map_game_id)
        latest_correction = history[-1] if history else correction
        recompute_correction(
            store=self.store,
            artifacts=self.artifacts,
            runner=self.runner,
            correction=latest_correction,
            veto_trends=self.recorded_context.team_map_profiles(
                self._map_game_meta_window(correction.map_game_id)
            ),
        )
        return review.correction_dict(correction)

    def persist_vision_result(
        self, map_game_id: int, result: VisionExtractionResult
    ) -> dict[str, Any]:
        """Persist one versioned visual result through the existing fact store."""

        with self.store.session() as session:
            game = session.get(MapGame, map_game_id)
            if game is None:
                raise ValueError(f"map game {map_game_id} does not exist")
            source_sha256 = game.series.segment.source.content_sha256
        with self.store.process_lock("source", source_sha256):
            return self._persist_vision_result_locked(map_game_id, result)

    def _persist_vision_result_locked(
        self, map_game_id: int, result: VisionExtractionResult
    ) -> dict[str, Any]:

        provenance = validate_provenance(result.provenance)
        with self.store.session() as session:
            game = session.get(MapGame, map_game_id)
            if game is None:
                raise ValueError(f"map game {map_game_id} does not exist")
            source_sha256 = game.series.segment.source.content_sha256
            revision = _rounds_revision(game)
        if source_sha256 != provenance["source_sha256"]:
            raise ContractError("vision provenance does not match the Map Game source")
        if any(row.source_id != source_sha256 for row in result.facts):
            raise ContractError("vision fact source does not match the Map Game source")
        if any(
            row.source_id != source_sha256 or row.map_game_id != str(map_game_id)
            for row in result.observations
        ):
            raise ContractError("vision observation ownership does not match the Map Game")

        fact_payload = [detected_fact_dict(row) for row in result.facts]
        observation_payload = [row.to_dict() for row in result.observations]
        # Replaced Rounds hold no kills yet, so the same kills have to be saved again for them.
        if revision:
            provenance["rounds_revision"] = revision
        stage_input = StageInput({
            **provenance,
            "map_game_id": map_game_id,
            "coverage": list(result.coverage),
            "result_hash": stable_digest(
                {"facts": fact_payload, "coverage": list(result.coverage)}
            ),
        })

        def refuse_a_correction_saved_meanwhile() -> None:
            if self._correction_watermark(map_game_id) != (corrections[-1].id if corrections else 0):
                raise RuntimeError("a correction was saved while this recording was being analyzed; run the analysis again")

        def persist_detections() -> ArtifactReference:
            refuse_a_correction_saved_meanwhile()
            self._persist_vision_detections(map_game_id, result, stage_input)
            return self.artifacts.put_bytes(
                json.dumps(
                    {"facts": fact_payload, "coverage": list(result.coverage)},
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode(),
                "application/vnd.wayfinder.vision-detections+json",
            )

        job_key = f"map-game:{map_game_id}"
        detection_key = f"vision-detections:{source_sha256}:{map_game_id}:{stage_input.sha256}"
        corrections = self.store.corrections_for_map_game(map_game_id)
        published = self._published_baselines(map_game_id)
        if corrections:
            try:
                extraction = published_extraction(published, self.store.stage_runs_for_job(job_key))
            except ValueError:
                extraction = None
            candidates = [extraction] if extraction is not None else []
        else:
            candidates = sorted((run for run in self.store.stage_runs_for_job(job_key) if run.stage_key == "vision_detections"
                                 and run.status == "completed" and not run.stale),
                                key=lambda run: (run.idempotency_key == detection_key, run.id), reverse=True)
        readings = {"facts": fact_payload, "coverage": list(result.coverage)}
        saved = next((run for run in candidates if run.idempotency_key == detection_key
                      or (run.input_json or {}).get("rounds_revision", 0) == revision
                      and (corrections or reader_version.same_data_files(run.input_json or {}, provenance))
                      and reader_version.same_readings(self._artifact_json(run.output_artifact_id, verify=True), readings)), None)
        if saved is not None:
            # The same readings are saved once, under the names of the files or the version that read them first.
            detection_key, stage_input = saved.idempotency_key, StageInput(saved.input_json)
            provenance = {key: value for key, value in stage_input.value.items()
                          if key not in {"map_game_id", "coverage", "result_hash"}}
        elif corrections:
            raise RuntimeError(_CORRECTED_ANALYSIS_KEPT)
        detection_stage = self.runner.run_stage(
            job_key=job_key,
            stage_key="vision_detections",
            idempotency_key=detection_key,
            map_game_id=map_game_id,
            input_json=stage_input.value,
            operation=persist_detections,
        )
        observation_input = {
            **provenance,
            "map_game_id": map_game_id,
            "vision_detections_artifact_sha256": detection_stage.artifact.sha256,
            "result_hash": stable_digest(observation_payload),
        }

        def persist_observations() -> ArtifactReference:
            self._persist_vision_observations(
                map_game_id, result.observations, stage_input
            )
            return self.artifacts.put_bytes(
                json.dumps(
                    observation_payload, sort_keys=True, separators=(",", ":")
                ).encode(),
                "application/vnd.wayfinder.vision-observations+json",
            )

        observation_key = f"vision-observations:{source_sha256}:{map_game_id}:{stable_digest(observation_input)}"
        if corrections:
            # Rebuilding the corrected report starts from this uncorrected stage, also when an earlier rebuild was cut off.
            named = published.get("vision_observations")
            baseline = next((row for row in self.store.stage_runs_for_job(job_key)
                             if row.stage_key == "vision_observations" and row.status == "completed"
                             and row.idempotency_key == observation_key and named in {None, row.id}), None)
            if baseline is None:
                raise RuntimeError(_CORRECTED_ANALYSIS_KEPT)
        else:
            baseline = self.runner.run_stage(
                job_key=job_key, stage_key="vision_observations", idempotency_key=observation_key,
                map_game_id=map_game_id, input_json=observation_input, operation=persist_observations,
            ).run
        refuse_a_correction_saved_meanwhile()
        return {
            "baselines": {"vision_detections": detection_stage.run.id, "vision_observations": baseline.id},
            "fact_count": len(result.facts),
            "observation_count": len(result.observations),
            "coverage_count": len(result.coverage),
        }

    def _persist_vision_detections(
        self,
        map_game_id: int,
        result: VisionExtractionResult,
        stage_input: StageInput,
    ) -> None:
        coverage_by_sample = {
            (row.get("timestamp_ms"), row.get("lane")): dict(row)
            for row in result.coverage
        }
        with self.store.session() as session:
            intervals = list(
                session.scalars(
                    select(StateInterval)
                    .join(Round, StateInterval.round_id == Round.id)
                    .where(Round.map_game_id == map_game_id)
                    .order_by(StateInterval.start_ms)
                )
            )
            # Read a few rows at a time: older databases hold megabytes in each.
            existing_facts = {
                output.get("fact_id")
                for output, payload in session.execute(
                    select(Detection.output_json, RawSample.payload_json)
                    .join(RawSample, Detection.raw_sample_id == RawSample.id)
                    .join(StateInterval, RawSample.state_interval_id == StateInterval.id)
                    .join(Round, StateInterval.round_id == Round.id)
                    .where(Round.map_game_id == map_game_id)
                    .execution_options(yield_per=100)
                )
                if stage_input.saved(payload.get("provenance"))
            }
            existing_samples = {
                (timestamp_ms, payload.get("lane"))
                for timestamp_ms, payload in session.execute(
                    select(RawSample.timestamp_ms, RawSample.payload_json)
                    .join(StateInterval, RawSample.state_interval_id == StateInterval.id)
                    .join(Round, StateInterval.round_id == Round.id)
                    .where(Round.map_game_id == map_game_id)
                    .execution_options(yield_per=100)
                )
                if stage_input.saved(payload.get("provenance"))
            }
            samples: dict[tuple[int, str], RawSample] = {}
            for fact in result.facts:
                if fact.detection_id in existing_facts:
                    continue
                interval = _fact_interval(intervals, fact.timestamp_ms, fact.end_ms)
                if interval is None:
                    raise ContractError("vision fact has no canonical live Round owner")
                sample_key = (fact.timestamp_ms, fact.channel)
                sample = samples.get(sample_key)
                if sample is None:
                    coverage = coverage_by_sample.get(sample_key, {})
                    sample = RawSample(
                        state_interval=interval,
                        timestamp_ms=fact.timestamp_ms,
                        payload_json={
                            "sample_key": stable_digest(
                                [map_game_id, fact.timestamp_ms, fact.channel, stage_input.sha256]
                            ),
                            "coverage": fact.coverage.value,
                            "lane": fact.channel,
                            "end_ms": fact.end_ms or fact.timestamp_ms + 1,
                            "evidence": list(fact.evidence),
                            **evidence_payload(fact.evidence),
                            **coverage,
                            "provenance": stage_input.reference,
                        },
                    )
                    session.add(sample)
                    samples[sample_key] = sample
                session.add(
                    Detection(
                        raw_sample=sample,
                        detector_key=fact.detector.key,
                        label=fact.kind.value,
                        output_json=detected_fact_dict(fact),
                        detector_confidence=fact.confidence,
                    )
                )
            found = {(fact.timestamp_ms, fact.channel) for fact in result.facts}
            for interval, row in _empty_stretches(result.coverage, found, intervals):
                timestamp_ms, lane = row["timestamp_ms"], row["lane"]
                if (timestamp_ms, lane) in existing_samples:
                    continue
                session.add(
                    RawSample(
                        state_interval=interval,
                        timestamp_ms=timestamp_ms,
                        payload_json={
                            "sample_key": stable_digest(
                                [map_game_id, timestamp_ms, lane, stage_input.sha256]
                            ),
                            "type": "vision_coverage",
                            **row,
                            "provenance": stage_input.reference,
                        },
                    )
                )

    def _persist_vision_observations(
        self,
        map_game_id: int,
        observations: tuple[ExtractedObservation, ...],
        stage_input: StageInput,
    ) -> None:
        with self.store.session() as session:
            detections = list(
                session.scalars(
                    select(Detection)
                    .join(RawSample, Detection.raw_sample_id == RawSample.id)
                    .join(StateInterval, RawSample.state_interval_id == StateInterval.id)
                    .join(Round, StateInterval.round_id == Round.id)
                    .where(Round.map_game_id == map_game_id)
                )
            )
            by_fact_id = {
                row.output_json.get("fact_id"): row
                for row in detections
                if row.output_json.get("fact_id")
                and stage_input.saved(row.raw_sample.payload_json.get("provenance"))
            }
            existing_ids = {
                row.value_json.get("extracted_observation_id")
                for detection in detections
                for row in detection.observations
                if stage_input.saved(row.value_json.get("vision_provenance"))
            }
            for extracted in observations:
                if extracted.id in existing_ids:
                    continue
                supports = [
                    by_fact_id[value]
                    for value in extracted.supporting_detection_ids
                    if value in by_fact_id
                ]
                if not supports:
                    raise ContractError("vision observation has no persisted detector support")
                value = extracted.to_dict()
                value["extracted_observation_id"] = extracted.id
                value["supporting_detection_row_ids"] = [row.id for row in supports]
                value["vision_provenance"] = stage_input.reference
                session.add(
                    Observation(
                        detection=supports[0],
                        kind=extracted.kind.value,
                        value_json=value,
                        source_timestamp_ms=extracted.start_ms,
                        reviewed=False,
                    )
                )

    def _analyze_source(
        self,
        *,
        raw_source: str,
        source_path: Path,
        source_id: int,
        source_sha256: str,
        target_team: str,
        meta_window_id: str,
        job_key: str,
        unchecked: Mapping[str, str] = MappingProxyType({}),
    ) -> dict[str, Any]:
        reviewed_override = None
        if not raw_source.startswith(("http://", "https://")):
            source_key = str(Path(raw_source).expanduser().resolve())
            reviewed_override = (
                load_companion_file(self.reviewed_companions[source_key], source_sha256)
                if source_key in self.reviewed_companions
                else load_companion(raw_source, source_sha256)
            )
        revision = reviewed_override
        with self.store.session() as session:
            existing_games = list(session.scalars(
                select(MapGame).join(Series).join(Segment).where(Segment.source_id == source_id)
            ))
            self._refuse_newer_result(session, source_id, target_team, meta_window_id)
            published = self._published(session, source_id, target_team, meta_window_id)
            keep = _maps_to_keep(session, existing_games, published)
        if existing_games:
            if file_sha256(source_path) != source_sha256:
                raise ContractError("reviewed companion revision requires correction-aware reconciliation: source bytes changed")
            artifact_ids = {game.metadata_json.get("signal_manifest_artifact_id") for game in existing_games}
            if len(artifact_ids) != 1:
                raise ContractError("reviewed companion revision requires correction-aware reconciliation: conflicting baseline identities")
            artifact_id = next(iter(artifact_ids))
            previous = self._artifact_json(artifact_id, verify=True) if type(artifact_id) is int else None
            if not isinstance(previous, Mapping) or previous.get("source_sha256") != source_sha256:
                raise ContractError("reviewed companion revision requires correction-aware reconciliation: baseline unavailable")
            if revision is None:
                if previous.get("review_status") == "reviewed":
                    raise ContractError("This recording was reviewed by a person, but its companion file was not found. "
                                        "The reviewed rounds were kept.")
            elif previous.get("review_status") != "reviewed":
                raise ContractError(
                    "The app analyzed this recording by itself before it had this reviewed file, and it cannot combine the "
                    "two. The file was not used, and the earlier result was kept. To run this recording again, remove the "
                    "file. To use the file, start the app with a new, empty data folder. The README says how.")
            elif (manifest_digest({k: v for k, v in previous.items() if k != "unknowns"}) !=
                  manifest_digest({k: v for k, v in revision.items() if k != "unknowns"})):
                raise ContractError("reviewed companion revision requires correction-aware reconciliation: structural conflict")
            else:
                reviewed_override = dict(previous)
        manifest = reviewed_override
        if manifest is None:
            manifest = unavailable_manifest(
                source_sha256=source_sha256,
                reason=NO_COMPANION,
            )
        catalog = self._metadata_catalog(manifest, target_team, source_sha256)
        duration_ms = probe_duration_ms(source_path)
        readable_end_ms = probe_readable_end_ms(source_path, duration_ms=duration_ms)
        reviewed_samples = index_samples(manifest) if reviewed_override is not None else ()
        end_ms = int(manifest["end_ms"]) if reviewed_override is not None else duration_ms
        signals = round_signals(manifest) if reviewed_override is not None else ()
        prepared_observations = (
            prepare_observations(manifest) if reviewed_override is not None else ()
        )
        tactical_coverage = []
        prepared_states: dict[str, tuple[Any, MapGameState]] = {}
        observation_windows = {}
        if reviewed_override is not None:
            validate_media_bounds(
                manifest,
                duration_ms=duration_ms,
                samples=reviewed_samples,
                signals=signals,
                observations=prepared_observations,
            )
            reviewed_veto(
                [manifest],
                meta_window_id=meta_window_id,
                target_team=target_team,
                resolve=self.recorded_context.report_team,
            )
            prepared_index = build_broadcast_index(
                reviewed_samples,
                source_key=source_sha256,
                end_ms=end_ms,
                metadata=catalog,
                target_team=target_team,
            )
            for candidate in prepared_index.selected_map_games:
                candidate_signals = tuple(
                    signal
                    for signal in signals
                    if candidate.start_ms <= signal.timestamp_ms < candidate.end_ms
                )
                state = reconstruct_game_state(
                    _candidate_intervals(
                        prepared_index.intervals, candidate.start_ms, candidate.end_ms
                    ),
                    candidate_signals,
                )
                prepared_states[candidate.deep_queue_key] = (candidate, state)
                key_prefix = (candidate.series_key or "unknown", candidate.ordinal or 1)
                for round_ in state.live_owned_rounds:
                    observation_windows[(*key_prefix, round_.number)] = tuple(
                        (
                            max(stage.start_ms, broadcast.start_ms),
                            min(stage.end_ms, broadcast.end_ms),
                        )
                        for stage in round_.intervals
                        for broadcast in state.broadcast_intervals
                        if broadcast.state == BroadcastState.LIVE_OBSERVER_FEED
                        and stage.start_ms < broadcast.end_ms
                        and stage.end_ms > broadcast.start_ms
                    )
            validate_observation_windows(prepared_observations, observation_windows)
            tactical_coverage = reviewed_tactical_coverage(manifest, prepared_observations, observation_windows)
            prepared_contexts = self._round_contexts(
                prepared_index.selected_map_games,
                prepared_states,
                game_ids={key: key for key in prepared_states},
                target_team=target_team,
                meta_window_id=meta_window_id,
            )[0]
            reviewed_observations(
                prepared_observations,
                prepared_contexts,
                source_sha256=source_sha256,
            )

        digest = manifest_digest(manifest)
        if reviewed_override is not None:
            self._validate_canonical_reviewed_truth(
                source_id=source_id,
                target_team=target_team,
                meta_window_id=meta_window_id,
                observations=prepared_observations,
            )
        manifest_result = self.runner.run_stage(
            job_key=job_key,
            stage_key="reviewed_override_manifest",
            idempotency_key=f"reviewed-override-manifest:{digest}",
            input_json={
                "source_id": source_id,
                "source_sha256": source_sha256,
                "review_status": manifest["review_status"],
                "role": "human-reviewed override/test adapter",
            },
            operation=lambda: self.artifacts.put_bytes(
                json.dumps(manifest, sort_keys=True).encode(),
                "application/vnd.wayfinder.reviewed-override+json",
            ),
        )
        revision_artifact_id = manifest_result.artifact.id
        if revision is not None and manifest_digest(revision) != digest:
            revision_result = self.runner.run_stage(
                job_key=job_key,
                stage_key="reviewed_companion_revision",
                idempotency_key=f"reviewed-companion-revision:{manifest_digest(revision)}",
                input_json={"source_id": source_id, "baseline_artifact_id": manifest_result.artifact.id},
                operation=lambda: self.artifacts.put_bytes(
                    json.dumps(revision, sort_keys=True).encode(),
                    "application/vnd.wayfinder.reviewed-override+json",
                ),
            )
            revision_artifact_id = revision_result.artifact.id
            saved_revision = self._artifact_json(revision_artifact_id, verify=True)
            if not isinstance(saved_revision, Mapping) or manifest_digest(saved_revision) != manifest_digest(revision):
                raise ContractError("reviewed companion revision artifact is unavailable or altered")
        scoreboard = _Scoreboard()
        if reviewed_override is None:
            scoreboard = self._read_scoreboard(
                source_path=source_path,
                source_id=source_id,
                source_sha256=source_sha256,
                readable_end_ms=readable_end_ms,
                job_key=job_key,
            )
            if not scoreboard.seen and self._has_machine_read_rounds([game.id for game in existing_games]):
                raise RuntimeError(" ".join((*scoreboard.unknowns, "The rounds from the earlier run were kept.")))
        # The scoreboard names no map, so it can only index a recording whose match is already known.
        indexed_by_scoreboard = scoreboard.seen and bool(catalog.source_binding or catalog.source_segments)
        automatic_stream = AutomaticCandidateStream(
            source_path,
            source_sha256=source_sha256,
            duration_ms=duration_ms,
            metadata=catalog,
        )
        decode_summary = scoreboard.summary if indexed_by_scoreboard else automatic_stream.summary
        consumed_automatic: list[Any] = []

        def automatic_samples() -> Iterable[Any]:
            for row in automatic_stream:
                consumed_automatic.append(row)
                yield row

        candidate_states: dict[str, tuple[Any, MapGameState, int]] = {}
        map_unknowns: dict[str, tuple[str, ...]] = {}
        # Maps whose saved Rounds differ from this analysis. They change only once the new kills are ready to be saved.
        replacements: dict[int, tuple[ArtifactReference, int]] = {}

        def deep_ready(candidate: Any) -> None:
            if reviewed_override is not None:
                prepared = prepared_states.get(candidate.deep_queue_key)
                if prepared is None:
                    raise RuntimeError("reviewed index was not validated before persistence")
                prepared_candidate, state = prepared
                if prepared_candidate != candidate:
                    raise RuntimeError("reviewed index changed after validation")
            elif scoreboard.seen:
                names = catalog.among(candidate.team_keys) if catalog.source_segments else catalog
                timeline = read_timeline(
                    scoreboard.readings,
                    start_ms=candidate.start_ms,
                    end_ms=candidate.end_ms,
                    side_colors=dict(scoreboard.layout.side_colors),
                    resolve_team=names.resolve_team,
                    match_teams=candidate.team_keys,
                    target=catalog.resolve_team(target_team),
                    team_name=self.recorded_context.team_name,
                )
                map_unknowns[candidate.deep_queue_key] = timeline.unknowns
                state = reconstruct_game_state(timeline.intervals, timeline.signals, gaps=timeline.gaps)
            else:
                intervals = extract_broadcast_intervals(
                    [row.broadcast for row in consumed_automatic], end_ms=duration_ms
                )
                state = reconstruct_game_state(
                    _candidate_intervals(intervals, candidate.start_ms, candidate.end_ms),
                    (),
                )
            reference, game_id, current = self._persist_game_state(
                source_id=source_id,
                source_sha256=source_sha256,
                manifest_artifact_id=manifest_result.artifact.id,
                reviewed_override=reviewed_override is not None,
                target_team=target_team,
                meta_window_id=meta_window_id,
                candidate=candidate,
                state=state,
                unread_frames=scoreboard.unread_frames,
                unknowns=map_unknowns.get(candidate.deep_queue_key, ()),
                claimed={value[2] for value in candidate_states.values()},
                keep=keep,
            )
            if current:
                self._save_canonical_state(game_id, source_id, candidate, reference)
            else:
                replacements[game_id] = reference, scoreboard.unread_frames
            candidate_states[candidate.deep_queue_key] = (candidate, state, game_id)
            if not self._is_published(game_id):
                self._publish_progressive_dossier(
                    game_id=game_id,
                    candidate=candidate,
                    target_team=target_team,
                    meta_window_id=meta_window_id,
                    source_sha256=source_sha256,
                    index_progress=decode_summary,
                )

        if reviewed_override is not None:
            signal_key, first_samples = digest, lambda: reviewed_samples
        elif indexed_by_scoreboard:
            signal_key, first_samples = f"scoreboard:{scoreboard.key}", scoreboard.index_samples
        else:
            signal_key, first_samples = f"automatic-v1:{source_sha256}", automatic_samples
        index_result = BroadcastIndexPipeline(
            store=self.store, artifacts=self.artifacts
        ).run(
            job_key=job_key,
            source_key=source_sha256,
            signal_key=signal_key,
            end_ms=end_ms,
            samples=first_samples,
            metadata=catalog,
            target_team=target_team,
            # Nothing is saved before it is clear that every map to keep is still there.
            on_deep_ready=None if keep else deep_ready,
        )
        self._refuse_lost_maps(keep, index_result.index.selected_map_games)
        automatic = index_result
        if reviewed_override is not None:
            automatic = BroadcastIndexPipeline(
                store=self.store, artifacts=self.artifacts
            ).run(
                job_key=job_key,
                source_key=source_sha256,
                signal_key=f"automatic-broadcast-v1:{source_sha256}",
                end_ms=duration_ms,
                samples=automatic_samples,
                metadata=catalog,
                target_team=target_team,
                stage_key="automatic_broadcast_index",
            )
        for candidate in index_result.index.selected_map_games:
            cached = candidate_states.get(candidate.deep_queue_key)
            if cached is None:
                deep_ready(candidate)
        leftovers = [] if reviewed_override is not None else self._leftover_games(
            source_id, target_team, meta_window_id, manifest_result.artifact.id,
            {value[2] for value in candidate_states.values()},
        )
        observation_evidence = {}
        source = VerifiedFile(source_path)
        if reviewed_override is not None:
            observation_evidence = self._materialize_observation_evidence(
                prepared_observations,
                windows=observation_windows,
                source_id=source_id,
                source_sha256=source_sha256,
                source=source,
            )
        game_ids = {
            key: str(value[2]) for key, value in candidate_states.items()
        }
        contexts, round_bounds, official_maps = self._round_contexts(
            index_result.index.selected_map_games,
            {key: (value[0], value[1]) for key, value in candidate_states.items()},
            game_ids=game_ids,
            target_team=target_team,
            meta_window_id=meta_window_id,
            round_evidence=(
                lambda round_: (
                    self._materialize_round_evidence(
                        source_id=source_id,
                        source_sha256=source_sha256,
                        source=source,
                        timestamp_ms=round_.resolution_ms or round_.live_start_ms,
                        start_ms=round_.live_start_ms or round_.start_ms,
                        end_ms=round_.end_ms,
                    ),
                )
            )
            if reviewed_override is not None
            else None,
        )
        machine_contexts = self._round_contexts(
            index_result.index.selected_map_games,
            {key: (value[0], value[1]) for key, value in candidate_states.items()},
            game_ids=game_ids,
            target_team=target_team,
            meta_window_id=meta_window_id,
            rounds_of=lambda state: state.machine_read_rounds,
        )[0]
        machine_read_rounds: list[dict[str, Any]] = []
        vision_observations = []
        vision_unknowns: list[str] = list(scoreboard.unknowns)
        # What each notice is about, by its text, so that no report has to find that out from its words.
        notices: dict[str, dict[str, Any]] = {}
        if scoreboard.seen:
            elsewhere = {**_unmatched_scoreboard(
                index_result.index.map_games, scoreboard.readings, target_team, catalog.resolve_team(target_team)
            ), **unchecked}
            vision_unknowns.extend(elsewhere)
            notices.update({text: {"place": place} for text, place in elsewhere.items() if place})
        official_record: list[dict[str, Any]] = []
        baselines: dict[int, dict[str, int]] = {}
        named = Counter(candidate.official_map for candidate in index_result.index.selected_map_games)
        kill_backends: list[str] = []
        for candidate in index_result.index.selected_map_games:
            _, state, game_id = candidate_states[candidate.deep_queue_key]
            said: list[Notice] = []
            if game_id in keep:
                kept = _kept_map(published, game_id, {key[2]: value for key, value in contexts.items()
                                                      if value.map_game_id == str(game_id)})
                baselines[game_id] = kept.baselines
                vision_observations.extend(kept.observations)
                machine_read_rounds.extend(kept.rounds)
                official_record.extend(kept.official_record)
                notice = Notice(NoticeKind.MAP, candidate.official_map or "Unknown", _KEPT_FOR_CORRECTION)
                place = map_place(kept.rounds or [{"start_ms": candidate.start_ms, "end_ms": candidate.end_ms}])
                if named[candidate.official_map] > 1:
                    notice = notice.at(place)
                notices.update({**kept.notices, notice: {"map_game_id": str(game_id), "place": place, "kind": notice.kind.value,
                                                         "round_number": None, "body": notice.body}})
                vision_unknowns.extend([*kept.notices, notice])
                continue
            candidate_observations, baselines[game_id], unread = self._extract_candidate_vision(
                candidate=candidate,
                game_state=state,
                game_id=game_id,
                contexts={**contexts, **machine_contexts},
                source_path=source_path,
                source_sha256=source_sha256,
                readable_end_ms=readable_end_ms,
                target_team=target_team,
                meta_window_id=meta_window_id,
                replacement=replacements.get(game_id),
                layout_path=scoreboard.layout_path,
                backends=kill_backends,
            )
            if state.machine_read_rounds:
                rows, gaps = self._machine_read_result(candidate, state, machine_contexts, candidate_observations)
                rows, record = self._check_rounds(source_sha256, candidate, rows, target_team)
                machine_read_rounds.extend(rows)
                official_record.extend(record)
                said.extend(gaps)
            else:
                vision_observations.extend(candidate_observations)
            # Without a scoreboard, its own reason covers the kills too. With one, only a map that was refused has such a reason.
            told = (any(NOTHING_READ in text for text in map_unknowns.get(candidate.deep_queue_key, ()))
                    if scoreboard.seen else scoreboard.unknowns)
            if state.rounds or not told:
                said.extend(unread)
            said.extend(Notice(NoticeKind.MAP, candidate.official_map, text)
                        for text in map_unknowns.get(candidate.deep_queue_key, ()))
            place = map_place(rows if state.machine_read_rounds else [
                {"start_ms": candidate.start_ms, "end_ms": candidate.end_ms}])
            if named[candidate.official_map] > 1:
                # Another map here has the same name, so each text says which of them it is about.
                said = [notice.at(place) for notice in said]
            notices.update({text: {"map_game_id": str(game_id), "place": place, "kind": text.kind.value,
                                   "round_number": text.round_number, "body": text.body} for text in said})
            vision_unknowns.extend(said)
        self._remove_games(leftovers, source_sha256)
        game_state_artifact_ids = []
        for candidate in index_result.index.selected_map_games:
            _, state, game_id = candidate_states[candidate.deep_queue_key]
            canonical_runs = [row for row in self.store.stage_runs_for_job(f"map-game:{game_id}")
                              if row.stage_key == "canonical_game_state" and row.status == "completed"]
            canonical = next((row for row in reversed(canonical_runs) if not row.stale), None)
            if canonical is None:
                canonical = next((row for row in reversed(canonical_runs)
                                  if not (row.input_json or {}).get("correction_id")), None)
            if canonical is None:
                raise RuntimeError("canonical game state baseline is unavailable")
            game_state_artifact_ids.append(canonical.output_artifact_id)
        observations = tuple(vision_observations)
        if reviewed_override is not None:
            observations += reviewed_observations(
                prepared_observations,
                contexts,
                source_sha256=source_sha256,
                evidence_by_id=observation_evidence,
            )
        tactical_rounds = []
        for key, context in contexts.items():
            start_ms, end_ms = round_bounds[key]
            tactical_rounds.append(
                derive_round_tactics(
                    context,
                    tactical_observations(
                        (row for row in observations if row.context == context),
                        end_ms=end_ms,
                    ),
                    live_start_ms=start_ms,
                    end_ms=end_ms,
                )
            )
        for game_id in {int(row.context.map_game_id) for row in tactical_rounds}:
            baseline_watermark = self._correction_watermark(game_id)
            owned_rounds = [row.to_dict() for row in tactical_rounds if int(row.context.map_game_id) == game_id]
            if baseline_watermark:
                existing_baselines = self.store.stage_runs_for_job(f"map-game:{game_id}")
                if not any(row.stage_key in {"tactical_claims", "tactical_baseline"} and row.status == "completed"
                           and not (row.input_json or {}).get("correction_id") for row in existing_baselines):
                    encoded = json.dumps(owned_rounds, sort_keys=True).encode()
                    self.runner.run_stage(job_key=f"map-game:{game_id}", stage_key="tactical_baseline",
                        idempotency_key=f"map-game:{game_id}:tactical-baseline:{hashlib.sha256(encoded).hexdigest()}",
                        map_game_id=game_id, operation=lambda value=encoded: self.artifacts.put_bytes(value, "application/json"))
                with self.store.session() as session:
                    game = session.get(MapGame, game_id)
                    corrected = tactical_baseline(session, game)
                    baselines[game_id]["tactical"] = corrected.id
                continue
            owned_observations = [
                row.to_dict() for row in observations if int(row.context.map_game_id) == game_id
            ]
            for stage_key, payload in (
                ("deep_observations", owned_observations),
                ("tactical_claims", owned_rounds),
            ):
                encoded = json.dumps(payload, sort_keys=True).encode()
                stage = self.runner.run_stage(
                    job_key=f"map-game:{game_id}",
                    stage_key=stage_key,
                    idempotency_key=(
                        f"map-game:{game_id}:{stage_key}:{hashlib.sha256(encoded).hexdigest()}:"
                        f"baseline:{baseline_watermark}"
                    ),
                    map_game_id=game_id,
                    operation=lambda value=encoded: self.artifacts.put_bytes(value, "application/json"),
                )
                if stage_key == "tactical_claims":
                    baselines[game_id]["tactical"] = stage.run.id
        return {
            "review_status": manifest["review_status"],
            "reader_version": reader_version.READER_VERSION,
            **({"kept_maps": {str(game_id): version for game_id, version in keep.items() if game_id in baselines}}
               if keep else {}),
            "baselines": {str(game_id): stages for game_id, stages in baselines.items()},
            "unknowns": list(dict.fromkeys([*manifest.get("unknowns", []), *(revision or {}).get("unknowns", []), *vision_unknowns])),
            "manifest_artifact_id": manifest_result.artifact.id,
            "companion_revision_artifact_id": revision_artifact_id,
            "broadcast_index_artifact_id": index_result.artifact.id,
            "automatic_broadcast_index_artifact_id": automatic.artifact.id,
            "decode": {**decode_summary, "kill_backends": list(dict.fromkeys(kill_backends))},
            "game_state_artifact_ids": game_state_artifact_ids,
            "official_maps": list(dict.fromkeys(official_maps)),
            "rounds": [
                {
                    "context": asdict(row.context),
                    "live_start_ms": row.live_start_ms,
                    "end_ms": row.end_ms,
                }
                for row in tactical_rounds
            ],
            "observations": [row.to_dict() for row in observations],
            "notices": notices,
            **({"machine_read_rounds": machine_read_rounds, "official_record": official_record}
               if reviewed_override is None else {}),
            "source_manifest_tactical_coverage": tactical_coverage,
            "tactical_coverage_basis": {"source_id": source_id, "correction_revision": 0},
            "veto": manifest.get("veto"),
        }

    def _read_scoreboard(
        self, *, source_path: Path, source_id: int, source_sha256: str, readable_end_ms: int, job_key: str
    ) -> _Scoreboard:
        """Read the scoreboard of the whole recording once, or say why it cannot be read."""

        layout_path = _layout_path(Path(__file__).resolve().parents[1], source_sha256)
        known = [row for row in load_layout_registry(layout_path).layouts if source_sha256 in row.source_sha256]
        recognized_path = None
        if not known:
            recognized = self._recognize_layout(
                source_path=source_path,
                source_id=source_id,
                source_sha256=source_sha256,
                readable_end_ms=readable_end_ms,
                job_key=job_key,
            )
            if isinstance(recognized, str):
                return _Scoreboard(unknowns=(recognized,))
            layout_path = recognized_path = recognized
            known = list(load_layout_registry(layout_path).layouts)
        layout = next((row for row in known if supports_scoreboard(row)), None)
        if layout is None:
            return _Scoreboard(unknowns=(
                "The app does not know where the scoreboard is in this recording's screen layout, "
                "so no rounds or kills were read.",
            ))
        inputs = {
            "reader": SCOREBOARD_READER_VERSION,
            "reader_version": reader_version.READER_VERSION,
            "sample_ms": SAMPLE_MS,
            "edge_step_ms": EDGE_STEP_MS,
            "source_sha256": source_sha256,
            "layout_id": layout.layout_id,
            "layouts_sha256": file_sha256(layout_path),
        }
        key, inputs = self._saved_reading("scoreboard_readings", "scoreboard-readings", inputs, ("reader_sha256",))

        def read() -> ArtifactReference:
            readings, summary = read_scoreboard(
                source_path, source_sha256=source_sha256, layout=layout, end_ms=readable_end_ms + 1
            )
            saved = {"readings": [row.to_dict() for row in readings], "summary": summary}
            failed = [row.timestamp_ms for row in readings if TEXT_FAILED in row.conflicts]
            if failed:
                raise _IncompleteReadings(
                    f"Text recognition failed in {len(failed)} frame{'s' if len(failed) > 1 else ''} of the scoreboard "
                    f"from {clock_text(failed[0])} to {clock_text(failed[-1])}, so rounds or kills there may be missing. "
                    "Run the analysis again to read them.",
                    saved,
                )
            return self.artifacts.put_bytes(
                json.dumps(saved, sort_keys=True).encode(),
                "application/vnd.wayfinder.scoreboard-readings+json",
            )

        unknowns = []
        try:
            stage = self.runner.run_stage(
                job_key=job_key,
                stage_key="scoreboard_readings",
                idempotency_key=f"scoreboard-readings:{key}",
                input_json={"source_id": source_id, **inputs},
                operation=read,
            )
        except (ScoreboardUnavailable, TextRecognitionUnavailable) as error:
            return _Scoreboard(unknowns=(f"No rounds or kills were read: {str(error).rstrip('.')}.",))
        except _IncompleteReadings as error:
            # The failed stage makes the next run read again. Its index must not be found under the key of a full reading.
            saved, key = error.saved, _digest(key + json.dumps(error.saved, sort_keys=True))
            unknowns.append(str(error))
        else:
            saved = self._artifact_json(stage.artifact.id, verify=True)
        if not isinstance(saved, Mapping):
            raise RuntimeError("saved scoreboard readings are unavailable or altered")
        readings = tuple(HUDSignal.from_dict(row) for row in saved["readings"])
        if not any(row.overlay_present for row in readings):
            unknowns.append(
                "No round number could be read from the scoreboard in any frame, so no rounds or kills were read."
            )
        return _Scoreboard(readings, layout, recognized_path, key, saved["summary"], tuple(unknowns),
                           sum(TEXT_FAILED in row.conflicts for row in readings))

    def _saved_reading(
        self, stage_key: str, prefix: str, inputs: dict[str, Any], hashed: tuple[str, ...]
    ) -> tuple[str, dict[str, Any]]:
        """The key of what this reader version read from these inputs, and the inputs as they are saved with it.

        A result that the last release before versions saved keeps its own key, so everything made from it is found too.
        """

        key = _digest(json.dumps(inputs, sort_keys=True))
        released = reader_version.as_last_release(inputs, hashed)
        if released is not None:
            old_key = _digest(json.dumps(released, sort_keys=True))
            with self.store.session() as session:
                finished = set(session.scalars(select(StageRun.idempotency_key).where(
                    StageRun.stage_key == stage_key, StageRun.status == "completed", StageRun.stale.is_(False),
                    StageRun.idempotency_key.in_((f"{prefix}:{key}", f"{prefix}:{old_key}")))))
            if finished == {f"{prefix}:{old_key}"}:
                return old_key, released
        return key, inputs

    def _recognize_layout(
        self, *, source_path: Path, source_id: int, source_sha256: str, readable_end_ms: int, job_key: str
    ) -> Path | str:
        """Recognise the scoreboard type from the picture once. Return its layout file, or why there is none."""

        inputs = {
            "rule": LAYOUT_RULE_VERSION,
            "reader_version": reader_version.READER_VERSION,
            "types_sha256": file_sha256(SCOREBOARD_TYPES),
            "source_sha256": source_sha256,
        }
        key, inputs = self._saved_reading("scoreboard_layout", "scoreboard-layout", inputs, ("rule_sha256", "reader_sha256"))

        def decide() -> ArtifactReference:
            found = recognize_layout(source_path, source_sha256=source_sha256, end_ms=readable_end_ms + 1)
            if found.layout_id is None and found.unread:
                raise _UnreadPictures(
                    f"Text recognition failed in {found.unread} of the {found.pictures} pictures used to recognize this "
                    "recording's scoreboard, so no rounds or kills were read. Run the analysis again."
                )
            return self.artifacts.put_bytes(
                json.dumps(found.saved(source_sha256), sort_keys=True).encode(),
                "application/vnd.wayfinder.scoreboard-recognition+json",
            )

        try:
            stage = self.runner.run_stage(
                job_key=job_key,
                stage_key="scoreboard_layout",
                idempotency_key=f"scoreboard-layout:{key}",
                input_json={"source_id": source_id, **inputs},
                operation=decide,
            )
        except (ScoreboardUnavailable, TextRecognitionUnavailable) as error:
            return f"No rounds or kills were read: {str(error).rstrip('.')}."
        except _UnreadPictures as error:
            return str(error)
        saved = self._artifact_json(stage.artifact.id, verify=True)
        if not isinstance(saved, Mapping):
            raise RuntimeError("the saved scoreboard layout is unavailable or altered")
        if saved["layouts"]:
            # The hash of this file is part of every saved analysis, so it holds only what the analysis depends on.
            layout_file = self.artifacts.put_bytes(
                json.dumps({key: saved[key] for key in ("schema_version", "layouts")}, sort_keys=True).encode(),
                "application/vnd.wayfinder.scoreboard-layout+json",
            )
            self.store.register_artifact(layout_file)
            layout_path = self.artifacts.resolve(layout_file)
            if file_sha256(layout_path) != layout_file.sha256:
                raise RuntimeError("the saved scoreboard layout is unavailable or altered")
            return layout_path
        recognition = saved["recognition"]
        width, height = recognition["picture"]
        if (width, height) not in SIZES:
            return (f"This recording's picture is {width} by {height}, so no rounds or kills were read. The app reads "
                    "scoreboards at 1920 by 1080 and 1280 by 720. Get the recording at one of these sizes, then run it again.")
        counted = [row["counted"] for row in recognition["counts"].values() if row["counted"]]
        if len(counted) == 1:
            return (f"Only {counted[0]} of the {recognition['pictures']} pictures the app looked at clearly show a scoreboard it "
                    "knows. That is too little play to be certain, so no rounds or kills were read. Use a recording of the full "
                    "map, in the original full picture without a stream overlay, then run it again.")
        return ("This recording's scoreboard layout is not known yet, so no rounds or kills were read. The app knows the "
                "scoreboards of most official VCT broadcasts since 2023, and those of the Chinese league since 2025. If this is one "
                "of them, use the original full picture, without a stream overlay, black bars or cropping, then run it again.")

    def _has_machine_read_rounds(self, map_game_ids: list[int]) -> bool:
        with self.store.session() as session:
            return any(
                (row or {}).get("machine_read")
                for row in session.scalars(select(Round.metadata_json).where(Round.map_game_id.in_(map_game_ids)))
            )

    def _machine_read_result(
        self,
        candidate: Any,
        state: MapGameState,
        contexts: Mapping[tuple[str, int, int], RoundContext],
        observations: tuple[AnalysisObservation, ...],
    ) -> tuple[list[dict[str, Any]], list[Notice]]:
        """List one map's unreviewed Rounds with their kills, and say what is unknown about them."""

        official_map = candidate.official_map or "Unknown"
        rows, unknowns = [], []
        for round_ in state.machine_read_rounds:
            context = contexts[(candidate.series_key or "unknown", candidate.ordinal or 1, round_.number)]
            rows.append({
                **round_.to_dict(),
                "context": asdict(context),
                "observations": [row.to_dict() for row in observations if row.context == context],
            })
            unknowns.extend(Notice(NoticeKind(gap.code), official_map, gap.message, round_.number)
                            for gap in round_.ambiguities)
        return rows, unknowns

    def _check_rounds(self, source_sha256: str, candidate: Any, rows: list[dict[str, Any]],
                      target_team: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Compare one map's Rounds with the official record of this recording, when there is one."""

        context = self.recorded_context
        record, binding = (ask(source_sha256, candidate.series_key, candidate.ordinal)
                           for ask in (context.official_record, context.source_binding))
        if record is None or binding is None or (binding.series_key, binding.map_ordinal) != (
                candidate.series_key, candidate.ordinal):
            return rows, []
        target_key = context.metadata.resolve_team(target_team)
        players, _bindings = roster(context.map_game_context(candidate.series_key, candidate.ordinal), target_key)
        rows, summary = check_rounds(rows, record, target_key, kills_read=len(players) == 10,
                                     name_of={key: context.team_name(key) for key in record["team_keys"]})
        return rows, [{**summary, "map_game_id": rows[0]["context"]["map_game_id"]}] if rows else []

    def _extract_candidate_vision(
        self,
        *,
        candidate: Any,
        game_state: MapGameState,
        game_id: int,
        contexts: Mapping[tuple[str, int, int], RoundContext],
        source_path: Path,
        source_sha256: str,
        readable_end_ms: int,
        target_team: str,
        meta_window_id: str,
        replacement: tuple[ArtifactReference, int] | None,
        layout_path: Path | None,
        backends: list[str],
    ) -> tuple[tuple[AnalysisObservation, ...], dict[str, int], tuple[Notice, ...]]:
        result = extract_vision_candidate(
            source_path=source_path,
            source_sha256=source_sha256,
            readable_end_ms=readable_end_ms,
            candidate=candidate,
            game_state=game_state,
            game_id=game_id,
            target_team=target_team,
            meta_window_id=meta_window_id,
            recorded_context=self.recorded_context,
            adapters=self.vision_adapters,
            layout_path=layout_path,
        )
        backends.extend(result.backends)
        result = self._materialize_vision_crops(result, source_path, layout_path)

        clip_by_observation: dict[str, str] = {}
        clip_by_detection: dict[str, str] = {}
        refused: dict[str, Notice] = {}
        unsupported: set[str] = set()
        source = VerifiedFile(source_path)

        def leave_out(observation: ExtractedObservation, reason: str) -> None:
            refused[observation.id] = Notice(
                NoticeKind.WITHOUT_CLIP, observation.official_map,
                f"a detected {event_text(observation)} was left out because {reason}", observation.round_number)

        def cut(observations: list[ExtractedObservation]) -> None:
            made = self._evidence_clips((row.clip for row in observations), source)
            for observation, clip in zip(observations, made, strict=True):
                if isinstance(clip, ClipRefused):
                    leave_out(observation, f"its evidence clip could not be made ({clip})")
                    if observation.kind != ObservationKind.TRADE:
                        unsupported.update(observation.supporting_detection_ids)
                    continue
                clip_by_observation[observation.id] = clip.sha256
                for detection_id in observation.supporting_detection_ids:
                    clip_by_detection[detection_id] = clip.sha256

        cut([row for row in result.observations if row.kind != ObservationKind.TRADE])
        # Trades come last: one that rests on a refused kill is refused with it.
        trades = []
        for observation in result.observations:
            if observation.kind != ObservationKind.TRADE:
                continue
            if unsupported.isdisjoint(observation.supporting_detection_ids):
                trades.append(observation)
            else:
                leave_out(observation, "a kill it rests on was left out")
        cut(trades)
        if refused:
            unsupported -= set(clip_by_detection)
            result = replace(
                result,
                facts=tuple(row for row in result.facts if row.detection_id not in unsupported),
                observations=tuple(row for row in result.observations if row.id not in refused),
            )
        if clip_by_detection:
            result = replace(
                result,
                facts=tuple(
                    replace(
                        fact,
                        evidence=tuple(
                            dict.fromkeys(
                                (*fact.evidence, f"clip-sha256:{clip_by_detection[fact.detection_id]}")
                            )
                        ),
                    )
                    if fact.detection_id in clip_by_detection
                    else fact
                    for fact in result.facts
                ),
            )
        if replacement is not None:
            self._replace_rounds(game_id, candidate, game_state, *replacement, target_team)
        persisted = self.persist_vision_result(game_id, result)
        return self._vision_analysis_observations(
            game_id, result.observations, contexts, clip_by_observation,
            persisted["baselines"]["vision_detections"],
        ), persisted["baselines"], (*result.unknowns, *refused.values())

    def _materialize_vision_crops(
        self, result: VisionExtractionResult, source_path: Path, layout_path: Path | None = None
    ) -> VisionExtractionResult:
        requests: dict[int, list[tuple[str, str, str, str, str]]] = {}
        for fact in result.facts:
            if not fact.region or not fact.layout_id or not fact.layout_version:
                continue
            requests.setdefault(fact.timestamp_ms, []).append(
                (fact.detection_id, "crop-sha256:", fact.layout_id, fact.layout_version, fact.region)
            )
            if fact.kind == ObservationKind.ABILITY_USE and fact.end_ms is not None:
                requests[fact.timestamp_ms][-1] = (
                    fact.detection_id,
                    "before-crop-sha256:",
                    fact.layout_id,
                    fact.layout_version,
                    fact.region,
                )
                requests.setdefault(fact.end_ms, []).append(
                    (
                        fact.detection_id,
                        "after-crop-sha256:",
                        fact.layout_id,
                        fact.layout_version,
                        fact.region,
                    )
                    )
        review_frames = {
            int(row["timestamp_ms"])
            for row in result.coverage
            if row.get("review_candidate") is True
            and isinstance(row.get("timestamp_ms"), int)
            and not isinstance(row.get("timestamp_ms"), bool)
        }
        if not requests and not review_frames:
            return result
        if file_sha256(source_path) != result.provenance["source_sha256"]:
            raise ContractError("vision crop source content changed after extraction")
        layout_path = layout_path or _layout_path(
            Path(__file__).resolve().parents[1], result.provenance["source_sha256"]
        )
        if file_sha256(layout_path) != result.provenance["layout_registry_hash"]:
            raise ContractError("vision layout registry changed after extraction")
        layouts = {
            layout.layout_id: layout
            for layout in load_layout_registry(layout_path).layouts
        }
        evidence: dict[str, list[str]] = {}
        frame_evidence: dict[int, str] = {}
        requested_timestamps = tuple(sorted(set(requests) | review_frames))
        matched_timestamps: set[int] = set()

        def store_crops(frame: Any) -> None:
            try:
                import cv2
                import numpy as np
            except ImportError as error:
                raise RuntimeError("OpenCV is required to materialize review crops") from error
            timestamp_ms = min(
                (value for value in requested_timestamps if value not in matched_timestamps),
                key=lambda value: abs(value - frame.timestamp_ms),
                default=None,
            )
            if timestamp_ms is None or abs(timestamp_ms - frame.timestamp_ms) > 50:
                raise ContractError("vision evidence frame timestamp exceeds one-frame drift")
            matched_timestamps.add(timestamp_ms)
            if timestamp_ms in review_frames:
                pixels = np.asarray(frame_pixel_array(frame))
                if pixels.shape != (frame.height, frame.width, 3):
                    raise ContractError("vision review frame pixels do not match metadata")
                if frame.pixel_format == "rgb24":
                    pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
                elif frame.pixel_format != "bgr24":
                    raise ContractError("vision review frame pixel format is unsupported")
                encoded, buffer = cv2.imencode(
                    ".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 85]
                )
                if not encoded:
                    raise RuntimeError("OpenCV could not encode a vision review frame")
                reference = self.artifacts.put_bytes(buffer.tobytes(), "image/jpeg")
                self.store.register_artifact(reference)
                frame_evidence[timestamp_ms] = reference.sha256
            for fact_id, prefix, layout_id, layout_version, region in requests.get(
                timestamp_ms, ()
            ):
                layout = layouts.get(layout_id)
                if layout is None or layout.layout_version != layout_version:
                    raise ContractError("vision fact references an unknown layout")
                crop = crop_region(frame, layout, region).pixels
                encoded, buffer = cv2.imencode(".png", crop)
                if not encoded:
                    raise RuntimeError("OpenCV could not encode a vision evidence crop")
                reference = self.artifacts.put_bytes(buffer.tobytes(), "image/png")
                self.store.register_artifact(reference)
                evidence.setdefault(fact_id, []).append(f"{prefix}{reference.sha256}")

        visit_selective(
            source_path,
            DecodePlan.requested(timestamps_ms=requested_timestamps),
            store_crops,
            source_id=result.provenance["source_sha256"],
        )
        if matched_timestamps != set(requested_timestamps):
            raise ContractError("vision evidence frame decode was incomplete")
        if sum(map(len, evidence.values())) != sum(map(len, requests.values())):
            raise ContractError("vision evidence crop decode was incomplete")
        if set(frame_evidence) != review_frames:
            raise ContractError("vision review frame decode was incomplete")
        return replace(
            result,
            facts=tuple(
                replace(
                    fact,
                    evidence=tuple(
                        dict.fromkeys((*fact.evidence, *evidence.get(fact.detection_id, ())))
                    ),
                )
                for fact in result.facts
            ),
            coverage=tuple(
                {
                    **dict(row),
                    **(
                        {"frame_sha256": frame_evidence[int(row["timestamp_ms"])]}
                        if row.get("review_candidate") is True
                        else {}
                    ),
                }
                for row in result.coverage
            ),
        )

    def _vision_analysis_observations(
        self,
        game_id: int,
        extracted: tuple[ExtractedObservation, ...],
        contexts: Mapping[tuple[str, int, int], RoundContext],
        clips: Mapping[str, str],
        extraction_id: int,
    ) -> tuple[AnalysisObservation, ...]:
        with self.store.session() as session:
            found = list(session.scalars(
                select(Observation)
                .join(Detection, Observation.detection_id == Detection.id)
                .join(RawSample, Detection.raw_sample_id == RawSample.id)
                .join(StateInterval, RawSample.state_interval_id == StateInterval.id)
                .join(Round, StateInterval.round_id == Round.id)
                .where(Round.map_game_id == game_id)
            ))
            # Two analyses can read the same kill, so its id alone may find the other analysis's row.
            ours = {row.id for row in _extracted_by(session.get(StageRun, extraction_id), [row.detection for row in found])}
            stored = {row.value_json.get("extracted_observation_id"): row for row in found if row.detection_id in ours}
        rows = []
        for observation in extracted:
            context = next(
                (
                    value
                    for value in contexts.values()
                    if value.map_game_id == str(game_id)
                    and value.round_number == observation.round_number
                ),
                None,
            )
            stored_row = stored.get(observation.id)
            values = analysis_value(observation)
            clip = clips.get(observation.id)
            if context is None or stored_row is None or values is None or clip is None:
                continue
            kind, value, team_role, player, location = values
            rows.append(
                AnalysisObservation(
                    id=observation.id,
                    context=context,
                    timestamp_ms=observation.start_ms,
                    kind=kind,
                    value=value,
                    evidence_ids=(clip,),
                    location=location,
                    player=player,
                    team_role=team_role,
                    attributes={
                        "vision_kind": observation.kind.value,
                        "vision_value": jsonable(asdict(observation.value)),
                        "stored_observation_id": stored_row.id,
                        "supporting_detection_row_ids": list(
                            stored_row.value_json.get("supporting_detection_row_ids", [])
                        ),
                        "detector_versions": list(observation.detector_versions),
                        "detector_confidence": observation.detector_confidence,
                        "conflicts": list(observation.conflicts),
                    },
                    reviewed=False,
                )
            )
        return tuple(rows)

    def _persist_game_state(
        self,
        *,
        source_id: int,
        source_sha256: str,
        manifest_artifact_id: int,
        reviewed_override: bool,
        target_team: str,
        meta_window_id: str,
        candidate: Any,
        state: MapGameState,
        unread_frames: int,
        unknowns: tuple[str, ...],
        claimed: set[int],
        keep: Collection[int],
    ) -> tuple[ArtifactReference, int, bool]:
        """Save a map found in the recording. Return its state, its Map Game and whether that needs no other Rounds.

        The maps to keep stay as they are, whatever was found.
        """

        reference = self.artifacts.put_bytes(
            json.dumps(
                {"candidate": candidate.to_dict(), **state.to_dict()}, sort_keys=True
            ).encode(),
            "application/vnd.wayfinder.game-state+json",
        )
        with self.store.session() as session:
            games = [game for game in _scope_games(session, source_id, target_team, meta_window_id, manifest_artifact_id)
                     if game.id not in claimed]
            existing = next((game for game in games
                             if game.metadata_json.get("deep_queue_key") == candidate.deep_queue_key), None)
            if existing is None and not reviewed_override:
                existing = next((game for game in reversed(games) if (game.series.external_id, game.ordinal)
                                 == (candidate.series_key, candidate.ordinal or 1)), None)
            if existing is not None and existing.id in keep:
                return reference, existing.id, True
            if existing is not None:
                # Without a readable scoreboard a rerun reuses the index and reads no frames, so its state is always empty.
                still_empty = (not existing.rounds and not state.rounds
                               and existing.metadata_json.get("deep_queue_key") == candidate.deep_queue_key)
                saved_state = self._same_state(_saved_state_sha256(session, existing), reference)
                if reviewed_override or still_empty or saved_state is not None:
                    if unread_frames < _unread_frames(existing):
                        existing.metadata_json = {**existing.metadata_json, "machine_state": {
                            **existing.metadata_json["machine_state"], "unread_frames": unread_frames}}
                    return saved_state or reference, existing.id, True
                _refuse_reviewed(session, existing)
                if existing.rounds and unread_frames > _unread_frames(existing):
                    raise RuntimeError(
                        f"{_KEPT.format(existing.official_map)} text recognition failed in {unread_frames} "
                        f"frame{'s' if unread_frames > 1 else ''} of the scoreboard this time. Run the analysis again.")
                if existing.rounds and not state.rounds:
                    raise RuntimeError(" ".join((
                        f"{_KEPT.format(existing.official_map)} no rounds could be read this time.", *unknowns)))
                return reference, existing.id, False
            source = session.get(Source, source_id)
            if source is None:
                raise ValueError("ingested Source no longer exists")
            game = MapGame(
                series=Series(external_id=candidate.series_key, target_team=target_team,
                              metadata_json={"meta_window_id": meta_window_id}),
                ordinal=candidate.ordinal or 1,
                metadata_json={
                    "source_sha256": source_sha256,
                    "signal_manifest_artifact_id": manifest_artifact_id,
                    "reviewed_override_artifact_id": (
                        manifest_artifact_id if reviewed_override else None
                    ),
                    "meta_window_id": meta_window_id,
                    **({} if reviewed_override else {"machine_state": {
                        "sha256": reference.sha256, "revision": 0, "unread_frames": unread_frames,
                        "reader_version": reader_version.READER_VERSION}}),
                },
            )
            self._write_game_state(session, game, source, candidate, state, target_team)
            return reference, game.id, True

    def _same_state(self, saved_sha256: str | None, new: ArtifactReference) -> ArtifactReference | None:
        """The saved game state, when the new one reads the same and differs from it only in words."""

        if saved_sha256 == new.sha256:
            return new
        with self.store.session() as session:
            saved = session.scalar(select(Artifact).where(Artifact.sha256 == saved_sha256)) if saved_sha256 else None
        payload = self._artifact_json(saved.id, verify=True) if saved is not None else None
        if payload is None or not reader_version.same_readings(payload, json.loads(self.artifacts.resolve(new).read_bytes())):
            return None
        return ArtifactReference(saved.sha256, saved.relative_path, saved.size_bytes, saved.media_type)

    def _write_game_state(
        self, session: Any, game: MapGame, source: Source, candidate: Any, state: MapGameState, target_team: str
    ) -> None:
        """Fill a Map Game that has no Rounds yet."""

        segment = Segment(
            source=source,
            start_ms=candidate.start_ms,
            end_ms=candidate.end_ms,
            broadcast_state="map_game",
            metadata_json={"deep_queue_key": candidate.deep_queue_key},
        )
        session.add(segment)
        game.series.segment = segment
        game.series.opponent = next(
            (
                team
                for team in candidate.team_keys
                if team.casefold() != target_team.casefold()
            ),
            "Unknown",
        )
        game.official_map = candidate.official_map or "Unknown"
        game.completed = state.completion == CompletionStatus.COMPLETE
        game.truncated = state.completion != CompletionStatus.COMPLETE
        game.metadata_json = {
            **game.metadata_json,
            "deep_queue_key": candidate.deep_queue_key,
            "identity_evidence": list(candidate.identity_evidence),
            "observed_team_names": list(candidate.observed_team_names),
            "competitive_context": self.recorded_context.map_game_context(
                candidate.series_key, candidate.ordinal
            ),
            "critical_ambiguities": [
                _actionable_map_ambiguity(row.to_dict())
                for row in state.ambiguities
            ],
            "truncation_reasons": [row.value for row in state.truncation_reasons],
        }
        session.add(game)
        session.flush()
        for official in state.rounds:
            round_row = Round(
                map_game=game,
                number=official.number,
                setup_start_ms=official.start_ms,
                live_start_ms=official.live_start_ms,
                resolution_ms=official.resolution_ms,
                winner=official.winner,
                metadata_json=official.to_dict(),
            )
            session.add(round_row)
            session.flush()
            round_payload = official.to_dict()
            round_payload["critical_ambiguities"] = [
                _actionable_round_ambiguity(row.to_dict(), round_row.id)
                for row in official.ambiguities
            ]
            round_row.metadata_json = round_payload
            for interval in official.intervals:
                session.add(
                    StateInterval(
                        segment=segment,
                        round=round_row,
                        start_ms=interval.start_ms,
                        end_ms=interval.end_ms,
                        broadcast_state=_broadcast_state_at(
                            state.broadcast_intervals, interval.start_ms
                        ),
                        game_state="official_round",
                        round_stage=interval.kind.value,
                        detector_confidence=None,
                        evidence_json={"canonical": True},
                    )
                )

    def _replace_rounds(
        self, game_id: int, candidate: Any, state: MapGameState, reference: ArtifactReference, unread_frames: int,
        target_team: str,
    ) -> None:
        """Give an unreviewed Map Game the Rounds of a new analysis, all of them or none."""

        with self.store.session() as session:
            session.execute(text("BEGIN IMMEDIATE"))
            game = session.get(MapGame, game_id)
            _refuse_reviewed(session, game)
            old, source_id = game.series.segment, game.series.segment.source_id
            _detach_rounds(session, game)
            game.metadata_json = {**game.metadata_json, "machine_state": {
                "sha256": reference.sha256, "revision": _rounds_revision(game) + 1, "unread_frames": unread_frames,
                "reader_version": reader_version.READER_VERSION}}
            self._write_game_state(session, game, old.source, candidate, state, target_team)
            _delete_unused_segment(session, old)
        self._save_canonical_state(game_id, source_id, candidate, reference)

    def _save_canonical_state(
        self, game_id: int, source_id: int, candidate: Any, reference: ArtifactReference
    ) -> None:
        with self.store.session() as session:
            revision = _rounds_revision(session.get(MapGame, game_id))
        if self._correction_watermark(game_id):
            return
        self.runner.run_stage(
            job_key=f"map-game:{game_id}",
            stage_key="canonical_game_state",
            idempotency_key=(
                f"map-game:{game_id}:canonical:{reference.sha256}:baseline:0"
                + (f":rounds:{revision}" if revision else "")
            ),
            map_game_id=game_id,
            input_json={"source_id": source_id, "deep_queue_key": candidate.deep_queue_key},
            operation=lambda: reference,
        )

    def _leftover_games(
        self, source_id: int, target_team: str, meta_window_id: str, manifest_artifact_id: int, claimed: set[int]
    ) -> list[int]:
        """Unreviewed Map Games of an earlier analysis that this one did not find again."""

        with self.store.session() as session:
            games = _scope_games(session, source_id, target_team, meta_window_id, manifest_artifact_id)
            found = {(game.series.external_id, game.ordinal) for game in games if game.id in claimed}
            leftovers = [game for game in games if game.id not in claimed]
            for game in leftovers:
                _refuse_reviewed(session, game)
                if game.rounds and (game.series.external_id, game.ordinal) not in found:
                    raise RuntimeError(f"{_KEPT.format(game.official_map)} this map was not found this time.")
            return [game.id for game in leftovers]

    def _remove_games(self, game_ids: list[int], source_sha256: str) -> None:
        with self.store.session() as session:
            session.execute(text("BEGIN IMMEDIATE"))
            self._delete_games(session, game_ids, source_sha256)

    @staticmethod
    def _delete_games(session: Any, game_ids: Iterable[int], source_sha256: str) -> None:
        for game_id in game_ids:
            game = session.get(MapGame, game_id)
            _refuse_reviewed(session, game)
            _detach_rounds(session, game)
            # A later Map Game may get this id again, so no stage may still answer to it.
            session.execute(delete(StageRun).where(
                (StageRun.map_game_id == game_id) | (StageRun.job_key == f"progressive:{source_sha256}:{game_id}")))
            series, segment = game.series, game.series.segment
            session.delete(game)
            session.flush()
            session.delete(series)
            session.flush()
            _delete_unused_segment(session, segment)

    def _validate_canonical_reviewed_truth(
        self,
        *,
        source_id: int,
        target_team: str,
        meta_window_id: str,
        observations: Iterable[Any],
    ) -> None:
        with self.store.session() as session:
            artifact_ids = {
                artifact_id
                for game in session.scalars(
                    select(MapGame)
                    .join(Series, MapGame.series_id == Series.id)
                    .join(Segment, Series.segment_id == Segment.id)
                    .where(Segment.source_id == source_id)
                )
                if game.series.target_team.casefold() == target_team.casefold()
                and game.metadata_json.get("meta_window_id") == meta_window_id
                for artifact_id in (
                    game.metadata_json.get("reviewed_override_artifact_id"),
                )
                if isinstance(artifact_id, int)
            }
        accepted = {}
        for artifact_id in artifact_ids:
            payload = self._artifact_json(artifact_id, verify=True)
            if not isinstance(payload, Mapping):
                raise ContractError("accepted canonical source truth is unreadable")
            for row in prepare_observations(payload):
                key = (*row.round_key[:2], row.local_id)
                previous = accepted.setdefault(key, row)
                if previous != row:
                    raise ContractError(
                        "accepted canonical source truth contains conflicting reviewed facts"
                    )
        for row in observations:
            previous = accepted.get((*row.round_key[:2], row.local_id))
            if previous is not None and previous != row:
                raise ContractError(
                    "reviewed companion conflicts with accepted canonical source truth"
                )

    def _source_artifact_path(self, sha256: str) -> Path:
        with self.store.session() as session:
            artifact = session.scalar(select(Artifact).where(Artifact.sha256 == sha256))
        if artifact is None:
            raise ValueError("acquired source artifact is missing")
        return self.artifacts.resolve(
            ArtifactReference(
                artifact.sha256,
                artifact.relative_path,
                artifact.size_bytes,
                artifact.media_type,
            )
        )

    def _has_corrections(self, map_game_id: int) -> bool:
        return self._correction_watermark(map_game_id) > 0

    def _is_published(self, map_game_id: int) -> bool:
        with self.store.session() as session:
            return map_game_id in published_maps(session, [session.get(MapGame, map_game_id)])

    def _published_baselines(self, map_game_id: int) -> dict[str, int]:
        with self.store.session() as session:
            return published_maps(session, [session.get(MapGame, map_game_id)]).get(map_game_id, {})

    def _correction_watermark(self, map_game_id: int) -> int:
        with self.store.session() as session:
            return int(
                session.scalar(
                    select(GroundTruthCorrection.id)
                    .where(GroundTruthCorrection.map_game_id == map_game_id)
                    .order_by(GroundTruthCorrection.id.desc())
                    .limit(1)
                )
                or 0
            )

    def _map_game_meta_window(self, map_game_id: int | None) -> str:
        with self.store.session() as session:
            game = session.get(MapGame, map_game_id) if map_game_id is not None else None
            if game is None:
                raise ValueError("correction has no affected Map Game")
            return str(game.metadata_json.get("meta_window_id", ""))

    def _metadata_catalog(
        self,
        manifest: Mapping[str, Any],
        target_team: str,
        source_sha256: str,
    ) -> MetadataCatalog:
        reviewed = metadata_catalog(manifest, "")
        aliases = {**self.recorded_context.metadata.aliases, **reviewed.aliases}
        aliases = {**metadata_catalog({}, target_team).aliases, **aliases}
        series = {row.key: row for row in self.recorded_context.metadata.series}
        series.update({row.key: row for row in reviewed.series})
        binding = self.recorded_context.source_binding(source_sha256)
        segments = self.recorded_context.source_segments(source_sha256)
        teams = {team for row in ([binding] if binding is not None else segments) if row.series_key in series
                 for team in series[row.series_key].teams}
        return MetadataCatalog(
            aliases=aliases,
            series=tuple(series.values()),
            source_binding=binding,
            source_segments=segments,
        ).among(teams)

    def _round_contexts(
        self,
        candidates: Iterable[Any],
        states: Mapping[str, tuple[Any, MapGameState]],
        *,
        game_ids: Mapping[str, str],
        target_team: str,
        meta_window_id: str,
        round_evidence: Callable[[Any], tuple[str, ...]] | None = None,
        rounds_of: Callable[[MapGameState], Iterable[OfficialRound]] = lambda state: state.live_owned_rounds,
    ) -> tuple[
        dict[tuple[str, int, int], RoundContext],
        dict[tuple[str, int, int], tuple[int, int]],
        list[str],
    ]:
        contexts = {}
        bounds = {}
        official_maps = []
        for candidate in candidates:
            _, state = states[candidate.deep_queue_key]
            official_map = candidate.official_map or "Unknown"
            official_maps.append(official_map)
            opponent = next(
                (
                    team
                    for team in candidate.team_keys
                    if team.casefold() != target_team.casefold()
                ),
                "Unknown",
            )
            key_prefix = (candidate.series_key or "unknown", candidate.ordinal or 1)
            for round_ in rounds_of(state):
                key = (*key_prefix, round_.number)
                contexts[key] = RoundContext(
                    meta_window_id=meta_window_id,
                    map_game_id=game_ids[candidate.deep_queue_key],
                    round_number=round_.number,
                    observed_at_ms=round_.resolution_ms or round_.end_ms,
                    official_map=official_map,
                    target_team=target_team,
                    opponent=opponent,
                    side=round_.side.value if round_.side else "unknown",
                    won=round_won(round_.winner, target_team, opponent),
                    evidence_ids=(
                        round_evidence(round_) if round_evidence else round_.evidence
                    ),
                )
                bounds[key] = (
                    round_.live_start_ms or round_.start_ms,
                    round_.resolution_ms or round_.end_ms,
                )
        return contexts, bounds, official_maps

    def _materialize_observation_evidence(
        self,
        observations: Iterable[Any],
        *,
        windows: Mapping[tuple[str, int, int], tuple[tuple[int, int], ...]],
        source_id: int,
        source_sha256: str,
        source: VerifiedFile,
    ) -> dict[str, tuple[str, ...]]:
        result = {}
        for row in observations:
            interval = next(
                (
                    value
                    for value in windows.get(row.round_key, ())
                    if value[0] <= row.timestamp_ms < value[1]
                ),
                None,
            )
            if interval is None:
                raise ValueError("reviewed observation is outside canonical live evidence")
            spec = evidence_clip(
                source_id=str(source_id),
                source_sha256=source_sha256,
                timestamp_ms=row.timestamp_ms,
                interval_start_ms=interval[0],
                interval_end_ms=interval[1],
            )
            clip = self._materialize_evidence_clip(spec, source.path, source)
            if row.timestamp_ms >= clip.end_ms:
                raise ContractError("reviewed observation is after the last picture of its source video")
            result[row.local_id] = (clip.sha256,)
        return result

    def _materialize_round_evidence(
        self,
        *,
        source_id: int,
        source_sha256: str,
        source: VerifiedFile,
        timestamp_ms: int | None,
        start_ms: int,
        end_ms: int,
    ) -> str:
        if timestamp_ms is None:
            raise ValueError("reviewed Round has no evidence timestamp")
        timestamp_ms = min(timestamp_ms, end_ms - 1)
        spec = evidence_clip(
            source_id=str(source_id),
            source_sha256=source_sha256,
            timestamp_ms=timestamp_ms,
            interval_start_ms=start_ms,
            interval_end_ms=end_ms,
        )
        clip = self._materialize_evidence_clip(spec, source.path, source)
        return clip.sha256

    def _materialize_evidence_clip(
        self, spec: ClipSpec, source_path: Path, source: VerifiedFile | None = None
    ) -> EvidenceClip:
        source = source or VerifiedFile(source_path)
        return self._register_evidence_clip(spec, source, self._cut_evidence_clip(spec, source))

    def _evidence_clips(
        self, specs: Iterable[ClipSpec], source: VerifiedFile
    ) -> Iterator[EvidenceClip | ClipRefused]:
        """Yield the registered clip of each request in order, or why its footage was refused."""

        pool = ThreadPoolExecutor(_CLIP_WORKERS)
        try:
            cuts: dict[str, Future[EvidenceClip]] = {}
            requests = []
            for spec in specs:
                if spec.sha256 not in cuts:
                    cuts[spec.sha256] = pool.submit(self._cut_evidence_clip, spec, source)
                requests.append((spec, cuts[spec.sha256]))
            for spec, cut in requests:
                try:
                    yield self._register_evidence_clip(spec, source, cut.result())
                except ClipRefused as error:
                    yield error
        finally:
            pool.shutdown(cancel_futures=True)

    def _cut_evidence_clip(self, spec: ClipSpec, source: VerifiedFile) -> EvidenceClip:
        source_sha256 = source.sha256()
        if source_sha256 != spec.source_sha256:
            raise ContractError("clip source content does not match the recorded fingerprint")
        return self._evidence_clip_cache.get(spec.sha256) or regenerate_clip(
            spec,
            source.path,
            self.artifacts,
            verified_source_sha256=source_sha256,
        )

    def _register_evidence_clip(self, spec: ClipSpec, source: VerifiedFile, clip: EvidenceClip) -> EvidenceClip:
        path = self.artifacts.resolve(clip)
        if not path.is_file() or path.stat().st_size != clip.size_bytes or file_sha256(path) != clip.sha256:
            raise ContractError("evidence clip failed integrity verification")
        if source.sha256() != spec.source_sha256:
            raise ContractError("source changed while evidence was being generated")
        # Only a clip that passed both checks may become evidence or be reused.
        self.store.register_artifact(clip)
        self.store._record_source_clip(clip, source_sha256=spec.source_sha256, start_ms=clip.start_ms, end_ms=clip.end_ms)
        self._evidence_clip_cache[spec.sha256] = clip
        return clip

    def _publish_progressive_dossier(
        self,
        *,
        game_id: int,
        candidate: Any,
        target_team: str,
        meta_window_id: str,
        source_sha256: str,
        index_progress: Mapping[str, object],
    ) -> None:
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
        encoded = json.dumps(payload, sort_keys=True).encode()
        reference = self.artifacts.put_bytes(
            encoded, "application/vnd.wayfinder.dossier+json"
        )
        for job_key, map_game_id in (
            (f"progressive:{source_sha256}:{game_id}", None),
            (f"map-game:{game_id}", game_id),
        ):
            if map_game_id is not None and self._has_corrections(map_game_id):
                continue
            self.runner.run_stage(
                job_key=job_key,
                stage_key="dossier",
                idempotency_key=f"{job_key}:dossier:{hashlib.sha256(encoded).hexdigest()}",
                map_game_id=map_game_id,
                input_json={
                    "target_team": target_team,
                    "meta_window_id": meta_window_id,
                    "map_game_ids": [game_id],
                    "progressive": True,
                },
                operation=lambda: reference,
            )

    def _build_dossier(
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

    def _source_payload(
        self, batch_id: str, run: StageRun, *, include_result: bool = True, search: StageRun | None = None
    ) -> dict[str, Any]:
        index = int(run.stage_key.split(":", 1)[1])
        source = str(run.input_json.get("source", ""))
        inner_runs = {
            row.stage_key: row
            for row in self.store.stage_runs_for_job(
                self._source_analysis_job_key(
                    source,
                    str(run.input_json.get("target_team", "")),
                    str(run.input_json.get("meta_window_id", "")),
                )
            )
        }
        if search is not None:
            inner_runs["official_match"] = search
        planned = ["source_probe", "source_acquire"] if source.startswith(("http://", "https://")) else ["source_acquire"]
        planned.extend(
            key
            for key in (
                "reviewed_override_manifest",
                "scoreboard_layout",
                "scoreboard_readings",
                "official_match",
                "automatic_broadcast_index",
                "broadcast_index",
            )
            if key in inner_runs
        )
        result = self._artifact_json(run.output_artifact_id, verify=True) if run.output_artifact_id else None
        source_id = result.get("source_id") if isinstance(result, Mapping) else None
        analysis = result.get("analysis") if isinstance(result, Mapping) else None
        if include_result and isinstance(analysis, dict):
            records = analysis.get("source_manifest_tactical_coverage")
            basis = analysis.get("tactical_coverage_basis")
            status = {"status": "unknown", "basis_revision": None, "current_revision": None}
            source_exists = False
            revision = None
            if isinstance(source_id, int) and not isinstance(source_id, bool):
                with self.store.session() as session:
                    source_exists = session.get(Source, source_id) is not None
                    revision = session.scalar(
                        select(GroundTruthCorrection.id)
                        .join(MapGame, GroundTruthCorrection.map_game_id == MapGame.id)
                        .join(Series, MapGame.series_id == Series.id)
                        .join(Segment, Series.segment_id == Segment.id)
                        .where(Segment.source_id == source_id)
                        .order_by(GroundTruthCorrection.id.desc()).limit(1)
                    )
            if (isinstance(records, list) and records and isinstance(basis, dict)
                    and isinstance(source_id, int) and not isinstance(source_id, bool)
                    and basis.get("source_id") == source_id
                    and type(basis.get("correction_revision")) is int
                    and basis["correction_revision"] == 0):
                if source_exists:
                    revision = revision or 0
                    status = {"status": "current" if revision == 0 else "stale",
                              "basis_revision": 0, "current_revision": revision}
            analysis["tactical_coverage_revision"] = status
            analysis["effective_tactical_coverage"] = records if status["status"] == "current" else []
            if not source_exists or revision:
                analysis["rounds"] = []
                analysis["observations"] = []
                if "machine_read_rounds" in analysis:
                    analysis["machine_read_rounds"] = []
                analysis["source_baseline_withheld"] = True
        manifest_artifact_id = (
            analysis.get("manifest_artifact_id")
            if isinstance(analysis, Mapping)
            else None
        )
        manifest_run = inner_runs.get("reviewed_override_manifest")
        if manifest_artifact_id is None and manifest_run is not None:
            manifest_artifact_id = manifest_run.output_artifact_id
        acquire = inner_runs.get("source_acquire")
        if source_id is None and acquire and acquire.output_artifact_id is not None:
            artifact = self.store.artifact(acquire.output_artifact_id)
            if artifact is not None:
                with self.store.session() as session:
                    source_id = session.scalar(
                        select(Source.id).where(
                            Source.content_sha256 == artifact.sha256
                        )
                    )
        searching = search is not None and search.status == "running"
        detail = self._search_text(batch_id, index) if searching else None
        stages = [
            {
                "key": key,
                "status": (
                    "pending"
                    if key == "official_match" and searching and detail is None
                    else inner_runs[key].status
                    if key in inner_runs
                    else "completed"
                    if run.status == "completed" and result is not None
                    else "pending"
                ),
                "error": inner_runs[key].error if key in inner_runs else None,
                **({"detail": detail} if key == "official_match" and detail is not None else {}),
            }
            for key in planned
        ]
        return {
            "index": index,
            "source": source,
            "source_id": source_id,
            "signal_manifest_artifact_id": manifest_artifact_id,
            "status": run.status,
            "progress": 100 if run.status == "completed" else round(
                100 * sum(row["status"] == "completed" for row in stages) / len(stages)
            ),
            "stages": stages,
            **({"result": result} if include_result else {}),
            "error": run.error,
        }

    def _map_games(
        self,
        sources: list[dict[str, Any]],
        *,
        target_team: str,
        meta_window_id: str,
    ) -> list[dict[str, Any]]:
        scopes = {
            (
                row.get("source_id"),
                row.get("signal_manifest_artifact_id"),
            )
            for row in sources
            if row.get("source_id") is not None
            and row.get("signal_manifest_artifact_id") is not None
        }
        if not scopes:
            return []
        with self.store.session() as session:
            games = list(
                session.scalars(
                    select(MapGame)
                    .join(Series, MapGame.series_id == Series.id)
                    .join(Segment, Series.segment_id == Segment.id)
                    .where(Segment.source_id.in_({row[0] for row in scopes}))
                    .order_by(MapGame.id)
                )
            )
            rows = [
                {
                    "id": game.id,
                    "official_map": game.official_map,
                    "ordinal": game.ordinal,
                    "target_team": game.series.target_team,
                    "opponent": game.series.opponent,
                    "opponent_name": opponent_name(self.recorded_context, game, (
                        self.recorded_context.metadata.resolve_team(game.series.target_team)
                        or game.series.target_team).casefold()),
                    "completed": game.completed,
                    "truncated": game.truncated,
                    "identity_evidence": game.metadata_json.get(
                        "identity_evidence", []
                    ),
                    "observed_team_names": game.metadata_json.get(
                        "observed_team_names", []
                    ),
                    "competitive_context": game.metadata_json.get(
                        "competitive_context"
                    ),
                }
                for game in games
                if (
                    game.series.segment.source_id,
                    game.metadata_json.get("signal_manifest_artifact_id"),
                )
                in scopes
                if game.series.target_team.casefold() == target_team.casefold()
                and game.metadata_json.get("meta_window_id") == meta_window_id
            ]
            if rows:
                ids = [row["id"] for row in rows]
                corrections = list(session.scalars(select(GroundTruthCorrection).where(
                    GroundTruthCorrection.map_game_id.in_(ids)).order_by(GroundTruthCorrection.id)))
                for row in rows:
                    try:
                        effective = effective_replacement(corrections, target_type="map_games", target_id=row["id"])
                    except ValueError:
                        row.update(official_map="Unknown", target_team="Unknown", opponent="Unknown", opponent_name="Unknown",
                                   identity_status="unavailable")
                        continue
                    for key in ("official_map", "target_team", "opponent"):
                        if key in effective:
                            row[key] = effective[key]
                    if "opponent" in effective:
                        row["opponent_name"] = effective["opponent"]
        try:
            readiness = {
                result.map_game_id: result
                for result in ReviewService(self.store, self.artifacts).readiness_many(row["id"] for row in rows)
            }
        except ValueError:
            readiness = {}
        for row in rows:
            if row.get("identity_status") == "unavailable" or row["id"] not in readiness:
                row.update(map_game_id=row["id"], ready=False, blocking_review_item_keys=[],
                           stale_stage_keys=["correction_history"])
            else:
                row.update(readiness[row["id"]].to_dict())
        return rows

    def _artifact_path(self, artifact: Artifact) -> Path:
        return self.artifacts.resolve(
            ArtifactReference(
                artifact.sha256,
                artifact.relative_path,
                artifact.size_bytes,
                artifact.media_type,
            )
        )

    def _artifact_json(self, artifact_id: int | None, *, verify: bool = False) -> Any:
        artifact = self.store.artifact(artifact_id) if artifact_id is not None else None
        if artifact is None:
            return None
        path = self._artifact_path(artifact)
        try:
            content = path.read_bytes()
            if verify and (len(content) != artifact.size_bytes or hashlib.sha256(content).hexdigest() != artifact.sha256):
                return None
            return json.loads(content)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None

    @staticmethod
    def _batch_key(batch_id: str) -> str:
        try:
            return f"batch:{uuid.UUID(batch_id)}"
        except ValueError as error:
            raise ValueError("Batch not found") from error

    def _source_job_key(self, batch_id: str, index: int) -> str:
        inputs = self._source_inputs(batch_id, index)
        return self._source_analysis_job_key(
            str(inputs.get("source", "")), str(inputs.get("target_team", "")), str(inputs.get("meta_window_id", "")))

    def _source_inputs(self, batch_id: str, index: int) -> Mapping[str, Any]:
        """What was submitted for one recording."""

        run = next(
            (
                row
                for row in self.store.stage_runs_for_job(self._batch_key(batch_id))
                if row.stage_key == f"source:{index}"
            ),
            None,
        )
        if run is None:
            raise ValueError("Batch not found")
        return run.input_json

    @staticmethod
    def _source_analysis_job_key(
        source: str, target_team: str, meta_window_id: str
    ) -> str:
        scope = json.dumps(
            [source, target_team.casefold(), meta_window_id], separators=(",", ":")
        )
        return f"source-analysis:{_digest(scope)}"


def _scope_games(
    session: Any, source_id: int, target_team: str, meta_window_id: str, manifest_artifact_id: int
) -> list[MapGame]:
    return [
        game
        for game in session.scalars(
            select(MapGame).join(Series).join(Segment).where(Segment.source_id == source_id).order_by(MapGame.id)
        )
        if game.series.target_team.casefold() == target_team.casefold()
        and game.metadata_json.get("meta_window_id") == meta_window_id
        and game.metadata_json.get("signal_manifest_artifact_id") == manifest_artifact_id
    ]


def _rounds_revision(game: MapGame) -> int:
    """How often the Rounds of this Map Game were replaced."""
    return (game.metadata_json.get("machine_state") or {}).get("revision", 0)


def _unread_frames(game: MapGame) -> int:
    """In how many scoreboard frames no text could be read when the saved Rounds were."""
    return (game.metadata_json.get("machine_state") or {}).get("unread_frames", 0)


def _saved_state_sha256(session: Any, game: MapGame) -> str | None:
    """The game state that the saved Rounds of an unreviewed Map Game come from, or None when that is unclear."""
    if saved := game.metadata_json.get("machine_state"):
        return saved["sha256"]
    # Older databases name it only in the stage that saved it.
    states = {sha256 for sha256, inputs in session.execute(
        select(Artifact.sha256, StageRun.input_json).join(StageRun, StageRun.output_artifact_id == Artifact.id)
        .where(StageRun.map_game_id == game.id, StageRun.stage_key == "canonical_game_state"))
        if not (inputs or {}).get("correction_id")}
    return states.pop() if len(states) == 1 else None


def _refuse_newer(saved: Mapping[str, Any]) -> None:
    """Stop this version of the app from replacing what a newer one has read."""
    if reader_version.read_by(saved) == "newer":
        raise ValueError(_NEWER_READER)


def _refuse_reviewed(session: Any, game: MapGame) -> None:
    """Stop a new analysis from replacing rounds of a newer reader, or anything a person has corrected or reviewed."""
    _refuse_newer(game.metadata_json.get("machine_state") or {})
    if session.scalar(select(GroundTruthCorrection.id).where(GroundTruthCorrection.map_game_id == game.id).limit(1)):
        raise RuntimeError(f"{_KEPT.format(game.official_map)} a person has corrected this map.")
    if (game.metadata_json.get("reviewed_override_artifact_id") is not None or tactical_baseline_runs(session, game)
            or any(not (row.metadata_json or {}).get("machine_read") for row in game.rounds)):
        raise RuntimeError(f"{_KEPT.format(game.official_map)} a person has reviewed its rounds.")


def _detach_rounds(session: Any, game: MapGame) -> None:
    """Take the Rounds off a Map Game. Detector output is never deleted, so it stays with the footage of the old Segment."""
    rounds = select(Round.id).where(Round.map_game_id == game.id)
    session.execute(update(StateInterval).where(StateInterval.round_id.in_(rounds)).values(round_id=None),
                    execution_options={"synchronize_session": False})
    session.execute(delete(Round).where(Round.map_game_id == game.id), execution_options={"synchronize_session": False})
    session.expire_all()


def _delete_unused_segment(session: Any, segment: Segment) -> None:
    session.flush()
    if session.scalar(select(StateInterval.id).where(StateInterval.segment_id == segment.id).limit(1)) is None:
        session.delete(segment)


def _nothing_found(reason: str | None, closest: Iterable[Any] = ()) -> dict[str, Any]:
    """What a search for the match of a recording ends with. Without a reason, its match is saved."""

    return {"reason": reason, "closest": [row.to_dict() for row in closest]}


def _lost_choice(row: Mapping[str, Any]) -> str:
    """Names a match that a person chose and that no map of the recording can keep."""

    where = f"the map {_part_text(row)}" if "start_ms" in row else "the whole recording"
    return (f"The match that a person chose for {where}, {_match_text(row['record'])}, could not be kept, because that part "
            "is not shown as one map anymore")


def _lost_matches(before: Mapping[str, Any], now: Mapping[str, Any], shown: Iterable[Any], new: Any) -> list[tuple[str, bool]]:
    """Name the matches in the saved file before that are not in the new one, and whether the app looks for another.

    new is the map a person just chose a match for. Without it, only the matches that a person chose are named."""

    rows = lambda file: (*file["maps"], *waiting_choices(file))
    key = lambda row: (*_official_id(row), row["record"]["chosen_by"] == "person")
    kept = {key(row) for row in rows(now) if new is None or row["start_ms"] != new.start_ms}
    taken, lost = {_official_id(row) for row in now["maps"]}, []
    # A newer choice replaces the match of its own map. When two maps are shown as one now, both matches are lost.
    replaced = [row for row in rows(before) if new is not None and same_part(new, row["start_ms"], row["end_ms"])]
    picked_now = {_official_id(row) for row in now["maps"] if new is not None and row["start_ms"] == new.start_ms}
    for row in rows(before):
        chosen = row["record"]["chosen_by"] == "person"
        if key(row) in kept or row in replaced and (len(replaced) == 1 or _official_id(row) in picked_now):
            continue
        starts = {part.start_ms for part in shown if same_part(part, row["start_ms"], row["end_ms"])}
        reason = next((part["reason"] for part in now["left_out"] if part["start_ms"] in starts), None)
        if new is not None and reason and (not chosen or _official_id(row) in taken):
            lost.append((f"The map {_part_text(row)} lost its match, {_match_text(row['record'])}. {reason.rstrip('.')}", True))
        elif chosen:
            lost.append((_lost_choice(row), False))
    return lost


def _official_id(row: Mapping[str, Any]) -> tuple[str, int]:
    return row["record"]["series_id"], row["record"]["ordinal"]


def _match_text(record: Mapping[str, Any]) -> str:
    return f"{record['official_map']} of {' against '.join(record['teams'])} on {record['date']}"


def _closest(search: Mapping[str, Any]) -> bool:
    """Whether a person can choose a match for this recording, or for one of its maps."""

    return any(row["closest"] for row in (search, *(search.get("maps") or ())))


def _short(record: Mapping[str, Any]) -> dict[str, Any]:
    """What a page shows of a saved match."""

    return {name: record[name] for name in ("series_id", "ordinal", "official_map", "date", "event", "teams", "score",
                                            "chosen_by")}


def _part_text(part: Mapping[str, Any]) -> str:
    return f"from {clock_text(part['start_ms'])} to {clock_text(part['end_ms'])}"


def _one_reason(parts: Iterable[Mapping[str, Any]]) -> str:
    """Why no map of a recording has its match."""

    parts = tuple(parts)
    reasons = {part["reason"].rstrip(".") for part in parts}
    return reasons.pop() if len(reasons) == 1 else ". ".join(
        f"The map {_part_text(part)}: {part['reason'].rstrip('.')}" for part in parts)


def _unmatched_scoreboard(
    candidates: Iterable[Any], readings: Iterable[HUDSignal], target_team: str, target_key: str | None
) -> dict[str, str]:
    """Say why Rounds that the scoreboard shows were not saved, and in which part of the recording."""

    candidates = tuple(candidates)
    if not any(row.series_key for row in candidates):
        return {"The scoreboard was read, but the app does not know which match this recording shows, "
                "so no rounds or kills were saved.": ""}
    reasons = {}
    for row in candidates:
        if row.selected_for_deep_analysis or not any(
            reading.overlay_present and row.start_ms <= reading.timestamp_ms < row.end_ms for reading in readings
        ):
            continue
        why = (
            f"{target_team} does not play in the match shown there"
            if row.series_key is not None and target_key not in row.team_keys
            else "the app does not know which match is shown there"
        )
        place = f"from {clock_text(row.start_ms)} to {clock_text(row.end_ms)}"
        reasons[f"The scoreboard was read {place}, but {why}, so no rounds or kills were saved from that part."] = place
    return reasons


def _refuse_changed_corrected_baseline(session: Any, baselines: Mapping[int, Mapping[str, int]]) -> None:
    for game_id, stages in baselines.items():
        published = published_maps(session, [session.get(MapGame, game_id)]).get(game_id)
        if published and published != stages and session.scalar(select(GroundTruthCorrection.id).where(
                GroundTruthCorrection.map_game_id == game_id).limit(1)) is not None:
            raise ValueError(f"a correction was saved for Map Game {game_id} while its source was reanalyzed; "
                             "the previously published analysis is kept")


def _maps_to_keep(session: Any, games: Iterable[MapGame], published: Mapping[str, Any]) -> dict[int, int]:
    """The corrected maps in a published analysis that an older reader read, with its version.

    They keep the readings that their corrections were made on, and are not read again.
    """
    corrected = set(session.scalars(select(GroundTruthCorrection.map_game_id)))
    keep = {}
    for game in games:
        stages = (published.get("baselines") or {}).get(str(game.id))
        if game.id not in corrected or stages is None:
            continue
        kept = published.get("kept_maps") or {}
        if str(game.id) in kept:
            saved = {"reader_version": kept[str(game.id)]}
        elif "reader_version" in published:
            saved = published
        else:
            run = session.get(StageRun, stages.get("vision_detections", 0))
            saved = run.input_json if run is not None else {}
        if reader_version.read_by(saved) == "older":
            keep[game.id] = reader_version.version_of(saved)
    return keep


class _KeptMap(NamedTuple):
    baselines: dict[str, int]
    rounds: list[Mapping[str, Any]]
    observations: list[AnalysisObservation]
    official_record: list[Mapping[str, Any]]
    notices: dict[str, dict[str, Any]]


def _kept_map(published: Mapping[str, Any], game_id: int, contexts: Mapping[int, RoundContext]) -> _KeptMap:
    """What a published analysis has about one map. contexts are its reviewed Rounds, by number."""
    own = lambda name: [row for row in published.get(name) or () if str(row["map_game_id"]) == str(game_id)]
    return _KeptMap(
        dict(published["baselines"][str(game_id)]),
        [row for row in published.get("machine_read_rounds") or () if row["context"]["map_game_id"] == str(game_id)],
        # What a person saw comes from the reviewed file again.
        [saved_observation(row, contexts[row["round_number"]]) for row in own("observations") if not row["reviewed"]],
        own("official_record"),
        {row.text: {"map_game_id": str(game_id), "place": row.place, "kind": row.kind,
                    "round_number": row.round_number, "body": row.body}
         for row in saved_notices(published) if row.game_id == game_id and row.body != _KEPT_FOR_CORRECTION},
    )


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


def _batch_status(batch: str, sources: Sequence[str], searched: bool) -> str:
    """The state of a batch, from its own run, those of its recordings, and whether a search for a match began."""

    if batch == "failed":
        return "failed"
    unread = any(status not in {"completed", "failed"} for status in sources)
    # The report is made after the last recording, and that can still fail.
    if unread or batch != "completed":
        return "processing" if batch == "running" or searched or not unread else "pending"
    return "partial" if "failed" in sources else "completed"


def _saved_inputs(saved: bytes | None) -> dict[str, Any] | None:
    try:
        inputs = json.loads(saved or b"")
    except (RecursionError, ValueError):
        return None
    return inputs if isinstance(inputs, dict) else None


@contextmanager
def _damaged_text(session: Any) -> Iterator[None]:
    """Read text that is not UTF-8 with a mark in it, where the database driver would refuse the whole answer."""

    connection = session.connection().connection.driver_connection
    usual, connection.text_factory = connection.text_factory, lambda saved: saved.decode("utf-8", "replace")
    try:
        yield
    finally:
        connection.text_factory = usual


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _fact_interval(
    intervals: Iterable[StateInterval], timestamp_ms: int, end_ms: int | None
) -> StateInterval | None:
    stop = end_ms or timestamp_ms + 1
    rows = tuple(sorted(intervals, key=lambda interval: interval.start_ms))
    owner = next(
        (
            interval
            for interval in rows
            if interval.broadcast_state == BroadcastState.LIVE_OBSERVER_FEED.value
            and interval.start_ms <= timestamp_ms < interval.end_ms
        ),
        None,
    )
    if owner is None:
        return None
    covered_until = timestamp_ms
    for interval in rows:
        if (
            interval.round_id == owner.round_id
            and interval.broadcast_state == BroadcastState.LIVE_OBSERVER_FEED.value
            and interval.end_ms > covered_until
            and interval.start_ms <= covered_until
        ):
            covered_until = interval.end_ms
            if stop <= covered_until:
                return owner
    return None


def _empty_stretches(
    coverage: Iterable[Mapping[str, Any]], found: Collection[tuple[int, str]], intervals: Iterable[StateInterval]
) -> Iterator[tuple[StateInterval, dict[str, Any]]]:
    """The stretches where nothing was found, each with the part of the Round it is in.

    Neighbouring samples that say the same are one stretch, from the start of the first to the end of the last. Older
    versions saved a row for each. The list in the stage input still has them all.
    """
    intervals = tuple(intervals)
    said = lambda row: {key: value for key, value in row.items() if key not in {"timestamp_ms", "end_ms"}}
    for span, _frames in coverage_spans(coverage):
        owner = stretch = None
        for row in span:
            timestamp_ms, lane, end_ms = row.get("timestamp_ms"), row.get("lane"), row.get("end_ms")
            interval = None
            if type(timestamp_ms) is int and isinstance(lane, str) and (timestamp_ms, lane) not in found:
                interval = _fact_interval(intervals, timestamp_ms, end_ms if isinstance(end_ms, int) else None)
            if interval is not None and interval is owner and type(end_ms) is int and said(row) == said(stretch):
                stretch["end_ms"] = end_ms
                continue
            if stretch is not None:
                yield owner, stretch
            owner, stretch = interval, None if interval is None else dict(row)
        if stretch is not None:
            yield owner, stretch


def _actionable_round_ambiguity(value: Mapping[str, Any], round_id: int) -> dict[str, Any]:
    code = str(value.get("code", ""))
    start_ms = int(value.get("start_ms", 0))
    end_ms = int(value.get("end_ms", start_ms + 1))
    fields = {
        "missing_setup": {"setup_start_ms": start_ms},
        "missing_live_start": {"live_start_ms": start_ms},
        "missing_round_outcome": {"resolution_ms": end_ms},
    }
    replacement = fields.get(code)
    return {
        **value,
        "correction_kind": "round" if replacement is not None else None,
        "target_id": round_id if replacement is not None else None,
        "source_evidence": [
            {
                "label": "Candidate boundary in source footage",
                "timestamp_ms": start_ms,
                "observation": "Verify this frame before selecting the candidate fact.",
            }
        ],
        "competing_facts": (
            [
                {
                    "label": "Use the reviewed candidate boundary",
                    "correction_kind": "round",
                    "target_id": round_id,
                    "replacement": replacement,
                }
            ]
            if replacement is not None
            else []
        ),
        "effect": "Recomputes only this Map Game and its downstream dossier.",
    }


def _actionable_map_ambiguity(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **value,
        "correction_kind": None,
        "target_id": None,
        "source_evidence": [
            {
                "label": "Unresolved Map Game boundary",
                "timestamp_ms": int(value.get("start_ms", 0)),
            }
        ],
        "competing_facts": [],
        "effect": "Official Rounds remain blocked until corroborated boundary evidence exists.",
    }


def _candidate_intervals(
    intervals: Iterable[BroadcastInterval], start_ms: int, end_ms: int
) -> tuple[BroadcastInterval, ...]:
    return tuple(
        BroadcastInterval(
            max(start_ms, row.start_ms),
            min(end_ms, row.end_ms),
            row.state,
            row.confidence,
            row.evidence,
            row.conflicts,
        )
        for row in intervals
        if row.start_ms < end_ms and row.end_ms > start_ms
    )


def _broadcast_state_at(
    intervals: Iterable[BroadcastInterval], timestamp_ms: int
) -> str:
    return next(
        (
            row.state.value
            for row in intervals
            if row.start_ms <= timestamp_ms < row.end_ms
        ),
        BroadcastState.UNKNOWN.value,
    )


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


def _dossier_map_game_ids(payload: Mapping[str, Any]) -> list[int]:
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
