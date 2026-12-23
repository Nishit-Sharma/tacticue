from __future__ import annotations

import hashlib
import json
import logging
import math
import subprocess
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, NamedTuple, Sequence

from sqlalchemy import Integer, LargeBinary, Text, cast, delete, func, select, text, true, update
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from wayfinder import reader_version, round_corrections
from wayfinder.analysis import (
    AnalysisObservation,
    RoundContext,
    derive_round_tactics,
    tactical_observations,
)
from wayfinder.analysis.aggregate import round_won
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
    SourcePublication,
    StageRun,
    StateInterval,
    now_ms,
)
from wayfinder.corrections import effective_correction_leaves, effective_replacement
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
    provenance,
    validate_provenance,
    _VIDEO_UNREADABLE,
    _layout_path,
)
from wayfinder.game_state import reconstruct_game_state
from wayfinder.ingest import Ingestor, recording_path
from wayfinder.jobs import JobRunner
from wayfinder.indexer import IndexSample, MetadataCatalog, build_broadcast_index
from wayfinder.notices import Notice, NoticeKind
from wayfinder.pipeline import BroadcastIndexPipeline
from wayfinder.round_corrections import READING_CORRECTION, changes_for
from wayfinder.reviewed_manifest import (
    NO_COMPANION,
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
    _extracted_by,
    _published_analysis,
    coverage_spans,
    published_extraction,
    published_maps,
    report_scope_games,
    result_file,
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
from wayfinder import unknown_match
from wayfinder.recorded_context import NO_MATCH_WINDOWS, RecordedContext, default_recorded_context, waiting_choices
from backend.later_match import KEPT_WITHOUT_MATCH, came_later, give_match, maps_to_move
from backend.machine_read import has_other_corrections, map_place, older_reader, opponent_name, saved_notices, team_keys
from backend.recompute import recompute_correction, saved_observation
from backend.left_out import every_choice, leave_out, move_choice, recordings_left_out
from backend.report import Opened, Report, can_run_again, dossier_map_game_ids
from backend.report_recordings import recordings, saved_runs
from backend import match_search, screen_readings, unfinished
from backend.opened_clips import OpenedClips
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
_HASH_WORKERS = 8
# The clip of a round's end: the new score is there for its second half. A kill's clip that shows this much of both serves too.
_END_CLIP_MS = 2_000
_END_SHOWN_MS = 1_000
# It only has to show the score, and one that takes longer than this is given up.
_SMALL_CLIP = {"max_height": 720, "max_rate": 30}
_END_CLIP_OPTIONS = {**_SMALL_CLIP, "timeout_s": 60}
# Beside a hidden scoreboard, a kill can be missing from so long before it. KILLS_MISSING says the same to a coach.
_MISSED_BEFORE_MS = 2_000
_MISSED_BEFORE = {NoticeKind.END_UNKNOWN, NoticeKind.AFTER_END, NoticeKind.VIEW_INTERRUPTED}
# A Round with one of these can have begun long before it was first seen.
_BEGAN_UNSEEN = {NoticeKind.START_UNKNOWN, NoticeKind.PLAY_NOT_SHOWN}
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


class _ResultSummary(NamedTuple):
    # Nothing, when the file of the result is gone.
    source_id: int | None
    # What the result says about maps that it lacks, and why it has no rounds.
    stopped: Mapping[str, Any] | None
    no_rounds: str | None
    # What it says about other maps of the recording that it does not have.
    absent: tuple[str, ...] = ()


class _Shown(NamedTuple):
    """The published result of one recording, as the texts about its batches need it."""

    source_id: int
    artifact_id: int
    path: Path
    # Of the file, to notice when it changed. Nothing, when it is gone.
    state: tuple[int, ...] | None
    # Nothing, when the file cannot be trusted.
    result: unfinished.Published | None

    @property
    def gone(self) -> bool:
        return self.state is None


class _EvidenceFile(NamedTuple):
    path: Path
    size_bytes: int
    media_type: str


class _InReport(NamedTuple):
    """What a report shows, for the texts about its batches."""

    # The recordings with a map in it or held back from it, and those left out of it. It lists them all and says why.
    linked: frozenset[int]
    map_game_ids: frozenset[int]
    # The names that people gave its maps.
    names: Mapping[int, str]
    # When it is looked at again although nothing was saved since, on the clock of time.monotonic().
    until: float = math.inf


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
        screen: screen_readings.ScreenReaders | None = None,
    ):
        """Without official, the app looks for no match itself and asks no service. Without screen, it reads only the
        scoreboard and the killfeed."""

        self.screen = screen
        self.official = official
        # The searches that run now, by batch and recording, with how many matches they have looked at.
        self._searched: dict[tuple[str, int], tuple[int, int] | None] = {}
        self._context_lock = threading.Lock()
        self.store = store
        self.artifacts = artifacts
        store.artifact_root = artifacts.root
        self.runner = JobRunner(store, artifacts)
        self.ingestor = Ingestor(store=store, artifacts=artifacts)
        # The recordings whose match is being looked for again right now.
        self.looking: set[str] = set()
        self._evidence_clip_cache: dict[str, EvidenceClip] = {}
        self._evidence_files: dict[str, VerifiedFile] = {}
        self.opened_clips = OpenedClips(store, artifacts, _SMALL_CLIP, self._source_artifact_path)
        self._result_summaries: dict[int, tuple[Path, _ResultSummary]] = {}
        self._in_reports: dict[int, _Shown] = {}
        self._shown: tuple[Any, dict[tuple[str, str], _InReport]] = None, {}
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
        screen: screen_readings.ScreenReaders | None = None,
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
            screen=screen,
        )

    def meta_windows(self) -> list[dict[str, Any]]:
        return [*self.recorded_context.choices(), unknown_match.CHOICE]

    def submit_batch(
        self, *, sources: Iterable[str], target_team: str, meta_window_id: str, match_known: bool = False,
        lost: Mapping[int, str] | None = None, newer_reader: bool = False, recording: str | None = None,
    ) -> dict[str, Any]:
        """lost names, for a source, the matches that a person's choice took away. Its report says so.

        With newer_reader, a map whose rounds a person corrected is read again too. The corrections stay. recording is the
        hash of the one source that the app already has, so its own copy is read when the file has moved."""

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
        if window == unknown_match.NOT_KNOWN_WINDOW:
            window = ""  # The next run looks for the match again.
        if window and window != unknown_match.SCRIM_WINDOW:
            self.recorded_context.resolve_window(window)
        elif not window and not match_known and not self.official.has_key() and self.official.key_saved():
            raise ValueError("The saved GRID key cannot be read. Unlock the Keychain, or choose the event in Meta Window")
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
                input_json={**common, "source": source, "index": index, **({"lost": lost[index]} if lost and index in lost else {}),
                            **({"newer_reader": True} if newer_reader else {}),
                            **({"recording": recording} if recording else {})},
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
                             and (came_later(game) or max(abs(row.start_ms - saved.start_ms), abs(row.end_ms - saved.end_ms))
                                  <= _SAME_MAP_MS)), None)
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
                            baselines: Mapping[int, Mapping[str, int]], analysis: Mapping[str, Any]) -> None:
        """Runs in the step that publishes, so nothing can change between this look and the new result."""
        self._refuse_newer_result(session, source_id, target_team, meta_window_id)
        if not analysis.get("stopped"):
            # Every map was read, so the next run reads them all again.
            session.execute(delete(StageRun).where(StageRun.stage_key == "map_reading", StageRun.map_game_id.in_(baselines)))
        elif unfinished.has_less(analysis, self._published(session, source_id, target_team, meta_window_id)):
            raise ValueError(f"{analysis['stopped']['text']} {unfinished.KEPT}")
        _refuse_changed_corrected_baseline(session, baselines)
        for game_id in baselines:
            game = session.get(MapGame, game_id)
            if game is not None and game.metadata_json.get("teams_changed"):
                round_corrections.change_teams(session, game_id)
                game.metadata_json = {**game.metadata_json, "teams_changed": False}
            if game is not None and game.metadata_json.get(unknown_match.NOT_READ_YET):
                game.metadata_json = {**game.metadata_json, unknown_match.NOT_READ_YET: False}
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
        if publication is not None and (path := result_file(session, publication)) is not None:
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
            source_stages = {"reviewed_override_manifest", "reviewed_companion_revision", "scoreboard_layout", "scoreboard_readings", "broadcast_index", "automatic_broadcast_index", *screen_readings.STAGE_KEYS}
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
        corrections = self.store.report_corrections([*published, *map_game_ids])
        if not corrections or corrections[-1].map_game_id not in published:
            return
        latest = corrections[-1]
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

    def _readable_source(self, inputs: Mapping[str, Any]) -> str:
        """Where to read a source: the place that was submitted, or the app's own copy of a recording that has left it."""

        source, sha256 = str(inputs["source"]), inputs.get("recording")
        return recording_path(self.store, self.artifacts, source, sha256) if sha256 else source

    def _find_match(self, batch_id: str, index: int) -> ArtifactReference:
        inputs = self._source_inputs(batch_id, index)
        raw_source, team = str(inputs["source"]), str(inputs["target_team"])
        job_key = self._source_job_key(batch_id, index)
        source = self.ingestor.ingest(self._readable_source(inputs), target_team_hint=team, job_key=job_key)
        sha256, result = source.content_sha256, _nothing_found(None)
        reviewed = not raw_source.startswith(("http://", "https://")) and (
            str(Path(raw_source).expanduser().resolve()) in self.reviewed_companions or load_companion(raw_source, sha256))
        known = self.recorded_context.official_record(sha256)
        if reviewed:
            result = _nothing_found("A person has reviewed this recording")
        elif known and not self.recorded_context.is_official(sha256):
            with self.store.process_lock("source", sha256):
                result = self._kept(sha256, self.recorded_context)
        elif self.recorded_context.is_official(sha256) and str(inputs["meta_window_id"]) == unknown_match.SCRIM_WINDOW:
            with self.store.process_lock("source", sha256):
                result = _nothing_found(self._forget_match(sha256) or unknown_match.SCRIM)
        elif not known and str(inputs["meta_window_id"]) == unknown_match.SCRIM_WINDOW:
            result = _nothing_found(unknown_match.SCRIM)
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
                match_search.note(self, sha256, team, str(inputs["meta_window_id"]), _why_missing(result))
                # A recording whose saved matches were refused is not one without a match.
                result["scoreboard_read"] = not result.get("refused")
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

    def find_match_again(self, sha256: str, team: str, window_id: str) -> str:
        """Look once more for the match of a recording from its saved readings. Returns why one is still missing, or nothing."""

        path = self._source_artifact_path(sha256)
        with self.store.session() as session:
            source_id = session.scalar(select(Source.id).where(Source.content_sha256 == sha256))
        with self.store.process_lock("source", sha256):
            scoreboard = self._read_scoreboard(
                source_path=path, source_id=source_id, source_sha256=sha256, job_key=f"recording:{sha256}",
                readable_end_ms=probe_readable_end_ms(path, duration_ms=probe_duration_ms(path)))
            if not scoreboard.seen:
                return " ".join(scoreboard.unknowns)
            try:
                result = self._save_match(path, sha256, scoreboard, team, window_id)
            except OfficialDataUnavailable as error:
                return str(error)
        return _why_missing(result)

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
        window = context.resolve_window(window_id) if window_id not in ("", *NO_MATCH_WINDOWS) else None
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
        except (_MatchInUse, ValueError) as error:
            return _nothing_found(str(error))
        return _nothing_found(None)

    def _look_for(self, path: Path, sha256: str, scoreboard: _Scoreboard, shown: ShownMap, names: tuple[str, ...],
                  checked: Callable[[int, int], None], known: dict[str, Any] | None = None
                  ) -> tuple[ShownMap, Match | NoMatch]:
        """The official match of one map, and what it shows with the names in its killfeed when they were needed."""

        found = find_match(self.official, shown, names, checked, known)
        # Beside other maps, the names can settle which of several fitting matches it is.
        if isinstance(found, NoMatch) and (found.needs_names or known is not None and found.fitting and None in shown.tags):
            failed: list[int] = []
            shown = replace(shown, names=killfeed_texts(
                path, source_sha256=sha256, layout=scoreboard.layout, times=shown.seen_ms, failed=failed))
            found = find_match(self.official, shown, names, checked, known)
            if failed and isinstance(found, NoMatch):
                found = replace(found, reason=(
                    f"Text recognition failed in {len(failed)} picture{'s' if len(failed) > 1 else ''} of the killfeed from "
                    f"{clock_text(min(failed))} to {clock_text(max(failed))}, so player names there were not read. {found.reason}"))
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
        found, elsewhere = settle(maps, found), [False] * len(maps)
        if reviewed:
            found = [left_out(row, "The official match that fits the scores is not the match recorded for this part")
                     if isinstance(row, Match) and not (segment and self._is_recorded_as(row, segment)) else row
                     for row, segment in zip(found, segments)]
        else:
            matched_before = [not isinstance(row, NoMatch) for row in found]
            found = self._of_one_event(found, saved, window, place)
            elsewhere = [before and isinstance(row, NoMatch) for before, row in zip(matched_before, found)]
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
                              "closest": [match.to_dict() for match in row.closest] or list(offered), **kept,
                              **({"other_event": True} if elsewhere[number] else {})})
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

    def _keep_matches(self, sha256: str, context: RecordedContext, saved: Mapping[str, Any] | None = None,
                      without: tuple[str, str] | None = None) -> None:
        """Take every other match of this recording out of all reports, and save the new ones, all of it or nothing.

        without is the team and the report that a recording without a match belongs to now.

        Raises _MatchInUse, and changes nothing, when a person has corrected or reviewed a map of another match."""

        reports: dict[tuple[str, str], str] = {}
        with self.store.session() as session:
            session.execute(text("BEGIN IMMEDIATE"))
            source_id = session.scalar(select(Source.id).where(Source.content_sha256 == sha256))
            window, maps = context.source_window(sha256), context.source_maps(sha256)
            official = context.is_official(sha256)
            games = list(session.scalars(select(MapGame).join(Series).join(Segment).where(Segment.source_id == source_id)))
            if without and not official:
                games = [game for game in games if unknown_match.is_unknown(game.series.external_id)
                         and game.series.target_team.casefold() == without[0].casefold()]
            if official or without and games:
                window_id = window.id if official else without[1]
                report = lambda game: (game.series.target_team.casefold(), str(game.metadata_json.get("meta_window_id", "")))
                # Maps without a match go along, so that their rounds stay in a report until they are read again.
                moving, staying = maps_to_move(context, games, sha256, window_id)
                others = [game for game in games if (game.series.external_id, game.ordinal) not in maps
                          and game not in staying and game not in moving]
                parts = {(row.series_key, row.map_ordinal): row for row in context.source_segments(sha256)}
                # The new analysis would read the rounds of such a map from another part of the recording.
                moved = [game for game in games if game not in moving and (part := parts.get((game.series.external_id, game.ordinal)))
                         and not same_part(part, game.series.segment.start_ms, game.series.segment.end_ms)]
                for game in (*others, *moved):
                    try:
                        _refuse_reviewed(session, game)
                    except RuntimeError:
                        raise _MatchInUse(f"The match was not changed, because a person has corrected or reviewed "
                                          f"{game.official_map} in the match this recording had until now") from None
                reports.update({report(game): game.series.target_team for game in (*others, *moving)})
                kept = {report(game) for game in games if game not in others and game not in moving}
                for (team, event), name in reports.items():
                    move_choice(session, source_id, name, event, window_id, keep=(team, event) in kept)
                carried = give_match(session, self.artifacts, context, moving, sha256, window_id)
                for row in list(session.scalars(select(SourcePublication).where(SourcePublication.source_id == source_id))):
                    scope = row.target_team, row.meta_window_id
                    if scope in reports or official and row.meta_window_id != window_id and scope not in kept:
                        session.delete(row)
                session.flush()
                for row in carried:
                    if (row.target_team, row.meta_window_id) in kept - reports.keys():
                        continue  # That report has its own result of this recording, which the next analysis replaces.
                    session.add(row)
                    reports[row.target_team, row.meta_window_id] = next(
                        game.series.target_team for game in moving if game.series.target_team.casefold() == row.target_team)
                removed = [game.id for game in others]
                if removed or moving:
                    # Saved reports name the removed maps, and their ids can be given to other maps.
                    for run in list(session.scalars(select(StageRun).where(StageRun.stage_key == "dossier"))):
                        inputs = run.input_json or {}
                        scope = str(inputs.get("target_team", "")).casefold(), inputs.get("meta_window_id")
                        if scope in reports and not {*removed, *(game.id for game in moving)}.isdisjoint(self._reported_maps(run)):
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
        self._rebuild_reports(reports)

    def _forget_match(self, sha256: str) -> str | None:
        """Take a recording that a person calls a scrim out of every official report, or say why it has to stay there.

        Its rounds are read again without a match. Maps that never had one go along with what a person said about them."""

        with self.store.session() as session:
            session.execute(text("BEGIN IMMEDIATE"))
            source_id = session.scalar(select(Source.id).where(Source.content_sha256 == sha256))
            saved = list(session.scalars(select(MapGame).join(Series).join(Segment).where(Segment.source_id == source_id)))
            games = [game for game in saved if not unknown_match.is_unknown(game.series.external_id)]
            for game in games:
                if changes_for(session, game.id):
                    return (f"A person corrected rounds of {game.official_map} in the official match of this recording. Take those "
                            "corrections back first, then run it again as a scrim")
                if has_other_corrections(session, game.id):
                    return (f"A person corrected the name of {game.official_map} or of a team in the official match of this "
                            "recording, and that cannot be taken back. So the recording stays in that match")
            for game in games:
                # What is left was taken back, and the map it was about goes.
                for row in session.scalars(select(GroundTruthCorrection).where(GroundTruthCorrection.map_game_id == game.id)
                                           .order_by(GroundTruthCorrection.id.desc())):
                    session.delete(row)
                    session.flush()
                try:
                    _refuse_reviewed(session, game)
                except (RuntimeError, ValueError) as error:
                    session.rollback()
                    return str(error).rstrip(".")
            scopes = {(game.series.target_team.casefold(), game.metadata_json.get("meta_window_id")): game.series.target_team for game in games}
            along = [game for game in saved if game not in games and game.metadata_json.get("meta_window_id") != unknown_match.SCRIM_WINDOW]
            carried = give_match(session, self.artifacts, self.recorded_context, along, sha256, unknown_match.SCRIM_WINDOW)
            for row in list(session.scalars(select(SourcePublication).where(SourcePublication.source_id == source_id))):
                session.delete(row)
            session.flush()
            session.add_all(carried)
            for (_team, event), name in scopes.items():
                move_choice(session, source_id, name, event, unknown_match.SCRIM_WINDOW, keep=False)
            gone = {game.id for game in (*games, *along)}
            for run in list(session.scalars(select(StageRun).where(StageRun.stage_key == "dossier"))):
                if not gone.isdisjoint(self._reported_maps(run)):
                    session.delete(run)
            session.flush()
            self._delete_games(session, [game.id for game in games], sha256)
        # Last, so that the next run does the same again when the app ends before this.
        (self.official.matches / f"{sha256}.json").unlink(missing_ok=True)
        with self._context_lock:
            self.recorded_context = self.recorded_context.reloaded()
        self._rebuild_reports(scopes)
        return None

    def _rebuild_reports(self, reports: Mapping[tuple[str, str], str]) -> None:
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
            return [*listed, *dossier_map_game_ids(payload)]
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
            "manifest_artifact_id"), "stopped": row["analysis"].get("stopped")} for row in sources], target_team=target_team, meta_window_id=meta_window_id)
        if not games:
            return
        ids = sorted(row["id"] for row in games)
        dossier = self._report.build(sources, target_team=target_team, meta_window_id=meta_window_id, map_games=games)
        key = f"report:{uuid.uuid4()}"
        self.runner.run_stage(
            job_key=key, stage_key="dossier", idempotency_key=key,
            input_json={"target_team": target_team, "meta_window_id": meta_window_id, "map_game_ids": ids},
            operation=lambda: self.artifacts.put_bytes(
                json.dumps(dossier, sort_keys=True).encode(), "application/vnd.wayfinder.dossier+json"))
        if corrections := self.store.report_corrections(ids):
            recompute_correction(store=self.store, artifacts=self.artifacts, runner=self.runner, correction=corrections[-1],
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
        if inputs["meta_window_id"] == unknown_match.SCRIM_WINDOW:
            raise ValueError("This batch is a scrim. Start a new batch without that choice, and the app looks for the match")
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

    def choose_team(self, batch_id: str, index: int, names: Sequence[str], team: str) -> dict[str, Any]:
        """Take the scouted team that a person chose between two names on the scoreboard, and start the batch again.

        The newest answer counts, so a wrong one can be changed."""

        batch, inputs = self.batch(batch_id, include_results=False), self._source_inputs(batch_id, index)
        if batch["status"] in {"pending", "processing"}:
            raise ValueError("Wait until this batch has finished, and then choose the team")
        source = next(row for row in batch["sources"] if row["index"] == index)
        if team not in names or not any(set(names) == set(row["names"]) for row in source["team_questions"] or ()):
            raise ValueError("Choose one of the teams that the scoreboard of this recording shows")
        with self.store.session() as session:
            sha256 = session.scalar(select(Source.content_sha256).where(Source.id == source["source_id"]))
            for game in session.scalars(select(MapGame).join(Series).join(Segment).where(Segment.source_id == source["source_id"])):
                if (unknown_match.is_unknown(game.series.external_id) and game.series.target_team.casefold() == batch["target_team"].casefold()
                        and has_other_corrections(session, game.id) and unknown_match.scouted_name(
                            game.metadata_json.get("identity_evidence") or ()) in set(names) - {team}):
                    raise ValueError("A person has corrected the name of this map or of a team, and that belongs to the team chosen "
                                     f"before. To scout the other team, start a new batch with {team} as the team")
        saved = {"target_team": batch["target_team"], "team": team, "names": list(names)}
        self.runner.run_stage(
            job_key=f"recording:{sha256}", stage_key="scouted_team", idempotency_key=f"scouted-team:{uuid.uuid4()}", input_json=saved,
            operation=lambda: self.artifacts.put_bytes(json.dumps(saved, sort_keys=True).encode(), "application/json"))
        return self.submit_batch(sources=[row["source"] for row in batch["sources"]], target_team=str(inputs["target_team"]),
                                 meta_window_id=str(inputs["meta_window_id"]), match_known=True)

    def _chosen_teams(self, source_sha256: str, target_team: str) -> dict[frozenset[str], str]:
        """The newest answers to which team on this recording's scoreboard is the typed one, by the names it was asked for."""

        return {frozenset(row["names"]): row["team"] for run in self.store.stage_runs_for_job(f"recording:{source_sha256}")
                if run.stage_key == "scouted_team" and (row := run.input_json)["target_team"].casefold() == target_team.casefold()}

    def _maps_without_match(self, source_sha256: str, catalog: MetadataCatalog, scoreboard: _Scoreboard, end_ms: int,
                            target_team: str, earlier: Collection[str]) -> unknown_match.UnknownMaps | None:
        """The maps of a recording that no official match is known for. None: its match, or every one of them, is known.

        earlier are the series of the rounds that are saved from this recording."""

        known = catalog.source_binding or catalog.source_segments
        # A reviewed file lists every part of its recording that counts.
        saved = self.recorded_context.several_official(source_sha256) if self.recorded_context.is_official(source_sha256) else None
        if not scoreboard.seen or known and not unknown_match.still_unknown(saved):
            return None
        if saved is None and not all(map(unknown_match.is_unknown, earlier)):
            return None  # An earlier run knew the match, and its rounds stay.
        return unknown_match.unknown_maps(
            scoreboard.readings, catalog, source_sha256=source_sha256, end_ms=end_ms, target_team=target_team,
            answers=self._chosen_teams(source_sha256, target_team), saved=saved)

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
        screen_readings.new_run()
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
                        self._readable_source(self._source_inputs(batch_id, index)),
                        target_team_hint=batch["target_team"],
                        job_key=source_job_key,
                    )
                    expected = self._source_inputs(batch_id, index).get("recording")
                    if expected and result.content_sha256 != expected:
                        raise ContractError("Another file is now where this recording was, so it was not read again. Add the "
                                            "recording again from its new place.")
                    with self.store.process_lock("source", result.content_sha256):
                        # A person can choose another match until this recording is locked.
                        window = self.recorded_context.source_window(result.content_sha256)
                        if (window is not None and window.id != batch["meta_window_id"] and (
                                self.recorded_context.is_official(result.content_sha256)
                                or batch["meta_window_id"] in NO_MATCH_WINDOWS)):
                            if batch["meta_window_id"] == unknown_match.SCRIM_WINDOW and source["official_match"]:
                                raise ContractError(f"{source['official_match']['reason']}.")
                            raise ContractError("This recording is from another event than the one of this report. "
                                                "Analyze it in its own batch.")
                        if names := self._report.other_spellings(batch["target_team"], batch["meta_window_id"], result.source_id):
                            raise ContractError(
                                "A person has already corrected this recording's map. That work is saved under another "
                                f"name of the team: {names}. This version does not open it. The recording was not "
                                "analyzed again, and nothing was changed.")
                        if window is None:
                            self._keep_matches(result.content_sha256, self.recorded_context,
                                               without=(batch["target_team"], batch["meta_window_id"]))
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
                            newer_reader=bool(self._source_inputs(batch_id, index).get("newer_reader")),
                        )
                        self._make_persons_clips_again(analysis, result.source_id, result.content_sha256)
                        self._refuse_lost_evidence(analysis)
                        reference = self.artifacts.replace_damaged(json.dumps({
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
                        int(game_id): stages for game_id, stages in payload["analysis"].get("baselines", {}).items()},
                        payload["analysis"]))
                    outcomes.append({"index": index, "artifact_id": result.artifact.id})
                except Exception as error:  # One bad VOD must not stop a bulk batch.
                    outcomes.append({"index": index, "error": str(error)})

            scoped_sources = [
                {
                    "source_id": source.get("source_id"),
                    "signal_manifest_artifact_id": source.get("analysis", {}).get(
                        "manifest_artifact_id"
                    ),
                    "stopped": source["analysis"].get("stopped"),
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
                            self._report.build(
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
                    if self.store.report_corrections([map_game_id]):
                        continue
                    with self.store.report_lock(batch["target_team"], batch["meta_window_id"]):
                        self.runner.run_stage(
                            job_key=f"map-game:{map_game_id}",
                            stage_key="dossier",
                            idempotency_key=(
                                f"map-game:{map_game_id}:dossier:"
                                f"{dossier_result.artifact.sha256}:baseline:0"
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
            baselines = {game_id: stages for _, _, source_baselines, _ in publications
                         for game_id, stages in source_baselines.items()}
            if map_game_ids:
                latest = {row.map_game_id: row for row in self.store.report_corrections(map_game_ids)}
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
            for source_id, artifact_id, source_baselines, analysis in publications:
                try:
                    self.store.set_source_publication(
                        source_id, batch["target_team"], batch["meta_window_id"], "complete", artifact_id,
                        str(self.artifacts.root),
                        validate=lambda session, source=source_id, value=source_baselines, new=analysis: self._refuse_publication(
                            session, source, batch["target_team"], batch["meta_window_id"], value, new))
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
        status = _batch_status(batch_run.status, [row["status"] for row in sources], bool(searches),
                               any(row["stopped"] for row in sources))
        team, window = self._batch_scope(batch_run.input_json, [row["official_match"] for row in sources],
                                         [run.status for run in searches.values()])
        error = batch_run.error
        with self.store.session() as session:
            hidden = recordings_left_out(session, team, window)
            # What a report has is asked for once the batch has ended. Until then, every look at it could be another one.
            for run, row in zip(source_runs, sources) if status not in {"pending", "processing"} else ():
                if row["status"] == "failed" and (shown := self._shown_of(session, run.input_json, team, window)):
                    row["source_id"] = row["source_id"] or shown.source_id
                    row["report_has"] = list(dict.fromkeys(
                        place.official_map for game_id, place in shown.result.maps.items()
                        if not self._why_not_shown(session, shown.source_id, {game_id}, shown.result, team, window))) if shown.result else []
                    row["results_missing"] = shown.gone
                row["error"] = self._error_now(session, row["error"], run.input_json, team, window)
                if row["absent"]:
                    row["absent"] = self._absent_now(session, row["absent"], row["source_id"], team, window)
                if row["stopped"]:
                    if error and (own := f"{row['stopped']['text']} {unfinished.KEPT}") in error:
                        error = error.replace(own, self._error_now(session, own, run.input_json, team, window))
                    row["stopped"] = self._stopped_now(session, row["stopped"], row["source_id"], run.output_artifact_id, team, window)
        for row in sources:
            row["left_out"] = row["source_id"] in hidden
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
            "error": error,
        }

    def _stopped_now(self, session: Any, stopped: Mapping[str, Any], source_id: int, artifact_id: int, target_team: str,
                     meta_window_id: str) -> Mapping[str, Any]:
        """What a finished analysis lacks. Another run of the recording can have read that for the same report."""

        shown = self._in_report(session, source_id, target_team, meta_window_id)
        if not shown or not shown.result:
            return stopped
        # Another run can also have published more before this one ended.
        said = unfinished.now(stopped, shown.result, self._kills_to_read(session, shown.result), later=shown.artifact_id > artifact_id)
        why = self._why_not_shown(session, source_id, {row["map_game_id"] for row in stopped["missing"]}, shown.result, target_team, meta_window_id)
        return unfinished.without_the_report(said, why) if why else said

    def _why_not_shown(self, session: Any, source_id: int, game_ids: Collection[int], result: unfinished.Published, target_team: str,
                       meta_window_id: str) -> str | None:
        """Why the report does not have these maps of a published result, or None when it has them."""

        if source_id in recordings_left_out(session, self.recorded_context.report_team(target_team), meta_window_id):
            return unfinished.LEFT_OUT
        report = self._shown_now(target_team, meta_window_id)
        held = [row.official_map for game_id, row in result.maps.items() if game_id in game_ids
                and report is not None and game_id not in report.map_game_ids]
        return unfinished.HELD_BACK.format(maps=" and ".join(dict.fromkeys(held))) if held else None

    def _absent_now(self, session: Any, texts: Sequence[str], source_id: int, target_team: str, meta_window_id: str) -> list[str]:
        """What a finished analysis says about other maps of its recording, in the words of the report's own result."""

        shown = self._in_report(session, source_id, target_team, meta_window_id)
        return unfinished.still_missing(texts, shown.result) if shown and shown.result else list(texts)

    def _error_now(self, session: Any, error: Any, inputs: Mapping[str, Any], target_team: str, meta_window_id: str) -> Any:
        """The error of a recording's run. One that kept an earlier result says what the report has now."""

        if not isinstance(error, str) or not error.endswith(unfinished.KEPT):
            return error
        shown = self._shown_of(session, inputs, target_team, meta_window_id)
        if shown is None or shown.result is None:
            return unfinished.kept(error, None, lost="" if shown is None else unfinished.GONE if shown.gone else unfinished.UNREADABLE)
        why = self._why_not_shown(session, shown.source_id, shown.result.maps, shown.result, target_team, meta_window_id)
        return unfinished.kept(error, shown.result, self._kills_to_read(session, shown.result), lost=f"{unfinished.KEPT} {why}" if why else "")

    @staticmethod
    def _kills_to_read(session: Any, result: unfinished.Published) -> set[int]:
        """The maps whose match was found after they were read. It can be found at any time, and the next run reads their kills."""

        return set(session.scalars(select(MapGame.id).where(
            MapGame.id.in_(result.maps), MapGame.metadata_json[unknown_match.NOT_READ_YET].as_boolean()))) if result.maps else set()

    def _shown_of(self, session: Any, inputs: Mapping[str, Any], target_team: str, meta_window_id: str) -> "_Shown | None":
        """What the report has from the recording that a run was given, also when that run failed."""

        path = str(inputs.get("source", ""))
        path = path if path.startswith(("http://", "https://")) else str(Path(path).expanduser().resolve())
        # The other places of a recording are saved as JSON.
        rows = session.execute(select(Source.id, Source.locator, Source.metadata_json).where(
            (Source.locator == path) | (func.instr(cast(Source.metadata_json, Text), json.dumps(path)) > 0))).all()
        sources = [row.id for row in rows
                   if path in {row.locator, *(place["locator"] for place in row.metadata_json.get("locators", ()))}]
        # Another file can have taken the place of an earlier one. Then nothing says which of them this run was about.
        return self._in_report(session, sources[0], target_team, meta_window_id) if len(sources) == 1 else None

    def _in_report(self, session: Any, source_id: int, target_team: str, meta_window_id: str) -> "_Shown | None":
        """The published result of a recording. A result never changes, so it is read again only when its file did."""

        row = session.execute(select(SourcePublication.id, SourcePublication.result_artifact_id).where(
            SourcePublication.source_id == source_id, SourcePublication.target_team == target_team.casefold(),
            SourcePublication.meta_window_id == meta_window_id, SourcePublication.status == "complete")).first()
        if row is None or row.result_artifact_id is None:
            return None
        known = self._in_reports.get(row.result_artifact_id)
        if known is not None and known.state == _file_state(known.path):
            return self._as_named(known, target_team, meta_window_id)
        publication = session.get(SourcePublication, row.id)
        path = result_file(session, publication)
        if path is None:
            return None
        # Taken before the read, so a write during it makes the next call read again.
        state = _file_state(path)
        analysis = _published_analysis(session, publication)
        result = analysis and unfinished.published(
            analysis, [(notice.game_id, notice.text) for notice in saved_notices(analysis)],
            older=any(older_reader(session, analysis, int(game_id)) is not None for game_id in analysis.get("baselines") or ()))
        shown = _Shown(source_id, row.result_artifact_id, path, state, result or None)
        if result:  # A read that failed can work the next time.
            self._in_reports[row.result_artifact_id] = shown
        return self._as_named(shown, target_team, meta_window_id)

    def _as_named(self, shown: _Shown, target_team: str, meta_window_id: str) -> _Shown:
        """The same result under the names that its maps have in the report."""

        report = self._shown_now(target_team, meta_window_id) if shown.result else None
        names = report.names if report else {}
        if shown.result is None or names.keys().isdisjoint(shown.result.maps):
            return shown
        return shown._replace(result=shown.result._replace(maps={
            game_id: row._replace(official_map=names.get(game_id, row.official_map)) for game_id, row in shown.result.maps.items()}))

    def _batch_scope(self, inputs: Mapping[str, Any], matches: Sequence[Mapping[str, Any] | None],
                     searches: Sequence[str]) -> tuple[str, str]:
        """The team and Meta Window of a batch. Without a chosen window, the first official match with one gives it.

        When every search has ended without one, what was read belongs to the recordings without an official match."""

        team, window = str(inputs.get("target_team", "")), str(inputs.get("meta_window_id", ""))
        if window:
            return team, window
        window = next((match["meta_window_id"] for match in matches if match and match["meta_window_id"]), "")
        if not window and len(searches) == len(matches) and {*searches} <= {"completed", "failed"} and any(
                match and match.get("scoreboard_read") for match in matches):
            window = unknown_match.NOT_KNOWN_WINDOW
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
                    select(StageRun.job_key, StageRun.stage_key, StageRun.status, StageRun.output_artifact_id, StageRun.error,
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
                matches = [*map(self._official_match, searches), *[None] * (len(recordings) - len(searches))]
                team, window = self._batch_scope(inputs, matches, [part.status for part in searches])
                results = {part.stage_key: (part.output_artifact_id, result) for part in recordings
                           if part.status == "completed" and part.output_artifact_id
                           and (result := self._result_summary(part.output_artifact_id))}
                no_rounds = [result.no_rounds for _id, result in results.values() if result.no_rounds]
                with self.store.session() as session:
                    stopped = [self._stopped_now(session, result.stopped, result.source_id, artifact_id, team, window)["text"]
                               for artifact_id, result in results.values() if result.stopped]
                    absent = [text for _id, result in results.values() if result.absent
                              for text in self._absent_now(session, result.absent, result.source_id, team, window)]
                    hidden = recordings_left_out(session, self.recorded_context.report_team(team), window)
                    not_counted = [unfinished.LEFT_OUT for _id, result in results.values() if result.source_id in hidden and not (
                        result.stopped)]
                    # A run that kept an earlier result failed, but the report has that one. Any other error is on the page of the batch.
                    kept = [self._error_now(session, part.error, _saved_inputs(part.inputs), team, window)
                            for part in recordings if part.status == "failed" and str(part.error).endswith(unfinished.KEPT)]
                listed = {
                    **item, "readable": True, "status": _batch_status(row.status, states, bool(searches), bool(stopped)),
                    "target_team": team, "target_team_name": team_name(team),
                    "meta_window_id": window, "meta_window_name": window_name(window),
                    "recordings": {"total": len(states), "done": states.count("completed"), "failed": states.count("failed"),
                                   **({"partly_read": len(stopped)} if stopped else {}),
                                   **({"no_rounds": len(no_rounds)} if no_rounds else {})},
                    **({"notes": notes} if (notes := list(dict.fromkeys([*kept, *stopped, *no_rounds, *absent, *not_counted]))) else {}),
                    "has_dossier": self._links_to_dossier({result.source_id for _id, result in results.values()} - {None}, team_name(team) or team, window),
                }
                json.dumps(listed, ensure_ascii=False).encode()  # Half a character in a name cannot be sent.
                items.append(listed)
            except (AttributeError, KeyError, TypeError, ValueError):
                items.append({**item, "readable": False})
        return {"items": items, "total": total}

    def _result_summary(self, artifact_id: int) -> "_ResultSummary | None":
        """What the list of batches needs of a saved result. A result never changes, so it is opened once."""

        path, kept = self._result_summaries.get(artifact_id, (None, None))
        if path is None:
            artifact = self.store.artifact(artifact_id)
            path = artifact and self._artifact_path(artifact)
        if path is not None and not path.exists():  # It can come back.
            return _ResultSummary(None, None, unfinished.results_missing(["this recording"]))
        if kept is None:
            result = self._artifact_json(artifact_id)
            source_id = result.get("source_id") if isinstance(result, dict) else None
            if type(source_id) is not int:
                return None
            analysis = result["analysis"] if isinstance(result.get("analysis"), dict) else None
            kept = _ResultSummary(
                source_id, (analysis or {}).get("stopped"),
                None if analysis is None else unfinished.why_no_rounds(analysis),
                tuple(text for texts in unfinished.not_in_report(analysis or {}) for text in texts))
            self._result_summaries[artifact_id] = path, kept
        return kept

    def _shown_in(self, target_team: str, meta_window_id: str) -> _InReport:
        """What the report shows that dossier() opens. Only that report decides.

        The answer is kept until a publication, a correction, a choice to leave a recording out, a report or a step of any map's analysis is saved or
        withdrawn. A file changed on disk alone does not renew it."""

        with self.store.session() as session:
            version = (
                session.execute(select(func.count(), func.max(StageRun.id), func.max(StageRun.updated_at_ms),
                                       func.sum(cast(StageRun.stale, Integer)),
                                       func.sum(cast(StageRun.status == "completed", Integer)))
                                .where(StageRun.map_game_id.is_not(None) | (StageRun.stage_key == "dossier"))).one(),
                session.execute(select(SourcePublication.id, SourcePublication.status, SourcePublication.result_artifact_id)
                                .order_by(SourcePublication.id)).all(),
                session.scalar(select(func.max(GroundTruthCorrection.id))),
                every_choice(session))
        kept = self._shown
        if kept[0] != version:
            kept = self._shown = version, {}
        scope = target_team, meta_window_id
        if scope not in kept[1] or kept[1][scope].until < time.monotonic():
            opened = self._report.open(target_team=target_team, meta_window_id=meta_window_id)
            with self.store.session() as session:
                said = {*opened.map_game_ids, *opened.lost, *(opened.found.published if opened.not_made else ())}
                linked = set(session.scalars(select(Segment.source_id).join(Series, Series.segment_id == Segment.id).join(
                    MapGame, MapGame.series_id == Series.id).where(MapGame.id.in_(said))))
                # The report still lists what a person left out, and there they can take it back.
                linked.update(recordings_left_out(session, self.recorded_context.report_team(target_team), meta_window_id))
            kept[1][scope] = _InReport(frozenset(linked), frozenset(opened.map_game_ids), {
                game_id: said["official_map"] for game_id, said in opened.people.maps.items() if "official_map" in said},
                # A report that could not be made can work the next time.
                time.monotonic() + 10 if opened.not_made else math.inf)
        return kept[1][scope]

    def _shown_now(self, target_team: str, meta_window_id: str) -> _InReport | None:
        """The same, or None when the report does not open. Then nothing is known about it."""

        try:
            return self._shown_in(target_team, meta_window_id)
        except Exception as error:  # A batch opens without its report too.
            logger.warning("the dossier of %s does not open: %s", target_team, error)
            return None

    def _links_to_dossier(self, own: set[int], target_team: str, meta_window_id: str) -> bool:
        if not own or not meta_window_id:
            return False
        report = self._shown_now(target_team, meta_window_id)
        return report is not None and not own.isdisjoint(report.linked)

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
            # A map whose match is of another event is not in this report. One without a match is, in a group of its own.
            elsewhere = [bool(part.get("choice") or part.get("other_event")) for part in maps]
            return {**found, "match": None, "closest": [], "in_report": not any(elsewhere), "maps": [
                {**{name: part[name] for name in fields}, "in_report": not other}
                for part, other in sorted(zip(maps, elsewhere), key=lambda row: row[0]["start_ms"])]}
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
        text = lambda part: ("The app did not compare the map {} with the official record: {}." if part.get("in_report", True)
                             else "The map {} is not in this report: {}.")
        return notes | {text(part).format(_part_text(part), part["reason"].rstrip(".")): _part_text(part)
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

    @property
    def _report(self) -> Report:
        return Report(self.store, self.artifacts, self.recorded_context, self.intact_evidence, self._artifact_json)

    def dossier(self, *, target_team: str, meta_window_id: str) -> dict[str, Any]:
        self._finish_corrections(target_team, meta_window_id)
        opened = self._report.open(target_team=target_team, meta_window_id=meta_window_id)
        try:
            listed = self._recordings(opened, target_team, meta_window_id)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            # The report itself is right, so it opens and says that the list is missing.
            logger.warning("the recordings of %s cannot be listed: %s", target_team, error)
            listed = None
        return {**opened.payload, "recordings": listed, "meta_window_name": self.recorded_context.window_name(meta_window_id)}

    def _finish_corrections(self, target_team: str, meta_window_id: str) -> None:
        """Do what is left of a correction that was saved when the app stopped, so that its map is shown again."""

        team = self.recorded_context.report_team(target_team)
        with self.store.session() as session:
            ids = [game.id for game in report_scope_games(session, team, meta_window_id)]
        latest = {row.map_game_id: row for row in self.store.report_corrections(ids)}
        for map_game_id, correction in latest.items():
            try:
                waits, = ReviewService(self.store, self.artifacts).readiness_many([map_game_id])
                if waits.stale_stage_keys and not waits.blocking_review_item_keys:
                    recompute_correction(store=self.store, artifacts=self.artifacts, runner=self.runner, correction=correction,
                                         veto_trends=self.recorded_context.team_map_profiles(meta_window_id))
            except Exception as error:
                # The report opens without that map, and says why.
                logger.warning("the work after a correction of Map Game %s was not finished: %s", map_game_id, error)

    def _recordings(self, opened: Opened, target_team: str, meta_window_id: str) -> list[dict[str, Any]]:
        team = self.recorded_context.report_team(target_team)

        def is_for(inputs: Mapping[str, Any], job_key: str) -> bool:
            if self.recorded_context.report_team(str(inputs.get("target_team", ""))).casefold() != team.casefold():
                return False
            if inputs.get("meta_window_id"):
                return inputs["meta_window_id"] == meta_window_id
            # The match gave this batch its event.
            searches = [run for run in self.store.stage_runs_for_job(job_key) if run.stage_key.startswith("official_match:")]
            return self._batch_scope(inputs, [self._official_match(run) for run in searches],
                                     [run.status for run in searches])[1] == meta_window_id

        with self.store.session() as session:
            runs = saved_runs(session, is_for=is_for, source_of=lambda artifact_id: getattr(
                self._result_summary(artifact_id), "source_id", None))
            return recordings(session, self.recorded_context, target_team=team, meta_window_id=meta_window_id,
                              opened=opened, runs=runs)

    def leave_out(self, *, target_team: str, meta_window_id: str, source_id: int, left_out: bool) -> dict[str, Any]:
        """Leave one recording out of a report, or take it back. Nothing of it is deleted."""

        leave_out(self.store, source_id, self.recorded_context.report_team(target_team), meta_window_id, left=left_out)
        return {"source_id": source_id, "left_out": left_out}

    def evidence_artifact(self, sha256: str) -> tuple[Path, str]:
        found = self._evidence({sha256}).get(sha256)
        if found is None or not self._is_whole(sha256, found):
            raise ValueError("Evidence artifact not found")
        return found.path, found.media_type

    def intact_evidence(self, sha256s: Collection[str]) -> set[str]:
        """Those of these clips whose file still is what was saved. They are looked up together, because a report has thousands."""

        found = self._evidence(sha256s)
        # Checking a clip reads the whole file, which is mostly waiting for the disk.
        with ThreadPoolExecutor(_HASH_WORKERS) as pool:
            return {sha256 for sha256, whole in zip(found, pool.map(self._is_whole, found, found.values())) if whole}

    def _evidence(self, sha256s: Collection[str]) -> dict[str, "_EvidenceFile"]:
        """What is saved about these clips. A recording is never one."""

        wanted = sorted({sha256 for sha256 in sha256s if is_sha256(sha256)})
        rows = []
        with self.store.session() as session:
            for start in range(0, len(wanted), 500):
                part = wanted[start:start + 500]
                sources = set(session.scalars(select(Source.content_sha256).where(Source.content_sha256.in_(part))))
                rows += [row for row in session.scalars(select(Artifact).where(
                    Artifact.sha256.in_(part), Artifact.media_type.in_(_EVIDENCE_MEDIA_TYPES))) if row.sha256 not in sources]
        return {row.sha256: _EvidenceFile(self._artifact_path(row), row.size_bytes, row.media_type) for row in rows}

    def _is_whole(self, sha256: str, file: "_EvidenceFile") -> bool:
        try:
            return (file.path.is_file() and file.path.stat().st_size == file.size_bytes
                    and self._evidence_files.setdefault(sha256, VerifiedFile(file.path)).sha256() == sha256)
        except OSError:
            return False

    def apply_correction(self, **payload: Any) -> dict[str, Any]:
        review = ReviewService(self.store, self.artifacts)
        correction = review.apply_correction(**payload)
        history = self.store.report_corrections([correction.map_game_id])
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

    def correct_reading(
        self, *, map_game_id: int, key: str, change: Mapping[str, Any] | None, author: str, reason: str,
        saw: str | None = None, from_page: bool = False,
    ) -> dict[str, Any]:
        """Change one round or kill that the app read itself, or take that back with None. No saved report is rebuilt."""

        def cut_clip(game: MapGame, timestamp_ms: int, start_ms: int, end_ms: int) -> str:
            source = game.series.segment.source
            try:
                return self._materialize_round_evidence(
                    source_id=source.id, source_sha256=source.content_sha256,
                    source=VerifiedFile(self._source_artifact_path(source.content_sha256)),
                    timestamp_ms=timestamp_ms, start_ms=start_ms, end_ms=end_ms)
            except (OSError, ValueError) as error:
                logger.warning("no clip at %s ms of source %s: %s", timestamp_ms, source.id, error)
                raise ValueError("No clip of this kill could be made from the recording, so it was not saved. "
                                 "Check that the recording still plays.") from error

        def round_shown(game: MapGame) -> Mapping[str, Any]:
            # Only read: this is asked while the answer is being saved, and opening the page can save something itself.
            part = self._report.dossier(
                target_team=game.series.target_team, meta_window_id=str(game.metadata_json.get("meta_window_id", "")))
            return next((row for row in part["machine_read_rounds"]["rounds"]
                         if (row["map_game_id"], row["key"]) == (str(game.id), key)), {})

        return {"id": round_corrections.correct_reading(
            self.store, map_game_id=map_game_id, key=key, change=change, author=author, reason=reason, saw=saw,
            from_page=from_page, cut_clip=cut_clip, round_shown=round_shown,
            teams_of=lambda session, game: team_keys(session, self.recorded_context, game))}

    def read_again(self, map_game_id: int) -> dict[str, Any]:
        """Start a batch that reads this map's recording with the newest reader. Its corrected rounds are read too."""

        with self.store.session() as session:
            game = session.get(MapGame, map_game_id)
            if game is None:
                raise ValueError("This map is no longer saved. Reload the page.")
            if has_other_corrections(session, map_game_id):
                raise ValueError("A person corrected the map or a team here, and that correction belongs to the older readings. "
                                 "This map cannot be read again.")
            source, team = game.series.segment.source.locator, game.series.target_team
            recording = game.series.segment.source.content_sha256
            window = str(game.metadata_json.get("meta_window_id", ""))
        self._readable_source({"source": source, "recording": recording})
        return self.submit_batch(sources=[source], target_team=team, meta_window_id=window, newer_reader=True, recording=recording)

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

        readings = {"facts": fact_payload, "coverage": list(result.coverage)}
        save_readings = lambda: self.artifacts.put_bytes(
            json.dumps(readings, sort_keys=True, separators=(",", ":")).encode(), "application/vnd.wayfinder.vision-detections+json")

        def persist_detections() -> ArtifactReference:
            refuse_a_correction_saved_meanwhile()
            self._persist_vision_detections(map_game_id, result, stage_input)
            return save_readings()

        job_key = f"map-game:{map_game_id}"
        detection_key = f"vision-detections:{source_sha256}:{map_game_id}:{stage_input.sha256}"
        # A correction of a reading is laid over whatever is read, so it does not hold on to these readings.
        corrections = self.store.report_corrections([map_game_id])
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
        if any(self._file_is_gone(run.output_artifact_id) for run in candidates):
            save_readings()  # The same readings are the same file.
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
            raise RuntimeError(unfinished.CORRECTED_GONE if any(self._file_is_gone(run.output_artifact_id) for run in candidates)
                               else _CORRECTED_ANALYSIS_KEPT)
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
        newer_reader: bool = False,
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
            keep = _maps_to_keep(session, existing_games, published, newer_reader=newer_reader)
            earlier_series = {game.series.external_id for game in existing_games if game.rounds}
        if existing_games:
            if file_sha256(source_path) != source_sha256:
                raise ContractError("reviewed companion revision requires correction-aware reconciliation: source bytes changed")
            artifact_ids = {game.metadata_json.get("signal_manifest_artifact_id") for game in existing_games}
            if len(artifact_ids) != 1:
                raise ContractError("reviewed companion revision requires correction-aware reconciliation: conflicting baseline identities")
            artifact_id = next(iter(artifact_ids))
            if type(artifact_id) is int and self._file_is_gone(artifact_id):
                # The file is found by its hash, so only the same facts can take its place.
                self.artifacts.put_bytes(json.dumps(revision or unavailable_manifest(
                    source_sha256=source_sha256, reason=NO_COMPANION), sort_keys=True).encode())
                if self._file_is_gone(artifact_id):
                    raise ContractError(unfinished.FACTS_GONE)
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
            if not scoreboard.seen and self._report.has_machine_read_rounds([game.id for game in existing_games]):
                raise RuntimeError(" ".join((*scoreboard.unknowns, "The rounds from the earlier run were kept.")))
        nameless = None
        if reviewed_override is None:
            nameless = self._maps_without_match(source_sha256, catalog, scoreboard, duration_ms, target_team, earlier_series)
        if nameless is not None:
            catalog, scoreboard = nameless.added_to(catalog), replace(scoreboard, readings=nameless.readings)
        # The scoreboard names no map, so it can only index a recording whose match, or whose two teams, are already known.
        indexed_by_scoreboard = scoreboard.seen and bool(catalog.source_binding or catalog.source_segments or nameless)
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
                own = nameless and nameless.named(candidate.series_key)
                names = catalog.among(candidate.team_keys) if catalog.source_segments else catalog
                timeline = read_timeline(
                    scoreboard.readings,
                    start_ms=candidate.start_ms,
                    end_ms=candidate.end_ms,
                    side_colors=dict(scoreboard.layout.side_colors),
                    resolve_team=own.resolve if own else names.resolve_team,
                    match_teams=candidate.team_keys,
                    target=catalog.resolve_team(target_team),
                    team_name=own.name_of if own else self.recorded_context.team_name,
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
            if current and game_id not in keep:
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
            unsaved = nameless.left_out if nameless and not nameless.maps else _unmatched_scoreboard(
                index_result.index.map_games, scoreboard.readings, target_team, catalog.resolve_team(target_team))
            elsewhere = {**unsaved, **(nameless.left_out if nameless else {}), **unchecked}
            vision_unknowns.extend(elsewhere)
            notices.update({text: {"place": place} for text, place in elsewhere.items() if place})
        official_record: list[dict[str, Any]] = []
        baselines: dict[int, dict[str, int]] = {}
        named = Counter(candidate.official_map for candidate in index_result.index.selected_map_games)
        kill_backends: list[str] = []
        read: list[unfinished.MapPart] = []
        missing: list[unfinished.MapPart] = []
        stop: Exception | None = None
        first: Exception | None = None
        several = len(index_result.index.selected_map_games) > 1
        for candidate in index_result.index.selected_map_games:
            _, state, game_id = candidate_states[candidate.deep_queue_key]
            said: list[Notice] = []
            part = unfinished.MapPart(game_id, candidate.official_map or "Unknown", map_place(
                [row.to_dict() for row in state.machine_read_rounds]
                or [{"start_ms": candidate.start_ms, "end_ms": candidate.end_ms}]))
            if game_id in keep:
                kept = _kept_map(published, game_id, {key[2]: value for key, value in contexts.items()
                                                      if value.map_game_id == str(game_id)})
                baselines[game_id] = kept.baselines
                vision_observations.extend(kept.observations)
                machine_read_rounds.extend(kept.rounds)
                official_record.extend(kept.official_record)
                later = any(game.id == game_id and came_later(game) for game in existing_games)
                notice = Notice(NoticeKind.MAP, candidate.official_map or "Unknown",
                                KEPT_WITHOUT_MATCH if later else _KEPT_FOR_CORRECTION)
                place = map_place(kept.rounds or [{"start_ms": candidate.start_ms, "end_ms": candidate.end_ms}])
                if named[candidate.official_map] > 1:
                    notice = notice.at(place)
                notices.update({**kept.notices, notice: notice.saved(game_id, place)})
                vision_unknowns.extend([*kept.notices, notice])
                read.append(part)
                continue
            reading_key = lambda: self._map_reading_key(
                game_id, candidate, state, source_sha256=source_sha256, target_team=target_team,
                meta_window_id=meta_window_id, layout_path=scoreboard.layout_path)
            # Another run can have read this map before it stopped at a later one.
            saved = self._saved_map_reading(game_id, reading_key()) if (
                state.machine_read_rounds and game_id not in replacements) else None
            if saved is not None:
                rows, gaps, unread, baselines[game_id], backends = saved
            elif stop is not None:
                # What stopped an earlier map would stop this one too.
                missing.append(part._replace(reason=unfinished.reason_of(stop)))
                continue
            else:
                backends = []
                try:
                    candidate_observations, stages, unread = self._extract_candidate_vision(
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
                        backends=backends,
                    )
                    if state.machine_read_rounds:
                        rows, gaps = self._machine_read_result(candidate, state, machine_contexts, candidate_observations)
                        gaps.extend(self._add_end_clips(rows, state, source_id, source))
                        if any(_VIDEO_UNREADABLE in row for row in unread):
                            missing.append(part._replace(rounds_shown=True))
                        else:
                            if several and unfinished.text_recognition_failed(unread):
                                # It can have stopped for good within this map, and then the rest of the map was not read.
                                self._prove_text_recognition()
                            self._save_map_reading(game_id, reading_key(), (rows, gaps, unread, stages, backends))
                    baselines[game_id] = stages
                except Exception as error:
                    if (reviewed_override is not None or not scoreboard.seen
                            or unfinished.stops_every_map(error) and not (read or published)
                            or self._keeps_its_error(error, game_id, source_path, source_sha256)):
                        raise
                    logger.warning("the reading of source %s stopped at map %s: %s", source_id, game_id, error)
                    missing.append(part._replace(reason=unfinished.reason_of(error)))
                    first = first or error
                    # Without text recognition or disk space, no other map can be read either. Anything else can be about this one.
                    stop = error if unfinished.stops_every_map(error) else None
                    continue
            if state.machine_read_rounds and not (missing and missing[-1].game_id == game_id):
                read.append(part)
            kill_backends.extend(backends)
            if state.machine_read_rounds:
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
            notices.update({notice: notice.saved(game_id, place) for notice in said})
            vision_unknowns.extend(said)
        stopped = unfinished.stopped(read, missing) if missing else None
        not_read = unfinished.left_out([{"stopped": stopped}])
        if stopped:
            if unfinished.has_less({"baselines": baselines, "machine_read_rounds": machine_read_rounds, "stopped": stopped}, published):
                raise RuntimeError(f"{stopped['text']} {unfinished.KEPT}")
            if not read:
                if not_read:
                    raise first
                # Every map says itself that its kills are missing.
                stopped = None
            else:
                notices[stopped["text"]] = {"place": stopped["missing"][0]["place"]}
                vision_unknowns.append(stopped["text"])
                official_maps = [row for row in official_maps if row in {
                    shown.official_map for shown in (*read, *missing) if shown.game_id not in not_read}]
        self._remove_games(leftovers, source_sha256)
        game_state_artifact_ids = []
        for candidate in index_result.index.selected_map_games:
            _, state, game_id = candidate_states[candidate.deep_queue_key]
            if game_id in not_read:
                continue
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
            owned_rounds = [row.to_dict() for row in tactical_rounds if int(row.context.map_game_id) == game_id]
            if self.store.report_corrections([game_id]):
                existing_baselines = self.store.stage_runs_for_job(f"map-game:{game_id}")
                encoded = json.dumps(owned_rounds, sort_keys=True).encode()
                if not any(row.stage_key in {"tactical_claims", "tactical_baseline"} and row.status == "completed"
                           and not (row.input_json or {}).get("correction_id") for row in existing_baselines):
                    self.runner.run_stage(job_key=f"map-game:{game_id}", stage_key="tactical_baseline",
                        idempotency_key=f"map-game:{game_id}:tactical-baseline:{hashlib.sha256(encoded).hexdigest()}",
                        map_game_id=game_id, operation=lambda value=encoded: self.artifacts.put_bytes(value, "application/json"))
                with self.store.session() as session:
                    game = session.get(MapGame, game_id)
                    corrected = tactical_baseline(session, game)
                    baselines[game_id]["tactical"] = corrected.id
                    same = [run.id for run in tactical_baseline_runs(session, game) if run.output_artifact_id == corrected.output_artifact_id]
                if self._file_is_gone(corrected.output_artifact_id):
                    # The same rounds, but a clip in them can have another name now.
                    made = self.store.register_artifact(self.artifacts.put_bytes(encoded, "application/json"))
                    for run_id in same:
                        self.store.replace_lost_output(run_id, corrected.output_artifact_id, made.id)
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
                        f"map-game:{game_id}:{stage_key}:{hashlib.sha256(encoded).hexdigest()}:baseline:0"
                    ),
                    map_game_id=game_id,
                    operation=lambda value=encoded: self.artifacts.put_bytes(value, "application/json"),
                )
                if stage_key == "tactical_claims":
                    baselines[game_id]["tactical"] = stage.run.id
        # Last, so that nothing it does can cost a round, a kill or a clip.
        seen = self.screen.read(
            self.runner, self.artifacts, source_path, source_id=source_id, source_sha256=source_sha256, job_key=job_key,
            scoreboard=scoreboard) if self.screen is not None and reviewed_override is None else None
        return {
            "review_status": manifest["review_status"],
            "reader_version": reader_version.READER_VERSION,
            **({"screen_readings": seen} if seen else {}),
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
            **({"stopped": stopped} if stopped else {}),
            **({"team_questions": list(nameless.questions)} if nameless and nameless.questions else {}),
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
            failed = sorted({row.timestamp_ms for row in readings if TEXT_FAILED in row.conflicts}.union(
                summary.get("scores_failed_ms", ())))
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
                           len({row.timestamp_ms for row in readings if TEXT_FAILED in row.conflicts}.union(
                               saved["summary"].get("scores_failed_ms", ()))))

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

    def _prove_text_recognition(self) -> None:
        prove = getattr(self.vision_adapters.get("killfeed_reader"), "prove_text_recognition", None)
        if prove is not None:
            prove()

    def _keeps_its_error(self, error: Exception, game_id: int, source_path: Path, source_sha256: str) -> bool:
        """Whether a map was refused, not interrupted: the recording changed or is gone, or a person's work is on the map."""

        if isinstance(error, TextRecognitionUnavailable):
            return False
        try:
            if file_sha256(source_path) != source_sha256:
                return True
        except OSError:
            return True
        with self.store.session() as session:
            return session.scalar(select(GroundTruthCorrection.id).where(
                GroundTruthCorrection.map_game_id == game_id).limit(1)) is not None

    def _map_reading_key(
        self, game_id: int, candidate: Any, state: MapGameState, *, source_sha256: str, target_team: str,
        meta_window_id: str, layout_path: Path | None,
    ) -> str:
        """Names everything that the reading of one map depends on."""

        context = self.recorded_context
        with self.store.session() as session:
            revision = _rounds_revision(session.get(MapGame, game_id))
        binding = context.source_binding(source_sha256, candidate.series_key, candidate.ordinal)
        return _digest(json.dumps([
            game_id, revision, candidate.to_dict(), state.to_dict(), target_team, meta_window_id,
            provenance(source_sha256, self.vision_adapters,
                       layout_path or _layout_path(Path(__file__).resolve().parents[1], source_sha256)),
            context.map_game_context(candidate.series_key, candidate.ordinal), getattr(binding, "hud_player_order", None),
        ], sort_keys=True, default=str))

    def _save_map_reading(self, game_id: int, key: str, reading: tuple[Any, ...]) -> None:
        """Keep one map that was read to its end, until a result with every map of its recording is published."""

        rows, gaps, unread, stages, backends = reading
        notices = lambda said: [[row.kind.value, *row.__getnewargs__()[1:]] for row in said]
        self.runner.run_stage(
            job_key=f"map-game:{game_id}", stage_key="map_reading", idempotency_key=f"map-reading:{key}",
            map_game_id=game_id, recover_abandoned=True,
            operation=lambda: self.artifacts.put_bytes(json.dumps(
                [rows, notices(gaps), notices(unread), stages, backends], sort_keys=True).encode(), "application/json"))

    def _saved_map_reading(self, game_id: int, key: str) -> tuple[Any, ...] | None:
        """The map as an unfinished run read it, or None when it has to be read again."""

        with self.store.session() as session:
            run = session.scalar(select(StageRun).where(
                StageRun.stage_key == "map_reading", StageRun.idempotency_key == f"map-reading:{key}",
                StageRun.status == "completed"))
        if run is None:
            return None
        if isinstance(reading := self._artifact_json(run.output_artifact_id, verify=True), list):
            rows, gaps, unread, stages, backends = reading
            published = self._published_baselines(game_id)
            named = [self.store.stage_run(stage_id) for stage_id in stages.values()]
            try:
                for sha256 in {sha256 for row in rows for sha256 in (
                        row.get("clip"), *(sha256 for kill in row["observations"] for sha256 in kill["evidence_ids"])) if sha256}:
                    self.evidence_artifact(sha256)
            except ValueError:
                named = [None]
            if all(row is not None and row.status == "completed" and not row.stale for row in named) and (
                    not self.store.corrections_for_map_game(game_id)
                    or {name: published.get(name) for name in stages} == stages):
                return rows, [Notice(*row) for row in gaps], [Notice(*row) for row in unread], stages, backends
        with self.store.session() as session:
            session.execute(delete(StageRun).where(StageRun.id == run.id))
        return None

    def _machine_read_result(
        self,
        candidate: Any,
        state: MapGameState,
        contexts: Mapping[tuple[str, int, int], RoundContext],
        observations: tuple[AnalysisObservation, ...],
    ) -> tuple[list[dict[str, Any]], list[Notice]]:
        """List one map's unreviewed Rounds with their kills, and say what is unknown about them."""

        official_map = candidate.official_map or "Unknown"
        rows, unknowns, seen_until_ms = [], [], candidate.start_ms
        for round_ in state.machine_read_rounds:
            context = contexts[(candidate.series_key or "unknown", candidate.ordinal or 1, round_.number)]
            rows.append({
                **round_.to_dict(),
                "context": asdict(context),
                "observations": [row.to_dict() for row in observations if row.context == context],
            })
            unknowns.extend(gap_notices(official_map, round_, seen_until_ms))
            if round_.intervals:
                seen_until_ms = round_.end_ms
        return rows, unknowns

    def _add_end_clips(
        self, rows: list[dict[str, Any]], state: MapGameState, source_id: int, source: VerifiedFile
    ) -> list[Notice]:
        """Give each Round the app read a clip of its end, and name each one whose clip could not be made.

        A clip holds only footage of its own Round with the scoreboard on screen, like the clips of kills.
        """

        spans: dict[str, list[tuple[int, int]]] = {}
        for clip in self._evidence_clip_cache.values():
            spans.setdefault(clip.sha256, []).append((clip.start_ms, clip.end_ms))
        wanted: list[tuple[dict[str, Any], ClipSpec]] = []
        for row in rows:
            row["clip"] = None
            # Without a known end, the last view of the Round is what shows its result.
            end_ms = row["resolution_ms"] if row["resolution_ms"] is not None else row["end_ms"] - 1
            view = next((view for view in state.broadcast_intervals if view.state == BroadcastState.LIVE_OBSERVER_FEED
                         and view.start_ms <= end_ms < view.end_ms), None)
            if view is None or not row["state_intervals"]:
                # The scoreboard never shows this Round, and a notice says so.
                continue
            since, until = max(view.start_ms, row["start_ms"]), min(view.end_ms, row["end_ms"])
            first, last = max(since, end_ms - _END_SHOWN_MS), min(until, end_ms + _END_SHOWN_MS)
            row["clip"] = next((sha for kill in row["observations"] for sha in kill["evidence_ids"]
                                for start, end in spans.get(sha, ()) if start <= first and end >= last), None)
            if row["clip"] is None:
                wanted.append((row, evidence_clip(
                    source_id=str(source_id), source_sha256=source.sha256(), timestamp_ms=end_ms, interval_start_ms=since,
                    interval_end_ms=until, before_ms=_END_CLIP_MS, after_ms=_END_CLIP_MS)))
        without = []
        made = self._evidence_clips((spec for _row, spec in wanted), source, of_ends=True)
        for (row, spec), clip in zip(wanted, made, strict=True):
            if isinstance(clip, ClipRefused):
                without.append(Notice(
                    NoticeKind.ROUND_WITHOUT_CLIP, row["context"]["official_map"],
                    f"the clip of the end of this round could not be made ({clip})", row["number"], spec.start_ms, spec.end_ms))
            else:
                row["clip"] = clip.sha256
        return without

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
        if unknown_match.is_unknown(candidate.series_key):
            result = unknown_match.without_kills(
                candidate, source_sha256=source_sha256, adapters=self.vision_adapters,
                layout_path=layout_path or _layout_path(Path(__file__).resolve().parents[1], source_sha256))
        else:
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
                f"a detected {event_text(observation)} was left out because {reason}", observation.round_number,
                observation.start_ms, observation.start_ms + 1)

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
                _refuse_reviewed(session, existing, replacing=True)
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
            _refuse_reviewed(session, game, replacing=True)
            old, source_id = game.series.segment, game.series.segment.source_id
            _detach_rounds(session, game)
            game.metadata_json = {**game.metadata_json, "machine_state": {
                "sha256": reference.sha256, "revision": _rounds_revision(game) + 1, "unread_frames": unread_frames,
                "reader_version": reader_version.READER_VERSION}}
            scouted = [unknown_match.scouted_name(row) for row in (game.metadata_json["identity_evidence"], candidate.identity_evidence)]
            self._write_game_state(session, game, old.source, candidate, state, target_team)
            if unknown_match.is_unknown(candidate.series_key) and scouted[0] != scouted[1]:
                # Changing the answer back before anything was published leaves the corrections as they are.
                game.metadata_json = {**game.metadata_json, "teams_changed": not game.metadata_json.get("teams_changed")}
            _delete_unused_segment(session, old)
        self._save_canonical_state(game_id, source_id, candidate, reference)

    def _save_canonical_state(
        self, game_id: int, source_id: int, candidate: Any, reference: ArtifactReference
    ) -> None:
        with self.store.session() as session:
            revision = _rounds_revision(session.get(MapGame, game_id))
        if self.store.report_corrections([game_id]):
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
            known = any(not unknown_match.is_unknown(series_key) for series_key, _ordinal in found)
            for game in leftovers:
                _refuse_reviewed(session, game)
                # A map without a match gives way to the same map with its match.
                if game.rounds and (game.series.external_id, game.ordinal) not in found and not (
                        known and unknown_match.is_unknown(game.series.external_id)):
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
        if not (path := self._artifact_path(artifact)).exists():
            with self.store.session() as session:
                source = session.scalar(select(Source).where(Source.content_sha256 == sha256))
            raise ValueError("The app's copy of this recording is missing from its data folder. " + (
                "Run the recording again." if source and can_run_again(self.store, self.artifacts, source)
                else "The recording is not at its place either. Put it back there, and then run it again."))
        return path

    def _is_published(self, map_game_id: int) -> bool:
        with self.store.session() as session:
            return map_game_id in published_maps(session, [session.get(MapGame, map_game_id)])

    def _published_baselines(self, map_game_id: int) -> dict[str, int]:
        with self.store.session() as session:
            return published_maps(session, [session.get(MapGame, map_game_id)]).get(map_game_id, {})

    def _correction_watermark(self, map_game_id: int) -> int:
        return max((row.id for row in self.store.report_corrections([map_game_id])), default=0)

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

    def _refuse_lost_evidence(self, analysis: Mapping[str, Any]) -> None:
        """Stop when a correction names a clip or a label file that is gone. The report cannot be made without it."""

        for row in effective_correction_leaves(self.store.report_corrections(map(int, analysis["baselines"]))):
            named = {row.replacement_json.get("reviewed_labels_sha256"), *(
                sha256 for seen in row.replacement_json.get("observations") or () for sha256 in seen.get("evidence_ids") or ())}
            with self.store.session() as session:
                saved = list(session.scalars(select(Artifact.id).where(Artifact.sha256.in_(named - {None}))))
            if any(map(self._file_is_gone, saved)):
                raise ContractError(unfinished.CORRECTED_GONE)

    def _make_persons_clips_again(self, analysis: Mapping[str, Any], source_id: int, source_sha256: str) -> None:
        """No reading makes the clip of a kill that only a person says, so this does when its file is gone."""

        source = None
        for row in analysis.get("machine_read_rounds") or ():
            with self.store.session() as session:
                changes = round_corrections.changes_for(session, int(row["context"]["map_game_id"]))
                names = {ms: change.get("clip") or change["evidence_ids"][0] for key, change in changes.items()
                         if (change.get("clip") or change.get("evidence_ids"))
                         and row["start_ms"] <= (ms := round_corrections.moment(key).ms) < row["end_ms"]}
                lost = [ms for ms, sha256 in names.items() if (saved := session.scalar(
                    select(Artifact).where(Artifact.sha256 == sha256))) is None or not self._artifact_path(saved).exists()]
            for ms in lost:
                source = source or VerifiedFile(self._source_artifact_path(source_sha256))
                try:
                    self._materialize_round_evidence(source_id=source_id, source_sha256=source_sha256, source=source,
                                                     timestamp_ms=ms, start_ms=row["start_ms"], end_ms=row["end_ms"])
                except (OSError, RuntimeError, ValueError) as error:
                    logger.warning("the clip of a person's correction at %s ms was not made again: %s", ms, error)

    def _materialize_evidence_clip(
        self, spec: ClipSpec, source_path: Path, source: VerifiedFile | None = None
    ) -> EvidenceClip:
        source = source or VerifiedFile(source_path)
        return self._register_evidence_clip(spec, source, self._cut_evidence_clip(spec, source))

    def _evidence_clips(
        self, specs: Iterable[ClipSpec], source: VerifiedFile, *, of_ends: bool = False
    ) -> Iterator[EvidenceClip | ClipRefused]:
        """Yield the registered clip of each request in order, or why its footage was refused."""

        pool = ThreadPoolExecutor(_CLIP_WORKERS)
        try:
            cuts: dict[str, Future[EvidenceClip]] = {}
            requests = []
            for spec in specs:
                if spec.sha256 not in cuts:
                    cuts[spec.sha256] = pool.submit(self._cut_evidence_clip, spec, source, of_ends)
                requests.append((spec, cuts[spec.sha256]))
            for spec, cut in requests:
                if of_ends:
                    yield self._end_clip(spec, source, cut)
                    continue
                try:
                    yield self._register_evidence_clip(spec, source, cut.result())
                except ClipRefused as error:
                    yield error
        finally:
            pool.shutdown(cancel_futures=True)

    def _end_clip(self, spec: ClipSpec, source: VerifiedFile, cut: Future[EvidenceClip]) -> EvidenceClip | ClipRefused:
        """The registered clip of a Round's end, or why there is none. Without it the Round is still known, so nothing stops."""

        try:
            clip = cut.result()
            path = self.artifacts.resolve(clip)
            if path.is_file() and file_sha256(path) != clip.sha256:
                # The saved file was damaged. The store writes a file only where there is none.
                path.unlink()
                self._evidence_clip_cache.pop(_clip_key(spec, True), None)
                clip = self._cut_evidence_clip(spec, source, True)
            return self._register_evidence_clip(spec, source, clip, True)
        except ClipRefused as error:
            return error
        except (ContractError, OSError, RuntimeError, SQLAlchemyError) as error:
            if isinstance(error, ContractError) and source.sha256() != spec.source_sha256:
                raise
            logger.exception("the clip of the end of a round, from %s ms, could not be made", spec.start_ms)
            return ClipRefused("the video tool failed or took too long, or the disk is full. Run the recording again")

    def _cut_evidence_clip(self, spec: ClipSpec, source: VerifiedFile, of_end: bool = False) -> EvidenceClip:
        source_sha256 = source.sha256()
        if source_sha256 != spec.source_sha256:
            raise ContractError("clip source content does not match the recorded fingerprint")
        known = self._evidence_clip_cache.get(_clip_key(spec, of_end))
        if known is not None and self.artifacts.resolve(known).is_file():
            return known
        try:
            return regenerate_clip(
                spec,
                source.path,
                self.artifacts,
                verified_source_sha256=source_sha256,
                **(_END_CLIP_OPTIONS if of_end else {}),
            )
        except (OSError, subprocess.SubprocessError) as error:
            # Its own words name files, and a person reads why a recording failed.
            raise RuntimeError("An evidence clip could not be cut, because the video tool failed or the disk is full. "
                               "Check that the disk has space, then run the recording again.") from error

    def _register_evidence_clip(
        self, spec: ClipSpec, source: VerifiedFile, clip: EvidenceClip, of_end: bool = False
    ) -> EvidenceClip:
        path = self.artifacts.resolve(clip)
        if not path.is_file() or path.stat().st_size != clip.size_bytes or file_sha256(path) != clip.sha256:
            raise ContractError("evidence clip failed integrity verification")
        if source.sha256() != spec.source_sha256:
            raise ContractError("source changed while evidence was being generated")
        # Only a clip that passed both checks may become evidence or be reused.
        self.store.register_artifact(clip)
        self.store._record_source_clip(clip, source_sha256=spec.source_sha256, start_ms=clip.start_ms, end_ms=clip.end_ms)
        self._evidence_clip_cache[_clip_key(spec, of_end)] = clip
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
        payload = self._report.progressive(
            game_id=game_id, candidate=candidate, target_team=target_team, meta_window_id=meta_window_id,
            index_progress=index_progress)
        encoded = json.dumps(payload, sort_keys=True).encode()
        reference = self.artifacts.put_bytes(
            encoded, "application/vnd.wayfinder.dossier+json"
        )
        for job_key, map_game_id in (
            (f"progressive:{source_sha256}:{game_id}", None),
            (f"map-game:{game_id}", game_id),
        ):
            if map_game_id is not None and self.store.report_corrections([map_game_id]):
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
        # Before the rounds of a corrected analysis are taken out below.
        no_rounds = (unfinished.why_no_rounds(analysis) if isinstance(analysis, dict)
                     else unfinished.results_missing(["this recording"]) if self._file_is_gone(run.output_artifact_id) else None)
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
                        # One of a reading changes only what a report shows of this analysis.
                        .where(Segment.source_id == source_id, GroundTruthCorrection.correction_kind != READING_CORRECTION)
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
            "team_questions": analysis.get("team_questions") if isinstance(analysis, Mapping) else None,
            **({"result": result} if include_result else {}),
            "error": run.error,
            "stopped": analysis.get("stopped") if isinstance(analysis, dict) else None,
            "no_rounds": no_rounds,
            "results_missing": run.status == "completed" and result is None and self._file_is_gone(run.output_artifact_id),
            "absent": [text for texts in unfinished.not_in_report(analysis) for text in texts] if isinstance(analysis, dict) else [],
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
        # A recording can be listed twice, and the second run can have read what the first one could not.
        whole = {row["source_id"] for row in sources if not row.get("stopped") and row.get("status", "completed") == "completed"}
        not_read = unfinished.left_out(row for row in sources if row.get("source_id") not in whole)
        with self.store.session() as session:
            games = list(
                session.scalars(
                    select(MapGame)
                    .join(Series, MapGame.series_id == Series.id)
                    .join(Segment, Series.segment_id == Segment.id)
                    .where(Segment.source_id.in_({row[0] for row in scopes}), MapGame.id.not_in(not_read))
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

    def _file_is_gone(self, artifact_id: int | None) -> bool:
        artifact = self.store.artifact(artifact_id) if artifact_id is not None else None
        return artifact is not None and not self._artifact_path(artifact).exists()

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


def _why_missing(result: Mapping[str, Any]) -> str:
    return result["reason"] or next((part["reason"] for part in result.get("maps") or () if part.get("reason")), "")


def _refuse_reviewed(session: Any, game: MapGame, *, replacing: bool = False) -> None:
    """Stop a new analysis from replacing rounds of a newer reader, or anything a person has corrected or reviewed.

    Corrections of a reading find their moment again in other rounds of the same map. So they stop only what would take the
    map away, and not what is replacing its rounds.
    """
    _refuse_newer(game.metadata_json.get("machine_state") or {})
    if session.scalar(select(GroundTruthCorrection.id).where(
            GroundTruthCorrection.map_game_id == game.id,
            GroundTruthCorrection.correction_kind != READING_CORRECTION if replacing else true()).limit(1)):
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
                GroundTruthCorrection.map_game_id == game_id, GroundTruthCorrection.correction_kind != READING_CORRECTION).limit(1)) is not None:
            raise ValueError(f"a correction was saved for Map Game {game_id} while its source was reanalyzed; "
                             "the previously published analysis is kept")


def _maps_to_keep(session: Any, games: Iterable[MapGame], published: Mapping[str, Any], *,
                  newer_reader: bool = False) -> dict[int, int]:
    """The corrected maps in a published analysis that an older reader read, with its version.

    They keep the readings that their corrections were made on, and are not read again. With newer_reader, a person asked to
    read them again. Corrections of a reading can follow, and a map with any other correction is kept all the same.
    """
    corrected = set(session.scalars(select(GroundTruthCorrection.map_game_id).where(
        GroundTruthCorrection.correction_kind != READING_CORRECTION if newer_reader else true())))
    keep = {}
    for game in games:
        if game.id in corrected and came_later(game) and str(game.id) in (published.get("baselines") or {}):
            keep[game.id] = reader_version.version_of(published)
        elif game.id in corrected and (version := older_reader(session, published, game.id)) is not None:
            keep[game.id] = version
    return keep


def _clip_key(spec: ClipSpec, of_end: bool) -> str:
    """Where a clip is remembered. The clip of an end is smaller than a kill's clip of the same moments."""

    return f"end:{spec.sha256}" if of_end else spec.sha256


def gap_notices(official_map: str, round_: OfficialRound, unseen_from_ms: int) -> list[Notice]:
    """What the scoreboard leaves unknown about one Round the app read.

    unseen_from_ms is when the Round before it was last seen, or where the map begins.
    """

    notices = []
    for gap in round_.ambiguities:
        kind = NoticeKind(gap.code)
        since_ms = max(0, gap.start_ms - _MISSED_BEFORE_MS) if kind in _MISSED_BEFORE else gap.start_ms
        if kind in _BEGAN_UNSEEN:
            since_ms = min(since_ms, unseen_from_ms)
        notices.append(Notice(kind, official_map, gap.message, round_.number, since_ms, gap.end_ms))
    return notices


class _KeptMap(NamedTuple):
    baselines: dict[str, int]
    rounds: list[Mapping[str, Any]]
    observations: list[AnalysisObservation]
    official_record: list[Mapping[str, Any]]
    notices: dict[str, dict[str, Any]]


def _kept_map(published: Mapping[str, Any], game_id: int, contexts: Mapping[int, RoundContext]) -> _KeptMap:
    """What a published analysis has about one map. contexts are its reviewed Rounds, by number."""
    own = lambda name: [row for row in published.get(name) or () if str(row["map_game_id"]) == str(game_id)]
    known = published.get("notices") or {}
    return _KeptMap(
        dict(published["baselines"][str(game_id)]),
        [row for row in published.get("machine_read_rounds") or () if row["context"]["map_game_id"] == str(game_id)],
        # What a person saw comes from the reviewed file again.
        [saved_observation(row, contexts[row["round_number"]]) for row in own("observations") if not row["reviewed"]],
        own("official_record"),
        # What was saved about a notice stays as it is. An analysis from before the kinds has only its words.
        {row.text: known.get(row.text) or {"map_game_id": str(game_id), "place": row.place, "kind": row.kind,
                    "round_number": row.round_number, "body": row.body}
         for row in saved_notices(published) if row.game_id == game_id
         and row.body not in {_KEPT_FOR_CORRECTION, KEPT_WITHOUT_MATCH}},
    )


def _batch_status(batch: str, sources: Sequence[str], searched: bool, stopped: bool) -> str:
    """The state of a batch, from its own run, those of its recordings, whether a search for a match began, and whether
    a recording was read only in part."""

    if batch == "failed":
        return "failed"
    unread = any(status not in {"completed", "failed"} for status in sources)
    # The report is made after the last recording, and that can still fail.
    if unread or batch != "completed":
        return "processing" if batch == "running" or searched or not unread else "pending"
    return "partial" if stopped or "failed" in sources else "completed"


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


def _file_state(path: Path) -> tuple[int, ...] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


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
