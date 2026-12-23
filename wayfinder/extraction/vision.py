from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .. import reader_version
from ..artifacts import file_sha256, is_sha256, resolve_hashed_cache_file
from ..maps import UnknownMapRevision
from ..notices import Notice, NoticeKind
from ..rounds import MapGameState
from .abilities import (
    AbilityReading,
    AbilityRuleSet,
    AbilitySlotReading,
    AbilityTimelineSample,
    AbilityTransitionRule,
    LifeState,
    read_ability_slots,
    reduce_ability_timeline,
)
from .ability_release import load_promoted_ability_release, validate_ability_runtime_contract
from .broadcast_signals import BroadcastState
from .contract import CONTRACT_VERSION, ContractError, CoverageState, Frame
from .champions_killfeed import ChampionsKillfeedReader
from .decode import DecodePlan, DecodeStopped, visit_selective
from .killfeed import (
    KILLFEED_ROW_LIFE_MS,
    KILLFEED_RULE_VERSION,
    MAY_COME_BACK,
    KillfeedReader,
    KillfeedSample,
    KillfeedTracker,
    RosterPlayer,
    _localized_row_crops,
    killfeed_pixels,
)
from .killfeed_onset import LOOK_BACK_MS, KillfeedLookBack
from .killfeed_rounds import KILLFEED_WINDOW_RULE_VERSION, MAX_ROW_MS, LeftOutRow, in_kill_window, settle_kills
from .layouts import LayoutRegistry, identify_layout, load_layout_registry
from .objective import (
    OBJECTIVE_RULE_VERSION,
    ObjectiveIndicator,
    ObjectiveReader,
    ObjectiveSample,
    ObjectiveTracker,
)
from ..rounds import SpikeState
from .observations import (
    AbilityState,
    AbilityUse,
    CombatEvent,
    DetectedFact,
    ExtractedObservation,
    IdentityBinding,
    ObjectiveState,
    ObservationContext,
    TeamRole,
    TradeEvent,
    extract_observations,
)


PROVENANCE_KEYS = frozenset(
    {
        "source_sha256",
        "contract_version",
        "reader_version",
        "layout_registry_hash",
        "template_hashes",
        "model_hashes",
        "temporal_rule_versions",
    }
)
KILLFEED_UNREADABLE = "killfeed ROI or OCR unreadable"
NO_ABILITY_READER = "reviewed ability assets unavailable"
NO_OBJECTIVE_REGION = "reviewed objective region unavailable"
NO_OBJECTIVE_READER = "reviewed objective assets unavailable"
# How the one reason for a map without any kills begins. The report and its page find the reason by these words.
NO_KILLS = "no kills were read"
NOT_LOOKED_AT = f"{NO_KILLS}, because"
_NO_ROUND_SHOWN = ("the app found no round of this map being played in the recording. Use a recording of the full map, in "
                   "the original full picture, then run it again.")
_VIDEO_UNREADABLE = ("the video could not be read to the end, or the app failed while reading it. Run it again. If it says "
                     "the same, check that the video plays to the end, or get it again.")
# Only a recording without a companion file is looked up.
_SAVE_KEY = " If no GRID key is saved, save one so that the app can look up the official match, then run it again."
# Every frame of a lane says this when the app has nothing to read the lane with.
NO_READER_REASONS = frozenset({NO_ABILITY_READER, NO_OBJECTIVE_REGION, NO_OBJECTIVE_READER})
_CHAMPIONS_SOURCE = "2de6bf1c56ccae908c55d2fb388ca378e5f2d5344faef7a40197f9ebae8706fc"


def _layout_path(root: Path, source_sha256: str) -> Path:
    name = "layouts-champions-nrg.json" if source_sha256 == _CHAMPIONS_SOURCE else "layouts.json"
    return root / "data/vision" / name


def load_production_vision_adapters(
    root: Path,
    *,
    manifest_path: Path | None = None,
    manifest_sha256: str | None = None,
    cache_root: Path | None = None,
) -> dict[str, Any]:
    """Load only built-in or explicitly reviewed, content-bound vision adapters."""

    root = Path(root).resolve()
    adapters: dict[str, Any] = {
        "killfeed_reader": KillfeedReader(),
        "template_hashes": {},
        "model_hashes": {},
    }
    adapters["_builtin_killfeed_reader"] = adapters["killfeed_reader"]
    if manifest_path is None:
        if manifest_sha256 is not None or cache_root is not None:
            raise ValueError("vision runtime manifest path is required with hash/cache config")
        return adapters
    manifest_path = Path(manifest_path).expanduser().resolve()
    if not is_sha256(manifest_sha256) or file_sha256(manifest_path) != manifest_sha256:
        raise ValueError("vision runtime manifest hash does not match")
    cache = Path(cache_root).expanduser().resolve() if cache_root else None
    if cache is None or not cache.is_dir():
        raise ValueError("vision runtime cache is unavailable")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("vision runtime manifest is unreadable") from error
    if (
        not isinstance(manifest, Mapping)
        or set(manifest) != {"schema_version", "review_status", "assets"}
        or manifest.get("schema_version") != "1.0"
        or manifest.get("review_status") != "reviewed"
        or not isinstance(manifest.get("assets"), list)
    ):
        raise ValueError("vision runtime manifest must be explicitly reviewed")
    adapters["template_hashes"]["runtime_manifest"] = manifest_sha256
    objective_templates: dict[
        tuple[str, str], list[tuple[Any, SpikeState, float, bool | None]]
    ] = {}
    for raw in manifest["assets"]:
        if (
            not isinstance(raw, Mapping)
            or not isinstance(raw.get("kind"), str)
            or not isinstance(raw.get("name"), str)
            or not raw["name"].strip()
        ):
            raise ValueError("vision runtime asset fields are invalid")
        kind = raw.get("kind")
        if kind == "ability_classifier":
            if "ability_classifier" in adapters:
                raise ValueError("vision runtime manifest contains duplicate ability classifier")
            path, runtime = load_promoted_ability_release(cache, raw)
            adapters["ability_classifier"] = _ReviewedTorchAbilityClassifier(
                path, runtime
            )
            adapters["ability_package_ids"] = set(runtime["package_ids"])
            adapters["model_hashes"]["ability_classifier"] = raw["sha256"]
            continue
        if kind != "objective_template" and (
            not {"relative_path", "sha256", "review_status"}.issubset(raw)
            or raw.get("review_status") != "reviewed"
        ):
            raise ValueError("vision runtime assets must be explicitly reviewed")
        digest = raw["sha256"]
        if not is_sha256(digest):
            raise ValueError("vision runtime asset hash is invalid")
        path = resolve_hashed_cache_file(
            cache,
            raw.get("relative_path"),
            digest,
            label=f"vision runtime asset {raw['name']}",
        )
        if kind == "ability_rules":
            if set(raw) != {"kind", "name", "relative_path", "sha256", "review_status"}:
                raise ValueError("ability-rule runtime asset fields are invalid")
            if "ability_rules" in adapters:
                raise ValueError("vision runtime manifest contains duplicate ability rules")
            adapters["ability_rules"] = _load_ability_rules(path)
            adapters["template_hashes"]["ability_rules"] = digest
        elif kind == "objective_template":
            if set(raw) != {
                "kind", "name", "relative_path", "sha256", "package_id", "state",
                "threshold", "terminal", "review_record_path", "review_record_sha256",
            }:
                raise ValueError("objective-template review record fields are invalid")
            try:
                import cv2

                pixels = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                state = SpikeState(raw["state"])
                threshold = float(raw["threshold"])
            except (ImportError, TypeError, ValueError) as error:
                raise ValueError("reviewed objective template is invalid") from error
            if (
                pixels is None
                or not isinstance(raw.get("package_id"), str)
                or not raw["package_id"].strip()
                or isinstance(raw.get("threshold"), bool)
                or not 0 <= threshold <= 1
                or raw.get("terminal") not in {True, False, None}
            ):
                raise ValueError("reviewed objective template is invalid")
            patch_window_id = _validate_objective_template_review(
                cache,
                raw,
                state=state,
                threshold=threshold,
            )
            objective_templates.setdefault(
                (raw["package_id"], patch_window_id), []
            ).append(
                (pixels, state, threshold, raw["terminal"])
            )
        else:
            raise ValueError(f"unsupported vision runtime asset: {kind}")
    if objective_templates:
        adapters["objective_reader"] = _PackageObjectiveReader(objective_templates)
        adapters["template_hashes"]["objective_reader"] = stable_digest(
            sorted(raw["sha256"] for raw in manifest["assets"] if raw.get("kind") == "objective_template")
        )
    return adapters


def _validate_objective_template_review(cache, asset, *, state, threshold) -> str:
    review_path = resolve_hashed_cache_file(
        cache,
        asset.get("review_record_path"),
        asset.get("review_record_sha256"),
        label="vision runtime objective-template review record",
    )
    try:
        review = json.loads(review_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("objective-template review record is unreadable") from error
    required = {
        "schema_version",
        "review_status",
        "reviewer",
        "reviewed_at",
        "source_vod_path",
        "source_vod_sha256",
        "crop_path",
        "crop_sha256",
        "layout_registry_path",
        "layout_registry_sha256",
        "layout_id",
        "layout_version",
        "package_id",
        "patch_window_id",
        "template_sha256",
        "calibration",
    }
    if not isinstance(review, Mapping) or set(review) != required:
        raise ValueError("objective-template review record fields are invalid")
    try:
        reviewed_at = datetime.fromisoformat(
            str(review["reviewed_at"]).replace("Z", "+00:00")
        )
    except ValueError as error:
        raise ValueError("objective-template review time is invalid") from error
    calibration = review["calibration"]
    if (
        review["schema_version"] != "1.0"
        or review["review_status"] != "reviewed"
        or not isinstance(review["reviewer"], str)
        or not review["reviewer"].strip()
        or reviewed_at.tzinfo is None
        or not isinstance(review["patch_window_id"], str)
        or not review["patch_window_id"].strip()
        or review["template_sha256"] != asset["sha256"]
        or review["crop_path"] != asset["relative_path"]
        or review["crop_sha256"] != asset["sha256"]
        or review["package_id"] != asset["package_id"]
        or not isinstance(calibration, Mapping)
        or set(calibration) != {"state", "threshold", "terminal"}
        or calibration.get("state") != state.value
        or isinstance(calibration.get("threshold"), bool)
        or calibration.get("threshold") != threshold
        or calibration.get("terminal") != asset["terminal"]
    ):
        raise ValueError("objective-template review provenance is invalid")
    source_path = resolve_hashed_cache_file(
        cache,
        review["source_vod_path"],
        review["source_vod_sha256"],
        label="vision runtime objective-template source Broadcast VOD",
    )
    resolve_hashed_cache_file(
        cache,
        review["crop_path"],
        review["crop_sha256"],
        label="vision runtime objective-template crop",
    )
    layout_path = resolve_hashed_cache_file(
        cache,
        review["layout_registry_path"],
        review["layout_registry_sha256"],
        label="vision runtime objective-template layout registry",
    )
    registry = load_layout_registry(layout_path)
    layouts = tuple(
        layout
        for layout in registry.layouts
        if layout.layout_id == review["layout_id"]
        and layout.layout_version == review["layout_version"]
        and layout.package_id == review["package_id"]
        and file_sha256(source_path) in layout.source_sha256
    )
    if len(layouts) != 1:
        raise ValueError("objective-template review layout/source binding is invalid")
    layouts[0].region("objective")
    return review["patch_window_id"]


def _load_ability_rules(path: Path) -> AbilityRuleSet:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, Mapping) or set(value) != {
            "patch_window_id",
            "rule_version",
            "complete_agent_coverage",
            "coverage_reason",
            "rules",
        }:
            raise TypeError("unexpected fields")
        rules = value["rules"]
        if not isinstance(rules, list):
            raise TypeError("rules must be an array")
        return AbilityRuleSet(
            patch_window_id=str(value["patch_window_id"]),
            rule_version=str(value["rule_version"]),
            complete_agent_coverage=value["complete_agent_coverage"],
            coverage_reason=value["coverage_reason"],
            rules=tuple(AbilityTransitionRule(**row) for row in rules),
        )
    except (ContractError, KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError("reviewed ability rules are invalid") from error


class _PackageObjectiveReader:
    def __init__(self, templates, patch_window_id=None):
        self.templates = templates
        self.readers = {
            package: ObjectiveReader(indicator=_ObjectiveTemplateIndicator(rows))
            for (package, patch), rows in templates.items()
            if patch == patch_window_id
        }

    def for_patch(self, patch_window_id):
        return _PackageObjectiveReader(self.templates, patch_window_id)

    def read(self, frame, layout, roster, *, round_id, coverage=CoverageState.VISIBLE):
        reader = self.readers.get(layout.package_id) if layout else None
        if reader is None:
            return ObjectiveSample(
                frame.source_id,
                frame.timestamp_ms,
                round_id,
                CoverageState.UNREADABLE,
                layout.layout_id if layout else None,
                layout.layout_version if layout else None,
                None,
                0.0,
            )
        return reader.read(frame, layout, roster, round_id=round_id, coverage=coverage)


class _ObjectiveTemplateIndicator:
    def __init__(self, templates):
        self.templates = tuple(templates)

    def __call__(self, pixels):
        import cv2

        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY) if len(pixels.shape) == 3 else pixels
        matches = []
        for template, state, threshold, terminal in self.templates:
            if template.shape[0] > gray.shape[0] or template.shape[1] > gray.shape[1]:
                continue
            score = float(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED).max())
            if score >= threshold:
                matches.append((score, state, terminal))
        if not matches:
            return None
        score, state, terminal = max(matches, key=lambda row: row[0])
        return ObjectiveIndicator(state, score, terminal=terminal)


class _ReviewedTorchAbilityClassifier:
    def __init__(self, checkpoint: Path, runtime_contract: Mapping[str, Any]):
        try:
            import torch

            runtime = validate_ability_runtime_contract(runtime_contract)
            self.model = torch.jit.load(str(checkpoint), map_location="cpu")
            self.model.eval()
            self.runtime = runtime
            self.classes = tuple(runtime["classes"])
            self.min_confidence = float(runtime["min_confidence"])
            self.torch = torch
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
            raise ValueError("reviewed ability classifier is unavailable or invalid") from error

    def __call__(self, crop, binding):
        tensor = self.torch.from_numpy(
            preprocess_ability_slot(
                crop.pixels, self.runtime, pixel_format=crop.pixel_format
            )
        )
        with self.torch.no_grad():
            output = self.model(tensor)
            if len(output.shape) != 2 or tuple(output.shape) != (1, len(self.classes)):
                return None
            probabilities = self.torch.softmax(output, dim=1)[0]
        confidence, index = probabilities.max(0)
        if float(confidence.item()) < self.min_confidence:
            return None
        row = self.classes[int(index.item())]
        if not binding.agent or row["agent"].casefold() != binding.agent.casefold():
            return None
        life = LifeState(row["life_state"])
        abilities = tuple(
            AbilityReading(
                AbilityState(
                    binding.team_role,
                    binding.player,
                    binding.agent,
                    ability["ability"],
                    state=ability["state"],
                    available=ability["available"],
                    charges=ability["charges"],
                ),
                float(confidence.item()),
            )
            for ability in row["abilities"]
        )
        return AbilitySlotReading(binding.player, binding.agent, life, abilities)


def preprocess_ability_slot(
    pixels, runtime_contract: Mapping[str, Any], *, pixel_format: str = "bgr24"
):
    """Apply the reviewed whole-slot classifier input contract."""

    import cv2
    import numpy as np

    runtime = validate_ability_runtime_contract(runtime_contract)
    shape = runtime["input"]["shape"]
    height, width = shape[2:]
    value = np.asarray(pixels)
    if value.ndim != 3 or value.shape[2] != 3:
        raise ValueError("ability slot pixels must be three-channel BGR")
    resized = cv2.resize(value, (width, height), interpolation=cv2.INTER_LINEAR)
    if pixel_format == "bgr24":
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    elif pixel_format == "rgb24":
        rgb = resized
    else:
        raise ValueError(f"unsupported ability slot pixel format: {pixel_format}")
    sample = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255
    mean = np.asarray(runtime["input"]["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(runtime["input"]["std"], dtype=np.float32).reshape(1, 3, 1, 1)
    return (sample - mean) / std


@dataclass(frozen=True)
class VisionExtractionResult:
    facts: tuple[DetectedFact, ...]
    observations: tuple[ExtractedObservation, ...]
    coverage: tuple[Mapping[str, Any], ...]
    provenance: Mapping[str, Any]
    unknowns: tuple[Notice, ...] = ()
    # How the video was decoded. It is saved beside the analysis and is no part of what the kills are saved under.
    backends: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Not a ContractError: that would pass for a video that cannot be read.
        if not all(isinstance(row, Notice) for row in self.unknowns):
            raise TypeError("every notice needs its kind: use wayfinder.notices.Notice")
        if not all(isinstance(row, DetectedFact) for row in self.facts):
            raise ContractError("vision facts must be DetectedFact values")
        if not all(isinstance(row, ExtractedObservation) for row in self.observations):
            raise ContractError("vision observations must be ExtractedObservation values")
        if not all(isinstance(row, Mapping) for row in self.coverage):
            raise ContractError("vision coverage must contain objects")
        validate_provenance(self.provenance)


def extract_visual_facts(
    frames: Iterable[Frame],
    *,
    context: ObservationContext,
    game_state: MapGameState,
    roster: tuple[RosterPlayer, ...],
    layout_registry: LayoutRegistry,
    provenance: Mapping[str, Any],
    killfeed_reader: KillfeedReader | None = None,
    objective_reader: ObjectiveReader | None = None,
    ability_classifier: Callable[[Any, IdentityBinding], Any] | None = None,
    ability_rules: AbilityRuleSet | None = None,
    rail_bindings: Mapping[int, IdentityBinding] | None = None,
    patch_window_id: str | None = None,
) -> VisionExtractionResult:
    accumulator = VisionAccumulator(
        context,
        game_state,
        roster,
        layout_registry,
        provenance,
        killfeed_reader,
        objective_reader,
        ability_classifier,
        ability_rules,
        rail_bindings,
        patch_window_id,
    )
    for frame in sorted(frames, key=lambda row: row.timestamp_ms):
        accumulator.observe(frame)
    return accumulator.finish()


def extract_candidate(
    *,
    source_path: Path,
    source_sha256: str,
    readable_end_ms: int,
    candidate: Any,
    game_state: MapGameState,
    game_id: int,
    target_team: str,
    meta_window_id: str,
    recorded_context: Any,
    adapters: Mapping[str, Any],
    layout_path: Path | None = None,
) -> VisionExtractionResult:
    """Read one map. `layout_path` names the layout file when the picture gave the layout, not the file's hash."""

    root = Path(__file__).resolve().parents[2]
    layout_path = layout_path or _layout_path(root, source_sha256)
    if source_sha256 == _CHAMPIONS_SOURCE:
        reader = adapters.get("killfeed_reader")
        if reader is not None and reader is adapters.get("_builtin_killfeed_reader"):
            reader = ChampionsKillfeedReader()
        if not isinstance(reader, ChampionsKillfeedReader):
            reader = None
        adapters = {**adapters, "killfeed_reader": reader, "_builtin_killfeed_reader": reader}
    provenance_value = provenance(source_sha256, adapters, layout_path)
    window = recorded_context.resolve_window(meta_window_id)
    source_binding = recorded_context.source_binding(
        source_sha256, candidate.series_key, candidate.ordinal
    )
    roster_rows, default_bindings = roster(
        recorded_context.map_game_context(candidate.series_key, candidate.ordinal),
        recorded_context.metadata.resolve_team(target_team),
        (
            source_binding.hud_player_order
            if source_binding is not None
            and source_binding.series_key == candidate.series_key
            and source_binding.map_ordinal == candidate.ordinal
            else None
        ),
    )
    official_map = candidate.official_map or "Unknown"
    opponent = next((team for team in candidate.team_keys if team.casefold() != target_team.casefold()), "Unknown")
    try:
        revision = recorded_context.maps.resolve(official_map, source_date=window.start.date(), patch_window_id=window.patch_window_id)
        registry = load_layout_registry(layout_path)
    except (OSError, ValueError) as error:
        cause = ("the app does not know this map in the chosen Meta Window. Check the Meta Window."
                 + _SAVE_KEY * bool(game_state.machine_read_rounds) if isinstance(error, UnknownMapRevision) else
                 "the app's own list of scoreboard layouts is missing or damaged. Install the app again, then run it again.")
        return unavailable(source_sha256, provenance_value, candidate.start_ms,
                           f"reviewed layout or map revision is unavailable: {error}", official_map, cause)
    requested = tuple(
        timestamp
        for timestamp in timestamps(game_state)
        if timestamp <= readable_end_ms
    )
    if not requested:
        requested = tuple(
            timestamp
            for timestamp in review_timestamps(candidate.start_ms, candidate.end_ms)
            if timestamp <= readable_end_ms
        )
        if not requested:
            return unavailable(source_sha256, provenance_value, candidate.start_ms,
                               "canonical reviewed live Round ownership is unavailable", official_map, _NO_ROUND_SHOWN)
        coverage: list[dict[str, Any]] = []
        try:
            visit_selective(
                source_path,
                DecodePlan.requested(timestamps_ms=requested),
                lambda frame: coverage.append(review_coverage(frame, registry)),
                source_id=source_sha256,
            )
            return VisionExtractionResult(
                (), (), compress_coverage(coverage), provenance_value,
                (Notice(NoticeKind.MAP, official_map, f"{NOT_LOOKED_AT} {_NO_ROUND_SHOWN}"),),
            )
        except (ContractError, OSError, RuntimeError, ValueError) as error:
            return unavailable(
                source_sha256,
                provenance_value,
                requested[0],
                f"Round ownership review decode failed closed: {error}",
                official_map,
                _VIDEO_UNREADABLE,
            )

    def adapter(name: str) -> Any:
        """A reader of this app, or one whose reviewed file the result names. Any other is not used."""
        reader = adapters.get(name)
        named = name in provenance_value["template_hashes"] or name in provenance_value["model_hashes"]
        return reader if named or reader is adapters.get(f"_builtin_{name}") else None

    rules = adapters.get("ability_rules")
    source_packages = {
        layout.package_id
        for layout in registry.layouts
        if source_sha256 in layout.source_sha256
    }
    ability_classifier = adapter("ability_classifier")
    if (
        ability_classifier is not None
        and (
            len(source_packages) != 1
            or not source_packages.issubset(adapters.get("ability_package_ids", set()))
        )
    ):
        ability_classifier = None
    accumulator = VisionAccumulator(
        ObservationContext(source_sha256, source_sha256, str(game_id), official_map, revision.revision_id, target_team, opponent),
        game_state,
        roster_rows,
        registry,
        provenance_value,
        adapter("killfeed_reader") if len(roster_rows) == 10 else None,
        adapter("objective_reader") if len(roster_rows) == 10 else None,
        ability_classifier,
        rules if isinstance(rules, AbilityRuleSet) else None,
        adapters.get("rail_bindings", default_bindings),
        window.patch_window_id,
    )
    prove = getattr(accumulator.killfeed_reader, "prove_text_recognition", None)
    if prove is not None:
        prove()
    backends: dict[str, None] = {}
    try:
        def visit(timestamps_ms, visitor):
            try:
                stats, _fps = visit_selective(source_path, DecodePlan.requested(timestamps_ms=timestamps_ms), visitor, source_id=source_sha256)
            except DecodeStopped as error:
                backends[error.backend] = None
                raise
            backends[stats.backend] = None

        visit(requested, accumulator.observe)
        accumulator.trace_kill_onsets(visit)
        return replace(accumulator.finish(), backends=tuple(backends))
    except (ContractError, OSError, RuntimeError, ValueError) as error:
        return replace(unavailable(source_sha256, provenance_value, requested[0],
                                   f"selective vision decode failed closed: {error}", official_map, _VIDEO_UNREADABLE),
                       backends=tuple(backends))


class UnnamedRows:
    """Find killfeed rows that stay on screen without readable names, so no kill is dropped in silence."""

    # Six rows fill the killfeed. A real row's color band takes most of its sixth; the game behind rarely matches that.
    ROWS, BAND = 6, (0.8, 1.05)
    MIN_MS = 1_000

    def __init__(self) -> None:
        self._samples: list[tuple[int, int, int, tuple[int, int]]] = []

    def observe(self, sample: KillfeedSample, pixels: Any, round_number: int, live_from_ms: int) -> None:
        shortest, longest = (share * pixels.shape[0] / self.ROWS for share in self.BAND)
        bands = sum(shortest <= end - start <= longest for start, end in _localized_row_crops(pixels, self.ROWS)[1])
        # Two teammates share one color, so a band of two colors is never theirs.
        read = sum(not row.teammates for row in sample.rows)
        self._samples.append((sample.timestamp_ms, bands, read, (round_number, live_from_ms)))

    def not_shown_until(self, timestamp_ms: int, live_from_ms: int) -> int:
        """The moment after the last picture that was read before this one, or else the start of the live footage.

        What this picture shows first can have come up at any time since then.
        """

        return max((now + 1 for now, *_row in self._samples if live_from_ms <= now < timestamp_ms), default=live_from_ms)

    def notices(self, official_map: str, named: Iterable[tuple[int, int]]) -> tuple[Notice, ...]:
        """Name each time with more bands than rows. `named` holds when each row that was ever read was on screen."""

        named = tuple(named)
        # The round, the first and last picture with the row, and the first moment it can have come up.
        spans: list[list[int]] = []
        last = None
        # The last picture of each stretch in which every band was read. In a later one, a band can be a new row, although
        # `named` takes it for an older one, whose exact end is not known.
        clear: dict[tuple[int, int], int] = {}
        for now, bands, read, stretch in self._samples:
            if bands <= read:
                clear[stretch] = now
            if bands <= max(read, sum(start <= now <= end for start, end in named)):
                last = None
                continue
            if last != stretch:
                since = min(self.not_shown_until(now, stretch[1]),
                            max(clear.get(stretch, stretch[1] - 1) + 1, now - KILLFEED_ROW_LIFE_MS))
                # A row that was out of sight for a moment is older than its return.
                if spans and spans[-1][0] == stretch[0] and stretch[1] <= spans[-1][3] and now - spans[-1][3] <= MAX_ROW_MS:
                    since = spans[-1][3]
                spans.append([stretch[0], now, now, since])
            last, spans[-1][2] = stretch, now
        rounds: dict[int, list[list[int]]] = {}
        for number, *span in spans:
            if span[1] - span[0] >= self.MIN_MS:
                rounds.setdefault(number, []).append(span)
        return tuple(
            Notice(NoticeKind.ROW_UNREAD, official_map, "what looks like a killfeed row could not be read "
                   f"from {', '.join(f'{clock_text(start)} to {clock_text(end)}' for start, end, _since in rows)}, "
                   "so a kill there may be missing", number, rows[0][2], rows[-1][1] + 1)
            for number, rows in sorted(rounds.items())
        )


class VisionAccumulator:
    """One streaming join over reviewed HUD lanes."""

    def __init__(
        self,
        context: ObservationContext,
        game_state: MapGameState,
        roster: tuple[RosterPlayer, ...],
        layout_registry: LayoutRegistry,
        provenance: Mapping[str, Any],
        killfeed_reader: KillfeedReader | None,
        objective_reader: ObjectiveReader | None,
        ability_classifier: Callable[[Any, IdentityBinding], Any] | None,
        ability_rules: AbilityRuleSet | None,
        rail_bindings: Mapping[int, IdentityBinding] | None,
        patch_window_id: str | None,
    ):
        self.context = context
        self.game_state = game_state
        self.roster = roster
        self.registry = layout_registry
        self.provenance = validate_provenance(provenance)
        self.killfeed_reader = killfeed_reader
        self.objective_reader = (
            objective_reader.for_patch(patch_window_id)
            if isinstance(objective_reader, _PackageObjectiveReader)
            else objective_reader
        )
        self.ability_classifier = ability_classifier
        self.ability_rules = ability_rules
        self.rail_bindings = rail_bindings
        self.patch_window_id = patch_window_id
        self.facts: list[DetectedFact] = []
        self.coverage: list[dict[str, Any]] = []
        self.killfeed = KillfeedTracker()
        self.unnamed_rows = UnnamedRows()
        self.look_back: KillfeedLookBack | None = None
        self.look_back_error: str | None = None
        # The first moment each row that the second look traced may have been on screen, by the first id of its kill.
        self.shown_from: dict[str, int] = {}
        self.objective = ObjectiveTracker()
        self.ability_samples: list[AbilityTimelineSample] = []
        self.first_timestamp_ms: int | None = None
        # The first sample of each stretch of live footage, by the start of that stretch.
        self.first_samples: dict[int, int] = {}
        self.last_timestamp_ms: int | None = None

    def observe(self, frame: Frame) -> None:
        if self.last_timestamp_ms is not None and frame.timestamp_ms < self.last_timestamp_ms:
            raise ContractError("vision frames must be ordered")
        self.last_timestamp_ms = frame.timestamp_ms
        if self.first_timestamp_ms is None:
            self.first_timestamp_ms = frame.timestamp_ms
        owner = round_at(self.game_state, frame.timestamp_ms)
        if owner is None:
            self._cover_all(frame, CoverageState.NON_LIVE, "no canonical live Round owner")
            return
        self.first_samples.setdefault(self._live_from(frame.timestamp_ms), frame.timestamp_ms)
        match = identify_layout(frame, registry=self.registry, coverage=CoverageState.VISIBLE)
        if match.layout is None:
            self._cover_all(frame, match.coverage, match.reason)
            return
        layout, round_id = match.layout, str(owner.number)

        regions = {region.name for region in layout.regions}
        if all((self.ability_classifier, self.ability_rules, self.rail_bindings, self.patch_window_id)) and all(
                f"side_rail:{slot}" in regions for slot in range(10)):
            read = read_ability_slots(frame, layout, self.rail_bindings, self.ability_classifier)
            self.ability_samples.append(AbilityTimelineSample(round_id, read))
            self._cover(frame, "side_rail", read.coverage, "reviewed side-rail ROI sampled", layout)
        else:
            self._cover(frame, "side_rail", CoverageState.UNREADABLE, NO_ABILITY_READER, layout)

        kill = (
            self.killfeed_reader.read(frame, layout, self.roster, round_id=round_id)
            if self.killfeed_reader
            else KillfeedSample(frame.source_id, frame.timestamp_ms, round_id, CoverageState.UNREADABLE, layout.layout_id, layout.layout_version, ())
        )
        reason = ("roster OCR unavailable" if not self.killfeed_reader else
                  "one or more localized killfeed rows could not be resolved" if getattr(kill, "incomplete", False) else
                  KILLFEED_UNREADABLE if kill.coverage == CoverageState.UNREADABLE else
                  "source-bound candidate killfeed ROI sampled" if layout.layout_version.startswith("candidate-") else
                  "reviewed killfeed ROI sampled")
        self._cover(frame, "killfeed", CoverageState.UNREADABLE if getattr(kill, "incomplete", False) else kill.coverage, reason, layout)
        self.facts.extend(self.killfeed.observe(kill))
        if self.killfeed_reader and kill.coverage == CoverageState.VISIBLE:
            self.unnamed_rows.observe(
                kill, killfeed_pixels(frame, layout), owner.number, self._live_from(frame.timestamp_ms)
            )

        objective = (
            self.objective_reader.read(frame, layout, self.roster, round_id=round_id)
            if self.objective_reader and "objective" in regions
            else ObjectiveSample(frame.source_id, frame.timestamp_ms, round_id, CoverageState.UNREADABLE, layout.layout_id, layout.layout_version, None, 0.0)
        )
        objective_reason = ("reviewed objective ROI sampled" if self.objective_reader and "objective" in regions else
                            NO_OBJECTIVE_REGION if "objective" not in regions else
                            NO_OBJECTIVE_READER)
        self._cover(frame, "objective", objective.coverage, objective_reason, layout)
        self.facts.extend(self.objective.observe(objective))

    def trace_kill_onsets(
        self, visit: Callable[[tuple[int, ...], Callable[[Frame], None]], object]
    ) -> None:
        """Take a second, denser look before each kill row and move it to its first frame.

        The look only refines times, so when it fails the kills already read stay as they are.
        """

        self._end_killfeed()
        look_back = KillfeedLookBack(
            {
                detection_id: seen
                for detection_id, seen in self.killfeed.sightings.items()
                if self._can_count(seen.read_ms) or self._can_count(seen.read_ms - LOOK_BACK_MS)
            },
            # Nothing before the first sample was read, so a kill there could not be told from a replay.
            live=lambda timestamp_ms: (
                timestamp_ms >= (self.first_timestamp_ms or 0)
                and round_at(self.game_state, timestamp_ms) is not None
            ),
            # The revived player can be killed again while the row of the revive still shows.
            rows_seen=(*self.killfeed.rows_seen, *(seen for seen in self.killfeed.teammate_rows if seen.revive)),
        )
        try:
            look_back.run(
                visit,
                lambda frame: identify_layout(
                    frame, registry=self.registry, coverage=CoverageState.VISIBLE
                ).layout,
            )
        except (ContractError, OSError, RuntimeError, ValueError) as error:
            self.look_back_error = str(error)
            return
        self.shown_from = look_back.shown_from()
        self.facts = list(look_back.apply(self.facts))
        self.look_back = look_back

    def _end_killfeed(self) -> None:
        """End the rows still on screen, and mark each kill whose row showed that the victim may come back.

        A failed text read makes the kill at once, and the sign can show after it, so this waits for the last sample.
        """

        self.facts.extend(self.killfeed.flush())
        returns = {detection_id for detection_id, seen in self.killfeed.sightings.items() if seen.comes_back}
        self.facts = [
            replace(fact, evidence=tuple(dict.fromkeys((*fact.evidence, MAY_COME_BACK))))
            if fact.detection_id in returns
            else fact
            for fact in self.facts
        ]

    def _live_from(self, timestamp_ms: int) -> int:
        return next(
            row.start_ms for row in self.game_state.broadcast_intervals if row.start_ms <= timestamp_ms < row.end_ms
        )

    def _already_shown(self) -> frozenset[str]:
        """Return the kills whose row was there in the first frames of their live footage."""

        return frozenset(
            detection_id
            for detection_id, seen in self.killfeed.sightings.items()
            if (self.look_back is None or seen.row.image is None)
            and seen.read_ms == self.first_samples[self._live_from(seen.read_ms)]
        ) | (self.look_back.already_shown() if self.look_back else frozenset())

    def _named_rows(self) -> tuple[tuple[int, int], ...]:
        """Return when each row that was ever read was on screen, also where its names were not readable."""

        starts = {id(seen): self.shown_from.get(key, seen.first_ms) for key, seen in self.killfeed.sightings.items()}
        rows = {id(seen): seen for seen in (*self.killfeed.rows_seen, *self.killfeed.sightings.values())}
        return tuple(
            (starts.get(key, seen.first_ms), max(seen.last_ms, seen.read_ms + KILLFEED_ROW_LIFE_MS))
            for key, seen in rows.items()
        )

    def _can_count(self, timestamp_ms: int) -> bool:
        owner = round_at(self.game_state, timestamp_ms)
        return owner is not None and in_kill_window(owner, timestamp_ms)

    def _not_shown_until(self, timestamp_ms: int) -> int:
        return self.unnamed_rows.not_shown_until(timestamp_ms, self._live_from(timestamp_ms))

    def _earliest(self, timestamp_ms: int, back_ms: int) -> int:
        """So long before this moment, but not before its live footage."""

        return max(timestamp_ms - back_ms, self._live_from(timestamp_ms))

    def _late_kills(self) -> tuple[Notice, ...]:
        """Name the counted kills that the second look had no picture for, so they keep the time of their first read."""

        rounds: dict[int, list[DetectedFact]] = {}
        for fact in self.facts if self.look_back else ():
            seen = self.killfeed.sightings.get(fact.detection_id)
            if seen is not None and seen.row.image is None:
                rounds.setdefault(round_at(self.game_state, fact.timestamp_ms).number, []).append(fact)
        return tuple(
            Notice(NoticeKind.KILL_TIME_LATE, self.context.official_map,
                   "the first moment of a killfeed row could not be found, "
                   f"so these times can be up to {LOOK_BACK_MS // 1_000} seconds late: "
                   + ", ".join(f"{fact.value.killer} killing {fact.value.victim} at {moment_text(fact.timestamp_ms)}"
                               for fact in kills),
                   number, min(self._earliest(fact.timestamp_ms, LOOK_BACK_MS) for fact in kills),
                   max(fact.timestamp_ms for fact in kills) + 1)
            for number, kills in sorted(rounds.items())
        )

    def _settle_kills(self) -> tuple[Notice, ...]:
        """Keep the kills of each Round, and name every other row that no counted kill explains."""

        self._end_killfeed()
        unproven = frozenset(
            detection_id
            for detection_id, seen in self.killfeed.sightings.items()
            if (self.look_back is None or seen.row.image is None)
            and seen.follows is not None
            and not seen.beside
        ) | (self.look_back.unproven() if self.look_back else frozenset())
        kept, left_out = settle_kills(
            self.facts,
            owner_at=lambda timestamp_ms: round_at(self.game_state, timestamp_ms),
            roster=self.roster,
            unproven=unproven,
            already_shown=self._already_shown(),
        )
        self.facts = list(kept)
        counted = {fact.detection_id for fact in kept}

        def times(row: LeftOutRow) -> tuple[int, int]:
            """From when to when the kill of this row can have happened."""

            key, shown_ms, pair = row.fact.detection_id, row.fact.timestamp_ms, _names(row.fact.value)
            if row.since_ms is not None:
                return row.since_ms, shown_ms + 1
            untraced = not any(value.startswith("look-back-onset:") for value in row.fact.evidence)
            # Its time is only a moment at which it was on screen, or the one at which it was first read.
            doubtful = key in counted or key in unproven
            back_ms = MAX_ROW_MS if doubtful else LOOK_BACK_MS if untraced else 0
            # A second kill of the same names comes after the counted one.
            earlier = (fact.timestamp_ms + 1 for fact in kept if isinstance(fact.value, CombatEvent)
                       and fact.timestamp_ms < shown_ms and _names(fact.value) == pair)
            # Where the look back ended without an answer, the kill can also be later, up to the picture it began at.
            later_ms = LOOK_BACK_MS if key in unproven and not untraced else 0
            return max(self._earliest(shown_ms, back_ms), max(earlier, default=0)), shown_ms + later_ms + 1

        return tuple(
            Notice(
                NoticeKind.ROW_LEFT_OUT,
                self.context.official_map,
                f"a killfeed row that shows {row.fact.value.killer} killing {row.fact.value.victim} at "
                f"{moment_text(row.fact.timestamp_ms)} was left out because {row.reason}"
                + (
                    f", so the kill happened at some moment between {moment_text(row.since_ms)} "
                    f"and {moment_text(row.fact.timestamp_ms)}"
                    if row.since_ms is not None
                    else ""
                ),
                row.round_number,
                *times(row),
            )
            for row in left_out
        ) + (
            (
                Notice(NoticeKind.MAP, self.context.official_map,
                       f"the second look at the killfeed failed ({self.look_back_error}), "
                       "so kill times are less exact: each is the first sampled frame that could be read"),
            )
            if self.look_back_error is not None
            else ()
        )

    def _kills_to_check(self) -> tuple[Notice, ...]:
        """Name the rows whose picture leaves open whether they are kills: a sign of a return, or two teammates."""

        returns = [
            Notice(
                NoticeKind.MAY_HAVE_COME_BACK,
                self.context.official_map,
                f"the row that shows {fact.value.killer} killing {fact.value.victim} at {moment_text(fact.timestamp_ms)} "
                f"has a sign that {fact.value.victim} may have come back. It is counted as a kill, so check whether it "
                "was one",
                round_at(self.game_state, fact.timestamp_ms).number,
                fact.timestamp_ms,
                fact.timestamp_ms + 1,
            )
            for fact in self.facts
            if MAY_COME_BACK in fact.evidence
        ]
        teammates: dict[tuple[int, str, str], Notice] = {}
        for seen in sorted(self.killfeed.teammate_rows, key=lambda seen: seen.first_ms):
            lasted_ms = seen.last_ms - seen.first_ms
            if seen.comes_back or lasted_ms < UnnamedRows.MIN_MS or not self._can_count(seen.first_ms):
                continue
            number = round_at(self.game_state, seen.first_ms).number
            killer, victim = seen.row.killer.player, seen.row.victim.player
            teammates.setdefault(
                (number, killer, victim),
                Notice(
                    NoticeKind.TEAMMATES_IN_ROW,
                    self.context.official_map,
                    f"a killfeed row shows two teammates, {killer} and {victim}, at {moment_text(seen.first_ms)}, without "
                    f"a sign that {killer} brought {victim} back. It is not counted, so check whether {killer} killed "
                    f"{victim}",
                    number,
                    self._not_shown_until(seen.first_ms),
                    seen.first_ms + 1,
                ),
            )
        return (*returns, *teammates.values())

    def finish(self) -> VisionExtractionResult:
        left_out, late = self._settle_kills(), self._late_kills()
        if self.ability_samples and self.ability_rules and self.patch_window_id:
            ability = reduce_ability_timeline(tuple(self.ability_samples), self.ability_rules, patch_window_id=self.patch_window_id)
            self.facts.extend((*ability.states, *ability.uses))
        facts = tuple(sorted(self.facts, key=lambda row: (row.timestamp_ms, row.detection_id)))
        observations = extract_observations(facts, context=self.context, game_state=self.game_state)
        unread = self._unread_killfeed()
        if not any(isinstance(row.value, CombatEvent) for row in observations):
            reason = self._no_kills(any(row.kind is NoticeKind.ROW_LEFT_OUT for row in left_out))
            # When nothing was looked at, the reason for the map says it for all its rounds.
            unread = (reason, *(() if NOT_LOOKED_AT in reason else unread))
        return VisionExtractionResult(
            facts,
            observations,
            compress_coverage(self.coverage),
            self.provenance,
            (
                *unread,
                *self.unnamed_rows.notices(self.context.official_map, self._named_rows()),
                *late,
                *left_out,
                *self._kills_to_check(),
            ),
        )

    def _no_kills(self, left_out: bool) -> Notice:
        """Say why this map has no kills at all."""

        live = [row for row in self.coverage if row["lane"] == "killfeed" and row["_scope"][0] is not None]
        if not self.killfeed_reader:
            cause = ("the ten players of this map are not known." + _SAVE_KEY * bool(self.game_state.machine_read_rounds)
                     if len(self.roster) != 10 else
                     "the part of the app that reads the killfeed is missing. Install the app again, then run it again.")
        elif not live:
            cause = _NO_ROUND_SHOWN
        elif all(row["layout_id"] is None for row in live):
            cause = ("the picture of this recording does not fit the scoreboard the app knows for it. Use the original full "
                     "picture at 1920 by 1080 or 1280 by 720, then run it again.")
        elif all(row["reason"] == KILLFEED_UNREADABLE for row in live if row["layout_id"]):
            cause = "text recognition failed on every picture of the killfeed. Run it again."
        else:
            return Notice(NoticeKind.MAP, self.context.official_map, f"{NO_KILLS} " + (
                "that can be counted. The rounds say which kills were left out, and why." if left_out else
                "in the killfeed, although the app looked at it. There may have been some."))
        return Notice(NoticeKind.MAP, self.context.official_map, f"{NOT_LOOKED_AT} {cause}")

    def _unread_killfeed(self) -> tuple[Notice, ...]:
        """Say which part of each Round had no text recognition, so it never reads as no kills."""

        sampled: dict[int, list[Mapping[str, Any]]] = {}
        for row in self.coverage:
            owner = round_at(self.game_state, row["timestamp_ms"]) if row["lane"] == "killfeed" else None
            if owner is not None:
                sampled.setdefault(owner.number, []).append(row)
        unknowns = []
        for number, rows in sorted(sampled.items()):
            failed = [row["timestamp_ms"] for row in rows if row["reason"] == KILLFEED_UNREADABLE]
            if failed:
                unknowns.append(Notice(
                    NoticeKind.TEXT_FAILED, self.context.official_map,
                    f"text recognition failed on {len(failed)} of {len(rows)} killfeed frames between "
                    f"{clock_text(min(failed))} and {clock_text(max(failed))}, so kills there may be missing", number,
                    self._not_shown_until(min(failed)), max(failed) + 1))
        return tuple(unknowns)

    def _cover_all(self, frame: Frame, state: CoverageState, reason: str) -> None:
        for lane in ("side_rail", "killfeed", "objective"):
            self._cover(frame, lane, state, reason)

    def _cover(self, frame: Frame, lane: str, state: CoverageState, reason: str, layout: Any = None) -> None:
        owner = round_at(self.game_state, frame.timestamp_ms)
        interval = next(((row.start_ms, row.end_ms) for row in owner.intervals
                         if row.start_ms <= frame.timestamp_ms < row.end_ms), None) if owner else None
        broadcast = next(((row.start_ms, row.end_ms) for row in self.game_state.broadcast_intervals
                          if row.start_ms <= frame.timestamp_ms < row.end_ms), None)
        self.coverage.append(
            {
                "timestamp_ms": frame.timestamp_ms,
                "end_ms": frame.timestamp_ms + 1,
                "lane": lane,
                "coverage": CoverageState(state).value,
                "reason": reason,
                "layout_id": layout.layout_id if layout else None,
                "layout_version": layout.layout_version if layout else None,
                "_scope": (owner.number if owner else None, interval, broadcast),
            }
        )


def clock_text(timestamp_ms: int) -> str:
    seconds = timestamp_ms // 1_000
    return f"{seconds // 3_600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def moment_text(timestamp_ms: int) -> str:
    """Return the time to the millisecond, so two events in one second stay apart."""

    return f"{clock_text(timestamp_ms)}.{timestamp_ms % 1_000:03d}"


def event_text(observation: ExtractedObservation) -> str:
    """Name one event by its kind, its time and who took part, so no two events read the same."""

    value = observation.value
    if isinstance(value, CombatEvent):
        who = f"{value.killer} killed {value.victim}"
    elif isinstance(value, TradeEvent):
        who = f"{value.trader} killed {value.traded_player}, who had killed {value.traded_victim}"
    else:
        parts = (getattr(part, "value", part) for part in vars(value).values())
        who = ", ".join(str(part) for part in parts if part is not None)
    return f"{observation.kind.value.replace('_', ' ')} at {moment_text(observation.start_ms)} ({who})"


def validate_provenance(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != PROVENANCE_KEYS:
        raise ContractError("vision provenance fields are incomplete")
    result = jsonable(dict(value))
    if type(result["reader_version"]) is not int or result["reader_version"] < 1:
        raise ContractError("vision provenance reader_version must be a positive number")
    for field in ("source_sha256", "layout_registry_hash"):
        if not is_sha256(result.get(field)):
            raise ContractError(f"vision provenance {field} must be a SHA-256")
    if not isinstance(result.get("contract_version"), str) or not result["contract_version"].strip():
        raise ContractError("vision provenance contract_version is required")
    for field in ("template_hashes", "model_hashes", "temporal_rule_versions"):
        rows = result.get(field)
        if not isinstance(rows, dict) or any(not isinstance(key, str) or not isinstance(item, str) or not key.strip() or not item.strip() for key, item in rows.items()):
            raise ContractError(f"vision provenance {field} must contain named values")
        if field != "temporal_rule_versions" and any(not is_sha256(item) for item in rows.values()):
            raise ContractError(f"vision provenance {field} values must be SHA-256")
    return result


def provenance(source_sha256: str, adapters: Mapping[str, Any], layout_path: Path) -> dict[str, Any]:
    ability_rules = adapters.get("ability_rules")
    rules = {"killfeed": KILLFEED_RULE_VERSION, "killfeed_window": KILLFEED_WINDOW_RULE_VERSION, "objective": OBJECTIVE_RULE_VERSION}
    if isinstance(ability_rules, AbilityRuleSet):
        rules["ability"] = ability_rules.rule_version
    hashes = lambda name: {str(key): str(value).lower() for key, value in dict(adapters.get(name, {})).items()}
    return validate_provenance(
        {
            "source_sha256": source_sha256,
            "contract_version": CONTRACT_VERSION,
            "reader_version": reader_version.READER_VERSION,
            "layout_registry_hash": file_sha256(layout_path),
            "template_hashes": hashes("template_hashes"),
            "model_hashes": hashes("model_hashes"),
            "temporal_rule_versions": rules,
        }
    )


def roster(
    competitive: Mapping[str, Any] | None,
    target_key: str | None,
    hud_player_order: tuple[str, ...] | None = None,
) -> tuple[tuple[RosterPlayer, ...], Mapping[int, IdentityBinding] | None]:
    compositions = competitive.get("compositions") if competitive else None
    if not isinstance(compositions, Mapping) or target_key not in compositions or len(compositions) != 2:
        return (), None
    rows, seen = [], set()
    team_order = (target_key, *sorted(key for key in compositions if key != target_key))
    for team in team_order:
        players = compositions[team]
        if not isinstance(players, Mapping) or len(players) != 5:
            return (), None
        role = TeamRole.TARGET if team == target_key else TeamRole.OPPONENT
        for player, agent in players.items():
            if not isinstance(player, str) or not isinstance(agent, str) or player.casefold() in seen:
                return (), None
            seen.add(player.casefold())
            rows.append(RosterPlayer(player, role, agent))
    if hud_player_order is None:
        return tuple(rows), None
    players_by_name = {
        player.casefold(): (team, player, agent)
        for team, team_players in compositions.items()
        for player, agent in team_players.items()
    }
    if (
        len(hud_player_order) != 10
        or {player.casefold() for player in hud_player_order} != set(players_by_name)
    ):
        return tuple(rows), None
    bindings = {}
    for global_slot, raw_player in enumerate(hud_player_order):
        team, player, agent = players_by_name[raw_player.casefold()]
        role = TeamRole.TARGET if team == target_key else TeamRole.OPPONENT
        bindings[global_slot] = IdentityBinding(
            role, f"{team}:{player.casefold()}", global_slot % 5, player, agent
        )
    return tuple(rows), bindings


def sampling_plan(windows: Iterable[tuple[int, int]], maximum: int = 4_000) -> dict[tuple[int, int], range]:
    """Sample times for each live window, at the smallest 100 ms multiple that fits the cap.

    Every window keeps at least its first sample, so more windows than `maximum` exceed the cap.
    """
    windows = tuple(dict.fromkeys(windows))
    longest = max((end - start for start, end in windows), default=0)
    step = 100
    while step < longest and sum(len(range(start, end, step)) for start, end in windows) > maximum:
        step += 100
    return {(start, end): range(start, end, step) for start, end in windows}


def timestamps(game_state: MapGameState, maximum: int = 4_000) -> tuple[int, ...]:
    plan = sampling_plan((
        (max(interval.start_ms, broadcast.start_ms), min(interval.end_ms, broadcast.end_ms))
        for round_ in game_state.sampled_rounds
        for interval in round_.intervals
        for broadcast in game_state.broadcast_intervals
        if interval.kind.value != "pause" and broadcast.state == BroadcastState.LIVE_OBSERVER_FEED
        and max(interval.start_ms, broadcast.start_ms) < min(interval.end_ms, broadcast.end_ms)
    ), maximum)
    return tuple(sorted({value for times in plan.values() for value in times}))


def review_timestamps(start_ms: int, end_ms: int, maximum: int = 64) -> tuple[int, ...]:
    if start_ms < 0 or end_ms <= start_ms or maximum < 1:
        return ()
    step = max(
        500,
        ((end_ms - start_ms + maximum - 1) // maximum + 499) // 500 * 500,
    )
    return tuple(range(start_ms, end_ms, step))[:maximum]


def review_coverage(frame: Frame, registry: LayoutRegistry) -> dict[str, Any]:
    match = identify_layout(frame, registry=registry, coverage=CoverageState.VISIBLE)
    return {
        "timestamp_ms": frame.timestamp_ms,
        "end_ms": frame.timestamp_ms + 1,
        "lane": "round_ownership",
        "coverage": match.coverage.value,
        "reason": (
            "source-bound frame decoded for Round ownership review; no gameplay fact was created"
            if match.layout is not None
            else match.reason
        ),
        "layout_id": match.layout.layout_id if match.layout is not None else None,
        "layout_version": (
            match.layout.layout_version if match.layout is not None else None
        ),
        "review_candidate": True,
    }


def unavailable(source_sha256: str, provenance_value: Mapping[str, Any], timestamp_ms: int, reason: str,
                official_map: str, cause: str) -> VisionExtractionResult:
    """Give a map without any reading: `reason` is for its coverage, `cause` tells a coach why it has no kills."""

    timestamp_ms = max(0, timestamp_ms)
    return VisionExtractionResult((), (), tuple({"timestamp_ms": timestamp_ms, "end_ms": timestamp_ms + 1, "lane": lane, "coverage": CoverageState.UNREADABLE.value, "reason": reason, "layout_id": None, "layout_version": None} for lane in ("side_rail", "killfeed", "objective")), provenance_value, (Notice(NoticeKind.MAP, official_map, f"{NOT_LOOKED_AT} {cause}"),))


def analysis_value(observation: ExtractedObservation) -> tuple[str, str, str, str | None, str | None] | None:
    value = observation.value
    if isinstance(value, CombatEvent):
        result = ("combat", f"{value.killer or 'unknown'}->{value.victim or 'unknown'}", value.killer_role, value.killer, None)
    elif isinstance(value, TradeEvent):
        result = ("combat", f"trade:{value.traded_victim or 'unknown'}", value.team_role, value.trader, None)
    elif isinstance(value, AbilityUse):
        result = ("utility", value.ability or "unknown ability", value.team_role, value.player, value.location)
    elif isinstance(value, AbilityState):
        result = ("ability_state", f"{value.ability or 'unknown ability'}:{value.state or 'unknown'}", value.team_role, value.player, None)
    elif isinstance(value, ObjectiveState):
        label = value.event.value if value.event else value.spike_state.value if value.spike_state else "unknown objective"
        result = ("objective", label, value.team_role, value.player, value.site)
    else:
        return None
    return None if result[2] == TeamRole.UNKNOWN else (result[0], result[1], result[2].value, result[3], result[4])


def detected_fact_dict(fact: DetectedFact) -> dict[str, Any]:
    return {
        "fact_id": fact.detection_id,
        "source_id": fact.source_id,
        "timestamp_ms": fact.timestamp_ms,
        "end_ms": fact.end_ms,
        "kind": fact.kind.value,
        "value": jsonable(asdict(fact.value)),
        "detector": fact.detector.key,
        "confidence": fact.confidence,
        "channel": fact.channel,
        "evidence": list(fact.evidence),
        "conflicts": list(fact.conflicts),
        "supporting_detection_ids": list(fact.supporting_detection_ids),
        "coverage": fact.coverage.value,
        "layout_id": fact.layout_id,
        "layout_version": fact.layout_version,
        "rule_version": fact.rule_version,
        "identity": jsonable(asdict(fact.identity)) if fact.identity else None,
        "region": fact.region,
    }


def evidence_payload(evidence: Iterable[str]) -> dict[str, str]:
    fields = {"clip-sha256:": "clip_sha256", "crop-sha256:": "crop_sha256", "before-crop-sha256:": "before_crop_sha256", "after-crop-sha256:": "after_crop_sha256"}
    return {
        field: digest
        for value in evidence
        for prefix, field in fields.items()
        if value.startswith(prefix)
        and is_sha256(digest := value.removeprefix(prefix))
    }


def stable_digest(value: Any) -> str:
    encoded = value.encode() if isinstance(value, str) else json.dumps(jsonable(value), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    return value


def _names(value: CombatEvent) -> tuple[str, str]:
    return value.killer.casefold(), value.victim.casefold()


def round_at(game_state: MapGameState, timestamp_ms: int):
    if not any(row.start_ms <= timestamp_ms < row.end_ms and row.state == BroadcastState.LIVE_OBSERVER_FEED for row in game_state.broadcast_intervals):
        return None
    return next((round_ for round_ in game_state.sampled_rounds if any(row.start_ms <= timestamp_ms < row.end_ms and row.kind.value != "pause" for row in round_.intervals)), None)


def compress_coverage(rows: Iterable[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    compressed, latest = [], {}
    for value in sorted(rows, key=lambda row: (int(row["timestamp_ms"]), str(row["lane"]))):
        row, lane = dict(value), str(value["lane"])
        previous = latest.get(lane)
        signature = lambda item: tuple(item.get(key) for key in ("coverage", "reason", "layout_id", "layout_version", "_scope"))
        if (
            previous is not None
            and not row.get("review_candidate")
            and not previous.get("review_candidate")
            # shortcut: cadence above 120 ms stays separate, upgrade when cadence is recorded.
            and row["timestamp_ms"] - previous["end_ms"] <= 119
            and signature(row) == signature(previous)
        ):
            previous["end_ms"] = row["end_ms"]
        else:
            compressed.append(row)
            latest[lane] = row
    for row in compressed:
        row.pop("_scope", None)
    return tuple(sorted(compressed, key=lambda row: (row["timestamp_ms"], row["lane"])))
