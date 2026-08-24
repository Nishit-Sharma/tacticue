from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from ..artifacts import file_sha256, is_sha256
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
from .broadcast_signals import BroadcastState
from .contract import CONTRACT_VERSION, ContractError, CoverageState, Frame
from .decode import DecodePlan, visit_selective
from .killfeed import KILLFEED_RULE_VERSION, KillfeedReader, KillfeedSample, KillfeedTracker, RosterPlayer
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
        "contract_hash",
        "layout_registry_hash",
        "detector_hashes",
        "template_hashes",
        "model_hashes",
        "temporal_rule_versions",
    }
)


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
        "template_hashes": {
            "killfeed_reader": file_sha256(root / "wayfinder/extraction/killfeed.py")
        },
        "model_hashes": {},
    }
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
    objective_templates: dict[str, list[tuple[Any, SpikeState, float, bool | None]]] = {}
    for raw in manifest["assets"]:
        if not isinstance(raw, Mapping) or not {
            "kind",
            "name",
            "relative_path",
            "sha256",
            "review_status",
        }.issubset(raw):
            raise ValueError("vision runtime asset fields are invalid")
        if raw.get("review_status") != "reviewed" or not all(
            isinstance(raw.get(name), str) and raw[name].strip()
            for name in ("name", "relative_path", "sha256")
        ):
            raise ValueError("vision runtime assets must be explicitly reviewed")
        digest = raw["sha256"]
        if not is_sha256(digest):
            raise ValueError("vision runtime asset hash is invalid")
        path = (cache / raw["relative_path"]).resolve()
        if cache not in path.parents or not path.is_file() or file_sha256(path) != digest:
            raise ValueError(f"vision runtime asset hash does not match: {raw['name']}")
        kind = raw.get("kind")
        if kind == "ability_rules":
            if set(raw) != {"kind", "name", "relative_path", "sha256", "review_status"}:
                raise ValueError("ability-rule runtime asset fields are invalid")
            if "ability_rules" in adapters:
                raise ValueError("vision runtime manifest contains duplicate ability rules")
            adapters["ability_rules"] = _load_ability_rules(path)
            adapters["template_hashes"]["ability_rules"] = digest
        elif kind == "objective_template":
            if set(raw) != {
                "kind", "name", "relative_path", "sha256", "review_status",
                "package_id", "state", "threshold", "terminal",
            }:
                raise ValueError("objective-template runtime asset fields are invalid")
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
            objective_templates.setdefault(raw["package_id"], []).append(
                (pixels, state, threshold, raw["terminal"])
            )
        elif kind == "ability_classifier":
            if set(raw) != {
                "kind", "name", "relative_path", "sha256", "review_status",
                "package_id", "input_shape", "input_mean", "input_std", "classes",
                "min_confidence",
            }:
                raise ValueError("ability-classifier runtime asset fields are invalid")
            if "ability_classifier" in adapters:
                raise ValueError("vision runtime manifest contains duplicate ability classifier")
            adapters["ability_classifier"] = _ReviewedTorchAbilityClassifier(path, raw)
            adapters["ability_package_id"] = raw["package_id"]
            adapters["model_hashes"]["ability_classifier"] = digest
        else:
            raise ValueError(f"unsupported vision runtime asset: {kind}")
    if objective_templates:
        adapters["objective_reader"] = _PackageObjectiveReader(objective_templates)
        adapters["template_hashes"]["objective_reader"] = stable_digest(
            sorted(raw["sha256"] for raw in manifest["assets"] if raw.get("kind") == "objective_template")
        )
    return adapters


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
    def __init__(self, templates):
        self.readers = {
            package: ObjectiveReader(indicator=_ObjectiveTemplateIndicator(rows))
            for package, rows in templates.items()
        }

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
    def __init__(self, checkpoint: Path, asset: Mapping[str, Any]):
        try:
            import torch

            shape = asset["input_shape"]
            mean = asset["input_mean"]
            std = asset["input_std"]
            classes = asset["classes"]
            min_confidence = asset["min_confidence"]
            if (
                not isinstance(asset.get("package_id"), str)
                or not asset["package_id"].strip()
                or not isinstance(shape, list)
                or len(shape) != 4
                or shape[0] != 1
                or shape[1] != 3
                or any(isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in shape)
                or any(
                    not isinstance(values, list)
                    or len(values) != 3
                    or any(
                        isinstance(item, bool)
                        or not isinstance(item, (int, float))
                        or not math.isfinite(item)
                        or (values is std and item <= 0)
                        for item in values
                    )
                    for values in (mean, std)
                )
                or not isinstance(classes, list)
                or len(classes) < 2
                or isinstance(min_confidence, bool)
                or not isinstance(min_confidence, (int, float))
                or not 0 <= min_confidence <= 1
            ):
                raise TypeError("invalid classifier metadata")
            checked = []
            for row in classes:
                if not isinstance(row, Mapping) or set(row) != {
                    "agent", "life_state", "abilities"
                }:
                    raise TypeError("invalid class metadata")
                life = LifeState(row["life_state"])
                abilities = row["abilities"]
                if (
                    not isinstance(row["agent"], str)
                    or not row["agent"].strip()
                    or not isinstance(abilities, list)
                    or (life == LifeState.ALIVE) != bool(abilities)
                ):
                    raise TypeError("invalid class semantics")
                checked_abilities = []
                for ability in abilities:
                    if not isinstance(ability, Mapping) or set(ability) != {
                        "ability", "state", "available", "charges"
                    }:
                        raise TypeError("invalid ability class semantics")
                    if (
                        not isinstance(ability["ability"], str)
                        or not ability["ability"].strip()
                        or (
                            ability["state"] is not None
                            and (
                                not isinstance(ability["state"], str)
                                or not ability["state"].strip()
                            )
                        )
                        or (
                            ability["available"] is not None
                            and not isinstance(ability["available"], bool)
                        )
                        or (
                            ability["charges"] is not None
                            and (
                                isinstance(ability["charges"], bool)
                                or not isinstance(ability["charges"], int)
                                or ability["charges"] < 0
                            )
                        )
                        or all(
                            ability[name] is None
                            for name in ("state", "available", "charges")
                        )
                    ):
                        raise TypeError("invalid ability class semantics")
                    checked_abilities.append(dict(ability))
                names = [ability["ability"].casefold() for ability in checked_abilities]
                if len(names) != len(set(names)):
                    raise TypeError("ability class names must be unique")
                checked.append({**dict(row), "abilities": checked_abilities})
            self.model = torch.jit.load(str(checkpoint), map_location="cpu")
            self.model.eval()
            self.shape = tuple(shape)
            self.classes = tuple(checked)
            self.min_confidence = float(min_confidence)
            self.mean = torch.tensor(mean, dtype=torch.float32).reshape(1, 3, 1, 1)
            self.std = torch.tensor(std, dtype=torch.float32).reshape(1, 3, 1, 1)
            self.torch = torch
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
            raise ValueError("reviewed ability classifier is unavailable or invalid") from error

    def __call__(self, crop, binding):
        import cv2
        import numpy as np

        height, width = self.shape[2:]
        pixels = cv2.cvtColor(cv2.resize(crop.pixels, (width, height)), cv2.COLOR_BGR2RGB)
        tensor = self.torch.from_numpy(np.asarray(pixels).transpose(2, 0, 1).copy()).float().div(255).unsqueeze(0)
        tensor = (tensor - self.mean) / self.std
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


@dataclass(frozen=True)
class VisionExtractionResult:
    facts: tuple[DetectedFact, ...]
    observations: tuple[ExtractedObservation, ...]
    coverage: tuple[Mapping[str, Any], ...]
    provenance: Mapping[str, Any]

    def __post_init__(self) -> None:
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
    candidate: Any,
    game_state: MapGameState,
    game_id: int,
    target_team: str,
    meta_window_id: str,
    recorded_context: Any,
    adapters: Mapping[str, Any],
) -> VisionExtractionResult:
    root = Path(__file__).resolve().parents[2]
    provenance_value = provenance(root, source_sha256, adapters)
    window = recorded_context.resolve_window(meta_window_id)
    roster_rows, default_bindings = roster(
        recorded_context.map_game_context(candidate.series_key, candidate.ordinal),
        recorded_context.metadata.resolve_team(target_team),
    )
    official_map = candidate.official_map or "Unknown"
    opponent = next((team for team in candidate.team_keys if team.casefold() != target_team.casefold()), "Unknown")
    try:
        revision = recorded_context.maps.resolve(official_map, source_date=window.start.date(), patch_window_id=window.patch_window_id)
        registry = load_layout_registry(root / "data/vision/layouts.json")
    except (OSError, ValueError) as error:
        return unavailable(source_sha256, provenance_value, candidate.start_ms, f"reviewed layout or map revision is unavailable: {error}")
    requested = timestamps(game_state)
    if not requested:
        return unavailable(source_sha256, provenance_value, candidate.start_ms, "canonical reviewed live Round ownership is unavailable")

    def adapter(name: str) -> Any:
        hashes = {**provenance_value["template_hashes"], **provenance_value["model_hashes"]}
        return adapters.get(name) if name in hashes else None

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
            or adapters.get("ability_package_id") not in source_packages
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
    try:
        visit_selective(source_path, DecodePlan.requested(timestamps_ms=requested), accumulator.observe, source_id=source_sha256)
        return accumulator.finish()
    except (ContractError, OSError, RuntimeError, ValueError) as error:
        return unavailable(source_sha256, provenance_value, requested[0], f"selective vision decode failed closed: {error}")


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
        self.objective_reader = objective_reader
        self.ability_classifier = ability_classifier
        self.ability_rules = ability_rules
        self.rail_bindings = rail_bindings
        self.patch_window_id = patch_window_id
        self.facts: list[DetectedFact] = []
        self.coverage: list[dict[str, Any]] = []
        self.killfeed = KillfeedTracker()
        self.objective = ObjectiveTracker()
        self.ability_samples: list[AbilityTimelineSample] = []
        self.last_timestamp_ms: int | None = None

    def observe(self, frame: Frame) -> None:
        if self.last_timestamp_ms is not None and frame.timestamp_ms < self.last_timestamp_ms:
            raise ContractError("vision frames must be ordered")
        self.last_timestamp_ms = frame.timestamp_ms
        owner = round_at(self.game_state, frame.timestamp_ms)
        if owner is None:
            self._cover_all(frame, CoverageState.NON_LIVE, "no canonical live Round owner")
            return
        match = identify_layout(frame, registry=self.registry, coverage=CoverageState.VISIBLE)
        if match.layout is None:
            self._cover_all(frame, match.coverage, match.reason)
            return
        layout, round_id = match.layout, str(owner.number)

        if all((self.ability_classifier, self.ability_rules, self.rail_bindings, self.patch_window_id)):
            read = read_ability_slots(frame, layout, self.rail_bindings, self.ability_classifier)
            self.ability_samples.append(AbilityTimelineSample(round_id, read))
            self._cover(frame, "side_rail", read.coverage, "reviewed side-rail ROI sampled", layout)
        else:
            self._cover(frame, "side_rail", CoverageState.UNREADABLE, "reviewed ability assets unavailable", layout)

        kill = (
            self.killfeed_reader.read(frame, layout, self.roster, round_id=round_id)
            if self.killfeed_reader
            else KillfeedSample(frame.source_id, frame.timestamp_ms, round_id, CoverageState.UNREADABLE, layout.layout_id, layout.layout_version, ())
        )
        self._cover(frame, "killfeed", kill.coverage, "reviewed killfeed ROI sampled" if self.killfeed_reader else "roster OCR unavailable", layout)
        self.facts.extend(self.killfeed.observe(kill))

        objective = (
            self.objective_reader.read(frame, layout, self.roster, round_id=round_id)
            if self.objective_reader
            else ObjectiveSample(frame.source_id, frame.timestamp_ms, round_id, CoverageState.UNREADABLE, layout.layout_id, layout.layout_version, None, 0.0)
        )
        self._cover(frame, "objective", objective.coverage, "reviewed objective ROI sampled" if self.objective_reader else "reviewed objective assets unavailable", layout)
        self.facts.extend(self.objective.observe(objective))

    def finish(self) -> VisionExtractionResult:
        self.facts.extend(self.killfeed.flush())
        if self.ability_samples and self.ability_rules and self.patch_window_id:
            ability = reduce_ability_timeline(tuple(self.ability_samples), self.ability_rules, patch_window_id=self.patch_window_id)
            self.facts.extend((*ability.states, *ability.uses))
        facts = tuple(sorted(self.facts, key=lambda row: (row.timestamp_ms, row.detection_id)))
        return VisionExtractionResult(
            facts,
            extract_observations(facts, context=self.context, game_state=self.game_state),
            compress_coverage(self.coverage),
            self.provenance,
        )

    def _cover_all(self, frame: Frame, state: CoverageState, reason: str) -> None:
        for lane in ("side_rail", "killfeed", "objective"):
            self._cover(frame, lane, state, reason)

    def _cover(self, frame: Frame, lane: str, state: CoverageState, reason: str, layout: Any = None) -> None:
        self.coverage.append(
            {
                "timestamp_ms": frame.timestamp_ms,
                "end_ms": frame.timestamp_ms + 1,
                "lane": lane,
                "coverage": CoverageState(state).value,
                "reason": reason,
                "layout_id": layout.layout_id if layout else None,
                "layout_version": layout.layout_version if layout else None,
            }
        )


def validate_provenance(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != PROVENANCE_KEYS:
        raise ContractError("vision provenance fields are incomplete")
    result = jsonable(dict(value))
    for field in ("source_sha256", "contract_hash", "layout_registry_hash"):
        if not is_sha256(result.get(field)):
            raise ContractError(f"vision provenance {field} must be a SHA-256")
    if not isinstance(result.get("contract_version"), str) or not result["contract_version"].strip():
        raise ContractError("vision provenance contract_version is required")
    for field in ("detector_hashes", "template_hashes", "model_hashes", "temporal_rule_versions"):
        rows = result.get(field)
        if not isinstance(rows, dict) or any(not isinstance(key, str) or not isinstance(item, str) or not key.strip() or not item.strip() for key, item in rows.items()):
            raise ContractError(f"vision provenance {field} must contain named values")
        if field != "temporal_rule_versions" and any(not is_sha256(item) for item in rows.values()):
            raise ContractError(f"vision provenance {field} values must be SHA-256")
    return result


def provenance(root: Path, source_sha256: str, adapters: Mapping[str, Any]) -> dict[str, Any]:
    ability_rules = adapters.get("ability_rules")
    rules = {"killfeed": KILLFEED_RULE_VERSION, "objective": OBJECTIVE_RULE_VERSION}
    if isinstance(ability_rules, AbilityRuleSet):
        rules["ability"] = ability_rules.rule_version
    hashes = lambda name: {str(key): str(value).lower() for key, value in dict(adapters.get(name, {})).items()}
    return validate_provenance(
        {
            "source_sha256": source_sha256,
            "contract_version": CONTRACT_VERSION,
            "contract_hash": file_sha256(root / "wayfinder/extraction/contract.py"),
            "layout_registry_hash": file_sha256(root / "data/vision/layouts.json"),
            "detector_hashes": {name: file_sha256(root / f"wayfinder/extraction/{name}.py") for name in ("abilities", "killfeed", "objective", "observations")},
            "template_hashes": hashes("template_hashes"),
            "model_hashes": hashes("model_hashes"),
            "temporal_rule_versions": rules,
        }
    )


def roster(competitive: Mapping[str, Any] | None, target_key: str | None) -> tuple[tuple[RosterPlayer, ...], Mapping[int, IdentityBinding] | None]:
    compositions = competitive.get("compositions") if competitive else None
    if not isinstance(compositions, Mapping) or target_key not in compositions or len(compositions) != 2:
        return (), None
    rows, bindings, seen = [], {}, set()
    for team_index, team in enumerate((target_key, *sorted(key for key in compositions if key != target_key))):
        players = compositions[team]
        if not isinstance(players, Mapping) or len(players) != 5:
            return (), None
        role = TeamRole.TARGET if team_index == 0 else TeamRole.OPPONENT
        for slot, (player, agent) in enumerate(players.items()):
            if not isinstance(player, str) or not isinstance(agent, str) or player.casefold() in seen:
                return (), None
            seen.add(player.casefold())
            rows.append(RosterPlayer(player, role, agent))
            bindings[team_index * 5 + slot] = IdentityBinding(role, f"{team}:{player.casefold()}", slot, player, agent)
    return tuple(rows), bindings


def timestamps(game_state: MapGameState, maximum: int = 4_000) -> tuple[int, ...]:
    windows = [
        (max(interval.start_ms, broadcast.start_ms), min(interval.end_ms, broadcast.end_ms))
        for round_ in game_state.ready_rounds
        for interval in round_.intervals
        for broadcast in game_state.broadcast_intervals
        if interval.kind.value != "pause" and broadcast.state == BroadcastState.LIVE_OBSERVER_FEED
        and max(interval.start_ms, broadcast.start_ms) < min(interval.end_ms, broadcast.end_ms)
    ]
    duration = sum(end - start for start, end in windows)
    step = max(500, ((duration // maximum + 499) // 500) * 500) if duration else 500
    return tuple(sorted({value for start, end in windows for value in range(start, end, step)})[:maximum])


def unavailable(source_sha256: str, provenance_value: Mapping[str, Any], timestamp_ms: int, reason: str) -> VisionExtractionResult:
    timestamp_ms = max(0, timestamp_ms)
    return VisionExtractionResult((), (), tuple({"timestamp_ms": timestamp_ms, "end_ms": timestamp_ms + 1, "lane": lane, "coverage": CoverageState.UNREADABLE.value, "reason": reason, "layout_id": None, "layout_version": None} for lane in ("side_rail", "killfeed", "objective")), provenance_value)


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


def round_at(game_state: MapGameState, timestamp_ms: int):
    if not any(row.start_ms <= timestamp_ms < row.end_ms and row.state == BroadcastState.LIVE_OBSERVER_FEED for row in game_state.broadcast_intervals):
        return None
    return next((round_ for round_ in game_state.ready_rounds if any(row.start_ms <= timestamp_ms < row.end_ms and row.kind.value != "pause" for row in round_.intervals)), None)


def compress_coverage(rows: Iterable[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    compressed, latest = [], {}
    for value in sorted(rows, key=lambda row: (int(row["timestamp_ms"]), str(row["lane"]))):
        row, lane = dict(value), str(value["lane"])
        previous = latest.get(lane)
        signature = lambda item: tuple(item.get(key) for key in ("coverage", "reason", "layout_id", "layout_version"))
        if previous is not None and signature(row) == signature(previous):
            previous["end_ms"] = row["end_ms"]
        else:
            compressed.append(row)
            latest[lane] = row
    return tuple(sorted(compressed, key=lambda row: (row["timestamp_ms"], row["lane"])))
