from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from ..artifacts import file_sha256
from ..rounds import MapGameState
from .abilities import AbilityRuleSet, AbilityTimelineSample, read_ability_slots, reduce_ability_timeline
from .broadcast_signals import BroadcastState
from .contract import CONTRACT_VERSION, ContractError, CoverageState, Frame
from .decode import DecodePlan, visit_selective
from .killfeed import KILLFEED_RULE_VERSION, KillfeedReader, KillfeedSample, KillfeedTracker, RosterPlayer
from .layouts import LayoutRegistry, identify_layout, load_layout_registry
from .objective import OBJECTIVE_RULE_VERSION, ObjectiveReader, ObjectiveSample, ObjectiveTracker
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
    accumulator = VisionAccumulator(
        ObservationContext(source_sha256, source_sha256, str(game_id), official_map, revision.revision_id, target_team, opponent),
        game_state,
        roster_rows,
        registry,
        provenance_value,
        adapter("killfeed_reader") if len(roster_rows) == 10 else None,
        adapter("objective_reader") if len(roster_rows) == 10 else None,
        adapter("ability_classifier"),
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
        if not _sha256(result.get(field)):
            raise ContractError(f"vision provenance {field} must be a SHA-256")
    if not isinstance(result.get("contract_version"), str) or not result["contract_version"].strip():
        raise ContractError("vision provenance contract_version is required")
    for field in ("detector_hashes", "template_hashes", "model_hashes", "temporal_rule_versions"):
        rows = result.get(field)
        if not isinstance(rows, dict) or any(not isinstance(key, str) or not isinstance(item, str) or not key.strip() or not item.strip() for key, item in rows.items()):
            raise ContractError(f"vision provenance {field} must contain named values")
        if field != "temporal_rule_versions" and any(not _sha256(item) for item in rows.values()):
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
        and _sha256(digest := value.removeprefix(prefix))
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


def _sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)
