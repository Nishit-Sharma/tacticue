from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from enum import Enum
from typing import Callable, Mapping, Tuple

from .contract import ContractError, CoverageState, Frame
from .layouts import Crop, LayoutProfile, crop_region
from .observations import (
    AbilityState,
    AbilityUse,
    DetectedFact,
    DetectorVersion,
    IdentityBinding,
    ObservationKind,
    TeamRole,
    VisionCapability,
    VisionCapabilityName,
    VisionCapabilityStatus,
)


DEFAULT_ABILITY_DETECTOR = DetectorVersion("ability-side-rail", "1.0")


class LifeState(str, Enum):
    ALIVE = "alive"
    DEAD = "dead"
    REVIVED = "revived"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class AbilityReading:
    value: AbilityState
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.value, AbilityState):
            raise ContractError("ability reading requires an AbilityState")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not 0 <= self.confidence <= 1
        ):
            raise ContractError("ability reading confidence must be in [0, 1]")


@dataclass(frozen=True)
class AbilitySlotReading:
    player: str | None
    agent: str | None
    life_state: LifeState
    abilities: Tuple[AbilityReading, ...]

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "life_state", LifeState(self.life_state))
        except (TypeError, ValueError) as error:
            raise ContractError(f"unknown player life state: {self.life_state}") from error
        if any(
            value is not None and (not isinstance(value, str) or not value.strip())
            for value in (self.player, self.agent)
        ):
            raise ContractError("slot identity must be text or None")
        if not isinstance(self.abilities, tuple) or not all(
            isinstance(value, AbilityReading) for value in self.abilities
        ):
            raise ContractError("slot abilities must be AbilityReading values")
        names = [
            value.value.ability.casefold()
            for value in self.abilities
            if value.value.ability is not None
        ]
        if len(names) != len(self.abilities) or len(names) != len(set(names)):
            raise ContractError("slot abilities must be named and unique")
        if self.life_state != LifeState.ALIVE and self.abilities:
            raise ContractError("non-alive slots cannot report abilities")


@dataclass(frozen=True)
class AbilityAbstention:
    coverage: CoverageState
    reason: str
    global_slot: int | None = None
    roster_id: str | None = None
    ability: str | None = None

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "coverage", CoverageState(self.coverage))
        except (TypeError, ValueError) as error:
            raise ContractError(f"unknown abstention coverage: {self.coverage}") from error
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ContractError("ability abstention requires a reason")
        if self.global_slot is not None and (
            isinstance(self.global_slot, bool)
            or not isinstance(self.global_slot, int)
            or not 0 <= self.global_slot < 10
        ):
            raise ContractError("ability abstention slot must be between 0 and 9")


@dataclass(frozen=True)
class AbilityReadResult:
    source_id: str
    timestamp_ms: int
    coverage: CoverageState
    layout_id: str | None
    layout_version: str | None
    facts: Tuple[DetectedFact, ...]
    abstentions: Tuple[AbilityAbstention, ...]
    life_states: Tuple[Tuple[str, LifeState], ...]

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "coverage", CoverageState(self.coverage))
            lives = tuple((key, LifeState(value)) for key, value in self.life_states)
            object.__setattr__(self, "life_states", lives)
        except (TypeError, ValueError) as error:
            raise ContractError("ability result contains an unknown enum") from error
        if (
            not isinstance(self.source_id, str)
            or not self.source_id.strip()
            or isinstance(self.timestamp_ms, bool)
            or not isinstance(self.timestamp_ms, int)
            or self.timestamp_ms < 0
        ):
            raise ContractError("ability result requires source and non-negative time")
        if (self.layout_id is None) != (self.layout_version is None):
            raise ContractError("ability result layout id and version must be paired")
        if self.coverage == CoverageState.VISIBLE and self.layout_id is None:
            raise ContractError("visible ability coverage requires a reviewed layout")
        if any(
            not isinstance(fact, DetectedFact)
            or fact.source_id != self.source_id
            or fact.timestamp_ms != self.timestamp_ms
            or fact.kind != ObservationKind.ABILITY_STATE
            or fact.coverage != CoverageState.VISIBLE
            or fact.identity is None
            or not isinstance(fact.value, AbilityState)
            or fact.value.player is None
            or fact.value.agent is None
            or fact.value.ability is None
            or (fact.layout_id, fact.layout_version)
            != (self.layout_id, self.layout_version)
            for fact in self.facts
        ):
            raise ContractError("ability result contains a fact outside its frame")
        if not all(isinstance(value, AbilityAbstention) for value in self.abstentions):
            raise ContractError("ability result abstentions must be validated")
        roster_ids = [key for key, _ in self.life_states]
        if len(roster_ids) != len(set(roster_ids)) or any(
            not isinstance(key, str) or not key.strip() for key in roster_ids
        ):
            raise ContractError("ability life-state roster ids must be unique")


@dataclass(frozen=True)
class AbilityTimelineSample:
    round_id: str | None
    reading: AbilityReadResult


@dataclass(frozen=True)
class AbilityTransitionRule:
    agent: str
    ability: str
    max_charges: int
    rechargeable: bool = False
    hud_slot: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.agent, str)
            or not self.agent.strip()
            or not isinstance(self.ability, str)
            or not self.ability.strip()
            or isinstance(self.max_charges, bool)
            or not isinstance(self.max_charges, int)
            or self.max_charges <= 0
            or not isinstance(self.rechargeable, bool)
            or self.hud_slot not in {None, "C", "Q", "E", "X"}
        ):
            raise ContractError("ability rule requires agent, ability, and max charges")


@dataclass(frozen=True)
class AbilityRuleSet:
    patch_window_id: str
    rule_version: str
    rules: Tuple[AbilityTransitionRule, ...]
    complete_agent_coverage: bool = False
    coverage_reason: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.patch_window_id, str)
            or not self.patch_window_id.strip()
            or not isinstance(self.rule_version, str)
            or not self.rule_version.strip()
            or not self.rules
            or not all(isinstance(rule, AbilityTransitionRule) for rule in self.rules)
        ):
            raise ContractError("ability rules must be versioned, non-empty, and unique")
        keys = [(rule.agent.casefold(), rule.ability.casefold()) for rule in self.rules]
        if len(keys) != len(set(keys)):
            raise ContractError("ability rules must be versioned, non-empty, and unique")
        slot_keys = [
            (rule.agent.casefold(), rule.hud_slot)
            for rule in self.rules
            if rule.hud_slot is not None
        ]
        if len(slot_keys) != len(set(slot_keys)):
            raise ContractError("ability rules cannot reuse one HUD slot for an agent")
        if not self.complete_agent_coverage and not self.coverage_reason:
            raise ContractError("incomplete ability coverage requires a reason")

    def rule_for(self, value: AbilityState) -> AbilityTransitionRule | None:
        if value.agent is None or value.ability is None:
            return None
        key = (value.agent.casefold(), value.ability.casefold())
        return next(
            (
                rule
                for rule in self.rules
                if (rule.agent.casefold(), rule.ability.casefold()) == key
            ),
            None,
        )


@dataclass(frozen=True)
class AbilityReduction:
    states: Tuple[DetectedFact, ...]
    uses: Tuple[DetectedFact, ...]
    abstentions: Tuple[AbilityAbstention, ...]


def read_ability_charge_dots(pixels, *, side: str) -> Tuple[int, int, int]:
    """Count source-HUD charge dots for candidate review; zero is not Ground Truth."""

    if side not in {"left", "right"}:
        raise ContractError("ability rail side must be left or right")
    try:
        import cv2
        import numpy as np

        image = np.asarray(pixels, dtype=np.uint8)
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
            raise ContractError("ability rail pixels must be a non-empty color image")
        height, width = image.shape[:2]
        maximum, minimum = image.max(axis=2), image.min(axis=2)
        white = ((maximum > 190) & (maximum - minimum < 55)).astype(np.uint8)
        centers = (0.20, 0.32, 0.43) if side == "left" else (0.54, 0.66, 0.78)
        counts = []
        for center in centers:
            start = max(0, int((center - 0.045) * width))
            end = min(width, int((center + 0.045) * width))
            window = white[int(0.72 * height) :, start:end]
            total, _labels, stats, _centroids = cv2.connectedComponentsWithStats(window)
            counts.append(
                int(
                    sum(
                        8 <= area <= 120
                        and 2 <= component_width <= 16
                        and 2 <= component_height <= 16
                        and y > 1
                        for _x, y, component_width, component_height, area in stats[
                            1:total
                        ]
                    )
                )
            )
        return tuple(counts)
    except ImportError as error:
        raise ContractError("OpenCV is required for ability charge candidates") from error


def read_ability_slot_candidate(
    crop: Crop,
    binding: IdentityBinding,
    rules: AbilityRuleSet,
    *,
    life_state: LifeState = LifeState.UNKNOWN,
) -> AbilitySlotReading | None:
    """Map visible C/Q/E charge dots to a source-bound review candidate."""

    if LifeState(life_state) != LifeState.ALIVE:
        return None
    try:
        slot = int(crop.region.rsplit(":", 1)[1])
    except (IndexError, ValueError):
        return None
    by_slot = {
        rule.hud_slot: rule
        for rule in rules.rules
        if rule.agent.casefold() == binding.agent.casefold()
        and rule.hud_slot in {"C", "Q", "E"}
    }
    if set(by_slot) != {"C", "Q", "E"}:
        return None
    agent_rules = tuple(by_slot[slot] for slot in ("C", "Q", "E"))
    charges = read_ability_charge_dots(
        crop.pixels, side="left" if slot < 5 else "right"
    )
    if not any(charges) or any(
        count > rule.max_charges for count, rule in zip(charges, agent_rules)
    ):
        return None
    abilities = tuple(
        AbilityReading(
            AbilityState(
                binding.team_role,
                binding.player,
                binding.agent,
                rule.ability,
                state=f"charges:{count}",
                available=count > 0,
                charges=count,
            ),
            0.9,
        )
        for count, rule in zip(charges, agent_rules)
    )
    return AbilitySlotReading(
        binding.player, binding.agent, life_state, abilities
    )


def read_ability_slots(
    frame: Frame,
    layout: LayoutProfile,
    roster_bindings: Mapping[int, IdentityBinding],
    classifier: Callable[[Crop, IdentityBinding], AbilitySlotReading | None],
    *,
    coverage: CoverageState = CoverageState.VISIBLE,
    detector: DetectorVersion = DEFAULT_ABILITY_DETECTOR,
) -> AbilityReadResult:
    """Read ten reviewed side-rail slots; every uncertainty becomes abstention."""

    bindings = _validate_bindings(roster_bindings)
    coverage = CoverageState(coverage)
    if coverage != CoverageState.VISIBLE:
        return _unavailable(
            frame,
            bindings,
            coverage,
            f"side rail unavailable during {coverage.value}",
        )
    if (frame.width, frame.height) != (layout.width, layout.height):
        return _unavailable(
            frame,
            bindings,
            CoverageState.UNKNOWN_LAYOUT,
            "frame dimensions do not match the reviewed layout",
        )

    facts = []
    abstentions = []
    life_states = []
    for slot, binding in bindings.items():
        if binding.player is None or binding.agent is None:
            abstentions.append(
                _abstention(binding, "recorded identity is incomplete", global_slot=slot)
            )
            continue
        try:
            crop = crop_region(frame, layout, "side_rail", slot)
            reading = classifier(crop, binding)
        except Exception as error:
            # The injected lane may wrap OCR, OpenCV, or a model. One bad crop
            # must abstain, not become negative evidence for all ten players.
            abstentions.append(
                _abstention(binding, f"classifier failed: {error}", global_slot=slot)
            )
            continue
        if not isinstance(reading, AbilitySlotReading):
            reason = "classifier abstained" if reading is None else "invalid classifier result"
            abstentions.append(_abstention(binding, reason, global_slot=slot))
            continue
        if not _same(reading.player, binding.player) or not _same(
            reading.agent, binding.agent
        ):
            abstentions.append(_abstention(binding, "identity mismatch", global_slot=slot))
            continue
        life_states.append((binding.roster_id, reading.life_state))
        if reading.life_state == LifeState.UNKNOWN:
            abstentions.append(
                _abstention(binding, "player life state is unknown", global_slot=slot)
            )
            continue
        if reading.life_state != LifeState.ALIVE:
            continue
        if not reading.abilities:
            abstentions.append(_abstention(binding, "no readable abilities", global_slot=slot))
            continue

        crop_digest = _crop_digest(crop)
        for ability in reading.abilities:
            value = ability.value
            if (
                value.team_role != binding.team_role
                or not _same(value.player, binding.player)
                or not _same(value.agent, binding.agent)
            ):
                abstentions.append(
                    _abstention(
                        binding,
                        "ability identity mismatch",
                        global_slot=slot,
                        ability=value.ability,
                    )
                )
                continue
            identity = {
                "source": frame.source_id,
                "timestamp_ms": frame.timestamp_ms,
                "layout": (layout.layout_id, layout.layout_version),
                "roster": binding.roster_id,
                "slot": slot,
                "ability": value.ability,
                "state": _state_label(value),
                "crop": crop_digest,
                "detector": detector.key,
            }
            facts.append(
                DetectedFact(
                    _digest(identity),
                    frame.source_id,
                    frame.timestamp_ms,
                    ObservationKind.ABILITY_STATE,
                    value,
                    detector,
                    float(ability.confidence),
                    "side_rail",
                    evidence=(f"crop:sha256:{crop_digest}",),
                    layout_id=layout.layout_id,
                    layout_version=layout.layout_version,
                    identity=binding,
                    region=crop.region,
                )
            )
    return AbilityReadResult(
        frame.source_id,
        frame.timestamp_ms,
        CoverageState.VISIBLE,
        layout.layout_id,
        layout.layout_version,
        tuple(facts),
        tuple(abstentions),
        tuple(life_states),
    )


def ability_capabilities(rules: AbilityRuleSet) -> Tuple[VisionCapability, ...]:
    status = (
        VisionCapabilityStatus.SUPPORTED
        if rules.complete_agent_coverage
        else VisionCapabilityStatus.GATED
    )
    reason = None if rules.complete_agent_coverage else rules.coverage_reason
    return tuple(
        VisionCapability(name, status, reason)
        for name in (
            VisionCapabilityName.ABILITY_STATE,
            VisionCapabilityName.ABILITY_USE,
        )
    )


def reduce_ability_timeline(
    samples: Tuple[AbilityTimelineSample, ...],
    rules: AbilityRuleSet,
    *,
    patch_window_id: str,
    confirmations: int = 2,
) -> AbilityReduction:
    """Debounce states and derive only legal, gap-free Ability Use facts."""

    if (
        isinstance(confirmations, bool)
        or not isinstance(confirmations, int)
        or confirmations < 1
    ):
        raise ContractError("ability confirmations must be positive")
    ordered = tuple(sorted(samples, key=lambda sample: sample.reading.timestamp_ms))
    timestamps = [sample.reading.timestamp_ms for sample in ordered]
    if len(timestamps) != len(set(timestamps)):
        raise ContractError("ability timeline timestamps must be unique")
    if patch_window_id != rules.patch_window_id:
        return AbilityReduction(
            (),
            (),
            (
                AbilityAbstention(
                    CoverageState.UNREADABLE,
                    f"ability rules do not cover patch {patch_window_id}",
                ),
            ),
        )

    trackers: dict[tuple[str, ...], _Tracker] = {}
    states = []
    uses = []
    abstentions = []
    segment = None
    for sample in ordered:
        reading = sample.reading
        abstentions.extend(reading.abstentions)
        next_segment = (
            reading.source_id,
            sample.round_id,
            reading.layout_id,
            reading.layout_version,
        )
        if (
            reading.coverage != CoverageState.VISIBLE
            or sample.round_id is None
            or reading.layout_id is None
        ):
            trackers.clear()
            segment = None
            continue
        if next_segment != segment:
            trackers.clear()
            segment = next_segment

        for abstention in reading.abstentions:
            if abstention.roster_id:
                _clear_roster(trackers, abstention.roster_id)
        lives = dict(reading.life_states)
        for roster_id, life in lives.items():
            if life != LifeState.ALIVE:
                _clear_roster(trackers, roster_id)

        present = {_ability_key(fact) for fact in reading.facts}
        for key in tuple(trackers):
            if lives.get(key[0]) == LifeState.ALIVE and key not in present:
                del trackers[key]

        for fact in reading.facts:
            binding = fact.identity
            value = fact.value
            if not isinstance(value, AbilityState) or binding is None:
                abstentions.append(
                    AbilityAbstention(CoverageState.UNREADABLE, "missing ability identity")
                )
                continue
            if (
                value.team_role != binding.team_role
                or not _same(value.player, binding.player)
                or not _same(value.agent, binding.agent)
                or lives.get(binding.roster_id) != LifeState.ALIVE
            ):
                _clear_roster(trackers, binding.roster_id)
                abstentions.append(_abstention(binding, "unstable ability identity/life"))
                continue
            rule = rules.rule_for(value)
            key = _ability_key(fact)
            if rule is None:
                trackers.pop(key, None)
                abstentions.append(
                    _abstention(
                        binding,
                        "no reviewed transition rule for this patch",
                        ability=value.ability,
                    )
                )
                continue
            count = _count(value)
            if count is None or count > rule.max_charges:
                trackers.pop(key, None)
                abstentions.append(
                    _abstention(
                        binding,
                        "ability state is outside the reviewed rule",
                        ability=value.ability,
                    )
                )
                continue

            label = _state_label(value)
            tracker = trackers.setdefault(key, _Tracker())
            if tracker.stable_label == label:
                tracker.stable_fact = fact
                tracker.pending_label = tracker.pending_first = None
                tracker.pending_count = 0
                continue
            if tracker.pending_label != label:
                tracker.pending_label, tracker.pending_count = label, 1
                tracker.pending_first = fact
            else:
                tracker.pending_count += 1
            if tracker.pending_count < confirmations:
                continue

            first = tracker.pending_first
            if first is None:
                raise ContractError("ability debounce lost its first candidate")
            states.append(
                replace(
                    first,
                    supporting_detection_ids=tuple(
                        dict.fromkeys((first.detection_id, fact.detection_id))
                    ),
                    confidence=min(first.confidence, fact.confidence),
                )
            )
            if tracker.stable_fact is not None:
                transition = _transition(rule, tracker.stable_fact.value, first.value)
                if transition == "consume":
                    uses.append(_ability_use(tracker.stable_fact, first, rules.rule_version))
                elif transition == "illegal":
                    abstentions.append(
                        _abstention(
                            binding,
                            "illegal transition for the reviewed rule",
                            ability=value.ability,
                        )
                    )
            tracker.stable_label, tracker.stable_fact = label, fact
            tracker.pending_label = tracker.pending_first = None
            tracker.pending_count = 0

    return AbilityReduction(tuple(states), tuple(uses), tuple(abstentions))


@dataclass
class _Tracker:
    stable_label: str | None = None
    stable_fact: DetectedFact | None = None
    pending_label: str | None = None
    pending_count: int = 0
    pending_first: DetectedFact | None = None


def _transition(
    rule: AbilityTransitionRule, before: AbilityState, after: AbilityState
) -> str:
    old, new = _count(before), _count(after)
    if old is None or new is None or old > rule.max_charges or new > rule.max_charges:
        return "illegal"
    if old - new == 1:
        return "consume"
    if new - old == 1 and rule.rechargeable:
        return "recharge"
    return "illegal"


def _count(value: AbilityState) -> int | None:
    if value.charges is not None:
        if value.available is not None and value.available != (value.charges > 0):
            return None
        return value.charges
    return int(value.available) if value.available is not None else None


def _ability_use(before: DetectedFact, after: DetectedFact, version: str) -> DetectedFact:
    before_value, after_value = before.value, after.value
    if not isinstance(before_value, AbilityState) or not isinstance(
        after_value, AbilityState
    ):
        raise ContractError("Ability Use endpoints must be Ability State facts")
    return DetectedFact(
        _digest((before.detection_id, after.detection_id, version)),
        before.source_id,
        before.timestamp_ms,
        ObservationKind.ABILITY_USE,
        AbilityUse(
            before_value.team_role,
            before_value.player,
            before_value.agent,
            before_value.ability,
            _state_label(before_value),
            _state_label(after_value),
        ),
        DetectorVersion("ability-transition", version),
        min(before.confidence, after.confidence),
        "side_rail_temporal",
        evidence=tuple(dict.fromkeys((*before.evidence, *after.evidence))),
        supporting_detection_ids=(before.detection_id, after.detection_id),
        end_ms=after.timestamp_ms,
        layout_id=before.layout_id,
        layout_version=before.layout_version,
        rule_version=version,
        identity=before.identity,
        region=before.region,
    )


def _validate_bindings(
    bindings: Mapping[int, IdentityBinding],
) -> dict[int, IdentityBinding]:
    if set(bindings) != set(range(10)) or not all(
        isinstance(value, IdentityBinding) for value in bindings.values()
    ):
        raise ContractError("ability reader requires exactly ten rail bindings")
    expected = {
        (role, slot)
        for role in (TeamRole.TARGET, TeamRole.OPPONENT)
        for slot in range(5)
    }
    actual = {(value.team_role, value.rail_slot) for value in bindings.values()}
    roster_ids = [value.roster_id for value in bindings.values()]
    players = [
        value.player.strip().casefold()
        for value in bindings.values()
        if value.player is not None
    ]
    if (
        actual != expected
        or len(roster_ids) != len(set(roster_ids))
        or len(players) != len(set(players))
    ):
        raise ContractError("rail bindings must uniquely cover five slots per team")
    return dict(sorted(bindings.items()))


def _abstention(
    binding: IdentityBinding,
    reason: str,
    coverage: CoverageState = CoverageState.UNREADABLE,
    *,
    global_slot: int | None = None,
    ability: str | None = None,
) -> AbilityAbstention:
    return AbilityAbstention(
        coverage,
        reason,
        global_slot,
        binding.roster_id,
        ability,
    )


def _unavailable(
    frame: Frame,
    bindings: Mapping[int, IdentityBinding],
    coverage: CoverageState,
    reason: str,
) -> AbilityReadResult:
    return AbilityReadResult(
        frame.source_id,
        frame.timestamp_ms,
        coverage,
        None,
        None,
        (),
        tuple(
            _abstention(
                binding, reason, coverage, global_slot=slot
            )
            for slot, binding in bindings.items()
        ),
        (),
    )


def _ability_key(fact: DetectedFact) -> tuple[str, ...]:
    binding, value = fact.identity, fact.value
    if (
        binding is None
        or not isinstance(value, AbilityState)
        or value.player is None
        or value.agent is None
        or value.ability is None
    ):
        raise ContractError("Ability State requires stable identity")
    return (
        binding.roster_id,
        value.team_role.value,
        value.player.casefold(),
        value.agent.casefold(),
        value.ability.casefold(),
    )


def _clear_roster(trackers: dict[tuple[str, ...], _Tracker], roster_id: str) -> None:
    for key in tuple(trackers):
        if key[0] == roster_id:
            del trackers[key]


def _state_label(value: AbilityState) -> str:
    if value.charges is not None:
        return f"charges:{value.charges}"
    if value.ultimate_points is not None:
        ready = "unknown" if value.ultimate_ready is None else str(value.ultimate_ready).lower()
        return f"ultimate:{value.ultimate_points}:ready:{ready}"
    if value.available is not None:
        return f"available:{str(value.available).lower()}"
    if value.state is not None:
        return value.state
    raise ContractError("Ability State has no discrete state")


def _crop_digest(crop: Crop) -> str:
    try:
        pixels = crop.pixels.tobytes()
    except AttributeError as error:
        raise ContractError("crop pixels cannot be hashed") from error
    return hashlib.sha256(
        json.dumps((crop.region, crop.source_xywh), separators=(",", ":")).encode()
        + b"\0"
        + pixels
    ).hexdigest()


def _same(left: str | None, right: str | None) -> bool:
    return bool(left and right and left.strip().casefold() == right.strip().casefold())


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
