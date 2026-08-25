from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from ..rounds import SpikeState
from .contract import ContractError, CoverageState, Frame
from .killfeed import OCRRead, RosterPlayer, _validated_roster, resolve_roster_player
from .layouts import LayoutProfile, crop_region
from .observations import (
    DetectedFact,
    DetectorVersion,
    ObjectiveEvent,
    ObjectiveState,
    ObservationKind,
    TeamRole,
)


OBJECTIVE_RULE_VERSION = "objective-transitions@1.0"


@dataclass(frozen=True)
class ObjectiveIndicator:
    state: SpikeState
    confidence: float
    terminal: bool | None = None
    evidence: tuple[str, ...] = ()


def read_objective_indicator_candidate(pixels: Any) -> ObjectiveIndicator | None:
    """Read the planted-spike icon for review candidates; never infer a carrier."""

    try:
        import cv2
        import numpy as np

        image = np.asarray(pixels, dtype=np.uint8)
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
            raise ContractError("objective pixels must be a non-empty color image")
        height, width = image.shape[:2]
        hsv = tuple(
            cv2.split(cv2.cvtColor(image, conversion))
            for conversion in (cv2.COLOR_BGR2HSV, cv2.COLOR_RGB2HSV)
        )
        planted_area = 0
        for hue, saturation, value in hsv:
            red = (
                ((hue < 10) | (hue > 160))
                & (saturation > 120)
                & (value > 120)
            ).astype(np.uint8)
            total, _labels, stats, _centroids = cv2.connectedComponentsWithStats(red)
            for x, y, component_width, component_height, area in stats[1:total]:
                if (
                    component_width >= width * 0.12
                    and component_height >= height * 0.12
                    and y + component_height >= height * 0.54
                ):
                    planted_area = max(planted_area, int(area))
        if planted_area:
            fraction = planted_area / float(height * width)
            return ObjectiveIndicator(
                SpikeState.PLANTED,
                min(0.99, 0.95 + fraction),
                evidence=(f"candidate:planted-spike-icon:{fraction:.4f}",),
            )
        return ObjectiveIndicator(
            SpikeState.NOT_PLANTED,
            0.95,
            evidence=("candidate:planted-spike-icon-absent",),
        )
    except ImportError as error:
        raise ContractError("OpenCV is required for objective candidates") from error


@dataclass(frozen=True)
class SiteRead:
    site: str
    confidence: float
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class ObjectiveSample:
    source_id: str
    timestamp_ms: int
    round_id: str
    coverage: CoverageState
    layout_id: str | None
    layout_version: str | None
    state: SpikeState | None
    confidence: float
    carrier: RosterPlayer | None = None
    site: str | None = None
    terminal: bool | None = None
    evidence: tuple[str, ...] = ()


class ObjectiveReader:
    """Read an objective ROI; absent or invalid adapters produce unknown coverage."""

    def __init__(
        self,
        *,
        indicator: Callable[[Any], ObjectiveIndicator | None] | None = None,
        ocr: Callable[[Any, str], OCRRead] | None = None,
        site: Callable[[Frame, LayoutProfile], SiteRead | None] | None = None,
        min_confidence: float = 0.9,
        min_ocr_confidence: float = 0.75,
        min_site_confidence: float = 0.9,
    ):
        for value in (min_confidence, min_ocr_confidence, min_site_confidence):
            if isinstance(value, bool) or not 0 <= value <= 1:
                raise ContractError("objective thresholds must be in [0, 1]")
        self._indicator = indicator or (lambda _pixels: None)
        self._ocr, self._site = ocr, site
        self.min_confidence = min_confidence
        self.min_ocr_confidence = min_ocr_confidence
        self.min_site_confidence = min_site_confidence

    def read(
        self,
        frame: Frame,
        layout: LayoutProfile | None,
        roster: Iterable[RosterPlayer],
        *,
        round_id: str,
        coverage: CoverageState = CoverageState.VISIBLE,
    ) -> ObjectiveSample:
        try:
            coverage = CoverageState(coverage)
        except (TypeError, ValueError) as error:
            raise ContractError("unknown objective coverage") from error
        if not round_id.strip():
            raise ContractError("objective round is required")
        if coverage != CoverageState.VISIBLE or layout is None:
            return ObjectiveSample(
                frame.source_id,
                frame.timestamp_ms,
                round_id,
                coverage if coverage != CoverageState.VISIBLE else CoverageState.UNKNOWN_LAYOUT,
                None,
                None,
                None,
                0.0,
            )
        players = _validated_roster(roster)
        try:
            pixels = crop_region(frame, layout, "objective").pixels
        except ContractError:
            return ObjectiveSample(
                frame.source_id,
                frame.timestamp_ms,
                round_id,
                CoverageState.UNKNOWN_LAYOUT,
                None,
                None,
                None,
                0.0,
            )
        try:
            indicator = self._indicator(pixels)
        except (ImportError, OSError, RuntimeError, ValueError):
            indicator = None
        if not _valid_indicator(indicator) or indicator.confidence < self.min_confidence:
            return ObjectiveSample(
                frame.source_id,
                frame.timestamp_ms,
                round_id,
                CoverageState.UNREADABLE,
                layout.layout_id,
                layout.layout_version,
                None,
                0.0,
                evidence=(f"crop-sha256:{_pixel_hash(pixels)}",),
            )
        state = SpikeState(indicator.state)
        carrier, confidence = None, indicator.confidence
        evidence = [f"crop-sha256:{_pixel_hash(pixels)}", *indicator.evidence]
        if state == SpikeState.CARRIED and self._ocr is not None:
            try:
                read = self._ocr(pixels, "carrier")
            except (ImportError, OSError, RuntimeError, ValueError):
                read = None
            if (
                isinstance(read, OCRRead)
                and isinstance(read.text, str)
                and isinstance(read.confidence, (int, float))
                and not isinstance(read.confidence, bool)
            ):
                evidence.append(f"ocr-raw:carrier:{read.text}")
                if 0 <= read.confidence <= 1 and read.confidence >= self.min_ocr_confidence:
                    carrier = resolve_roster_player(read.text, players)
                    if carrier:
                        confidence = min(confidence, read.confidence)
        site = self._corroborated_site(frame, layout)
        if site:
            evidence.extend(site.evidence)
            confidence = min(confidence, site.confidence)
        return ObjectiveSample(
            frame.source_id,
            frame.timestamp_ms,
            round_id,
            coverage,
            layout.layout_id,
            layout.layout_version,
            state,
            confidence,
            carrier,
            site.site if site else None,
            indicator.terminal,
            tuple(dict.fromkeys(evidence)),
        )

    def _corroborated_site(
        self, frame: Frame, layout: LayoutProfile
    ) -> SiteRead | None:
        if self._site is None:
            return None
        try:
            value = self._site(frame, layout)
        except (ImportError, OSError, RuntimeError, ValueError):
            return None
        if not isinstance(value, SiteRead):
            return None
        return value if (
            isinstance(value.site, str)
            and value.site.strip()
            and isinstance(value.confidence, (int, float))
            and not isinstance(value.confidence, bool)
            and 0 <= value.confidence <= 1
            and value.confidence >= self.min_site_confidence
            and all(isinstance(item, str) and item.strip() for item in value.evidence)
            and len(set(value.evidence)) >= 2
        ) else None


@dataclass
class _Candidate:
    sample: ObjectiveSample
    first_ms: int
    count: int
    evidence: list[str]
    confidence: float


class ObjectiveTracker:
    """Derive stabilized legal spike transitions inside one live round/layout."""

    _LEGAL = {
        (SpikeState.NOT_PLANTED, SpikeState.CARRIED): ObjectiveEvent.CARRIER,
        (SpikeState.NOT_PLANTED, SpikeState.PLANTED): ObjectiveEvent.PLANT,
        (SpikeState.CARRIED, SpikeState.DROPPED): ObjectiveEvent.DROP,
        (SpikeState.DROPPED, SpikeState.CARRIED): ObjectiveEvent.PICKUP,
        (SpikeState.CARRIED, SpikeState.PLANTED): ObjectiveEvent.PLANT,
        (SpikeState.PLANTED, SpikeState.DEFUSED): ObjectiveEvent.DEFUSE,
        (SpikeState.PLANTED, SpikeState.DETONATED): ObjectiveEvent.DETONATION,
    }

    def __init__(self, *, confirmations: int = 2, terminal_confidence: float = 0.99):
        if confirmations < 1 or not 0 <= terminal_confidence <= 1:
            raise ContractError("invalid objective stabilization settings")
        self.confirmations, self.terminal_confidence = confirmations, terminal_confidence
        self._context: tuple[str, str, str | None, str | None] | None = None
        self._accepted: ObjectiveSample | None = None
        self._candidate: _Candidate | None = None
        self._conflicts: list[str] = []
        self._last_ms: int | None = None

    @property
    def conflicts(self) -> tuple[str, ...]:
        return tuple(self._conflicts)

    def observe(self, sample: ObjectiveSample) -> tuple[DetectedFact, ...]:
        if self._last_ms is not None and sample.timestamp_ms < self._last_ms:
            raise ContractError("objective samples must be ordered")
        self._last_ms = sample.timestamp_ms
        if not sample.source_id.strip() or not sample.round_id.strip():
            raise ContractError("objective source and round are required")
        try:
            coverage = CoverageState(sample.coverage)
        except (TypeError, ValueError) as error:
            raise ContractError("unknown objective coverage") from error
        context = (sample.source_id, sample.round_id, sample.layout_id, sample.layout_version)
        if self._context != context:
            self._context, self._accepted, self._candidate = context, None, None
        if coverage != CoverageState.VISIBLE or sample.state is None:
            self._accepted = self._candidate = None
            return ()
        if sample.layout_id is None or sample.layout_version is None:
            raise ContractError("visible objective samples require a reviewed layout")
        state = SpikeState(sample.state)
        if state in (SpikeState.DEFUSED, SpikeState.DETONATED) and (
            sample.terminal is not True or sample.confidence < self.terminal_confidence
        ):
            self._conflicts.append(f"uncertain_terminal:{state.value}")
            self._candidate = None
            return ()
        key = (state, sample.carrier.player if sample.carrier else None)
        old_key = (
            (self._candidate.sample.state, self._candidate.sample.carrier.player if self._candidate.sample.carrier else None)
            if self._candidate
            else None
        )
        if key != old_key:
            self._candidate = _Candidate(
                sample, sample.timestamp_ms, 1, list(sample.evidence), sample.confidence
            )
        else:
            assert self._candidate
            self._candidate.count += 1
            self._candidate.evidence.extend(sample.evidence)
            self._candidate.confidence = min(self._candidate.confidence, sample.confidence)
        if self._candidate.count < self.confirmations:
            return ()
        candidate, self._candidate = self._candidate, None
        previous = self._accepted
        if previous is None:
            self._accepted = sample
            return (
                (self._fact(candidate, ObjectiveEvent.CARRIER, sample, sample.carrier),)
                if state == SpikeState.CARRIED and sample.carrier
                else ()
            )
        if state == previous.state:
            if state == SpikeState.CARRIED and sample.carrier != previous.carrier:
                self._conflicts.append("illegal_objective_carrier_change")
            return ()
        event = self._LEGAL.get((SpikeState(previous.state), state))
        if event is None:
            self._conflicts.append(
                f"illegal_objective_transition:{previous.state.value}->{state.value}"
            )
            return ()
        carrier = previous.carrier if event in (ObjectiveEvent.DROP, ObjectiveEvent.PLANT) else sample.carrier
        self._accepted = sample
        if event in (ObjectiveEvent.CARRIER, ObjectiveEvent.PICKUP, ObjectiveEvent.DROP) and carrier is None:
            self._conflicts.append(f"unknown_objective_player:{event.value}")
            return ()
        facts = [self._fact(candidate, event, sample, carrier)]
        if event in (ObjectiveEvent.DEFUSE, ObjectiveEvent.DETONATION):
            facts.append(self._fact(candidate, ObjectiveEvent.TERMINAL, sample, carrier))
        return tuple(facts)

    def _fact(
        self,
        candidate: _Candidate,
        event: ObjectiveEvent,
        sample: ObjectiveSample,
        carrier: RosterPlayer | None,
    ) -> DetectedFact:
        assert sample.state is not None
        value = ObjectiveState(
            sample.state,
            carrier.team_role if carrier else TeamRole.UNKNOWN,
            carrier.player if carrier else None,
            sample.site,
            event=event,
            terminal=event == ObjectiveEvent.TERMINAL,
        )
        identity = ":".join(
            (sample.source_id, sample.round_id, str(candidate.first_ms), event.value)
        )
        return DetectedFact(
            hashlib.sha256(identity.encode()).hexdigest(),
            sample.source_id,
            candidate.first_ms,
            ObservationKind.OBJECTIVE,
            value,
            DetectorVersion("objective-roi", "1.0"),
            candidate.confidence,
            "objective_hud",
            evidence=tuple(dict.fromkeys(candidate.evidence)),
            end_ms=sample.timestamp_ms + 1,
            coverage=CoverageState.VISIBLE,
            layout_id=sample.layout_id,
            layout_version=sample.layout_version,
            rule_version=OBJECTIVE_RULE_VERSION,
            region="objective",
        )


def _valid_indicator(value: object) -> bool:
    try:
        if not isinstance(value, ObjectiveIndicator):
            return False
        SpikeState(value.state)
        return not isinstance(value.confidence, bool) and 0 <= value.confidence <= 1 and (
            value.terminal is None or isinstance(value.terminal, bool)
        ) and all(isinstance(item, str) and item.strip() for item in value.evidence)
    except (TypeError, ValueError):
        return False


def _pixel_hash(pixels: Any) -> str:
    return hashlib.sha256(pixels.tobytes()).hexdigest()
