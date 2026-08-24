from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Any, Callable, Iterable

from .contract import ContractError, CoverageState, Frame
from .layouts import LayoutProfile, crop_region
from .observations import (
    CombatEvent,
    DetectedFact,
    DetectorVersion,
    ObservationKind,
    TeamRole,
    TradeEvent,
)


KILLFEED_RULE_VERSION = "killfeed-row@1.2"
TRADE_RULE_VERSION = "trade@1.0"
_TOKEN = re.compile(r"[^a-z0-9]+")
_NAME_OCR = "--psm 7 --oem 3"
_ADAPTER_ERRORS = (ImportError, OSError, RuntimeError, ValueError)


@dataclass(frozen=True)
class OCRRead:
    text: str
    confidence: float


@dataclass(frozen=True)
class RosterPlayer:
    player: str
    team_role: TeamRole
    agent: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.player, str) or not self.player.strip():
            raise ContractError("roster player is required")
        try:
            object.__setattr__(self, "team_role", TeamRole(self.team_role))
        except (TypeError, ValueError) as error:
            raise ContractError("unknown roster team role") from error
        if self.agent is not None and (
            not isinstance(self.agent, str) or not self.agent.strip()
        ):
            raise ContractError("roster agent cannot be blank")


@dataclass(frozen=True)
class KillfeedIconRead:
    confidence: float
    weapon: str | None = None
    headshot: bool | None = None
    wallbang: bool | None = None
    environmental: bool | None = None
    assist_tokens: tuple[str, ...] | None = None
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class KillfeedRow:
    killer: RosterPlayer
    victim: RosterPlayer
    icon: KillfeedIconRead | None
    assists: tuple[str, ...] | None
    confidence: float
    evidence: tuple[str, ...]

    @property
    def key(self) -> tuple[object, ...]:
        return (
            self.killer.player.casefold(),
            self.victim.player.casefold(),
        )


@dataclass(frozen=True)
class KillfeedSample:
    source_id: str
    timestamp_ms: int
    round_id: str
    coverage: CoverageState
    layout_id: str | None
    layout_version: str | None
    rows: tuple[KillfeedRow, ...]


class KillfeedReader:
    """Read unique roster-bound rows from a reviewed normalized killfeed ROI."""

    def __init__(
        self,
        *,
        ocr: Callable[[Any, str], OCRRead] | None = None,
        row_presence: Callable[[Any], float] | None = None,
        icons: Callable[[Any], KillfeedIconRead | None] | None = None,
        row_count: int = 6,
        min_presence: float = 0.2,
        min_ocr_confidence: float = 0.40,
        match_threshold: float = 0.82,
        match_margin: float = 0.08,
    ):
        if row_count < 1:
            raise ContractError("killfeed row_count must be positive")
        for name, value in (
            ("min_presence", min_presence),
            ("min_ocr_confidence", min_ocr_confidence),
            ("match_threshold", match_threshold),
            ("match_margin", match_margin),
        ):
            _probability(f"killfeed {name}", value)
        self._ocr = ocr or _tesseract_ocr
        self._presence = row_presence or _structural_presence
        self._icons = icons or (lambda _pixels: None)
        self.row_count = row_count
        self.min_presence = min_presence
        self.min_ocr_confidence = min_ocr_confidence
        self.match_threshold = match_threshold
        self.match_margin = match_margin

    def read(
        self,
        frame: Frame,
        layout: LayoutProfile | None,
        roster: Iterable[RosterPlayer],
        *,
        round_id: str,
        coverage: CoverageState = CoverageState.VISIBLE,
    ) -> KillfeedSample:
        try:
            coverage = CoverageState(coverage)
        except (TypeError, ValueError) as error:
            raise ContractError("unknown killfeed coverage") from error
        if not round_id.strip():
            raise ContractError("killfeed round is required")
        if coverage != CoverageState.VISIBLE or layout is None:
            return KillfeedSample(
                frame.source_id,
                frame.timestamp_ms,
                round_id,
                coverage if coverage != CoverageState.VISIBLE else CoverageState.UNKNOWN_LAYOUT,
                None,
                None,
                (),
            )
        players = _validated_roster(roster)
        try:
            pixels = crop_region(frame, layout, "killfeed").pixels
        except ContractError:
            return KillfeedSample(
                frame.source_id,
                frame.timestamp_ms,
                round_id,
                CoverageState.UNKNOWN_LAYOUT,
                None,
                None,
                (),
            )
        rows = []
        for index in range(self.row_count):
            start = round(index * pixels.shape[0] / self.row_count)
            end = round((index + 1) * pixels.shape[0] / self.row_count)
            row = self._read_row(pixels[start:end], players)
            if row is not None:
                rows.append(row)
        unique = {row.key: row for row in rows}
        return KillfeedSample(
            frame.source_id,
            frame.timestamp_ms,
            round_id,
            coverage,
            layout.layout_id,
            layout.layout_version,
            tuple(unique.values()),
        )

    def _read_row(
        self, pixels: Any, roster: tuple[RosterPlayer, ...]
    ) -> KillfeedRow | None:
        if not getattr(pixels, "size", 0):
            return None
        try:
            presence = float(self._presence(pixels))
            _probability("killfeed row presence", presence)
            if presence < self.min_presence:
                return None
            width = pixels.shape[1]
            killer_read = self._ocr(
                pixels[:, int(width * 0.18) : max(1, int(width * 0.58))], "killer"
            )
            victim_read = self._ocr(
                pixels[:, min(width - 1, int(width * 0.67)) : int(width * 0.98)],
                "victim",
            )
            if not _valid_ocr(killer_read) or not _valid_ocr(victim_read):
                return None
            icon = self._icons(pixels[:, int(width * 0.35) : max(1, int(width * 0.65))])
        except _ADAPTER_ERRORS:
            return None
        if min(killer_read.confidence, victim_read.confidence) < self.min_ocr_confidence:
            return None
        killer = resolve_roster_player(
            killer_read.text, roster, threshold=self.match_threshold, margin=self.match_margin
        )
        victim = resolve_roster_player(
            victim_read.text, roster, threshold=self.match_threshold, margin=self.match_margin
        )
        if killer is None or victim is None or killer == victim:
            return None
        if icon is not None and not _valid_icon(icon):
            return None
        assists = self._assists(icon, roster, killer, victim)
        evidence = (
            f"crop-sha256:{_pixel_hash(pixels)}",
            f"ocr-raw:killer:{killer_read.text}",
            f"ocr-raw:victim:{victim_read.text}",
            *(icon.evidence if icon else ()),
        )
        return KillfeedRow(
            killer,
            victim,
            icon,
            assists,
            min(
                presence,
                killer_read.confidence,
                victim_read.confidence,
                icon.confidence if icon else 1.0,
            ),
            tuple(dict.fromkeys(evidence)),
        )

    def _assists(
        self,
        icon: KillfeedIconRead | None,
        roster: tuple[RosterPlayer, ...],
        killer: RosterPlayer,
        victim: RosterPlayer,
    ) -> tuple[str, ...] | None:
        if icon is None or icon.assist_tokens is None:
            return None
        matches = tuple(
            resolve_roster_player(
                token, roster, threshold=self.match_threshold, margin=self.match_margin
            )
            for token in icon.assist_tokens
        )
        if any(row is None for row in matches):
            return None
        names = tuple(dict.fromkeys(row.player for row in matches if row))
        return (
            names
            if names
            and killer.player not in names
            and victim.player not in names
            and all(row and row.team_role == killer.team_role for row in matches)
            else None
        )


@dataclass
class _ActiveRow:
    row: KillfeedRow
    first_ms: int
    last_ms: int
    evidence: list[str]
    confidence: float


class KillfeedTracker:
    """Turn persistent live rows into one first-seen/last-visible kill fact."""

    def __init__(self, *, max_gap_ms: int = 4_000) -> None:
        if max_gap_ms < 0:
            raise ContractError("killfeed gap tolerance must be non-negative")
        self.max_gap_ms = max_gap_ms
        self._context: tuple[str, str, str | None, str | None] | None = None
        self._active: dict[tuple[object, ...], _ActiveRow] = {}
        self._blocked: set[tuple[object, ...]] = set()
        self._prime = False
        self._last_ms: int | None = None

    def observe(self, sample: KillfeedSample) -> tuple[DetectedFact, ...]:
        if self._last_ms is not None and sample.timestamp_ms < self._last_ms:
            raise ContractError("killfeed samples must be ordered")
        self._last_ms = sample.timestamp_ms
        try:
            coverage = CoverageState(sample.coverage)
        except (TypeError, ValueError) as error:
            raise ContractError("unknown killfeed coverage") from error
        if not sample.source_id.strip() or not sample.round_id.strip():
            raise ContractError("killfeed source and round are required")
        context = (sample.source_id, sample.round_id, sample.layout_id, sample.layout_version)
        emitted = []
        if self._context is None:
            self._context = context
        elif self._context != context:
            emitted.extend(self._finalize_all())
            self._context, self._blocked, self._prime = context, set(), True
        if coverage != CoverageState.VISIBLE:
            emitted.extend(self._finalize_all())
            self._blocked, self._prime = set(), True
            return tuple(emitted)
        if sample.layout_id is None or sample.layout_version is None:
            raise ContractError("visible killfeed samples require a reviewed layout")
        keys = {row.key for row in sample.rows}
        if self._prime:
            self._blocked, self._prime = set(keys), False
        else:
            self._blocked.intersection_update(keys)
        emitted.extend(
            self._finalize(key)
            for key, active in tuple(self._active.items())
            if key not in keys and sample.timestamp_ms - active.last_ms > self.max_gap_ms
        )
        for row in sample.rows:
            if row.key in self._blocked:
                continue
            active = self._active.get(row.key)
            if active is None:
                self._active[row.key] = _ActiveRow(
                    row, sample.timestamp_ms, sample.timestamp_ms, list(row.evidence), row.confidence
                )
            else:
                active.last_ms = sample.timestamp_ms
                active.confidence = min(active.confidence, row.confidence)
                active.evidence.extend(row.evidence)
        return tuple(emitted)

    def flush(self) -> tuple[DetectedFact, ...]:
        return tuple(self._finalize_all())

    def _finalize_all(self) -> list[DetectedFact]:
        return [self._finalize(key) for key in tuple(self._active)]

    def _finalize(self, key: tuple[object, ...]) -> DetectedFact:
        active = self._active.pop(key)
        assert self._context is not None
        source_id, round_id, layout_id, layout_version = self._context
        row, icon = active.row, active.row.icon
        value = CombatEvent(
            row.killer.player,
            row.victim.player,
            row.killer.team_role,
            row.victim.team_role,
            icon.weapon if icon else None,
            row.assists,
            killer_agent=row.killer.agent,
            victim_agent=row.victim.agent,
            headshot=icon.headshot if icon else None,
            wallbang=icon.wallbang if icon else None,
            environmental=icon.environmental if icon else None,
            first_seen_ms=active.first_ms,
            last_visible_ms=active.last_ms,
        )
        identity = ":".join(
            (source_id, round_id, str(active.first_ms), row.killer.player, row.victim.player)
        )
        return DetectedFact(
            hashlib.sha256(identity.casefold().encode()).hexdigest(),
            source_id,
            active.first_ms,
            ObservationKind.KILL,
            value,
            DetectorVersion("killfeed-roi", "1.1"),
            active.confidence,
            "killfeed",
            evidence=tuple(dict.fromkeys(active.evidence)),
            end_ms=active.last_ms + 1,
            coverage=CoverageState.VISIBLE,
            layout_id=layout_id,
            layout_version=layout_version,
            rule_version=KILLFEED_RULE_VERSION,
            region="killfeed",
        )


def add_trade_candidates(
    facts: Iterable[DetectedFact],
    *,
    max_trade_ms: int = 5_000,
    group_key: Callable[[DetectedFact], object] | None = None,
) -> tuple[DetectedFact, ...]:
    """Append versioned trades when a victim's teammate promptly kills the killer."""

    if max_trade_ms <= 0:
        raise ContractError("max_trade_ms must be positive")
    ordered = tuple(sorted(facts, key=lambda row: row.timestamp_ms))
    kills = [
        row
        for row in ordered
        if row.kind == ObservationKind.KILL and isinstance(row.value, CombatEvent)
    ]
    trades = []
    for first in kills:
        value = first.value
        if (
            value.killer is None
            or value.victim is None
            or value.killer_role == TeamRole.UNKNOWN
            or value.victim_role == TeamRole.UNKNOWN
            or value.killer_role == value.victim_role
        ):
            continue
        second = next(
            (
                row
                for row in kills
                if 0 < row.timestamp_ms - first.timestamp_ms <= max_trade_ms
                and (group_key is None or group_key(row) == group_key(first))
                and isinstance(row.value, CombatEvent)
                and row.value.killer is not None
                and row.value.victim is not None
                and row.value.killer_role != TeamRole.UNKNOWN
                and row.value.victim_role != TeamRole.UNKNOWN
                and row.value.victim.casefold() == value.killer.casefold()
                and row.value.killer_role == value.victim_role
                and row.value.victim_role == value.killer_role
            ),
            None,
        )
        if second is None:
            continue
        trades.append(
            replace(
                second,
                detection_id=f"trade:{first.detection_id}:{second.detection_id}",
                kind=ObservationKind.TRADE,
                value=TradeEvent(
                    value.victim, value.killer, second.value.killer, value.victim_role
                ),
                confidence=min(first.confidence, second.confidence),
                evidence=tuple(dict.fromkeys(first.evidence + second.evidence)),
                conflicts=tuple(dict.fromkeys(first.conflicts + second.conflicts)),
                supporting_detection_ids=(first.detection_id, second.detection_id),
                rule_version=TRADE_RULE_VERSION,
            )
        )
    return ordered + tuple(trades)


def resolve_roster_player(
    text: str,
    roster: Iterable[RosterPlayer],
    *,
    threshold: float = 0.82,
    margin: float = 0.08,
) -> RosterPlayer | None:
    """Return one conservative roster match or abstain."""

    token = _identity(text)
    if not token:
        return None
    ranked = sorted(
        (
            (SequenceMatcher(None, token, _identity(row.player)).ratio(), row)
            for row in roster
        ),
        key=lambda value: value[0],
        reverse=True,
    )
    if not ranked or ranked[0][0] < threshold:
        return None
    runner_up = ranked[1][0] if len(ranked) > 1 else 0.0
    return ranked[0][1] if ranked[0][0] - runner_up >= margin else None


def _validated_roster(roster: Iterable[RosterPlayer]) -> tuple[RosterPlayer, ...]:
    players = tuple(roster)
    if not players or not all(isinstance(row, RosterPlayer) for row in players):
        raise ContractError("roster requires unique players with known team roles")
    names = [row.player.strip().casefold() for row in players]
    if (
        len(names) != len(set(names))
        or any(row.team_role == TeamRole.UNKNOWN for row in players)
    ):
        raise ContractError("roster requires unique players with known team roles")
    return players


def _identity(value: str) -> str:
    return _TOKEN.sub("", value.casefold())


def _probability(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ContractError(f"{name} must be in [0, 1]")


def _valid_icon(icon: object) -> bool:
    if not isinstance(icon, KillfeedIconRead):
        return False
    try:
        _probability("killfeed icon confidence", icon.confidence)
    except ContractError:
        return False
    return not (
        (icon.weapon is not None and (not isinstance(icon.weapon, str) or not icon.weapon.strip()))
        or any(value is not None and not isinstance(value, bool) for value in (
            icon.headshot, icon.wallbang, icon.environmental
        ))
        or (icon.assist_tokens is not None and any(
            not isinstance(value, str) or not value.strip() for value in icon.assist_tokens
        ))
        or any(not isinstance(value, str) or not value.strip() for value in icon.evidence)
    )


def _valid_ocr(value: object) -> bool:
    if not isinstance(value, OCRRead) or not isinstance(value.text, str):
        return False
    try:
        _probability("killfeed OCR confidence", value.confidence)
        return True
    except ContractError:
        return False


def _pixel_hash(pixels: Any) -> str:
    return hashlib.sha256(pixels.tobytes()).hexdigest()


def _structural_presence(pixels: Any) -> float:
    # VCT kill rows contain both team-color panels; checking both channel orders keeps
    # OpenCV BGR and VideoToolbox RGB frames on the same cheap gate.
    try:
        import cv2

        scores = []
        for conversion in (cv2.COLOR_BGR2HSV, cv2.COLOR_RGB2HSV):
            hue, saturation, value = cv2.split(cv2.cvtColor(pixels, conversion))
            red = (((hue < 15) | (hue > 165)) & (saturation > 50) & (value > 75)).mean()
            teal = ((hue > 65) & (hue < 110) & (saturation > 25) & (value > 75)).mean()
            scores.append(min(float(red), float(teal)))
        return min(1.0, max(scores) * 5.0)
    except (AttributeError, ImportError, TypeError, ValueError):
        return 0.0


def _tesseract_ocr(pixels: Any, _field: str) -> OCRRead:
    """Import optional OCR only when this lane is used."""

    try:
        import pytesseract

        result = pytesseract.image_to_data(
            pixels, config=_NAME_OCR, output_type=pytesseract.Output.DICT
        )
        values = []
        for text, confidence in zip(result.get("text", ()), result.get("conf", ())):
            text, confidence = str(text).strip(), float(confidence)
            token = _TOKEN.sub("", text)
            if token and confidence >= 0:
                values.append((text, confidence / 100, len(token)))
        text, confidence, _ = max(values, key=lambda row: (row[2], row[1]), default=("", 0.0, 0))
        return OCRRead(text, confidence)
    except _ADAPTER_ERRORS:
        return OCRRead("", 0.0)
