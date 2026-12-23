from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import combinations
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


KILLFEED_RULE_VERSION = "killfeed-row@1.15"
# A row stays on screen for 4.8 to 5.0 seconds on both reviewed broadcasts.
KILLFEED_ROW_LIFE_MS = 5_400
TRADE_RULE_VERSION = "trade@1.0"
_TOKEN = re.compile(r"[^a-z0-9]+")
# Small letters that text recognition takes for each other. Two letters can also run together into one.
_LOOKALIKES = frozenset(
    frozenset(pair)
    for group in ("1fijlt", "0goq", "69gq", "ce", "hn", "nu", "uv", "vy", "bd", "8b", "5s", "2z")
    for pair in combinations(group, 2)
) | {frozenset(pair) for pair in (("fl", "h"), ("li", "h"), ("rn", "m"), ("vv", "w"), ("cl", "d"))}
# How many letters of a name may be wrong, and how many must be right.
MAX_WRONG_LETTERS = 2
MIN_RIGHT_LETTERS = 3
# The victim's name stands right of this part of the row. A long killer's name can reach past it.
VICTIM_MIN_X = 0.55
_NAME_OCR = "--psm 7 --oem 3"
_ADAPTER_ERRORS = (ImportError, OSError, RuntimeError, ValueError)
# A ring beside the victim says that they may come back. The game counts no death for these agents then:
# KAY/O, knocked down in his ultimate, can be revived, and Phoenix returns from his.
_RING_IS_NO_DEATH = frozenset({"kayo", "phoenix"})
_REVIVER_AGENT = "sage"
KNOCKDOWN_MIN_RING = 0.85
# How much lighter than the row the ring must be. A revive row is pale itself, so there its ring stands out less.
_RING_CONTRAST = 40
_REVIVE_RING_CONTRAST = 15
# How much of a row between two teammates shows their color.
TEAMMATE_MIN_COLOR = 0.3
# From this score on, a row shows the colors of both teams.
MIN_BOTH_COLORS = 0.2
MAY_COME_BACK = "ring:the victim may come back"
KNOCKDOWN_MISREAD_MS = 1_500
TEXT_CHECK_WORD = "KILLFEED"
NO_TEXT_READER = (
    "No text recognition is installed on this computer, so kills cannot be read. Nothing was analyzed. "
    "On a Mac, install the app's Python packages again (pip install -r backend/requirements.txt), which "
    "include pyobjc-framework-Vision. On any other computer, install Tesseract, make sure the tesseract "
    "command runs, and install the same packages. Then run this video again."
)
NO_CHINESE = (
    "This Mac cannot read Chinese text, and the scoreboard of this recording needs it. "
    "Update macOS, then run this video again."
)
TEXT_CHECK_TIMEOUT_S = 120.0
TEXT_CHECK_RETRY_S = 5.0


class _UnreadableOCR(RuntimeError):
    """OCR could not complete, rather than completing without text."""


class _NoTextReader(_UnreadableOCR):
    """Neither text reader is installed, so trying again cannot help."""


class TextRecognitionUnavailable(RuntimeError):
    """Names on screen cannot be read on this computer right now, so no kill can be found."""


@dataclass(frozen=True)
class OCRRead:
    text: str
    confidence: float


@dataclass(frozen=True)
class OCRBox:
    text: str
    confidence: float
    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        _probability("killfeed OCR confidence", self.confidence)
        if not self.text.strip():
            raise ContractError("killfeed OCR text is required")
        if any(not isinstance(value, (int, float)) for value in (self.x, self.y, self.width, self.height)):
            raise ContractError("killfeed OCR box must be numeric")
        if self.x < 0 or self.y < 0 or self.width <= 0 or self.height <= 0:
            raise ContractError("killfeed OCR box must be positive")
        if self.x + self.width > 1 or self.y + self.height > 1:
            raise ContractError("killfeed OCR box must be normalized")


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
    first_seen_ms: int | None = None
    knockdown: bool = False
    # A ring or, between two teammates, any sign of a revive: the victim may be back in the round.
    comes_back: bool = field(default=False, compare=False)
    image: Any = field(default=None, compare=False, repr=False)
    # Height of the picture's first line inside the killfeed.
    top: int = field(default=0, compare=False)

    def __post_init__(self) -> None:
        if self.first_seen_ms is not None and (
            type(self.first_seen_ms) is not int or self.first_seen_ms < 0
        ):
            raise ContractError("killfeed row first-seen time must be non-negative")

    @property
    def key(self) -> tuple[object, ...]:
        pair = (self.killer.player.casefold(), self.victim.player.casefold())
        return (*pair, "knockdown") if self.knockdown else pair

    @property
    def teammates(self) -> bool:
        return self.killer.team_role == self.victim.team_role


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
        roi_ocr: Callable[[Any, tuple[RosterPlayer, ...]], tuple[OCRBox, ...] | None]
        | None = None,
        row_presence: Callable[[Any], float] | None = None,
        icons: Callable[[Any], KillfeedIconRead | None] | None = None,
        row_count: int = 6,
        min_presence: float = MIN_BOTH_COLORS,
        min_ocr_confidence: float = 0.40,
        match_threshold: float = 0.82,
        match_margin: float = 0.08,
        ocr_refresh_ms: int = 500,
    ):
        if row_count < 1:
            raise ContractError("killfeed row_count must be positive")
        if ocr_refresh_ms < 1:
            raise ContractError("killfeed OCR refresh must be positive")
        for name, value in (
            ("min_presence", min_presence),
            ("min_ocr_confidence", min_ocr_confidence),
            ("match_threshold", match_threshold),
            ("match_margin", match_margin),
        ):
            _probability(f"killfeed {name}", value)
        self._ocr = ocr or _tesseract_ocr
        self._roi_ocr = roi_ocr or (_apple_vision_ocr if ocr is None else None)
        self._presence = row_presence or _structural_presence
        self._icons = icons or (lambda _pixels: None)
        self.row_count = row_count
        self.min_presence = min_presence
        self.min_ocr_confidence = min_ocr_confidence
        self.match_threshold = match_threshold
        self.match_margin = match_margin
        self.ocr_refresh_ms = ocr_refresh_ms
        self._cache_key: tuple[object, ...] | None = None
        self._cache_timestamp_ms: int | None = None
        self._cache_rows: tuple[KillfeedRow, ...] = ()
        self._cache_signatures: tuple[bytes, ...] = ()
        self._known_context: tuple[object, ...] | None = None
        self._known_keys: set[tuple[object, ...]] = set()
        self._pending_structure_ms: int | None = None

    def prove_text_recognition(self) -> None:
        """Stop with a plain error unless the built-in text recognition reads a known word."""

        if self._roi_ocr is _apple_vision_ocr:
            prove_text_recognition()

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
            self._cache_key, self._cache_timestamp_ms, self._cache_rows = None, None, ()
            self._cache_signatures = ()
            self._known_context, self._known_keys, self._pending_structure_ms = None, set(), None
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
            pixels = killfeed_pixels(frame, layout)
        except ContractError:
            self._cache_key, self._cache_timestamp_ms, self._cache_rows = None, None, ()
            self._cache_signatures = ()
            self._known_context, self._known_keys, self._pending_structure_ms = None, set(), None
            return KillfeedSample(
                frame.source_id,
                frame.timestamp_ms,
                round_id,
                CoverageState.UNKNOWN_LAYOUT,
                None,
                None,
                (),
            )
        crops, bounds = _localized_row_crops(pixels, self.row_count)
        cache_key = (
            frame.source_id,
            round_id,
            layout.layout_id,
            layout.layout_version,
            len(bounds),
        )
        context = cache_key[:-1]
        signatures = tuple(_row_name_signature(row) for row in crops) if bounds else ()
        if context != self._known_context:
            self._known_context, self._known_keys, self._pending_structure_ms = context, set(), None
        elif self._cache_timestamp_ms is not None and (
            cache_key != self._cache_key
            or (
                signatures
                and self._cache_signatures
                and not _similar_name_signatures(signatures, self._cache_signatures)
            )
        ):
            self._pending_structure_ms = frame.timestamp_ms
        if (
            bounds
            and cache_key == self._cache_key
            and _similar_name_signatures(signatures, self._cache_signatures)
            and self._cache_rows
            and self._cache_timestamp_ms is not None
            and frame.timestamp_ms - self._cache_timestamp_ms < self.ocr_refresh_ms
        ):
            return KillfeedSample(
                frame.source_id,
                frame.timestamp_ms,
                round_id,
                coverage,
                layout.layout_id,
                layout.layout_version,
                self._cache_rows,
            )
        try:
            roi_reads = self._roi_ocr(pixels, players) if self._roi_ocr else None
            if roi_reads is None or (not bounds and roi_reads):
                rows = [
                    row
                    for row_pixels in crops
                    if (row := self._read_row(row_pixels, players)) is not None
                ]
                rows = [self._with_named_image(pixels, row, roi_reads or (), players) for row in rows]
            else:
                rows = self._read_roi_rows(crops, bounds, roi_reads, players, pixels.shape[0])
            rows += self._teammate_rows(pixels, bounds, roi_reads or (), players)
        except _UnreadableOCR:
            return self.read(
                frame, layout, players, round_id=round_id, coverage=CoverageState.UNREADABLE
            )
        if frame.pixel_format == "rgb24":
            rows = [
                row if row.image is None else replace(row, image=row.image[:, :, ::-1])
                for row in rows
            ]
        unique = {row.key: row for row in rows}
        # The same opponent can kill a revived player while the first row still shows.
        above = {
            row.key: row
            for row in rows
            if row.image is not None
            and row is not unique[row.key]
            and row.top < unique[row.key].top
        }
        new_keys = unique.keys() - self._known_keys
        if new_keys:
            onset = (
                self._pending_structure_ms
                if self._pending_structure_ms is not None
                and frame.timestamp_ms - self._pending_structure_ms <= self.ocr_refresh_ms
                else frame.timestamp_ms
            )
            unique = {
                key: replace(
                    row,
                    first_seen_ms=onset,
                    evidence=tuple(
                        dict.fromkeys((*row.evidence, f"structural-onset:{onset}"))
                    ),
                )
                if key in new_keys
                else row
                for key, row in unique.items()
            }
            self._known_keys.update(new_keys)
            self._pending_structure_ms = None
        self._cache_key = cache_key if bounds else None
        self._cache_timestamp_ms = frame.timestamp_ms if bounds else None
        shown = (*above.values(), *unique.values())
        self._cache_rows = shown if bounds else ()
        self._cache_signatures = signatures
        return KillfeedSample(
            frame.source_id,
            frame.timestamp_ms,
            round_id,
            coverage,
            layout.layout_id,
            layout.layout_version,
            shown,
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
            killer = self._read_player(
                pixels,
                "killer",
                roster,
                ((0.18, 0.58), (0.32, 0.56), (0.12, 0.52)),
            )
            victim = self._read_player(
                pixels,
                "victim",
                roster,
                ((0.67, 0.98), (0.70, 0.86)),
            )
            if killer is None or victim is None:
                return None
            icon = self._icons(pixels[:, int(width * 0.35) : max(1, int(width * 0.65))])
        except _UnreadableOCR:
            raise
        except _ADAPTER_ERRORS:
            return None
        killer_read, killer_player, killer_crop = killer
        victim_read, victim_player, victim_crop = victim
        if icon is not None and not _valid_icon(icon):
            return None
        assists = self._assists(icon, roster, killer_player, victim_player)
        evidence = (
            f"crop-sha256:{_pixel_hash(pixels)}",
            f"ocr-raw:killer:{killer_read.text}",
            f"ocr-raw:victim:{victim_read.text}",
            f"ocr-crop:killer:{killer_crop}",
            f"ocr-crop:victim:{victim_crop}",
            *(icon.evidence if icon else ()),
        )
        return KillfeedRow(
            killer_player,
            victim_player,
            icon,
            assists,
            min(
                presence,
                killer_read.confidence,
                victim_read.confidence,
                icon.confidence if icon else 1.0,
            ),
            tuple(dict.fromkeys(evidence)),
            **_ring_meaning(killer_player, victim_player, pixels),
        )

    def _read_roi_rows(
        self,
        crops: tuple[Any, ...],
        bounds: tuple[tuple[int, int], ...],
        reads: tuple[OCRBox, ...],
        roster: tuple[RosterPlayer, ...],
        roi_height: int,
    ) -> list[KillfeedRow]:
        rows = []
        padding = _row_padding(roi_height, self.row_count)
        for pixels, (start, end) in zip(crops, bounds):
            matching = tuple(
                read
                for read in reads
                if start <= _middle_y(read) * roi_height < end
            )
            named = _killer_and_victim(matching, roster, row_height=1 / self.row_count)
            if named is None:
                continue
            presence = float(self._presence(pixels))
            if presence < self.min_presence:
                continue
            row = self._named_row(named, pixels, max(0, start - padding), presence, roster)
            if row is not None:
                rows.append(row)
        return rows

    def _teammate_rows(
        self,
        pixels: Any,
        bounds: tuple[tuple[int, int], ...],
        reads: tuple[OCRBox, ...],
        roster: tuple[RosterPlayer, ...],
    ) -> list[KillfeedRow]:
        """Read the rows between two teammates by their names: in one team color they show no band of two."""

        height, width = pixels.shape[:2]
        row_height = height / self.row_count
        lines: list[list[OCRBox]] = []
        for read in sorted(reads, key=_middle_y):
            middle = _middle_y(read) * height
            if any(start <= middle < end for start, end in bounds):
                continue
            if lines and middle - _middle_y(lines[-1][0]) * height <= row_height / 2:
                lines[-1].append(read)
            else:
                lines.append([read])
        rows = []
        for line in lines:
            named = _killer_and_victim(line, roster, row_height=1 / self.row_count)
            if named is None or named[0][1].team_role != named[1][1].team_role:
                continue
            (killer_read, _), (victim_read, _) = named
            middle = (_middle_y(killer_read) + _middle_y(victim_read)) / 2 * height
            top, end = max(0, round(middle - row_height * 0.42)), round(middle + row_height * 0.42)
            crop = pixels[top:end]
            between = crop[:, int(killer_read.x * width) : int((victim_read.x + victim_read.width) * width)]
            color = max(float(mask.mean()) for masks in _team_color_masks(between) for mask in masks)
            row = self._named_row(named, crop, top, color, roster) if color >= TEAMMATE_MIN_COLOR else None
            if row is not None:
                rows.append(row)
        return rows

    def _named_row(
        self,
        named: tuple[tuple[OCRBox, RosterPlayer], tuple[OCRBox, RosterPlayer]],
        pixels: Any,
        top: int,
        presence: float,
        roster: tuple[RosterPlayer, ...],
    ) -> KillfeedRow | None:
        (killer_read, killer_player), (victim_read, victim_player) = named
        icon = self._icons(pixels[:, int(pixels.shape[1] * 0.35) : max(1, int(pixels.shape[1] * 0.65))])
        if icon is not None and not _valid_icon(icon):
            return None
        return KillfeedRow(
            killer_player,
            victim_player,
            icon,
            self._assists(icon, roster, killer_player, victim_player),
            min(
                presence,
                killer_read.confidence,
                victim_read.confidence,
                icon.confidence if icon else 1.0,
            ),
            (
                f"crop-sha256:{_pixel_hash(pixels)}",
                f"ocr-raw:killer:{killer_read.text}",
                f"ocr-raw:victim:{victim_read.text}",
                "ocr-crop:full-roi",
            ),
            **_ring_meaning(killer_player, victim_player, pixels),
            image=pixels.copy(),
            top=top,
        )

    def _with_named_image(
        self,
        pixels: Any,
        row: KillfeedRow,
        reads: tuple[OCRBox, ...],
        roster: tuple[RosterPlayer, ...],
    ) -> KillfeedRow:
        """Cut out a row whose color band was not found, using where its victim's name was read."""

        centers = [
            read.y + read.height / 2
            for read in reads
            if read.x + read.width / 2 >= 0.55
            and (match := _box_player((read,), roster)) is not None
            and match[1] == row.victim
        ]
        if len(centers) != 1:
            return row
        height = pixels.shape[0]
        half = height / self.row_count * 0.4
        center = centers[0] * height
        top = max(0, round(center - half))
        return replace(row, image=pixels[top : min(height, round(center + half))].copy(), top=top)

    def _read_player(
        self,
        pixels: Any,
        field: str,
        roster: tuple[RosterPlayer, ...],
        crops: tuple[tuple[float, float], ...],
    ) -> tuple[OCRRead, RosterPlayer, str] | None:
        width = pixels.shape[1]
        candidates = []
        for index, (start, end) in enumerate(crops):
            read = self._ocr(pixels[:, int(width * start) : int(width * end)], field)
            if not _valid_ocr(read) or read.confidence < self.min_ocr_confidence:
                continue
            player = resolve_roster_player(
                read.text,
                roster,
                threshold=self.match_threshold,
                margin=self.match_margin,
            )
            if player is None:
                continue
            value = (read, player, f"{start:.2f}-{end:.2f}")
            if index == 0:
                return value
            candidates.append(value)
        players = {row[1].player.casefold() for row in candidates}
        return max(candidates, key=lambda row: row[0].confidence) if len(players) == 1 else None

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
class RowSighting:
    """The first readable picture of a row, kept so its first appearance can be found."""

    row: KillfeedRow
    round_id: str
    first_ms: int
    read_ms: int
    last_ms: int
    # An earlier row with the same names, if there is one. For a kill it can be a knockdown whose
    # icon may just be unclear.
    follows: RowSighting | None = None
    # Whether two rows with these names were on screen at once, and this is the lower or the upper one.
    beside: bool = False
    upper: bool = False
    # Whether any picture of the row showed that the victim may come back, also one from after its kill was made.
    comes_back: bool = False
    # Height of the row where it was last seen. A row only ever moves up, so one below that place is another.
    top: int = 0

    @property
    def unclear(self) -> bool:
        return self.follows is not None and self.follows.row.knockdown and not self.row.knockdown

    @property
    def revive(self) -> bool:
        """Whether the picture is one of a revive. A row in both team colors is a kill with a misread name."""

        return (
            self.row.teammates
            and self.comes_back
            and self.row.image is not None
            and _structural_presence(self.row.image) < MIN_BOTH_COLORS
        )


@dataclass
class _ActiveRow:
    row: KillfeedRow
    first_ms: int
    last_ms: int
    evidence: list[str]
    confidence: float
    sighting: RowSighting


class KillfeedTracker:
    """Turn persistent live rows into one first-seen/last-visible kill fact."""

    def __init__(self, *, max_gap_ms: int = 5_000) -> None:
        if max_gap_ms < 0:
            raise ContractError("killfeed gap tolerance must be non-negative")
        self.max_gap_ms = max_gap_ms
        self._context: tuple[str, str, str | None, str | None] | None = None
        self._active: dict[tuple[object, ...], _ActiveRow] = {}
        # Rows that must not count (again).
        self._blocked: dict[tuple[object, ...], RowSighting] = {}
        self._prime = False
        self._last_ms: int | None = None
        self.sightings: dict[str, RowSighting] = {}
        # Every row between two opponents with a picture, also the ones that are not kills. A row that names two
        # teammates is kept apart, as it can be a moment's misread of one of these.
        self.rows_seen: list[RowSighting] = []
        # Rows that name two players of one team.
        self.teammate_rows: list[RowSighting] = []

    def observe(self, sample: KillfeedSample) -> tuple[DetectedFact, ...]:
        """Track one sample. Whether a row falls inside its round is decided later, by its first frame."""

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
        if coverage != CoverageState.VISIBLE:
            emitted.extend(self._suspend())
            self._prime = True
            return tuple(emitted)
        moved = self._context != context
        if moved:
            emitted.extend(self._suspend())
            self._context = context
        if sample.layout_id is None or sample.layout_version is None:
            raise ContractError("visible killfeed samples require a reviewed layout")
        keys = {row.key for row in sample.rows}
        if self._prime or moved:
            for row in sample.rows:
                # Only a picture can show when a row appeared that was there as reading began again.
                if row.key not in self._blocked and row.image is None:
                    self._blocked[row.key] = self._see(row, sample, sample.timestamp_ms)
            self._prime = False
        # One missed read does not make a new row: it stays blocked until it must have left the screen.
        self._blocked = {
            key: seen
            for key, seen in self._blocked.items()
            if key in keys or sample.timestamp_ms - seen.first_ms <= KILLFEED_ROW_LIFE_MS
        }
        for key, active in tuple(self._active.items()):
            if sample.timestamp_ms - active.last_ms > self.max_gap_ms:
                emitted.extend(self._finalize(key))

        upper: dict[tuple[object, ...], KillfeedRow] = {}
        lowest = {row.key: row for row in sample.rows}
        for row in sample.rows:
            if row is not lowest[row.key]:
                upper[row.key] = row
        for row in lowest.values():
            blocked, active = self._blocked.get(row.key), self._active.get(row.key)
            earlier = active.sighting if active else blocked
            above = upper.get(row.key)
            follows = None
            if (
                (earlier is not None or above is not None)
                and row.image is not None
                and self._is_another(earlier, sample.timestamp_ms, above is not None)
            ):
                follows = earlier
                self._blocked.pop(row.key, None)
                if active is not None:
                    emitted.extend(self._finalize(row.key))
                blocked = active = None
                if above is not None:
                    # Either row may be the earlier one. The second look tells, by when each appeared.
                    follows = self._start(above, sample, follows, upper=True)
                    emitted.extend(self._finalize(row.key))
            if blocked is not None:
                blocked.last_ms, blocked.top = sample.timestamp_ms, row.top
                blocked.comes_back |= row.comes_back
                continue
            if active is None:
                knockdown = self._misread_knockdown(row, keys, sample.timestamp_ms)
                self._start(row, sample, knockdown or follows, beside=above is not None)
            else:
                knockdown = self._misread_knockdown(row, keys, sample.timestamp_ms)
                if active.sighting.unclear and knockdown is None:
                    active.sighting.follows = None
                active.last_ms = active.sighting.last_ms = sample.timestamp_ms
                active.sighting.top = row.top
                active.sighting.comes_back |= row.comes_back
                active.confidence = min(active.confidence, row.confidence)
                active.evidence = _bounded_evidence(active.evidence, row.evidence)
        return tuple(emitted)

    def _start(
        self,
        row: KillfeedRow,
        sample: KillfeedSample,
        follows: RowSighting | None,
        *,
        beside: bool = False,
        upper: bool = False,
    ) -> RowSighting:
        if row.first_seen_ms is not None and row.first_seen_ms > sample.timestamp_ms:
            raise ContractError("killfeed row first-seen time cannot be in the future")
        first_ms = (
            row.first_seen_ms
            if row.first_seen_ms is not None
            and sample.timestamp_ms - row.first_seen_ms <= self.max_gap_ms
            else sample.timestamp_ms
        )
        sighting = self._see(row, sample, first_ms, follows, beside=beside, upper=upper)
        self._active[row.key] = _ActiveRow(
            row,
            first_ms,
            sample.timestamp_ms,
            _bounded_evidence(row.evidence),
            row.confidence,
            sighting,
        )
        return sighting

    @staticmethod
    def _is_another(earlier: RowSighting | None, timestamp_ms: int, beside: bool) -> bool:
        """Say whether a row must be another one than the earlier row with the same names.

        No row lasts longer than its life, and `beside` means that two are on screen at once. A kill that may be a
        knockdown without its ring is as old as that knockdown.
        """

        def expired(row: RowSighting) -> bool:
            return timestamp_ms - row.first_ms > KILLFEED_ROW_LIFE_MS

        if earlier is None or expired(earlier.follows if earlier.unclear else earlier):
            return True
        return beside and not (earlier.beside and earlier.follows and not expired(earlier.follows))

    def _see(
        self,
        row: KillfeedRow,
        sample: KillfeedSample,
        first_ms: int,
        follows: RowSighting | None = None,
        **seen: bool,
    ) -> RowSighting:
        read_ms = sample.timestamp_ms
        sighting = RowSighting(
            row, sample.round_id, first_ms, read_ms, read_ms, follows, comes_back=row.comes_back, top=row.top, **seen
        )
        if row.image is not None and not row.teammates:
            self.rows_seen.append(sighting)
        return sighting

    def flush(self) -> tuple[DetectedFact, ...]:
        return tuple(self._finalize_all())

    def _misread_knockdown(
        self, row: KillfeedRow, keys: set[tuple[object, ...]], timestamp_ms: int
    ) -> RowSighting | None:
        """Return the knockdown that a kill row may be, when its icon is unclear in a frame.

        The icon can wash out over a bright background. Two rows for the same pair in one
        frame are a real knockdown followed by a real kill. When the knockdown is read again,
        the kill that was only an unclear icon is dropped. After a longer time it stays, with a sign
        that the victim may have come back.
        """

        twin_key = replace(row, knockdown=not row.knockdown).key
        twin = self._active.get(twin_key)
        if row.knockdown and twin_key not in keys and row.key not in self._active:
            kill = twin.sighting if twin else self._blocked.get(twin_key)
            if kill is not None and timestamp_ms - kill.first_ms <= KILLFEED_ROW_LIFE_MS:
                kill.comes_back = True
        if not row.knockdown and row.image is not None and twin_key not in keys:
            # The ring can stay lost for as long as the row shows. The second look tells whether this is that row.
            ring = twin.sighting if twin else self._blocked.get(twin_key)
            shown = ring is not None and (
                timestamp_ms - ring.first_ms <= KILLFEED_ROW_LIFE_MS
                or timestamp_ms - ring.last_ms <= KNOCKDOWN_MISREAD_MS
            )
            return ring if shown and row.top <= ring.top + len(row.image) / 2 else None
        if twin is None or twin_key in keys:
            return None
        if row.knockdown:
            if row.image is not None and timestamp_ms - twin.sighting.read_ms > KNOCKDOWN_MISREAD_MS and (
                row.top < twin.sighting.top - len(row.image) / 2
            ):
                # The knockdown shows above that kill, so the kill can be a row of its own that is not read now.
                return None
            if twin.sighting.unclear or (
                row.key not in self._active
                and timestamp_ms - twin.sighting.read_ms <= KNOCKDOWN_MISREAD_MS
            ):
                del self._active[twin_key]
            return None
        return twin.sighting if timestamp_ms - twin.last_ms <= KNOCKDOWN_MISREAD_MS else None

    def _suspend(self) -> list[DetectedFact]:
        """End every row where reading breaks off, and keep them from counting again after it."""

        for key, active in self._active.items():
            self._blocked[key] = active.sighting
        return self._finalize_all()

    def _finalize_all(self) -> list[DetectedFact]:
        return [fact for key in tuple(self._active) for fact in self._finalize(key)]

    def _finalize(self, key: tuple[object, ...]) -> tuple[DetectedFact, ...]:
        active = self._active.pop(key)
        if active.row.teammates:
            self.teammate_rows.append(active.sighting)
        if active.row.knockdown or active.row.teammates:
            return ()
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
        detection_id = kill_detection_id(source_id, round_id, active.first_ms, value)
        if detection_id in self.sightings:
            # Two rows with the same names, first read together.
            detection_id = kill_detection_id(source_id, round_id, active.first_ms, value, second=True)
        self.sightings[detection_id] = active.sighting
        fact = DetectedFact(
            detection_id,
            source_id,
            active.first_ms,
            ObservationKind.KILL,
            value,
            DetectorVersion("killfeed-roi", "1.4"),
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
        return (fact,)


def kill_detection_id(
    source_id: str, round_id: str, first_seen_ms: int, value: CombatEvent, *, second: bool = False
) -> str:
    identity = ":".join((source_id, round_id, str(first_seen_ms), value.killer, value.victim, *("second",) * second))
    return hashlib.sha256(identity.casefold().encode()).hexdigest()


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
    """Return the one player this text can name, or None.

    A few letters may be misread: most of a long name must be right, or all but one or two letters that look
    alike, as in Ilyuh for flyuh. It is never a guess: when the text may also be another player of either team,
    with two look-alike letters wrong or with one of those and one letter of any kind, only an exact name counts.
    """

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
    if not ranked:
        return None
    (score, player), others = ranked[0], ranked[1:]
    if others and score - others[0][0] < margin:
        return None
    name = _identity(player.player)
    if token == name:
        return player
    if any(
        _wrong_letters(token, _identity(other.player), unlike=1.5) < MAX_WRONG_LETTERS + 1
        for _, other in others
    ):
        return None
    allowed = min(MAX_WRONG_LETTERS, len(name) - MIN_RIGHT_LETTERS)
    look_alikes = _wrong_letters(token, name, unlike=MAX_WRONG_LETTERS + 1)
    return player if score >= threshold or look_alikes <= allowed else None


@lru_cache(maxsize=4_096)
def _wrong_letters(text: str, name: str, *, unlike: float) -> float:
    """Count the wrong, missing and extra letters of a misread name: a look-alike as 1, any other as `unlike`."""

    if abs(len(text) - len(name)) > MAX_WRONG_LETTERS:
        return MAX_WRONG_LETTERS + 1
    count = {(0, 0): 0}
    for row in range(len(text) + 1):
        for column in range(len(name) + 1):
            ways = []
            for tall, wide in ((1, 1), (1, 2), (2, 1), (1, 0), (0, 1)):
                if row < tall or column < wide:
                    continue
                seen, meant = text[row - tall : row], name[column - wide : column]
                if seen == meant:
                    cost = 0
                elif frozenset((seen, meant)) in _LOOKALIKES:
                    cost = max(tall, wide)
                elif tall + wide <= 2:
                    cost = unlike
                else:
                    continue
                ways.append(count[row - tall, column - wide] + cost)
            count.setdefault((row, column), min(ways, default=0))
    return count[len(text), len(name)]


def _killer_and_victim(
    reads: Iterable[OCRBox], roster: tuple[RosterPlayer, ...], *, row_height: float
) -> tuple[tuple[OCRBox, RosterPlayer], tuple[OCRBox, RosterPlayer]] | None:
    """Return the two players a row names, the killer on the left, or None when it is no clear kill.

    With one name unread, a stray name nearby or a name of the next row could take its place. So the
    victim must stand in the right part of the row, and both names at the same height.
    """

    named: dict[str, list[tuple[OCRBox, RosterPlayer]]] = {}
    for read in reads:
        if (match := _box_player((read,), roster)) is not None:
            named.setdefault(match[1].player, []).append(match)
    if len(named) != 2:
        return None

    def middles(matches: list[tuple[OCRBox, RosterPlayer]]) -> list[float]:
        return [read.x + read.width / 2 for read, _ in matches]

    left, right = sorted(named.values(), key=lambda matches: min(middles(matches)))
    if max(middles(left)) >= min(middles(right)) or min(middles(right)) < VICTIM_MIN_X:
        return None
    killer, victim = (max(matches, key=lambda row: row[0].confidence) for matches in (left, right))
    if abs(_middle_y(killer[0]) - _middle_y(victim[0])) > row_height / 2:
        return None
    return killer, victim


def _middle_y(read: OCRBox) -> float:
    return read.y + read.height / 2


def _box_player(
    reads: Iterable[OCRBox], roster: tuple[RosterPlayer, ...]
) -> tuple[OCRBox, RosterPlayer] | None:
    matches = []
    for read in reads:
        players = {
            player
            for token in (read.text, *read.text.split())
            if (player := resolve_roster_player(token, roster)) is not None
        }
        if len(players) == 1:
            matches.append((read, players.pop()))
    unique = {player.player.casefold() for _, player in matches}
    return max(matches, key=lambda row: row[0].confidence) if len(unique) == 1 else None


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


def killfeed_pixels(frame: Frame, layout: LayoutProfile) -> Any:
    """Cut out the killfeed, enlarged as its layout asks. Small names are read better that way."""

    pixels = crop_region(frame, layout, "killfeed").pixels
    if layout.killfeed_scale == 1:
        return pixels
    import cv2

    return cv2.resize(
        pixels, None, fx=layout.killfeed_scale, fy=layout.killfeed_scale, interpolation=cv2.INTER_CUBIC
    )


def _pixel_hash(pixels: Any) -> str:
    return hashlib.sha256(pixels.tobytes()).hexdigest()


def _row_name_signature(pixels: Any) -> bytes:
    import cv2
    import numpy as np

    image = np.asarray(pixels, dtype=np.uint8)
    width = image.shape[1]
    names = np.concatenate(
        (image[:, int(width * 0.12) : int(width * 0.58)], image[:, int(width * 0.67) : int(width * 0.98)]),
        axis=1,
    )
    maximum, minimum = names.max(axis=2), names.min(axis=2)
    white = ((maximum > 150) & (maximum - minimum < 75)).astype(np.uint8)
    reduced = cv2.resize(white, (96, 12), interpolation=cv2.INTER_AREA) > 0.20
    return np.packbits(reduced).tobytes()


def _similar_name_signatures(
    current: tuple[bytes, ...], previous: tuple[bytes, ...], *, max_change: float = 0.10
) -> bool:
    if not current or len(current) != len(previous):
        return False
    changed = sum(
        bin(left ^ right).count("1")
        for one, two in zip(current, previous)
        for left, right in zip(one, two)
    )
    return changed / (len(current) * len(current[0]) * 8) <= max_change


def _bounded_evidence(*groups: Iterable[str], limit: int = 16) -> list[str]:
    evidence = list(dict.fromkeys(item for group in groups for item in group))
    if len(evidence) <= limit:
        return evidence
    keep = limit // 2
    return evidence[:keep] + evidence[-(limit - keep) :]


def _team_color_masks(pixels: Any):
    import cv2

    for conversion in (cv2.COLOR_BGR2HSV, cv2.COLOR_RGB2HSV):
        hue, saturation, value = cv2.split(cv2.cvtColor(pixels, conversion))
        red = ((hue < 15) | (hue > 165)) & (saturation > 50) & (value > 75)
        teal = (hue > 65) & (hue < 110) & (saturation > 25) & (value > 75)
        yield red, teal


def _localized_row_crops(
    pixels: Any, row_count: int
) -> tuple[tuple[Any, ...], tuple[tuple[int, int], ...]]:
    height = pixels.shape[0]
    expected_height = height / row_count
    candidates = []
    try:
        for red, teal in _team_color_masks(pixels):
            strength = red.mean(axis=1).clip(max=teal.mean(axis=1))
            active = strength > 0.03
            bounds = []
            start = None
            for index, present in enumerate((*active, False)):
                if present and start is None:
                    start = index
                elif not present and start is not None:
                    if expected_height * 0.4 <= index - start <= expected_height * 1.5:
                        bounds.append((start, index))
                    start = None
            candidates.append((sum(float(strength[start:end].sum()) for start, end in bounds), bounds))
    except (AttributeError, ImportError, TypeError, ValueError):
        candidates = []
    bounds = tuple(max(candidates, default=(0.0, []), key=lambda row: row[0])[1][:row_count])
    if bounds:
        padding = _row_padding(height, row_count)
        return (
            tuple(
                pixels[max(0, start - padding) : min(height, end + padding)]
                for start, end in bounds
            ),
            bounds,
        )
    return (
        tuple(
            pixels[
                round(index * height / row_count) : round((index + 1) * height / row_count)
            ]
            for index in range(row_count)
        ),
        (),
    )


def _row_padding(height: int, row_count: int) -> int:
    return max(1, round(height / row_count * 0.05))


def _row_crops(pixels: Any, row_count: int) -> tuple[Any, ...]:
    return _localized_row_crops(pixels, row_count)[0]


def _structural_presence(pixels: Any) -> float:
    # VCT kill rows contain both team-color panels; checking both channel orders keeps
    # OpenCV BGR and VideoToolbox RGB frames on the same cheap gate.
    try:
        scores = []
        for red, teal in _team_color_masks(pixels):
            red, teal = red.mean(), teal.mean()
            scores.append(min(float(red), float(teal)))
        return min(1.0, max(scores) * 5.0)
    except (AttributeError, ImportError, TypeError, ValueError):
        return 0.0


def _ring_meaning(killer: RosterPlayer, victim: RosterPlayer, pixels: Any) -> dict[str, bool]:
    """Say what a ring beside the victim means for the row: no death, or a kill that a person must check."""

    if killer.team_role == victim.team_role:
        revive = _identity(killer.agent or "") == _REVIVER_AGENT
        return {
            "comes_back": revive
            or _ring_strength(pixels, contrast=_REVIVE_RING_CONTRAST) >= KNOCKDOWN_MIN_RING
        }
    ring = _ring_strength(pixels) >= KNOCKDOWN_MIN_RING
    no_death = _identity(victim.agent or "") in _RING_IS_NO_DEATH
    return {"knockdown": ring and no_death, "comes_back": ring}


def _ring_strength(pixels: Any, *, contrast: int = _RING_CONTRAST) -> float:
    """Return how much of a light circle, as tall as the row, shows in the middle of a row.

    Each candidate is scored by the share of its outline that is light and clearly lighter
    than the area just inside it, which weapon and headshot icons and names do not reach.
    """

    import numpy as np

    light = np.asarray(pixels).min(axis=2).astype(np.int16)
    height, width = light.shape
    columns = np.arange(int(width * 0.35), int(width * 0.85))
    if height < 8 or not columns.size:
        return 0.0
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    best = 0.0
    for radius in np.arange(0.46, 0.65, 0.03) * height:
        for center in (height - 1) / 2 + np.array((-1.0, 0.0, 1.0)):
            inside_crop = np.abs(np.rint(center + radius * np.sin(angles)) - (height - 1) / 2) <= (
                height - 1
            ) / 2

            def sample(distance: float) -> Any:
                y = np.rint(center + distance * np.sin(angles[inside_crop])).astype(int)
                x = np.rint(distance * np.cos(angles[inside_crop])).astype(int)
                return light[
                    np.clip(y, 0, height - 1)[None, :],
                    np.clip(columns[:, None] + x[None, :], 0, width - 1),
                ]

            outline = np.maximum.reduce([sample(radius + step) for step in (-1, 0, 1)])
            inside = sample(radius * 0.76)
            share = ((outline > 150) & (outline - inside > contrast)).mean(axis=1).max()
            best = max(best, float(share))
    return best


def _tesseract_ocr(pixels: Any, _field: str) -> OCRRead:
    """Import optional OCR only when this lane is used."""

    try:
        import pytesseract

        result = pytesseract.image_to_data(
            pixels, config=_NAME_OCR, output_type=pytesseract.Output.DICT, timeout=2.0
        )
        values = []
        for text, confidence in zip(result.get("text", ()), result.get("conf", ())):
            text, confidence = str(text).strip(), float(confidence)
            token = _identity(text)
            if token and confidence >= 0:
                values.append((text, confidence / 100, len(token)))
        text, confidence, _ = max(values, key=lambda row: (row[2], row[1]), default=("", 0.0, 0))
        return OCRRead(text, confidence)
    except _ADAPTER_ERRORS as error:
        if isinstance(error, ImportError) or type(error).__name__ == "TesseractNotFoundError":
            raise _NoTextReader("Tesseract is not installed") from error
        raise _UnreadableOCR("killfeed OCR could not complete") from error


@lru_cache(maxsize=1)
def _apple_vision_modules() -> tuple[object, ...] | None:
    try:
        from Foundation import NSArray, NSData, NSString
        from objc import autorelease_pool
        from Quartz import CIImage
        from Vision import (
            VNImageRequestHandler,
            VNRecognizeTextRequest,
            VNRequestTextRecognitionLevelAccurate,
        )
    except ImportError:
        return None

    def native_list(values: Iterable[Any]) -> object:
        # macOS can release these on its own thread after Python has shut down. Releasing a Python
        # object there kills the process, so every list and text is copied into a macOS one.
        return NSArray.arrayWithArray_(
            [NSString.stringWithString_(value) if isinstance(value, str) else value for value in values]
        )

    return (
        NSData,
        CIImage,
        VNImageRequestHandler,
        VNRecognizeTextRequest,
        VNRequestTextRecognitionLevelAccurate,
        native_list,
        autorelease_pool,
    )


def prove_text_recognition(
    *,
    timeout_s: float = TEXT_CHECK_TIMEOUT_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Read a generated image with a known word, waiting for macOS to load its text model.

    The first request on a busy computer can take about a minute or fail outright. A failed
    request looks like a frame without names, so nothing may be read before this passes.
    """

    import cv2
    import numpy as np

    image = np.zeros((90, 420, 3), dtype=np.uint8)
    cv2.putText(
        image, TEXT_CHECK_WORD, (24, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4, cv2.LINE_AA
    )
    deadline = clock() + timeout_s
    while True:
        try:
            boxes = _apple_vision_ocr(image, ())
            text = (
                _tesseract_ocr(image, "check").text
                if boxes is None
                else " ".join(box.text for box in boxes)
            )
            if TEXT_CHECK_WORD.casefold() in _identity(text):
                return
            problem = f"it read {text!r} instead of {TEXT_CHECK_WORD!r}"
        except _NoTextReader as error:
            raise TextRecognitionUnavailable(NO_TEXT_READER) from error
        except _UnreadableOCR as error:
            cause = error.__cause__ or error
            problem = f"{type(cause).__name__}: {cause}"
        if clock() + TEXT_CHECK_RETRY_S > deadline:
            raise TextRecognitionUnavailable(
                "Text recognition is not working on this computer, so kills cannot be read. "
                f"A test image could not be read within {round(timeout_s)} seconds ({problem}). "
                "Nothing was analyzed. Quit and reopen the app, then run this video again."
            )
        sleep(TEXT_CHECK_RETRY_S)


def _apple_vision_ocr(
    pixels: Any, roster: tuple[RosterPlayer, ...], language: str = "en-US"
) -> tuple[OCRBox, ...] | None:
    """Read the complete killfeed in one native macOS Vision request."""

    modules = _apple_vision_modules()
    if modules is None:
        return None
    *native, autorelease_pool = modules
    # Every request leaves an image buffer in the pool of its thread, and macOS gives a process 16384 of them.
    # A thread of Python never empties that pool.
    with autorelease_pool():
        return _native_text(native, pixels, roster, language)


def _native_text(
    native: Iterable[Any], pixels: Any, roster: tuple[RosterPlayer, ...], language: str
) -> tuple[OCRBox, ...]:
    """Read a picture with macOS objects, none of which are in what this returns."""

    NSData, CIImage, VNImageRequestHandler, VNRecognizeTextRequest, accurate, native_list = native
    try:
        import cv2

        encoded = cv2.imencode(".png", pixels)[1].tobytes()
        image = CIImage.imageWithData_(NSData.dataWithBytes_length_(encoded, len(encoded)))
        if image is None:
            raise ValueError("native OCR image could not be created")
        request = VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(accurate)
        if language != "en-US" and language not in request.supportedRecognitionLanguagesAndReturnError_(None)[0]:
            # macOS gives no error for a language it lacks. It reads English instead.
            raise TextRecognitionUnavailable(NO_CHINESE)
        request.setUsesLanguageCorrection_(False)
        request.setRecognitionLanguages_(native_list([language]))
        request.setCustomWords_(native_list(player.player for player in roster))
        request.setMinimumTextHeight_(0.025)
        handler = VNImageRequestHandler.alloc().initWithCIImage_options_(image, None)
        succeeded, error = handler.performRequests_error_(native_list([request]), None)
        if not succeeded or error is not None:
            raise RuntimeError("native OCR request could not complete")
        reads = []
        for observation in request.results() or ():
            candidates = observation.topCandidates_(1)
            if not candidates:
                continue
            candidate = candidates[0]
            box = observation.boundingBox()
            x = min(1.0, max(0.0, float(box.origin.x)))
            y = min(1.0, max(0.0, float(1 - box.origin.y - box.size.height)))
            width = min(1.0 - x, max(0.0, float(box.size.width)))
            height = min(1.0 - y, max(0.0, float(box.size.height)))
            if width <= 0 or height <= 0:
                continue
            reads.append(
                OCRBox(
                    str(candidate.string()),
                    float(candidate.confidence()),
                    x,
                    y,
                    width,
                    height,
                )
            )
        return tuple(reads)
    except TextRecognitionUnavailable:
        raise
    except Exception as error:
        raise _UnreadableOCR("native killfeed OCR could not complete") from error
