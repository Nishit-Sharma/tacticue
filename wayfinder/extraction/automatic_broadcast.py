from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np
import pytesseract

from ..indexer import IndexSample, MetadataCatalog
from .broadcast_signals import BroadcastSample
from .contract import Frame
from .decode import DecodeInterval, DecodePlan, visit_selective
from .hud import HUDSignal, TimerMode


_TOKEN = re.compile(r"[^a-z0-9]+")
_SCOREBOARD_OCR = "--psm 7 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:"
_CONTEXT_OCR = "--psm 6 --oem 3"
_ROUND_RE = re.compile(r"(?:ROUND|R0UND|RD)\s*(\d+)", re.IGNORECASE)
_TIME_RE = re.compile(r"(\d{1,2})[:](\d{2})")

# Optional pictures of a broadcast's replay banner. The repository ships none.
_TEMPLATES = Path(__file__).resolve().parents[2] / "templates"
_REPLAY_TEMPLATES = ("game_states/replay.png", "ui_elements/replay.png", "ui_elements/replay_br.png")
_REPLAY_TEMPLATE_MIN = 0.92

if _tesseract_cmd := os.environ.get("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd

# ponytail: generated fail-closed thresholds; tune only against a reviewed broadcast corpus.
_TEXT_EDGE_DENSITY = (0.002, 0.16)
_TEXT_FOREGROUND_DENSITY = (0.002, 0.35)
_TEXT_CONTRAST_MIN = 0.035
# ponytail: 128 sparse samples per exact map; raise if reviewed live-feed recall regresses.
_SOURCE_SEGMENT_MAX_SAMPLES = 128

OCRFunction = Callable[[np.ndarray, str], str]


@dataclass(frozen=True)
class LayoutEvidence:
    hud_candidate: bool
    slate_candidate: bool
    replay_candidate: bool
    confidence: float
    evidence: tuple[str, ...]


class AutomaticCandidateStream:
    def __init__(
        self,
        source: Path,
        *,
        source_sha256: str,
        duration_ms: int,
        metadata: MetadataCatalog,
        max_samples: int = 4_000,
        chunk_size: int = 128,
        ocr: OCRFunction | None = None,
    ):
        if duration_ms < 1:
            raise ValueError("video duration must be positive")
        self.source = source
        self.source_sha256 = source_sha256
        if metadata.source_segments:
            per_segment = min(
                _SOURCE_SEGMENT_MAX_SAMPLES,
                max(2, max_samples // len(metadata.source_segments)),
            )
            timestamps = []
            for segment in metadata.source_segments:
                step_ms = max(
                    1_000, math.ceil((segment.end_ms - segment.start_ms) / per_segment)
                )
                timestamps.extend(
                    DecodeInterval(
                        segment.start_ms,
                        max(segment.start_ms, segment.end_ms - step_ms),
                        step_ms,
                    ).timestamps()
                )
            self.timestamps = tuple(timestamps)
        else:
            step_ms = max(1_000, math.ceil(duration_ms / max_samples))
            self.timestamps = tuple(
                DecodeInterval(0, max(0, duration_ms - step_ms), step_ms).timestamps()
            )
        self.chunk_size = min(chunk_size, max(8, len(self.timestamps) // 4))
        self.detector = BroadcastCandidateDetector(metadata, ocr=ocr)
        self.summary: dict[str, object] = {
            "planned_frames": len(self.timestamps),
            "decoded_frames": 0,
            "chunks": 0,
            "decode_ms": 0.0,
            "wall_ms": 0.0,
            "backends": [],
            "ocr_calls": 0,
            "peak_retained_frames": 0,
            "candidate_outputs": 0,
        }
        self._consumed = False

    def __iter__(self) -> Iterator[IndexSample]:
        if self._consumed:
            raise RuntimeError("automatic candidate stream can only be consumed once")
        self._consumed = True
        last_ms = -1
        for offset in range(0, len(self.timestamps), self.chunk_size):
            started = time.perf_counter()
            plan = DecodePlan.requested(
                timestamps_ms=self.timestamps[offset : offset + self.chunk_size]
            )
            samples: list[IndexSample] = []

            def visit(frame):
                nonlocal last_ms
                # In a gap, the end of one chunk and the start of the next can both get the same picture.
                if frame.timestamp_ms > last_ms:
                    last_ms = frame.timestamp_ms
                    samples.append(self.detector.detect(frame, source_sha256=self.source_sha256))

            stats, _fps = visit_selective(
                self.source,
                plan,
                visit,
                source_id=self.source_sha256,
            )
            self.summary["chunks"] = int(self.summary["chunks"]) + 1
            self.summary["decoded_frames"] = int(self.summary["decoded_frames"]) + stats.frames_read
            self.summary["decode_ms"] = float(self.summary["decode_ms"]) + stats.decode_ms
            self.summary["ocr_calls"] = self.detector.ocr_calls
            self.summary["candidate_outputs"] = int(
                self.summary["candidate_outputs"]
            ) + len(samples)
            self.summary["wall_ms"] = float(self.summary["wall_ms"]) + (
                time.perf_counter() - started
            ) * 1_000
            if stats.frames_read:
                self.summary["peak_retained_frames"] = 1
            backends = self.summary["backends"]
            if isinstance(backends, list) and stats.backend not in backends:
                backends.append(stats.backend)
            yield from samples


class BroadcastCandidateDetector:
    """Conservative OCR/template adapter; outputs candidates, never official Rounds."""

    def __init__(self, metadata: MetadataCatalog, *, ocr: OCRFunction | None = None):
        self.metadata = metadata
        self.replay_templates = _load_replay_templates()
        self.maps = tuple(
            dict.fromkeys(name for series in metadata.series for name in series.maps)
        )
        self._ocr = ocr or _tesseract
        self.ocr_calls = 0

    def detect(self, frame: Frame, *, source_sha256: str) -> IndexSample:
        pixels = _bgr(frame)
        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
        layout = _layout_evidence(gray)
        scoreboard_text = ""
        if layout.hud_candidate:
            scoreboard_text = self._read(_scoreboard_crop(pixels), _SCOREBOARD_OCR)
        round_number, timer_seconds = _scoreboard_from_text(scoreboard_text)
        template_replay = _matches_template(gray, self.replay_templates)
        context_text = ""
        if layout.slate_candidate or (layout.replay_candidate and not template_replay):
            context_text = self._read(_ocr_ready(pixels), _CONTEXT_OCR)
        token = _identity(f"{scoreboard_text} {context_text}")
        replay = template_replay or "replay" in token or "highlight" in token
        official_map = next(
            (name for name in self.maps if _identity(name) in token), None
        )
        teams = _matched_teams(token, self.metadata)
        scoreboard_overlay = round_number is not None or timer_seconds is not None
        structural_overlay = layout.hud_candidate and not replay
        overlay = scoreboard_overlay or structural_overlay
        terminal_marker = (
            "mapcomplete" in token or "finalscore" in token
        ) and not replay and not overlay
        pre_map = (
            (
                "agentselect" in token
                or (
                    official_map is not None
                    and (
                        "mappick" in token
                        or ("map" in token and _identity(official_map) in token)
                    )
                )
            )
            and not overlay
            and not terminal_marker
        )
        # Structural layout and HUD loss are never terminal evidence.
        post_map = terminal_marker
        confidence = 0.0
        evidence = [f"timestamp:{source_sha256}:{frame.timestamp_ms}", *layout.evidence]
        if replay:
            confidence = 0.9
            evidence.append("replay_template" if template_replay else "replay_ocr")
        elif scoreboard_overlay:
            confidence = 0.85
            evidence.append("scoreboard_ocr")
        elif structural_overlay:
            confidence = 0.75
            evidence.append("structural_hud_fallback")
        elif pre_map or post_map:
            confidence = 0.85
            evidence.append("slate_ocr")
        else:
            evidence.append("broadcast_candidates_insufficient")
        hud = HUDSignal(
            timestamp_ms=frame.timestamp_ms,
            overlay_present=overlay,
            timer_seconds=timer_seconds,
            timer_mode=(TimerMode.LIVE if timer_seconds is not None else None),
            left_team_name=(teams[0] if len(teams) == 2 else None),
            right_team_name=(teams[1] if len(teams) == 2 else None),
            confidence=confidence,
            evidence=tuple(evidence),
        )
        return IndexSample(
            BroadcastSample(
                frame.timestamp_ms,
                hud=hud,
                observer_feed=overlay and not replay,
                replay_bug=replay,
                post_map_slate=post_map,
                map_or_agent_select_slate=pre_map,
                confidence=confidence,
                evidence=tuple(evidence),
            ),
            official_map=official_map,
            identity_confidence=(
                confidence if official_map and (len(teams) == 2 or pre_map or post_map) else 0.0
            ),
        )

    def _read(self, pixels: np.ndarray, config: str) -> str:
        self.ocr_calls += 1
        try:
            return self._ocr(pixels, config) or ""
        except (pytesseract.TesseractNotFoundError, RuntimeError):
            return ""


def _load_replay_templates() -> tuple[np.ndarray, ...]:
    paths = (_TEMPLATES / name for name in _REPLAY_TEMPLATES)
    images = (cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths if path.exists())
    return tuple(image for image in images if image is not None)


def _matches_template(gray: np.ndarray, templates: tuple[np.ndarray, ...]) -> bool:
    return any(
        cv2.minMaxLoc(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED))[1] >= _REPLAY_TEMPLATE_MIN
        for template in templates
        if gray.shape[0] >= template.shape[0] and gray.shape[1] >= template.shape[1]
    )


def _ocr_ready(pixels: np.ndarray) -> np.ndarray:
    """Black and white, with the strokes of each digit joined."""

    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    _threshold, binary = cv2.threshold(
        cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)


def _scoreboard_from_text(text: str) -> tuple[int | None, int | None]:
    """The round number and the seconds on the round timer."""

    round_number = None
    time_seconds = None
    match = _ROUND_RE.search(text)
    if match:
        round_number = int(match.group(1))
    match = _TIME_RE.search(text)
    if match:
        minutes, seconds = (int(value) for value in match.groups())
        if seconds < 60:
            time_seconds = minutes * 60 + seconds
    return round_number, time_seconds


def _tesseract(pixels: np.ndarray, config: str) -> str:
    return pytesseract.image_to_string(pixels, config=config, timeout=2.0) or ""


def _scoreboard_crop(pixels: np.ndarray) -> np.ndarray:
    """The top centre of the picture: half its width and a tenth of its height."""

    height, width = pixels.shape[:2]
    crop_width = int(width * 0.5)
    left = int((width - crop_width) / 2)
    return _ocr_ready(pixels[: int(height * 0.10), left : left + crop_width])


def _layout_evidence(gray: np.ndarray) -> LayoutEvidence:
    height, width = gray.shape
    hud = gray[: max(1, int(height * 0.14)), int(width * 0.2) : int(width * 0.8)]
    center = gray[int(height * 0.2) : int(height * 0.8), int(width * 0.15) : int(width * 0.85)]
    replay_bottom = gray[int(height * 0.6) :, int(width * 0.6) :]
    replay_mid = gray[
        int(height * 0.35) : int(height * 0.65),
        int(width * 0.25) : int(width * 0.75),
    ]
    hud_candidate, hud_values = _text_layout(hud)
    slate_candidate, slate_values = _text_layout(center)
    replay_bottom_candidate, replay_bottom_values = _text_layout(replay_bottom)
    replay_mid_candidate, replay_mid_values = _text_layout(replay_mid)
    replay_candidate = replay_bottom_candidate or replay_mid_candidate
    candidates = sum((hud_candidate, slate_candidate, replay_candidate))
    evidence = (
        f"layout:hud:{hud_values[0]:.4f}:{hud_values[1]:.4f}:{hud_values[2]:.4f}",
        f"layout:slate:{slate_values[0]:.4f}:{slate_values[1]:.4f}:{slate_values[2]:.4f}",
        "layout:replay:"
        f"{max(replay_bottom_values[0], replay_mid_values[0]):.4f}:"
        f"{max(replay_bottom_values[1], replay_mid_values[1]):.4f}:"
        f"{max(replay_bottom_values[2], replay_mid_values[2]):.4f}",
    )
    return LayoutEvidence(
        hud_candidate,
        slate_candidate,
        replay_candidate,
        min(0.9, candidates * 0.3),
        evidence,
    )


def _text_layout(gray: np.ndarray) -> tuple[bool, tuple[float, float, float]]:
    if not gray.size:
        return False, (0.0, 0.0, 0.0)
    edges = cv2.Canny(gray, 80, 180)
    edge_density = cv2.countNonZero(edges) / edges.size
    _threshold, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = cv2.countNonZero(binary) / binary.size
    foreground_density = min(ink, 1.0 - ink)
    contrast = float(gray.std()) / 127.5
    candidate = (
        _TEXT_EDGE_DENSITY[0] <= edge_density <= _TEXT_EDGE_DENSITY[1]
        and _TEXT_FOREGROUND_DENSITY[0]
        <= foreground_density
        <= _TEXT_FOREGROUND_DENSITY[1]
        and contrast >= _TEXT_CONTRAST_MIN
    )
    return candidate, (edge_density, foreground_density, contrast)


def _bgr(frame: Frame) -> np.ndarray:
    pixels = np.asarray(frame.pixels, dtype=np.uint8)
    if pixels.ndim == 1:
        pixels = pixels.reshape(frame.height, frame.width, 3)
    if pixels.shape != (frame.height, frame.width, 3):
        raise ValueError("decoded frame has an unexpected shape")
    return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR) if frame.pixel_format == "rgb24" else pixels


def _matched_teams(text: str, metadata: MetadataCatalog) -> tuple[str, ...]:
    matches = {
        team
        for alias, teams in metadata.aliases.items()
        if len(alias) >= 3 and alias in text
        for team in teams
    }
    return tuple(sorted(matches)) if len(matches) == 2 else ()


def _identity(value: str) -> str:
    return _TOKEN.sub("", value.casefold())
