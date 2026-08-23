from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pytesseract

from cv_processing.scoreboard_detector import ReplayDetector, ScoreboardDetector

from ..indexer import IndexSample, MetadataCatalog
from .broadcast_signals import BroadcastSample
from .contract import Frame
from .decode import DecodeInterval, DecodePlan, decode_selective
from .hud import HUDSignal, TimerMode


_TOKEN = re.compile(r"[^a-z0-9]+")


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
    ):
        if duration_ms < 1:
            raise ValueError("video duration must be positive")
        step_ms = max(1_000, math.ceil(duration_ms / max_samples))
        self.source = source
        self.source_sha256 = source_sha256
        self.timestamps = tuple(
            DecodeInterval(0, max(0, duration_ms - 1), step_ms).timestamps()
        )
        self.chunk_size = min(chunk_size, max(8, len(self.timestamps) // 4))
        self.detector = BroadcastCandidateDetector(metadata)
        self.summary: dict[str, object] = {
            "planned_frames": len(self.timestamps),
            "decoded_frames": 0,
            "chunks": 0,
            "decode_ms": 0.0,
            "backends": [],
        }
        self._consumed = False

    def __iter__(self) -> Iterator[IndexSample]:
        if self._consumed:
            raise RuntimeError("automatic candidate stream can only be consumed once")
        self._consumed = True
        for offset in range(0, len(self.timestamps), self.chunk_size):
            plan = DecodePlan.requested(
                timestamps_ms=self.timestamps[offset : offset + self.chunk_size]
            )
            decoded = decode_selective(
                self.source, plan, source_id=self.source_sha256
            )
            self.summary["chunks"] = int(self.summary["chunks"]) + 1
            self.summary["decoded_frames"] = int(self.summary["decoded_frames"]) + len(
                decoded.frames
            )
            self.summary["decode_ms"] = float(self.summary["decode_ms"]) + decoded.stats.decode_ms
            backends = self.summary["backends"]
            if isinstance(backends, list) and decoded.stats.backend not in backends:
                backends.append(decoded.stats.backend)
            for frame in decoded.frames:
                yield self.detector.detect(frame, source_sha256=self.source_sha256)


class BroadcastCandidateDetector:
    """Conservative OCR/template adapter; outputs candidates, never official Rounds."""

    def __init__(self, metadata: MetadataCatalog):
        self.metadata = metadata
        self.replay = ReplayDetector()
        self.seen_live = False
        self.maps = tuple(
            dict.fromkeys(name for series in metadata.series for name in series.maps)
        )

    def detect(self, frame: Frame, *, source_sha256: str) -> IndexSample:
        pixels = _bgr(frame)
        scoreboard = _scoreboard(pixels)
        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
        text = _ocr(ScoreboardDetector._preprocess(self, gray_to_bgr(gray)))
        token = _identity(text)
        replay = _replay(self.replay, pixels)
        structural_overlay, structural_slate = _layout_candidates(gray)
        official_map = next(
            (name for name in self.maps if _identity(name) in token), None
        )
        teams = _matched_teams(token, self.metadata)
        unique_series = self.metadata.series[0] if len(self.metadata.series) == 1 else None
        overlay = (
            scoreboard.round_number is not None
            or scoreboard.time_seconds is not None
            or structural_overlay
        )
        if overlay:
            self.seen_live = True
        if not teams and unique_series is not None and overlay:
            teams = tuple(sorted(unique_series.teams))
        if official_map is None and unique_series is not None and len(unique_series.maps) == 1:
            official_map = unique_series.maps[0]
        pre_map = (
            official_map is not None
            and any(marker in token for marker in ("map", "agentselect", "pick"))
            and not overlay
        ) or (structural_slate and not self.seen_live)
        post_map = any(
            marker in token for marker in ("mapcomplete", "finalscore", "victory")
        ) or (structural_slate and self.seen_live and not overlay)
        confidence = 0.0
        evidence = [f"timestamp:{source_sha256}:{frame.timestamp_ms}"]
        if replay:
            confidence = 0.9
            evidence.append("replay_detector")
        elif overlay:
            confidence = 0.85
            evidence.append(
                "scoreboard_ocr"
                if scoreboard.round_number is not None or scoreboard.time_seconds is not None
                else "scoreboard_layout_candidate"
            )
        elif pre_map or post_map:
            confidence = 0.85
            evidence.append("slate_ocr" if token else "slate_layout_candidate")
        else:
            evidence.append("broadcast_candidates_insufficient")
        hud = HUDSignal(
            timestamp_ms=frame.timestamp_ms,
            overlay_present=overlay,
            timer_seconds=scoreboard.time_seconds,
            timer_mode=(TimerMode.LIVE if scoreboard.time_seconds is not None else None),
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


def _scoreboard(pixels: np.ndarray):
    try:
        return ScoreboardDetector(pixels.shape).parse(pixels)
    except (pytesseract.TesseractNotFoundError, RuntimeError):
        from cv_processing.scoreboard_detector import ScoreboardInfo

        return ScoreboardInfo(None, None, False)


def _ocr(pixels: np.ndarray) -> str:
    try:
        return pytesseract.image_to_string(pixels, config="--psm 6 --oem 3") or ""
    except (pytesseract.TesseractNotFoundError, RuntimeError):
        return ""


def _replay(detector: ReplayDetector, pixels: np.ndarray) -> bool:
    try:
        return detector.is_replay(pixels)
    except (pytesseract.TesseractNotFoundError, RuntimeError):
        return False


def _layout_candidates(gray: np.ndarray) -> tuple[bool, bool]:
    height, width = gray.shape
    top = gray[: max(1, int(height * 0.12)), int(width * 0.2) : int(width * 0.8)]
    center = gray[int(height * 0.2) : int(height * 0.8), int(width * 0.15) : int(width * 0.85)]
    top_ink = cv2.countNonZero(top) / top.size
    center_ink = cv2.countNonZero(center) / center.size
    return 0.005 <= top_ink <= 0.35, center_ink >= 0.002


def _bgr(frame: Frame) -> np.ndarray:
    pixels = np.asarray(frame.pixels, dtype=np.uint8)
    if pixels.ndim == 1:
        pixels = pixels.reshape(frame.height, frame.width, 3)
    if pixels.shape != (frame.height, frame.width, 3):
        raise ValueError("decoded frame has an unexpected shape")
    return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR) if frame.pixel_format == "rgb24" else pixels


def gray_to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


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
