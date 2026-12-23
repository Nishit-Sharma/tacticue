"""A generated broadcast whose killfeed rows, OCR failures and rounds are known exactly.

Only the macOS text recognition call is replaced. The reader, tracker, workflow, clips and
report are the real ones.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from backend.workflow import LocalWorkflowService
from tests.generated import decoded_once, made_once
from tests.test_end_to_end import _reviewed_manifest, _sample, _signal
from wayfinder.artifacts import ArtifactStore
from wayfinder.extraction import killfeed
from wayfinder.extraction.killfeed import OCRBox, _UnreadableOCR
from wayfinder.extraction.vision import load_production_vision_adapters
from wayfinder.recorded_context import default_recorded_context
from wayfinder.store import WayfinderStore


ROOT = Path(__file__).resolve().parents[1]
SERIES = "vct-emea-2025-stage2-koi-fnatic"
SECONDS = 28
FAILED_MARK = (255, 0, 0)
_FEED_X, _FEED_WIDTH, _FEED_HEIGHT = 880, 400, 240
_ROW_HEIGHT = 32


def players() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the recorded (target, opponent) players of the generated map."""

    compositions = default_recorded_context(ROOT).map_game_context(SERIES, 1)["compositions"]
    return tuple(compositions["fnatic"]), tuple(compositions["koi"])


def text_reader(pairs):
    """Read a row's names from its own drawn order mark, and fail where a frame is marked."""

    def recognize(pixels, roster):
        if not roster:
            return (OCRBox(killfeed.TEXT_CHECK_WORD, 1.0, 0.1, 0.1, 0.8, 0.8),)
        if pixels[-8:, :8, 0].mean() > 180 and pixels[-8:, :8, 2].mean() < 80:
            raise _UnreadableOCR("request failed")
        boxes = []
        for index, (killer, victim) in enumerate(pairs):
            top = 10 + index * 40
            if pixels[top + 4 : top + 12, 90:100].min() > 180:
                y, height = top / _FEED_HEIGHT, _ROW_HEIGHT / _FEED_HEIGHT
                boxes += [
                    OCRBox(killer, 0.99, 0.05, y, 0.30, height),
                    OCRBox(victim, 0.99, 0.70, y, 0.25, height),
                ]
        return tuple(boxes)

    return recognize


@made_once
def write_video(path: Path, *, rows, failed=()) -> None:
    """Draw row `i` at slot `i` between its (start, end) seconds, and mark the failed spans."""

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1280, 720))
    try:
        for index in range(SECONDS * 10):
            second = index / 10
            frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
            feed = frame[:_FEED_HEIGHT, _FEED_X:]
            for slot, (start, end) in enumerate(rows):
                if start <= second < end:
                    top = 10 + slot * 40
                    feed[top : top + _ROW_HEIGHT, : _FEED_WIDTH // 2] = (80, 80, 210)
                    feed[top : top + _ROW_HEIGHT, _FEED_WIDTH // 2 :] = (160, 180, 100)
                    feed[top + 2 : top + 14, 86:104] = 255
                    cv2.putText(feed, f"ROW {slot}", (290, top + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if any(start <= second < end for start, end in failed):
                feed[-16:, :16] = FAILED_MARK
            writer.write(frame)
    finally:
        writer.release()


def manifest(source_sha256: str, *, reviewed_ms: int) -> dict:
    """Round 1 is live from 2.2 s to 12 s and round 2 from 15.2 s to 24 s."""

    states = {0: "pre", 1: "pre", 13: "replay", 14: "replay", 26: "end", 27: "end"}
    value = _reviewed_manifest(source_sha256)
    observation = value["observations"][0]
    number = 1 if reviewed_ms < 13_000 else 2
    observation.update(id="reviewed-event", series_key=SERIES, round_number=number, timestamp_ms=reviewed_ms)
    aliases = value["metadata"]["aliases"]
    aliases.pop("giantx"), aliases.pop("gx")
    aliases.update(koi=["koi"], mkoi=["koi"])
    value["metadata"]["series"][0].update(key=SERIES, teams=["fnatic", "koi"])
    samples = [
        _sample(second * 1_000, states.get(second, "live"), official_map="Ascent" if second < 2 else None)
        for second in range(SECONDS)
    ]
    for sample in samples:
        sample["hud"]["right_team_name"] = "MKOI"
    value.pop("veto")
    return {
        **value,
        "end_ms": SECONDS * 1_000,
        "index_samples": samples,
        "observations": [observation],
        "round_signals": [
            _signal(2_100, "setup", 1, score=[0, 0], side="attack"),
            _signal(2_200, "live_start", 1, score=[0, 0], side="attack"),
            _signal(12_000, "round_outcome", 1, score=[1, 0], winner="Fnatic"),
            _signal(15_100, "setup", 2, score=[1, 0], side="attack"),
            _signal(15_200, "live_start", 2, score=[1, 0], side="attack"),
            _signal(24_000, "final_round_outcome", 2, score=[2, 0], winner="Fnatic"),
            _signal(26_100, "terminal_score", score=[2, 0]),
        ],
    }


@contextmanager
def analyzed(*, rows, failed=(), reviewed_ms=10_500, recognize=None, patches=()):
    """Run one generated video through the app's batch path and yield (service, batch, dossier)."""

    target, opponent = players()
    pairs = tuple(zip(target, opponent))[: len(rows)]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "map.mp4"
        write_video(source, rows=rows, failed=failed)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        Path(f"{source}.wayfinder.json").write_text(json.dumps(manifest(digest, reviewed_ms=reviewed_ms)))
        layouts = json.loads((ROOT / "data/vision/layouts.json").read_text())
        layouts["layouts"] = [
            {
                "layout_id": "generated-720p", "layout_version": "1.0", "package_id": "generated",
                "width": 1280, "height": 720, "source_sha256": [digest],
                "regions": {"killfeed": [_FEED_X / 1280, 0.0, _FEED_WIDTH / 1280, _FEED_HEIGHT / 720]},
            }
        ]
        layout_path = root / "layouts.json"
        layout_path.write_text(json.dumps(layouts))
        store = WayfinderStore(root / "wayfinder.sqlite3")
        with (
            decoded_once(),
            mock.patch.object(killfeed, "_apple_vision_ocr", recognize or text_reader(pairs)),
            mock.patch("wayfinder.extraction.vision._layout_path", return_value=layout_path),
            mock.patch("backend.workflow._layout_path", return_value=layout_path),
        ):
            for patch in patches:
                patch(root, source)
            try:
                service = LocalWorkflowService(
                    store, ArtifactStore(root / "artifacts"),
                    vision_adapters=load_production_vision_adapters(ROOT),
                )
                window = service.meta_windows()[0]["id"]
                batch = service.submit_batch(sources=[str(source)], target_team="Fnatic", meta_window_id=window)
                service.run_batch(batch["id"])
                yield service, service.batch(batch["id"]), service.dossier(target_team="Fnatic", meta_window_id=window)
            finally:
                store.close()
                mock.patch.stopall()
