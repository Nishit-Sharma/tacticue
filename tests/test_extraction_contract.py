import gc
import hashlib
import json
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np

from wayfinder.extraction import (
    CPUFP32Runner,
    ContractError,
    DecodeInterval,
    DecodePlan,
    DecodeStats,
    Frame,
    ModelManifest,
    RawDetection,
    RawModelOutput,
    Tensor,
    UntrustedCheckpointError,
    decode_selective,
)
from wayfinder.extraction.automatic_broadcast import AutomaticCandidateStream
from wayfinder.extraction.decode import (
    _ffmpeg_select_expression,
    _seek_groups,
    probe_readable_end_ms,
    visit_selective,
)
from wayfinder.indexer import MetadataCatalog, SeriesMetadata


FIXTURE = Path(__file__).parent / "fixtures" / "extraction" / "reviewed_output.json"


class FakeCapture:
    def __init__(self, fps=30.0, width=1920, height=1080):
        self.fps = fps
        self.width = width
        self.height = height
        self.position = 0
        self.seeks = []
        self.reads = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return {
            0: self.position * 1000 / self.fps,
            3: self.width,
            4: self.height,
            5: self.fps,
        }.get(prop, 0)

    def set(self, prop, value):
        if prop != 1:
            return False
        self.position = int(value)
        self.seeks.append(self.position)
        return True

    def read(self):
        self.reads += 1
        return True, ("frame", self.position)

    def release(self):
        self.released = True


class ArrayCapture(FakeCapture):
    def __init__(self, **values):
        super().__init__(width=64, height=36, **values)

    def read(self):
        self.reads += 1
        return True, np.full((self.height, self.width, 3), self.position % 255, dtype=np.uint8)


class ProbeResult:
    returncode = 0
    stderr = ""
    stdout = json.dumps(
        {
            "frames": [
                {"best_effort_timestamp_time": "311.946"},
                {"best_effort_timestamp_time": "311.979"},
            ]
        }
    )


def manifest_payload(checkpoint_hash, *, labels=("target_player", "opponent_utility"), status="reviewed"):
    return {
        "contract_version": "1.0",
        "model_id": "reviewed-fixture-detector",
        "model_version": "1.0.0",
        "checkpoint_sha256": checkpoint_hash,
        "task": "minimap_objects",
        "class_labels": list(labels),
        "provenance": "tests/fixtures/extraction/reviewed_output.json",
        "review_status": status,
        "input": {"name": "images", "shape": [1, 3, 8, 8]},
        "output": {},
        "postprocessing": {
            "confidence_threshold": 0.5,
            "iou_threshold": 0.5,
            "max_detections": 10,
            "class_aware_nms": True,
        },
    }


class ExtractionContractTests(unittest.TestCase):
    def test_ffmpeg_selector_compresses_an_exact_arithmetic_frame_run(self):
        indices = tuple(range(0, 606, 6))

        expression = _ffmpeg_select_expression(indices)

        self.assertEqual(
            expression,
            "between(n\\,0\\,600)*not(mod(n-0\\,6))",
        )
        self.assertLess(len(expression), len("+".join(f"eq(n\\,{value})" for value in indices)))

    def test_sparse_videotoolbox_samples_seek_over_long_broadcast_gaps(self):
        self.assertEqual(
            _seek_groups((0, 30, 90_000, 90_030), 30.0),
            ((0, 30), (90_000, 90_030)),
        )

    @mock.patch("wayfinder.extraction.decode.shutil.which", return_value="/usr/bin/ffprobe")
    @mock.patch("wayfinder.extraction.decode.subprocess.run", return_value=ProbeResult())
    def test_readable_tail_uses_decoded_frame_not_container_duration(self, run, _which):
        self.assertEqual(
            probe_readable_end_ms("source.mp4", duration_ms=312_020), 311_979
        )
        self.assertIn("310.020%", run.call_args.args[0])

    def test_videotoolbox_backend_error_after_delivery_does_not_repeat_frames(self):
        frame = Frame("generated", 0, 0, 1, 1, np.zeros((1, 1, 3), dtype=np.uint8))
        seen = []

        def visit_backend(_source, _plan, visitor, **_values):
            visitor(frame)
            raise ContractError("backend failed after delivery")

        with (
            mock.patch(
                "wayfinder.extraction.decode._videotoolbox_gate",
                return_value=(True, None),
            ),
            mock.patch(
                "wayfinder.extraction.decode._visit_videotoolbox",
                side_effect=visit_backend,
            ),
            mock.patch("wayfinder.extraction.decode._visit_opencv") as opencv,
        ):
            with self.assertRaisesRegex(ContractError, "backend failed after delivery"):
                visit_selective(
                    "fixture.mp4",
                    DecodePlan.requested(timestamps_ms=(0,)),
                    lambda delivered: seen.append(delivered.frame_index),
                )
        self.assertEqual(seen, [0])
        opencv.assert_not_called()

    def test_videotoolbox_visitor_error_does_not_fall_back_and_repeat_frames(self):
        frame = Frame("generated", 0, 0, 1, 1, np.zeros((1, 1, 3), dtype=np.uint8))

        def visit_backend(_source, _plan, visitor, **_values):
            visitor(frame)

        def reject(_frame):
            raise ContractError("visitor failed")

        with (
            mock.patch(
                "wayfinder.extraction.decode._videotoolbox_gate",
                return_value=(True, None),
            ),
            mock.patch(
                "wayfinder.extraction.decode._visit_videotoolbox",
                side_effect=visit_backend,
            ),
            mock.patch("wayfinder.extraction.decode._visit_opencv") as opencv,
        ):
            with self.assertRaisesRegex(ContractError, "visitor failed"):
                visit_selective(
                    "fixture.mp4",
                    DecodePlan.requested(timestamps_ms=(0,)),
                    reject,
                )
        opencv.assert_not_called()

    def test_decode_visitor_preserves_order_empty_plan_and_callback_cleanup(self):
        capture = ArrayCapture(fps=10.0)
        seen = []
        stats, fps = visit_selective(
            "fixture.mp4",
            DecodePlan.requested(timestamps_ms=(100, 300)),
            lambda frame: seen.append((frame.frame_index, frame.timestamp_ms)),
            capture_factory=lambda _source: capture,
        )
        self.assertEqual(seen, [(1, 100), (3, 300)])
        self.assertEqual(stats.frames_read, 2)
        self.assertEqual(fps, 10.0)
        self.assertTrue(capture.released)

        empty = ArrayCapture(fps=10.0)
        empty_stats, _fps = visit_selective(
            "fixture.mp4",
            DecodePlan.requested(),
            lambda _frame: self.fail("empty plan visited a frame"),
            capture_factory=lambda _source: empty,
        )
        self.assertEqual(empty_stats.frames_read, 0)
        self.assertTrue(empty.released)

        failing = ArrayCapture(fps=10.0)

        def stop(_frame):
            raise RuntimeError("stop")

        with self.assertRaisesRegex(RuntimeError, "stop"):
            visit_selective(
                "fixture.mp4",
                DecodePlan.requested(timestamps_ms=(100,)),
                stop,
                capture_factory=lambda _source: failing,
            )
        self.assertTrue(failing.released)

    def test_automatic_stream_retains_samples_not_raw_decode_chunk(self):
        references = []
        peak_retained = 0

        def fake_visit(_source, plan, visitor, **_values):
            nonlocal peak_retained
            for index, timestamp_ms in enumerate(plan.timestamps_ms):
                pixels = np.zeros((36, 64, 3), dtype=np.uint8)
                references.append(weakref.ref(pixels))
                frame = Frame("generated", timestamp_ms, index, 64, 36, pixels)
                visitor(frame)
                peak_retained = max(
                    peak_retained, sum(reference() is not None for reference in references)
                )
                del frame, pixels
                gc.collect()
            return (
                DecodeStats(
                    len(plan.timestamps_ms),
                    len(plan.timestamps_ms),
                    len(plan.timestamps_ms),
                    0,
                    decode_ms=1.0,
                ),
                10.0,
            )

        metadata = MetadataCatalog(
            aliases={"fnatic": ("fnatic",), "giantx": ("giantx",)},
            series=(
                SeriesMetadata("fnatic-giantx", ("fnatic", "giantx"), ("Ascent",)),
            ),
        )
        stream = AutomaticCandidateStream(
            Path("generated.mp4"),
            source_sha256="a" * 64,
            duration_ms=16_000,
            metadata=metadata,
            ocr=lambda _pixels, _config: "",
        )
        with mock.patch(
            "wayfinder.extraction.automatic_broadcast.visit_selective", fake_visit
        ):
            samples = list(stream)

        self.assertEqual(len(samples), 16)
        self.assertEqual(peak_retained, 1)
        self.assertTrue(all(reference() is None for reference in references))
        self.assertEqual(stream.summary["peak_retained_frames"], 1)
        self.assertEqual(stream.summary["ocr_calls"], 0)
        self.assertEqual(stream.summary["planned_frames"], 16)
        self.assertEqual(stream.summary["decoded_frames"], 16)
        self.assertEqual(stream.summary["candidate_outputs"], 16)
        self.assertGreater(stream.summary["wall_ms"], 0)

    def test_cpu_fp32_output_is_deterministic_and_versioned(self):
        reviewed = json.loads(FIXTURE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "detector.pt"
            checkpoint.write_bytes(b"reviewed fixture checkpoint")
            checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            manifest = ModelManifest.from_mapping(manifest_payload(checkpoint_hash))
            frame = Frame(**reviewed["frame"], pixels=("reviewed", 1))

            def preprocess(_frame, spec):
                return Tensor(spec=spec, data=(0.0,) * 8, crop_xywh=(100, 50, 400, 400))

            def infer(_tensor):
                return RawModelOutput(
                    tuple(
                        RawDetection(
                            class_id=item["class_id"],
                            confidence=item["confidence"],
                            box_xyxy=tuple(item["box_xyxy"]),
                        )
                        for item in reviewed["raw_detections"]
                    )
                )

            runner = CPUFP32Runner(manifest, checkpoint, preprocess, infer)
            first = tuple(item.to_dict() for item in runner.run(frame))
            second = tuple(item.to_dict() for item in runner.run(frame))

            expected = reviewed["expected_detections"]
            for item in expected:
                item["model"]["checkpoint_sha256"] = checkpoint_hash

        self.assertEqual(first, second)
        self.assertEqual(first, tuple(expected))
        self.assertEqual(first[0]["schema_version"], "1.0")

    def test_unknown_checkpoint_metadata_and_class_ids_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "unknown.pt"
            checkpoint.write_bytes(b"unknown")
            with self.assertRaises(UntrustedCheckpointError):
                ModelManifest.from_checkpoint(checkpoint)

            checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            unreviewed = ModelManifest.from_mapping(
                manifest_payload(checkpoint_hash, labels=(), status="candidate")
            )
            with self.assertRaises(UntrustedCheckpointError):
                CPUFP32Runner(unreviewed, checkpoint, lambda *_: None, lambda *_: None)

            reviewed = ModelManifest.from_mapping(manifest_payload(checkpoint_hash))
            runner = CPUFP32Runner(
                reviewed,
                checkpoint,
                lambda _frame, spec: Tensor(spec, data=()),
                lambda _tensor: RawModelOutput((RawDetection(7, 0.9, (0, 0, 1, 1)),)),
            )
            with self.assertRaises(UntrustedCheckpointError):
                runner.run(Frame("source", 0, 0, 8, 8, pixels=None))

    def test_selective_decode_reads_only_planned_frames_with_one_frame_accuracy(self):
        capture = FakeCapture(fps=30.0)
        plan = DecodePlan.requested(
            timestamps_ms=(100, 101),
            intervals=(DecodeInterval(1_000, 1_100, 50),),
        )
        result = decode_selective(
            "fixture.mp4",
            plan,
            source_id="source-1",
            capture_factory=lambda _source: capture,
        )

        self.assertEqual(capture.seeks, [3, 30, 32, 33])
        self.assertEqual(result.stats.planned_frames, 4)
        self.assertEqual(result.stats.frames_read, 4)
        self.assertEqual(result.stats.copies, 0)
        self.assertEqual(capture.reads, 4)
        self.assertTrue(capture.released)
        for frame in result.frames:
            nearest_request = min(plan.timestamps_ms, key=lambda ts: abs(ts - frame.timestamp_ms))
            self.assertLessEqual(abs(frame.timestamp_ms - nearest_request), 1000 / result.fps)


if __name__ == "__main__":
    unittest.main()
