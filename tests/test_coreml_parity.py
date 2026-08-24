import hashlib
import importlib.util
import json
import platform
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from wayfinder.accel import (
    BenchmarkReport,
    CoreMLRunner,
    ParityTolerance,
    StageReport,
    compare_detections,
    compare_records,
    write_coreml_artifact_manifest,
)
from wayfinder.extraction import (
    CPUFP32Runner,
    ContractError,
    DecodePlan,
    Frame,
    ModelManifest,
    RawDetection,
    RawModelOutput,
    Tensor,
    UntrustedCheckpointError,
    decode_selective,
    videotoolbox_available,
)


FIXTURE = Path(__file__).parent / "fixtures" / "extraction" / "reviewed_output.json"


def manifest_payload(checkpoint_hash):
    return {
        "contract_version": "1.0",
        "model_id": "reviewed-fixture-detector",
        "model_version": "1.0.0",
        "checkpoint_sha256": checkpoint_hash,
        "task": "minimap_objects",
        "class_labels": ["target_player", "opponent_utility"],
        "provenance": "tests/fixtures/extraction/reviewed_output.json",
        "review_status": "reviewed",
        "input": {"name": "images", "shape": [1, 3, 8, 8]},
        "output": {},
        "postprocessing": {
            "confidence_threshold": 0.5,
            "iou_threshold": 0.5,
            "max_detections": 10,
            "class_aware_nms": True,
        },
    }


class FakeCoreMLModel:
    def __init__(self, prediction):
        self.prediction = prediction

    def predict(self, inputs):
        if tuple(inputs) != ("images",):
            raise AssertionError("unexpected Core ML input")
        return self.prediction


class CoreMLParityTests(unittest.TestCase):
    def test_coreml_adapter_uses_exact_reference_postprocessing(self):
        reviewed = json.loads(FIXTURE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "detector.pt"
            checkpoint.write_bytes(b"reviewed fixture checkpoint")
            checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            manifest = ModelManifest.from_mapping(manifest_payload(checkpoint_hash))
            artifact = root / "detector.mlpackage"
            artifact.write_bytes(b"deterministic fake ML Program")
            write_coreml_artifact_manifest(
                artifact, manifest, provenance="deterministic reviewed test export"
            )
            frame = Frame(**reviewed["frame"], pixels=b"rgb", copy_count=1)

            def preprocess(_frame, spec):
                return Tensor(
                    spec=spec,
                    data=("reviewed", 1),
                    crop_xywh=(100, 50, 400, 400),
                    copy_count=1,
                )

            raw = RawModelOutput(
                tuple(
                    RawDetection(
                        class_id=item["class_id"],
                        confidence=item["confidence"],
                        box_xyxy=tuple(item["box_xyxy"]),
                    )
                    for item in reviewed["raw_detections"]
                )
            )
            reference = CPUFP32Runner(
                manifest, checkpoint, preprocess, lambda _tensor: raw
            ).run(frame)
            prediction = {
                "boxes": [[list(item.box_xyxy) for item in raw.detections]],
                "scores": [[item.confidence for item in raw.detections]],
                "class_ids": [[item.class_id for item in raw.detections]],
            }
            candidate_runner = CoreMLRunner(
                manifest,
                checkpoint,
                artifact,
                preprocess,
                predictor_factory=lambda *_: FakeCoreMLModel(prediction),
            )
            candidate = candidate_runner.run(frame)

        self.assertTrue(compare_detections(reference, candidate).passed)
        self.assertEqual(reference, candidate)
        self.assertEqual(candidate_runner.last_stats.backend, "coreml-adapter-test-double")
        self.assertFalse(candidate_runner.last_stats.optimized)
        self.assertFalse(candidate_runner.last_stats.device_placement_verified)
        self.assertEqual(candidate_runner.last_stats.copies, 2)
        self.assertIn("caller-visible", candidate_runner.last_stats.copy_count_scope)

    def test_coreml_artifact_hash_and_reviewed_checkpoint_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "detector.pt"
            checkpoint.write_bytes(b"reviewed")
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            manifest = ModelManifest.from_mapping(manifest_payload(digest))
            artifact = root / "detector.mlpackage"
            artifact.write_bytes(b"first")
            write_coreml_artifact_manifest(artifact, manifest, provenance="reviewed test")
            artifact.write_bytes(b"tampered")

            with self.assertRaises(UntrustedCheckpointError):
                CoreMLRunner(
                    manifest,
                    checkpoint,
                    artifact,
                    lambda _frame, spec: Tensor(spec, ()),
                    predictor_factory=lambda *_: FakeCoreMLModel({}),
                )

            artifact.write_bytes(b"first")
            metadata = write_coreml_artifact_manifest(
                artifact, manifest, provenance="reviewed test"
            )
            value = json.loads(metadata.read_text(encoding="utf-8"))
            value["class_labels"] = list(reversed(value["class_labels"]))
            metadata.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(UntrustedCheckpointError):
                CoreMLRunner(
                    manifest,
                    checkpoint,
                    artifact,
                    lambda _frame, spec: Tensor(spec, ()),
                    predictor_factory=lambda *_: FakeCoreMLModel({}),
                )

    def test_parity_reports_exact_detection_and_event_fields(self):
        reviewed = json.loads(FIXTURE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "detector.pt"
            checkpoint.write_bytes(b"reviewed")
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            manifest = ModelManifest.from_mapping(manifest_payload(digest))
            frame = Frame(**reviewed["frame"], pixels=None)
            preprocess = lambda _frame, spec: Tensor(spec, (), crop_xywh=(100, 50, 400, 400))
            outputs = tuple(
                RawDetection(item["class_id"], item["confidence"], tuple(item["box_xyxy"]))
                for item in reviewed["raw_detections"]
            )
            reference = CPUFP32Runner(
                manifest, checkpoint, preprocess, lambda _: RawModelOutput(outputs)
            ).run(frame)
            drifted_outputs = list(outputs)
            drifted_outputs[0] = RawDetection(1, 0.7, outputs[0].box_xyxy)
            drifted = CPUFP32Runner(
                manifest,
                checkpoint,
                preprocess,
                lambda _: RawModelOutput(tuple(drifted_outputs)),
            ).run(frame)

        report = compare_detections(
            reference, drifted, ParityTolerance(confidence_abs=0.01)
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.issues[0].field, "detections[0].class_id")
        events = compare_records([{"kind": "kill", "round": 1}], [{"kind": "kill", "round": 2}])
        self.assertFalse(events.passed)
        self.assertEqual(events.issues[0].field, "events[0]")

    def test_unmeasured_fallback_cannot_be_reported_as_optimized(self):
        with self.assertRaises(ValueError):
            StageReport("gated", "pytorch-mps-fallback", True)
        report = BenchmarkReport(
            source="fixture.mp4",
            planned_frames=1,
            wall_ms=1.0,
            decode=StageReport("measured", "opencv", False, elapsed_ms=1.0),
            inference=StageReport("gated", "pytorch-cpu-fallback", False),
            postprocess=StageReport("not_run", "shared", False),
            peak_memory_bytes=1,
        )
        self.assertFalse(report.to_dict()["inference"]["optimized"])

    @unittest.skipUnless(
        platform.system() == "Darwin"
        and importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("coremltools") is not None
        and importlib.util.find_spec("PIL") is not None,
        "Core ML hardware parity requires macOS, torch, coremltools, and Pillow",
    )
    def test_tiny_reviewed_mlprogram_matches_cpu_reference(self):
        import coremltools as ct
        import torch
        from PIL import Image

        class TinyDetector(torch.nn.Module):
            def forward(self, image):
                seed = image[:, 0, 0, 0]
                boxes = torch.stack((seed + 1, seed + 1, seed + 4, seed + 4), dim=1)
                scores = seed * 0 + 0.9
                classes = seed * 0
                return boxes, scores, classes

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "tiny.pt"
            traced = torch.jit.trace(TinyDetector().eval(), torch.zeros((1, 3, 8, 8)))
            torch.jit.save(traced, str(checkpoint))
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            manifest_value = manifest_payload(digest)
            manifest_value["provenance"] = "programmatic reviewed tiny detector"
            metadata = Path(f"{checkpoint}.json")
            metadata.write_text(json.dumps(manifest_value), encoding="utf-8")
            manifest = ModelManifest.from_checkpoint(checkpoint)
            artifact = root / "tiny.mlpackage"
            converted = ct.convert(
                traced,
                convert_to="mlprogram",
                inputs=[
                    ct.ImageType(
                        name="images",
                        shape=manifest.input.shape,
                        color_layout=ct.colorlayout.RGB,
                        scale=1 / 255.0,
                    )
                ],
                outputs=[
                    ct.TensorType(name="boxes"),
                    ct.TensorType(name="scores"),
                    ct.TensorType(name="class_ids"),
                ],
                compute_precision=ct.precision.FLOAT16,
            )
            converted.save(str(artifact))
            write_coreml_artifact_manifest(
                artifact, manifest, provenance="programmatic reviewed tiny export"
            )
            frame = Frame("tiny", 0, 0, 8, 8, pixels=None)
            image = Image.new("RGB", (8, 8))
            preprocess = lambda _frame, spec: Tensor(spec, image)
            reference = CPUFP32Runner(
                manifest,
                checkpoint,
                preprocess,
                lambda _: RawModelOutput((RawDetection(0, 0.9, (1, 1, 4, 4)),)),
            ).run(frame)
            candidate = CoreMLRunner(
                manifest, checkpoint, artifact, preprocess, compute_units="all"
            ).run(frame)

        self.assertTrue(
            compare_detections(
                reference,
                candidate,
                ParityTolerance(confidence_abs=0.01, box_abs=0.1, min_iou=0.95),
            ).passed
        )


@unittest.skipUnless(
    videotoolbox_available() and shutil.which("ffmpeg"),
    "Apple decode parity requires macOS FFmpeg with VideoToolbox",
)
class VideoToolboxDecodeTests(unittest.TestCase):
    def test_hardware_decode_selection_and_copy_reporting(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "tiny.mp4"
            created = subprocess.run(
                (
                    shutil.which("ffmpeg"),
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=size=640x360:rate=10:duration=11",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(source),
                ),
                capture_output=True,
                text=True,
                check=False,
            )
            if created.returncode:
                self.skipTest(f"FFmpeg H.264 fixture unavailable: {created.stderr.strip()}")
            try:
                result = decode_selective(
                    source,
                    DecodePlan.requested(timestamps_ms=tuple(range(200, 10_300, 100))),
                    backend="videotoolbox",
                )
            except ContractError as exc:
                self.skipTest(f"VideoToolbox runtime gate: {exc}")

        self.assertEqual(
            [frame.frame_index for frame in result.frames], list(range(2, 103))
        )
        self.assertEqual(result.stats.backend, "ffmpeg-videotoolbox-corevideo")
        self.assertTrue(result.stats.hardware_decode)
        self.assertTrue(result.stats.optimized)
        self.assertEqual(result.stats.seeks, 1)
        self.assertEqual(result.stats.copies, 101)
        self.assertTrue(all(frame.pixel_format == "rgb24" for frame in result.frames))


if __name__ == "__main__":
    unittest.main()
