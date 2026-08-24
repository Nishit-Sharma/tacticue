import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from wayfinder.accel.nvidia import (
    ARTIFACT_VERSION,
    CPU_PROVIDER,
    CUDA_PROVIDER,
    TENSORRT_PROVIDER,
    NVDECReport,
    NvidiaArtifact,
    NvidiaError,
    NvidiaHardwareGate,
    ONNXRuntimeRunner,
    ProviderSelection,
    assert_detection_parity,
    export_reviewed_onnx,
    probe_nvdec,
    select_nvidia_providers,
)
from wayfinder.extraction import (
    CPUFP32Runner,
    Frame,
    ModelManifest,
    RawDetection,
    RawModelOutput,
    Tensor,
)


def manifest_payload(checkpoint_hash):
    return {
        "contract_version": "1.0",
        "model_id": "reviewed-nvidia-fixture",
        "model_version": "1.0.0",
        "checkpoint_sha256": checkpoint_hash,
        "task": "minimap_objects",
        "class_labels": ["target_player", "opponent_utility"],
        "provenance": "tests/test_nvidia_parity.py deterministic reviewed fixture",
        "review_status": "reviewed",
        "input": {"name": "images", "shape": [1, 3, 2, 2]},
        "output": {
            "boxes_name": "boxes",
            "scores_name": "scores",
            "class_ids_name": "class_ids",
        },
        "postprocessing": {
            "confidence_threshold": 0.5,
            "iou_threshold": 0.5,
            "max_detections": 10,
            "class_aware_nms": True,
        },
    }


def artifact_for(manifest):
    return NvidiaArtifact(
        ARTIFACT_VERSION,
        manifest.contract_version,
        manifest.model_id,
        manifest.model_version,
        manifest.checkpoint_sha256,
        "a" * 64,
        17,
        manifest.input.name,
        (
            manifest.output.boxes_name,
            manifest.output.scores_name,
            manifest.output.class_ids_name,
        ),
    )


class FakeSession:
    def __init__(self, providers, outputs):
        self.providers = tuple(providers)
        self.outputs = outputs

    def get_providers(self):
        return list(self.providers)

    def run(self, output_names, inputs):
        assert output_names == ["boxes", "scores", "class_ids"]
        assert list(inputs) == ["images"]
        return self.outputs


class NVIDIAParityTests(unittest.TestCase):
    def test_provider_selection_is_strict_and_hardware_gate_is_explicit(self):
        selected = select_nvidia_providers(
            [TENSORRT_PROVIDER, CUDA_PROVIDER, CPU_PROVIDER]
        )
        self.assertEqual(selected.providers, (TENSORRT_PROVIDER, CUDA_PROVIDER))
        self.assertTrue(selected.optimized)

        fallback = select_nvidia_providers([CUDA_PROVIDER, CPU_PROVIDER])
        self.assertEqual(fallback.backend, "cuda_fallback")
        self.assertFalse(fallback.optimized)
        self.assertIn("TensorRT", fallback.hardware_gate)
        requested_fallback = select_nvidia_providers(
            [TENSORRT_PROVIDER, CUDA_PROVIDER], requested=(CUDA_PROVIDER,)
        )
        self.assertEqual(requested_fallback.providers, (CUDA_PROVIDER,))

        gate = select_nvidia_providers([CPU_PROVIDER])
        self.assertEqual(gate.backend, "unverified")
        self.assertIn("not exercised", gate.hardware_gate)
        with self.assertRaises(NvidiaError):
            select_nvidia_providers(
                [CUDA_PROVIDER], requested=("InventedExecutionProvider",)
            )
        with self.assertRaises(NvidiaHardwareGate):
            select_nvidia_providers([TENSORRT_PROVIDER])

    def test_onnx_outputs_use_exact_cpu_postprocessing_and_report_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "fixture.pt"
            checkpoint.write_bytes(b"reviewed fixture checkpoint")
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            manifest = ModelManifest.from_mapping(manifest_payload(digest))
            frame = Frame("source-1", 2_000, 60, 1920, 1080, pixels=None)

            def preprocess(_frame, spec):
                return Tensor(spec, data=[[[[0.0] * 2] * 2] * 3], crop_xywh=(100, 50, 400, 400))

            raw = RawModelOutput(
                (
                    RawDetection(1, 0.9, (20, 30, 60, 70)),
                    RawDetection(0, 0.8, (10, 10, 30, 30)),
                    RawDetection(0, 0.7, (11, 11, 29, 29)),
                    RawDetection(1, 0.4, (0, 0, 10, 10)),
                )
            )
            reference = CPUFP32Runner(
                manifest, checkpoint, preprocess, lambda _data: raw
            ).run(frame)
            session = FakeSession(
                (CPU_PROVIDER,),
                [
                    [list(row.box_xyxy) for row in raw.detections],
                    [row.confidence for row in raw.detections],
                    [row.class_id for row in raw.detections],
                ],
            )
            runner = ONNXRuntimeRunner(
                manifest,
                checkpoint,
                artifact_for(manifest),
                preprocess,
                session,
                ProviderSelection(
                    (CPU_PROVIDER,),
                    "onnx_cpu_validation",
                    False,
                    "NVIDIA hardware was not exercised",
                ),
                clock=iter((1_000_000, 3_000_000)).__next__,
                memory_probe=iter((100, 120)).__next__,
            )
            candidate, report = runner.run(frame)

        assert_detection_parity(reference, candidate)
        self.assertEqual(report.backend, "onnx_cpu_validation")
        self.assertFalse(report.optimized)
        self.assertFalse(report.hardware_verified)
        self.assertEqual(report.copy_count, 0)
        self.assertEqual(report.latency_ms, 2.0)
        self.assertEqual((report.memory_before_bytes, report.memory_after_bytes), (100, 120))
        self.assertIn("not exercised", report.hardware_gate)

        altered = list(candidate)
        altered[0] = type(altered[0])(
            **{**altered[0].__dict__, "confidence": altered[0].confidence - 0.1}
        )
        with self.assertRaisesRegex(NvidiaError, r"detections\[0\]\.confidence"):
            assert_detection_parity(reference, altered)

        wrong_source = list(candidate)
        wrong_source[0] = type(wrong_source[0])(
            **{**wrong_source[0].__dict__, "source_id": "another-source"}
        )
        with self.assertRaisesRegex(NvidiaError, r"detections\[0\]\.source_id"):
            assert_detection_parity(reference, wrong_source)

    def test_artifact_and_nvdec_probe_fail_closed_without_false_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "fixture.pt"
            checkpoint.write_bytes(b"checkpoint")
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            manifest = ModelManifest.from_mapping(manifest_payload(digest))
            onnx_path = root / "fixture.onnx"
            onnx_path.write_bytes(b"onnx")
            artifact = artifact_for(manifest)
            payload = dict(artifact.to_dict())
            payload["onnx_sha256"] = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
            sidecar = onnx_path.with_suffix(".onnx.json")
            sidecar.write_text(json.dumps(payload), encoding="utf-8")
            NvidiaArtifact.load(onnx_path, manifest, checkpoint)

            payload["artifact_version"] = "unknown"
            sidecar.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(NvidiaError):
                NvidiaArtifact.load(onnx_path, manifest, checkpoint)

            video = root / "frame.mp4"
            video.write_bytes(b"fixture")

            class Failed:
                returncode = 1
                stderr = "No device available for decoder"
                stdout = ""

            report = probe_nvdec(
                video,
                run=lambda *args, **kwargs: Failed(),
                clock=iter((0, 2_000_000)).__next__,
            )
            self.assertFalse(report.verified)
            self.assertEqual(report.latency_ms, 2.0)
            self.assertIn("No device", report.detail)

    def test_reviewed_torchscript_exports_and_validates_on_cpu_when_available(self):
        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
            import torch
        except ImportError as exc:
            self.skipTest(f"optional ONNX export dependencies unavailable: {exc}")

        class TinyDetector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "boxes", torch.tensor([[0.0, 0.0, 1.0, 1.0]], dtype=torch.float32)
                )
                self.register_buffer("scores", torch.tensor([0.9], dtype=torch.float32))
                self.register_buffer("class_ids", torch.tensor([0], dtype=torch.int64))

            def forward(self, images):
                marker = images.sum() * 0
                return self.boxes + marker, self.scores + marker, self.class_ids

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "fixture.pt"
            traced = torch.jit.trace(TinyDetector().eval(), torch.zeros((1, 3, 2, 2)))
            torch.jit.save(traced, checkpoint)
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            checkpoint.with_suffix(".pt.json").write_text(
                json.dumps(manifest_payload(digest)), encoding="utf-8"
            )
            output = root / "fixture.onnx"
            artifact = export_reviewed_onnx(checkpoint, output)
            self.assertTrue(output.is_file())
            self.assertTrue(output.with_suffix(".onnx.json").is_file())
            self.assertEqual(artifact.onnx_sha256, hashlib.sha256(output.read_bytes()).hexdigest())

            manifest = ModelManifest.from_checkpoint(checkpoint)
            frame = Frame("fixture", 0, 0, 2, 2, pixels=None)

            def preprocess(_frame, spec):
                return Tensor(spec, data=torch.zeros(spec.shape).numpy())

            reference = CPUFP32Runner(
                manifest,
                checkpoint,
                preprocess,
                lambda _data: RawModelOutput(
                    (RawDetection(0, 0.9, (0.0, 0.0, 1.0, 1.0)),)
                ),
            ).run(frame)
            candidate, report = ONNXRuntimeRunner.for_cpu_validation(
                manifest, checkpoint, output, preprocess
            ).run(frame)
            assert_detection_parity(reference, candidate)
            self.assertEqual(report.backend, "onnx_cpu_validation")
            self.assertIn("not exercised", report.hardware_gate)
            with self.assertRaises(NvidiaHardwareGate):
                ONNXRuntimeRunner.for_nvidia(
                    manifest, checkpoint, output, preprocess
                )


if __name__ == "__main__":
    unittest.main()
