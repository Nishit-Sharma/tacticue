"""Optional hardware adapters that preserve the shared extraction contract."""

from .nvidia import (
    NvidiaArtifact,
    NvidiaError,
    NvidiaHardwareGate,
    NvidiaRunReport,
    ONNXRuntimeRunner,
    ProviderSelection,
    assert_detection_parity,
    export_reviewed_onnx,
    probe_nvdec,
    select_nvidia_providers,
)
from .coreml import (
    CoreMLArtifactManifest,
    CoreMLRunner,
    CoreMLRuntimeStats,
    CoreMLUnavailable,
    coreml_artifact_sha256,
    pytorch_fallback_backend,
    write_coreml_artifact_manifest,
    write_coreml_classifier_artifact_manifest,
)
from .parity import ParityIssue, ParityReport, ParityTolerance, compare_detections, compare_records
from .report import BenchmarkReport, StageReport, peak_rss_bytes

__all__ = [
    "BenchmarkReport",
    "CoreMLArtifactManifest",
    "CoreMLRunner",
    "CoreMLRuntimeStats",
    "CoreMLUnavailable",
    "ParityIssue",
    "ParityReport",
    "ParityTolerance",
    "StageReport",
    "compare_detections",
    "compare_records",
    "coreml_artifact_sha256",
    "peak_rss_bytes",
    "pytorch_fallback_backend",
    "write_coreml_artifact_manifest",
    "write_coreml_classifier_artifact_manifest",
    "NvidiaArtifact",
    "NvidiaError",
    "NvidiaHardwareGate",
    "NvidiaRunReport",
    "ONNXRuntimeRunner",
    "ProviderSelection",
    "assert_detection_parity",
    "export_reviewed_onnx",
    "probe_nvdec",
    "select_nvidia_providers",
]
