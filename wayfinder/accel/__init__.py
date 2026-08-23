"""Optional hardware adapters that preserve the shared extraction contract."""

from .coreml import (
    CoreMLArtifactManifest,
    CoreMLRunner,
    CoreMLRuntimeStats,
    CoreMLUnavailable,
    coreml_artifact_sha256,
    pytorch_fallback_backend,
    write_coreml_artifact_manifest,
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
]
