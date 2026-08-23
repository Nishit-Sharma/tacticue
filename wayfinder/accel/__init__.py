"""Optional hardware-specific execution paths."""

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

__all__ = [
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
