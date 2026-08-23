"""Shared extraction contracts and reference implementations."""

from .contract import (
    CONTRACT_VERSION,
    ContractError,
    Detection,
    Frame,
    ModelOutputSpec,
    PostprocessingSpec,
    RawDetection,
    RawModelOutput,
    Tensor,
    TensorSpec,
)
from .decode import DecodeInterval, DecodePlan, DecodeResult, decode_selective
from .models import CPUFP32Runner, ModelManifest, UntrustedCheckpointError

__all__ = [
    "CONTRACT_VERSION",
    "CPUFP32Runner",
    "ContractError",
    "DecodeInterval",
    "DecodePlan",
    "DecodeResult",
    "Detection",
    "Frame",
    "ModelManifest",
    "ModelOutputSpec",
    "PostprocessingSpec",
    "RawDetection",
    "RawModelOutput",
    "Tensor",
    "TensorSpec",
    "UntrustedCheckpointError",
    "decode_selective",
]
