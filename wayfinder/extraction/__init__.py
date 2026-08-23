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
from .broadcast_signals import (
    BroadcastInterval,
    BroadcastSample,
    BroadcastState,
    extract_broadcast_intervals,
    iter_broadcast_intervals,
)
from .decode import DecodeInterval, DecodePlan, DecodeResult, decode_selective
from .hud import HUDSignal, TimerMode, annotate_hud_sequence
from .models import CPUFP32Runner, ModelManifest, UntrustedCheckpointError

__all__ = [
    "CONTRACT_VERSION",
    "BroadcastInterval",
    "BroadcastSample",
    "BroadcastState",
    "CPUFP32Runner",
    "ContractError",
    "DecodeInterval",
    "DecodePlan",
    "DecodeResult",
    "Detection",
    "Frame",
    "HUDSignal",
    "ModelManifest",
    "ModelOutputSpec",
    "PostprocessingSpec",
    "RawDetection",
    "RawModelOutput",
    "Tensor",
    "TensorSpec",
    "TimerMode",
    "UntrustedCheckpointError",
    "annotate_hud_sequence",
    "decode_selective",
    "extract_broadcast_intervals",
    "iter_broadcast_intervals",
]
