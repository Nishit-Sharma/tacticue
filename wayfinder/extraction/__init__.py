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
from .pressure import (
    A_MAIN_TO_B_SPLIT,
    ObservedCommitment,
    ObservedPivot,
    PressureCase,
    PressureSignal,
    derive_pressure_signals,
)
from .tracking import (
    ExcludedDetection,
    MinimapDetection,
    PlayerTrack,
    SetupPosition,
    TeamIdentity,
    TrackSample,
    TrackingResult,
    track_minimap_detections,
)

__all__ = [
    "CONTRACT_VERSION",
    "A_MAIN_TO_B_SPLIT",
    "BroadcastInterval",
    "BroadcastSample",
    "BroadcastState",
    "CPUFP32Runner",
    "ContractError",
    "DecodeInterval",
    "DecodePlan",
    "DecodeResult",
    "Detection",
    "ExcludedDetection",
    "Frame",
    "HUDSignal",
    "ModelManifest",
    "ModelOutputSpec",
    "MinimapDetection",
    "ObservedCommitment",
    "ObservedPivot",
    "PlayerTrack",
    "PostprocessingSpec",
    "PressureCase",
    "PressureSignal",
    "RawDetection",
    "RawModelOutput",
    "Tensor",
    "TensorSpec",
    "TeamIdentity",
    "TimerMode",
    "TrackSample",
    "TrackingResult",
    "UntrustedCheckpointError",
    "annotate_hud_sequence",
    "decode_selective",
    "derive_pressure_signals",
    "extract_broadcast_intervals",
    "iter_broadcast_intervals",
    "SetupPosition",
    "track_minimap_detections",
]
