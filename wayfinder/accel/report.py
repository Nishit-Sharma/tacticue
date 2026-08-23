from __future__ import annotations

import platform
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Mapping


BENCHMARK_SCHEMA_VERSION = "1.0"

try:
    import resource
except ImportError:  # Windows keeps the optional acceleration package importable.
    resource = None


def peak_rss_bytes() -> int | None:
    if resource is None:
        return None
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if platform.system() == "Darwin" else value * 1024


@dataclass(frozen=True)
class StageReport:
    status: str
    backend: str
    optimized: bool
    elapsed_ms: float | None = None
    copies: int | None = None
    reason: str | None = None
    details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in {"measured", "gated", "not_run"}:
            raise ValueError(f"unknown benchmark stage status: {self.status}")
        if self.status != "measured" and self.optimized:
            raise ValueError("an unmeasured stage cannot be labeled optimized")


@dataclass(frozen=True)
class BenchmarkReport:
    source: str
    planned_frames: int
    wall_ms: float
    decode: StageReport
    inference: StageReport
    postprocess: StageReport
    peak_memory_bytes: int | None
    progressive_first_map_latency_ms: float | None = None
    progressive_first_map: Mapping[str, object] = field(
        default_factory=lambda: {
            "status": "not_run",
            "reason": "no complete map analysis was executed",
        }
    )
    parity: Mapping[str, object] = field(default_factory=dict)
    thermals: Mapping[str, object] = field(
        default_factory=lambda: {"status": "not_measured", "reason": "no privileged sampler"}
    )
    energy: Mapping[str, object] = field(
        default_factory=lambda: {"status": "not_measured", "reason": "no privileged sampler"}
    )
    schema_version: str = BENCHMARK_SCHEMA_VERSION
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> Mapping[str, object]:
        value = asdict(self)
        value["host"] = {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        }
        return value
