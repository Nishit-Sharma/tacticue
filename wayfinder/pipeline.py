from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Callable, Iterable

from .artifacts import ArtifactReference, ArtifactStore
from .domain import Artifact
from .indexer import (
    INDEX_CONTRACT_VERSION,
    BroadcastIndex,
    IndexSample,
    MapGameCandidate,
    MetadataCatalog,
    build_broadcast_index,
)
from .jobs import JobRunner
from .store import WayfinderStore


_CORRECTION_STAGES = {
    "interval": ("canonical_game_state", "deep_observations", "tactical_claims", "dossier"),
    "live_replay": ("canonical_game_state", "deep_observations", "tactical_claims", "dossier"),
    "identity": ("deep_observations", "tactical_claims", "dossier"),
    "map_revision": ("deep_observations", "tactical_claims", "dossier"),
    "score": ("canonical_game_state", "tactical_claims", "dossier"),
    "round": ("canonical_game_state", "deep_observations", "tactical_claims", "dossier"),
    "side": ("canonical_game_state", "tactical_claims", "dossier"),
}


def downstream_stages_for_correction(correction_kind: str) -> tuple[str, ...]:
    try:
        return _CORRECTION_STAGES[correction_kind]
    except KeyError as error:
        raise ValueError(f"unsupported correction kind: {correction_kind}") from error


def recompute_keys(map_game_id: int, correction_kind: str) -> tuple[str, ...]:
    return tuple(
        f"map-game:{map_game_id}:{stage}"
        for stage in downstream_stages_for_correction(correction_kind)
    )


@dataclass(frozen=True)
class IndexStageResult:
    index: BroadcastIndex
    artifact: Artifact
    resumed: bool


class BroadcastIndexPipeline:
    def __init__(self, *, store: WayfinderStore, artifacts: ArtifactStore):
        self.artifacts = artifacts
        self.runner = JobRunner(store)

    def run(
        self,
        *,
        job_key: str,
        source_key: str,
        signal_key: str,
        end_ms: int,
        samples: Callable[[], Iterable[IndexSample]],
        metadata: MetadataCatalog,
        target_team: str,
        on_deep_ready: Callable[[MapGameCandidate], None] | None = None,
    ) -> IndexStageResult:
        """Persist one resumable index; deep queue keys make replayed callbacks safe."""

        index_inputs = {
            "contract": INDEX_CONTRACT_VERSION,
            "source_key": source_key,
            "signal_key": signal_key,
            "target_team": target_team,
            "end_ms": end_ms,
            "metadata": metadata.to_dict(),
        }
        input_digest = hashlib.sha256(
            json.dumps(index_inputs, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

        def operation():
            index = build_broadcast_index(
                samples(),
                source_key=source_key,
                end_ms=end_ms,
                metadata=metadata,
                target_team=target_team,
                on_ready=on_deep_ready,
            )
            return self.artifacts.put_bytes(
                json.dumps(index.to_dict(), sort_keys=True, separators=(",", ":")).encode(),
                "application/vnd.wayfinder.broadcast-index+json",
            )

        result = self.runner.run_stage(
            job_key=job_key,
            stage_key="broadcast_index",
            idempotency_key=f"broadcast-index:{INDEX_CONTRACT_VERSION}:{input_digest}",
            operation=operation,
            input_json=index_inputs,
        )
        reference = self.artifacts.resolve(
            ArtifactReference(
                result.artifact.sha256,
                result.artifact.relative_path,
                result.artifact.size_bytes,
                result.artifact.media_type,
            )
        )
        index = BroadcastIndex.from_dict(json.loads(reference.read_text(encoding="utf-8")))
        if result.resumed and on_deep_ready is not None:
            for candidate in index.selected_map_games:
                on_deep_ready(candidate)
        return IndexStageResult(index, result.artifact, result.resumed)
