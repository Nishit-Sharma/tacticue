#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import urllib.request
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wayfinder.accel.coreml import coreml_artifact_sha256
from wayfinder.artifacts import file_sha256, is_sha256, is_unique_text_list
from wayfinder.evaluation import (
    VISION_CAPABILITY_POLICY,
    VISION_GATES,
    VisionEvaluationError,
    VisionEvaluationReport,
    evaluate_vision,
)
from wayfinder.extraction import (
    AnnotationReviewStatus,
    AnnotationRow,
    CoverageState,
    ContractError,
    DatasetSplit,
    DecodePlan,
    crop_region,
    evidence_clip,
    load_annotations,
    load_layout_registry,
    validate_split_groups,
    write_annotations,
)
from wayfinder.extraction.decode import probe_duration_ms, probe_readable_end_ms, visit_selective
from wayfinder.extraction.vision import sampling_plan
from wayfinder.reviewed_manifest import reviewed_kill
from wayfinder.rounds import CriticalAmbiguity
from wayfinder.vision_release import (
    FIXED_ROI_ABILITY_TASK,
    split_lineage,
    validate_ability_parity_evidence,
    validate_ability_runtime_contract,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Seed, evaluate, and gate Wayfinder vision artifacts"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    seed = commands.add_parser("seed", help="decode unreviewed crop candidates")
    seed.add_argument("source", type=Path)
    seed.add_argument("output", type=Path)
    seed.add_argument("--plan", type=Path, required=True)
    seed.add_argument("--report", type=Path)
    seed.add_argument("--crop-cache", type=Path)
    seed.add_argument("--backend", choices=("auto", "opencv", "videotoolbox"), default="opencv")

    evaluate = commands.add_parser("evaluate", help="score predictions against reviewed facts")
    evaluate.add_argument("truth", type=Path)
    evaluate.add_argument("prediction", type=Path)
    evaluate.add_argument("--sampling-interval-ms", type=int, default=1_000)
    evaluate.add_argument("--baseline", type=Path)
    evaluate.add_argument("--parity", type=Path)
    evaluate.add_argument("--review-summary", type=Path)
    evaluate.add_argument("--checkpoint", type=Path)
    evaluate.add_argument("--output", type=Path)

    train = commands.add_parser("train", help="gate a small fixed-ROI fallback")
    train.add_argument("annotations", type=Path)
    train.add_argument("baseline_report", type=Path)
    train.add_argument("--capability", required=True)
    train.add_argument("--crop-cache", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--epochs", type=int, default=5)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--learning-rate", type=float, default=0.001)

    promote = commands.add_parser("promote", help="write a promotion record after all gates pass")
    promote.add_argument("checkpoint", type=Path)
    promote.add_argument("corpus", type=Path)
    promote.add_argument("model_card", type=Path)
    promote.add_argument("gate_report", type=Path)
    promote.add_argument("parity", type=Path)
    promote.add_argument("rollback_checkpoint", type=Path)
    promote.add_argument("output", type=Path)
    promote.add_argument("--prediction", type=Path, required=True)
    promote.add_argument("--coreml-artifact", type=Path, required=True)
    promote.add_argument(
        "--layout-registry", type=Path, default=ROOT / "data/vision/layouts.json"
    )

    assets = commands.add_parser(
        "assets", help="selectively cache hash-bound candidate icons"
    )
    assets.add_argument(
        "--manifest", type=Path, default=ROOT / "data/vision/assets.json"
    )
    assets.add_argument("cache", type=Path)
    assets.add_argument("--output", type=Path)

    real_vod = commands.add_parser(
        "real-vod", help="exercise the fail-closed local workflow on real media"
    )
    real_vod.add_argument("source", type=Path)
    real_vod.add_argument("--target-team", default="Fnatic")
    real_vod.add_argument("--meta-window-id")
    real_vod.add_argument("--output", type=Path)
    real_vod.add_argument("--reviewed-companion", type=Path)
    real_vod.add_argument("--review-decision", type=Path)
    real_vod.add_argument("--review-decision-sha256")
    real_vod.add_argument("--review-labels", type=Path)
    real_vod.add_argument("--review-labels-sha256")
    real_vod.add_argument("--runtime-manifest", type=Path)
    real_vod.add_argument("--runtime-manifest-sha256")
    real_vod.add_argument("--runtime-cache", type=Path)

    args = parser.parse_args()
    try:
        if args.command == "seed":
            report = seed_vision_candidates(
                source=args.source,
                seed_plan=args.plan,
                output=args.output,
                backend=args.backend,
                crop_cache=args.crop_cache,
            )
            _emit(report, args.report)
            return 0
        if args.command == "evaluate":
            parity = _read_object(args.parity) if args.parity else None
            lineage = (
                {
                    "checkpoint_sha256": file_sha256(args.checkpoint),
                    "corpus_sha256": file_sha256(args.truth),
                    "prediction_sha256": file_sha256(args.prediction),
                }
                if args.checkpoint
                else {}
            )
            report = evaluate_vision(
                load_annotations(args.truth),
                load_annotations(args.prediction),
                sampling_interval_ms=args.sampling_interval_ms,
                baseline=_read_object(args.baseline) if args.baseline else None,
                parity=parity,
                review_summary=(
                    _read_object(args.review_summary) if args.review_summary else None
                ),
                **lineage,
            )
            _emit(report.to_dict(), args.output)
            return 0 if report.status == "passed" else 1
        if args.command == "train":
            trained = train_fixed_roi(
                capability=args.capability,
                annotations_path=args.annotations,
                baseline_path=args.baseline_report,
                crop_cache=args.crop_cache,
                output=args.output,
                seed=args.seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
            )
            _emit(trained)
            return 0

        if args.command == "assets":
            receipt = acquire_assets(_read_object(args.manifest), args.cache)
            _emit(receipt, args.output)
            return 0

        if args.command == "real-vod":
            report = run_real_vod(
                args.source,
                target_team=args.target_team,
                meta_window_id=args.meta_window_id,
                reviewed_companion=args.reviewed_companion,
                review_decision=args.review_decision,
                review_decision_sha256=args.review_decision_sha256,
                review_labels=args.review_labels,
                review_labels_sha256=args.review_labels_sha256,
                runtime_manifest=args.runtime_manifest,
                runtime_manifest_sha256=args.runtime_manifest_sha256,
                runtime_cache=args.runtime_cache,
            )
            _emit(report, args.output)
            return 0 if report["status"] == "passed" else 1

        card = _read_object(args.model_card)
        parity = _read_object(args.parity)
        report = _load_report(args.gate_report)
        corpus = load_annotations(args.corpus)
        decision = promotion_eligibility(report, model_card=card, parity=parity)
        if not corpus or any(row.review_status != AnnotationReviewStatus.REVIEWED for row in corpus):
            decision["eligible"] = False
            decision["reasons"].append("promotion corpus must contain reviewed annotations only")
        if (
            len({row.series_id for row in corpus}) < 2
            or len({row.package_id for row in corpus}) < 2
            or not any(row.split == DatasetSplit.TEST for row in corpus)
        ):
            decision["eligible"] = False
            decision["reasons"].append(
                "promotion needs independent Series/packages and a held-out test split"
            )
        capability = card.get("capability")
        supported_agents = card.get("supported_agents")
        supported_abilities = card.get("supported_abilities")
        if (
            capability in VISION_GATES
            and is_unique_text_list(supported_agents)
            and is_unique_text_list(supported_abilities)
        ):
            coverage = promotion_corpus_coverage(
                corpus,
                registry=load_layout_registry(args.layout_registry),
                capability=capability,
                supported_agents=tuple(supported_agents),
                supported_abilities=tuple(supported_abilities),
            )
            decision["corpus_coverage"] = coverage
            if coverage["status"] != "passed":
                decision["eligible"] = False
                decision["reasons"].append(
                    "the lane's held-out test corpus does not cover two layouts/"
                    "resolutions and every declared agent/ability"
                )
        if report.split != "test":
            decision["eligible"] = False
            decision["reasons"].append(
                "promotion gate report must use the held-out test split"
            )
        if card.get("split_lineage") != split_lineage(corpus):
            decision["eligible"] = False
            decision["reasons"].append(
                "model-card split lineage does not match the corpus"
            )
        if file_sha256(args.corpus) != card.get("corpus_sha256"):
            decision["eligible"] = False
            decision["reasons"].append("corpus hash does not match the model card")
        if file_sha256(args.prediction) != card.get("prediction_sha256"):
            decision["eligible"] = False
            decision["reasons"].append("prediction hash does not match the model card")
        if not args.checkpoint.is_file():
            decision["eligible"] = False
            decision["reasons"].append("checkpoint is unavailable")
        elif file_sha256(args.checkpoint) != card.get("checkpoint_sha256"):
            decision["eligible"] = False
            decision["reasons"].append("checkpoint hash does not match the model card")
        if file_sha256(args.gate_report) != card.get("gate_report_sha256"):
            decision["eligible"] = False
            decision["reasons"].append("gate report hash does not match the model card")
        if file_sha256(args.parity) != card.get("parity_report_sha256"):
            decision["eligible"] = False
            decision["reasons"].append("parity report hash does not match the model card")
        if (
            not args.coreml_artifact.exists()
            or coreml_artifact_sha256(args.coreml_artifact)
            != card.get("coreml_artifact_sha256")
        ):
            decision["eligible"] = False
            decision["reasons"].append(
                "Core ML artifact hash does not match the model card"
            )
        if (
            not args.rollback_checkpoint.is_file()
            or file_sha256(args.rollback_checkpoint)
            != card.get("rollback_checkpoint_sha256")
        ):
            decision["eligible"] = False
            decision["reasons"].append(
                "rollback checkpoint hash does not match the model card"
            )
        if not decision["eligible"]:
            _emit(decision)
            return 1
        promotion = {
            "schema_version": "1.0",
            "status": "promoted",
            "model_id": card["model_id"],
            "model_version": card["model_version"],
            "architecture": card["architecture"],
            "capability": card["capability"],
            "checkpoint_sha256": card["checkpoint_sha256"],
            "corpus_sha256": card["corpus_sha256"],
            "prediction_sha256": card["prediction_sha256"],
            "gate_report_sha256": card["gate_report_sha256"],
            "parity_report_sha256": card["parity_report_sha256"],
            "coreml_artifact_sha256": card["coreml_artifact_sha256"],
            "model_card_sha256": file_sha256(args.model_card),
            "rollback_model_id": card["rollback_model_id"],
            "rollback_checkpoint_sha256": card["rollback_checkpoint_sha256"],
            "split_lineage": card["split_lineage"],
            "capability_flags": {
                **report.capability_flags,
                "full_core_vision": False,
            },
        }
        _emit(promotion, args.output)
        return 0
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))


def _read_object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise VisionEvaluationError(f"expected a JSON object: {path}")
    return value


def acquire_assets(
    manifest: Mapping[str, object],
    cache: Path,
    *,
    fetch: Callable[[str], bytes] | None = None,
) -> dict[str, object]:
    """Cache permitted candidate icons; they never become reviewed broadcast truth."""

    catalog = manifest.get("primary_catalog")
    fallback = manifest.get("fallback_metadata")
    if (
        set(manifest)
        != {
            "$schema",
            "schema_version",
            "primary_catalog",
            "fallback_metadata",
            "assets",
        }
        or manifest.get("$schema")
        != "https://wayfinder.local/schemas/vision-assets-1.0.json"
        or manifest.get("schema_version") != "1.0"
        or not isinstance(catalog, Mapping)
        or not isinstance(fallback, Mapping)
        or not isinstance(manifest.get("assets"), list)
        or not manifest["assets"]
    ):
        raise ValueError("invalid vision asset manifest provenance")
    for name, value, required in (
        (
            "primary catalog",
            catalog,
            ("manifest_id", "provider", "reason", "source_url", "version", "status"),
        ),
        (
            "fallback metadata",
            fallback,
            (
                "branch",
                "provider",
                "scope",
                "source_url",
                "version",
                "version_source_url",
                "retrieved_at",
            ),
        ),
    ):
        if any(
            not isinstance(value.get(field), str) or not value[field].strip()
            for field in required
        ) or not value["source_url"].startswith("https://"):
            raise ValueError(f"vision asset manifest provenance is incomplete: {name}")
    if (
        set(catalog)
        != {
            "manifest_id",
            "provider",
            "reason",
            "size_bytes",
            "source_url",
            "status",
            "version",
        }
        or catalog["status"] != "not_downloaded"
        or isinstance(catalog["size_bytes"], bool)
        or not isinstance(catalog["size_bytes"], int)
        or catalog["size_bytes"] < 1
        or set(fallback)
        != {
            "branch",
            "provider",
            "retrieved_at",
            "scope",
            "source_url",
            "version",
            "version_source_url",
        }
        or not fallback["version_source_url"].startswith("https://")
    ):
        raise ValueError("vision asset manifest provenance is invalid")
    try:
        fallback_time = datetime.fromisoformat(
            fallback["retrieved_at"].replace("Z", "+00:00")
        )
    except ValueError as error:
        raise ValueError("vision asset manifest provenance is invalid") from error
    if fallback_time.utcoffset() is None:
        raise ValueError("vision asset manifest provenance needs a timezone")
    fetch = fetch or _download
    cache = Path(cache).expanduser().resolve()
    if cache == ROOT or ROOT in cache.parents:
        raise ValueError("vision asset cache must stay outside the repository")
    cache.mkdir(parents=True, exist_ok=True)
    receipts = []
    asset_ids = set()
    for raw in manifest["assets"]:
        if not isinstance(raw, Mapping):
            raise ValueError("vision asset entries must be objects")
        required = (
            "asset_id",
            "kind",
            "agent",
            "source_url",
            "metadata_source_url",
            "retrieved_at",
            "sha256",
            "size_bytes",
            "media_type",
            "license",
            "provenance",
            "package_applicability",
            "calibration_status",
        )
        if any(name not in raw for name in required):
            raise ValueError("vision asset provenance fields are incomplete")
        if set(raw) - {*required, "ability"}:
            raise ValueError("vision asset contains unknown provenance fields")
        asset_id = raw["asset_id"]
        kind = raw["kind"]
        digest = raw["sha256"]
        source_url = raw["source_url"]
        text_fields = (
            "asset_id",
            "agent",
            "metadata_source_url",
            "retrieved_at",
            "media_type",
            "license",
            "provenance",
        )
        if any(
            not isinstance(raw[name], str) or not raw[name].strip()
            for name in text_fields
        ):
            raise ValueError("vision asset provenance values are invalid")
        try:
            retrieved_at = datetime.fromisoformat(
                raw["retrieved_at"].replace("Z", "+00:00")
            )
        except ValueError as error:
            raise ValueError("vision asset retrieval time is invalid") from error
        if retrieved_at.utcoffset() is None:
            raise ValueError("vision asset retrieval time needs a timezone")
        if asset_id in asset_ids:
            raise ValueError(f"duplicate vision asset id: {asset_id}")
        asset_ids.add(asset_id)
        if (
            kind not in {"agent_icon", "ability_icon"}
            or (
                kind == "ability_icon"
                and (
                    not isinstance(raw.get("ability"), str)
                    or not raw["ability"].strip()
                )
            )
            or (kind == "agent_icon" and "ability" in raw)
        ):
            raise ValueError("vision asset kind is invalid")
        if (
            not is_sha256(digest)
            or not isinstance(source_url, str)
            or not source_url.startswith("https://")
            or not raw["metadata_source_url"].startswith("https://")
            or raw["media_type"] != "image/png"
            or not isinstance(raw["package_applicability"], list)
            or not raw["package_applicability"]
            or any(
                not isinstance(value, str) or not value.strip()
                for value in raw["package_applicability"]
            )
        ):
            raise ValueError("vision asset URL or hash is invalid")
        if raw["calibration_status"] not in {"uncalibrated", "calibrated"}:
            raise ValueError("vision asset calibration status is invalid")
        if raw["calibration_status"] == "calibrated":
            raise ValueError("static catalog icons cannot self-certify broadcast calibration")
        expected_size = raw["size_bytes"]
        if (
            isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or not 0 < expected_size <= 10 * 1024 * 1024
        ):
            raise ValueError("vision asset size is invalid")
        destination = cache / f"{digest}.png"
        content = destination.read_bytes() if destination.is_file() else fetch(source_url)
        if not isinstance(content, bytes) or len(content) != expected_size:
            raise ValueError(f"vision asset size mismatch: {raw['asset_id']}")
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"vision asset hash mismatch: {raw['asset_id']}")
        if not content.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"vision asset is not a PNG: {raw['asset_id']}")
        if not destination.is_file():
            temporary = destination.with_suffix(".tmp")
            temporary.write_bytes(content)
            temporary.replace(destination)
        receipts.append({**dict(raw), "cache_path": str(destination)})
    return {
        "schema_version": "1.0",
        "status": "acquired",
        "acquired_at": datetime.now(timezone.utc).isoformat(),
        "broadcast_ground_truth": False,
        "manifest_sha256": hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "primary_catalog": dict(catalog),
        "fallback_metadata": dict(fallback),
        "assets": receipts,
    }


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Wayfinder/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        content = response.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise ValueError("vision asset exceeds the 10 MiB limit")
    return content


def promotion_corpus_coverage(
    rows,
    *,
    registry,
    capability,
    supported_agents,
    supported_abilities,
):
    reviewed = tuple(
        row
        for row in rows
        if row.review_status == AnnotationReviewStatus.REVIEWED
        and row.coverage == CoverageState.VISIBLE
        and row.split == DatasetSplit.TEST
        and row.raw_label
        and row.raw_label.split(":", 1)[0] == capability
    )
    layouts = {layout.layout_id: layout for layout in registry.layouts}
    observed_layouts = {row.layout_id for row in reviewed}
    valid_layout_rows = tuple(
        row
        for row in reviewed
        if row.layout_id in layouts
        and row.layout_version == layouts[row.layout_id].layout_version
        and row.package_id == layouts[row.layout_id].package_id
        and row.source_sha256 in layouts[row.layout_id].source_sha256
    )
    invalid_layout_bindings = sorted(
        {
            f"{row.source_sha256}:{row.layout_id}:{row.layout_version}:{row.package_id}"
            for row in reviewed
            if row not in valid_layout_rows
        }
    )
    known_layouts = {row.layout_id for row in valid_layout_rows}
    resolutions = {(layouts[name].width, layouts[name].height) for name in known_layouts}
    observed_agents = {row.agent.casefold() for row in reviewed if row.agent}
    observed_abilities = {row.ability.casefold() for row in reviewed if row.ability}
    missing_agents = sorted(
        (name for name in supported_agents if name.casefold() not in observed_agents),
        key=str.casefold,
    )
    missing_abilities = sorted(
        (name for name in supported_abilities if name.casefold() not in observed_abilities),
        key=str.casefold,
    )
    passed = (
        len({row.series_id for row in reviewed}) >= 2
        and len({row.package_id for row in reviewed}) >= 2
        and len(known_layouts) >= 2
        and len(resolutions) >= 2
        and not invalid_layout_bindings
        and not missing_agents
        and not missing_abilities
    )
    return {
        "status": "passed" if passed else "failed",
        "series_count": len({row.series_id for row in reviewed}),
        "package_count": len({row.package_id for row in reviewed}),
        "layout_count": len(known_layouts),
        "resolution_count": len(resolutions),
        "unknown_layout_ids": sorted(observed_layouts - layouts.keys()),
        "invalid_layout_bindings": invalid_layout_bindings,
        "missing_agents": missing_agents,
        "missing_abilities": missing_abilities,
    }


def run_real_vod(
    source: Path,
    *,
    target_team: str,
    meta_window_id: str | None = None,
    reviewed_companion: Path | None = None,
    review_decision: Path | None = None,
    review_decision_sha256: str | None = None,
    review_labels: Path | None = None,
    review_labels_sha256: str | None = None,
    runtime_manifest: Path | None = None,
    runtime_manifest_sha256: str | None = None,
    runtime_cache: Path | None = None,
    _reviewed_scenario: Callable | None = None,
) -> dict[str, object]:
    """Run the existing ingest-to-dossier path in an isolated local store."""

    from sqlalchemy import select

    from backend.workflow import LocalWorkflowService
    from wayfinder.artifacts import ArtifactStore, file_sha256
    from wayfinder.domain import (
        Detection,
        GroundTruthCorrection,
        MapGame,
        Observation,
        RawSample,
        Round,
        Series,
        StageRun,
        StateInterval,
    )
    from wayfinder.review import ReviewService
    from wayfinder.reviewed_manifest import load_companion_file
    from wayfinder.store import WayfinderStore

    source = Path(source).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"real VOD source is unavailable: {source}")
    source_digest = file_sha256(source)
    companion_path = (
        Path(reviewed_companion).expanduser().resolve()
        if reviewed_companion is not None
        else None
    )
    companion_payload = (
        load_companion_file(companion_path, source_digest)
        if companion_path is not None
        else None
    )
    decision = _load_review_decision(
        review_decision,
        expected_sha256=review_decision_sha256,
        source_sha256=source_digest,
        companion=companion_path,
    )
    labels = _load_reviewed_labels(
        review_labels,
        expected_sha256=review_labels_sha256,
        source_sha256=source_digest,
    )
    with tempfile.TemporaryDirectory(prefix="wayfinder-real-vod-") as directory:
        root = Path(directory)
        store = WayfinderStore(root / "wayfinder.sqlite3")
        service = LocalWorkflowService.production(
            store,
            ArtifactStore(root / "artifacts"),
            root=ROOT,
            manifest_path=runtime_manifest,
            manifest_sha256=runtime_manifest_sha256,
            cache_root=runtime_cache,
            reviewed_companions={str(source): companion_path} if companion_path else None,
        )
        try:
            windows = service.meta_windows()
            if not windows:
                raise ValueError("no exact recorded Meta Window is available")
            if meta_window_id is None:
                source_window = service.recorded_context.source_window(source_digest)
                if source_window is not None:
                    meta_window_id = source_window.id
                else:
                    team_windows = [
                        row
                        for row in windows
                        if any(
                            str(revision[0]).casefold() == target_team.casefold()
                            for revision in row["roster_revisions"]
                        )
                    ]
                    if len(team_windows) != 1:
                        raise ValueError("select one exact recorded Meta Window")
                    meta_window_id = str(team_windows[0]["id"])
            submitted = service.submit_batch(
                sources=[str(source)],
                target_team=target_team,
                meta_window_id=meta_window_id,
            )
            service.run_batch(submitted["id"])
            batch = service.batch(submitted["id"])
            dossier = service.dossier(
                target_team=target_team, meta_window_id=meta_window_id
            )
            game_ids = [int(row["id"]) for row in batch.get("map_games", ())]
            # Snapshot detector output before any reviewed labels can affect corrections.
            with store.session() as session:
                detector_stages = list(session.scalars(select(StageRun).where(
                    StageRun.map_game_id.in_(game_ids)).order_by(StageRun.id))) if game_ids else []
                detector_rounds = list(session.scalars(select(Round).where(Round.map_game_id.in_(game_ids)))) if game_ids else []
                detector_games = list(session.scalars(select(MapGame).where(MapGame.id.in_(game_ids)))) if game_ids else []
                round_numbers_before = {row.id: row.number for row in detector_rounds}
                game_ordinals_before = {row.id: row.ordinal for row in detector_games}
                round_windows, sampled_times = _sampled_round_windows(detector_rounds, session.scalars(select(StateInterval).where(
                    StateInterval.round_id.in_(round_numbers_before))),
                    probe_readable_end_ms(source, duration_ms=probe_duration_ms(source))) if len(game_ids) == 1 else ({}, {})
            detector_items = [item for game_id in game_ids for item in
                ReviewService(store).review_items(map_game_id=game_id, include_resolved=True)]
            detector_coverage = _stage_coverage_for_games(detector_stages, game_ids)
            detector_stage_ok = all(any(row.map_game_id == game_id and row.stage_key == "vision_detections"
                and row.status == "completed" and not row.stale for row in detector_stages) for game_id in game_ids) and bool(game_ids)
            if _reviewed_scenario is not None:
                _reviewed_scenario(service, game_ids)
            applied_labels = (
                _apply_reviewed_labels(service, game_ids, labels)
                if labels is not None
                else {"status": "not_supplied", "label_count": 0, "correction_ids": []}
            )
            applied_decision = _apply_real_vod_review_decision(
                service, game_ids, decision
            ) if decision is not None else {"status": "not_supplied"}
            dossier = service.dossier(
                target_team=target_team, meta_window_id=meta_window_id
            )
            with store.session() as session:
                stages = list(session.scalars(select(StageRun).order_by(StageRun.id)))
                samples = list(
                    session.scalars(
                        select(RawSample)
                        .join(StateInterval, RawSample.state_interval_id == StateInterval.id)
                        .join(Round, StateInterval.round_id == Round.id)
                        .where(Round.map_game_id.in_(game_ids))
                        .order_by(RawSample.id)
                    )
                ) if game_ids else []
                detection_count = len(
                    list(
                        session.scalars(
                            select(Detection)
                            .join(RawSample, Detection.raw_sample_id == RawSample.id)
                            .join(StateInterval, RawSample.state_interval_id == StateInterval.id)
                            .join(Round, StateInterval.round_id == Round.id)
                            .where(Round.map_game_id.in_(game_ids))
                        )
                    )
                ) if game_ids else 0
                observation_count = len(
                    list(
                        session.scalars(
                            select(Observation)
                            .join(Detection, Observation.detection_id == Detection.id)
                            .join(RawSample, Detection.raw_sample_id == RawSample.id)
                            .join(StateInterval, RawSample.state_interval_id == StateInterval.id)
                            .join(Round, StateInterval.round_id == Round.id)
                            .where(Round.map_game_id.in_(game_ids))
                        )
                    )
                ) if game_ids else 0
                corrections = list(
                    session.scalars(
                        select(GroundTruthCorrection).where(
                            GroundTruthCorrection.map_game_id.in_(game_ids)
                        )
                    )
                ) if game_ids else []
                round_numbers = dict(
                    session.execute(
                        select(Round.id, Round.number).where(
                            Round.map_game_id.in_(game_ids)
                        )
                    ).all()
                ) if game_ids else {}
                selected_maps = list(session.execute(
                    select(Series.external_id, MapGame.ordinal)
                    .join(MapGame, MapGame.series_id == Series.id)
                    .where(MapGame.id.in_(game_ids))
                )) if game_ids else []
            persisted_coverage = tuple(
                row.payload_json
                for row in samples
                if row.payload_json.get("type") == "vision_coverage"
            )
            has_vision_stage = any(
                row.map_game_id in game_ids and row.stage_key == "vision_detections" and not row.stale
                for row in stages
            )
            coverage = _stage_coverage_for_games(stages, game_ids) if has_vision_stage else persisted_coverage
            review_items = [
                item
                for game_id in game_ids
                for item in ReviewService(store).review_items(
                    map_game_id=game_id, include_resolved=True
                )
            ]
            reviewable_count = sum(
                item.kind in {"vision_detection", "vision_observation"}
                for item in review_items
            )
            reviewed_count = sum(
                item.kind in {"vision_detection", "vision_observation"}
                and item.resolved
                for item in review_items
            )
            coverage_item_count = sum(
                item.kind == "vision_coverage" for item in review_items
            )
            stage_statuses = {
                row.stage_key: row.status for row in stages if not row.stale
            }
            vision_corrections = [
                row
                for row in corrections
                if row.target_type in {"detections", "observations"}
            ]
            label_corrections = [
                row for row in corrections if row.correction_kind == "round_observations"
            ]
            correction_ids = {row.id for row in (*vision_corrections, *label_corrections)}
            recomputation_stage_count = sum(
                row.map_game_id in game_ids
                and row.input_json.get("correction_id") in correction_ids
                and row.status == "completed"
                and not row.stale
                for row in stages
            )
            report = real_vod_report(
                source_sha256=source_digest,
                batch_status=str(batch["status"]),
                batch_errors=tuple(
                    str(row["error"])
                    for row in batch.get("sources", ())
                    if row.get("error")
                ),
                stage_statuses=stage_statuses,
                coverage=coverage,
                fact_count=detection_count,
                observation_count=observation_count,
                reviewable_item_count=reviewable_count,
                reviewed_item_count=reviewed_count,
                coverage_item_count=coverage_item_count,
                vision_correction_count=len(vision_corrections),
                reviewed_label_correction_count=len(label_corrections),
                reviewed_label_count=int(applied_labels["label_count"]),
                recomputation_stage_count=recomputation_stage_count,
                dossier=dossier,
                review_decision=applied_decision,
            )
            report["source"] = str(source)
            report["target_team"] = target_team
            report["meta_window_id"] = meta_window_id
            report["reviewed_labels"] = applied_labels
            report["map_game_count"] = len(game_ids)
            game_ordinals = game_ordinals_before
            predictions = []
            for item in detector_items:
                if item.kind != "vision_detection" or not item.competing_facts:
                    continue
                first_fact = item.competing_facts[0]
                original = first_fact.get("original")
                if not isinstance(original, Mapping) or not isinstance(
                    original.get("output_json"), Mapping
                ):
                    continue
                predictions.append({
                    "map_game_ordinal": game_ordinals[item.map_game_id],
                    "round_number": round_numbers_before.get(item.round_id),
                    "code": item.code,
                    "start_ms": item.start_ms,
                    "end_ms": item.end_ms,
                    "confidence": first_fact.get("confidence"),
                    "output": original["output_json"],
                    "crop_sha256": next(
                        (
                            evidence["id"].split(":", 1)[1]
                            for evidence in item.source_evidence
                            if evidence.get("role") == "crop"
                        ),
                        None,
                    ),
                })
            report["predictions"] = predictions
            if labels is not None:
                quality, critical_integrity = _reviewed_label_kill_evaluation(
                    predictions, labels, companion=companion_payload, coverage=detector_coverage if detector_stage_ok else (),
                    selected_map=tuple(selected_maps[0]) if len(selected_maps) == 1 else None,
                    map_game_count=len(game_ids), round_windows=round_windows, plan=sampled_times,
                    sampling_interval_ms=companion_payload.get("observation_sampling_interval_ms", 1_000) if companion_payload else 1_000,
                )
                report["quality"] = quality
                report["critical_integrity"] = critical_integrity
                if quality["status"] == "failed":
                    report["status"] = "failed"
            elif companion_payload is not None:
                quality, critical_integrity = _reviewed_kill_evaluation(
                    predictions,
                    companion_payload.get("observations", ()),
                    coverage=detector_coverage if detector_stage_ok else (),
                    map_game_count=len(game_ids),
                    selected_map=tuple(selected_maps[0]) if len(selected_maps) == 1 else None,
                    round_windows=round_windows,
                    plan=sampled_times,
                    sampling_interval_ms=companion_payload.get(
                        "observation_sampling_interval_ms", 1_000
                    ),
                )
                report["quality"] = quality
                report["critical_integrity"] = critical_integrity
                if quality["status"] == "failed":
                    report["status"] = "failed"
            return report
        finally:
            store.close()


def _stage_coverage_for_games(stages, game_ids) -> tuple[dict[str, object], ...]:
    latest = {}
    for stage in stages:
        if stage.map_game_id in game_ids and stage.stage_key == "vision_detections" and not stage.stale:
            latest[stage.map_game_id] = stage
    return tuple(
        dict(coverage)
        for stage in latest.values()
        if stage.status == "completed"
        for coverage in stage.input_json.get("coverage", ())
        if isinstance(coverage, Mapping)
    )


def _sampled_round_windows(rounds, intervals, last_frame_ms):
    """Live windows of the Rounds the detector samples, by Round, and the times it samples in each window.

    These are the Rounds with a known live start, outcome and owner. The detector plans over whole windows but
    requests nothing after the last frame, so a window that ends while that frame is on screen stops there. One
    that also starts after it holds no time a kill could be seen, but still needs a read beside its first sample.
    Containers report up to about 55 ms more; a longer tail without pictures stays in the plan.
    """
    sampled = {row.id: row.number for row in rounds
        if row.live_start_ms is not None and row.resolution_ms is not None
        and all(CriticalAmbiguity(item["code"], "", 0, 0).permits_live_ownership
                for item in row.metadata_json.get("critical_ambiguities", ()))}
    live = [(sampled[row.round_id], (row.start_ms, row.end_ms)) for row in intervals
            if row.round_id in sampled and row.broadcast_state == "live_observer_feed"]
    planned = sampling_plan(window for _number, window in live)
    windows, plan = {}, {}
    for number, (start, end) in live:
        in_last_frame = last_frame_ms < end <= last_frame_ms + 100
        window = (start, max(start, last_frame_ms + 1) if in_last_frame else end)
        windows.setdefault(number, []).append(window)
        plan[window] = [time for time in planned[start, end] if time < max(start + 1, window[1])]
    return windows, plan


def _reviewed_label_kill_evaluation(predictions, labels, *, companion, coverage, selected_map,
                                    round_windows, map_game_count=1, sampling_interval_ms=1_000, plan=None):
    """Compare only detector output in the explicitly reviewed, live Round scope."""
    predictions = tuple(predictions)
    kills = labels.get("killfeed_events", ())
    scope = labels.get("reviewed_round_scope", {})
    ids = scope.get("round_ids", ()) if isinstance(scope, Mapping) else ()
    critical = {"status": "gated", "replay_leakage": None, "cross_round_duplicates": None,
                "wrong_player_critical_events": None, "requirement": "all counts must be zero on reviewed truth"}
    coverage_available = False

    def gated(reason, count=None, *, truth_known=True):
        result = {"status": "gated", "reason": reason}
        if truth_known and isinstance(kills, (list, tuple)):
            result["truth_count"] = len(kills)
        if count is not None and coverage_available:
            result["prediction_count"] = count
        return result, critical

    if (not isinstance(ids, list) or not ids or scope.get("review_status") != "human_reviewed"
            or scope.get("round_count") != len(ids) or any(not isinstance(x, str) or not x.isascii() or not x.isdigit()
            or x != str(int(x)) or int(x) < 1 for x in ids) or len(ids) != len(set(ids))):
        return gated("reviewed Round scope is invalid", truth_known=False)
    if companion and companion.get("source_sha256") != labels.get("source_sha256"):
        return gated("reviewed companion and label sources do not match", truth_known=False)
    reviewed = {int(row) for row in ids}
    scoped = [row for row in predictions if row.get("code") == "kill" and row.get("round_number") in reviewed]
    if (map_game_count != 1 or not selected_map or not selected_map[0] or
            labels.get("map_game_ordinal") != selected_map[1] or
            any(row.get("code") == "kill" and type(row.get("round_number")) is not int for row in predictions) or
            any(row.get("map_game_ordinal") != selected_map[1] for row in scoped) or
            any(not round_windows.get(number) for number in reviewed)):
        return gated("reviewed Round or single-map ownership is unavailable", len(scoped))
    windows = sorted((left, right, number) for number, intervals in round_windows.items() for left, right in intervals)
    for i, (left, right, number) in enumerate(windows):
        for next_left, _next_right, next_number in windows[i + 1:]:
            if next_left >= right:
                break
            if number != next_number and (number in reviewed or next_number in reviewed):
                return gated("live Round windows have ambiguous ownership", len(scoped))
    if (not isinstance(kills, (list, tuple)) or any(not isinstance(row, Mapping) or row.get("round_id") not in ids
            or type(row.get("timestamp_ms")) is not int or not isinstance(row.get("killer"), str)
            or not isinstance(row.get("victim"), str) or row.get("review_status") != "human_reviewed" for row in kills)):
        return gated("reviewed kill rows are invalid", len(scoped), truth_known=False)
    counts = scope.get("killfeed_event_counts")
    if (not isinstance(counts, Mapping) or set(counts) != set(ids)
            or any(type(value) is not int or value < 0 for value in counts.values())
            or Counter(row["round_id"] for row in kills) != Counter({key: value for key, value in counts.items() if value})):
        return gated("reviewed kill counts do not match the declared scope", len(scoped), truth_known=False)
    if any(not any(left <= row["timestamp_ms"] < right for left, right in round_windows[int(row["round_id"])]) for row in kills) or any(
            type(row.get("start_ms")) is not int or not any(left <= row["start_ms"] < right
            for left, right in round_windows[row["round_number"]]) for row in scoped):
        return gated("reviewed event or prediction is outside its owning live Round", len(scoped))
    for number, timestamp in [(int(row["round_id"]), row["timestamp_ms"]) for row in kills] + [
            (row["round_number"], row["start_ms"]) for row in scoped]:
        owners = {owner for owner, windows in round_windows.items() if any(left <= timestamp < right for left, right in windows)}
        if owners != {number}:
            return gated("reviewed event or prediction has ambiguous Round ownership", len(scoped))
    truth = [{"kind": "kill", "series_key": selected_map[0], "ordinal": selected_map[1],
              "round_number": int(row["round_id"]), "timestamp_ms": row["timestamp_ms"],
              "attributes": {"killer": row["killer"], "victim": row["victim"]}} for row in kills]
    companion_kills = Counter(
        kill for kill in map(reviewed_kill, (companion or {}).get("observations", ()))
        if kill and kill.round_number in reviewed and (kill.series_key, kill.ordinal) == selected_map)
    if companion_kills - Counter(map(reviewed_kill, truth)):
        return gated("reviewed companion and label kill truth conflict", len(scoped))
    problem = _killfeed_sampling_problem(coverage, round_windows, reviewed, plan)
    if problem:
        return gated(problem)
    coverage_available = True
    if not truth:
        return gated("reviewed scope has zero kills; recall is undefined and coverage is not a complete-source assertion", len(scoped))
    quality, critical = _reviewed_kill_evaluation(scoped, truth, coverage=coverage,
        selected_map=selected_map, map_game_count=map_game_count, sampling_interval_ms=sampling_interval_ms,
        round_windows=round_windows, plan=plan)
    if "scope" in quality:
        quality["scope"] = "sampled killfeed in explicitly reviewed Rounds from the exact source; full-map completeness is unknown"
    return quality, critical


# Half a frame at 24 fps: how far a decoded frame can lie from the sample time it was picked for.
_FRAME_ROUNDING_MS = 21


def _killfeed_sampling_problem(coverage, round_windows, numbers, plan=None):
    """Say why the killfeed of these Rounds was not read at every planned sample, or return None.

    Without a `plan` the windows themselves are planned, as for a map that ends before its recording does.
    """

    rows = [row for row in coverage if row.get("lane") == "killfeed"]
    if any(type(row.get("timestamp_ms")) is not int or type(row.get("end_ms")) is not int
           or row["end_ms"] <= row["timestamp_ms"] for row in rows):
        return "killfeed coverage has no usable interval"
    if plan is None:
        plan = sampling_plan(window for windows in round_windows.values() for window in windows)
    for number in sorted(numbers):
        if not round_windows.get(number):
            return "live Round windows are unavailable for a measured Round"
        for left, right in round_windows[number]:
            inside = [row for row in rows if row["timestamp_ms"] < right and row["end_ms"] > left]
            if any(row.get("coverage") != "visible" for row in inside):
                return "killfeed was unreadable, in replay or not live during part of a measured Round"
            seen = bool(inside)
            for time in plan[left, right]:
                states = {row.get("coverage") for row in rows if
                    row["timestamp_ms"] - _FRAME_ROUNDING_MS <= time < row["end_ms"] + _FRAME_ROUNDING_MS}
                # The frame of a sample at the edge of a window can start just outside it, where nothing is live.
                if not states & {"visible", "non_live", "replay"}:
                    return "a planned killfeed sample is missing within a measured Round"
                seen = seen or "visible" in states
            if not seen:
                return "killfeed coverage is unavailable for part of a measured Round"
    return None


def _reviewed_kill_evaluation(
    predictions, observations, *, coverage, selected_map, round_windows, map_game_count=1, sampling_interval_ms=1_000,
    plan=None,
):
    """Score detected kills; `sampling_interval_ms` is only how far apart two matching kills may be."""
    predictions = [row for row in predictions if row.get("code") == "kill"]
    truth = [kill for kill in map(reviewed_kill, observations) if kill]

    def gated(reason):
        return (
            {"status": "gated", "reason": reason, "truth_count": len(truth)},
            {"status": "gated", "replay_leakage": None, "cross_round_duplicates": None,
             "wrong_player_critical_events": None, "requirement": "all counts must be zero on reviewed truth"},
        )

    events = [(kill.round_number, kill.timestamp_ms) for kill in truth]
    events += [(row.get("round_number"), row.get("start_ms")) for row in predictions]
    if (map_game_count != 1 or not selected_map or not selected_map[0]
            or any((kill.series_key, kill.ordinal) != selected_map for kill in truth)):
        return gated("single-map ownership is insufficient to evaluate reviewed events")
    if any(type(number) is not int or type(time) is not int
           or not any(left <= time < right for left, right in round_windows.get(number, ()))
           for number, time in events):
        return gated("reviewed event or prediction is outside its owning live Round")
    problem = _killfeed_sampling_problem(coverage, round_windows, {number for number, _time in events}, plan)
    if problem:
        return gated(problem)
    if any(kill.killer is None or kill.victim is None for kill in truth):
        return gated("a reviewed kill does not name one killer and one victim")
    if not truth:
        return gated("the reviewed companion contains no kill truth")
    truth_by_key = {}
    for kill in truth:
        truth_by_key.setdefault((kill.round_number, kill.killer, kill.victim), []).append(kill.timestamp_ms)

    prediction_by_key = {}
    for row in predictions:
        value = row.get("output", {}).get("value", {})
        key = (
            row["round_number"],
            str(value.get("killer", "")).strip().casefold(),
            str(value.get("victim", "")).strip().casefold(),
        )
        prediction_by_key.setdefault(key, []).append(row["start_ms"])

    timing_errors = []
    true_positive = 0
    for key in truth_by_key.keys() | prediction_by_key.keys():
        truth_times = sorted(truth_by_key.get(key, ()))
        prediction_times = sorted(prediction_by_key.get(key, ()))
        i = j = 0
        while i < len(truth_times) and j < len(prediction_times):
            delta = prediction_times[j] - truth_times[i]
            if abs(delta) <= sampling_interval_ms:
                true_positive += 1
                timing_errors.append(abs(delta))
                i += 1
                j += 1
            elif delta < 0:
                j += 1
            else:
                i += 1

    truth_count = sum(map(len, truth_by_key.values()))
    prediction_count = sum(map(len, prediction_by_key.values()))
    false_positive = prediction_count - true_positive
    false_negative = truth_count - true_positive
    precision = true_positive / prediction_count if prediction_count else None
    recall = true_positive / truth_count
    f1 = (2 * precision * recall / (precision + recall) if precision + recall else 0.0) if precision is not None else None
    gates = VISION_GATES["kill"]
    max_timing_error = max(timing_errors) if timing_errors else None
    timing_gate_ms = sampling_interval_ms
    passed = (
        precision is not None and precision >= gates["precision"]
        and recall >= gates["recall"]
        and max_timing_error is not None
        and max_timing_error <= timing_gate_ms
    )
    quality = {
        "status": "gated" if passed else "failed",
        "reason": (
            "reviewed source metrics pass, but complete independent held-out truth is unavailable"
            if passed
            else "reviewed source kill metrics do not meet the release gate"
        ),
        "scope": "reviewed companion killfeed events from this exact source; completeness is not asserted",
        "capability": "kill",
        "complete_source_truth": False,
        "truth_count": truth_count,
        "prediction_count": prediction_count,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "gates": dict(gates),
        "timing": {
            "status": "gated" if max_timing_error is None else "passed" if max_timing_error <= timing_gate_ms else "failed",
            "max_error_ms": max_timing_error,
            "mean_error_ms": sum(timing_errors) / len(timing_errors) if timing_errors else None,
            "gate_ms": timing_gate_ms,
        },
    }
    critical_integrity = {
        "status": "gated",
        "scope": "round-owned predictions compared with reviewed companion killfeed events",
        "replay_leakage": None,
        "cross_round_duplicates": None,
        "wrong_player_critical_events": None,
        "requirement": "all counts must be zero on reviewed truth",
    }
    return quality, critical_integrity


def real_vod_report(
    *,
    source_sha256: str,
    batch_status: str,
    stage_statuses: Mapping[str, str],
    coverage,
    fact_count: int,
    observation_count: int,
    reviewable_item_count: int,
    reviewed_item_count: int,
    coverage_item_count: int,
    vision_correction_count: int,
    recomputation_stage_count: int,
    dossier: Mapping[str, object],
    reviewed_label_correction_count: int = 0,
    reviewed_label_count: int = 0,
    batch_errors: Sequence[str] = (),
    review_decision: Mapping[str, object] | None = None,
) -> dict[str, object]:
    coverage = tuple(dict(row) for row in coverage)
    counts = Counter(
        f"{row.get('lane', 'unknown')}:{row.get('coverage', 'unknown')}"
        for row in coverage
    )
    reasons = sorted(
        {
            str(row["reason"])
            for row in coverage
            if isinstance(row.get("reason"), str) and row["reason"].strip()
        }
    )
    vision_stage_completed = (
        stage_statuses.get("vision_detections") == "completed"
        and stage_statuses.get("vision_observations") == "completed"
    )
    layout_bound_intervals = sum(bool(row.get("layout_id")) for row in coverage)
    decoded_review_frames = len(
        {
            row.get("timestamp_ms")
            for row in coverage
            if row.get("review_candidate") is True
            and isinstance(row.get("timestamp_ms"), int)
        }
    )
    extracted = layout_bound_intervals > 0 or fact_count > 0
    corrected = vision_correction_count + reviewed_label_correction_count > 0
    recomputed = corrected and recomputation_stage_count > 0
    steps = {
        "ingest": {
            "status": "passed" if batch_status == "completed" else "failed",
            "batch_status": batch_status,
            "reason": "; ".join(batch_errors) or None,
        },
        "vision_stage": {
            "status": "passed" if vision_stage_completed else "failed",
            "detection_stage": stage_statuses.get("vision_detections", "missing"),
            "observation_stage": stage_statuses.get("vision_observations", "missing"),
        },
        "pixel_extraction": {
            "status": "passed" if extracted else "gated",
            "coverage_rows": len(coverage),
            "layout_bound_coverage_interval_count": layout_bound_intervals,
            "decoded_frame_count": decoded_review_frames or None,
            "decoded_frame_count_reason": (
                None
                if decoded_review_frames
                else "compressed gameplay coverage does not retain the decoded frame count"
            ),
            "fact_count": fact_count,
            "observation_count": observation_count,
            "reason": None
            if extracted
            else "the vision stage returned unavailable before decoding a reviewed Round sample",
        },
        "review": {
            "status": "passed"
            if reviewed_item_count + reviewed_label_count
            else "gated",
            "reviewable_item_count": reviewable_item_count,
            "reviewed_item_count": reviewed_item_count,
            "reviewed_label_count": reviewed_label_count,
            "coverage_item_count": coverage_item_count,
            "reason": None
            if reviewed_item_count + reviewed_label_count
            else "no reviewable gameplay fact has a recorded review decision",
        },
        "correction": {
            "status": "passed" if corrected else "gated",
            "vision_correction_count": vision_correction_count,
            "reviewed_label_correction_count": reviewed_label_correction_count,
            "reviewed_label_count": reviewed_label_count,
            "reason": None
            if corrected
            else (
                "no human-reviewed gameplay fact correction was supplied"
                if reviewable_item_count
                else "no reviewable gameplay fact exists without canonical reviewed Round ownership"
            ),
        },
        "selective_recomputation": {
            "status": "passed" if recomputed else "gated",
            "completed_stage_count": recomputation_stage_count,
            "reason": None if recomputed else "no accepted correction exists to recompute",
        },
        "dossier": {
            "status": "passed"
            if stage_statuses.get("dossier") == "completed"
            and isinstance(dossier.get("partial"), bool)
            else "failed",
            "partial": dossier.get("partial"),
            "unknowns": list(dossier.get("unknowns", ())),
        },
    }
    status = (
        "failed"
        if any(row["status"] == "failed" for row in steps.values())
        else "gated"
    )
    return {
        "schema_version": "1.0",
        "status": status,
        "source_sha256": source_sha256,
        "steps": steps,
        "coverage": {
            "status": "measured" if coverage else "gated",
            "counts": dict(sorted(counts.items())),
            "reasons": reasons,
        },
        "quality": {
            "status": "gated",
            "reason": "predictions have not been evaluated against an independent reviewed fact corpus",
        },
        "critical_integrity": {
            "status": "gated",
            "replay_leakage": None,
            "cross_round_duplicates": None,
            "wrong_player_critical_events": None,
            "requirement": "all counts must be zero on reviewed truth",
        },
        "held_out_promotion": {
            "status": "gated",
            "reason": (
                "independent Series, two layouts/resolutions, and complete "
                "supported agent/ability review are unavailable"
            ),
        },
        "capability_flags": {"full_core_vision": False},
        "review_decision": dict(review_decision or {"status": "not_supplied"}),
    }


def _load_reviewed_labels(
    path: Path | None, *, expected_sha256: str | None, source_sha256: str
) -> dict[str, object] | None:
    if path is None:
        if expected_sha256 is not None:
            raise ValueError("reviewed label hash was supplied without a label file")
        return None
    path = Path(path).expanduser().resolve()
    if not is_sha256(expected_sha256) or not path.is_file() or file_sha256(path) != expected_sha256:
        raise ValueError("reviewed label file hash does not match")
    value = _read_object(path)
    scope = value.get("reviewed_round_scope")
    kills = value.get("killfeed_events")
    spike_deaths = value.get("spike_detonation_deaths")
    objectives = value.get("objective_events", [])
    round_ids = scope.get("round_ids") if isinstance(scope, Mapping) else None
    event_counts = (
        scope.get("killfeed_event_counts") if isinstance(scope, Mapping) else None
    )
    if (
        value.get("schema_version") != "candidate-1.1"
        or value.get("source_sha256") != source_sha256
        or not isinstance(value.get("reviewer"), str)
        or not value["reviewer"].strip()
        or isinstance(value.get("map_game_ordinal"), bool)
        or not isinstance(value.get("map_game_ordinal"), int)
        or value["map_game_ordinal"] < 1
        or not isinstance(scope, Mapping)
        or scope.get("review_status") != "human_reviewed"
        or not isinstance(round_ids, list)
        or not round_ids
        or any(not isinstance(row, str) or not row.isdigit() or row != str(int(row)) or int(row) < 1 for row in round_ids)
        or len(round_ids) != len(set(round_ids))
        or scope.get("round_count") != len(set(round_ids))
        or not isinstance(event_counts, Mapping)
        or set(event_counts) != set(round_ids)
        or any(
            isinstance(count, bool) or not isinstance(count, int) or count < 0
            for count in event_counts.values()
        )
        or not isinstance(kills, list)
        or not isinstance(spike_deaths, list)
        or not isinstance(objectives, list)
        or any(not isinstance(row, Mapping) for row in (*kills, *spike_deaths, *objectives))
        or Counter(row.get("round_id") for row in kills)
        != Counter({round_id: count for round_id, count in event_counts.items() if count})
        or any(
            row.get("round_id") not in round_ids
            or row.get("review_status") != "human_reviewed"
            or isinstance(row.get("timestamp_ms"), bool)
            or not isinstance(row.get("timestamp_ms"), int)
            or row["timestamp_ms"] < 0
            or isinstance(row.get("source_timestamp_ms"), bool)
            or not isinstance(row.get("source_timestamp_ms"), int)
            or row["source_timestamp_ms"] < 0
            or any(
                not isinstance(row.get(field), str) or not row[field].strip()
                for field in ("killer", "victim", "evidence")
            )
            or not row["evidence"].startswith("crop-sha256:")
            or not is_sha256(row["evidence"].removeprefix("crop-sha256:"))
            for row in kills
        )
        or any(
            row.get("round_id") not in round_ids
            or row.get("review_status") != "human_reviewed"
            or row.get("cause") != "spike_detonation"
            or row.get("ordinary_kills") is not False
            or not isinstance(row.get("players"), list)
            or not row["players"]
            or any(not isinstance(player, str) or not player.strip() for player in row["players"])
            or any(
                isinstance(row.get(field), bool) or not isinstance(row.get(field), int)
                for field in ("start_ms", "end_ms", "source_start_ms", "source_end_ms")
            )
            or any(
                row[field] < 0
                for field in ("start_ms", "end_ms", "source_start_ms", "source_end_ms")
            )
            or row["end_ms"] <= row["start_ms"]
            or row["source_end_ms"] <= row["source_start_ms"]
            or not isinstance(row.get("tactical_interpretation"), str)
            or not row["tactical_interpretation"].strip()
            for row in spike_deaths
        )
        or any(row.get("round_id") not in round_ids or type(row.get("timestamp_ms")) is not int
            or row["timestamp_ms"] < 0 or type(row.get("source_timestamp_ms")) is not int
            or row["source_timestamp_ms"] < 0 or ("source_offset_ms" in value and (
                type(value["source_offset_ms"]) is not int or value["source_offset_ms"] < 0
                or row["source_timestamp_ms"] != row["timestamp_ms"] + value["source_offset_ms"])) for row in objectives
            if row.get("event") == "plant" and row.get("review_status") == "human_reviewed")
    ):
        raise ValueError("reviewed labels are not source-bound human-reviewed rows")
    return {**value, "reviewed_labels_sha256": expected_sha256, "_reviewed_labels_path": str(path)}


def _possible_reviewed_baseline_plant(row):
    if not isinstance(row, Mapping) or row.get("reviewed") is not True:
        return False
    attrs = row.get("attributes") if isinstance(row.get("attributes"), Mapping) else {}
    kind = str(row.get("kind", "")).casefold()
    if kind == "spike_plant":
        return True
    if kind != "objective" and str(attrs.get("vision_kind", "")).casefold() != "objective":
        return False
    value = attrs.get("vision_value") if isinstance(attrs.get("vision_value"), Mapping) else {}
    event = str(value.get("event", "")).casefold()
    state = str(value.get("spike_state", "")).casefold()
    text = str(row.get("value", "")).casefold()
    if state in {"plant", "planted", "spike_plant", "spike_planted"} or text in {"plant", "planted", "spike_plant", "spike_planted"}:
        return True
    return event not in {"defuse", "detonation", "terminal", "pickup", "drop", "carrier"}


def _apply_reviewed_labels(service, game_ids, labels):
    from sqlalchemy import select

    from wayfinder.domain import MapGame, Round
    from wayfinder.review import _effective_interval_rows, _timestamp_is_live

    label_path = labels.get("_reviewed_labels_path")
    if not isinstance(label_path, str):
        raise ValueError("reviewed label provenance is unavailable")
    label_artifact = service.artifacts.put_file(Path(label_path), "application/vnd.wayfinder.reviewed-labels+json")
    if label_artifact.sha256 != labels.get("reviewed_labels_sha256"):
        raise ValueError("reviewed label file changed after validation")
    service.store.register_artifact(label_artifact)

    ordinal = labels["map_game_ordinal"]
    if ordinal > len(game_ids):
        raise ValueError("reviewed labels do not target an actual Map Game")
    game_id = game_ids[ordinal - 1]
    with service.store.session() as session:
        game = session.get(MapGame, game_id)
        if game is None:
            raise ValueError("reviewed labels do not target an actual Map Game")
        rounds = {
            row.number: {
                "id": row.id,
                "start_ms": row.setup_start_ms,
                "end_ms": row.metadata_json.get("end_ms", row.resolution_ms),
            }
            for row in session.scalars(
                select(Round).where(Round.map_game_id == game_id).order_by(Round.number)
            )
        }
        source_id = game.series.segment.source_id
        intervals = _effective_interval_rows(session, game.series.segment_id)
        context = game.metadata_json.get("competitive_context", {})
        compositions = context.get("compositions", {}) if isinstance(context, Mapping) else {}
        target_players = {
            str(player).casefold()
            for team, players in compositions.items()
            if str(team).casefold() == game.series.target_team.casefold()
            and isinstance(players, Mapping)
            for player in players
        }
        all_players = {
            str(player).casefold()
            for players in compositions.values()
            if isinstance(players, Mapping)
            for player in players
        }
    if not target_players:
        raise ValueError("reviewed labels require a recorded Target Team roster")
    labeled_players = {
        str(row[field]).casefold()
        for row in labels["killfeed_events"]
        for field in ("killer", "victim")
    } | {
        str(player).casefold()
        for row in labels["spike_detonation_deaths"]
        for player in row["players"]
    }
    if not labeled_players <= all_players:
        raise ValueError("reviewed labels contain a player outside the recorded rosters")
    labeled_rounds = {
        int(round_id) for round_id in labels["reviewed_round_scope"]["round_ids"]
    }
    if not labeled_rounds or any(number not in rounds for number in labeled_rounds):
        raise ValueError("reviewed labels require reviewed official Round ownership")
    plants = [row for row in labels.get("objective_events", [])
              if row.get("event") == "plant" and row.get("review_status") == "human_reviewed"]
    if len({row["round_id"] for row in plants}) != len(plants):
        raise ValueError("reviewed labels contain more than one plant in a Round; reconcile them first")
    if plants:
        from backend.recompute import _source_stage_payload
        baseline = _source_stage_payload(service.store, service.artifacts, game_id, "tactical_claims")
        if baseline is None and game.metadata_json.get("signal_manifest_artifact_id") is not None:
            raise ValueError("reviewed plant requires an intact tactical baseline")
        if baseline is not None and not isinstance(baseline, list):
            raise ValueError("reviewed plant requires an intact tactical baseline")
        for plant in plants:
            for stored in baseline or []:
                if not isinstance(stored, Mapping) or stored.get("round_number") != int(plant["round_id"]):
                    continue
                for prior in stored.get("observations", []):
                    if _possible_reviewed_baseline_plant(prior):
                        if prior.get("timestamp_ms") == plant["timestamp_ms"]:
                            raise ValueError("reviewed plant already exists in this Round baseline; reconcile evidence")
                        raise ValueError("reviewed plant conflicts with another plant in this Round baseline")
        from wayfinder.review import _has_objective_vision_corrections
        with service.store.session() as session:
            if _has_objective_vision_corrections(session, service.store.corrections_for_map_game(game_id),
                    round_ids={rounds[int(row["round_id"])]["id"] for row in plants}):
                raise ValueError("reviewed plant needs manual reconciliation with existing vision corrections")
    source_path = service._source_artifact_path(labels["source_sha256"])

    def clip_evidence(round_number, timestamp_ms):
        bounds = rounds[round_number]
        start_ms, end_ms = bounds["start_ms"], bounds["end_ms"]
        if (
            not isinstance(start_ms, int)
            or not isinstance(end_ms, int)
            or not start_ms <= timestamp_ms < end_ms
        ):
            raise ValueError("reviewed label is outside its owning Round")
        if not _timestamp_is_live(timestamp_ms, bounds["id"], intervals):
            raise ValueError("reviewed label is outside effective live Round evidence")
        live = next(row for row in intervals if row["round_id"] == bounds["id"]
                    and row["broadcast_state"] == "live_observer_feed"
                    and row["start_ms"] <= timestamp_ms < row["end_ms"])
        start_ms, end_ms = max(start_ms, live["start_ms"]), min(end_ms, live["end_ms"])
        for row in intervals:
            if row["broadcast_state"] not in {"replay", "replay_transition"}:
                continue
            if row["end_ms"] <= timestamp_ms:
                start_ms = max(start_ms, row["end_ms"])
            elif row["start_ms"] > timestamp_ms:
                end_ms = min(end_ms, row["start_ms"])
        spec = evidence_clip(
            source_id=str(source_id),
            source_sha256=labels["source_sha256"],
            timestamp_ms=timestamp_ms,
            interval_start_ms=start_ms,
            interval_end_ms=end_ms,
        )
        return service._materialize_evidence_clip(spec, source_path).sha256

    def role(player):
        return "target_team" if str(player).casefold() in target_players else "opponent"

    grouped = {number: [] for number in labeled_rounds}
    prefix = str(labels["source_sha256"])[:12]
    for row in labels["killfeed_events"]:
        round_number = int(row["round_id"])
        killer, victim = str(row["killer"]), str(row["victim"])
        timestamp_ms = int(row["timestamp_ms"])
        evidence_id = clip_evidence(round_number, timestamp_ms)
        grouped.setdefault(round_number, []).append({
            "id": f"reviewed:{prefix}:r{round_number}:kill:{timestamp_ms}:{killer}:{victim}",
            "timestamp_ms": timestamp_ms,
            "kind": "kill",
            "value": f"{killer}>{victim}",
            "player": killer,
            "team_role": role(killer),
            "evidence_ids": [evidence_id],
            "attributes": {
                "source_sha256": labels["source_sha256"],
                "killer": killer,
                "killer_role": role(killer),
                "victim": victim,
                "victim_role": role(victim),
                "ordinary_kill": True,
                "source_timestamp_ms": int(row["source_timestamp_ms"]),
                "reviewed_scope_complete_map_game": False,
                "reviewed_scope_complete_round_killfeed": True,
            },
        })
    for row in labels["spike_detonation_deaths"]:
        round_number = int(row["round_id"])
        evidence_id = clip_evidence(round_number, int(row["start_ms"]))
        for player in row["players"]:
            timestamp_ms = int(row["start_ms"])
            grouped.setdefault(round_number, []).append({
                "id": f"reviewed:{prefix}:r{round_number}:spike-death:{player}",
                "timestamp_ms": timestamp_ms,
                "kind": "spike_detonation_death",
                "value": str(player),
                "player": str(player),
                "team_role": role(player),
                "evidence_ids": [evidence_id],
                "attributes": {
                    "source_sha256": labels["source_sha256"],
                    "cause": "spike_detonation",
                    "ordinary_kill": False,
                    "tactical_interpretation": str(row["tactical_interpretation"]),
                    "reviewed_scope_complete_map_game": False,
                    "reviewed_scope_complete_round_killfeed": True,
                },
            })
    for row in plants:
        round_number, timestamp_ms = int(row["round_id"]), row["timestamp_ms"]
        grouped[round_number].append({
            "id": f"reviewed:{prefix}:r{round_number}:plant:{timestamp_ms}",
            "timestamp_ms": timestamp_ms, "kind": "spike_plant", "value": "planted",
            "team_role": "unknown", "evidence_ids": [clip_evidence(round_number, timestamp_ms)],
            "attributes": {"source_sha256": labels["source_sha256"], "reviewed_label_objective": "plant",
                           "reviewed_labels_sha256": labels["reviewed_labels_sha256"],
                           "source_timestamp_ms": row["source_timestamp_ms"]},
        })
    from wayfinder.corrections import effective_correction_leaves

    leaves = effective_correction_leaves(service.store.corrections_for_map_game(game_id))
    operations = []
    for number, observations in sorted(grouped.items()):
        replacement = {"observations": observations, "reviewed_scope_complete_round_killfeed": True,
                       "reviewed_labels_sha256": labels["reviewed_labels_sha256"]}
        existing = [row for row in leaves if row.target_type == "rounds" and row.target_id == rounds[number]["id"]
                    and row.correction_kind == "round_observations"]
        if len(existing) > 1:
            raise ValueError("existing reviewed Round corrections require manual reconciliation")
        prior = existing[0] if existing else None
        reason = "Apply the approved two-Round killfeed and spike-detonation labels."
        supersedes_id = None
        if prior is not None:
            old = prior.replacement_json
            without_plants = {**replacement, "observations": [row for row in observations if row["kind"] != "spike_plant"]}
            if prior.review_item_key is not None or prior.reviewer != str(labels["reviewer"]) or old not in (replacement, without_plants):
                raise ValueError("existing reviewed Round observations require manual reconciliation")
            if old == replacement:
                reason, supersedes_id = prior.reason, prior.supersedes_id
            else:
                reason, supersedes_id = "Add source-reviewed plant to the existing Round labels.", prior.id
        operations.append({"correction_kind": "round_observations", "map_game_id": game_id,
            "target_id": rounds[number]["id"], "replacement": replacement, "reason": reason,
            "author": str(labels["reviewer"]), "supersedes_id": supersedes_id})
    corrections = [service.apply_correction(**operation) for operation in operations]
    return {
        "status": "applied",
        "map_game_id": game_id,
        "round_numbers": sorted(grouped),
        "label_count": sum(len(rows) for rows in grouped.values()),
        "correction_ids": [row["id"] for row in corrections],
        "complete_map_game": False,
    }


def _load_review_decision(
    path: Path | None,
    *,
    expected_sha256: str | None,
    source_sha256: str,
    companion: Path | None,
) -> dict[str, object] | None:
    if path is None:
        if expected_sha256 is not None:
            raise ValueError("review decision hash was supplied without a decision file")
        return None
    path = Path(path).expanduser().resolve()
    if not is_sha256(expected_sha256) or not path.is_file() or file_sha256(path) != expected_sha256:
        raise ValueError("review decision file hash does not match")
    value = _read_object(path)
    if (
        set(value) != {
            "schema_version",
            "review_status",
            "source_sha256",
            "companion_sha256",
            "map_game_ordinal",
            "review_item",
            "replacement",
            "reason",
            "author",
        }
        or value.get("schema_version") != "1.1"
        or value.get("review_status") != "human_reviewed"
        or value.get("source_sha256") != source_sha256
        or companion is None
        or value.get("companion_sha256") != file_sha256(companion)
        or isinstance(value.get("map_game_ordinal"), bool)
        or not isinstance(value.get("map_game_ordinal"), int)
        or value["map_game_ordinal"] < 1
        or not isinstance(value.get("review_item"), Mapping)
        or set(value["review_item"]) != {"kind", "code", "round_number", "value"}
        or not isinstance(value.get("replacement"), Mapping)
        or not value["replacement"]
        or any(not isinstance(value.get(name), str) or not value[name].strip() for name in ("reason", "author"))
    ):
        raise ValueError("review decision is not human-reviewed and source/companion bound")
    selector = value["review_item"]
    expected_value = selector.get("value")
    if (
        any(not isinstance(selector.get(name), str) or not selector[name].strip() for name in ("kind", "code"))
        or isinstance(selector.get("round_number"), bool)
        or not isinstance(selector.get("round_number"), int)
        or selector["round_number"] < 1
        or not isinstance(expected_value, Mapping)
        or not expected_value
        or any(
            not isinstance(name, str)
            or not name.strip()
            or isinstance(item, str) and not item.strip()
            or not isinstance(item, (str, int, float, bool))
            for name, item in expected_value.items()
        )
    ):
        raise ValueError("review decision item selector is invalid")
    return value


def _apply_real_vod_review_decision(service, game_ids, decision):
    from sqlalchemy import select

    from wayfinder.domain import Round
    from wayfinder.review import ReviewService

    ordinal = decision["map_game_ordinal"]
    if ordinal > len(game_ids):
        raise ValueError("review decision does not target an actual Map Game")
    game_id = game_ids[ordinal - 1]
    selector = decision["review_item"]
    with service.store.session() as session:
        round_numbers = dict(
            session.execute(
                select(Round.id, Round.number).where(Round.map_game_id == game_id)
            ).all()
        )
    items = []
    for item in ReviewService(service.store).review_items(map_game_id=game_id):
        if (
            item.kind != selector["kind"]
            or item.code != selector["code"]
            or round_numbers.get(item.round_id) != selector["round_number"]
        ):
            continue
        matching_facts = [
            fact
            for fact in item.competing_facts
            if _matches_decision_value(fact, selector["value"])
        ]
        if len(matching_facts) == 1:
            items.append(item)
    if len(items) != 1 or items[0].correction_kind is None or items[0].target_id is None:
        raise ValueError("review decision does not target one actual vision review item")
    item = items[0]
    correction = service.apply_correction(
        correction_kind=item.correction_kind,
        map_game_id=game_id,
        target_id=item.target_id,
        replacement=dict(decision["replacement"]),
        reason=decision["reason"],
        author=decision["author"],
        review_item_key=item.key,
    )
    return {
        "status": "applied",
        "map_game_id": game_id,
        "review_item_key": item.key,
        "correction_id": correction["id"],
    }


def _matches_decision_value(fact, expected):
    original = fact.get("original") if isinstance(fact, Mapping) else None
    output = original.get("output_json") if isinstance(original, Mapping) else None
    actual = output.get("value") if isinstance(output, Mapping) else None
    if not isinstance(actual, Mapping):
        return False
    return all(
        actual.get(name).casefold() == value.casefold()
        if isinstance(actual.get(name), str) and isinstance(value, str)
        else actual.get(name) == value
        for name, value in expected.items()
    )


def _load_report(path: Path) -> VisionEvaluationReport:
    try:
        report = VisionEvaluationReport(**_read_object(path))
        if (
            report.schema_version != "1.0"
            or report.status not in {"passed", "failed", "gated"}
            or report.split not in {"train", "validation", "test"}
            or report.sampling_interval_ms < 1
            or not all(
                isinstance(value, dict)
                for value in (
                    report.capabilities,
                    report.baseline,
                    report.capability_flags,
                    report.critical_errors,
                    report.timing,
                    report.review_burden,
                    report.parity,
                )
            )
        ):
            raise TypeError("report fields have invalid values")
        return report
    except (KeyError, TypeError) as error:
        raise VisionEvaluationError(f"invalid vision evaluation report: {error}") from error


def _emit(value: object, output: Path | None = None) -> None:
    encoded = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(output)
    print(encoded, end="")


def training_eligibility(rows, baseline, *, capability):
    rows = tuple(rows)
    reasons = []
    if baseline.split != DatasetSplit.VALIDATION.value:
        reasons.append("training baseline must use the validation split")
    if capability not in VISION_GATES:
        reasons.append(f"unknown capability: {capability}")
        capability_rows = ()
    else:
        capability_rows = tuple(
            row
            for row in rows
            if row.raw_label and row.raw_label.startswith(f"{capability}:")
        )
        result = baseline.capabilities.get(capability)
        if not isinstance(result, Mapping) or result.get("status") != "failed":
            reasons.append("the measured deterministic baseline did not miss its gate")
    policy = VISION_CAPABILITY_POLICY.get(capability, {})
    required_components = policy.get("baseline_components", ())
    if (
        baseline.baseline.get("kind") != "template_ocr_transition"
        or baseline.baseline.get("status") != "measured"
        or baseline.baseline.get("learned_fallback") is not False
        or any(
            baseline.baseline.get("components", {}).get(name) != "measured"
            for name in required_components
        )
        or (
            policy.get("requires_ocr")
            and baseline.baseline.get("components", {}).get("tesseract") != "measured"
        )
    ):
        reasons.append("measured template/OCR/transition baseline evidence is missing")
    if not rows or any(row.review_status != AnnotationReviewStatus.REVIEWED for row in rows):
        reasons.append("training requires reviewed annotations only")
    try:
        validate_split_groups(rows)
    except ContractError as error:
        reasons.append(str(error))
    if not any(row.split == DatasetSplit.TRAIN for row in capability_rows):
        reasons.append("training split is missing")
    if not any(row.split == DatasetSplit.VALIDATION for row in capability_rows):
        reasons.append("independent validation split is missing")
    if (
        len({row.series_id for row in capability_rows}) < 2
        or len({row.package_id for row in capability_rows}) < 2
    ):
        reasons.append("independent Series and broadcast packages are required")
    return {
        "eligible": not reasons,
        "capability": capability,
        "architecture": "mobilenet_v3_small",
        "scope": "reviewed fixed-ROI crops only",
        "reasons": reasons,
    }


def train_fixed_roi(
    *,
    capability: str,
    annotations_path: Path,
    baseline_path: Path,
    crop_cache: Path,
    output: Path,
    seed: int = 17,
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 0.001,
    trainer: Callable | None = None,
) -> dict[str, object]:
    """Train one unreviewed fixed-ROI candidate from reviewed content-addressed crops."""

    crop_cache = Path(crop_cache).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if not crop_cache.is_dir():
        raise ValueError("reviewed crop cache is unavailable")
    if output == ROOT or ROOT in output.parents:
        raise ValueError("training output must stay outside the repository")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < 0
        or isinstance(epochs, bool)
        or not isinstance(epochs, int)
        or epochs < 1
        or isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
        or isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or learning_rate <= 0
    ):
        raise ValueError("training seed and schedule are invalid")
    rows = load_annotations(annotations_path)
    baseline = _load_report(baseline_path)
    decision = training_eligibility(rows, baseline, capability=capability)
    if not decision["eligible"]:
        raise VisionEvaluationError("; ".join(decision["reasons"]))
    selected = tuple(
        row
        for row in rows
        if row.raw_label
        and row.raw_label.startswith(f"{capability}:")
        and row.coverage == CoverageState.VISIBLE
        and row.split != DatasetSplit.TEST
    )
    samples, labels, classes = _whole_slot_training_samples(selected, crop_cache)
    if len(labels) < 2:
        raise VisionEvaluationError(
            "fixed-ROI training requires at least two reviewed whole-slot classes"
        )
    schedule = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": float(learning_rate),
        "device": "cpu",
        "deterministic_algorithms": True,
    }
    checkpoint_bytes, metrics = (trainer or _train_mobilenet_v3_small)(
        samples, labels, schedule
    )
    if not isinstance(checkpoint_bytes, bytes) or not checkpoint_bytes:
        raise ValueError("trainer did not return a TorchScript artifact")
    if not isinstance(metrics, Mapping):
        raise ValueError("trainer did not return measured metrics")
    metrics = dict(metrics)
    pretrained_weights = metrics.pop("pretrained_weights", None)
    if trainer is None and (
        not isinstance(pretrained_weights, Mapping)
        or pretrained_weights.get("name")
        != "MobileNet_V3_Small_Weights.IMAGENET1K_V1"
        or not isinstance(pretrained_weights.get("url"), str)
        or not pretrained_weights["url"].startswith("https://")
        or not is_sha256(pretrained_weights.get("sha256"))
    ):
        raise ValueError("pretrained weight provenance is incomplete")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("training output already exists")
    checkpoint_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
    model_id = f"{capability}-mobilenet-v3-small"
    model_version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runtime_contract = validate_ability_runtime_contract(
        {
            "task": FIXED_ROI_ABILITY_TASK,
            "region": "side_rail",
            "package_ids": sorted({row.package_id for row in selected}),
            "input": {
                "name": "images",
                "shape": [1, 3, 224, 224],
                "dtype": "float32",
                "channel_order": "RGB",
                "resize_rule": "stretch_bilinear",
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
            "output": {"name": "logits"},
            "classes": list(classes),
            "min_confidence": 0.9,
        }
    )
    card = {
        "schema_version": "candidate-1.0",
        "review_status": "unreviewed",
        "model_id": model_id,
        "model_version": model_version,
        "architecture": "mobilenet_v3_small",
        "capability": capability,
        "checkpoint_sha256": checkpoint_sha256,
        "corpus_sha256": file_sha256(annotations_path),
        "baseline_report_sha256": file_sha256(baseline_path),
        "class_labels": list(labels),
        "input": {
            "shape": [1, 3, 224, 224],
            "dtype": "float32",
            "range": [0, 1],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "pretrained_weights": dict(pretrained_weights) if pretrained_weights else None,
        "runtime_contract": runtime_contract,
        "split_lineage": split_lineage(rows),
        "supported_agents": sorted(
            {row["agent"] for row in classes}, key=str.casefold
        ),
        "supported_abilities": sorted(
            {
                ability["ability"]
                for row in classes
                for ability in row["abilities"]
            },
            key=str.casefold,
        ),
        "seed": seed,
        "schedule": schedule,
        "metrics": metrics,
        "cpu_oracle": "fp32",
        "coreml_parity": "unavailable",
        "promotion_status": "blocked_pending_held_out_gates_and_review",
    }
    with tempfile.TemporaryDirectory(prefix=".wayfinder-train-", dir=output.parent) as directory:
        temporary = Path(directory) / "candidate"
        temporary.mkdir()
        (temporary / "model.torchscript").write_bytes(checkpoint_bytes)
        (temporary / "candidate-model-card.json").write_text(
            json.dumps(card, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (temporary / "cpu-artifact-metadata.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "review_status": "unreviewed",
                    "artifact_format": "torchscript",
                    "artifact_sha256": checkpoint_sha256,
                    "checkpoint_sha256": checkpoint_sha256,
                    "model_id": model_id,
                    "model_version": model_version,
                    "provider": "pytorch-cpu-fp32",
                    "precision": "fp32",
                    "runtime_contract": runtime_contract,
                    "provenance": str(Path(annotations_path).resolve()),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(output)
    checkpoint = output / "model.torchscript"
    model_card = output / "candidate-model-card.json"
    cpu_metadata = output / "cpu-artifact-metadata.json"
    return {
        "status": "trained_unreviewed",
        "checkpoint": str(checkpoint),
        "model_card": str(model_card),
        "cpu_metadata": str(cpu_metadata),
        "checkpoint_sha256": checkpoint_sha256,
        "metrics": metrics,
    }


def _whole_slot_training_samples(rows, crop_cache):
    groups = {}
    for row in rows:
        if row.slot is None or not row.agent:
            raise VisionEvaluationError(
                "fixed-ROI ability training requires a bound rail slot and agent"
            )
        key = (
            row.source_sha256,
            row.crop_sha256,
            row.slot,
            row.timestamp_ms,
            row.start_ms,
            row.end_ms,
            row.split.value,
            row.broadcast_id,
            row.series_id,
            row.package_id,
            row.agent,
            row.player,
        )
        groups.setdefault(key, []).append(row)

    expected_by_agent = {}
    parsed = []
    for key, group in sorted(groups.items()):
        dead = [row for row in group if row.raw_label == "ability_state:dead"]
        if dead:
            if len(group) != 1 or dead[0].ability is not None:
                raise VisionEvaluationError(
                    "dead whole-slot classes cannot carry individual abilities"
                )
            value = {"agent": key[-2], "life_state": "dead", "abilities": []}
        else:
            abilities = []
            seen = set()
            for row in sorted(group, key=lambda item: (item.ability or "").casefold()):
                if not row.ability or row.ability.casefold() in seen:
                    raise VisionEvaluationError(
                        "whole-slot classes require unique named abilities"
                    )
                seen.add(row.ability.casefold())
                abilities.append(_ability_state_class(row))
            expected_by_agent.setdefault(key[-2].casefold(), set()).update(seen)
            value = {
                "agent": key[-2],
                "life_state": "alive",
                "abilities": abilities,
            }
        parsed.append((key, value))

    for _key, value in parsed:
        if value["life_state"] == "alive" and {
            row["ability"].casefold() for row in value["abilities"]
        } != expected_by_agent[value["agent"].casefold()]:
            raise VisionEvaluationError(
                "every alive crop/slot class must contain the complete reviewed ability list"
            )

    class_by_label = {}
    prepared = []
    for key, value in parsed:
        canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
        label = f"slot-class:{hashlib.sha256(canonical.encode()).hexdigest()[:16]}"
        class_by_label[label] = value
        path = crop_cache / f"{key[1]}.png"
        if not path.is_file():
            raise ValueError(f"reviewed crop cache is missing {key[1]}")
        content = path.read_bytes()
        if file_sha256(path) != key[1] or not content.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"reviewed crop cache hash does not match {key[1]}")
        prepared.append((content, label, key[6]))
    labels = tuple(sorted(class_by_label))
    return (
        tuple(prepared),
        labels,
        tuple(class_by_label[label] for label in labels),
    )


def _ability_state_class(row):
    parts = row.raw_label.split(":")[1:]
    state = available = charges = None
    try:
        if parts[0] == "available":
            available = True
            charges = int(parts[1]) if len(parts) == 2 else None
        elif parts[0] in {"spent", "unavailable"} and len(parts) == 1:
            available, charges = False, 0
        elif parts[0] == "charges" and len(parts) == 2:
            charges = int(parts[1])
            available = charges > 0
        elif parts[0] == "state" and len(parts) == 2 and parts[1]:
            state = parts[1]
        else:
            raise ValueError
    except (IndexError, TypeError, ValueError) as error:
        raise VisionEvaluationError(
            f"unsupported reviewed ability-state label: {row.raw_label}"
        ) from error
    if charges is not None and charges < 0:
        raise VisionEvaluationError("ability charges cannot be negative")
    return {
        "ability": row.ability,
        "state": state,
        "available": available,
        "charges": charges,
    }


def _train_mobilenet_v3_small(samples, labels, schedule):
    missing = [name for name in ("torch", "torchvision") if importlib.util.find_spec(name) is None]
    if missing:
        raise VisionEvaluationError(f"training runtime unavailable: {', '.join(missing)}")
    import cv2
    import numpy as np
    import torch
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    torch.manual_seed(schedule["seed"])
    torch.use_deterministic_algorithms(True)
    label_ids = {label: index for index, label in enumerate(labels)}
    mean = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)

    def tensor(content):
        pixels = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            raise ValueError("reviewed crop cannot be decoded")
        pixels = cv2.cvtColor(cv2.resize(pixels, (224, 224)), cv2.COLOR_BGR2RGB)
        value = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).float().div(255)
        return (value - mean) / std

    prepared = tuple((tensor(content), label_ids[label], split) for content, label, split in samples)
    training = tuple(row for row in prepared if row[2] == DatasetSplit.TRAIN.value)
    validation = tuple(
        row for row in prepared if row[2] == DatasetSplit.VALIDATION.value
    )
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=weights).cpu()
    weights_path = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    if not weights_path.is_file():
        raise VisionEvaluationError("pretrained torchvision weights are unavailable")
    model.classifier[-1] = torch.nn.Linear(
        model.classifier[-1].in_features, len(labels)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=schedule["learning_rate"])
    loss_fn = torch.nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(schedule["seed"])
    model.train()
    for _epoch in range(schedule["epochs"]):
        order = torch.randperm(len(training), generator=generator).tolist()
        for start in range(0, len(order), schedule["batch_size"]):
            batch = [training[index] for index in order[start : start + schedule["batch_size"]]]
            inputs = torch.stack([row[0] for row in batch])
            targets = torch.tensor([row[1] for row in batch], dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs), targets)
            loss.backward()
            optimizer.step()
    model.eval()
    correct = 0
    with torch.no_grad():
        for inputs, target, _split in validation:
            correct += int(model(inputs.unsqueeze(0)).argmax(1).item() == target)
    buffer = io.BytesIO()
    torch.jit.save(torch.jit.script(model), buffer)
    return buffer.getvalue(), {
        "validation_accuracy": correct / len(validation) if validation else None,
        "validation_count": len(validation),
        "pretrained_weights": {
            "name": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
            "url": weights.url,
            "sha256": file_sha256(weights_path),
        },
    }


def promotion_eligibility(report, *, model_card, parity):
    reasons = []
    required = (
        "schema_version", "model_id", "model_version", "architecture", "capability",
        "checkpoint_sha256", "corpus_sha256", "prediction_sha256",
        "gate_report_sha256", "cpu_oracle",
        "parity_report_sha256", "coreml_parity", "rollback_model_id",
        "rollback_checkpoint_sha256", "coreml_artifact_sha256",
    )
    for field in required:
        if not isinstance(model_card.get(field), str) or not model_card[field].strip():
            reasons.append(f"model card is missing {field}")
    for field in (
        "checkpoint_sha256",
        "corpus_sha256",
        "prediction_sha256",
        "gate_report_sha256",
        "parity_report_sha256",
        "rollback_checkpoint_sha256",
        "coreml_artifact_sha256",
    ):
        value = model_card.get(field, "")
        if isinstance(value, str) and not is_sha256(value):
            reasons.append(f"model card {field} must be a SHA-256 digest")
    if model_card.get("schema_version") != "1.0":
        reasons.append("model card schema_version must be 1.0")
    if model_card.get("architecture") not in {"mobilenet_v3_small", "yolo11n"}:
        reasons.append("model card architecture is unsupported")
    if not isinstance(model_card.get("split_lineage"), dict):
        reasons.append("model card is missing split_lineage")
    if model_card.get("cpu_oracle") != "fp32" or model_card.get("coreml_parity") != "passed":
        reasons.append("model card must record FP32 oracle and passed Core ML parity")
    capability = model_card.get("capability")
    if capability not in VISION_GATES:
        reasons.append("model cards must target one specialized lane")
    supported_agents = model_card.get("supported_agents")
    supported_abilities = model_card.get("supported_abilities")
    if not is_unique_text_list(supported_agents) or not is_unique_text_list(
        supported_abilities
    ):
        reasons.append("model card supported agent and ability lists must be unique text")
    elif VISION_CAPABILITY_POLICY.get(capability, {}).get(
        "requires_supported_agents"
    ) and not supported_agents:
        reasons.append("this lane must declare its supported agents")
    elif VISION_CAPABILITY_POLICY.get(capability, {}).get(
        "requires_supported_abilities"
    ) and not supported_abilities:
        reasons.append("this lane must declare its supported abilities")
    if capability == "ability_state":
        try:
            runtime = validate_ability_runtime_contract(model_card.get("runtime_contract"))
            validate_ability_parity_evidence(
                parity,
                checkpoint_sha256=model_card.get("checkpoint_sha256"),
                coreml_artifact_sha256=model_card.get("coreml_artifact_sha256"),
                model_id=model_card.get("model_id"),
                model_version=model_card.get("model_version"),
                runtime_contract=runtime,
            )
        except ValueError as error:
            reasons.append(str(error))
    passed = (
        capability in report.capabilities
        and report.capabilities[capability]["status"] == "passed"
    )
    if not passed:
        reasons.append("the selected capability did not pass its quality gate")
    if any(report.critical_errors.values()) or report.timing.get("status") != "passed":
        reasons.append("critical-integrity or timing gates did not pass")
    if report.review_burden.get("status") != "passed":
        reasons.append("measured review-burden evidence did not pass")
    policy = VISION_CAPABILITY_POLICY.get(capability, {})
    if (
        report.baseline.get("kind") != "template_ocr_transition"
        or report.baseline.get("status") != "measured"
        or report.baseline.get("learned_fallback") is not False
        or any(
            report.baseline.get("components", {}).get(name) != "measured"
            for name in policy.get("baseline_components", ())
        )
        or (
            policy.get("requires_ocr")
            and report.baseline.get("components", {}).get("tesseract") != "measured"
        )
    ):
        reasons.append("measured deterministic baseline evidence is required")
    if parity.get("cpu_fp32") != "passed" or parity.get("coreml_fp16") != "passed":
        reasons.append("CPU FP32 and Core ML FP16 parity evidence must pass")
    if dict(report.parity) != dict(parity):
        reasons.append("parity evidence does not match the hashed gate report")
    if any(
        getattr(report, field, None) != model_card.get(field)
        for field in ("checkpoint_sha256", "corpus_sha256", "prediction_sha256")
    ):
        reasons.append(
            "evaluation artifact lineage does not match the checkpoint, corpus, and prediction"
        )
    return {"eligible": not reasons, "reasons": reasons}


def seed_vision_candidates(
    *,
    source,
    seed_plan,
    output,
    registry=None,
    capture_factory=None,
    backend="opencv",
    crop_cache=None,
):
    source, plan = Path(source), _seed_plan(seed_plan)
    if not source.is_file():
        raise VisionEvaluationError(f"seed source is unavailable: {source}")
    source_sha256 = file_sha256(source)
    registry = registry or load_layout_registry()
    layouts = [row for row in registry.layouts if row.layout_id == plan["layout_id"]]
    if len(layouts) != 1 or source_sha256 not in layouts[0].source_sha256:
        raise VisionEvaluationError("seed source is not bound to one reviewed layout")
    layout = layouts[0]
    if plan["package_id"] != layout.package_id:
        raise VisionEvaluationError("seed package does not match the reviewed layout")
    rows, evidence, visited = [], {}, set()
    crop_cache = Path(crop_cache).expanduser().resolve() if crop_cache else None
    if crop_cache is not None:
        if crop_cache == ROOT or ROOT in crop_cache.parents:
            raise VisionEvaluationError("seed crop cache must stay outside the repository")
        crop_cache.mkdir(parents=True, exist_ok=True)

    def visit(frame):
        sample = min(plan["samples"], key=lambda row: abs(row["timestamp_ms"] - frame.timestamp_ms))
        if abs(sample["timestamp_ms"] - frame.timestamp_ms) > 1_000:
            raise VisionEvaluationError("decoded seed frame is outside one second of its plan")
        if sample["timestamp_ms"] in visited:
            raise VisionEvaluationError("multiple decoded frames matched one seed sample")
        visited.add(sample["timestamp_ms"])
        regions = [
            pair
            for name in sample["regions"]
            for pair in (((name, slot) for slot in range(10)) if name == "side_rail" else ((name, None),))
        ]
        for name, slot in regions:
            crop = crop_region(frame, layout, name, slot)
            content = _crop_png(crop)
            digest = hashlib.sha256(content).hexdigest()
            if crop_cache is not None:
                destination = crop_cache / f"{digest}.png"
                if destination.is_file() and destination.read_bytes() != content:
                    raise VisionEvaluationError("content-addressed crop cache collision")
                if not destination.is_file():
                    temporary = destination.with_suffix(".tmp")
                    temporary.write_bytes(content)
                    temporary.replace(destination)
            rows.append(AnnotationRow(
                source_sha256, plan["broadcast_id"], plan["series_id"], plan["package_id"],
                plan["split"], layout.layout_id, layout.layout_version, name, digest,
                sample["coverage"], "unreviewed", "decoder-seed@1.0", slot=slot,
                timestamp_ms=frame.timestamp_ms, raw_label=f"candidate:{sample['reason']}",
                round_id=sample.get("round_id"),
            ))
            evidence[digest] = {
                "timestamp_ms": frame.timestamp_ms, "frame_index": frame.frame_index,
                "region": crop.region, "source_xywh": list(crop.source_xywh),
                "pixel_format": frame.pixel_format, "reason": sample["reason"],
                "size_bytes": len(content),
            }

    stats, fps = visit_selective(
        source, DecodePlan.requested([row["timestamp_ms"] for row in plan["samples"]]), visit,
        source_id=source_sha256, capture_factory=capture_factory, backend=backend,
    )
    planned = {row["timestamp_ms"] for row in plan["samples"]}
    if visited != planned:
        raise VisionEvaluationError("decoder did not visit every planned seed sample")
    write_annotations(output, rows)
    seeded = {row["reason"] for row in plan["samples"] if row["coverage"] != "visible"}
    hard_negatives = {
        name: ({"status": "seeded"} if name in seeded else {
            "status": "gated", "reason": "not observed; another reviewed broadcast is required"
        }) for name in plan.get("hard_negative_requirements", [])
    }
    return {
        "schema_version": "1.0", "status": "generated", "ground_truth": False,
        "source_sha256": source_sha256, "layout_id": layout.layout_id,
        "candidate_count": len(rows), "manifest_sha256": file_sha256(output),
        "decoder": {**asdict(stats), "fps": fps}, "hard_negatives": hard_negatives,
        "evidence": evidence,
    }


def _seed_plan(path):
    value = _read_object(Path(path))
    required = {"schema_version", "broadcast_id", "series_id", "package_id", "split", "layout_id", "samples"}
    if (
        value.get("schema_version") != "1.0"
        or required - value.keys()
        or any(
            not isinstance(value.get(name), str) or not value[name].strip()
            for name in ("broadcast_id", "series_id", "package_id", "layout_id")
        )
        or not isinstance(value["samples"], list)
        or not value["samples"]
    ):
        raise VisionEvaluationError("invalid seed plan")
    try:
        DatasetSplit(value["split"])
        timestamps = [row["timestamp_ms"] for row in value["samples"]]
        if len(timestamps) != len(set(timestamps)) or any(
            isinstance(timestamp, bool)
            or not isinstance(timestamp, int)
            or timestamp < 0
            for timestamp in timestamps
        ):
            raise ValueError
        for row in value["samples"]:
            CoverageState(row["coverage"])
            if (
                not isinstance(row["reason"], str)
                or not row["reason"].strip()
                or not isinstance(row["regions"], list)
                or not row["regions"]
                or any(
                    not isinstance(region, str) or not region.strip()
                    for region in row["regions"]
                )
                or (
                    row.get("round_id") is not None
                    and (
                        not isinstance(row["round_id"], str)
                        or not row["round_id"].strip()
                    )
                )
            ):
                raise ValueError
        hard_negatives = value.get("hard_negative_requirements", [])
        if not isinstance(hard_negatives, list) or any(
            not isinstance(name, str) or not name.strip() for name in hard_negatives
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError) as error:
        raise VisionEvaluationError("invalid seed samples") from error
    return value


def _crop_png(crop):
    try:
        import cv2

        if crop.pixel_format == "rgb24":
            pixels = cv2.cvtColor(crop.pixels, cv2.COLOR_RGB2BGR)
        elif crop.pixel_format == "bgr24":
            pixels = crop.pixels
        else:
            raise ValueError(f"unsupported crop pixel format: {crop.pixel_format}")
        ok, encoded = cv2.imencode(".png", pixels)
    except (ImportError, TypeError, ValueError) as error:
        raise VisionEvaluationError("seed crop cannot be encoded as PNG") from error
    if not ok:
        raise VisionEvaluationError("seed crop cannot be encoded as PNG")
    return encoded.tobytes()


if __name__ == "__main__":
    raise SystemExit(main())
