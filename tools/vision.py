#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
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

from wayfinder.artifacts import file_sha256
from wayfinder.evaluation import (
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
    load_annotations,
    load_layout_registry,
    validate_split_groups,
    write_annotations,
)
from wayfinder.extraction.decode import visit_selective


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
    seed.add_argument("--backend", choices=("auto", "opencv", "videotoolbox"), default="opencv")

    evaluate = commands.add_parser("evaluate", help="score predictions against reviewed facts")
    evaluate.add_argument("truth", type=Path)
    evaluate.add_argument("prediction", type=Path)
    evaluate.add_argument("--sampling-interval-ms", type=int, default=1_000)
    evaluate.add_argument("--baseline", type=Path)
    evaluate.add_argument("--parity", type=Path)
    evaluate.add_argument("--review-summary", type=Path)
    evaluate.add_argument("--output", type=Path)

    train = commands.add_parser("train", help="gate a small fixed-ROI fallback")
    train.add_argument("annotations", type=Path)
    train.add_argument("baseline_report", type=Path)
    train.add_argument("--capability", required=True)

    promote = commands.add_parser("promote", help="write a promotion record after all gates pass")
    promote.add_argument("checkpoint", type=Path)
    promote.add_argument("corpus", type=Path)
    promote.add_argument("model_card", type=Path)
    promote.add_argument("gate_report", type=Path)
    promote.add_argument("parity", type=Path)
    promote.add_argument("output", type=Path)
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

    args = parser.parse_args()
    try:
        if args.command == "seed":
            report = seed_vision_candidates(
                source=args.source,
                seed_plan=args.plan,
                output=args.output,
                backend=args.backend,
            )
            _emit(report, args.report)
            return 0
        if args.command == "evaluate":
            parity = _read_object(args.parity) if args.parity else None
            report = evaluate_vision(
                load_annotations(args.truth),
                load_annotations(args.prediction),
                sampling_interval_ms=args.sampling_interval_ms,
                baseline=_read_object(args.baseline) if args.baseline else None,
                parity=parity,
                review_summary=(
                    _read_object(args.review_summary) if args.review_summary else None
                ),
            )
            _emit(report.to_dict(), args.output)
            return 0 if report.status == "passed" else 1
        if args.command == "train":
            rows = load_annotations(args.annotations)
            report = _load_report(args.baseline_report)
            decision = training_eligibility(rows, report, capability=args.capability)
            missing = [
                name
                for name in ("torch", "torchvision")
                if importlib.util.find_spec(name) is None
            ]
            if missing:
                decision["eligible"] = False
                decision["reasons"].append(
                    f"training runtime unavailable: {', '.join(missing)}"
                )
            if decision["eligible"]:
                decision["eligible"] = False
                decision["reasons"].append(
                    "reviewed crop bytes are not present; annotations contain hashes only"
                )
            _emit(decision)
            return 1

        if args.command == "assets":
            receipt = acquire_assets(_read_object(args.manifest), args.cache)
            _emit(receipt, args.output)
            return 0

        if args.command == "real-vod":
            report = run_real_vod(
                args.source,
                target_team=args.target_team,
                meta_window_id=args.meta_window_id,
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
            and _text_list(supported_agents)
            and _text_list(supported_abilities)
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
        if card.get("split_lineage") != _split_lineage(corpus):
            decision["eligible"] = False
            decision["reasons"].append(
                "model-card split lineage does not match the corpus"
            )
        if file_sha256(args.corpus) != card.get("corpus_sha256"):
            decision["eligible"] = False
            decision["reasons"].append("corpus hash does not match the model card")
        if not args.checkpoint.is_file():
            decision["eligible"] = False
            decision["reasons"].append("checkpoint is unavailable")
        elif file_sha256(args.checkpoint) != card.get("checkpoint_sha256"):
            decision["eligible"] = False
            decision["reasons"].append("checkpoint hash does not match the model card")
        if file_sha256(args.gate_report) != card.get("gate_report_sha256"):
            decision["eligible"] = False
            decision["reasons"].append("gate report hash does not match the model card")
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
            "gate_report_sha256": card["gate_report_sha256"],
            "model_card_sha256": file_sha256(args.model_card),
            "rollback_model_id": card["rollback_model_id"],
            "capability_flags": {
                **report.capability_flags,
                "full_core_vision": False,
            },
            "parity": parity,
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
            not _sha256(digest)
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
    source: Path, *, target_team: str, meta_window_id: str | None = None
) -> dict[str, object]:
    """Run the existing ingest-to-dossier path in an isolated local store."""

    from sqlalchemy import select

    from backend.workflow import LocalWorkflowService
    from wayfinder.artifacts import ArtifactStore, file_sha256
    from wayfinder.domain import (
        Detection,
        GroundTruthCorrection,
        Observation,
        RawSample,
        Round,
        StageRun,
        StateInterval,
    )
    from wayfinder.review import ReviewService
    from wayfinder.store import WayfinderStore

    source = Path(source).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"real VOD source is unavailable: {source}")
    with tempfile.TemporaryDirectory(prefix="wayfinder-real-vod-") as directory:
        root = Path(directory)
        store = WayfinderStore(root / "wayfinder.sqlite3")
        service = LocalWorkflowService(store, ArtifactStore(root / "artifacts"))
        try:
            windows = service.meta_windows()
            if not windows:
                raise ValueError("no exact recorded Meta Window is available")
            if meta_window_id is None:
                if len(windows) != 1:
                    raise ValueError("select one exact recorded Meta Window")
                meta_window_id = str(windows[0]["id"])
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
            persisted_coverage = tuple(
                row.payload_json
                for row in samples
                if row.payload_json.get("type") == "vision_coverage"
            )
            vision_stage = next(
                (
                    row
                    for row in reversed(stages)
                    if row.stage_key == "vision_detections"
                    and row.status == "completed"
                    and not row.stale
                ),
                None,
            )
            stage_coverage = (
                vision_stage.input_json.get("coverage", ()) if vision_stage else ()
            )
            coverage = tuple(
                dict(row) for row in stage_coverage if isinstance(row, Mapping)
            ) or persisted_coverage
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
            vision_correction_ids = {row.id for row in vision_corrections}
            recomputation_stage_count = sum(
                row.map_game_id in game_ids
                and row.input_json.get("correction_id") in vision_correction_ids
                and row.status == "completed"
                and not row.stale
                for row in stages
            )
            report = real_vod_report(
                source_sha256=file_sha256(source),
                batch_status=str(batch["status"]),
                stage_statuses=stage_statuses,
                coverage=coverage,
                fact_count=detection_count,
                observation_count=observation_count,
                reviewable_item_count=reviewable_count,
                reviewed_item_count=reviewed_count,
                coverage_item_count=coverage_item_count,
                vision_correction_count=len(vision_corrections),
                recomputation_stage_count=recomputation_stage_count,
                dossier=dossier,
            )
            report["source"] = str(source)
            report["target_team"] = target_team
            report["meta_window_id"] = meta_window_id
            report["map_game_count"] = len(game_ids)
            return report
        finally:
            store.close()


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
    extracted = layout_bound_intervals > 0 or fact_count > 0
    corrected = vision_correction_count > 0
    recomputed = corrected and recomputation_stage_count > 0
    steps = {
        "ingest": {
            "status": "passed" if batch_status == "completed" else "failed",
            "batch_status": batch_status,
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
            "decoded_frame_count": None,
            "decoded_frame_count_reason": (
                "compressed coverage does not retain the decoded frame count"
            ),
            "fact_count": fact_count,
            "observation_count": observation_count,
            "reason": None
            if extracted
            else "the vision stage returned unavailable before decoding a reviewed Round sample",
        },
        "review": {
            "status": "passed" if reviewed_item_count else "gated",
            "reviewable_item_count": reviewable_item_count,
            "reviewed_item_count": reviewed_item_count,
            "coverage_item_count": coverage_item_count,
            "reason": None
            if reviewed_item_count
            else "no reviewable gameplay fact has a recorded review decision",
        },
        "correction": {
            "status": "passed" if corrected else "gated",
            "vision_correction_count": vision_correction_count,
            "reason": None
            if corrected
            else "no reviewable gameplay fact exists without canonical reviewed Round ownership",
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
            "reason": "the VOD has no reviewed fact corpus or measured predictions",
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
    }


def _text_list(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, str) and item.strip() for item in value
    ) and len({item.casefold() for item in value}) == len(value)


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
    if (
        baseline.baseline.get("kind") != "template_ocr_transition"
        or baseline.baseline.get("status") != "measured"
        or baseline.baseline.get("learned_fallback") is not False
        or (
            capability in {"identity", "kill", "objective_terminal"}
            and baseline.baseline.get("components", {}).get("tesseract")
            != "measured"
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
    if not any(
        row.split in {DatasetSplit.VALIDATION, DatasetSplit.TEST}
        for row in capability_rows
    ):
        reasons.append("independent validation or test split is missing")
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


def promotion_eligibility(report, *, model_card, parity):
    reasons = []
    required = (
        "schema_version", "model_id", "model_version", "architecture", "capability",
        "checkpoint_sha256", "corpus_sha256", "gate_report_sha256", "cpu_oracle",
        "coreml_parity", "rollback_model_id",
    )
    for field in required:
        if not isinstance(model_card.get(field), str) or not model_card[field].strip():
            reasons.append(f"model card is missing {field}")
    for field in ("checkpoint_sha256", "corpus_sha256", "gate_report_sha256"):
        value = model_card.get(field, "")
        if isinstance(value, str) and not _sha256(value):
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
    if not _text_list(supported_agents) or not _text_list(supported_abilities):
        reasons.append("model card supported agent and ability lists must be unique text")
    elif (
        capability in {"identity", "ability_state", "ability_use", "kill"}
        and not supported_agents
    ):
        reasons.append("this lane must declare its supported agents")
    elif capability in {"ability_state", "ability_use"} and not supported_abilities:
        reasons.append("this lane must declare its supported abilities")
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
    if (
        report.baseline.get("kind") != "template_ocr_transition"
        or report.baseline.get("status") != "measured"
        or report.baseline.get("learned_fallback") is not False
        or (
            capability
            in {"identity", "kill", "objective_terminal"}
            and report.baseline.get("components", {}).get("tesseract")
            != "measured"
        )
    ):
        reasons.append("measured deterministic baseline evidence is required")
    if parity.get("cpu_fp32") != "passed" or parity.get("coreml_fp16") != "passed":
        reasons.append("CPU FP32 and Core ML FP16 parity evidence must pass")
    if dict(report.parity) != dict(parity):
        reasons.append("parity evidence does not match the hashed gate report")
    return {"eligible": not reasons, "reasons": reasons}


def seed_vision_candidates(
    *, source, seed_plan, output, registry=None, capture_factory=None, backend="opencv"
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
            digest = _crop_hash(crop)
            rows.append(AnnotationRow(
                source_sha256, plan["broadcast_id"], plan["series_id"], plan["package_id"],
                plan["split"], layout.layout_id, layout.layout_version, name, digest,
                sample["coverage"], "unreviewed", "decoder-seed@1.0", slot=slot,
                timestamp_ms=frame.timestamp_ms, raw_label=f"candidate:{sample['reason']}",
            ))
            evidence[digest] = {
                "timestamp_ms": frame.timestamp_ms, "frame_index": frame.frame_index,
                "region": crop.region, "source_xywh": list(crop.source_xywh),
                "pixel_format": frame.pixel_format, "reason": sample["reason"],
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


def _split_lineage(rows):
    return {
        split.value: {
            "broadcast_ids": sorted(
                {row.broadcast_id for row in rows if row.split == split}
            ),
            "series_ids": sorted({row.series_id for row in rows if row.split == split}),
            "package_ids": sorted(
                {row.package_id for row in rows if row.split == split}
            ),
        }
        for split in DatasetSplit
    }


def _crop_hash(crop):
    header = json.dumps([crop.region, crop.source_xywh, crop.pixels.shape, str(crop.pixels.dtype)]).encode()
    return hashlib.sha256(header + b"\0" + crop.pixels.tobytes(order="C")).hexdigest()


def _sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


if __name__ == "__main__":
    raise SystemExit(main())
