#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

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
            "capability_flags": report.capability_flags,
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
    if capability == "full_core_vision":
        passed = report.status == "passed"
    else:
        passed = capability in report.capabilities and report.capabilities[capability]["status"] == "passed"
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
            in {"identity", "kill", "objective_terminal", "full_core_vision"}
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
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


if __name__ == "__main__":
    raise SystemExit(main())
