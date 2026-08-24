#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wayfinder.accel import (
    write_coreml_artifact_manifest,
    write_coreml_classifier_artifact_manifest,
)
from wayfinder.artifacts import file_sha256
from wayfinder.extraction.models import ModelManifest
from wayfinder.vision_release import validate_ability_runtime_contract


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export a TorchScript detector or fixed-ROI classifier to Core ML"
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument(
        "--compute-precision", choices=("float16", "float32"), default="float16"
    )
    args = parser.parse_args()

    if args.output.suffix != ".mlpackage":
        parser.error("output must end in .mlpackage")
    if args.output.exists():
        parser.error(f"refusing to overwrite existing artifact: {args.output}")
    classifier_card = _classifier_card(args.checkpoint, args.metadata)
    manifest = (
        None
        if classifier_card is not None
        else ModelManifest.from_checkpoint(args.checkpoint, args.metadata)
    )
    try:
        import coremltools as ct
        import torch
    except ImportError as exc:
        parser.error(f"Core ML export requires torch and coremltools: {exc}")

    try:
        model = torch.jit.load(str(args.checkpoint), map_location="cpu").eval()
    except Exception as exc:
        parser.error(
            "checkpoint must be a reviewed TorchScript model whose outputs are "
            f"(boxes, scores, class_ids): {exc}"
        )
    runtime = (
        validate_ability_runtime_contract(classifier_card["runtime_contract"])
        if classifier_card is not None
        else None
    )
    sample = torch.zeros(
        runtime["input"]["shape"] if runtime else manifest.input.shape,
        dtype=torch.float32,
    )
    with torch.no_grad():
        output = model(sample)
    if runtime is not None:
        if tuple(getattr(output, "shape", ())) != (1, len(runtime["classes"])):
            parser.error("fixed-ROI TorchScript output must be [1, class_count] logits")
    elif not isinstance(output, (tuple, list)) or len(output) != 3:
        parser.error("TorchScript output must be (boxes, scores, class_ids)")
    if runtime is None:
        boxes, scores, class_ids = output
    if runtime is None and (boxes.shape[-1] != 4 or scores.numel() != class_ids.numel()):
        parser.error("TorchScript outputs do not satisfy the reviewed output contract")

    precision = (
        ct.precision.FLOAT16 if args.compute_precision == "float16" else ct.precision.FLOAT32
    )
    converted = ct.convert(
        model,
        convert_to="mlprogram",
        inputs=(
            [
                ct.TensorType(
                    name=runtime["input"]["name"],
                    shape=runtime["input"]["shape"],
                )
            ]
            if runtime
            else [
                ct.ImageType(
                    name=manifest.input.name,
                    shape=manifest.input.shape,
                    color_layout=ct.colorlayout.RGB,
                    scale=1 / 255.0,
                )
            ]
        ),
        outputs=(
            [ct.TensorType(name=runtime["output"]["name"])]
            if runtime
            else [
                ct.TensorType(name=manifest.output.boxes_name),
                ct.TensorType(name=manifest.output.scores_name),
                ct.TensorType(name=manifest.output.class_ids_name),
            ]
        ),
        compute_precision=precision,
    )
    if converted.get_spec().WhichOneof("Type") != "mlProgram":
        parser.error("coremltools did not produce an ML Program")
    converted.save(str(args.output))
    metadata = (
        write_coreml_classifier_artifact_manifest(
            args.output,
            checkpoint_sha256=classifier_card["checkpoint_sha256"],
            model_id=classifier_card["model_id"],
            model_version=classifier_card["model_version"],
            runtime_contract=runtime,
            provenance=f"{args.checkpoint}: reviewed fixed-ROI candidate lineage",
            review_status=classifier_card.get("review_status", "unreviewed"),
            compute_precision=args.compute_precision,
        )
        if classifier_card is not None
        else write_coreml_artifact_manifest(
            args.output,
            manifest,
            provenance=f"{args.checkpoint}: {manifest.provenance}",
            compute_precision=args.compute_precision,
        )
    )
    print(f"wrote {args.output}")
    print(f"wrote {metadata}")
    return 0


def _classifier_card(checkpoint: Path, metadata: Path | None):
    if metadata is None or not metadata.is_file():
        return None
    try:
        value = json.loads(metadata.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("classifier model card is unreadable") from error
    if not isinstance(value, dict) or "runtime_contract" not in value:
        return None
    validate_ability_runtime_contract(value["runtime_contract"])
    if (
        value.get("schema_version") != "candidate-1.0"
        or value.get("review_status") != "unreviewed"
        or value.get("checkpoint_sha256") != file_sha256(checkpoint)
        or not isinstance(value.get("model_id"), str)
        or not isinstance(value.get("model_version"), str)
    ):
        raise ValueError("fixed-ROI candidate card does not match the checkpoint")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
