#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wayfinder.accel import write_coreml_artifact_manifest
from wayfinder.extraction.models import ModelManifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export a reviewed TorchScript detector to a Core ML ML Program"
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
    manifest = ModelManifest.from_checkpoint(args.checkpoint, args.metadata)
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
    sample = torch.zeros(manifest.input.shape, dtype=torch.float32)
    with torch.no_grad():
        output = model(sample)
    if not isinstance(output, (tuple, list)) or len(output) != 3:
        parser.error("TorchScript output must be (boxes, scores, class_ids)")
    boxes, scores, class_ids = output
    if boxes.shape[-1] != 4 or scores.numel() != class_ids.numel():
        parser.error("TorchScript outputs do not satisfy the reviewed output contract")

    precision = (
        ct.precision.FLOAT16 if args.compute_precision == "float16" else ct.precision.FLOAT32
    )
    converted = ct.convert(
        model,
        convert_to="mlprogram",
        inputs=[
            ct.ImageType(
                name=manifest.input.name,
                shape=manifest.input.shape,
                color_layout=ct.colorlayout.RGB,
                scale=1 / 255.0,
            )
        ],
        outputs=[
            ct.TensorType(name=manifest.output.boxes_name),
            ct.TensorType(name=manifest.output.scores_name),
            ct.TensorType(name=manifest.output.class_ids_name),
        ],
        compute_precision=precision,
    )
    if converted.get_spec().WhichOneof("Type") != "mlProgram":
        parser.error("coremltools did not produce an ML Program")
    converted.save(str(args.output))
    metadata = write_coreml_artifact_manifest(
        args.output,
        manifest,
        provenance=f"{args.checkpoint}: {manifest.provenance}",
        compute_precision=args.compute_precision,
    )
    print(f"wrote {args.output}")
    print(f"wrote {metadata}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
