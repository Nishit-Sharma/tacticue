from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from wayfinder.accel.nvidia import NvidiaError, export_reviewed_onnx


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a reviewed Wayfinder TorchScript checkpoint")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    try:
        artifact = export_reviewed_onnx(
            args.checkpoint, args.output, metadata=args.metadata, opset=args.opset
        )
    except NvidiaError as exc:
        parser.error(str(exc))
    print(json.dumps(artifact.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
