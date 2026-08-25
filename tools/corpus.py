#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wayfinder.artifacts import file_sha256, is_sha256


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data/vision/vod-corpus.json"
SOURCE_FIELDS = {
    "id", "kind", "relative_path", "source_url", "provider", "sha256",
    "size_bytes", "duration_ms", "video", "teams", "maps", "layout_id",
    "patch_window_id", "competition_phase_id", "review_status",
}


def validate_manifest(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != {
        "schema_version", "review_status", "requirements", "sources"
    }:
        raise ValueError("VOD corpus manifest fields are invalid")
    requirements, sources = value["requirements"], value["sources"]
    if (
        value["schema_version"] != "1.0"
        or value["review_status"] != "source_acquisition_only"
        or not isinstance(requirements, dict)
        or set(requirements) != {
            "required_kinds", "min_teams", "min_maps", "min_layouts",
            "min_resolutions", "min_patch_windows",
        }
        or not isinstance(sources, list)
        or not sources
    ):
        raise ValueError("VOD corpus manifest header is invalid")
    checked = [_validate_source(row) for row in sources]
    if len({row["id"] for row in checked}) != len(checked):
        raise ValueError("VOD corpus source ids must be unique")
    coverage = {
        "kinds": sorted({row["kind"] for row in checked}),
        "teams": sorted({team for row in checked for team in row["teams"]}),
        "maps": sorted({name for row in checked for name in row["maps"]}),
        "layouts": sorted({row["layout_id"] for row in checked}),
        "resolutions": sorted(
            {f"{row['video']['width']}x{row['video']['height']}" for row in checked}
        ),
        "patch_windows": sorted({row["patch_window_id"] for row in checked}),
    }
    minimums = {
        "teams": "min_teams", "maps": "min_maps", "layouts": "min_layouts",
        "resolutions": "min_resolutions", "patch_windows": "min_patch_windows",
    }
    missing = sorted(set(requirements["required_kinds"]) - set(coverage["kinds"]))
    if missing or any(
        len(coverage[name]) < _positive_int(requirements[field], field)
        for name, field in minimums.items()
    ):
        raise ValueError("VOD corpus does not meet its declared coverage requirements")
    return {"source_count": len(checked), "coverage": coverage, "sources": checked}


def verify_media(report: dict[str, object], media_root: Path) -> list[dict[str, object]]:
    root = media_root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError("VOD corpus media root is unavailable")
    results = []
    for row in report["sources"]:
        path = (root / row["relative_path"]).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError("VOD corpus media path escapes its root") from error
        if not path.is_file() or path.stat().st_size != row["size_bytes"]:
            raise ValueError(f"VOD corpus media is missing or truncated: {row['id']}")
        if file_sha256(path) != row["sha256"]:
            raise ValueError(f"VOD corpus media hash does not match: {row['id']}")
        probe = _probe(path)
        expected = row["video"]
        if (
            probe["width"] != expected["width"]
            or probe["height"] != expected["height"]
            or probe["fps"] != expected["fps"]
            or probe["codec"] != expected["codec"]
            or abs(probe["duration_ms"] - row["duration_ms"]) > 1_000
        ):
            raise ValueError(f"VOD corpus media metadata does not match: {row['id']}")
        results.append({"id": row["id"], "status": "verified", **probe})
    return results


def _validate_source(row: object) -> dict[str, object]:
    if not isinstance(row, dict) or set(row) != SOURCE_FIELDS:
        raise ValueError("VOD corpus source fields are invalid")
    path = Path(str(row["relative_path"]))
    video = row["video"]
    if (
        row["kind"] not in {"complete_map", "full_broadcast"}
        or path.is_absolute()
        or ".." in path.parts
        or urlparse(str(row["source_url"])).scheme != "https"
        or not is_sha256(row["sha256"])
        or _positive_int(row["size_bytes"], "size_bytes") < 1
        or _positive_int(row["duration_ms"], "duration_ms") < 1
        or row["review_status"] != "acquired_unreviewed"
        or not isinstance(video, dict)
        or set(video) != {"width", "height", "fps", "codec"}
        or _positive_int(video["width"], "width") < 1
        or _positive_int(video["height"], "height") < 1
        or not all(isinstance(value, str) and value.strip() for value in (
            row["id"], row["provider"], row["layout_id"], row["patch_window_id"],
            row["competition_phase_id"], video["fps"], video["codec"],
        ))
        or not _strings(row["teams"], minimum=2)
        or not _strings(row["maps"], minimum=1)
    ):
        raise ValueError("VOD corpus source is invalid")
    return row


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"VOD corpus {name} must be a positive integer")
    return value


def _strings(value: object, *, minimum: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) >= minimum
        and len(value) == len(set(value))
        and all(isinstance(item, str) and item.strip() for item in value)
    )


def _probe(path: Path) -> dict[str, object]:
    completed = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,avg_frame_rate,codec_name:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=False,
    )
    if completed.returncode:
        raise ValueError(f"ffprobe failed for {path.name}")
    value = json.loads(completed.stdout)
    stream = value["streams"][0]
    return {
        "width": int(stream["width"]), "height": int(stream["height"]),
        "fps": str(stream["avg_frame_rate"]), "codec": str(stream["codec_name"]),
        "duration_ms": round(float(value["format"]["duration"]) * 1_000),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the external Wayfinder VOD corpus")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--media-root", type=Path)
    args = parser.parse_args()
    try:
        report = validate_manifest(json.loads(args.manifest.read_text(encoding="utf-8")))
        root = args.media_root or (Path(os.environ["WAYFINDER_VOD_CORPUS"]) if os.environ.get("WAYFINDER_VOD_CORPUS") else None)
        media = verify_media(report, root) if root else []
        print(json.dumps({"status": "passed", **report, "media": media or "not_checked"}, indent=2))
        return 0
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as error:
        print(json.dumps({"status": "failed", "reason": str(error)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
