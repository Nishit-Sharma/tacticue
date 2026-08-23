from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple


EXPECTED_ASSETS = frozenset(
    {
        "geometry",
        "callouts",
        "orientation",
        "minimap_transform",
        "masks",
        "templates",
        "validation_fixtures",
    }
)
ASSET_STATES = frozenset({"ready", "partial", "missing", "unknown", "not_applicable"})


class MapRegistryError(ValueError):
    pass


class UnknownMapRevision(MapRegistryError):
    pass


class MapAssetsUnavailable(MapRegistryError):
    pass


@dataclass(frozen=True)
class MapAsset:
    state: str
    relative_path: Optional[str]
    path: Optional[Path]
    sha256: Optional[str]
    note: Optional[str]


@dataclass(frozen=True)
class MapRevision:
    map_id: str
    riot_map_id: str
    display_name: str
    revision_id: str
    valid_from: date
    valid_to: Optional[date]
    patch_windows: Tuple[str, ...]
    layout_revision: Optional[str]
    assets: Mapping[str, MapAsset]
    provenance: Mapping[str, Any]

    @property
    def asset_state(self) -> str:
        states = {asset.state for asset in self.assets.values()}
        if states == {"ready"}:
            return "ready"
        if "partial" in states or "ready" in states:
            return "partial"
        if states == {"missing"}:
            return "missing"
        return "unknown"

    def require_geometry(self) -> Path:
        geometry = self.assets["geometry"]
        transform = self.assets["minimap_transform"]
        if (
            self.layout_revision is None
            or geometry.state != "ready"
            or transform.state != "ready"
            or geometry.path is None
        ):
            raise MapAssetsUnavailable(
                f"{self.map_id}/{self.revision_id} is not validated for geometry-dependent analysis"
            )
        return geometry.path


class OfficialMapRegistry:
    def __init__(self, registry_path: Path | str):
        self.path = Path(registry_path).resolve()
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != "1.0":
            raise MapRegistryError("unsupported map registry schema")
        self._revisions: Dict[str, Tuple[MapRevision, ...]] = {}
        for map_payload in payload.get("maps", []):
            map_id = str(map_payload["id"]).lower()
            if map_id in self._revisions:
                raise MapRegistryError(f"duplicate Official Map: {map_id}")
            revisions = tuple(
                self._load_revision(map_payload, item) for item in map_payload["revisions"]
            )
            if not revisions:
                raise MapRegistryError(f"Official Map has no revision state: {map_id}")
            self._revisions[map_id] = revisions

    @property
    def map_ids(self) -> frozenset[str]:
        return frozenset(self._revisions)

    def resolve(
        self,
        map_id: str,
        *,
        source_date: date,
        patch_window_id: Optional[str] = None,
        revision_id: Optional[str] = None,
    ) -> MapRevision:
        candidates = self._revisions.get(map_id.lower(), ())
        candidates = tuple(
            revision
            for revision in candidates
            if revision.valid_from <= source_date
            and (revision.valid_to is None or source_date < revision.valid_to)
            and (patch_window_id is None or patch_window_id in revision.patch_windows)
            and (revision_id is None or revision.revision_id == revision_id)
        )
        if len(candidates) != 1:
            raise UnknownMapRevision(
                f"cannot resolve exactly one revision for {map_id!r} at {source_date.isoformat()}"
            )
        return candidates[0]

    def _load_revision(
        self, map_payload: Mapping[str, Any], payload: Mapping[str, Any]
    ) -> MapRevision:
        assets_payload = payload.get("assets", {})
        if set(assets_payload) != EXPECTED_ASSETS:
            missing = sorted(EXPECTED_ASSETS - set(assets_payload))
            extra = sorted(set(assets_payload) - EXPECTED_ASSETS)
            raise MapRegistryError(f"invalid asset states; missing={missing}, extra={extra}")
        assets = {}
        for name, item in assets_payload.items():
            state = item.get("state")
            if state not in ASSET_STATES:
                raise MapRegistryError(f"invalid {name} asset state: {state}")
            relative_path = item.get("path")
            checksum = item.get("sha256")
            asset_path = None
            if relative_path is not None:
                asset_path = (self.path.parent / relative_path).resolve()
                if not asset_path.is_relative_to(self.path.parent):
                    raise MapRegistryError(f"asset escapes map registry root: {relative_path}")
                if not asset_path.is_file():
                    raise MapRegistryError(f"missing declared map asset: {relative_path}")
                actual = hashlib.sha256(asset_path.read_bytes()).hexdigest()
                if checksum != actual:
                    raise MapRegistryError(f"checksum mismatch for map asset: {relative_path}")
            elif checksum is not None:
                raise MapRegistryError(f"{name} has a checksum without a path")
            if state in {"ready", "partial"} and asset_path is None:
                raise MapRegistryError(f"{name} is {state} without a versioned asset")
            assets[name] = MapAsset(state, relative_path, asset_path, checksum, item.get("note"))

        revision = MapRevision(
            map_id=str(map_payload["id"]).lower(),
            riot_map_id=str(map_payload["riot_map_id"]),
            display_name=str(map_payload["display_name"]),
            revision_id=str(payload["id"]),
            valid_from=date.fromisoformat(payload["valid_from"]),
            valid_to=date.fromisoformat(payload["valid_to"]) if payload.get("valid_to") else None,
            patch_windows=tuple(payload["patch_windows"]),
            layout_revision=payload.get("layout_revision"),
            assets=assets,
            provenance=payload["provenance"],
        )
        if revision.valid_to is not None and revision.valid_to <= revision.valid_from:
            raise MapRegistryError(f"invalid revision interval: {revision.map_id}/{revision.revision_id}")
        return revision
