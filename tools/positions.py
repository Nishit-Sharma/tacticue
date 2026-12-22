#!/usr/bin/env python3
"""Fetch the pictures, make the training minimaps and train the network behind wayfinder/positions.py.

    tools/positions.py fetch CACHE            Riot's pictures into CACHE, each checked against its pinned hash
    tools/positions.py pin CACHE VERSION      the same from another catalog version, and rewrite the pins
    tools/positions.py train CACHE OUT        train on made-up minimaps only, print the hash to pin
    tools/positions.py read CACHE NETWORK PICTURE... --players FILE   read pictures and draw the answer

Riot's pictures and the trained network stay in CACHE, outside the repository. The network is not
reproducible to the byte, so a new one needs a new pin and a new test.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wayfinder.positions import MANIFEST

CATALOG = "https://valorant.dyn.riotcdn.net/x/content-catalog/PublicContentCatalog-release-{}.zip"


def _curl(*arguments: str) -> bytes:
    done = subprocess.run(["curl", "--silent", "--show-error", "--fail", "--retry", "3", *arguments], capture_output=True)
    if done.returncode:
        raise RuntimeError(f"curl: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


class _Remote(io.RawIOBase):
    """A file on a web server, read in pieces. The catalog is 1.2 GB and we need about 60 MB of it."""

    def __init__(self, url: str) -> None:
        self.url, self.at = url, 0
        head = _curl("--head", url).decode(errors="replace").lower()
        self.size = int(re.findall(r"^content-length:\s*(\d+)", head, re.M)[-1])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer) -> int:
        end = min(self.at + len(buffer), self.size)
        if end <= self.at:
            return 0
        data = read_range(self.url, self.at, end)
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


def read_range(url: str, start: int, end: int) -> bytes:
    data = _curl("--range", f"{start}-{end - 1}", url)
    if len(data) != end - start:
        raise RuntimeError(f"asked for {end - start} bytes, got {len(data)}")
    return data


def _member(url: str, info: zipfile.ZipInfo) -> bytes:
    head = read_range(url, info.header_offset, info.header_offset + 30)
    start = info.header_offset + 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
    data = read_range(url, start, start + info.compress_size)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    if zlib.crc32(data) != info.CRC:
        raise RuntimeError(f"{info.filename}: damaged download")
    return data


def _agent_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def wanted(catalog: dict, names: set[str]) -> dict:
    """The catalog's playable agents, plant maps and ability icons as (id, name, file) rows, no hashes yet."""
    agents = []
    for row in catalog["characters"]:
        files = {"portrait": f"Characters/{row['id']}_small.png", "figure": f"Characters/{row['id']}_full.png"}
        if all(file in names for file in files.values()):
            agents.append({"id": _agent_id(row["name"]["defaultText"]), "files": files})
    maps = [
        {"id": _agent_id(row["name"]["defaultText"]), "files": {"plan": f"Maps/{row['id']}.png"},
         "world": [float(row[key]) for key in ("xMultiplier", "xScalarToAdd", "yMultiplier", "yScalarToAdd")]}
        for row in catalog["maps"] if float(row.get("xMultiplier") or 0) and f"Maps/{row['id']}.png" in names
    ]
    icons = [{"id": Path(name).stem.lower(), "files": {"icon": name}} for name in names
             if name.startswith("Abilities/") and name.endswith(".png")]
    return {"agents": sorted(agents, key=lambda row: row["id"]), "maps": sorted(maps, key=lambda row: row["id"]),
            "abilities": sorted(icons, key=lambda row: row["id"])}


def fetch(cache: Path, version: str, rows: dict | None) -> dict:
    """Download what is missing. With pinned rows every hash must match; without, the hashes are filled in."""
    url = CATALOG.format(version)
    pinned = rows is not None
    index = {}

    def names() -> dict:
        if not index:
            with zipfile.ZipFile(io.BufferedReader(_Remote(url), 1 << 20)) as archive:
                index.update({info.filename: info for info in archive.infolist()})
        return index

    if not pinned:
        rows = wanted(json.loads(_member(url, names()["PublicContentCatalog.json"]).decode("utf-8-sig")), set(names()))
    jobs = []
    for row in (*rows["agents"], *rows["maps"], *rows["abilities"]):
        for kind, file in row["files"].items():
            want = row.get("sha256", {}).get(kind)
            path = cache / version / file
            if path.is_file() and (not want or hashlib.sha256(path.read_bytes()).hexdigest() == want):
                row.setdefault("sha256", {})[kind] = hashlib.sha256(path.read_bytes()).hexdigest()
                continue
            jobs.append((row, kind, path, names()[file], want))

    def get(job) -> None:
        row, kind, path, info, want = job
        data = _member(url, info)
        got = hashlib.sha256(data).hexdigest()
        if want and got != want:
            raise RuntimeError(f"{info.filename}: hash {got} is not the pinned {want}")
        row.setdefault("sha256", {})[kind] = got
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(data)
        part.replace(path)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(get, jobs))
    print(f"{len(jobs)} pictures fetched, catalog {version}, in {cache / version}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("fetch")
    one.add_argument("cache", type=Path)
    one = commands.add_parser("pin")
    one.add_argument("cache", type=Path)
    one.add_argument("version")
    options = parser.parse_args()
    if options.command == "fetch":
        pins = json.loads(MANIFEST.read_text())
        fetch(options.cache, pins["catalog_version"], {key: pins[key] for key in ("agents", "maps", "abilities")})
    elif options.command == "pin":
        pins = json.loads(MANIFEST.read_text()) if MANIFEST.is_file() else {"schema_version": "1.0"}
        cuts = {row["id"]: row["cut"] for row in pins.get("agents", []) if "cut" in row}
        pins.update(catalog_version=options.version, **fetch(options.cache, options.version, None))
        for row in pins["agents"]:
            if row["id"] in cuts:
                row["cut"] = cuts[row["id"]]
        MANIFEST.write_text(json.dumps(pins, indent=1) + "\n")


if __name__ == "__main__":
    main()
