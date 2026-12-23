#!/usr/bin/env python3
"""Fetch the pictures, make the training minimaps and train the network behind wayfinder/positions.py.

    tools/positions.py fetch CACHE            Riot's pictures and the named areas into CACHE, each checked against its pinned hash
    tools/positions.py pin CACHE VERSION      the same from another catalog version, and rewrite the pins
    tools/positions.py train CACHE OUT        train on made-up minimaps only, print the hash to pin
    tools/positions.py check CACHE NETWORK    score a network on made-up minimaps, new agents included (--new: not pinned yet)

Riot's pictures, the named areas and the trained network stay in CACHE, outside the repository. The names of
the areas and their points come from the community site valorant-api.com. The network is not
reproducible to the byte, so a new one needs a new pin and a new test.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import zipfile
import zlib
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wayfinder.positions import MANIFEST, PositionsUnavailable

CATALOG = "https://valorant.dyn.riotcdn.net/x/content-catalog/PublicContentCatalog-release-{}.zip"
CALLOUTS = "https://valorant-api.com/v1/maps?language={}"
MAX_SECONDS = 120  # for one download; the largest piece is under 2 MB


def _curl(*arguments: str, tries: int = 3, until: float | None = None) -> bytes:
    """until is the time.monotonic() at which everything has to be done. With it, 5 seconds without an answer are a failure.

    The tries are counted here because Apple's curl 8.14 with --retry says "fine" after a refused connection or a 404."""
    command = ["curl", "--silent", "--show-error", "--fail", "--connect-timeout", "10", "--max-time", str(MAX_SECONDS), *arguments]
    if until is not None:
        left = min(MAX_SECONDS, until - time.monotonic())
        if left <= 0:
            raise PositionsUnavailable(f"no time left to download {arguments[-1]}")
        command[1:1] = ["--speed-limit", "1", "--speed-time", "5"]
        command[command.index("--connect-timeout") + 1], command[command.index("--max-time") + 1] = "5", f"{left:.3f}"
    for left in reversed(range(tries)):
        done = subprocess.run(command, capture_output=True)
        if not done.returncode:
            return done.stdout
        if left:
            time.sleep(1)
    raise PositionsUnavailable(f"could not download {arguments[-1]}: {done.stderr.decode(errors='replace').strip()}")


class _Remote(io.RawIOBase):
    """A file on a web server, read in pieces. The catalog is 1.2 GB and we need about 60 MB of it."""

    def __init__(self, url: str, **limits) -> None:
        self.url, self.at, self.limits = url, 0, limits
        head = _curl("--head", url, **limits).decode(errors="replace").lower()
        sizes = re.findall(r"^content-length:\s*(\d+)", head, re.M)
        if not sizes:
            raise PositionsUnavailable(f"{url}: the server does not say how large the file is")
        self.size = int(sizes[-1])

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
        data = read_range(self.url, self.at, end, **self.limits)
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


def read_range(url: str, start: int, end: int, **limits) -> bytes:
    data = _curl("--range", f"{start}-{end - 1}", url, **limits)
    if len(data) != end - start:
        raise PositionsUnavailable(f"asked for {end - start} bytes, got {len(data)}")
    return data


def _member(url: str, info: zipfile.ZipInfo, **limits) -> bytes:
    head = read_range(url, info.header_offset, info.header_offset + 30, **limits)
    start = info.header_offset + 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
    data = read_range(url, start, start + info.compress_size, **limits)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    if zlib.crc32(data) != info.CRC:
        raise PositionsUnavailable(f"{info.filename}: damaged download")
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
        {"id": _agent_id(row["name"]["defaultText"]), "files": {"plan": f"Maps/{row['id']}.png"}}
        for row in catalog["maps"] if float(row.get("xMultiplier") or 0) and f"Maps/{row['id']}.png" in names
    ]
    icons = [{"id": Path(name).stem.lower(), "files": {"icon": name}} for name in names
             if name.startswith("Abilities/") and name.endswith(".png")]
    return {"agents": sorted(agents, key=lambda row: row["id"]), "maps": sorted(maps, key=lambda row: row["id"]),
            "abilities": sorted(icons, key=lambda row: row["id"])}


def fetch(cache: Path, version: str, rows: dict | None, **limits) -> dict:
    """Download what is missing. With pinned rows every hash must match; without, the hashes are filled in.

    limits are those of _curl, for a caller that cannot wait."""
    url = CATALOG.format(version)
    pinned = rows is not None
    index = {}

    def names() -> dict:
        if not index:
            try:
                with zipfile.ZipFile(io.BufferedReader(_Remote(url, **limits), 1 << 20)) as archive:
                    index.update({info.filename: info for info in archive.infolist()})
            except zipfile.BadZipFile as error:
                raise PositionsUnavailable(f"{url} is not the catalog: {error}") from error
        return index

    if not pinned:
        rows = wanted(json.loads(_member(url, names()["PublicContentCatalog.json"], **limits).decode("utf-8-sig")), set(names()))
    jobs = []
    for row in (*rows["agents"], *rows["maps"], *rows["abilities"]):
        for kind, file in row["files"].items():
            want = row.get("sha256", {}).get(kind)
            path = cache / version / file
            if path.is_file() and (not want or hashlib.sha256(path.read_bytes()).hexdigest() == want):
                row.setdefault("sha256", {})[kind] = hashlib.sha256(path.read_bytes()).hexdigest()
                continue
            if file not in names():
                raise PositionsUnavailable(f"{file} is not in catalog {version}")
            jobs.append((row, kind, path, names()[file], want))

    def get(job) -> None:
        row, kind, path, info, want = job
        data = _member(url, info, **limits)
        got = hashlib.sha256(data).hexdigest()
        if want and got != want:
            raise PositionsUnavailable(f"{info.filename}: hash {got} is not the pinned {want}")
        row.setdefault("sha256", {})[kind] = got
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.part")  # Two runs can fetch at once.
        part.write_bytes(data)
        part.replace(path)

    with ThreadPoolExecutor(6) as pool:
        try:
            list(pool.map(get, jobs))
        except BaseException:
            pool.shutdown(cancel_futures=True)  # the other downloads would each wait for their own time limit
            raise
    print(f"{len(jobs)} pictures fetched, catalog {version}, in {cache / version}")
    return rows


def fetch_callouts(cache: Path, version: str, maps: list[dict], pin: dict | None) -> dict:
    """The named areas of the pinned maps as map -> name -> [u, v, height, Chinese name], one file in the cache."""
    path = cache / version / "callouts.json"
    if pin and path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == pin["sha256"]:
        return pin
    answers = [_curl(CALLOUTS.format(language)) for language in ("en-US", "zh-CN")]
    try:
        found = _named_areas(*(json.loads(answer)["data"] for answer in answers), {row["id"] for row in maps})
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise PositionsUnavailable("valorant-api.com gave an answer this tool cannot read, so the named areas are missing") from error
    data = json.dumps(found, ensure_ascii=False, sort_keys=True, indent=0).encode()
    got = hashlib.sha256(data).hexdigest()
    if pin and got != pin["sha256"]:
        raise PositionsUnavailable(f"the named areas have changed: hash {got} is not the pinned {pin['sha256']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"the named areas of {len(found)} maps fetched from valorant-api.com")
    return {"source": "valorant-api.com", "file": path.name, "sha256": got}


def _named_areas(english: list, chinese: list, wanted: set[str]) -> dict[str, dict[str, list]]:
    found = {}
    translated = {row["uuid"]: row["callouts"] or [] for row in chinese}
    for row in english:
        name = _agent_id(row["displayName"])
        if name not in wanted or not row["callouts"]:
            continue
        there = {tuple(c["location"].values()): f"{c['superRegionName']} {c['regionName']}" for c in translated[row["uuid"]]}
        found[name] = {
            f"{c['superRegionName']} {c['regionName']}": [
                round(c["location"]["y"] * row["xMultiplier"] + row["xScalarToAdd"], 5),
                round(c["location"]["x"] * row["yMultiplier"] + row["yScalarToAdd"], 5),
                round(c["location"]["z"]),
                there.get(tuple(c["location"].values()), ""),
            ]
            for c in row["callouts"]
        }
    if missing := wanted - set(found):
        raise PositionsUnavailable(f"no named areas for {', '.join(sorted(missing))}")
    return found


class _Batches:
    """Batch n of made-up minimaps is the same on every run. Each has its own invented faces."""

    def __init__(self, cache: Path, withheld: tuple[str, ...], size: int, manifest: Path = MANIFEST) -> None:
        self.cache, self.withheld, self.size, self.manifest, self.kit = cache, withheld, size, manifest, None

    def __getitem__(self, number: int):
        import cv2
        import numpy as np

        from tools.positions_scenes import Kit, make_scene
        from wayfinder.positions import Pictures
        from wayfinder.positions_net import portrait_input

        if self.kit is None:
            cv2.setNumThreads(1)
            self.kit = Kit(Pictures(self.cache, self.manifest), self.withheld)
        rng = np.random.default_rng(number)
        bank = self.kit.bank(rng)
        views, players = [], []
        for picture in range(self.size):
            view, rows = make_scene(rng, self.kit, bank)
            views.append(view)
            players += [(picture, *row) for row in rows if row[4] > 0.12]
        faces = np.stack([portrait_input(face) for face in bank])
        return np.stack(views).transpose(0, 3, 1, 2), faces, np.array(players, np.float32).reshape(-1, 6)


_batches: _Batches | None = None


def _start_worker(batches: _Batches, parent: int) -> None:
    global _batches
    _batches = batches

    def leave_with_parent() -> None:
        # A killed trainer cannot tell its workers to stop, and they would wait for work for ever.
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(1)

    threading.Thread(target=leave_with_parent, daemon=True).start()


def _make_batch(number: int):
    return _batches[number]


def _made_ahead(batches: _Batches, count: int, workers: int):
    """Batches 0 to count - 1 in order, a few made ahead in other processes, which are gone at the end."""
    with ProcessPoolExecutor(
        workers, get_context("spawn"), initializer=_start_worker, initargs=(batches, os.getpid())
    ) as pool:
        waiting = deque()
        try:
            for number in range(count):
                waiting.append(pool.submit(_make_batch, number))
                if len(waiting) > 2 * workers:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()
        finally:
            for future in waiting:
                future.cancel()


def _targets(players, count: int, height: int, width: int):
    """Per 2 x 2 pixels: 0 nothing, 1 attacker, 2 defender, -1 not counted; and whose icon it is."""
    import numpy as np

    kind, owner = np.zeros((count, height, width), np.int64), np.full((count, height, width), -1)
    nearest = np.full((count, height, width), 4.5)
    for number, (picture, _, team, x, y, _) in enumerate(players):
        top, left = max(0, int(y / 2) - 2), max(0, int(x / 2) - 2)
        window = int(picture), slice(top, min(height, top + 5)), slice(left, min(width, left + 5))
        row, column = np.mgrid[window[1], window[2]]
        away = np.hypot(column * 2 + 1 - x, row * 2 + 1 - y)
        closer = away < nearest[window]
        nearest[window] = np.where(closer, away, nearest[window])
        kind[window] = np.where(closer, np.where(away < 2.6, 1 + int(team), -1), kind[window])
        owner[window] = np.where(closer, np.where(away < 2.6, number, -1), owner[window])
    return kind, owner


def _icon_features(feature, picture, row, column):
    """feature[picture, :, row, column], picture by picture and in that order (`picture` must be sorted).

    PyTorch 2.3 on Apple's GPU gives the short form a wrong gradient without a word: nothing is learned.
    """
    import torch

    flat = row * feature.shape[3] + column
    parts = [
        feature[number].flatten(1).index_select(1, torch.from_numpy(flat[picture == number]).to(feature.device)).T
        for number in range(feature.shape[0])
    ]
    return torch.cat(parts)


def train(
    cache: Path, out: Path, steps: int, withheld: tuple[str, ...], workers: int, device: str, manifest: Path = MANIFEST
) -> None:
    import numpy as np
    import torch
    from torch.nn import functional

    from wayfinder.positions_net import IconNet

    torch.manual_seed(0)
    size, best_rate = 4, 2e-3
    net = IconNet().to(device)
    tuner = torch.optim.AdamW(net.parameters(), best_rate, weight_decay=1e-4)
    batches = _made_ahead(_Batches(cache, withheld, size, manifest), steps, workers)
    started, recent = time.time(), []
    for step, (views, faces, players) in enumerate(batches, 1):
        for group in tuner.param_groups:
            group["lr"] = best_rate * min(1, step / 100) * max(0.02, 0.5 * (1 + np.cos(np.pi * step / steps)))
        side, feature = net.look(torch.from_numpy(views).to(device).float() / 255)
        known = net.know(torch.from_numpy(faces).to(device))
        kind, owner = _targets(players, size, *side.shape[2:])
        target = torch.from_numpy(kind).to(device)
        loss = functional.cross_entropy(side, target.clamp(min=0), reduction="none")
        empty = loss * (target == 0)
        where = (loss * (target > 0)).sum() / (target > 0).sum() + empty.flatten().topk(1200).values.mean() + empty.mean()
        picture, row, column = np.where(owner >= 0)
        face = torch.from_numpy(players[owner[picture, row, column], 1].astype(np.int64)).to(device)
        icons = _icon_features(feature, picture, row, column)
        likeness = icons @ known.T * net.sharpness.exp()
        who = functional.cross_entropy(likeness, face)
        tuner.zero_grad()
        (where + who).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        tuner.step()
        if step % 25 == 0 or step == steps:
            recent.append((where.item(), who.item(), (likeness.argmax(1) == face).float().mean().item()))
        if step % 250 == 0 or step == steps:
            means = np.mean(recent[-10:], 0)
            print(f"step {step} {time.time() - started:.0f} s, where {means[0]:.3f}, who {means[1]:.3f}, right {means[2]:.3f}", flush=True)
            torch.save({key: value.cpu() for key, value in net.state_dict().items()}, out)
    print("sha256", hashlib.sha256(out.read_bytes()).hexdigest())


def check(cache: Path, network: Path, scenes: int, new: bool = False, manifest: Path = MANIFEST) -> dict:
    """Score a network on made-up minimaps: agents it was trained on, agents kept back, and no player at all.

    Only the pinned network is opened, unless `new` says it is your own newly trained one.
    """
    import numpy as np

    from tools.positions_scenes import WITHHELD, Kit, make_scene
    from wayfinder.positions import SIDES, Ground, MapFit, Pictures, Player, match_icons, network_bytes
    from wayfinder.positions_net import Matcher

    pictures = Pictures(cache, manifest)
    weights = network.read_bytes() if new else network_bytes(network, pictures.pins)
    kit = Kit(pictures, ())
    matcher = Matcher(weights, kit.portraits)
    everywhere = np.zeros((64, 64, 4), np.uint8)
    everywhere[..., 3] = 255
    ground = Ground(everywhere, MapFit("any", 0, 470.0, 0.0, 0.0, 1.0))
    count: dict[str, int] = {}

    def add(key: str) -> None:
        count[key] = count.get(key, 0) + 1

    rng = np.random.default_rng(9_000_000)
    for _ in range(scenes):
        # Five agents a side, two or more of them never trained on
        sides = [[*rng.permutation(WITHHELD)[:2], *rng.permutation([a for a in kit.agents if a not in WITHHELD])[:3]] for _ in SIDES]
        names = [str(agent) for side in sides for agent in side]
        view, rows = make_scene(rng, kit, [kit.portraits[kit.agents.index(name)] for name in names], (10, 40))
        true = {}
        for face, team, x, y, share in rows:
            true[SIDES[team], names[face]] = (x, y, share)
        # A face can land on either side in a scene. All go on the list: two icons off it would make all unknown
        players = [Player(f"{side} {agent}", agent, side) for side, agent in true]
        for place in match_icons(*matcher(view), kit.agents, players, ground).places:
            x, y, share = true[place.player.side, place.player.agent]
            group = "kept back" if place.player.agent in WITHHELD else "trained"
            group += ", half or more visible" if share >= 0.5 else ", mostly covered"
            add(f"{group}: " + ("unknown" if place.x is None else "right" if np.hypot(place.x - x, place.y - y) <= 8 else "wrong"))
    for _ in range(scenes):
        view, _ = make_scene(rng, kit, kit.portraits, (0, 0))
        names = [str(agent) for agent in rng.permutation(kit.agents)[:10]]
        players = [Player(name, name, SIDES[index % 2]) for index, name in enumerate(names)]
        reading = match_icons(*matcher(view), kit.agents, players, ground)
        add("no player on it: pictures")
        for place in reading.places:
            if place.x is not None:
                add("no player on it: a player was placed")
        for _ in reading.strangers:
            add("no player on it: an unknown agent was reported")
    return dict(sorted(count.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("fetch")
    one.add_argument("cache", type=Path)
    one = commands.add_parser("pin")
    one.add_argument("cache", type=Path)
    one.add_argument("version")
    one = commands.add_parser("train")
    one.add_argument("cache", type=Path)
    one.add_argument("out", type=Path)
    one.add_argument("--steps", type=int, default=6000)
    one.add_argument("--workers", type=int, default=2)
    one.add_argument("--device", default="mps")
    one.add_argument("--manifest", type=Path, default=MANIFEST)
    one.add_argument("--train-on-all", action="store_true", help="keep no agent back for the new-agent test")
    one = commands.add_parser("check")
    one.add_argument("cache", type=Path)
    one.add_argument("network", type=Path)
    one.add_argument("--scenes", type=int, default=150)
    one.add_argument("--new", action="store_true", help="a network you just trained yourself: do not compare its hash")
    options = parser.parse_args()
    try:
        run(options)
    except PositionsUnavailable as error:
        raise SystemExit(f"tools/positions.py {options.command}: {error}") from error


def run(options: argparse.Namespace) -> None:
    if options.command == "fetch":
        pins = json.loads(MANIFEST.read_text())
        fetch(options.cache, pins["catalog_version"], {key: pins[key] for key in ("agents", "maps", "abilities")})
        fetch_callouts(options.cache, pins["catalog_version"], pins["maps"], pins["callouts"])
    elif options.command == "pin":
        pins = json.loads(MANIFEST.read_text()) if MANIFEST.is_file() else {"schema_version": "1.0"}
        cuts = {row["id"]: row["cut"] for row in pins.get("agents", []) if "cut" in row}
        pins.update(catalog_version=options.version, **fetch(options.cache, options.version, None))
        pins["callouts"] = fetch_callouts(options.cache, options.version, pins["maps"], None)
        for row in pins["agents"]:
            if row["id"] in cuts:
                row["cut"] = cuts[row["id"]]
        MANIFEST.write_text(json.dumps(pins, indent=1) + "\n")
    elif options.command == "train":
        from tools.positions_scenes import WITHHELD

        withheld = () if options.train_on_all else WITHHELD
        train(options.cache, options.out, options.steps, withheld, options.workers, options.device, options.manifest)
    elif options.command == "check":
        for key, value in check(options.cache, options.network, options.scenes, options.new).items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
