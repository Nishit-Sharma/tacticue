"""A comment in the files that read a recording leaves every saved result in use, in a second run of the changed app."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sqlalchemy import func, select

from backend import workflow
from tests.generated import SHARED
from tests.killfeed_video import ROOT
from tests.scoreboard_video import app
from wayfinder import artifacts
from wayfinder.artifacts import file_sha256
from wayfinder.domain import Detection, GroundTruthCorrection, MapGame, Observation, RawSample, Round, SourcePublication, StageRun
from wayfinder.store import WayfinderStore

READERS = Path("wayfinder/extraction")
COMMENTED = ("abilities", "champions_killfeed", "contract", "killfeed", "killfeed_onset", "killfeed_rounds",
             "layout_recognition", "objective", "observations", "scoreboard", "vision")


def saved(built):
    """Everything saved about the recording: the rows, the stages by key, and what the report shows."""

    with built.store.session() as session:
        rows = [session.scalar(select(func.count()).select_from(model)) for model in (
            MapGame, Round, RawSample, Detection, Observation, GroundTruthCorrection)]
        stages = sorted(map(list, session.execute(select(StageRun.stage_key, StageRun.idempotency_key).where(
            StageRun.stage_key.in_(("scoreboard_readings", "broadcast_index", "canonical_game_state", "vision_detections",
                                    "vision_observations")))).tuples()))
        analysis = dict(workflow._published_analysis(session, session.scalar(select(SourcePublication))))
    return json.loads(json.dumps({
        "rows": rows, "stages": stages, "report": built.dossier(),
        "published": {name: analysis.get(name) for name in ("baselines", "kept_maps", "reader_version")}}))


def run_again(folders):
    """In the changed copy of the app: open each saved database, and analyze its recording again."""

    answers, hashed, real = [], set(), artifacts.update_file_sha256
    artifacts.update_file_sha256 = lambda digest, path: (hashed.add(Path(path).suffix), real(digest, path))[1]
    for folder in map(Path, folders):
        with app() as built:
            built.store.close()
            shutil.copytree(folder, built.root, dirs_exist_ok=True)
            built.store = WayfinderStore(built.root / "wayfinder.sqlite3")
            with built.store.session() as session:
                session.scalar(select(SourcePublication)).artifact_root = str(built.artifacts.root)
            with mock.patch.object(workflow, "read_scoreboard", wraps=workflow.read_scoreboard) as reads:
                source, = built.run()["sources"]
            answers.append({"error": source["error"], "scoreboard_reads": reads.call_count, **saved(built)})
    artifacts.update_file_sha256 = real
    files = {name: file_sha256(Path.cwd() / READERS / f"{name}.py") for name in COMMENTED}
    print(json.dumps({"module": workflow.__file__, "files": files, "hashed": sorted(hashed), "answers": answers}))


class CommentTests(unittest.TestCase):
    def test_a_comment_in_every_reader_leaves_all_results_in_use_with_and_without_a_corrected_map(self):
        with tempfile.TemporaryDirectory() as directory:
            root, before = Path(directory), []
            if SHARED not in os.environ:
                # The changed app then gets the pictures that this one decoded.
                (root / "shared").mkdir()
                self.enterContext(mock.patch.dict(os.environ, {SHARED: str(root / "shared")}))
            with app() as built:
                built.analysis()
                for name in ("read", "corrected"):
                    if name == "corrected":
                        built.service().apply_correction(
                            correction_kind="identity", map_game_id=1, target_id=1, replacement={"opponent": "Reviewed"},
                            reason="seen in the recording", author="analyst")
                    before.append(saved(built))
                    built.store.close()
                    shutil.copytree(built.root, root / name)
                    built.store = WayfinderStore(built.root / "wayfinder.sqlite3")
            copy = root / "app"
            for folder in ("backend", "wayfinder", "tests", "data"):
                shutil.copytree(ROOT / folder, copy / folder, ignore=shutil.ignore_patterns(
                    "__pycache__", "artifacts", "official", "*.sqlite3*"))
            for name in COMMENTED:
                with (copy / READERS / f"{name}.py").open("a", encoding="utf-8") as file:
                    file.write("\n# One more comment.\n")
            run = subprocess.run([sys.executable, "-m", "tests.test_reader_comment", root / "read", root / "corrected"],
                                 cwd=copy, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            seen = json.loads(run.stdout.splitlines()[-1])
        self.assertTrue(Path(seen["module"]).resolve().is_relative_to(copy.resolve()), "the changed app ran")
        # Saved files, the recording among them, have no ending.
        self.assertEqual(seen["hashed"][0], "")
        self.assertNotIn(".py", seen["hashed"], "no result may depend on the text of a source file")
        for name, digest in seen["files"].items():
            self.assertNotEqual(digest, file_sha256(ROOT / READERS / f"{name}.py"), name)
        for name, first, again in zip(("read", "corrected"), before, seen["answers"], strict=True):
            with self.subTest(database=name):
                self.assertEqual((again.pop("error"), again.pop("scoreboard_reads")), (None, 0))
                self.assertEqual(again, first)


if __name__ == "__main__":
    run_again(sys.argv[1:])
