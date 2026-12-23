"""The two tools that measure how well kills are read, on an invented match."""

import csv
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from tests import killfeed_video
from tools import killbench, score_kills
from wayfinder.extraction import killfeed


def run(tool, *arguments):
    """Return what the tool printed."""

    printed = io.StringIO()
    with mock.patch("sys.argv", ["tool", *map(str, arguments)]), redirect_stdout(printed):
        assert tool.main() == 0
    return printed.getvalue()


def label(folder, rounds, kills):
    folder.mkdir()
    for name, columns, rows in (
        ("rounds.csv", ["round_number"], [[number] for number in rounds]),
        ("kills.csv", ["round_number", "video_ms", "killer", "victim"], kills),
    ):
        with open(folder / name, "w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows([columns, *rows])
    return folder


def kill(ms, killer, victim):
    return {"ms": ms, "killer": killer, "victim": victim}


class ScoreKillsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def score(self, rounds, *folders):
        detected = self.root / "kills.json"
        detected.write_text(json.dumps({"rounds": [{"round": number, "kills": kills} for number, kills in rounds.items()]}))
        return run(score_kills, detected, *folders).splitlines()

    def test_each_kill_is_matched_once_and_the_rest_is_named(self):
        first = label(self.root / "a", [1, 2], [
            [1, 10_000, "Ada", "Bo"], [1, 11_000, "Ada", "Bo"], [1, 20_000, "Cy", "Di"], [2, 50_000, "Bo", "Ada"],
        ])
        second = label(self.root / "b", [3], [[3, 90_000, "Di", "Cy"]])
        lines = self.score({
            1: [
                # The first label takes the nearer of the two, whatever their order and the case of the names.
                kill(11_400, "ada", "BO"), kill(10_300, "ADA", "bo"),
                kill(21_501, "Cy", "Di"),  # One millisecond too far, so also after the end of the round.
                kill(15_000, "Di", "Cy"),
            ],
            2: [kill(48_500, "Bo", "Ada"), kill(51_500, "Bo", "Ada")],
            4: [kill(1, "Ada", "Bo")],  # Nobody labelled this round.
        }, first, second)
        self.assertEqual([line.split(" {")[0] for line in lines], [
            "MISSED 1", "EXTRA 1", "POST-ROUND 1", "round 1: labels 3, detected 4",
            "EXTRA 2", "round 2: labels 1, detected 2",
            "MISSED 3", "round 3: labels 1, detected 0",
            "matched 3, missed 2, extra 2, post-round 1; timing error ms min -1500, median 300, max 400",
        ])

    def test_a_round_without_kills_and_a_run_without_matches_are_scored(self):
        lines = self.score({1: [kill(5_000, "Ada", "Bo")]}, label(self.root / "a", [1], []))
        self.assertEqual([line.split(" {")[0] for line in lines], [
            "EXTRA 1", "round 1: labels 0, detected 1",
            "matched 0, missed 0, extra 1, post-round 0; timing error ms none, nothing matched",
        ])


class KillbenchTests(unittest.TestCase):
    def test_a_recording_is_read_round_by_round_and_scored(self):
        target, opponent = killfeed_video.players()
        pairs = tuple(zip(target, opponent))[:2]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording, rounds, kills, cache = (root / name for name in ("map.mp4", "rounds.json", "kills.json", "text"))
            # One kill in each round, and one moment of round 1 whose text cannot be read.
            killfeed_video.write_video(recording, rows=((7, 11.8), (18, 22.8)), failed=((2.8, 3.7),))
            layouts = root / "layouts.json"
            layouts.write_text(json.dumps({
                **json.loads((killfeed_video.ROOT / "data/vision/layouts.json").read_text()),
                "layouts": [{
                    "layout_id": "generated-720p", "layout_version": "1.0", "package_id": "generated",
                    "width": 1280, "height": 720, "source_sha256": ["a" * 64],
                    "regions": {"killfeed": [880 / 1280, 0.0, 400 / 1280, 240 / 720]},
                }],
            }))
            rounds.write_text(json.dumps({"rounds": [[1, 5, 10, "Fnatic"], [2, 17, 22, "Fnatic"]]}))
            arguments = [
                killfeed_video.ROOT, kills, "--recording", recording, "--recording-sha256", "a" * 64,
                "--rounds-file", rounds, "--match", killfeed_video.SERIES, "--map", 1, "--team", "Fnatic",
                "--layouts", layouts, "-j", 1,
            ]

            def bench(recognize, *more):
                # A test's own text recognition does not reach another process on a Mac.
                with (
                    mock.patch.object(killbench, "ProcessPoolExecutor", ThreadPoolExecutor),
                    mock.patch.object(killfeed, "_apple_vision_ocr", recognize),
                ):
                    run(killbench, *arguments, *more)
                    self.assertIs(killfeed._apple_vision_ocr, recognize)
                return json.loads(kills.read_text())

            recognize = killfeed_video.text_reader(pairs)
            read = bench(recognize)
            self.assertEqual(
                [[(row["killer"], row["victim"]) for row in round_["kills"]] for round_ in read["rounds"]],
                [[pairs[0]], [pairs[1]]],
            )
            self.assertEqual(read["step"], 500)
            self.assertEqual([sum(round_["ocr_errors"].values()) > 0 for round_ in read["rounds"]], [True, False])
            self.assertFalse(cache.exists())

            labels = label(root / "labels", [1, 2], [[1, 7_000, *pairs[0]], [2, 18_000, *pairs[1]]])
            self.assertIn("matched 2, missed 0, extra 0, post-round 0", run(score_kills, kills, labels))

            # Saved text gives the same kills without any recognition.
            bench(recognize, "--ocr-cache", cache)
            self.assertEqual(sorted(path.name for path in cache.iterdir()), ["r1.json", "r2.json"])
            unused = mock.Mock(side_effect=killfeed._UnreadableOCR("request failed"))
            again = bench(unused, "--ocr-cache", cache, "--rounds", "2")
            self.assertEqual([row["kills"] for row in again["rounds"]], [read["rounds"][1]["kills"]])
            unused.assert_not_called()


if __name__ == "__main__":
    unittest.main()
