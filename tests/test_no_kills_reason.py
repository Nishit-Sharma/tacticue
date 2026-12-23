"""Every way to end without kills for a map says so once, with a cause a coach understands."""
from __future__ import annotations

import json
import unittest
from contextlib import ExitStack
from unittest import mock

from backend import machine_read
from tests.killfeed_video import ROOT, analyzed
from tests.official_matches import KEY as GRID_KEY, Service
from tests.scoreboard_video import KILL_ROWS, app, recognize, show_rows
from tests.test_official_workflow import second_recording, setup
from wayfinder.extraction.contract import ContractError, CoverageState
from wayfinder.extraction.killfeed import _UnreadableOCR
from wayfinder.extraction.scoreboard import _SHEET
from wayfinder.maps import OfficialMapRegistry, UnknownMapRevision
from wayfinder.recorded_context import RecordedContext, default_recorded_context
from wayfinder.store import WayfinderStore

VISION = "wayfinder.extraction.vision."
# The scoreboard is away during play of round 1, so that round has a notice about kills of its own.
CUT = ((8.5, 11.5),)
MAY_BE_MISSING = "Kills there or in the two seconds before may be missing."
KEY = "If no GRID key is saved, save one"


def fails(name, error):
    return mock.patch(VISION + name, side_effect=error)


def gives(name, value):
    return mock.patch(VISION + name, return_value=value)


def text_fails_in_the_killfeed(rows, *, until=float("inf"), **options):
    """Fail in the killfeed only. The scoreboard is read in one sheet of a known size, without players."""

    read, calls = recognize(rows, **options), []

    def reader(pixels, roster):
        if roster and pixels.shape[:2] != _SHEET:
            calls.append(1)
            if len(calls) <= until:
                raise _UnreadableOCR("request failed")
        return read(pixels, roster)

    return reader


# The way, what replaces a part of the app, and words of its cause.
NOT_LOOKED_AT = {
    "unknown map": ((mock.patch.object(OfficialMapRegistry, "resolve", side_effect=UnknownMapRevision("no revision")),),
                    ("does not know this map", "Meta Window", KEY)),
    "damaged layouts": ((fails("load_layout_registry", ContractError("bad file")),), ("list of scoreboard layouts",)),
    "no live round": ((gives("timestamps", ()),), ("found no round of this map being played",)),
    "no live round and nothing to look at": ((gives("timestamps", ()), gives("review_timestamps", ())),
                                             ("found no round of this map being played",)),
    "no live round in an unreadable video": ((gives("timestamps", ()), fails("visit_selective", ContractError("cut off"))),
                                             ("video could not be read to the end", "or the app failed", "Run it again")),
    "unreadable video": ((fails("visit_selective", ContractError("cut off")),), ("video could not be read to the end",)),
    "unknown players": ((gives("roster", ((), None)), mock.patch("backend.workflow.roster", return_value=((), None))),
                        ("ten players of this map are not known", KEY)),
    "no killfeed reader": ((mock.patch("tests.scoreboard_video.load_production_vision_adapters",
                                       return_value={"template_hashes": {}, "model_hashes": {}}),),
                           ("part of the app that reads the killfeed is missing",)),
    "another picture": ((gives("identify_layout", mock.Mock(layout=None, coverage=CoverageState.UNKNOWN_LAYOUT, reason="no layout")),),
                        ("does not fit the scoreboard",)),
    "no text in the killfeed": ((), ("text recognition failed on every picture",)),
}


def everything(report):
    """Return the texts about unknown things, by where the report shows them."""

    part = report["machine_read_rounds"]
    return [*report["unknowns"], *part["unknowns"]], [text for row in part["rounds"] for text in row["unknowns"]]


class NoKillsReasonTests(unittest.TestCase):
    def only_reason(self, texts):
        said = [text for text in texts if "no kills were read" in text or "its kills were not read" in text]
        self.assertEqual(len(said), 1, texts)
        for internal in ("OCR", "ROI", "decode", "revision", "registry", "canonical", ".py", ".json"):
            self.assertNotIn(internal, said[0])
        return said[0]

    def test_a_killfeed_nobody_looked_at_has_one_reason_and_no_notice_that_sounds_as_if_it_was(self):
        for way, (patches, words) in NOT_LOOKED_AT.items():
            with self.subTest(way=way), app() as built, ExitStack() as stack:
                built.recognize = recognize(KILL_ROWS, hidden=CUT)
                if way == "no text in the killfeed":
                    built.recognize = text_fails_in_the_killfeed(KILL_ROWS, hidden=CUT)
                for patch in patches:
                    stack.enter_context(patch)
                analysis = built.analysis()
                self.assertEqual([row["observations"] for row in analysis["machine_read_rounds"]], [[], []])
                whole, by_round = everything(built.dossier())
                reason = self.only_reason(whole)
                self.assertTrue(reason.startswith("Ascent: no kills were read, because "), reason)
                for word in words:
                    self.assertIn(word, reason)
                self.assertFalse([text for text in by_round if "may be missing" in text])
                # The rest of that notice is still true.
                self.assertTrue(any("not on screen during the round" in text for text in by_round), by_round)

    def test_a_killfeed_without_any_readable_row_says_so_and_keeps_the_notices_of_its_rounds(self):
        with app() as built:
            show_rows(built, (), hidden=CUT)
            built.analysis()
            whole, by_round = everything(built.dossier())
            self.assertIn("although the app looked at it", self.only_reason(whole))
            self.assertTrue(any(text.endswith(MAY_BE_MISSING) for text in by_round), by_round)

    def test_text_that_fails_on_a_part_of_the_killfeed_is_not_said_of_the_whole_map(self):
        with app() as built:
            show_rows(built, ())
            built.recognize = text_fails_in_the_killfeed((), until=5)
            built.analysis()
            whole, by_round = everything(built.dossier())
            self.assertIn("although the app looked at it", self.only_reason(whole))
            self.assertTrue(any("text recognition failed on 5 of" in text for text in by_round), by_round)

    def test_a_map_with_kills_has_no_such_reason_and_keeps_every_notice(self):
        with app() as built:
            built.recognize = recognize(KILL_ROWS, hidden=CUT)
            built.analysis()
            whole, by_round = everything(built.dossier())
            self.assertFalse([text for text in whole if "no kills were read" in text])
            self.assertTrue(any(text.endswith(MAY_BE_MISSING) for text in by_round), by_round)

    def test_a_scoreboard_that_shows_no_round_number_still_leaves_a_reason(self):
        with app() as built:
            # Six seconds right after an overtime round: a score, but neither a round number nor a clock.
            built.recognize = recognize(KILL_ROWS, board=lambda second: (26, (13, 12), None) if 4 <= second < 10 else None)
            analysis = built.analysis()
            self.assertEqual(analysis["machine_read_rounds"], [])
            self.assertTrue(any("The last score read is 13-12" in text for text in analysis["unknowns"]), analysis["unknowns"])
            self.assertIn("found no round of this map being played", self.only_reason(analysis["unknowns"]))

    def test_a_recording_with_a_companion_file_says_so_too(self):
        def unknown_players(_root, _source):
            gives("roster", ((), None)).start()

        for way, rows, patches, words in (
            ("no row", (), (), "although the app looked at it"),
            ("unknown players", ((4, 8),), (unknown_players,), "ten players of this map are not known"),
        ):
            with self.subTest(way=way), analyzed(rows=rows, patches=patches) as (_service, batch, dossier):
                self.assertEqual(batch["sources"][0]["status"], "completed", batch["sources"][0]["error"])
                reason = self.only_reason(dossier["unknowns"])
                self.assertIn(words, reason)
                # The app looks up no match for such a recording.
                self.assertNotIn("GRID", reason)

    def test_the_reason_goes_once_a_later_analysis_with_a_companion_file_is_published(self):
        window = default_recorded_context(ROOT).windows[0]
        for given in (True, False):
            with (self.subTest(event_given=given), analyzed(rows=((4, 8),), patches=(
                    lambda *_args: gives("roster", ((), None)).start(),)) as (service, batch, dossier),
                  mock.patch.object(RecordedContext, "source_window", return_value=window)):
                source, reason = batch["sources"][0]["source"], self.only_reason(dossier["unknowns"])
                service.official = Service().data(service.artifacts.root.parent / "official", GRID_KEY)

                def analyze():
                    again = service.submit_batch(sources=[source], target_team="Fnatic", meta_window_id=window.id if given else "")
                    service.run_batch(again["id"])
                    return service.batch(again["id"])

                def report():
                    return service.dossier(target_team="Fnatic", meta_window_id=window.id)

                if not given:
                    # The same result once more, now from a run that had to find its event.
                    self.assertEqual(analyze()["status"], "completed")
                mock.patch.stopall()
                with mock.patch.object(WayfinderStore, "set_source_publication", side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        analyze()
                self.assertEqual(self.only_reason(report()["unknowns"]), reason)
                again = analyze()
                self.assertEqual(again["status"], "completed", again["sources"][0]["error"])
                self.assertIn("->", json.dumps(again["sources"][0]["result"]["analysis"]["observations"]))
                self.assertFalse([text for text in report()["unknowns"] if "no kills were read" in text])

    def test_maps_with_one_name_say_which_recording_has_no_kills(self):
        with setup() as built:
            second, _digest = second_recording(built)
            with fails("visit_selective", ContractError("cut off")):
                window = built.run()["meta_window_id"]
            self.assertEqual(built.run(second)["sources"][0]["status"], "completed")
            texts = built.service().dossier(target_team="Fnatic", meta_window_id=window)["machine_read_rounds"]["unknowns"]
            self.assertTrue(self.only_reason(texts).startswith(
                "Ascent in map.mp4 from 0:00:02 to 0:00:34: no kills were read, because the video"), texts)

            # The first recording has no round at all, so only its reason names the map.
            read = machine_read._published_analysis

            def no_rounds(session, publication):
                analysis = read(session, publication)
                first = any("no kills were read" in text for text in analysis["unknowns"])
                return {**analysis, "machine_read_rounds": [], "official_record": []} if first else analysis

            with mock.patch.object(machine_read, "_published_analysis", no_rounds):
                part = built.service().dossier(target_team="Fnatic", meta_window_id=window)["machine_read_rounds"]
            self.assertEqual({row["recording"] for row in part["rounds"]}, {"second.mp4"})
            self.assertTrue(self.only_reason(part["unknowns"]).startswith(
                "Ascent in map.mp4 from 0:00:02 to 0:00:34: no kills were read"), part["unknowns"])


if __name__ == "__main__":
    unittest.main()
