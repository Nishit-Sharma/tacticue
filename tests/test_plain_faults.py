"""Sentences of the app that were wrong or unclear to a coach. Each test names the one that it keeps right."""
from __future__ import annotations

import json
import random
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from sqlalchemy import select

from backend import unfinished
from backend.workflow import LocalWorkflowService
from tests.parts import TARGET, PartCase, first_kill, round_, save_rounds
from tests.scoreboard_video import app
from wayfinder.artifacts import ArtifactStore
from wayfinder.domain import Artifact, SourcePublication, StageRun
from wayfinder.review import result_file
from wayfinder.store import WayfinderStore


class EventNameTests(unittest.TestCase):
    def test_a_report_names_its_event_as_the_batch_page_does(self):
        with tempfile.TemporaryDirectory() as folder:
            service = LocalWorkflowService(WayfinderStore(Path(folder) / "db.sqlite3"), ArtifactStore(Path(folder) / "artifacts"))
            self.addCleanup(service.store.close)
            named = [(row["id"], row["name"]) for row in service.meta_windows()]
            self.assertIn("Valorant Champions 2025, VALORANT 11.05", [name for _id, name in named])
            for window, name in (*named, ("match-not-known", "Match not known yet"),
                                 ("patch-13.05&champions-paris-2026@2026-09-12T00:00:00+00:00:fnatic:71e3", "Champions paris 2026, Patch 13.05")):
                for team in ("Paper Rex", "KRÜ"):
                    report = service.dossier(target_team=team, meta_window_id=window)
                    self.assertEqual((report["meta_window_id"], report["meta_window_name"]), (window, name))


def map_part(game_id, name, **more):
    """A map at its own place, the next one a minute later."""

    return unfinished.MapPart(game_id, name, f"from 0:0{game_id}:02 to 0:0{game_id}:34", **more)


def saved_analysis(maps, **more):
    """An analysis with these maps, each with whether it has kills, or the words that say why not."""

    return {"baselines": {str(part.game_id): {} for part, _kills in maps}, "unknowns": [], "machine_read_rounds": [
        {"context": {"map_game_id": str(part.game_id), "official_map": part.official_map}, "start_ms": 60_000 * part.game_id + 2_000,
         "end_ms": 60_000 * part.game_id + 34_000, "observations": [{"attributes": {"vision_kind": "kill"}}] if kills is True else []} for part, kills in maps], **more}


def in_report(maps, *, older=False, **more):
    said = [(part.game_id, f"{part.official_map}: {why}") for part, why in maps if isinstance(why, str)]
    return unfinished.published(saved_analysis(maps, **more), said, older=older)


UNREADABLE = "no kills were read, because the video could not be read to the end, or the app failed while reading it. Run it again. If"
NONE_FOUND = "no kills were read in the killfeed, although the app looked at it. There may have been some."
NO_NAMES = "no kills were read, because that needs the names of the players, which the app cannot read yet."


class KeptResultTests(unittest.TestCase):
    """What a run says that stopped while the report kept an earlier result, for each thing that result can lack."""

    START = "The report kept the earlier result, because it has more of this recording. "

    @staticmethod
    def error(read, *missing):
        return f"{unfinished.stopped(read, missing)['text']} {unfinished.KEPT}"

    def test_it_says_what_is_left_to_do(self):
        ascent, bind, lotus = map_part(1, "Ascent"), map_part(2, "Bind"), map_part(3, "Lotus", reason=unfinished.DISK)
        other = map_part(4, "Bind")
        whole, stopped = [(ascent, True), (bind, True)], lambda *missing: unfinished.stopped([ascent], missing)
        at_bind = f"This run stopped at Bind ({bind.place}), because the video could not be read."
        at_lotus = f"{at_bind} This run stopped at Lotus ({lotus.place}), because the disk is full."
        nothing = "Nothing is left to do, because the report has"
        lacks_kills = "The report still lacks the kills of Bind. Run the recording again to read them."
        one, two = self.error([ascent], bind), self.error([ascent], bind, lotus)
        for said, args in (
            (f"{at_bind} {nothing} Bind.", (one, in_report(whole))),
            (f"{at_bind} {nothing} Bind. Run the recording again only to have this newer version of the app read it.",
             (one, in_report(whole, older=True))),
            (f"{at_lotus} {nothing} Bind and Lotus.", (two, in_report([*whole, (lotus, True)]))),
            (f"{at_lotus} The report still lacks Lotus ({lotus.place}). Free some disk space and run the recording again to read it.",
             (two, in_report(whole, stopped=stopped(lotus)))),
            (f"{at_bind} {lacks_kills}", (one, in_report(whole), {2})),
            (f"{at_bind} {lacks_kills}", (one, in_report([(ascent, True), (bind, UNREADABLE)]))),
            (f"{at_bind} The report has Bind, but the app read no kills of Bind. Another run may not find them either.",
             (one, in_report([(ascent, True), (bind, NO_NAMES)]))),
            (f"{at_bind} Run the recording again.", (one, in_report([(ascent, True)]))),
            # The other map with this name does not count for it, and a map whose name has changed since is still that map.
            (f"{at_bind} Run the recording again.", (one, in_report([(ascent, True), (other, True)]))),
            (f"{at_bind} {nothing} Haven.", (one, in_report([(ascent, True), (map_part(2, "Haven"), True)]))),
            (f"{at_bind} {nothing} Bind ({bind.place}).", (one, in_report([*whole, (other, True)]))),
            (at_bind, (one, None)),
            (f"This run did not read the kills of Bind ({bind.place}), because the video could not be read. {nothing} Bind.",
             (self.error([ascent], bind._replace(rounds_shown=True)), in_report(whole))),
        ):
            with self.subTest(said):
                self.assertEqual(unfinished.kept(*args), self.START + said)
        self.assertEqual(unfinished.kept(one, None, lost=unfinished.GONE), f"{at_bind} {unfinished.GONE}")

    def test_a_stopped_run_says_what_a_later_one_found(self):
        ascent, bind, lotus = map_part(1, "Ascent"), map_part(2, "Bind", rounds_shown=True), map_part(3, "Lotus")
        kills = f"Ascent was read to its end. The kills of Bind ({bind.place}) were not read, because the video could not be read."
        both = f"{kills} Lotus ({lotus.place}) was not read, because the video could not be read."
        for missing, maps, waiting, said in (
            ([bind], [(bind, True)], (), f"{kills} A later run of this recording read the rest, and the report has it."),
            ([bind], [(bind, NONE_FOUND)], (), f"{kills} A later run read the video, but found no kills of Bind."),
            ([bind, lotus], [(bind, NONE_FOUND), (lotus, True)], (), f"{both} A later run read the rest, but found no kills of Bind."),
            ([bind, lotus], [(bind, True), (lotus, NO_NAMES)], (),
             f"{both} A later run read the rest, but the app read no kills of Lotus. Another run may not find them either."),
            # Another run can still help, so the advice stays.
            ([bind], [(bind, UNREADABLE)], (), unfinished.stopped([ascent], [bind])["text"]),
            ([bind], [(bind, NO_NAMES)], {2}, unfinished.stopped([ascent], [bind])["text"]),
            ([bind, lotus], [(bind, True)], (), unfinished.stopped([ascent], [bind, lotus])["text"]),
        ):
            with self.subTest(said):
                now = unfinished.now(unfinished.stopped([ascent], missing), in_report([(ascent, True), *maps]), waiting, later=True)
                self.assertEqual(now["text"], said)

    def test_no_sentence_says_more_than_the_published_result_after_any_history(self):
        """Runs that read a map, find it without kills or stop at it, one after another, by the app's own rules."""

        said = Counter()
        for seed in range(3_000):
            rng = random.Random(seed)
            parts = [map_part(place, rng.choice(("Ascent", "Bind"))) for place in range(1, rng.randint(1, 3) + 1)]
            # Maps whose kills no run ever finds, each with its reason.
            never = {part.game_id: rng.choice((NO_NAMES, NONE_FOUND)) for part in parts if rng.random() < .3}
            published, report, stops, saved = {}, None, [], set()
            for _run in range(4):
                saved = set() if rng.random() < .3 else saved  # Another reader or a lost clip: nothing is used again.
                ends = {part: "read" if part.game_id in saved else rng.choice(("read", "read", "no kills", "not read")) for part in parts}
                read = [part for part, end in ends.items() if end == "read"]
                saved |= {part.game_id for part in read}
                missing = [part._replace(rounds_shown=end == "no kills", reason=rng.choice((unfinished.VIDEO, unfinished.DISK)))
                           for part, end in ends.items() if end != "read"]
                maps = [(part, UNREADABLE if end == "no kills" else never.get(part.game_id, True))
                        for part, end in ends.items() if end != "not read"]
                new = saved_analysis(maps, **({"stopped": unfinished.stopped(read, missing)} if missing and read else {}))
                if missing and not read and any(not part.rounds_shown for part in missing):
                    continue  # Nothing was read, so this run is an error.
                if missing and unfinished.has_less({**new, "stopped": unfinished.stopped(read, missing)}, published):
                    text = unfinished.kept(self.error(read, *missing), report)
                    lacks = [part.official_map for part, why in shown if why is not True]
                    if "Nothing is left to do" in text:
                        said["nothing left"] += 1
                        self.assertFalse(lacks, (seed, text))
                        self.assertFalse(published.get("stopped"), (seed, text))
                    else:
                        said["something left"] += 1
                    continue
                published, shown = new, maps
                report = in_report(maps, **({"stopped": new["stopped"]} if "stopped" in new else {}))
                stops += [(new["stopped"], missing)] if "stopped" in new else []
                for stop, its_missing in stops:
                    text = unfinished.now(stop, report, later=True)["text"]
                    has = {part.game_id: why for part, why in shown}
                    lacks = {why for part in its_missing if (why := has.get(part.game_id, "not read")) is not True}
                    kind = ("read the rest" if text.endswith("read the rest, and the report has it.") else "found none" if "but found no kills" in text
                            else "never" if "may not find them either" in text else "run again")
                    said[kind] += 1
                    fits = {"read the rest": not lacks, "found none": lacks == {NONE_FOUND},
                            "never": NO_NAMES in lacks and lacks <= {NO_NAMES, NONE_FOUND},
                            "run again": bool(lacks & {"not read", UNREADABLE})}
                    self.assertEqual([name for name, true in fits.items() if true], [kind], (seed, text, lacks))
        kinds = ("nothing left", "something left", "read the rest", "found none", "never", "run again")
        self.assertGreater(min(said[kind] for kind in kinds), 100, said)


class ReasonTests(unittest.TestCase):
    def test_a_map_at_which_the_app_failed_says_where_the_error_is(self):
        place = "from 0:01:02 to 0:01:34"
        read, failed = unfinished.MapPart(1, "Ascent", place), unfinished.MapPart(2, "Bind", place, reason=unfinished.reason_of(KeyError("x")))
        saved = unfinished.stopped([read], [failed])
        self.assertEqual(saved["text"], f"Ascent was read to its end. Bind ({place}) was not read, because the app failed while reading. "
                         "Run the recording again; Ascent is not read a second time. If it fails at the same map again, the window "
                         "where the app was started shows the error.")
        now = unfinished.now(saved, in_report([(read, True), (failed, True)]), later=True)["text"]
        self.assertTrue(now.endswith("because the app failed while reading. A later run of this recording read the rest, and the "
                                     "report has it."), now)

    def test_an_analysis_without_rounds_never_gives_an_unrelated_notice_as_the_reason(self):
        lost = ("The match that a person chose for the map from 0:01:48 to 0:02:35, Lotus of Paper Rex against KRÜ on 2031-07-25, "
                "could not be kept, because that part does not show it.")
        asked = AbsentMapTests.UNREAD[1]
        layout = "This recording's scoreboard layout is not known yet, so no rounds or kills were read."
        for unknowns, said in (([lost], "The app saved no reason for this. Run the recording again to get one."),
                               ([lost, asked], asked), ([lost, asked, layout], layout)):
            self.assertEqual(unfinished.why_no_rounds({"unknowns": unknowns}), said)
        self.assertIsNone(unfinished.why_no_rounds({"unknowns": [lost], "rounds": [{}]}))


class AbsentMapTests(PartCase):
    """A map that the recording shows and the report lacks, in the counts over all maps and in the list of batches."""

    PART = "from 0:01:48 to 0:02:35"
    UNREAD = (
        f"Bind: Another map starts in this recording, {PART}. It was not read.",
        f"The scoreboard was read {PART}, but the app does not know whether FXS or RVN is the team you want to scout. Choose it "
        "on the page of this batch, and the rounds are saved.",
        f"The scoreboard was read {PART}, but the app does not know which match is shown there, so no rounds or kills were saved "
        "from that part.",
        f"The scoreboard was read {PART}, but FXS is the only team name that could be read there, on both sides. The teams may "
        "have changed places, so nobody can tell who won, and no rounds were saved from that part.",
        # From before maps without a match were read.
        f"The map {PART} is not in this report: No official map fits the scores in this recording.",
    )
    ELSEWHERE = (
        f"The map {PART} is not in this report: This map is from VCT Elsewhere, and the report of this recording covers VCT Nowhere.",
        f"The map {PART} is not in this report: The official match that fits was played on 2031-03-02, outside the event you chose.",
        f"The map {PART} is not in this report: The official match that fits belongs to another event than the one you chose.",
        f"The map {PART} is not in this report: The match that a person chose for this map, Ascent of Paper Rex against KRÜ on "
        "2031-07-25, is from VCT Nowhere, and this report covers another event.",
    )
    # A map that was read, and those of other teams, are not missing.
    NOTHING = (
        f"The app did not compare the map {PART} with the official record: No official map fits the scores in this recording.",
        f"The scoreboard was read {PART}, but it shows ABC and XYZ, not Paper Rex, so no rounds or kills were saved from that part.",
        f"The scoreboard was read {PART}, but KRÜ does not play in the match shown there, so no rounds or kills were saved from "
        "that part.",
    )

    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        cls.batch = cls.built.run()["id"]
        cls.rows = [round_(number, "us" if number % 2 else "them", kills=first_kill(TARGET[0])) for number in range(1, 7)]

    def save(self, text):
        """The same analysis with this text, as the result of the batch and of the report."""

        save_rounds(self.built, ("Ascent", self.rows), ("Bind", self.rows))
        with self.built.store.session() as session:
            result = json.loads(self.built.artifacts.resolve(session.get(Artifact, self.published(session))).read_bytes())
        result["analysis"]["unknowns"].append(text)
        artifact = self.built.store.register_artifact(self.built.artifacts.put_bytes(json.dumps(result).encode(), "application/json"))
        with self.built.store.session() as session:
            session.scalars(select(SourcePublication)).one().result_artifact_id = artifact.id
            session.scalars(select(StageRun).where(StageRun.stage_key == "source:0")).one().output_artifact_id = artifact.id

    @staticmethod
    def published(session):
        return session.scalar(select(SourcePublication.result_artifact_id))

    def test_each_case_has_its_own_words(self):
        for texts, start, end, unread in (
            (self.UNREAD, "Over the maps that were read, ", " Not every map was read.", True),
            (self.ELSEWHERE, "Over the maps in this report, ", " A map from another event is not counted.", False),
            (self.NOTHING, "Over all maps, they won 6 of 12 rounds on attack", ".", False),
        ):
            for text in texts:
                with self.subTest(text):
                    self.save(text)
                    part = self.part()
                    said = self.claim("rounds_won", official_map=None, part={**part, "claims": [
                        row for row in part["claims"] if row["official_map"] is None]})["text"]
                    self.assertEqual("Not every map" in said, unread)
                    self.assertTrue(said.startswith(start) and said.endswith(end), said)
                    self.assertEqual(part.get("maps_not_read"), [text] if unread else None)
                    noted = [] if texts == self.NOTHING else [text]
                    service = self.built.service()
                    self.assertEqual(service.recent_batches(1)["items"][0].get("notes", []), noted)
                    self.assertEqual(service.batch(self.batch)["sources"][0]["absent"], noted)

    def test_an_old_batch_says_what_the_report_says_now_about_that_part(self):
        for now, noted in (("Nothing is missing.", []), (self.ELSEWHERE[0], [self.ELSEWHERE[0]])):
            with self.subTest(now):
                self.save(self.UNREAD[1])
                with self.built.store.session() as session:
                    first = self.published(session)
                self.save(now)
                with self.built.store.session() as session:
                    session.scalars(select(StageRun).where(StageRun.stage_key == "source:0")).one().output_artifact_id = first
                service = self.built.service()
                self.assertEqual(service.recent_batches(1)["items"][0].get("notes", []), noted)
                self.assertEqual(service.batch(self.batch)["sources"][0]["absent"], noted)


class MovedFolderTests(unittest.TestCase):
    """Every test starts from the data folder of one analyzed recording."""

    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        batch = cls.built.run()
        assert batch["status"] == "completed", batch
        cls.batch, cls.report = batch["id"], cls.built.dossier()
        assert cls.report["machine_read_rounds"]["rounds"], cls.report["unknowns"]
        cls.built.store.close()

    def moved(self, *, keep=False):
        """The app over the same data in another folder. The first one is gone, unless it is kept."""

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (shutil.copytree(self.built.root, folder / "KRÜ data"))
        built = object.__new__(type(self.built))
        built.__dict__.update(self.built.__dict__, root=folder / "KRÜ data", store=WayfinderStore(folder / "KRÜ data" / "wayfinder.sqlite3"),
                              artifacts=ArtifactStore(folder / "KRÜ data" / "artifacts"))
        self.addCleanup(built.store.close)
        if not keep:
            away = self.built.root / "away"
            self.built.artifacts.root.rename(away)
            self.addCleanup(away.rename, self.built.artifacts.root)
        return built

    def result_file(self, built):
        with built.store.session() as session:
            artifact = session.get(Artifact, session.scalar(select(SourcePublication.result_artifact_id)))
            return built.artifacts.root / artifact.relative_path

    def listed(self, built):
        return built.service().recent_batches(1)["items"][0]

    def test_a_moved_folder_opens_its_report(self):
        built = self.moved()
        self.assertEqual(built.dossier(), self.report)
        self.assertTrue(self.listed(built)["has_dossier"])

    def test_the_new_folder_is_read_while_the_old_one_still_exists(self):
        built = self.moved(keep=True)
        self.assertEqual(built.dossier(), self.report)
        path = self.result_file(built)
        path.write_bytes(path.read_bytes().replace(b"Ascent", b"Ascend"))
        report = built.dossier()
        self.assertEqual(report["machine_read_rounds"]["rounds"], [], "a file with another content is not trusted, wherever it is")
        self.assertNotIn("results_missing", report)
        with built.store.session() as session:
            publication = session.scalars(select(SourcePublication)).one()
            session.get(Artifact, publication.result_artifact_id).relative_path = f"../{path.name}"
            self.assertIsNone(result_file(session, publication), "a path never leaves the folder")
            session.rollback()

    def test_results_that_are_gone_are_named_in_one_sentence(self):
        built = self.moved(keep=True)
        said = ("The saved results of {} are missing from the app's data folder. "
                "They show again once the missing files are back.").format
        away = built.root / "away"
        for gone in (self.result_file(built), built.artifacts.root):
            with self.subTest(gone.name):
                gone.rename(away)
                report = built.dossier()
                self.assertEqual(report["results_missing"], said("map.mp4") + " Running the recording again can also bring them back.")
                self.assertNotIn(report["results_missing"], report["unknowns"], "the page shows it once, on top")
                self.assertFalse([text for text in report["unknowns"] if "is incomplete" in text], report["unknowns"])
                source, = built.service().batch(self.batch)["sources"]
                listed = self.listed(built)
                self.assertEqual((source["no_rounds"], listed["notes"], listed["recordings"]["no_rounds"], listed["has_dossier"]),
                                 (said("this recording"), [said("this recording")], 1, False))
                away.rename(gone)
                self.assertEqual(built.dossier(), self.report)
                self.assertTrue(self.listed(built)["has_dossier"])

    def test_a_run_after_the_move_reads_and_writes_the_new_folder(self):
        built = self.moved()
        batch = built.run()
        self.assertEqual((batch["status"], batch["error"]), ("completed", None))
        self.assertEqual(built.dossier()["machine_read_rounds"], self.report["machine_read_rounds"])
        with built.store.session() as session:
            self.assertEqual(session.scalar(select(SourcePublication.artifact_root)), str(built.artifacts.root))


if __name__ == "__main__":
    unittest.main()
