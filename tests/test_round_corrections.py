"""What a person corrects in rounds that the app read: it is shown, stays after a new analysis, and is never lost in silence."""
from __future__ import annotations

import json
import random
import unittest
from collections import Counter
from unittest import mock

from fastapi.testclient import TestClient
from sqlalchemy import select

from backend import workflow
from tests.parts import OPPONENT, TARGET, PartCase, first_kill, round_, save_rounds
from tests.scoreboard_video import app
from tests.test_reader_version_maps import OTHER_READER, TwoMaps
from tests.test_reading_moments import Recording, kill, row
from tests.test_official_workflow import setup
from tests.test_review_list import _main
from wayfinder.domain import GroundTruthCorrection, StageRun
from wayfinder.extraction.clips import ClipRefused
from wayfinder.reading_moments import Unclear, find, kills_of, surroundings
from wayfinder.round_corrections import corrected
from wayfinder.round_facts import kill_key, round_key

ACE, SECOND, THIRD = TARGET[:3]
THEIRS = OPPONENT[0]
US = {"killer_role": "target_team", "victim_role": "opponent"}


def saved_form(rows):
    """Rows of the invented recording, with the rest of what the app saves."""

    for each in rows:
        each.update(winner="fnatic", side="attack", critical_ambiguities=[], context={"map_game_id": "1"})
        for one in each["observations"]:
            one.update(evidence_ids=["clip"], round_number=each["number"])
    return rows


class LaidOverReadingsTests(unittest.TestCase):
    def test_every_correction_is_used_kept_or_named_after_any_new_reading(self):
        became = Counter()
        for seed in range(600):
            rng = random.Random(seed)
            recording = Recording(rng)
            before, after = (saved_form(recording.read(badly=rng.random() < .5)) for _ in range(2))
            changes = self.changes(rng, before)
            untouched = [[dict(kill) for kill in kills_of(row)] for row in after]
            rows, lost, doubtful = corrected(after, changes, target_key="fnatic", opponent_key="koi")
            self.assertEqual([[dict(kill) for kill in kills_of(row)] for row in after], untouched, seed)
            self.assertEqual([row["number"] for row in rows], [row["number"] for row in after])
            shown = {row["correction_id"]: row for row in rows if "correction_id" in row}
            kills = {kill["correction_id"]: kill for row in rows for kill in kills_of(row) if "correction_id" in kill}
            rejected = {kill["correction_id"] for row in rows for kill in row.get("rejected_kills", ())}
            for key, change in changes.items():
                with self.subTest(seed=seed, key=key):
                    if key in lost:
                        became["named"] += 1
                        self.assertIn("correction", lost[key])
                        self.assertNotIn(change["id"], kills)
                        self.assertNotIn(change["id"], rejected)
                    elif key.startswith("round"):
                        became["used"] += 1
                        self.assertEqual(shown[change["id"]]["winner"], "koi")
                        self.assertEqual(round_key(shown[change["id"]]), key)
                    elif "rejected" in change:
                        became["used"] += 1
                        self.assertIn(change["id"], rejected)
                    else:
                        became["used" if "truth" in kills[change["id"]] else "kept"] += 1
                        self.assertTrue("truth" in kills[change["id"]] or key in doubtful)
                        self.assertEqual(kills[change["id"]]["attributes"]["vision_value"]["killer"], change["killer"])
                        self.assertEqual(kill_key(kills[change["id"]]), key)
            # Nothing else changed: every other kill is there once, as it was read.
            corrected_now = len([kill for kill in kills.values() if "truth" in kill])
            gone = sum(len(kills_of(row)) for row in after) - sum("truth" in kill for row in rows for kill in kills_of(row))
            self.assertLessEqual(gone, len(rejected), seed)
            self.assertLessEqual(corrected_now + gone, len(changes), seed)
        self.assertGreater(min(became[name] for name in ("used", "kept", "named")), 50, became)
        self.assertGreater(became["used"], became["named"], became)

    def test_two_corrections_that_come_to_mean_one_kill_or_round_are_both_named(self):
        """Each was made on another reading, in which it was the only one."""

        def rows(start, at):
            return saved_form([row(start, 60_000, [kill(at, "player 1")])])

        now, changes = rows(0, 9_400), {}
        for number, before in enumerate((rows(0, 9_000), rows(2_000, 9_900))):
            for one, change in ((None, {"winner": "opponent"}), (before[0]["observations"][0], {"killer": f"killer {number}"})):
                key = kill_key(one) if one else round_key(before[0])
                changes[key] = {**change, "id": len(changes) + 1, "around": surroundings(key, before, before[0], one),
                                "read": {}, "evidence_ids": ["clip"]}
        laid = corrected(now, changes, target_key="fnatic", opponent_key="koi")
        self.assertEqual(set(laid.lost), set(changes))
        self.assertIsNone(laid.rows[0]["winner"])
        self.assertEqual([each["attributes"]["vision_value"]["killer"] for each in kills_of(laid.rows[0])], ["ace"])

    def changes(self, rng, rows):
        changes = {}
        for row in rows:
            if rng.random() < .3:
                changes[round_key(row)] = {"winner": "opponent", "around": surroundings(round_key(row), rows, row)}
            for kill in kills_of(row):
                key = kill_key(kill)
                if rng.random() < .3:
                    try:
                        find(key, rows)
                    except Unclear:
                        continue
                    changes[key] = {**({"rejected": True} if rng.random() < .3 else {"killer": f"killer {len(changes)}"}),
                                    "around": surroundings(key, rows, row, kill), "evidence_ids": ["clip"],
                                    "read": dict(kill["attributes"]["vision_value"])}
        return {key: {**change, "id": index} for index, (key, change) in enumerate(changes.items(), 1)}


class ReportCase(PartCase):
    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        cls.built.analysis()

    def setUp(self):
        with self.built.store.session() as session:
            for row in session.scalars(select(GroundTruthCorrection).order_by(GroundTruthCorrection.id.desc())):
                session.delete(row)
                session.flush()

    def start(self, *rounds):
        # Without rounds on this map, the recording still shows another one.
        self.game, *_others = save_rounds(self.built, ("Ascent", rounds), *(() if rounds else [("Bind", [round_(1)])]))

    def say(self, key, change):
        return self.correct(self.game, key, change)

    def round(self, number=1):
        return next(row for row in self.part()["rounds"] if row["round_number"] == number)

    def saved(self):
        with self.built.store.session() as session:
            return [row.replacement_json for row in session.scalars(select(GroundTruthCorrection).order_by(GroundTruthCorrection.id))]


class CorrectedReportTests(ReportCase):
    def test_a_correction_is_shown_beside_the_reading_and_goes_when_it_is_taken_back(self):
        self.start(round_(1, None, None, first_kill(ACE), notices=(("winner_not_shown", "its winner is unknown"),)),
                   round_(2, "them", kills=first_kill(ACE)))
        before = self.part()
        kill, own = self.key(1, 0), self.key(1)
        self.say(own, {"winner": "opponent"})
        self.say(own, {"side": "defense"})
        self.say(kill, {"killer": SECOND})
        now = self.round()
        self.assertEqual((now["winner"], now["side"], now["read"]), ("opponent", "defense", {"winner": None, "side": None}))
        self.assertEqual(now["unknowns"], [])
        self.assertEqual((now["kills"][0]["killer"], now["kills"][0]["read"]["killer"]), (SECOND, ACE))
        self.assertEqual((now["key"], now["kills"][0]["key"]), (own, kill))
        self.assertEqual([row["corrected"] for row in self.part()["rounds"]], [True, False])
        self.say(own, {"side": None})
        self.assertEqual((self.round()["winner"], self.round()["side"]), ("opponent", None))
        self.say(own, None)
        self.say(kill, None)
        self.assertEqual(self.part(), before)
        self.assertIsNone(self.say(kill, None)["id"])
        self.assertEqual(len(self.saved()), 6)

    def test_a_rejected_kill_stays_listed_so_that_it_can_be_taken_back(self):
        self.start(round_(1, kills=((3, ACE, THEIRS), (6, SECOND, OPPONENT[1]))))
        before, key = self.part(), self.key(1, 0)
        self.say(key, {"rejected": True})
        now = self.round()
        self.assertEqual([kill["killer"] for kill in now["kills"]], [SECOND])
        self.assertEqual([(row["key"], row["killer"]) for row in now["rejected_kills"]], [(key, ACE)])
        self.start(round_(1, kills=((6, SECOND, OPPONENT[1]),)))
        self.assertEqual([(row["key"], row["killer"]) for row in self.round()["rejected_kills"]], [(key, ACE)])
        self.start(round_(1, kills=((3, ACE, THEIRS), (6, SECOND, OPPONENT[1]))))
        self.say(key, {"rejected": None})
        self.assertEqual(self.part(), before)

    def test_a_confirmation_lapses_when_the_round_shows_something_else(self):
        gap = {"gaps": (("view_interrupted", 1.5, 2.5),)}
        kills = ((3, ACE, THEIRS), (6, SECOND, OPPONENT[1]))
        self.start(round_(1, kills=kills, **gap))
        self.assertTrue(self.round()["partly_read"])
        self.say(self.key(1), {"complete": True, "side": "defense"})
        now = self.round()
        self.assertEqual((now["reviewed"], now["partly_read"], now["unknowns"]), (True, False, []))
        for name, again, holds in (
                ("the same", round_(1, kills=kills), True),
                ("a little later", round_(1, kills=((3.3, ACE, THEIRS), (6.2, SECOND, OPPONENT[1]))), True),
                ("another winner", round_(1, "them", kills=kills), False),
                ("another killer", round_(1, kills=((3, THIRD, THEIRS), (6, SECOND, OPPONENT[1]))), False),
                ("one more kill", round_(1, kills=(*kills, (7.9, ACE, OPPONENT[2]))), False),
                ("one kill less", round_(1, kills=kills[:1]), False)):
            with self.subTest(name):
                self.start(again)
                part = self.part()
                self.assertEqual(part["rounds"][0]["reviewed"], holds)
                self.assertEqual(part["rounds"][0]["side"], "defense")
                self.assertEqual("no longer used" in " ".join(part["unknowns"]), not holds)
                self.assertEqual([row["key"] for row in part.get("corrections_to_check", ())],
                                 [] if holds else [part["rounds"][0]["key"]])

    def test_a_correction_without_its_round_is_named_and_can_still_be_taken_back(self):
        self.start(round_(1, kills=first_kill(ACE)), round_(2, kills=first_kill(ACE)))
        key, lost = self.key(2), self.key(2, 0)
        self.say(key, {"winner": "opponent"})
        self.say(lost, {"killer": SECOND})
        for name, rounds in (("one round less", (round_(1, kills=first_kill(ACE)),)), ("no rounds", ())):
            with self.subTest(name):
                self.start(*rounds)
                part = self.part()
                self.assertEqual({row["key"] for row in part["corrections_to_check"]}, {key, lost})
                self.assertEqual(sum("no longer reads a round there" in text for text in part["unknowns"]), 2)
        self.say(key, None)
        self.say(lost, None)
        self.assertNotIn("corrections_to_check", self.part())


    def test_the_report_says_when_a_corrected_kill_is_gone_or_can_be_another_one(self):
        kills = lambda *more: round_(1, kills=((3, ACE, THEIRS), *more))
        for name, before, again, said in (
                ("the same", kills(), kills(), None),
                ("gone", kills(), round_(1, kills=((7, ACE, OPPONENT[1]),)), "no longer reads the kill"),
                ("another killer", kills(), round_(1, kills=((3.2, SECOND, THEIRS),)), "reads other names there"),
                ("one more beside it", kills(), kills((3.9, SECOND, OPPONENT[1])), "reads other names there"),
                ("one less beside it", kills((3.9, SECOND, OPPONENT[1])), kills(), "no longer fits one kill")):
            with self.subTest(name):
                self.setUp()
                self.start(before)
                key = self.key(1, 0)
                self.say(key, {"killer": THIRD})
                self.start(again)
                to_check = self.part().get("corrections_to_check", [])
                self.assertEqual([row["key"] for row in to_check], [key] if said else [])
                self.assertIn(said or "", " ".join(self.part()["unknowns"]))
                if said and "fits" not in said:  # Said once more, it is about what the app reads now.
                    self.say(key, {"killer": THIRD})
                    self.assertNotIn("corrections_to_check", self.part())
                    self.assertIn(THIRD, [kill["killer"] for kill in self.round()["kills"]])


class RefusedTests(ReportCase):
    def test_nothing_is_saved_for_a_change_that_makes_no_sense(self):
        self.start(round_(1, kills=((3, ACE, THEIRS), (6, SECOND, OPPONENT[1]))))
        own, kill = self.key(1), self.key(1, 0)
        added = {"killer": THIRD, "victim": OPPONENT[2], **US}
        for key, change in (
                (own, {}), (own, {"killer": ACE}), (own, {"complete": False}), (own, {"side": "left"}), (own, {"winner": ["us"]}),
                (kill, {"winner": "opponent"}), (kill, {"killer": " "}), (kill, {"killer": "x" * 65}), (kill, {"killer_role": "us"}),
                ("kill:4500:", {"killer": THIRD}), ("kill:4500:", {"rejected": True}), ("kill:4500:Somebody", added),
                ("kill:4000:", {**added, "victim": THEIRS.upper()}), ("kill:99999999:", added), ("kill:4500", added)):
            with self.subTest(key=key, change=change), self.assertRaisesRegex(ValueError, r"^[A-Z].*\.$"):
                self.say(key, change)
        self.assertEqual(self.saved(), [])

    def test_a_missed_kill_is_not_saved_without_a_clip(self):
        self.start(round_(1, kills=first_kill(ACE)))
        change = {"killer": THIRD, "victim": OPPONENT[2], **US}
        with mock.patch.object(workflow, "regenerate_clip", side_effect=ClipRefused("no picture")):
            with self.assertRaisesRegex(ValueError, "^No clip of this kill"):
                self.say("kill:5500:", change)
        self.assertEqual(self.saved(), [])
        self.say("kill:5500:", change)
        self.assertEqual([kill["killer"] for kill in self.round()["kills"]], [ACE, THIRD])

    def test_a_page_never_replaces_or_confirms_what_it_did_not_show(self):
        self.start(round_(1, kills=first_kill(ACE)))
        own, kill, state = self.key(1), self.key(1, 0), self.round()["state"]
        main = _main()

        def send(key, change, author="Ana", **sent):
            answer = client.post("/workflow/readings/corrections", json={
                "map_game_id": self.game, "key": key, "change": change, "author": author, "reason": "Seen.", **sent})
            return answer.status_code, answer.json().get("detail", "")

        with mock.patch.object(main, "workflow", self.built.service()), TestClient(main.app, base_url="http://127.0.0.1") as client:
            self.assertEqual(send(kill, {"killer": SECOND}, saw=state)[0], 200)
            for sent in ({"saw": state}, {}):
                status, detail = send(kill, {"killer": THIRD}, "Ben", **sent)
                self.assertEqual(status, 400)
                self.assertRegex(detail, f"^Ana already corrected this: killer {SECOND}")
            self.assertEqual(send("kill:5500:", {"killer": THIRD, "victim": OPPONENT[1], **US}, saw=self.round()["state"])[0], 200)
            for key, change in (("kill:5500:", {"killer": ACE}), (kill, {"killer_role": "us"})):
                # A coach is not on either team, so both have their own name.
                self.assertRegex(send(key, change, saw=self.round()["state"] if key == kill else None)[1], "FNATIC.*Movistar KOI")
            self.assertEqual(send("kill:5500:", None, saw=self.round()["state"])[0], 200)
            self.assertEqual(send(own, {"complete": True}, saw=state)[0], 400)
            self.assertEqual(send(own, {"complete": True})[0], 400)
            self.assertEqual(send(own, {"complete": True}, saw=self.round()["state"])[0], 200)
            self.assertEqual(send(kill, None, saw=self.round()["state"])[0], 200)
            # A correction that lost its round is named by itself.
            self.start()
            state, = [row["state"] for row in self.part()["corrections_to_check"]]
            self.assertEqual(send(own, None)[0], 400)
            self.assertEqual(send(own, None, saw=state)[0], 200)
            for headers, status in (({"host": "example.org"}, 403), ({"content-type": "text/plain"}, 415)):
                self.assertEqual(client.post("/workflow/readings/corrections", content="{}", headers=headers).status_code, status)

    def test_a_page_can_take_back_a_rejected_kill_and_correct_later_rounds(self):
        self.start(round_(1, kills=((3, ACE, THEIRS), (6, SECOND, OPPONENT[1]))), round_(2, kills=first_kill(ACE)))
        before, key, later = self.part(), self.key(1, 0), self.key(2, 0)
        say = lambda key, change, number: self.built.service().correct_reading(
            map_game_id=self.game, key=key, change=change, author="Ana", reason="Seen.", saw=self.round(number)["state"], from_page=True)
        say(key, {"rejected": True}, 1)
        say(later, {"killer": THIRD}, 2)
        say(later, None, 2)
        say(key, None, 1)
        self.assertEqual(self.part(), before)

    def test_a_name_that_no_page_can_show_is_refused(self):
        self.start(round_(1, kills=first_kill(ACE)))
        for name in ("\ud800", "A\x00", "A\nB"):
            with self.subTest(repr(name)), self.assertRaisesRegex(ValueError, "name"):
                self.say(self.key(1, 0), {"killer": name})

    def test_a_second_kill_of_one_victim_in_a_round_is_named(self):
        self.start(round_(1, kills=first_kill(ACE)))
        self.say("kill:5500:", {"killer": THIRD, "victim": THEIRS, **US})
        self.assertIn("the same kill", self.part()["corrections_to_check"][0]["text"])

        # Saved once more, both are right. Another one that a new analysis reads is named again.
        self.say("kill:5500:", {"killer": THIRD})
        self.assertNotIn("corrections_to_check", self.part())
        self.start(round_(1, kills=(*first_kill(ACE), (7.5, SECOND, OPPONENT[3]))))
        self.assertEqual(len(self.part()["corrections_to_check"]), 1)

    def test_taking_back_what_nobody_said_saves_nothing(self):
        self.start(round_(1, kills=first_kill(ACE)))
        own, kill = self.key(1), self.key(1, 0)
        for key, change in ((own, None), (own, {"winner": None}), (kill, {"killer": None}), (kill, {"rejected": None}),
                            ("kill:5500:", {"killer": None})):
            with self.subTest(key=key, change=change):
                self.assertEqual(self.say(key, change), {"id": None})
        self.say(own, {"winner": "opponent"})
        self.assertEqual(self.say(own, {"side": None}), {"id": None})
        with self.assertRaises(ValueError):
            self.say(own, {"color": None})
        self.assertEqual(len(self.saved()), 1)

    def test_no_request_is_answered_with_a_server_error(self):
        self.start(round_(1, kills=first_kill(ACE)))
        kill, main = self.key(1, 0), _main()
        good = {"map_game_id": self.game, "key": kill, "change": {"killer": SECOND}, "author": "Ana", "reason": "Seen."}
        old = {"correction_kind": "map_revision", "map_game_id": self.game, "target_id": self.game,
               "replacement": {"official_map": "Bind"}, "author": "Ana", "reason": "Seen."}
        half, deep = "\ud800", []
        for _ in range(50):
            deep = [deep]
        with mock.patch.object(main, "workflow", self.built.service()), TestClient(
                main.app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
            for path, body, changes in (
                    ("readings", good, ({"map_game_id": 2**70}, {"map_game_id": str(2**70)}, {"author": half}, {"reason": half},
                                        {"key": half}, {"saw": half}, {"change": {"killer": half}}, {"change": {half: 1}},
                                        {"change": {"killer": deep}}, {"change": {"killer": float("nan")}}, {"author": "A" * 201},
                                        {"reason": "A" * 4_001}, {"key": "kill:\u0663\u0660\u0660\u0660:"})),
                    ("review", old, ({"map_game_id": 2**70}, {"target_id": str(2**70)}, {"supersedes_id": 2**70}, {"reason": half},
                                     {"author": half}, {"replacement": {"official_map": half}}, {"replacement": {"official_map": deep}}))):
                for change in changes:
                    with self.subTest(path, change=ascii(change)[:60]):
                        answer = client.post(f"/workflow/{path}/corrections", content=json.dumps({**body, **change}),
                                             headers={"content-type": "application/json"})
                        self.assertIn(answer.status_code, (400, 422), answer.text)
            self.assertEqual(client.get("/workflow/review", params={"map_game_id": 2**70}).status_code, 422)
        self.assertEqual(self.saved(), [])

    def test_a_reading_that_now_says_what_the_person_said_asks_nothing(self):
        self.start(round_(1, kills=first_kill(ACE)))
        self.say(self.key(1, 0), {"killer": SECOND})
        self.start(round_(1, kills=first_kill(SECOND)))
        self.assertNotIn("corrections_to_check", self.part())

    def test_a_confirmation_lapses_when_only_the_team_of_a_kill_is_read_differently(self):
        self.start(round_(1, kills=first_kill(ACE)))
        self.say(self.key(1, 0), {"killer_role": "target_team"})
        self.say(self.key(1), {"complete": True})
        self.say(self.key(1, 0), {"killer_role": "opponent"})
        self.assertFalse(self.round()["reviewed"])

    def test_a_change_made_on_readings_that_were_replaced_meanwhile_is_worked_out_again(self):
        self.start(round_(1, kills=first_kill(ACE)))
        kill, real, later = self.key(1, 0), self.built.store.apply_correction, [round_(1, kills=((3.4, SECOND, THEIRS),))]

        def slower(**values):
            if later:
                self.start(later.pop())
            return real(**values)

        with mock.patch.object(self.built.store, "apply_correction", slower):
            try:
                self.say(kill, {"killer": THIRD})
            except ValueError:
                return  # Refused is fine too: the person looks again.
        self.assertEqual(next(iter(self.saved()[0].values()))["read"]["killer"], SECOND)

    def test_a_change_saved_in_between_is_not_overwritten(self):
        self.start(round_(1, kills=first_kill(ACE)))
        own, kill = self.key(1), self.key(1, 0)
        store, service = self.built.store, self.built.service()
        real, other = store.apply_correction, [lambda: self.say(own, {"side": "defense"})]

        def slower(**values):
            if other:
                other.pop()()
            return real(**values)

        with mock.patch.object(store, "apply_correction", slower):
            service.correct_reading(map_game_id=self.game, key=own, change={"winner": "opponent"}, author="Ana", reason="Seen.")
        self.assertEqual((self.round()["winner"], self.round()["side"]), ("opponent", "defense"))
        self.assertEqual(self.key(1, 0), kill)


class OfficialRecordTests(PartCase):
    """The recording and its official record agree, apart from what a test changes."""

    def analyzed(self, **options):
        self.built = built = self.enterContext(setup(**options))
        batch = built.run()
        self.assertEqual(batch["status"], "completed", batch["error"])
        built.window = batch["meta_window_id"]
        return built

    def change(self, key, change):
        row = self.part()["rounds"][0]
        return self.built.service().correct_reading(
            map_game_id=int(row["map_game_id"]), key=key, change=change, author="Ana", reason="Seen.", from_page=True, saw=row["state"])

    def test_the_record_is_held_against_what_the_person_said(self):
        pairs = list(zip(TARGET, OPPONENT))
        self.analyzed(kills=[[(TARGET[2], OPPONENT[0])], [pairs[1]]])
        first = lambda: self.part()["rounds"][0]
        read = first()
        self.assertEqual(len(read["official"]["differences"]), 2)
        self.assertTrue(all("the app counted" in text for text in read["official"]["differences"]), read["official"])
        whole = lambda: self.part()["official_record"][0]["text"]
        self.assertIn("Round 1 differs", whole())
        kill = read["kills"][0]["key"]
        self.change(kill, {"killer": TARGET[3]})
        said = " ".join(first()["official"]["differences"])
        self.assertIn("with the corrections it is 1 kill", said)
        self.assertNotIn("the app counted", said)
        self.change(kill, {"killer": TARGET[2]})
        self.assertEqual(first()["official"]["differences"], [])
        self.assertEqual(first()["kills"][0]["read"]["killer"], TARGET[0])
        self.assertIn("2 of", whole())
        self.assertNotIn("differs", whole())
        winner, own = read["winner"], read["key"]
        self.change(own, {"winner": "opponent" if winner == "target_team" else "target_team"})
        self.assertTrue(first()["official"]["differences"][0].startswith("A person says that "), first()["official"])
        self.change(own, None)
        self.change(kill, None)
        self.assertEqual(first(), read)

    def test_a_confirmed_round_counts_with_the_winner_shown_also_without_its_match(self):
        built = self.analyzed()
        saved = built.root / "official" / "matches" / f"{built.digest}.json"
        value = json.loads(saved.read_text())
        value["record"]["rounds"][0]["winner"] = 1 - value["record"]["rounds"][0]["winner"]
        saved.write_text(json.dumps(value))
        built.run()
        row = self.part()["rounds"][0]
        self.assertTrue(row["official"]["differences"])
        counted = lambda: [each["round_number"] for name in ("rounds", "against") for each in self.claim("rounds_won")[name]]
        won = lambda: 1 in [each["round_number"] for each in self.claim("rounds_won")["rounds"]]
        self.assertNotEqual(won(), row["winner"] == "target_team")
        self.change(row["key"], {"complete": True})
        self.assertEqual(won(), row["winner"] == "target_team")
        saved.unlink()
        self.assertIn(1, counted())
        self.assertEqual(won(), row["winner"] == "target_team")
        self.assertTrue(self.part()["rounds"][0]["reviewed"])


class SavedReportTests(TwoMaps):
    def test_a_correction_of_a_reading_rebuilds_and_hides_nothing(self):
        """Also on a map that already has a correction, after which its saved report was rebuilt."""

        self.correct_ascent()
        service, main = self.built.service(), _main()
        stages = lambda: [(row.id, row.stage_key, row.status, row.stale) for row in self.stages()]
        before, report = stages(), self.report()
        row = next(row for row in report["machine_read_rounds"]["rounds"] if row["map_game_id"] == str(self.ascent))
        with mock.patch.object(main, "workflow", service), TestClient(main.app, base_url="http://127.0.0.1") as client:
            answer = client.post("/workflow/readings/corrections", json={
                "map_game_id": self.ascent, "key": row["key"], "change": {"side": "defense" if row["side"] == "attack" else "attack"},
                "author": "Ana", "reason": "Seen.", "saw": row["state"]})
            self.assertEqual(answer.status_code, 200, answer.text)
            refused = client.post("/workflow/review/corrections", json={
                "correction_kind": "reading", "map_game_id": self.ascent, "target_id": self.ascent,
                "replacement": {row["key"]: {"side": "attack"}}, "author": "Ana", "reason": "Seen."})
            self.assertEqual(refused.status_code, 400)
        self.assertEqual(stages(), before)
        now = self.report()
        self.assertEqual({name for name in now if now[name] != report[name]}, {"machine_read_rounds"})
        self.assertNotEqual(row["side"], next(
            each for each in now["machine_read_rounds"]["rounds"] if each["key"] == row["key"]
            and each["map_game_id"] == row["map_game_id"])["side"])

    def stages(self):
        with self.built.store.session() as session:
            return list(session.scalars(select(StageRun).order_by(StageRun.id)))


class NewerReaderTests(TwoMaps):
    def test_a_moved_recording_is_read_from_the_copy_of_the_app(self):
        kill = next(row for row in self.report()["machine_read_rounds"]["rounds"] if row["map_game_id"] == str(self.ascent))["kills"][0]
        service = self.built.service()
        service.correct_reading(map_game_id=self.ascent, key=kill["key"], change={"killer": THIRD}, author="Ana", reason="Seen.")
        moved = self.built.source.with_name("moved.mp4")
        for name, place in (("moved", lambda: None), ("another file in its place", lambda: self.built.source.write_bytes(b"other"))):
            with self.subTest(name), self.version(2, OTHER_READER):
                self.built.source.replace(moved)
                try:
                    place()
                    batch = service.read_again(self.ascent)
                    service.run_batch(batch["id"])
                    source, = service.batch(batch["id"])["sources"]
                finally:
                    moved.replace(self.built.source)
                self.assertEqual((source["status"], source["error"], source["source"]), ("completed", None, str(self.built.source.resolve())))
                self.assertNotIn("kept_maps", self.published()[1])
        copy = service._source_artifact_path(self.built.digest)
        self.built.source.replace(moved)
        copy.unlink()
        with self.version(3):
            self.assertEqual(self.report()["machine_read_rounds"]["read_again"], [])
        with self.assertRaises(ValueError) as refused:
            service.read_again(self.ascent)
        self.assertRegex(str(refused.exception), r"^The recording is no longer where it was[^/]*\.$")

    def test_a_corrected_map_is_read_again_only_when_a_person_asks_and_keeps_its_corrections(self):
        service = self.built.service()
        own = lambda: next(row for row in self.report()["machine_read_rounds"]["rounds"]
                           if row["map_game_id"] == str(self.ascent))
        service.correct_reading(map_game_id=self.ascent, key=own()["kills"][0]["key"], change={"killer": THIRD}, author="Ana",
                                reason="Seen.")
        saved = self.readings(self.ascent)
        offered = lambda: self.report()["machine_read_rounds"]["read_again"]
        self.assertEqual(offered(), [])
        with self.version(2, OTHER_READER):
            for _run in range(2):
                # Offered at once, and still after a run that kept the map.
                self.assertEqual(offered(), [{"map_game_id": str(self.ascent), "map_label": "Ascent"}])
                self.assertIsNone(self.analyze()["error"])
                self.assertEqual(self.readings(self.ascent), saved)
                self.assertEqual(self.published()[1]["kept_maps"], {str(self.ascent): 1})
            batch = self.built.service().read_again(self.ascent)
            self.built.service().run_batch(batch["id"])
            source, = self.built.service().batch(batch["id"])["sources"]
            self.assertEqual((source["status"], source["error"]), ("completed", None))
            self.assertNotEqual(self.readings(self.ascent), saved)
            self.assertNotIn("kept_maps", self.published()[1])
            self.assertEqual(offered(), [])
            self.assertEqual(own()["kills"][0]["killer"], THIRD)
            self.assertTrue(source["result"]["analysis"]["machine_read_rounds"])

    def test_a_map_with_another_correction_is_not_read_again(self):
        kill = next(row for row in self.report()["machine_read_rounds"]["rounds"] if row["map_game_id"] == str(self.ascent))["kills"][0]
        self.built.service().correct_reading(
            map_game_id=self.ascent, key=kill["key"], change={"killer": THIRD}, author="Ana", reason="Seen.")
        self.correct_ascent()
        with self.version(2):
            self.assertEqual(self.report()["machine_read_rounds"]["read_again"], [])
        with self.assertRaisesRegex(ValueError, "cannot be read again"):
            self.built.service().read_again(self.ascent)


if __name__ == "__main__":
    unittest.main()
