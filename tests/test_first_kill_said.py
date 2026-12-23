"""Which kill of a round came first, as a person says it where the time of a kill can be late."""
from __future__ import annotations

import unittest

from backend.later_match import change_teams
from tests.generated import check_seeds, main
from tests.parts import OPPONENT, TARGET, round_
from tests.test_round_corrections import ReportCase
from tests.test_round_facts import FactCase, gap, kill, notice, read, row
from tests.test_round_findings import everything, report
from wayfinder import round_facts as facts
from wayfinder.extraction.killfeed_onset import LOOK_BACK_MS
from wayfinder.extraction.vision import moment_text
from wayfinder.notices import NoticeKind
from wayfinder.round_corrections import changes_for
from wayfinder.round_facts import one_per_round

LATE = (("kill_time_late", "these times can be up to 5 seconds late."),)
CONFIRMED = {"person": {"complete": True}}


def late(*seconds):
    return notice(NoticeKind.KILL_TIME_LATE, "up to 5 seconds late: " + ", ".join(moment_text(int(second * 1000)) for second in seconds))


class FirstKillSaidTests(FactCase):
    early, second, third = kill(30, "A", "v"), kill(33, "w", "B"), kill(50, "A", "x")

    def asked(self, *kills, said=(), **changes):
        fact, = read(row(kills=kills, **changes), said=said)
        return fact, [key.split(":")[2] for key in fact.can_be_first if fact.asks_first]

    def test_it_is_asked_only_where_an_answer_settles_it(self):
        three, unread = (self.early, self.second, self.third), notice(NoticeKind.ROW_UNREAD)
        for name, said, changes, expected in (
                ("confirmed, and the second can have been first", [late(33)], CONFIRMED, ["v", "B"]),
                ("nothing else is open", [late(33)], {}, ["v", "B"]),
                ("all three are late, and one is too far away", [late(30, 33, 50)], CONFIRMED, ["v", "B"]),
                ("a kill line could not be read either", [late(33), unread], {}, []),
                ("a person says that no kill is missing", [late(33), unread], CONFIRMED, ["v", "B"]),
                ("exactly as late as a time can be", [late(35)], {**CONFIRMED, "kills": (self.early, kill(35, "w", "B"))}, ["v", "B"]),
                ("a tenth of a second more", [late(35.1)], {**CONFIRMED, "kills": (self.early, kill(35.1, "w", "B"))}, []),
                ("only the last one is late", [late(50)], CONFIRMED, []),
                ("no time is late", [], CONFIRMED, [])):
            with self.subTest(name):
                self.assertEqual(self.asked(*changes.pop("kills", three), said=said, **changes)[1], expected)
        nameless = [kill(30, None, "v"), kill(33, None, "B")]
        self.assertEqual(self.asked(*nameless, said=[late(33)], **CONFIRMED)[1], [])

    def test_a_late_kill_read_after_the_end_can_have_been_the_first(self):
        after_the_end = (kill(60.5, "A", "v"), kill(62.7, "w", "B"))
        self.assertEqual(self.asked(*after_the_end, said=[late(60.5, 62.7)], **CONFIRMED)[1], ["v", "B"])
        fact, _asked = self.asked(*after_the_end, said=[late(60.5, 62.7)], first=after_the_end[1]["id"], **CONFIRMED)
        self.assert_first(fact, "w")
        fact, _asked = self.asked(*after_the_end, said=[late(62.7)], first=after_the_end[0]["id"], **CONFIRMED)
        self.assert_first(fact, facts.AFTER_THE_END)

    def test_the_answer_settles_the_first_kill_and_no_time(self):
        kills = (self.early, self.second, self.third)
        for changes in ({}, CONFIRMED):
            for first, name in ((self.early, "A"), (self.second, "w")):
                with self.subTest(name, confirmed=bool(changes)):
                    before, _keys = self.asked(*kills, said=[late(33)], **changes)
                    fact, asked = self.asked(*kills, said=[late(33)], first=first["id"], **changes)
                    self.assert_first(fact, name)
                    self.assertEqual((asked, fact.first_in_doubt, "first_kill" in fact.by_person), ([], False, True))
                    self.assertEqual((fact.kills, fact.kills_known_until_ms), (before.kills, before.kills_known_until_ms))

    def test_a_finding_counts_the_answer_and_never_a_late_time(self):
        said_first = [self.early] * 5 + [self.second] * 3
        rounds = [row(number=number, kills=(self.early, self.second), first=first["id"], **CONFIRMED)
                  for number, first in enumerate(said_first, 1)]
        found = report(read(*rounds, said=[notice(NoticeKind.KILL_TIME_LATE, late(33).body, number) for number in range(1, 9)]))
        lines = {line["kind"]: line for line in everything(found) if line["side"] in (None, "attack") and line["player"] is None}
        self.assertEqual((lines["first_kill"]["count"], lines["first_kill"]["out_of"]), (5, 8))
        # How early the first kill came is known only where its own time is exact.
        self.assertEqual({lines[name]["out_of"] for name in ("first_kill_early", "first_kill_late") if name in lines}, {5})

    def test_an_answer_that_the_times_or_a_missing_kill_contradict_is_not_used(self):
        fact, _asked = self.asked(self.early, self.second, first=self.second["id"], **CONFIRMED)
        self.assert_first(fact, "A")
        self.assertTrue(fact.first_in_doubt)
        hidden = {"gaps": [gap(NoticeKind.VIEW_INTERRUPTED, 20, 21)]}
        fact, _asked = self.asked(self.early, self.second, said=[late(33)], first=self.second["id"], **hidden)
        self.assert_first(fact, facts.HIDDEN_PLAY)
        # A later gap says nothing against it.
        fact, _asked = self.asked(self.early, self.second, said=[late(33)], first=self.second["id"],
                                  gaps=[gap(NoticeKind.VIEW_INTERRUPTED, 40, 41)])
        self.assert_first(fact, "w")

    def test_of_two_recordings_the_one_that_a_person_answered_counts(self):
        one, = read(row(kills=(self.early, self.second)), map_key="map")
        other, = read(row(kills=(self.early, self.second), first=self.second["id"], game="8"), said=[late(33)], map_key="map")
        for both in ([one, other], [other, one]):
            fact, = one_per_round(both)
            self.assert_first(fact, "w")


def the_kill_that_was_first_can_always_be_chosen(rng, log):
    """Kills at true times, some of them read late. Whoever saw the first one can say so, and then it is the first one."""

    true = sorted(rng.sample(range(12_000, 58_000, 100), rng.randint(2, 6)))
    if rng.random() < 0.7:
        true = sorted({true[0], *(true[0] + rng.randrange(100, 6_000, 100) for _more in true[1:])})
    names = [("A", "v"), ("w", "B"), ("C", "x"), ("y", "D"), ("E", "z"), ("v", "A")]
    rng.shuffle(names)
    shown, doubted = [], []
    for at, pair in zip(true, names):
        behind = rng.choice((0, 0, rng.randrange(0, LOOK_BACK_MS + 100, 100)))
        shown.append(kill((at + behind) / 1000, *pair))
        doubted += [(at + behind) / 1000] if behind or rng.random() < 0.2 else []
    log(f"true {true}, shown {[one['id'] for one in shown]}, doubted {doubted}")
    said = [late(*doubted)] if doubted else []
    before, = read(row(kills=shown, **CONFIRMED), said=said)
    if "first_kill" not in before.unknown:
        assert before.first_kill.id == shown[0]["id"], "the wrong kill counts as the first one"
        return
    if before.unknown["first_kill"] != facts.LATE_CONFIRMED:
        return
    assert shown[0]["id"] in {one.id for one in before.kills if one.key in before.can_be_first}, "it cannot be chosen"
    after, = read(row(kills=shown, first=shown[0]["id"], **CONFIRMED), said=said)
    assert after.first_kill.id == shown[0]["id"]


class GeneratedOrderTests(unittest.TestCase):
    def test_the_kill_that_was_first_can_always_be_chosen(self):
        check_seeds(the_kill_that_was_first_can_always_be_chosen, range(400))


class SavedAnswerTests(ReportCase):
    kills = ((3, TARGET[0], OPPONENT[0]), (4, OPPONENT[1], TARGET[1]), (7.9, TARGET[2], OPPONENT[2]))

    def show(self, kills=kills, notices=LATE):
        self.start(round_(1, kills=kills, notices=notices), round_(2, kills=self.kills[:1]))

    def answer(self, place=1, **more):
        self.say(self.round()["key"], {"first": self.round()["kills"][place]["key"], **more})

    def first_kills(self):
        return {claim["player"]: self.counted(claim)[2] for claim in self.claims("first_kills") if claim["player"]}

    def test_the_answer_is_saved_shown_counted_and_taken_back(self):
        self.show()
        before = self.part()
        keys = [kill["key"] for kill in self.round()["kills"]]
        self.assertEqual((self.round()["can_be_first"], self.round()["asks_first"], self.round()["first_said"]), (keys, True, None))
        self.assertEqual(self.first_kills(), {TARGET[0]: [2]})
        self.answer(0)
        self.assertEqual((self.round()["asks_first"], self.round()["first_said"], self.round()["corrected"]), (False, keys[0], True))
        self.assertEqual(self.first_kills(), {TARGET[0]: [1, 2]})
        self.answer(1)
        self.assertEqual(self.first_kills(), {TARGET[0]: [2]})
        self.assertNotIn(1, [row["round_number"] for claim in self.claims("first_kills") for row in claim["left_out"]])
        # A finding knows whose first kill it was, and does not take its late time for exact.
        self.assertEqual(self.round()["kills"], before["rounds"][0]["kills"])
        # What else is said about the round leaves the answer alone, and the other way round.
        self.say(self.round()["key"], {"winner": "opponent"})
        self.assertEqual((self.round()["winner"], self.round()["first_said"]), ("opponent", keys[1]))
        self.say(self.round()["key"], {"complete": True})
        self.say(self.round()["key"], {"first": None})
        self.assertEqual((self.round()["reviewed"], self.round()["asks_first"]), (True, True))
        self.answer(0)
        self.assertEqual((self.round()["reviewed"], self.round()["first_said"]), (True, keys[0]))
        self.say(self.round()["key"], None)
        self.assertEqual(self.part(), before)

    def test_only_a_kill_that_can_have_been_first_is_taken(self):
        kills = (*self.kills[:2], (8.5, TARGET[2], OPPONENT[2]))
        self.show(kills)
        key = self.round()["key"]
        for value in ("kill:1:nobody", self.round()["kills"][2]["key"]):
            with self.subTest(value), self.assertRaisesRegex(ValueError, "cannot have been the first one"):
                self.say(key, {"first": value})
        for value in ("", 3, True, "x" * 257, {"kill": 1}):
            with self.subTest(value), self.assertRaisesRegex(ValueError, "Say which kill"):
                self.say(key, {"first": value})
        self.assertEqual(self.saved(), [])
        # With exact times only the first one that was read can be it, as the page has it.
        self.show(kills, ())
        with self.assertRaisesRegex(ValueError, "cannot have been the first one"):
            self.say(key, {"first": self.round()["kills"][1]["key"]})

    def test_a_page_answers_only_for_the_round_that_it_shows(self):
        self.show()
        seen = self.round()
        self.say(seen["kills"][0]["key"], {"killer": TARGET[4]})
        with self.assertRaisesRegex(ValueError, "changed since the page was opened"):
            self.built.service().correct_reading(
                map_game_id=self.game, key=seen["key"], change={"first": seen["kills"][1]["key"]}, author="analyst", reason="Seen.",
                saw=seen["state"], from_page=True)

    def test_a_new_reading_keeps_the_answer_or_asks_for_it_again(self):
        first, second, _last = self.kills
        near = ((3.4, *first[1:]), (4.9, *second[1:]))
        for name, kills, notices, kept in (
                ("moved a little", near, LATE, True),
                ("in the other order", ((4.2, *first[1:]), (3.9, *second[1:])), LATE, True),
                ("a later kill is new", (*near, (8.6, TARGET[3], OPPONENT[3])), LATE, True),
                ("another kill can have been first", (*near, (5, TARGET[3], OPPONENT[3])), LATE, False),
                ("another name", (near[0], (4.9, OPPONENT[3], TARGET[1])), LATE, False),
                ("another victim", (near[0], (4.9, second[1], TARGET[3])), LATE, False),
                ("one of them is gone", near[:1], LATE, False),
                ("the times are exact now, and say something else", near, (), False)):
            with self.subTest(name):
                self.setUp()
                self.show(self.kills[:2])
                self.answer(1)
                self.show(kills, notices)
                found, part = self.round(), self.part()
                self.assertEqual(found["first_said"] is not None, kept)
                if kept:
                    self.assertTrue(found["first_said"].endswith(second[2]))
                    self.assertNotIn("corrections_to_check", part)
                    continue
                item, = part["corrections_to_check"]
                self.assertEqual((item["about"], item["key"]), ("first", found["key"]))
                self.assertIn("which kill came first, is no longer used", item["text"])
                self.assertIn(f"Ascent: {item['text']}", part["unknowns"])
                # It does not stand in the way of another answer, and can be taken back.
                self.say(found["key"], {"winner": "opponent"})
                self.say(found["key"], {"first": None})
                self.assertNotIn("corrections_to_check", self.part())

    def test_what_is_not_used_is_named_when_a_person_caused_it(self):
        for name, change in (("another killer", {"killer": TARGET[4]}), ("rejected", {"rejected": True})):
            for confirmed in (False, True):
                with self.subTest(name, confirmed=confirmed):
                    self.setUp()
                    self.show()
                    self.answer(1, **({"complete": True} if confirmed else {}))
                    self.say(self.round()["kills"][0]["key"], change)
                    item, = self.part()["corrections_to_check"]
                    self.assertIn("which kill came first, is no longer used, because the round now shows", item["text"])
                    self.assertEqual(("no kill is missing" in item["text"], "about" in item), (confirmed, not confirmed))

    def test_a_lost_confirmation_and_an_answer_that_the_times_contradict_are_one_line(self):
        self.show()
        self.answer(1, complete=True)
        self.show(notices=())
        self.say(self.round()["key"], {"winner": "opponent"})
        item, = self.part()["corrections_to_check"]
        self.assertIn("no kill is missing, and which kill came first, is no longer used", item["text"])
        self.assertEqual(self.part()["unknowns"].count(f"Ascent: {item['text']}"), 1)

    def test_after_any_steps_everything_that_is_not_used_is_named_once(self):
        check_seeds(self.random_steps, range(12))

    def random_steps(self, rng, log):
        def reading():
            moved = [(at + rng.choice((0, 0, .4, .9)), *names) for at, *names in self.kills]
            if rng.random() < .3:
                moved[rng.randrange(3)] = (rng.choice((3.5, 5)), OPPONENT[3], TARGET[3])
            self.show(tuple(sorted(moved)), rng.choice((LATE, LATE, ())))

        self.setUp()
        self.show()
        for _step in range(8):
            shown = self.round()
            one = rng.choice(shown["kills"])["key"] if shown["kills"] else None
            kind = rng.choice(("answer", "answer", "confirm", "confirm", "both", "kill", "reject", "undo", "read", "read", "winner"))
            log(f"{kind} {one}")
            if kind == "read":
                reading()
                continue
            key, change = {"answer": (shown["key"], {"first": rng.choice(shown["can_be_first"] or [one])}),
                           "confirm": (shown["key"], {"complete": True}),
                           "both": (shown["key"], {"complete": True, "first": rng.choice(shown["can_be_first"] or [one])}),
                           "kill": (one, {"killer": rng.choice(TARGET)}), "reject": (one, {"rejected": True}),
                           "winner": (shown["key"], {"winner": rng.choice(("target_team", "opponent"))}),
                           "undo": (rng.choice((shown["key"], one)), None)}[kind]
            if key is None or change is not None and None in change.values():
                continue
            try:
                self.say(key, change)
            except ValueError as error:
                log(f"refused: {error}")
            with self.built.store.session() as session:
                saved = changes_for(session, self.game)
            part, shown = self.part(), self.round()
            texts = [row["text"] for row in part.get("corrections_to_check", ()) if row["key"] == shown["key"]]
            said = saved.get(shown["key"], {})
            assert len(texts) <= 1, texts
            named = " ".join(texts)
            assert all(f"Ascent: {text}" in part["unknowns"] for text in texts)
            assert ("which kill came first" in named) == (bool(said.get("first")) and not shown["first_said"]), (named, said)
            assert ("no kill is missing" in named) == (bool(said.get("complete")) and not shown["reviewed"]), (named, said)

    def test_the_answer_goes_along_when_the_other_team_is_the_scouted_one(self):
        self.show()
        self.answer(1)
        with self.built.store.session() as session:
            change_teams(session, self.game)
        kill_, others = self.saved()[-1][self.round()["key"]]["first"].values()
        self.assertEqual(kill_[1:], [OPPONENT[1], TARGET[1], "target_team", "opponent"])
        self.assertEqual({line[3] for line in others}, {"opponent"})


if __name__ == "__main__":
    main(the_kill_that_was_first_can_always_be_chosen)
