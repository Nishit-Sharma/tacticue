"""The side of a round whose own side could not be read, from the other rounds of its half."""
from __future__ import annotations

import random
import unittest
from unittest import mock

from backend.later_match import _analysis
from tests.generated import check_seeds, main
from tests.parts import TARGET, first_kill, round_
from tests.test_round_corrections import ReportCase
from tests.test_round_facts import gap, played, read, record, row
from wayfinder import round_facts as facts
from wayfinder.notices import NoticeKind
from wayfinder.round_corrections import with_side
from wayfinder.round_facts import one_per_round, with_sides_of_halves

A, D, OTHER = "attack", "defense", {"attack": "defense", "defense": "attack"}
SENTENCE = "The side is from the other rounds of this half."
ACE = TARGET[0]


def rounds(sides, first=1, **changes):
    """One saved round for each side, from this number on. None is a side that could not be read."""

    return [row(number=number, side=side, **changes) for number, side in enumerate(sides, first)]


def sides_of(found):
    return {fact.number: fact.side for fact in found}


class SideOfHalfTests(unittest.TestCase):
    def filled(self, *rows, **options):
        """The rounds that got their side from their half, with that side."""

        before = read(*rows, **options)
        after = with_sides_of_halves(before)
        self.assertEqual([fact.number for fact in after], [fact.number for fact in before])
        found = {}
        for old, new in zip(before, after):
            if old.side is None and new.side is not None:
                self.assertEqual((new.side_from, "side" in new.unknown), (facts.HALF, False))
                found[new.number] = new.side
            else:
                self.assertEqual(new, old)
        return found

    def test_a_side_is_filled_in_only_when_the_half_leaves_no_doubt(self):
        for name, rows, expected in (
                ("three others agree", rounds([A, A, A, None]), {4: A}),
                ("two alone can both be misreadings", rounds([A, A, None]), {}),
                ("two, and the other half was on the other side", [*rounds([A, A, None]), *rounds([D], first=13)], {3: A}),
                ("one alone can be a misreading", [*rounds([A, None]), *rounds([D, D, D], first=13)], {}),
                ("the other half says as much for as against", [*rounds([A, A, None]), *rounds([A, D], first=13)], {}),
                ("none is known", rounds([None, None]), {}),
                ("they disagree", rounds([A, A, A, D, None]), {}),
                ("the first half ends with round 12", rounds([A, A, A, None, None, None], first=9), {12: A}),
                ("the second half starts with round 13", rounds([None, None, D, D, D], first=12), {13: D}),
                ("both halves, each its own", [*rounds([A, A, None]), *rounds([D, D, None], first=13)], {3: A, 15: D}),
                ("both halves on one side", [*rounds([A, A, None]), *rounds([A, A, None], first=13)], {}),
                ("one round of the other half on the same side", [*rounds([A, A, None]), *rounds([A], first=13)], {}),
                ("one misreading in the other half", [*rounds([A, A, None]), *rounds([D, D, A, None], first=13)], {3: A}),
                ("overtime", rounds([A, A, None, None], first=25), {}),
                ("overtime says nothing about a half", [*rounds([A, A, A, None]), *rounds([A] * 4, first=25)], {4: A}),
        ):
            with self.subTest(name):
                self.assertEqual(self.filled(*rows), expected)

    def test_a_persons_word_and_the_record_are_enough_alone_and_come_first(self):
        said = lambda number, side: row(number=number, side=side, person={"side": None})
        confirmed = row(number=1, side=A, person={"complete": True}, confirmed={"winner": "us", "side": A})
        for name, rows, expected in (
                ("a person corrected one", [said(1, A), *rounds([None, None], first=2)], {2: A, 3: A}),
                ("a person confirmed one", [confirmed, *rounds([None], first=2)], {2: A}),
                ("a person confirmed the round itself while its side was unknown",
                 [*rounds([A, A, A]), row(number=4, side=None, person={"complete": True})], {}),
                ("a person and a reading disagree", [said(1, A), *rounds([D, D, None], first=2)], {}),
                ("a person says the same side for the other half",
                 [*rounds([A, A, None]), said(13, A), *rounds([D, D, D], first=14)], {}),
                ("a person settles the other half", [*rounds([A, A, None]), said(13, D), *rounds([A, A], first=14)], {3: A})):
            with self.subTest(name):
                self.assertEqual(self.filled(*rows), expected)
        # The record has the side of round 1 only. It is right about it, whatever was read.
        without = {**played(), "sides": [None, None]}
        self.assertEqual(self.filled(*rounds([D, None]), record=record(played(), without)), {2: A})

    def test_a_round_whose_number_or_correction_is_in_doubt_neither_gets_nor_gives_a_side(self):
        unclear = {"gaps": [gap("correction_unclear", 100, 101)]}
        never = row(number=3, winner=None, side=None, kills=(), gaps=[gap(NoticeKind.ROUND_NOT_SHOWN, 0, 99)])
        for name, rows, options in (
                ("two rounds have one number", [*rounds([A, A, None]), *rounds([None, A], first=3)], {}),
                ("a correction of it fits two rounds", [*rounds([A, A, A]), row(number=4, side=None, **unclear)], {}),
                ("the scoreboard never shows it", [*rounds([A, A]), *rounds([A], first=4), never], {}),
                ("the record does not have it", rounds([A, A, A, None]), {"record": record(played(), played(), played())}),
                ("twice the same number is no other reading", [row(number=1), row(number=1), row(number=2), row(number=3, side=None)], {})):
            with self.subTest(name):
                self.assertEqual(self.filled(*rows, **options), {})

    def test_a_doubtful_correction_of_a_kill_does_not_stop_the_side(self):
        of_a_kill = row(number=4, side=None, gaps=[gap("correction_unclear", 0, 100)])
        self.assertEqual(self.filled(*rounds([A, A, A]), of_a_kill), {4: A})

    def test_a_reading_that_is_not_believed_still_leaves_the_half_in_doubt(self):
        """Round 3 was read on defense, and differs from a record that is gone."""

        for side, differs, expected in ((D, True, {}), (A, True, {5: A}), (D, False, {})):
            with self.subTest(side, differs=differs):
                three = row(number=3, side=side, official={"differences": ["The score"], "unread": [], "winner": None} if differs else None)
                self.assertEqual(self.filled(*rounds([A, A]), three, *rounds([A, None], first=4)), expected)
        # It does not say which side the half was on.
        self.assertEqual(self.filled(*rounds([A, A]), row(number=3, side=A, official={"differences": ["The score"], "unread": []}),
                                     *rounds([None], first=4)), {})

    def test_maps_are_kept_apart_and_two_recordings_of_one_map_are_held_together(self):
        self.assertEqual(self.filled(*rounds([A, A, A, None]), *rounds([D, None, None], game="8")), {4: A})
        first = lambda sides, **options: read(*rounds(sides), map_key="map", **options)
        second = lambda sides, start=1, **options: read(*rounds(sides, first=start, game="8"), map_key="map", **options)
        together = lambda *parts: sides_of(one_per_round(with_sides_of_halves([fact for part in parts for fact in part])))
        # What only the other recording shows counts too, and so does what it shows differently.
        self.assertEqual(together(first([A, A, None, None]), second([A], start=3)), {1: A, 2: A, 3: A, 4: A})
        self.assertEqual(together(first([A, A, A, None]), second([D], start=4)), {1: A, 2: A, 3: A, 4: D})
        self.assertEqual(together(first([A, A, A, None, None]), second([D], start=4))[5], None)
        # One round in two recordings is one round, and none is its own witness.
        self.assertEqual(together(first([A, A, None]), second([A])), {1: A, 2: A, 3: None})
        alone, *_others = with_sides_of_halves([*first([None, A, A]), *second([A])])
        self.assertIsNone(alone.side)
        # What a person confirmed without a side does not beat the other recording's own reading.
        sure = read(*rounds([A, A, A]), row(number=4, side=None, person={"complete": True}), map_key="map")
        self.assertEqual(together(sure, second([D], start=4, official_map="Bind"))[4], D)
        # Two recordings that name different maps are not held against each other.
        self.assertEqual(together(first([A, A, None]), second([None, None, None, A], official_map="Bind"))[3], None)


class MatchFoundLaterTests(unittest.TestCase):
    def test_a_side_that_is_filled_in_turns_with_the_others_when_the_other_team_was_meant(self):
        saved = {"machine_read_rounds": [{**each, "winner": None} for each in rounds([A, A, A, None])], "notices": {}, "unknowns": [],
                 "baselines": {}, "official_record": []}
        turned = _analysis(saved, {"7": {"window": "w", "map": "Ascent", "team": "us", "opponent": "them", "matched": True,
                                         "turned": True}}, only_these=False)["machine_read_rounds"]
        self.assertIsNone(turned[3]["side"])
        self.assertEqual(sides_of(with_sides_of_halves(read(*turned))), {1: D, 2: D, 3: D, 4: D})


def generated_map(rng, wrong_in_each_half, missing):
    """The true sides of 24 rounds, and the same as the app could have read them."""

    first = rng.choice((A, D))
    true = [first] * 12 + [OTHER[first]] * 12
    shown = [None if rng.random() < missing else side for side in true]
    for start in (0, 12):
        for place in rng.sample(range(start, start + 12), wrong_in_each_half):
            shown[place] = OTHER[true[place]]
    return true, shown


def never_a_wrong_side_with_one_misreading_in_a_half(rng, log):
    true, shown = generated_map(rng, rng.choice((0, 1)), rng.random())
    played_rounds = rng.randint(13, 24)
    log(f"{shown[:played_rounds]} instead of {true[0]} first")
    found = with_sides_of_halves(read(*rounds(shown[:played_rounds])))
    for fact, right, reading in zip(found, true, shown):
        if reading is None and fact.side is not None:
            assert fact.side == right, f"round {fact.number} got {fact.side}"
        elif reading is not None:
            assert fact.side == reading, f"the reading of round {fact.number} was changed"


def how_often_wrong(wrong_in_each_half, missing, maps=2_000, seed=1):
    """The share of generated maps with a wrong side filled in."""

    rng, found = random.Random(seed), 0
    for _map in range(maps):
        true, shown = generated_map(rng, wrong_in_each_half, missing)
        found += any(fact.side not in (None, right) for fact, right, reading in zip(
            with_sides_of_halves(read(*rounds(shown))), true, shown) if reading is None)
    return found / maps


class GeneratedSidesTests(unittest.TestCase):
    def test_one_misreading_in_a_half_never_gives_a_wrong_side(self):
        check_seeds(never_a_wrong_side_with_one_misreading_in_a_half, range(400))

    def test_two_misreadings_in_a_half_give_a_wrong_side_only_when_hardly_anything_else_was_read(self):
        self.assertEqual(how_often_wrong(2, 1 / 3, maps=300), 0)
        self.assertLess(0, how_often_wrong(2, 0.9, maps=300))


class SideInTheReportTests(ReportCase):
    def test_a_filled_side_is_counted_shown_and_goes_with_a_correction(self):
        no_side = (("side_not_shown", 0, 9),)
        self.start(*(round_(number, kills=first_kill(ACE), side=None if number in (2, 5) else A,
                            gaps=no_side if number in (2, 5) else ()) for number in range(1, 6)))
        part = self.part()
        five = self.round(5)
        self.assertEqual((five["side"], five["unknowns"]), (A, [SENTENCE]))
        self.assertEqual([(row["kind"], row["text"]) for row in five["notices"]], [("side_from_its_half", SENTENCE)])
        self.assertEqual((five["corrected"], five["reviewed"], five["read"]), (False, False, {}))
        self.assertEqual(self.round(1)["unknowns"], [])
        # Neither a count nor a finding leaves it out any more.
        self.assertEqual(self.counted(self.claim("rounds_won", part=part)), (5, 5, [1, 2, 3, 4, 5], [], []))
        self.assertEqual(self.counted(self.claim("first_kills", side=A, player=ACE, part=part))[:2], (5, 5))
        # Nothing about it is saved, so a person who says that round 1 was on the other side opens the question again.
        self.say(self.key(1), {"side": D})
        self.assertEqual((self.round(5)["side"], self.round(5)["unknowns"]), (None, ["Invented gap (side_not_shown)."]))
        self.assertEqual(self.counted(self.claim("rounds_won", side=A))[4], [2, 5])
        self.say(self.key(1), None)
        self.assertEqual(self.round(5)["side"], A)
        # Their word about the round itself comes before its half.
        self.say(self.key(5), {"side": D})
        self.assertEqual((self.round(5)["side"], self.round(5)["read"], self.round(2)["side"]), (D, {"side": None}, None))

    def show_four(self):
        self.start(*(round_(number, kills=first_kill(ACE), side=None if number == 4 else A) for number in (1, 2, 3, 4)))

    def press(self, change, shown):
        """A person presses a button on a page that still shows the round like this."""

        self.built.service().correct_reading(map_game_id=self.game, key=shown["key"], change=change, author="analyst",
                                             reason="Seen.", saw=shown["state"], from_page=True)

    def test_a_confirmed_round_keeps_the_side_that_the_person_was_shown(self):
        self.show_four()
        before, shown = self.part(), self.round(4)
        self.assertEqual((shown["side"], shown["side_from"]), (A, "half"))
        self.press({"complete": True, "side": A}, shown)
        for number in (1, 2, 3):
            self.say(self.key(number), {"side": D})
        found = self.round(4)
        self.assertEqual((found["reviewed"], found["side"], found["read"]), (True, A, {"side": None}))
        self.assertNotIn("side_from", found)
        self.assertNotIn("corrections_to_check", self.part())
        for number in (1, 2, 3, 4):
            self.say(self.key(number), None)
        self.assertEqual(self.part(), before)

    def test_a_stale_page_confirms_no_side_that_it_did_not_show(self):
        self.show_four()
        shown = self.round(4)
        for number in (1, 2, 3):
            self.say(self.key(number), {"side": D})
        for change in ({"complete": True, "side": A}, {"complete": True}):
            with self.subTest(change), self.assertRaisesRegex(ValueError, "changed since the page was opened"):
                self.press(change, shown)
        self.assertEqual((self.round(4)["side"], self.round(4)["reviewed"]), (D, False))
        # A page from before the half was known showed no side.
        self.show_four()
        with self.assertRaisesRegex(ValueError, "changed since the page was opened"):
            self.press({"complete": True}, {**shown, "state": shown["state"].partition(".")[0]})
        # What says nothing about the side is saved.
        self.press({"winner": "opponent"}, shown)
        self.assertEqual(self.round(4)["winner"], "opponent")

    def test_a_confirmation_saves_the_side_that_was_shown_also_when_the_page_does_not_send_it(self):
        self.show_four()
        self.press({"complete": True}, self.round(4))
        self.assertEqual((self.round(4)["side"], self.round(4)["read"], self.round(4)["reviewed"]), (A, {"side": None}, True))

    def test_the_side_shown_is_the_one_of_the_same_map(self):
        """Two recordings can have a round with the same key, and only one of them shows this side."""

        self.show_four()
        shown = self.round(4)
        other = {**shown, "map_game_id": "999", "state": with_side("other", D)}
        service = self.built.service()
        with mock.patch.object(service, "dossier", return_value={"machine_read_rounds": {"rounds": [other, shown]}}), \
                mock.patch.object(self.built, "service", return_value=service):
            self.press({"complete": True, "side": A}, shown)
        self.assertEqual((self.round(4)["side"], self.round(4)["reviewed"]), (A, True))

    def test_a_round_that_was_confirmed_without_a_side_asks_for_it(self):
        self.show_four()
        self.say(self.key(4), {"complete": True})
        self.assertEqual((self.round(4)["reviewed"], self.round(4)["side"]), (True, None))
        self.assertIn(4, self.counted(self.claim("rounds_won", side=A))[4])

    def test_a_map_without_a_known_match_gets_its_sides_too(self):
        self.show_four()
        with mock.patch("backend.machine_read.is_unknown", return_value=True):
            part = self.part()
        self.assertNotIn("findings", part)
        claim, = (row for row in part["unknown_match"]["claims"] if row["kind"] == "rounds_won")
        self.assertEqual((claim["side"], claim["count"], claim["left_out"]), (A, 4, []))
        self.assertEqual(part["rounds"][3]["side"], A)


if __name__ == "__main__":
    main(never_a_wrong_side_with_one_misreading_in_a_half)
