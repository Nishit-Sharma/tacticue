"""What is known about a round that the app read: every row of the completeness table, on prepared rows of a saved analysis."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from wayfinder import round_facts as facts
from wayfinder.extraction.vision import moment_text
from wayfinder.notices import NoticeKind
from wayfinder.official_match import check_rounds
from wayfinder.round_facts import one_per_round, round_facts
from wayfinder.scoreboard_rounds import KILLS_MISSING

US, THEM = tuple("ABCDE"), tuple("vwxyz")
NAMES = {"us": "Fnatic", "them": "KOI"}
ROUND_MS = 100_000


def kill(second, killer, victim, **changes):
    """A saved kill of round 1, at this second of it."""

    role = lambda name: None if name is None else "target_team" if name in US else "opponent"
    value = {"killer": killer, "victim": victim, "killer_role": role(killer), "victim_role": role(victim)}
    value.update((name, changes.pop(name)) for name in tuple(changes) if name in value or name == "environmental")
    return {"id": f"{second}-{killer}-{victim}", "timestamp_ms": int(second * 1000), "evidence_ids": [f"clip-{second}"],
            "attributes": {"vision_kind": "kill", "vision_value": value}, **changes}


def gap(kind, since, until, words="Invented gap."):
    return {"code": kind.value if isinstance(kind, NoticeKind) else kind, "message": words, "start_ms": int(since * 1000),
            "end_ms": int(until * 1000)}


def notice(kind, words="Invented notice.", number=1, since=None, until=None):
    ms = lambda second: None if second is None else int(second * 1000)
    return SimpleNamespace(kind=kind and kind.value, body=words, round_number=number, since_ms=ms(since), until_ms=ms(until))


def row(number=1, winner="us", side="attack", kills=(kill(30, "A", "v"), kill(40, "w", "B")), gaps=(), game="7", **changes):
    """A saved round, played from its 10th to its 60th second. Its times start at 0 whatever its number is."""

    return {"number": number, "winner": winner, "side": side, "start_ms": 0, "end_ms": ROUND_MS, "live_start_ms": 10_000,
            "resolution_ms": 60_000, "score_before": None, "score_after": None, "critical_ambiguities": list(gaps),
            "observations": list(kills), "context": {"map_game_id": game, "official_map": "Ascent"}, **changes}


def played(winner="us", side="attack", kills=(("A", "v"), ("w", "B"))):
    """A round of the official record. Its teams are KOI and Fnatic, in this order."""

    other = {"attack": "defense", "defense": "attack"}[side]
    count = lambda names: {name: list(names).count(name) for name in names}
    return {"winner": int(winner == "us"), "sides": [other, side], "kills": count([k for k, _v in kills]),
            "deaths": count([v for _k, v in kills])}


def record(*rounds, **changes):
    return {"team_keys": ["them", "us"], "teams": [NAMES["them"], NAMES["us"]], "rounds": list(rounds), "left": 0,
            "official_map": "Ascent", "event": "Cup", "date": "2031-01-01", "chosen_by": "app", **changes}


def read(*rows, said=(), record=None, **options):
    return round_facts(rows, said=said, record=record, target_key="us", opponent_key="them", **options)


class FactCase(unittest.TestCase):
    def assert_first(self, fact, expected):
        """The name of the first killer, or why it is unknown. One of them is always given."""

        self.assertEqual(fact.unknown.get("first_kill") or fact.first_kill.killer, expected)
        self.assertEqual(fact.first_kill is None, "first_kill" in fact.unknown)


class CompletenessTests(FactCase):
    def test_what_the_app_says_about_a_round_decides_whether_its_first_kill_is_known(self):
        kinds = NoticeKind
        missing = f"The scoreboard is not on screen. {KILLS_MISSING}"
        late = f"these times can be up to 5 seconds late: w killing B at {moment_text(40_000)}"
        first_late = f"these times can be up to 5 seconds late: A killing v at {moment_text(30_000)}"
        came_back = "the row that shows {} at {} has a sign that they may have come back"
        cases = (
            # What is wrong, the row, its notices, the first killer or the reason.
            ("nothing", {}, (), "A"),
            ("a gap after the first kill", {"gaps": [gap(kinds.VIEW_INTERRUPTED, 31, 35)]}, (), "A"),
            ("a gap that begins with the first kill", {"gaps": [gap(kinds.VIEW_INTERRUPTED, 30, 35)]}, (), facts.HIDDEN_PLAY),
            ("a gap before the first kill", {"gaps": [gap(kinds.VIEW_INTERRUPTED, 20, 21)]}, (), facts.HIDDEN_PLAY),
            ("two gaps, one of them before", {"gaps": [gap(kinds.VIEW_INTERRUPTED, 35, 36), gap(kinds.START_UNKNOWN, 0, 12)]}, (),
             facts.HIDDEN_START),
            ("a gap whose two seconds before reach the first kill", {"gaps": [gap(kinds.VIEW_INTERRUPTED, 31.9, 35, missing)]}, (),
             facts.HIDDEN_PLAY),
            ("a gap whose two seconds before do not", {"gaps": [gap(kinds.VIEW_INTERRUPTED, 32.1, 35, missing)]}, (), "A"),
            ("the same gap as a notice", {"gaps": [gap(kinds.VIEW_INTERRUPTED, 35, 36, missing)]},
             [notice(kinds.VIEW_INTERRUPTED, missing)], "A"),
            ("the notice knows better from when on", {"gaps": [gap(kinds.VIEW_INTERRUPTED, 35, 36, missing)]},
             [notice(kinds.VIEW_INTERRUPTED, missing, since=29, until=36)], facts.HIDDEN_PLAY),
            ("no scoreboard after the round", {"gaps": [gap(kinds.AFTER_END, 62, 67, missing)]}, (), "A"),
            ("the end is hidden", {"gaps": [gap(kinds.END_UNKNOWN, 50, 70)], "resolution_ms": None}, (), "A"),
            ("a restart", {"gaps": [gap(kinds.ROUND_RESTARTED, 0, 10)]}, (), "A"),
            ("a gap of a kind that is not known here", {"gaps": [gap("new_kind", 5, 6)]}, (), facts.NOT_READ),
            ("a correction that fits two kills", {"gaps": [gap("correction_unclear", 20, 21)]}, (),
             "a correction of it fits more than one kill"),
            ("winner and side", {"gaps": [gap(kinds.WINNER_UNKNOWN, 0, 9), gap(kinds.SIDE_UNKNOWN, 0, 9)]}, (), "A"),
            *((f"{kind.name} without a time", {}, [notice(kind)], reason) for kind, reason in (
                (kinds.ROW_UNREAD, "a kill line could not be read"), (kinds.ROW_LEFT_OUT, "a kill line was left out"),
                (kinds.WITHOUT_CLIP, "a kill line was left out"), (kinds.TEAMMATES_IN_ROW, "a kill line shows two teammates"),
                (kinds.TEXT_FAILED, "text recognition failed on part of the killfeed"))),
            ("a kill line that could not be read later", {}, [notice(kinds.ROW_UNREAD, since=31, until=36)], "A"),
            ("a kill line that could not be read earlier", {}, [notice(kinds.ROW_UNREAD, since=29, until=36)],
             "a kill line could not be read"),
            ("an older notice without a kind", {}, [notice(None)], facts.NOT_READ),
            ("a notice about another round", {}, [notice(kinds.ROW_UNREAD, number=2)], "A"),
            ("a notice about the map", {}, [notice(kinds.MAP, number=None)], "A"),
            ("no clip of the end", {}, [SimpleNamespace(kind="round_without_clip", body="", round_number=1, since_ms=None, until_ms=None)], "A"),
            ("the first kill may have come later or earlier than the second", {"kills": [kill(30, "A", "v"), kill(34, "w", "B")]},
             [notice(kinds.KILL_TIME_LATE)], facts.LATE_TIME),
            ("a person corrected the names of the late second kill, not its time",
             {"kills": [kill(30, "A", "v"), kill(34, "w", "B", person=True)]}, [notice(kinds.KILL_TIME_LATE,
                 f"these times can be up to 5 seconds late: w killing B at {moment_text(34_000)}")],
             facts.LATE_TIME),
            ("the second kill can be late, but not so late", {}, [notice(kinds.KILL_TIME_LATE, late)], "A"),
            ("only the time of the first kill is late", {"kills": [kill(30, "A", "v"), kill(34, "w", "B")]},
             [notice(kinds.KILL_TIME_LATE, first_late, since=25, until=31)], "A"),
            ("the times of the whole map are not exact", {"kills": [kill(30, "A", "v"), kill(34, "w", "B")]},
             [notice(kinds.MAP, f"the second look failed, so {facts.LESS_EXACT}", number=None)], facts.LATE_TIME),
            ("the first killed player may have come back", {},
             [notice(kinds.MAY_HAVE_COME_BACK, came_back.format("A killing v", moment_text(30_000)))], facts.NOT_CERTAIN),
            ("a later one may have come back", {},
             [notice(kinds.MAY_HAVE_COME_BACK, came_back.format("w killing B", moment_text(40_000)))], "A"),
            ("somebody may have come back", {}, [notice(kinds.MAY_HAVE_COME_BACK)], facts.NOT_CERTAIN),
            ("the killer has no name", {"kills": [kill(30, None, "v"), kill(40, "A", "w")]}, (), facts.NO_NAME),
            ("the killer has no team", {"kills": [kill(30, "A", "v", killer_role="unknown")]}, (), facts.NO_TEAM),
            ("a teammate", {"kills": [kill(30, "A", "B")]}, (), facts.NOT_A_KILL),
            ("a fall", {"kills": [kill(30, None, "B", environmental=True)]}, (), facts.NOT_A_KILL),
            ("two kills in one moment", {"kills": [kill(30, "A", "v"), kill(30, "w", "B")]}, (), facts.SAME_MOMENT),
            ("two kills of one player in one moment", {"kills": [kill(30, "A", "v"), kill(30, "A", "w")]}, (), "A"),
            ("only a kill after the end", {"kills": [kill(61, "A", "v")]}, (), facts.AFTER_THE_END),
            ("no kill", {"kills": ()}, (), facts.NO_KILL),
        )
        for name, changes, said, expected in cases:
            with self.subTest(name):
                fact, = read(row(**changes), said=said)
                self.assert_first(fact, expected)
                # What is missing among the kills says nothing against the winner and the side.
                self.assertEqual((fact.won, fact.side, fact.agrees, fact.reviewed), (True, "attack", None, False))
                self.assertEqual(set(fact.unknown) - {"first_kill"}, set())

    def test_the_winner_and_the_side_are_known_or_have_a_reason(self):
        for changes, won, side, unknown in (
                ({"winner": "US"}, True, "attack", {}),
                ({"winner": "them", "side": "defense"}, False, "defense", {}),
                ({"winner": None}, None, "attack", {"winner": facts.NO_WINNER}),
                ({"winner": "strangers"}, None, "attack", {"winner": facts.NO_WINNER}),
                ({"side": "unknown"}, True, None, {"side": facts.NO_SIDE}),
                ({"number": 25, "side": "defense"}, True, "defense", {})):
            with self.subTest(changes):
                fact, = read(row(**changes))
                self.assertEqual((fact.won, fact.side, dict(fact.unknown)), (won, side, unknown))
        fact, = round_facts([row(winner="strangers")], said=(), record=None, target_key="us", opponent_key=None)
        self.assertIs(fact.won, False)

    def test_a_round_that_is_never_shown_says_so_also_where_the_record_knows_its_winner(self):
        hidden = row(winner=None, side=None, kills=(), gaps=[gap(NoticeKind.ROUND_NOT_SHOWN, 0, 99)])
        checked, _summary = check_rounds([hidden], record(played()), "us", kills_read=True, name_of=NAMES)
        for name, rows, full in (("no record", [hidden], None), ("a record", checked, record(played())), ("one that is gone", checked, None)):
            with self.subTest(name):
                fact, = read(*rows, record=full)
                self.assertEqual(dict(fact.unknown), dict.fromkeys(("winner", "side", "first_kill"), facts.NEVER_SHOWN))
                self.assertEqual((fact.won, fact.side, fact.agrees), (None, None, None))
        self.assertIs(read({**hidden, "winner": "us", "person": {"winner": None}})[0].won, True)

    def test_a_round_has_what_the_findings_ask_for(self):
        fact, = read(row(kills=[kill(40, "w", "B"), kill(30, "A", "v")], gaps=[gap(NoticeKind.VIEW_INTERRUPTED, 50, 55)]),
                     map_key=("series", 2), official_map="Bind")
        self.assertEqual((fact.map_game_id, fact.map_key, fact.official_map, fact.number), ("7", ("series", 2), "Bind", 1))
        self.assertEqual((fact.live_start_ms, fact.end_ms, fact.kills_known_until_ms), (10_000, 60_000, 50_000))
        self.assertEqual((fact.key, [row.key for row in fact.kills]), ("round:50000", ["kill:30000:v", "kill:40000:B"]))
        self.assertEqual([(row.killer_role, row.victim_role, row.certain, row.cause, row.evidence_ids) for row in fact.kills],
                         [("target_team", "opponent", True, "kill", ("clip-30",)), ("opponent", "target_team", True, "kill", ("clip-40",))])
        self.assertEqual(fact.clip, "clip-40")
        self.assertEqual(read(row(clip="end"))[0].clip, "end")
        self.assertIsNone(read(row(kills=()))[0].clip)
        self.assertEqual(read(row(kills=()), said=[notice(NoticeKind.ROW_UNREAD)])[0].kills_known_until_ms, 0)
        kept, = read(row(key="round:1", kills=[kill(30, "A", None, key="kill:29000:v")]))
        self.assertEqual((kept.key, kept.kills[0].key), ("round:1", "kill:29000:v"))


class OfficialRecordTests(FactCase):
    def compare(self, *rows, said=(), rounds=None, kills_compared=True):
        """As the app does it: the comparison is saved with the rows, and the record is there beside it."""

        full = record(*(rounds or [played()]))
        checked, summary = check_rounds(rows, full, "us", kills_read=kills_compared, name_of=NAMES)
        return read(*checked, said=said, record={**full, "kills_compared": summary["kills_compared"]})

    def test_the_record_settles_winner_and_side_and_says_whether_every_kill_was_read(self):
        unread = [notice(NoticeKind.ROW_UNREAD), notice(NoticeKind.MAY_HAVE_COME_BACK)]
        hidden = [gap(NoticeKind.START_UNKNOWN, 0, 12)]
        three = (("A", "v"), ("w", "B"), ("A", "w"))
        winner = "The app read KOI as the winner of round 1. The official record says Fnatic, and that is counted."
        side = "The app read them on defense in round 1. The official record says attack, and that is counted."
        for name, changes, said, recorded, first, notes, agrees in (
                ("everything is equal", {}, (), {}, "A", {}, True),
                ("equal, whatever could not be read", {"gaps": hidden}, unread, {}, "A", {}, True),
                ("another winner", {"winner": "them"}, (), {}, "A", {"winner": winner}, False),
                ("another side", {"side": "defense"}, (), {}, "A", {"side": side}, False),
                ("no winner and no side", {"winner": None, "side": None}, (), {}, "A", {}, True),
                ("a kill more in the record", {}, (), {"kills": three}, facts.KILLS_DIFFER, {}, False),
                ("a kill more in the record, and a hidden start", {"gaps": hidden}, (), {"kills": three}, facts.KILL_MISSING, {}, None),
                ("another killer, and a hidden start", {"gaps": hidden, "kills": [kill(30, "C", "v"), kill(40, "w", "B")]}, (), {"kills": three},
                 facts.KILLS_DIFFER, {}, False),
                ("as many kills, one without names, and a hidden start",
                 {"gaps": hidden, "kills": [kill(30, "A", "v"), kill(35, None, None), kill(40, "w", "B")]}, (), {"kills": three},
                 facts.KILLS_DIFFER, {}, None),
                ("another killer", {"kills": [kill(30, "C", "v"), kill(40, "w", "B")]}, (), {}, facts.KILLS_DIFFER, {}, False),
                ("a kill without a name", {"kills": [kill(30, None, "v"), kill(40, "w", "B")]}, (), {}, facts.KILLS_DIFFER, {}, False),
                ("no kill", {"kills": ()}, (), {}, facts.NO_KILL, {}, None),
                ("equal, but the times are not exact", {"kills": [kill(30, "A", "v"), kill(31, "w", "B")]},
                 [notice(NoticeKind.KILL_TIME_LATE)], {}, facts.LATE_TIME, {}, True)):
            with self.subTest(name):
                fact, = self.compare(row(**changes), said=said, rounds=[played(**recorded)])
                self.assert_first(fact, first)
                self.assertEqual((fact.won, fact.side, dict(fact.notes), fact.agrees), (True, "attack", notes, agrees))

    def test_a_confirmed_round_with_a_late_kill_keeps_the_doubt_about_the_order(self):
        """Whoever confirms the kills cannot correct a time. So only a late kill that changes no order is without doubt."""

        late = lambda second: [notice(NoticeKind.KILL_TIME_LATE, f"up to 5 seconds late: {moment_text(second * 1000)}")]
        for name, second, doubted, first, until in (
                ("it can have been the first", 34, 34, facts.LATE_CONFIRMED, 29_000),
                ("at the same moment at the earliest", 35, 35, facts.LATE_CONFIRMED, 30_000),
                ("it cannot have been the first", 36, 36, "A", None),
                ("the first one is late", 34, 30, "A", None),
                ("it can have happened before the end", 63, 63, "A", 58_000)):
            with self.subTest(name):
                fact, = read(row(kills=[kill(30, "A", "v"), kill(second, "w", "B")], person={"complete": True}), said=late(doubted))
                self.assert_first(fact, first)
                self.assertEqual((fact.reviewed, fact.kills_known_until_ms), (True, until))

    def test_a_record_that_says_nothing_about_kills_or_the_round_is_not_taken_for_one_that_agrees(self):
        fact, = self.compare(row(), kills_compared=False, rounds=[played(kills=())])
        self.assert_first(fact, "A")
        self.assertIsNone(fact.agrees)
        fact, = self.compare(row(), kills_compared=False, said=[notice(NoticeKind.ROW_UNREAD)])
        self.assert_first(fact, "a kill line could not be read")
        _first, beyond = self.compare(row(), row(number=2))
        reason = "the official record has only 1 rounds"
        self.assertEqual((beyond.won, beyond.side, beyond.agrees), (None, None, False))
        self.assertEqual(dict(beyond.unknown), dict.fromkeys(("winner", "side", "first_kill"), reason))

    def test_without_the_record_a_saved_difference_leaves_the_round_unknown(self):
        hidden = {"kills": [kill(30, "A", "v")], "gaps": [gap(NoticeKind.VIEW_INTERRUPTED, 39, 45)]}
        checked, _summary = check_rounds(
            [row(), row(number=2, winner="them"), row(number=3, winner=None), row(number=4, **hidden)],
            record(*[played()] * 4), "us", kills_read=True, name_of=NAMES)
        same, other, filled, fewer = read(*checked)
        self.assertEqual((same.won, dict(same.unknown)), (True, {}))
        self.assertEqual(dict(other.unknown), dict.fromkeys(("winner", "side", "first_kill"), facts.DIFFERS))
        # Once a person has settled what differed, the rest of the round counts again.
        settled, = read({**checked[1], "winner": "us", "person": {"winner": "them"}})
        self.assertEqual((settled.won, settled.side, dict(settled.unknown)), (True, "attack", {}))
        unsettled, = read({**checked[1], "side": "defense", "person": {"side": "attack"}})
        self.assertEqual(dict(unsettled.unknown), dict.fromkeys(("winner", "first_kill"), facts.DIFFERS))
        (sides, kills, scores), _summary = check_rounds(
            [row(side="defense"), row(number=2, kills=[kill(30, "A", "v")]), row(number=3, score_before=(2, 0), score_after=(2, 1))],
            record(*[played()] * 3), "us", kills_read=True, name_of=NAMES)
        for name, checked_row, person, known in (
                ("side", sides, {"side": "defense"}, True), ("side", sides, {"winner": "us"}, False),
                ("kills", kills, {"complete": True}, True), ("kills", kills, {"winner": "us"}, False),
                ("score", scores, {"winner": "us"}, True), ("score", scores, {"side": "attack"}, False)):
            with self.subTest(name, person=person):
                self.assertTrue(checked_row["official"]["differences"])
                fact, = read({**checked_row, "person": person})
                self.assertEqual("first_kill" not in fact.unknown, known)
        # The app read no winner, and the one that was filled in is from a match that nobody stands for any more.
        self.assertEqual((filled.won, dict(filled.unknown)), (None, {"winner": facts.OTHER_MATCH}))
        # The record had more kills than were read. Which of them came first was not known then either.
        self.assertEqual((fewer.won, dict(fewer.unknown)), (True, {"first_kill": facts.KILL_MISSING}))
        # Without the record, a kill without a name can be the one that seems to be missing.
        unnamed = [kill(30, "A", "v"), kill(35, None, "B")]
        (nameless,), _summary = check_rounds([row(**{**hidden, "kills": unnamed})], record(played()), "us", kills_read=True, name_of=NAMES)
        self.assertTrue(nameless["official"]["unread"])
        self.assertEqual(read(nameless)[0].unknown["first_kill"], facts.KILLS_DIFFER)
        confirmed, = read({**checked[3], "person": {"complete": True}})
        self.assert_first(confirmed, "A")

    def test_a_person_beats_the_record_and_the_difference_is_shown(self):
        won = row(winner="them", side="defense", person={"winner": "us", "side": "attack"})
        fact, = self.compare(won)
        self.assertEqual((fact.won, fact.side, fact.by_person), (False, "defense", {"winner", "side"}))
        self.assertEqual(dict(fact.notes), {
            "winner": "A person says that KOI won round 1. The official record says Fnatic, and KOI is counted.",
            "side": "A person puts them on defense in round 1. The official record says attack, and defense is counted."})
        # They named another killer, and say nothing about the other kills. The record has as many kills.
        fact, = self.compare(row(kills=[kill(30, "C", "v", person=True), kill(40, "w", "B")]), said=[notice(NoticeKind.ROW_UNREAD)])
        self.assert_first(fact, "C")
        self.assertIn("A person corrected the kills of round 1.", fact.notes["first_kill"])
        self.assertEqual((fact.agrees, fact.reviewed), (False, False))
        # One kill less than in the record, but the person says that none is missing.
        lines = {"kills": [kill(40, "w", "B")], "gaps": [gap(NoticeKind.START_UNKNOWN, 0, 50)]}
        self.assert_first(self.compare(row(**lines))[0], facts.KILL_MISSING)
        fact, = self.compare(row(**lines, person={"complete": True}))
        self.assert_first(fact, "w")
        self.assertIn("A person confirmed the kills of round 1.", fact.notes["first_kill"])
        self.assertEqual((fact.reviewed, fact.kills_known_until_ms, fact.by_person), (True, None, {"kills"}))
        # Their word also stands where the record has no such round, or is gone.
        _one, beyond = self.compare(row(), row(number=2, person={"winner": "them"}))
        self.assertIs(beyond.won, True)

    def test_a_corrected_kill_does_not_say_that_no_other_is_missing(self):
        said = [notice(NoticeKind.ROW_UNREAD), notice(NoticeKind.MAY_HAVE_COME_BACK)]
        corrected = row(kills=[kill(30, "C", "v", person=True), kill(40, "w", "B")])
        self.assert_first(read(corrected, said=said)[0], "a kill line could not be read")
        self.assert_first(read(corrected, said=said[1:])[0], "C")
        self.assert_first(read({**corrected, "person": {"complete": True}}, said=said)[0], "C")
        self.assert_first(read(row(kills=[kill(30, None, "v")], person={"complete": True}))[0], facts.NO_NAME)


class SeveralRecordingsTests(FactCase):
    def merged(self, first, second, said=()):
        a, = read(first, map_key="map")
        b, = read({**second, "context": {"map_game_id": "8", "official_map": "Ascent"}}, said=said, map_key="map")
        both = one_per_round([a, b])
        swapped = one_per_round([b, a])
        self.assertEqual((len(both), len(swapped)), (1, 1))
        # Which recording came first decides at most which clip is shown.
        self.assertEqual((both[0].won, both[0].side, dict(both[0].unknown)), (swapped[0].won, swapped[0].side, dict(swapped[0].unknown)))
        return both[0]

    def test_one_round_is_counted_once_and_what_only_one_recording_shows_is_known(self):
        unread = [notice(NoticeKind.ROW_UNREAD)]
        fact = self.merged(row(winner=None), row(side=None, kills=[kill(33, "C", "v")]), unread)
        self.assertEqual((fact.won, fact.side), (True, "attack"))
        self.assert_first(fact, "A")
        self.assertEqual(self.merged(row(kills=()), row(), unread).unknown, {"first_kill": "a kill line could not be read"})
        self.assertEqual(self.merged(row(kills=()), row()).clip, "clip-40")
        # The same kill, at another time of another recording.
        self.assertEqual(self.merged(row(), row(kills=[kill(35, "A", "v")])).unknown, {})

    def test_where_two_recordings_disagree_the_round_is_unknown_until_a_person_says_so(self):
        other = {"winner": "them", "side": "defense", "kills": [kill(30, "C", "v")]}
        fact = self.merged(row(), row(**other))
        self.assertEqual((fact.won, fact.side), (None, None))
        self.assertEqual(dict(fact.unknown), dict.fromkeys(("winner", "side", "first_kill"), facts.RECORDINGS_DIFFER))
        self.assertEqual(fact.kills_known_until_ms, 0)
        fact = self.merged(row(), row(**other, person={"winner": "us", "side": "attack", "complete": True}))
        self.assertEqual((fact.won, fact.side, fact.reviewed, dict(fact.unknown)), (False, "defense", True, {}))
        self.assert_first(fact, "C")

    def test_the_same_number_on_another_map_is_another_round(self):
        rows = [row(number=number, game=game) for game in ("7", "8") for number in (1, 2)]
        self.assertEqual([(fact.map_game_id, fact.number) for fact in one_per_round(read(*rows))], [("7", 1), ("7", 2), ("8", 1), ("8", 2)])


if __name__ == "__main__":
    unittest.main()
