"""The findings of a report: what the app read goes in as it is saved, and a counter of its own checks what comes out."""
from __future__ import annotations

import json
import random
import unittest
from collections import Counter
from dataclasses import replace

from backend.round_findings import NAMES_DIFFER, SAID_IN_CLAIMS, round_findings
from tests.parts import OPPONENT, TARGET, PartCase, round_, save_rounds
from tests.scoreboard_video import app
from tests.test_round_facts import THEM, US, gap, kill, notice, record, played, row
from tools.habits import NO_HABIT, Style, play_series
from wayfinder.analysis.round_claims import NO_CLIP
from wayfinder.extraction.vision import moment_text
from wayfinder.notices import NoticeKind
from wayfinder.round_facts import AFTER_THE_END, LATE_CONFIRMED, NO_KILL, NO_NAME, RECORDINGS_DIFFER, one_per_round, round_facts

SIDE = {"attack": "defense", "defense": "attack"}


def report(facts, **options):
    return round_findings(one_per_round(facts), target_team="Night Owls", opponents=options.get("opponents", {}), meta_window_id="w")


def everything(findings):
    return [*findings["highlights"], *findings["others"]]


def one(findings, name):
    return next((line for line in everything(findings) if line["id"] == name), None)


def saved(seed, maps=3, style=NO_HABIT, *, gaps=0.0, busy=0.0, misread=0.0, recorded=0.0, corrected=0.0, reviewed=0.0,
          twice=0.0, clipless=0.0):
    """Made-up matches in the form in which the app saves them, as facts, and what really happened: {(map, number): truth}.

    gaps is the chance that part of a round cannot be read, busy the chance for each kill that its line cannot be read.
    Both are said in a notice. misread is the chance that a name or a winner is wrong and nothing says so.
    """

    rng = random.Random(seed * 7919 + 1)
    truth, facts = {}, []
    games: dict[str, list] = {}
    for line in play_series(seed, maps, style):
        games.setdefault(line.context.map_game_id, []).append(line)
    names = {name: US[place] for place, name in enumerate(dict.fromkeys(
        kill.killer if kill.killer_role == "target_team" else kill.victim for lines in games.values() for line in lines for kill in line.kills))}
    theirs = {name: THEM[place] for place, name in enumerate(dict.fromkeys(
        kill.killer if kill.killer_role == "opponent" else kill.victim for lines in games.values() for line in lines for kill in line.kills))}
    names.update(theirs)
    for game, lines in games.items():
        rows, notices, official = [], [], []
        for line in lines:
            number, start = line.context.round_number, line.live_start_ms
            kills = [(shown.time_ms, names[shown.killer], names[shown.victim]) for shown in line.kills]
            truth[game, number] = {"kills": kills, "won": line.context.won, "side": line.context.side, "start": start, "end": line.end_ms}
            read = [list(item) for item in kills]
            winner, critical = "us" if line.context.won else "them", []
            for item in list(read):
                if rng.random() < busy:
                    read.remove(item)
                    notices.append(notice(NoticeKind.ROW_UNREAD, f"line at {item[0]}", number, item[0] / 1000 - 1, item[0] / 1000 + 1))
            if rng.random() < gaps:
                since = rng.randrange(start, line.end_ms)
                until = since + rng.randrange(2_000, 30_000)
                read = [item for item in read if not since <= item[0] < until]
                critical.append(gap(NoticeKind.VIEW_INTERRUPTED, since / 1000, until / 1000))
            if rng.random() < gaps / 3:
                winner = None
                critical.append(gap(NoticeKind.WINNER_UNKNOWN, start / 1000, start / 1000))
            if misread and rng.random() < misread and read:
                read[rng.randrange(len(read))][1] = rng.choice(US + THEM)
            if misread and rng.random() < misread / 5 and winner:
                winner = {"us": "them", "them": "us"}[winner]
            person = {}
            if rng.random() < corrected:
                person["winner"], winner = winner, "us" if line.context.won else "them"
            if rng.random() < reviewed:
                person["complete"], winner = True, "us" if line.context.won else "them"
                read = [list(item) for item in kills]
            rows.append(row(number, winner, line.context.side, [
                {**kill(at / 1000, killer, victim), "id": f"{game}-{number}-{place}", "timestamp_ms": at}
                for place, (at, killer, victim) in enumerate(read)], critical, game, start_ms=start - 5_000, end_ms=line.end_ms + 5_000,
                live_start_ms=start, resolution_ms=line.end_ms, clip=None if rng.random() < clipless else f"end-{number}",
                context={"map_game_id": game, "official_map": line.context.official_map}, **({"person": person} if person else {})))
            if rows[-1]["clip"] is None:
                rows[-1]["observations"] = []
                notices.append(notice(NoticeKind.TEXT_FAILED, "nothing", number, 0, 1))
            official.append(played("us" if line.context.won else "them", line.context.side, [item[1:] for item in kills]))
        options = dict(said=notices, target_key="us", opponent_key="them", map_key=("series", game))
        facts += round_facts(rows, record=record(*official) if rng.random() < recorded else None, **options)
        if rng.random() < twice:  # A second recording, read whole, under a number of its own.
            whole = [{**line, "context": {**line["context"], "map_game_id": f"{game}-again"}} for line in rows]
            facts += round_facts(whole, record=None, **options)
    return facts, truth


class Oracle:
    """Counts again what really happened, from the kills alone and without the code under test. None: does not come up."""

    def __init__(self, truth):
        self.truth = truth

    def ours(self, name):
        return name in US

    def answer(self, finding, ref):
        played_, kind = self.truth[ref], finding["kind"]
        kills, number = [item for item in played_["kills"] if item[0] <= played_["end"]], ref[1]
        first = kills[0] if kills else None
        got = first and self.ours(first[1])
        if kind == "first_of_half":
            return played_["won"] if number in (1, 13) else None
        if kind == "second_half":
            return played_["won"] if 13 <= number <= 24 else None
        if kind == "first_kill":
            return got
        if kind == "won_after_first_kill":
            return played_["won"] if got else None
        if kind == "won_after_first_death":
            return played_["won"] if first and not got else None
        if kind == "first_death_answered":
            lost = next((item for item in kills if not self.ours(item[1])), None)
            return lost and any(lost[0] < at <= lost[0] + 5_000 and victim == lost[1] for at, _killer, victim in kills)
        if kind == "first_death_of":
            return None if got or not first else first[2] == finding["player"]
        ours = theirs = 5
        for _at, _killer, victim in kills:
            ours, theirs = ours - self.ours(victim), theirs - (not self.ours(victim))
            if kind in ("won_with_one_more", "won_with_one_fewer"):
                if max(ours, theirs) < 5 and min(ours, theirs) > 0 and abs(ours - theirs) == 1:
                    return played_["won"] if (ours > theirs) == (kind == "won_with_one_more") else None
            elif kind == "won_with_last_player" and min(ours, theirs) == 1:
                return played_["won"] if ours == 1 and theirs != 1 else None
        return None

    def wrong(self, findings):
        """Every round that a finding counts and that says something else, or that is dropped in silence."""

        table = [(line["map_game_id"].removesuffix("-again"), line["round_number"]) for line in findings["rounds"]]
        problems, checked = [], 0
        for finding in everything(findings):
            if finding["unit"] == "deaths" or finding["kind"] in ("first_kill_early", "first_kill_late"):
                continue
            named = {place for line in finding["left_out"] for place in line["rounds"]}
            for place, ref in enumerate(table):
                if finding["official_map"] not in (None, findings["rounds"][place]["official_map"]):
                    continue
                expected = self.answer(finding, ref) if finding["side"] in (None, self.truth[ref]["side"]) else None
                told = True if place in finding["rounds"] else False if place in finding["against"] else None
                checked += told is not None
                if told is not None and told != expected or told is None and expected is not None and place not in named:
                    problems.append((finding["id"], ref, told, expected))
        return problems, checked


class CountingTests(unittest.TestCase):
    CASES = (
        ("complete", {}),
        ("gaps", {"gaps": 0.4, "busy": 0.04}),
        ("record", {"gaps": 0.3, "busy": 0.03, "recorded": 0.7, "clipless": 0.05}),
        ("people", {"gaps": 0.3, "corrected": 0.2, "reviewed": 0.3, "recorded": 0.3}),
        ("two recordings", {"gaps": 0.3, "busy": 0.03, "twice": 1.0, "reviewed": 0.1}),
    )

    def test_every_counted_round_is_right_and_every_other_one_is_named(self):
        checked = 0
        for name, options in self.CASES:
            for seed in range(4):
                with self.subTest(name, seed=seed):
                    facts, truth = saved(seed, 1 + seed, **options)
                    findings = report(facts)
                    problems, count = Oracle(truth).wrong(findings)
                    self.assertEqual(problems, [])
                    checked += count
                    json.dumps(findings, allow_nan=False)
                    for finding in everything(findings):
                        self.assertFalse({finding["kind"]} & SAID_IN_CLAIMS)
                        places = {*finding["rounds"], *finding["against"]}
                        self.assertEqual(finding["reviewed"], sum(findings["rounds"][at]["reviewed"] for at in places))
                        self.assertEqual(finding["agrees"], sum(findings["rounds"][at]["agrees"] is True for at in places))
                        self.assertTrue(all(findings["rounds"][at]["clip"] for at in places))
                        self.assertTrue(set(finding["to_confirm"]) <= places)
        self.assertGreater(checked, 10_000)

    def test_a_read_round_is_a_candidate_until_a_person_confirms_the_rounds_it_lists(self):
        style = Style(attack_first_kill=0.95)
        find = lambda reviewed: report([line if line.map_key + (line.number,) not in reviewed else replace(line, reviewed=True)
                                        for line in saved(5, 3, style)[0]])
        before = find(set())
        top = next(line for line in before["highlights"] if line["topic"] == "first_kill")
        self.assertEqual((top["tell"], top["reviewed"], len(top["to_confirm"])), ("candidate_tell", 0, 3))
        self.assertIn("No reviewed round counts for this.", top["checked"])
        asked = {("series", before["rounds"][at]["map_game_id"], before["rounds"][at]["round_number"]) for at in top["to_confirm"]}
        after = one(find(asked), top["id"])
        self.assertEqual((after["tell"], after["reviewed"], after["to_confirm"]), ("confirmed_tell", 3, []))
        self.assertIn("would not stand out from the reviewed rounds alone", after["label"])
        self.assertIsNone(before["why_none"])


class RuleTests(unittest.TestCase):
    """What a round counts for is decided in round_facts alone."""

    KILLS = (kill(20, "A", "v"), kill(22, "w", "A"), kill(40, "B", "w"))

    def of(self, *rows, said=(), official=None, map_key="m", name="Ascent"):
        return round_facts(rows, said=said, record=official, target_key="us", opponent_key="them", map_key=map_key, official_map=name)

    def left_out(self, facts, name):
        findings = report([*facts, *self.of(row(12, kills=self.KILLS), map_key="other")])
        line = one(findings, name)
        return {reason["reason"]: [findings["rounds"][at]["round_number"] for at in reason["rounds"]] for reason in line["left_out"]}

    def test_a_round_is_left_out_with_the_reason_that_its_facts_give(self):
        late = notice(NoticeKind.KILL_TIME_LATE, f"late: {moment_text(22_000)}", 1, 17, 22.001)
        later = notice(NoticeKind.KILL_TIME_LATE, f"late: {moment_text(40_000)}", 1, 35, 40.001)
        first_late = notice(NoticeKind.KILL_TIME_LATE, f"late: {moment_text(20_000)}", 1, 15, 20.001)
        for name, line, said, first, answered in (
                ("nothing read", row(kills=()), (), {NO_KILL: [1]}, {NO_KILL: [1]}),
                ("no kill and no clip", row(kills=(), clip=None), (), {NO_KILL: [1]}, {NO_KILL: [1]}),
                ("no clip", row(kills=[{**line, "evidence_ids": []} for line in self.KILLS], clip=None), (), {NO_CLIP: [1]}, {NO_CLIP: [1]}),
                ("unread line first", row(kills=self.KILLS), [notice(NoticeKind.ROW_UNREAD, since=15, until=18)],
                 {"a kill line could not be read": [1]}, {"a kill line could not be read": [1]}),
                ("unread line later", row(kills=self.KILLS), [notice(NoticeKind.ROW_UNREAD, since=45, until=46)], {}, {}),
                ("answer in doubt", row(kills=self.KILLS), [notice(NoticeKind.ROW_UNREAD, since=24, until=25)], {},
                 {"a kill that matters here may be missing": [1]}),
                ("nameless first killer", row(kills=(kill(20, None, "v", killer_role="target_team"), *self.KILLS[1:])), (), {NO_NAME: [1]},
                 {"a kill that matters here has no name or is not certain": [1]}),
                ("late time", row(kills=self.KILLS), [late], {"the time of a kill is not exact, so another one may have been first": [1]},
                 {"the time of a kill is not exact, so another one may have been first": [1]}),
                ("late, and confirmed", row(kills=self.KILLS, person={"complete": True}), [late], {LATE_CONFIRMED: [1]}, {LATE_CONFIRMED: [1]}),
                ("the last one late, and confirmed", row(kills=self.KILLS, person={"complete": True}), [later], {}, {}),
                ("the first one late, and confirmed", row(kills=self.KILLS, person={"complete": True}), [first_late], {}, {}),
                ("read only after the end", row(kills=(kill(70, "A", "v"),)), (), {AFTER_THE_END: [1]}, {AFTER_THE_END: [1]}),
                ("a nameless one only after the end", row(kills=(kill(70, None, "v"),)), (), {NO_NAME: [1]}, {AFTER_THE_END: [1]}),
                ("confirmed, only after the end", row(kills=(kill(70, "A", "v"),), person={"complete": True}), (),
                 {AFTER_THE_END: [1]}, {AFTER_THE_END: [1]})):
            with self.subTest(name):
                facts = self.of({"clip": "end-1", **line}, said=said)
                self.assertEqual(self.left_out(facts, "first_kill:general"), first)
                self.assertEqual(self.left_out(facts, "first_death_answered:general"), answered)

    def test_the_record_and_a_person_come_before_the_app(self):
        other = played("them", "attack", [("A", "v"), ("w", "A"), ("B", "w")])
        both = lambda **changes: report(self.of(row(1, "us", kills=self.KILLS, **changes), official=record(other)))
        won = lambda findings: (one(findings, "won_after_first_kill:general")["count"], one(findings, "won_after_first_kill:general")["out_of"])
        self.assertEqual(won(both()), (0, 1))
        self.assertEqual(won(both(person={"winner": "them"})), (1, 1))
        checked = lambda **changes: one(both(**changes), "first_kill:general")["checked"]
        self.assertIn("The app read 1 of the 1 differently.", checked())
        # Here the app had read what the record says, and only a person says something else.
        self.assertIn("In 1 of the 1, a person said something else than the record.", checked(person={"winner": "them"}))
        self.assertNotIn("The app read 1", checked(person={"winner": "them"}))

    def test_one_player_more_is_unknown_where_a_late_kill_leaves_the_order_open(self):
        kills = (kill(20, "A", "v"), kill(30, "w", "A"), kill(33, "B", "w"), kill(50, "C", "x"))
        late = lambda second: [notice(NoticeKind.KILL_TIME_LATE, f"late: {moment_text(second * 1000)}", 1, second - 5, second + .001)]
        line = row(kills=kills, person={"complete": True})
        for second, known in ((33, False), (50, True), (20, True)):
            with self.subTest(second):
                findings = report(self.of(line, said=late(second)))
                found = one(findings, "won_with_one_more:general")
                self.assertEqual(bool(found), known)
                self.assertEqual(any("won_with_one_more" in item["kinds"] for item in findings["unanswered"]), not known)
                self.assertEqual(one(findings, "first_kill:general")["out_of"], 1)
        # Read after the end, but it can have happened before it.
        fact, = self.of(row(kills=(*kills, kill(63, "D", "y")), person={"complete": True}), said=late(63))
        self.assertEqual(fact.kills_known_until_ms, 58_000)

    def test_what_no_round_answers_is_said_once_with_the_main_reason(self):
        hidden = notice(NoticeKind.ROW_UNREAD, number=1, since=11, until=12)
        findings = report(self.of(row(1, kills=self.KILLS), row(2, kills=()), row(3, kills=()), said=[hidden]))
        self.assertIsNone(one(findings, "first_kill:general"))
        texts = [item["text"] for item in findings["unanswered"] if "first_kill" in item["kinds"]]
        self.assertEqual(len(texts), 1)
        self.assertTrue(texts[0].startswith("No round answers this: who gets the first kill, "), texts)
        self.assertIn(f"The main reason: {NO_KILL} (2 rounds).", texts[0])
        kinds = [kind for item in findings["unanswered"] for kind in item["kinds"]]
        self.assertEqual(len(kinds), len(set(kinds)))
        self.assertFalse(set(kinds) & {line["kind"] for line in everything(findings)})
        self.assertFalse(any(line["official_map"] and line["side"] for line in everything(findings)))

    def test_halves_skip_overtime(self):
        rows = [row(n, "us" if n > 24 else "them", "attack" if n <= 12 or n == 25 else "defense", self.KILLS) for n in range(1, 27)]
        findings = report(self.of(*rows))
        half, first = one(findings, "second_half:general"), one(findings, "first_of_half:general")
        self.assertEqual((half["count"], half["out_of"], first["count"], first["out_of"]), (0, 12, 0, 2))
        self.assertEqual(one(findings, "first_kill:general")["out_of"], 26)

    def test_two_recordings_are_one_map_and_what_they_disagree_about_is_not_known(self):
        rows = lambda game, *kills: self.of(*(row(n, kills=kills, game=game) for n in (1, 2)))
        same = report(rows("7", *self.KILLS) + rows("8", *self.KILLS))
        self.assertEqual((same["counted"], same["maps"]), (2, 1))
        last = kill(55, "x", "C")
        for name, second, known in (("a later kill of one", (*self.KILLS, last), {}),
                                    ("another answer", (self.KILLS[0], kill(22, "x", "A"), self.KILLS[2]), None)):
            with self.subTest(name):
                findings = report(rows("7", *self.KILLS) + rows("8", *second))
                self.assertEqual(one(findings, "first_kill:general")["out_of"], 2)
                answered = one(findings, "first_death_answered:general")
                self.assertEqual(answered and answered["left_out"], [] if known == {} else None)
        first = report(rows("7", *self.KILLS) + rows("8", kill(19, "x", "A"), *self.KILLS))
        self.assertIsNone(one(first, "first_kill:general"))
        self.assertEqual({one_["unknown"]["first_kill"] for one_ in map(vars, one_per_round(
            rows("7", *self.KILLS) + rows("8", kill(19, "x", "A"), *self.KILLS)))}, {RECORDINGS_DIFFER})

    def test_a_name_that_one_recording_could_not_read_says_nothing_against_the_other(self):
        unread = (kill(20, None, "v", killer_role="target_team"), *self.KILLS[1:])
        for facts in (self.of(row(1, kills=self.KILLS, game="7")) + self.of(row(1, kills=unread, game="8")),
                      self.of(row(1, kills=unread, game="8")) + self.of(row(1, kills=self.KILLS, game="7"))):
            findings = report(facts)
            self.assertEqual(one(findings, "first_kill:general")["out_of"], 1)
            self.assertEqual(one(findings, "first_death_answered:general")["left_out"], [])

    def test_what_a_person_confirmed_in_one_recording_is_what_counts(self):
        seen = self.of(row(1, kills=(self.KILLS[1], self.KILLS[2]), person={"complete": True}, game="7"))
        read = self.of(row(1, kills=self.KILLS, game="8"))
        for facts in (seen + read, read + seen):
            fact, = one_per_round(facts)
            self.assertEqual((fact.reviewed, fact.map_game_id, len(fact.kills)), (True, "7", 2))
        # Its clip is gone, so the other recording counts, and nobody confirmed what that one says.
        gone = self.of({**row(1, kills=self.KILLS, person={"complete": True}, game="7"), "observations": []})
        fact, = one_per_round(gone + read)
        self.assertEqual((fact.reviewed, fact.map_game_id), (False, "8"))

    def test_the_record_agrees_only_with_the_recording_that_was_held_against_it(self):
        kills = (kill(30, "A", "v"), kill(40, "w", "B"))
        whole = self.of(row(1, kills=kills), official=record(played()))
        part = self.of(row(1, kills=kills[:1], gaps=[gap(NoticeKind.VIEW_INTERRUPTED, 35, 45)], game="8"))
        for facts in (whole + part, part + whole):
            fact, = one_per_round(facts)
            self.assertEqual((fact.map_game_id, fact.agrees, len(fact.kills)), ("7", True, 2))
        # What a person confirmed is used first, and that recording was not compared.
        seen = self.of(row(1, kills=kills, person={"complete": True}, game="8"))
        fact, = one_per_round(whole + seen)
        self.assertEqual((fact.map_game_id, fact.agrees), ("8", None))

    def test_nothing_that_the_app_can_save_breaks_the_report(self):
        names = report(self.of(row(1, kills=self.KILLS)) + self.of(row(2, kills=self.KILLS), name="Bind"))
        self.assertEqual((names["counted"], names["highlights"], names["others"]), (0, [], []))
        self.assertIn("No round of these maps can be counted", names["why_none"])
        some = report(self.of(row(1, kills=self.KILLS)) + self.of(row(2, kills=self.KILLS), name="Bind")
                      + self.of(row(1, kills=self.KILLS), map_key="other"))
        self.assertEqual(one(some, "first_kill:general")["left_out"], [{"reason": NAMES_DIFFER, "rounds": [0, 1]}])
        odd = [row(1, None, None, ()), row(2, "us", "attack", (kill(20, None, None),)),
               row(3, "us", "attack", self.KILLS, live_start_ms=None, resolution_ms=None),
               row(4, "us", "defense", (kill(20, "A", "B"), kill(20, "v", "A"), kill(90, "A", "w")))]
        json.dumps(report(self.of(*odd)), allow_nan=False)


class LuckTests(unittest.TestCase):
    def test_equal_teams_seldom_get_a_highlight_from_rounds_with_gaps(self):
        wrong = Counter()
        for seed in range(60):
            for name, options in (("gaps", {"gaps": 0.4, "busy": 0.04}), ("record", {"gaps": 0.4, "busy": 0.06, "recorded": 0.5})):
                wrong[name] += bool(report(saved(seed, 3, **options)[0])["highlights"])
        self.assertLessEqual(max(wrong.values()), 5, wrong)


class ReportTests(PartCase):
    """Through a saved analysis and the report that is made from it."""

    @classmethod
    def setUpClass(cls):
        cls.built = cls.enterClassContext(app())
        cls.built.analysis()

    def test_the_report_has_the_findings_beside_its_counts(self):
        ours, theirs = TARGET[0], OPPONENT[0]
        lines = lambda: [round_(n, "us" if n % 2 else "them", "attack", ((3, ours, theirs), (5, OPPONENT[1], ours))) for n in range(1, 13)]
        game_ids = save_rounds(self.built, ("Ascent", lines()), ("Bind", lines()))
        part = self.part()
        findings = part["findings"]
        self.assertEqual((findings["counted"], findings["maps"], len(findings["rounds"])), (24, 2, 24))
        first = one(findings, "first_kill:general")
        self.assertEqual((first["count"], first["out_of"], first["tell"]), (24, 24, "candidate_tell"))
        self.assertIn("FNATIC got the first kill in 24 of 24 rounds.", first["sentence"])
        self.assertEqual({int(findings["rounds"][at]["map_game_id"]) for at in first["to_confirm"]}, set(game_ids))
        # Confirming what it asks for, by the route that a person has, makes it a Confirmed Tell. Taking one back undoes that.
        keys = [(int(line["map_game_id"]), self.key(line["round_number"], game_id=int(line["map_game_id"]), part=part))
                for line in (findings["rounds"][at] for at in first["to_confirm"])]
        for game_id, key in keys:
            self.correct_seen(game_id, key, {"complete": True})
        first = one(self.part()["findings"], "first_kill:general")
        self.assertEqual((first["tell"], first["reviewed"], first["to_confirm"]), ("confirmed_tell", 3, []))
        self.correct_seen(*keys[0], None)
        self.assertEqual(one(self.part()["findings"], "first_kill:general")["tell"], "candidate_tell")

    def correct_seen(self, game_id, key, change):
        line, = (line for line in self.part()["rounds"] if line["key"] == key and line["map_game_id"] == str(game_id))
        self.built.service().correct_reading(map_game_id=game_id, key=key, change=change, author="analyst", reason="Seen.", saw=line["state"])


if __name__ == "__main__":
    unittest.main()
