"""What a coach reads about the rounds that the app read, and that no round is counted wrongly or dropped in silence."""
from __future__ import annotations

import random
import unittest

from tests.test_round_facts import NAMES, THEM, US, gap, kill, notice, played, read, record, row
from wayfinder import round_facts as facts
from wayfinder.analysis.round_claims import MOST_UNKNOWN, NO_CLIP, round_claims
from wayfinder.notices import NoticeKind
from wayfinder.official_match import check_rounds
from wayfinder.round_facts import one_per_round

UNREAD = "a kill line could not be read"


def games(*maps):
    """Facts of several maps, each a name and its rows."""

    return [fact for place, (name, rows) in enumerate(maps)
            for fact in read(*({**line, "context": {"map_game_id": str(place), "official_map": name}} for line in rows), official_map=name)]


def numbers(rows):
    return [line["round_number"] for line in rows]


class WordTests(unittest.TestCase):
    def one(self, claims, kind="rounds_won", side="attack", player=None, official_map="Ascent"):
        claim, = (claim for claim in claims if (claim["kind"], claim["side"], claim["player"], claim["official_map"]) ==
                  (kind, side, player, official_map))
        self.assertEqual((claim["count"], claim["out_of"]), (len(claim["rounds"]), len(claim["rounds"]) + len(claim["against"])))
        return claim

    def texts(self, *maps, **which):
        claims = round_claims(games(*maps))
        return (self.one(claims, **which)["text"], self.one(claims, "first_kills", player="A", **which)["text"])

    def test_the_words_grow_with_the_evidence(self):
        won = lambda *wins: [row(number=number, winner="us" if win else "them",
                                 kills=[kill(30, "A", "v")] if win else [kill(30, "v", "A")]) for number, win in enumerate(wins, 1)]
        for wins, expected in (
                ([1], ("In round 1 on Ascent, they won on attack.", "In round 1 on Ascent, A had the first kill on attack.")),
                ([1, 1, 1], ("In rounds 1 to 3 on Ascent, they won on attack.", "In rounds 1 to 3 on Ascent, A had the first kill on attack.")),
                ([1, 1, 0, 0, 0], ("In rounds 1 and 2 on Ascent, they won on attack. They lost rounds 3 to 5 on Ascent.",
                                   "In rounds 1 and 2 on Ascent, A had the first kill on attack. Somebody else had it in rounds 3 to 5 on Ascent.")),
                ([1, 1, 1, 1, 0, 0], ("On Ascent, they won 4 of 6 rounds on attack.", "On Ascent, A had the first kill in 4 of 6 rounds on attack.")),
                ([1] * 9 + [0] * 6, ("On Ascent, they won 9 of 15 rounds on attack (60%).",
                                     "On Ascent, A had the first kill in 9 of 15 rounds on attack (60%)."))):
            with self.subTest(wins):
                self.assertEqual(self.texts(("Ascent", won(*wins))), expected)
        two = ("Ascent", won(1, 1)), ("Bind", won(0, 1))
        self.assertEqual(self.texts(*two, official_map=None), (
            "Over all maps, they won 3 of 4 rounds on attack.", "Over all maps, A had the first kill in 3 of 4 rounds on attack."))
        self.assertEqual(self.texts(("Ascent", won(1)), ("Bind", won(0, 1)), official_map=None)[0],
                         "In round 1 on Ascent and round 2 on Bind, they won on attack. They lost round 1 on Bind.")
        self.assertEqual(self.texts(("Ascent", won(1)), ("Ascent", won(1)))[0],
                         "In round 1 on Ascent and round 1 on another Ascent map, they won on attack.")

    def test_nothing_is_ever_told_as_zero(self):
        lost = games(("Ascent", [row(number=number, winner="them", kills=[kill(30, "v", "A")]) for number in range(1, 7)]))
        unknown = games(("Ascent", [row(winner=None, kills=())]))
        for name, known, won, first in (
                ("lost", lost, "In rounds 1 to 6 on Ascent, they lost on attack.",
                 "In rounds 1 to 6 on Ascent, they were on attack and the other team had the first kill."),
                ("unknown", unknown, "On Ascent, it is unknown how many rounds they won on attack. 1 round is left out.",
                 "On Ascent, the first kills on attack are unknown. 1 round is left out.")):
            with self.subTest(name):
                claims = round_claims(known)
                self.assertEqual([claim["text"] for claim in claims], [won, first])
                self.assertEqual([claim["count"] for claim in claims], [0, 0])
        self.assertEqual([numbers(claim["left_out"]) for claim in claims], [[1], [1]])
        self.assertEqual(round_claims([]), [])

    def test_a_sentence_names_at_most_six_rounds(self):
        lost = lambda count: [row(number=number, winner="them", kills=[kill(30, "v", "A")]) for number in range(1, 2 * count, 2)]
        for maps, won, first in (
                ([("Ascent", lost(6))], "In rounds 1, 3, 5, 7, 9 and 11 on Ascent, they lost on attack.",
                 "In rounds 1, 3, 5, 7, 9 and 11 on Ascent, they were on attack and the other team had the first kill."),
                ([("Ascent", lost(7))], "In 7 rounds on Ascent, they lost on attack.",
                 "In 7 rounds on Ascent, they were on attack and the other team had the first kill."),
                ([("Ascent", lost(4)), ("Bind", lost(3))], "In 7 rounds on 2 maps, they lost on attack.",
                 "In 7 rounds on 2 maps, they were on attack and the other team had the first kill.")):
            with self.subTest(won):
                claims = round_claims(games(*maps))[:2]
                self.assertEqual([claim["text"] for claim in claims], [won, first])
                self.assertEqual([len(claim["against"]) for claim in claims], [sum(len(rows) for _name, rows in maps)] * 2)

    def test_with_more_rounds_unknown_than_known_the_rounds_are_named(self):
        known = [row(number=number) for number in range(1, 5)]
        lost = [row(number=number, winner=None, kills=()) for number in range(5, 10)]
        claims = round_claims(games(("Ascent", known + lost[:4])))
        self.assertEqual(self.one(claims)["text"], "On Ascent, they won 4 of 4 rounds on attack. 4 rounds are left out.")
        claims = round_claims(games(("Ascent", known + lost)))
        self.assertEqual(self.one(claims)["text"], f"In rounds 1 to 4 on Ascent, they won on attack. {MOST_UNKNOWN} 5 rounds are left out.")
        self.assertEqual(self.one(claims, "first_kills", player="A")["text"],
                         f"In rounds 1 to 4 on Ascent, A had the first kill on attack. {MOST_UNKNOWN} 5 rounds are left out.")

    def test_every_reason_is_given_where_the_round_would_have_counted(self):
        known = read(row(), row(number=2, winner=None), row(number=3, side=None), row(number=4, kills=()),
                     row(number=5, side="defense"), row(number=6, kills=[kill(30, "A", "v", evidence_ids=[])]),
                     row(number=7, kills=(), clip="end"), row(number=8), said=[notice(NoticeKind.ROW_UNREAD, number=8)])
        reasons = lambda claim: {line["round_number"]: line["reason"] for line in claim["left_out"]}
        claims = round_claims(known)
        self.assertEqual(reasons(self.one(claims)), {2: facts.NO_WINNER, 3: facts.NO_SIDE, 4: NO_CLIP, 6: NO_CLIP})
        self.assertEqual(reasons(self.one(claims, side="defense")), {3: facts.NO_SIDE})
        first = self.one(claims, "first_kills", player="A")
        self.assertEqual(reasons(first), {3: facts.NO_SIDE, 4: facts.NO_KILL, 6: NO_CLIP, 7: facts.NO_KILL, 8: UNREAD})
        self.assertEqual(numbers(first["rounds"]), [1, 2])
        # A first kill shows its own clip, a round its end, and a round that is left out what there is to look at.
        self.assertEqual((first["rounds"][0]["clip"], self.one(claims)["rounds"][0]["clip"]), ("clip-30", "clip-40"))
        self.assertEqual([line["clip"] for line in first["left_out"]], ["clip-30", None, None, "end", "clip-40"])
        # Without any known side, both are told as unknown.
        self.assertEqual([(claim["side"], claim["out_of"], numbers(claim["left_out"])) for claim in round_claims(read(row(side=None)))],
                         [("attack", 0, [1]), ("defense", 0, [1])] * 2)

    def test_a_difference_from_the_record_is_told_with_the_count_it_changes(self):
        full = record(played(winner="us"), played(winner="us"))
        claims = round_claims(read(row(winner="them"), row(number=2, winner="them", person={"winner": "us"}), record=full))
        app = "The app read KOI as the winner of round 1. The official record says Fnatic, and that is counted."
        person = "A person says that KOI won round 2. The official record says Fnatic, and KOI is counted."
        self.assertEqual(self.one(claims)["text"],
                         "In round 1 on Ascent, they won on attack. They lost round 2 on Ascent. The sources disagree about 2 of these "
                         "rounds. A person counts first, then the official record, then what the app read.")
        for line, note in ((row(winner="them"), app), (row(number=2, winner="them", person={"winner": "us"}), person)):
            self.assertTrue(self.one(round_claims(read(line, record=full)))["text"].endswith(f" on attack. {note}"), note)
        twice = self.one(round_claims(read(row(winner="them", side="defense"), record=full)))["text"]
        self.assertIn("The sources disagree about one of these rounds.", twice)
        self.assertNotIn("record", self.one(claims, "first_kills", player="A")["text"])
        claims = round_claims([*read(row(winner="them"), record=full), *games(("Bind", [row()]))])
        self.assertIn(f"Ascent: {app}", self.one(claims, official_map=None)["text"])


class RemovedReadingsTests(unittest.TestCase):
    """Whatever is taken away from the readings, what is left is right, and what is missing is named."""

    def truth(self, rng):
        rounds = []
        for number in rng.sample(range(1, 30), rng.randint(1, 20)):
            seconds = sorted(rng.sample(range(11, 59), rng.randint(1, 6)))
            pairs = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in zip(rng.choices(US, k=9), rng.choices(THEM, k=9))]
            rounds.append({"number": number, "winner": rng.choice(("us", "them")), "side": rng.choice(("attack", "defense")),
                           "kills": [(second, *pair) for second, pair in zip(seconds, pairs)]})
        return sorted(rounds, key=lambda line: line["number"])

    def reading(self, rng, truth, game, recorded):
        """The saved row of one round after some of it was lost, with what the app says about that."""

        kills = [kill(*line) for line in truth["kills"]]
        gaps, said, changes = [], [], {}
        for lost in rng.sample(("winner", "side", "name", "kill", "kill", "clips", "nothing"), rng.randint(1, 4)):
            if lost in ("winner", "side"):
                changes[lost] = None
            elif lost == "name" and kills:
                value = rng.choice(kills)["attributes"]["vision_value"]
                value.update(killer=None, killer_role=None)
            elif lost == "kill" and kills:
                gone = kills.pop(rng.randrange(len(kills)))
                second, how = gone["timestamp_ms"] / 1000, rng.randrange(4 if recorded else 3)
                if how == 0:
                    gaps.append(gap(NoticeKind.VIEW_INTERRUPTED, second - 0.1, second + 1))
                elif how == 1:
                    said.append(notice(NoticeKind.ROW_UNREAD, number=truth["number"], since=second - 0.1, until=second + 4))
                elif how == 2:
                    said.append(notice(rng.choice((NoticeKind.ROW_LEFT_OUT, None)), number=truth["number"]))
                # Or nobody noticed, and only the record knows.
            elif lost == "clips":
                kills = [{**line, "evidence_ids": []} for line in kills]
        return row(number=truth["number"], kills=kills, gaps=gaps, game=game,
                   **{"winner": truth["winner"], "side": truth["side"], **changes}), said

    def test_a_count_is_right_or_the_round_is_named(self):
        counted = left_out = 0
        for seed in range(400):
            rng = random.Random(seed)
            recorded, known, right = rng.random() < 0.5, [], {}
            for place in range(rng.randint(1, 3)):
                game, truth = str(place), self.truth(rng)
                right.update({(game, line["number"]): line for line in truth})
                pairs = {line["number"]: played(line["winner"], line["side"], [pair for _second, *pair in line["kills"]]) for line in truth}
                full = record(*(pairs.get(number) or played() for number in range(1, 30))) if recorded else None
                for _recording in range(rng.randint(1, 2)):
                    rows, said = [], []
                    for line in truth:
                        if rng.random() < 0.9:
                            saved, notices = self.reading(rng, line, game, recorded)
                            rows.append(saved)
                            said += notices
                    if full:
                        rows, summary = check_rounds(rows, full, "us", kills_read=True, name_of=NAMES)
                    known += read(*rows, said=said, map_key=game, official_map="Ascent" if place < 2 else "Bind",
                                  record=full and {**full, "kills_compared": summary["kills_compared"]})
            present = {(fact.map_game_id, fact.number) for fact in known}
            claims = round_claims(one_per_round(known))
            named = {"rounds_won": set(), "first_kills": set()}
            for claim in claims:
                place = lambda line: (line["map_game_id"], line["round_number"])
                own, others, missing = ([place(line) for line in claim[name]] for name in ("rounds", "against", "left_out"))
                everywhere = [*own, *others, *missing]
                self.assertEqual(len(everywhere), len(set(everywhere)), (seed, claim))
                for ref, yes in (*((ref, True) for ref in own), *((ref, False) for ref in others)):
                    line = right[ref]
                    first = line["kills"][0][1]
                    answer = line["winner"] == "us" if claim["kind"] == "rounds_won" else (
                        first == claim["player"] if claim["player"] else first in US)
                    self.assertEqual((line["side"], answer), (claim["side"], yes), (seed, ref, claim["text"]))
                self.assertTrue(all(line["reason"] for line in claim["left_out"]))
                self.assertTrue(all(line["clip"] for line in (*claim["rounds"], *claim["against"])))
                # Every round of this side that the claim is about is in it.
                maps = {"Ascent": {"0", "1"}, "Bind": {"2"}, None: {"0", "1", "2"}}[claim["official_map"]]
                self.assertLessEqual({ref for ref in present if ref[0] in maps and right[ref]["side"] == claim["side"]},
                                     set(everywhere), (seed, claim))
                named[claim["kind"]].update(everywhere)
                counted, left_out = counted + len(own) + len(others), left_out + len(missing)
            self.assertEqual(named, {"rounds_won": present, "first_kills": present} if present else named, seed)
        self.assertGreater(min(counted, left_out), 5_000)  # Else this test proves little.


if __name__ == "__main__":
    unittest.main()
