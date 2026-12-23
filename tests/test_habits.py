import random
import unittest
from collections import Counter
from dataclasses import replace

from tools.habits import NO_HABIT, Style, page, play_map, play_series
from wayfinder.analysis.aggregate import RoundContext, RoundRef
from wayfinder.analysis.habits import (
    CAME_BACK, CUT_SHORT, ENDING_DOES_NOT_FIT, ENDING_UNKNOWN, KIND_ASKS, NO_END, NO_SIDE, NO_START, NO_WINNER, NOT_COMPLETE,
    OPPONENT, OTHER_DEATH, NOT_ANSWERABLE, ONE_MAP_OF_BOTH, PLANT_BEFORE_START, PLANT_RULE, PLANT_SITE, PLANT_TIME_UNKNOWN, PLANT_TOO_LATE, PLANT_UNKNOWN, RULE,
    SIDES_DISAGREE, SITE_UNKNOWN, SPIKE_NOT_READ, TARGET, TIME_NOT_EXACT, UNCHECKED_KINDS, UNSURE_KILL, HabitKill, HabitRound,
    find_habits,
)
from wayfinder.extraction.killfeed import add_trade_candidates
from wayfinder.extraction.observations import CombatEvent, DetectedFact, DetectorVersion, ObservationKind, TeamRole
from wayfinder.round_facts import Spike


def kills(text):
    """"12 a>B" is a kill at second 12. Small letters play for the Target Team, "?" is a name nobody could read."""

    rows = []
    for at, part in enumerate(filter(None, map(str.strip, text.split(",")))):
        time, names = part.split()
        killer, victim = names.split(">")
        role = lambda name: None if name == "?" else TARGET if name.islower() else OPPONENT
        rows.append(HabitKill(f"k{at}", int(float(time) * 1000), None if killer == "?" else killer,
                              None if victim == "?" else victim, role(killer), role(victim), evidence_ids=(f"clip-{at}",)))
    return tuple(rows)


def round_(number, text="", won=True, *, game="g1", map_="Ascent", side="attack", end=100, **options):
    context = RoundContext("window", game, number, number, map_, options.pop("team", "Owls"),
                           options.pop("opponent", "Rivers"), side, won=won, evidence_ids=(f"score-{game}-{number}",))
    rows = tuple(replace(kill, id=f"{game}-{number}-{kill.id}") for kill in kills(text))
    options = {"kills_known_until_ms": None, "live_start_ms": 0, "reviewed": True, **options}
    return HabitRound(context, rows, end_ms=None if end is None else end * 1000, **options)


def found(rounds, kind, scope="general"):
    report = find_habits(rounds)
    for row in (*report.highlights, *report.findings):
        if row.kind == kind and replace(row.scope, player=None).name == scope:
            return row
    return None


def pair(rounds, kind, scope="general"):
    row = found(rounds, kind, scope)
    return row and (row.count, row.total)


def out(rounds, kind, scope="general"):
    return dict(found(rounds, kind, scope).left_out)


def good_round():
    return round_(9, "10 A>a, 12 b>A")


class CountingTests(unittest.TestCase):
    def test_rounds_won_with_the_rounds_behind_it(self):
        rows = [round_(1), round_(2, won=False), round_(3), round_(4, won=None)]
        row = found(rows, "rounds_won")
        self.assertEqual((row.count, row.total, row.maps), (2, 3, 1))
        self.assertEqual(row.rounds, (RoundRef("g1", 1), RoundRef("g1", 3)))
        self.assertEqual(row.other_rounds, (RoundRef("g1", 2),))
        self.assertEqual(dict(row.left_out), {NO_WINNER: 1})
        self.assertEqual(row.sentence, "Owls won 2 of 3 rounds.")
        self.assertIn("Small sample (3 rounds on 1 map)", row.sureness)

    def test_first_rounds_of_a_half_and_second_halves(self):
        rows = [round_(n, won=n in (1, 2, 15, 25), side="attack" if n <= 12 else "defense") for n in range(1, 27)]
        self.assertEqual(pair(rows, "first_of_half"), (1, 2))
        self.assertEqual(pair(rows, "second_half"), (1, 12))  # Overtime is in no half.
        self.assertEqual(pair(rows, "rounds_won"), (4, 26))

    def test_first_kill_and_the_rounds_after_it(self):
        rows = [round_(1, "10 a>A"), round_(2, "10 a>A", won=False), round_(3, "9 A>a", won=False), round_(4, "")]
        self.assertEqual(pair(rows, "first_kill"), (2, 3))
        self.assertEqual(pair(rows, "won_after_first_kill"), (1, 2))
        self.assertEqual(pair(rows, "won_after_first_death"), (0, 1))
        self.assertEqual(found(rows, "won_after_first_kill").opponent, (1, 1))

    def test_a_team_kill_or_a_kill_after_the_end_is_no_first_kill(self):
        good = round_(9, "10 a>A")
        self.assertEqual(pair([round_(1, "10 b>a, 20 a>A"), good], "first_kill"), (1, 1))
        self.assertEqual(out([round_(1, "10 b>a, 20 a>A"), good], "first_kill"), {OTHER_DEATH: 1})
        self.assertEqual(pair([round_(1, "90 a>A", end=80), good], "first_kill"), (1, 1))
        self.assertEqual(pair([round_(1, "10 a>A, 10 B>b"), good], "first_kill"), (1, 1))
        self.assertEqual(out([round_(1, "10 B>b, 10 a>A"), good], "first_kill"), {UNSURE_KILL: 1})

    def test_the_shown_second_is_the_limit(self):
        rows = [round_(n, f"{time} a>A") for n, time in enumerate((10, 20.4, 30.4, 41, 50), 1)]
        early, late = (found(rows, kind, "side=attack") for kind in ("first_kill_early", "first_kill_late"))
        self.assertIn("within 20 seconds) in 1 of 5", early.sentence)
        self.assertIn("after 41 seconds) in 1 of 5", late.sentence)

    def test_every_sentence_about_a_side_or_map_names_it(self):
        report = find_habits(play_series(2))
        for row in (*report.highlights, *report.findings):
            if row.scope.side:
                self.assertRegex(row.sentence, "attack" if row.scope.side == "attack" else "defense")
            if row.scope.official_map:
                self.assertIn(row.scope.official_map, row.sentence)

    def test_first_kill_time_is_held_against_the_rounds_the_opponent_attacks(self):
        rows = [round_(n, f"{n} a>A") for n in range(1, 4)]
        rows += [round_(12 + n, f"{40 + n} a>A", side="defense") for n in range(1, 4)]
        row = found(rows, "first_kill_early", "side=attack")
        self.assertEqual((row.count, row.total, row.opponent), (2, 3, (0, 3)))
        self.assertIn("within 2 seconds", row.sentence)
        self.assertEqual(found(rows, "first_kill_late", "side=attack").opponent, (2, 3))
        self.assertIsNone(found(rows, "first_kill_early", "side=defense"))
        self.assertEqual(out([*rows, round_(4, "9 a>A", live_start_ms=None)], "first_kill_early", "side=attack"), {NO_START: 1})

    def test_an_answer_comes_from_a_teammate_within_five_seconds(self):
        cases = {"10 A>a, 15 b>A": 1, "10 A>a, 15.001 b>A": 0, "10 A>a, 12 b>B": 0, "10 A>a": 0, "10 A>a, 10 b>A": 0}
        for text, answered in cases.items():
            with self.subTest(text):
                self.assertEqual(pair([round_(1, text)], "deaths_answered"), (answered, 1))
                self.assertEqual(pair([round_(1, text)], "first_death_answered"), (answered, 1))

    def test_answers_agree_with_the_trades_of_the_killfeed_reader(self):
        rows = [replace(row, end_ms=row.end_ms + 10_000) for row in play_series(4)]
        trades = []
        for row in rows:
            facts = [DetectedFact(kill.id, "video", kill.time_ms, ObservationKind.KILL,
                                  CombatEvent(kill.killer, kill.victim, TeamRole(kill.killer_role), TeamRole(kill.victim_role)),
                                  DetectorVersion("made-up", "1"), 1.0, "killfeed", evidence=kill.evidence_ids)
                     for kill in row.kills]
            trades += [row.context.ref for fact in add_trade_candidates(facts)
                       if fact.kind == ObservationKind.TRADE and fact.value.team_role == TeamRole.TARGET]
        row = found(rows, "deaths_answered")
        self.assertGreater(len(trades), 20)
        self.assertEqual(row.count, len(trades))
        self.assertEqual(set(row.rounds), set(trades))

    def test_a_first_death_nobody_could_answer_leaves_the_round_out(self):
        good = round_(9, "10 A>a, 12 b>A")
        spike = round_(1, "10 A>a, 20 A>b, 22 c>A")
        spike = replace(spike, kills=(replace(spike.kills[0], cause="spike", killer=None, killer_role=None), *spike.kills[1:]))
        for row in (spike, round_(1, "10 b>a, 20 A>b, 22 c>A"), round_(1, "10 a>A, 11 A>b, 30 B>c, 32 a>B")):
            self.assertEqual(pair([row, good], "first_death_answered"), (1, 1))
            self.assertEqual(out([row, good], "first_death_answered"), {NOT_ANSWERABLE: 1})
            self.assertEqual(pair([row, good], "deaths_answered"), (2, 2))
        self.assertIn("deaths of Owls that a teammate could answer", found([good], "deaths_answered").sentence)

    def test_two_first_deaths_in_one_moment(self):
        self.assertEqual(pair([round_(1, "10 A>a, 10 B>b, 30 c>C")], "first_death_answered"), (0, 1))
        self.assertIsNone(pair([round_(1, "10 A>a, 10 B>b, 12 c>B")], "first_death_answered"))
        for text in ("10 A>a, 10 b>A", "10 b>A, 10 A>a"):  # The order in the list says nothing.
            self.assertEqual(pair([round_(1, text)], "deaths_answered"), (0, 1))

    def test_who_answers_and_who_dies_unanswered(self):
        rows = [round_(1, "10 A>a, 12 b>A, 30 B>b"), round_(2, "10 A>c, 12 b>A, 30 B>b")]
        self.assertEqual(found(rows, "answers_by").sentence, "Owls got 2 of its 2 answers to a teammate's death from b.")
        self.assertEqual(found(rows, "unanswered_death_of").scope.player, "b")
        self.assertEqual(pair(rows, "deaths_answered"), (2, 4))

    def test_a_death_nobody_could_answer_does_not_count(self):
        last = "10 A>a, 20 A>b, 30 A>c, 40 A>d, 50 A>e"
        self.assertEqual(pair([round_(1, last, end=50)], "deaths_answered"), (0, 4))
        self.assertEqual(pair([round_(1, "10 a>A, 11 A>b, 30 B>c")], "deaths_answered"), (0, 1))
        cut = round_(1, "10 A>a, 97 A>b")
        self.assertEqual(pair([cut], "deaths_answered"), (0, 1))
        self.assertEqual(out([cut], "deaths_answered"), {CUT_SHORT: 1})
        # Answered in time but with the clock cut short: left out as well, or answers would look more common.
        self.assertEqual(pair([round_(1, "10 A>a, 97 A>b, 98 c>A")], "deaths_answered"), (0, 1))
        # The last opponent died after the round was decided, so he does not decide it.
        after = round_(1, "10 a>B, 20 a>C, 30 a>D, 40 a>E, 48 A>a, 52 b>A", end=50)
        self.assertEqual(out([after, good_round()], "deaths_answered"), {CUT_SHORT: 1})

    def test_one_more_and_one_fewer_leave_out_the_first_kill(self):
        self.assertIsNone(pair([round_(1, "10 a>A")], "won_with_one_more"))
        self.assertEqual(pair([round_(1, "10 a>A, 20 B>a, 30 b>B")], "won_with_one_more"), (1, 1))
        self.assertEqual(pair([round_(1, "10 a>A, 20 B>a, 30 B>b", won=False)], "won_with_one_fewer"), (0, 1))
        self.assertEqual(pair([round_(1, "10 a>A, 20 b>B, 30 C>a")], "won_with_one_more"), (1, 1))
        # Later leads do not count, so the sentence says "first".
        turned = [round_(1, "10 A>a, 20 b>A, 30 A>b, 40 c>B, 50 c>C")]
        self.assertIsNone(pair(turned, "won_with_one_more"))
        self.assertIn("in which it was the first to have one player fewer", found(turned, "won_with_one_fewer").sentence)

    def test_last_player_is_the_first_team_down_to_one(self):
        text = "10 A>a, 20 A>b, 30 A>c, 40 A>d, 50 e>A, 60 e>B, 70 e>C, 80 e>D, 90 e>E"
        self.assertEqual(pair([round_(1, text)], "won_with_last_player"), (1, 1))
        self.assertIsNone(found([round_(1, text)], "won_with_last_player").opponent)
        # What happens after the round was decided changes no player count.
        self.assertIsNone(pair([round_(1, text, end=35)], "won_with_last_player"))


class GapTests(unittest.TestCase):
    def test_a_missing_kill_is_never_an_unanswered_death(self):
        rows = [round_(1, "10 A>a", kills_known_until_ms=0), round_(2, "10 A>a, 12 b>A")]
        self.assertEqual(pair(rows, "deaths_answered"), (1, 1))
        self.assertIsNone(found(rows, "unanswered_death_of"))
        for kind in ("first_kill", "first_death_answered", "deaths_answered"):
            self.assertEqual(out(rows, kind), {NOT_COMPLETE: 1}, kind)
        self.assertEqual(pair(rows, "rounds_won"), (2, 2))

    def test_kills_known_up_to_a_moment_count_up_to_that_moment(self):
        text = "10 A>a, 12 b>A, 30 B>b, 33 c>B"
        seen = lambda until: [round_(1, text, kills_known_until_ms=int(until * 1000)), round_(2)]
        self.assertEqual(pair(seen(10.5), "first_kill"), (0, 1))
        self.assertIsNone(pair(seen(10), "first_kill"))
        self.assertIsNone(pair(seen(15), "first_death_answered"))  # An earlier answer could be missing at second 15.
        self.assertEqual(pair(seen(15.1), "first_death_answered"), (1, 1))
        self.assertIsNone(pair(seen(34), "deaths_answered"))  # All deaths need the whole round.
        self.assertEqual(pair(seen(100.1), "deaths_answered"), (2, 2))
        self.assertEqual(pair(seen(30.1), "won_with_one_fewer"), (1, 1))
        gap = [round_(1, "10 a>A, 20 B>a, 30 b>B", kills_known_until_ms=15_000), round_(2, "10 a>A, 20 B>a, 30 b>B")]
        self.assertEqual((pair(gap, "won_with_one_more"), out(gap, "won_with_one_more")), ((1, 1), {NOT_COMPLETE: 1}))
        late = [round_(1, "10 A>a", kills_known_until_ms=90_000), round_(2, "10 a>A, 20 B>a, 30 b>B")]
        self.assertEqual(out(late, "won_with_one_more"), {NOT_COMPLETE: 1})
        # Known until the round was decided is as good as complete.
        self.assertEqual(out([replace(late[0], kills_known_until_ms=100_001), late[1]], "won_with_one_more"), {})
        self.assertEqual(out([round_(1, kills_known_until_ms=100_001), late[1]], "first_kill"), {})
        self.assertEqual(out([round_(1, kills_known_until_ms=90_000), late[1]], "first_kill"), {NOT_COMPLETE: 1})
        self.assertIsNone(found([HabitRound(late[0].context, late[0].kills, end_ms=100_000)], "first_kill"))

    def test_a_nameless_kill_counts_only_against_findings_it_could_change(self):
        late = [round_(1, "10 A>a, 40 ?>B")]
        self.assertEqual(pair(late, "first_kill"), (0, 1))
        self.assertEqual(pair(late, "first_death_answered"), (0, 1))
        close = [round_(1, "10 A>a, 13 b>?")]
        self.assertEqual(pair(close, "first_kill"), (0, 1))
        self.assertIsNone(found(close, "first_death_answered"))
        first = [round_(1, "10 ?>a, 40 a>B"), round_(2, "10 a>A")]
        self.assertEqual(out(first, "first_kill"), {UNSURE_KILL: 1})
        self.assertEqual(pair(first, "rounds_won"), (2, 2))

    def test_an_uncertain_kill_is_not_believed(self):
        row = round_(1, "10 a>A, 40 A>a")
        doubtful = replace(row, kills=(replace(row.kills[0], certain=False), row.kills[1]))
        self.assertIsNone(found([doubtful], "first_kill"))
        self.assertEqual(out([doubtful, round_(2, "9 a>A")], "first_kill"), {UNSURE_KILL: 1})

    def test_other_gaps_are_named(self):
        spike = round_(1, "10 a>A, 40 B>b")
        spike = replace(spike, kills=(replace(spike.kills[0], cause="spike", killer=None, killer_role=None), spike.kills[1]))
        good = round_(9, "10 a>A, 20 B>a, 30 b>B")
        self.assertEqual(out([spike, good], "first_kill"), {OTHER_DEATH: 1})
        self.assertEqual(out([round_(1, "10 A>a", end=None), good], "deaths_answered"), {NO_END: 1})
        twice = round_(1, "10 A>a, 20 a>A, 30 B>a")
        self.assertEqual(out([twice, good], "won_with_one_more"), {CAME_BACK: 1})
        self.assertEqual(out([round_(1, side="unknown"), good], "rounds_won", "side=attack"), {NO_SIDE: 1})

    def test_a_half_with_both_sides_has_no_known_side(self):
        rows = [round_(1), round_(2, side="defense"), round_(13, side="defense")]
        self.assertIsNone(found(rows, "rounds_won", "side=attack"))
        self.assertEqual(pair(rows, "rounds_won", "side=defense"), (1, 1))
        self.assertEqual(out(rows, "rounds_won", "side=defense"), {SIDES_DISAGREE: 2})
        overtime = [round_(25), round_(26, side="defense")]
        self.assertEqual(pair(overtime, "rounds_won", "side=attack"), (1, 1))

    def test_a_round_against_the_official_record_counts_with_what_its_best_source_says_and_is_named(self):
        rows = [round_(1, reviewed=False, official="app_differs"), round_(2, official="agrees"), round_(3)]
        row = found(rows, "rounds_won")
        self.assertEqual((row.total, row.agrees, row.app_differs), (3, 1, 1))
        self.assertIn("1 of 3 agree with the official record. The app read 1 of the 3 differently. 1 was not fully compared.", row.checked)
        person = found([replace(rows[0], official="person_differs"), *rows[1:]], "rounds_won").checked
        self.assertIn("In 1 of the 3, a person said something else than the record.", person)
        self.assertNotIn("The app read", person)
        self.assertIn("None was fully compared with the official record.", found(rows[2:], "rounds_won").checked)

    def test_a_time_that_may_be_late_is_no_measure_of_five_seconds(self):
        late = lambda text, at: replace(round_(1, text), kills=tuple(
            replace(kill, exact=place != at) for place, kill in enumerate(round_(1, text).kills)))
        good = round_(9, "10 A>a, 12 b>A")
        for text, at, exact in (("10 A>a, 12 b>A", 0, False), ("10 A>a, 12 b>A", 1, False), ("10 A>a, 19 b>A", 1, False),
                                ("10 A>a, 20.001 b>A", 1, True)):
            with self.subTest(text, at=at):
                rows = [late(text, at), good]
                self.assertEqual(out(rows, "first_death_answered"), {} if exact else {TIME_NOT_EXACT: 1})
                self.assertEqual(pair(rows, "first_kill"), (0, 2))
        self.assertEqual(out([late("10 A>a, 12 b>A", 0), good, round_(3, "9 a>A"), round_(4, "8 a>A")], "first_kill_early", "side=attack"), {TIME_NOT_EXACT: 1})

    def test_only_rounds_in_which_the_question_comes_up_lack_a_side_for_it(self):
        rows = [round_(1), *(round_(n, side="unknown") for n in range(2, 12)), round_(13, side="unknown")]
        self.assertEqual(out(rows, "first_of_half", "side=attack"), {NO_SIDE: 1})
        self.assertEqual(found(rows, "rounds_won", "side=attack").left_out_rounds[0][1][:2], (RoundRef("g1", 2), RoundRef("g1", 3)))

    def test_what_is_said_elsewhere_is_not_said_again(self):
        report = find_habits(play_series(1), said_elsewhere={"rounds_won", "first_kill_by"})
        kinds = {row.kind for row in (*report.highlights, *report.findings)}
        self.assertFalse(kinds & {"rounds_won", "first_kill_by"})
        self.assertIn("first_kill", kinds)


class MatchTests(unittest.TestCase):
    def test_two_map_games_on_one_map_stay_apart(self):
        rows = [round_(1), round_(1, game="g2", won=False)]
        row = found(rows, "rounds_won", "official_map=Ascent")
        self.assertEqual((row.count, row.total, row.maps), (1, 2, 2))
        self.assertIn("on Ascent (2 maps)", row.sentence)
        self.assertIsNone(row.elsewhere)
        rows.append(round_(1, game="g3", map_="Split"))
        self.assertEqual(found(rows, "rounds_won", "official_map=Ascent").elsewhere, (1, 1))

    def test_names_with_spaces_and_chinese_characters(self):
        rows = [round_(n, "10 a>A", team="夜 鹰 {战队}", opponent="River City") for n in (1, 2)]
        named = [replace(row, kills=tuple(replace(kill, killer=name) for kill in row.kills))
                 for row, name in zip(rows, ("小 明", " 小  明 "))]
        row = found(named, "first_kill_by")
        self.assertEqual(row.sentence, "夜 鹰 {战队} got 2 of its 2 first kills from 小 明.")

    def test_overtime_swaps_and_a_map_cut_short(self):
        rng = random.Random(5)
        rows = play_map(rng, "g1", "Haven", True) + play_map(rng, "g2", "Split", False, last_round=15)
        self.assertEqual(find_habits(rows).rounds, len(rows))
        cut = [row for row in rows if row.context.map_game_id == "g2"]
        self.assertEqual(found(rows, "second_half").total, sum(12 < row.context.round_number <= 24 for row in rows))
        self.assertEqual(found(rows, "rounds_won", "official_map=Split").total, 15)
        self.assertIsNone(found(rows, "rounds_won", "official_map=Split/side=defense"))  # Too little to say anything.
        self.assertEqual(len(cut), 15)

    def test_every_count_adds_up_and_swapping_the_teams_mirrors_it(self):
        rows = play_series(3, missed=0.1)
        roles = {TARGET: OPPONENT, OPPONENT: TARGET}
        swapped = [replace(row, context=replace(row.context, target_team=row.context.opponent, opponent=row.context.target_team,
                                                won=not row.context.won,
                                                side="attack" if row.context.side == "defense" else "defense"),
                           kills=tuple(replace(kill, killer_role=roles[kill.killer_role], victim_role=roles[kill.victim_role])
                                       for kill in row.kills)) for row in rows]
        ours, theirs = find_habits(rows), find_habits(swapped)
        other = {row.id: row for row in (*theirs.highlights, *theirs.findings)}
        for row in (*ours.highlights, *ours.findings):
            self.assertLessEqual(len(row.rounds), row.count)
            self.assertLessEqual(row.count, row.total)
            if row.opponent and row.scope.player is None and row.id in other:
                self.assertEqual(row.opponent, (other[row.id].count, other[row.id].total), row.id)

    def test_wrong_input_is_refused(self):
        for rows in ([], [round_(1), round_(1)], [round_(1), round_(2, team="Others")],
                     [round_(1), round_(2, map_="Split")]):
            with self.subTest(len(rows)), self.assertRaises(ValueError):
                find_habits(rows)
        with self.assertRaises(ValueError):
            round_(1, official="yes")


def first_kills(games=("g1", "g2"), rounds=24, **options):
    """The Target Team gets every first kill, always by the same player."""

    return [round_(n, "10 a>A, 30 B>b", won=n % 2 == 0, game=game, side="attack" if n <= 12 else "defense", **options)
            for game in games for n in range(1, rounds + 1)]


class TrustTests(unittest.TestCase):
    def test_app_read_rounds_make_a_candidate_and_name_the_rounds_to_open(self):
        report = find_habits(first_kills(reviewed=False))
        row = next(row for row in report.highlights if row.kind == "first_kill")
        self.assertEqual((row.tell, row.reviewed, row.agrees, row.reviewed_only), ("candidate_tell", 0, 0, "nothing"))
        self.assertEqual(len(row.to_confirm), 3)
        self.assertEqual({ref.map_game_id for ref in row.to_confirm}, {"g1", "g2"})
        self.assertIn("stays a Candidate Tell until a person confirms 3 more", row.checked)
        # Confirming exactly those rounds is enough.
        rows = [replace(item, reviewed=item.context.ref in row.to_confirm) for item in first_kills(reviewed=False)]
        confirmed = found(rows, "first_kill")
        self.assertEqual((confirmed.tell, confirmed.to_confirm, confirmed.reviewed), ("confirmed_tell", (), 3))
        for ref in row.to_confirm:
            fewer = [replace(item, reviewed=item.reviewed and item.context.ref != ref) for item in rows]
            again = found(fewer, "first_kill")
            self.assertEqual((again.tell, len(again.to_confirm)), ("candidate_tell", 1))

    def test_nothing_stands_out_from_one_map(self):
        rows = first_kills(("g1",))
        report = find_habits(rows)
        self.assertEqual(report.highlights, ())
        row = found(rows, "first_kill")
        self.assertEqual((row.count, row.total, row.stands_out, row.tell), (24, 24, None, None))
        self.assertIn("one map only", row.sureness)
        both = [replace(row, kills=kills("10 a>A" if row.context.round_number % 2 else "10 A>b")) for row in rows]
        for kind in ("first_kill_by", "second_half"):
            self.assertIn("one map only", found(both, kind).sureness)

    def test_a_pattern_seen_on_one_of_two_maps_is_a_candidate(self):
        rows = first_kills(("g1",)) + [round_(n, "10 A>a, 30 b>B", game="g2") for n in range(1, 3)]
        row = found(rows, "first_kill")
        self.assertEqual((row.stands_out, row.tell, row.label), ("often", "candidate_tell", "Candidate Tell"))

    def test_a_pattern_the_reviewed_rounds_deny_is_never_confirmed(self):
        def rows(shown):
            """72 rounds, 16 of them reviewed. The pattern shows in `shown` of those 16 and in all others."""

            return [round_(n, "10 a>A, 30 B>b" if n > 8 or n <= shown else "10 A>a, 30 b>B", won=n % 2 == 0, game=game,
                           side="attack" if n <= 12 else "defense", reviewed=n <= 8 and game != "g3")
                    for game in ("g1", "g2", "g3") for n in range(1, 25)]

        row = found(rows(2), "first_kill")
        self.assertEqual((row.stands_out, row.reviewed_only, row.tell), ("often", "flips", "candidate_tell"))
        self.assertIn("the reviewed rounds alone point the other way", row.checked)
        # Two of the rounds that show it are reviewed. A third would not make it a Confirmed Tell, so none is asked for.
        row = found(rows(1), "first_kill")
        self.assertEqual((row.reviewed_only, row.tell, row.to_confirm), ("flips", "candidate_tell", ()))
        self.assertIn("stays a Candidate Tell until more rounds are reviewed", row.checked)
        row = found(rows(5), "first_kill")
        self.assertEqual((row.stands_out, row.reviewed_only, row.tell), ("often", "fades", "confirmed_tell"))
        self.assertEqual(row.label, "Confirmed Tell, but it would not stand out from the reviewed rounds alone")

    def test_another_player_in_the_reviewed_rounds_is_named_as_that(self):
        rows = [replace(row, reviewed=True, kills=kills("10 c>A, 30 B>b")) if row.context.round_number == 5 else row
                for row in first_kills(reviewed=False)]
        row = found(rows, "first_kill_by")
        self.assertEqual(row.reviewed_only, "other_player")
        self.assertIn("another player would lead", row.checked)

    def test_a_player_who_does_not_lead_in_the_reviewed_rounds_is_never_confirmed(self):
        # Three reviewed rounds on two maps show the player, and five show another one.
        rows = [replace(row, reviewed=row.context.round_number <= 4,
                        kills=kills("10 c>A, 30 B>b") if row.context.round_number <= (2 if row.context.map_game_id == "g1" else 3)
                        else row.kills) for row in first_kills(reviewed=False)]
        # The opponent's first kills are spread over its players.
        rows += [round_(n, f"10 {'ABCDE'[n % 5]}>a, 30 b>B", game="g3", reviewed=False) for n in range(1, 25)]
        row = found(rows, "first_kill_by")
        self.assertEqual((row.stands_out, row.reviewed_only, row.tell, row.to_confirm),
                         ("often", "other_player", "candidate_tell", ()))

    def test_a_finding_that_was_never_compared_does_not_say_luck(self):
        row = found(first_kills(), "rounds_won")
        self.assertIsNone(row.chance)
        self.assertIn("Not checked against luck", row.sureness)
        self.assertNotIn("Could be luck", row.sureness)

    def test_agreement_with_the_official_record_is_counted_and_asked_first(self):
        rows = [replace(row, official="agrees") if row.context.round_number in (7, 8) else row
                for row in first_kills(reviewed=False)]
        row = found(rows, "first_kill")
        self.assertEqual(row.agrees, 4)
        self.assertTrue({ref.round_number for ref in row.to_confirm} <= {7, 8})
        self.assertIn("A person reviewed 0 of the 48 rounds behind this. 4 of 48 agree with the official record.", row.checked)

    def test_a_finding_that_flips_without_unreviewed_rounds_says_so(self):
        rows = first_kills(reviewed=False)
        rows = [replace(row, reviewed=True, kills=kills("10 A>a, 30 b>B")) if row.context.round_number in (3, 4) else row
                for row in rows]
        row = found(rows, "won_after_first_kill")
        self.assertEqual(row.reviewed_only, "nothing")
        flipped = found(rows, "first_kill")
        self.assertEqual((flipped.stands_out, flipped.reviewed_only), ("often", "flips"))
        few = [replace(row, reviewed=row.context.round_number == 3) for row in first_kills(reviewed=False)]
        self.assertEqual(found(few, "first_kill").reviewed_only, "fades")
        # On one side there is something to hold it against: here the reviewed rounds say the opposite.
        sides = [round_(n, "10 a>A" if (n <= 12) != (n in (1, 2, 13, 14)) else "10 A>a", game=game,
                        side="attack" if n <= 12 else "defense", reviewed=n in (1, 2, 13, 14))
                 for game in ("g1", "g2") for n in range(1, 25)]
        flipped = found(sides, "first_kill", "side=attack")
        self.assertEqual((flipped.count, flipped.total, flipped.reviewed_only), (20, 24, "flips"))
        self.assertIn("the reviewed rounds alone point the other way", flipped.checked)
        self.assertIsNone(found(first_kills(), "first_kill").reviewed_only)

    def test_a_result_is_never_a_tell(self):
        rows = [round_(n, won=n <= 12 or n % 2 == 0, game=game, map_=game, side="attack" if n <= 12 else "defense")
                for game in ("g1", "g2", "g3") for n in range(1, 25)]
        row = found(rows, "rounds_won", "side=attack")
        self.assertEqual((row.stands_out, row.tell, row.label, row.to_confirm), ("often", None, "", ()))
        # It asks for the same rounds to be confirmed as a Tell would.
        row = found([replace(row, reviewed=False) for row in rows], "rounds_won", "side=attack")
        self.assertEqual((row.tell, len(row.to_confirm), len({ref.map_game_id for ref in row.to_confirm})), (None, 3, 2))
        self.assertIn("A person should confirm 3 more before you build on it.", row.checked)

    def test_the_score_is_no_highlight(self):
        rows = [round_(n, won=game != "g3", game=game, map_="Split" if game == "g3" else "Ascent")
                for game in ("g1", "g2", "g3") for n in range(1, 13)]
        for scope in ("general", "official_map=Ascent"):
            self.assertIsNone(found(rows, "rounds_won", scope).stands_out)


class LuckTests(unittest.TestCase):
    def test_teams_without_habits_get_a_highlight_in_at_most_one_of_twenty_reports(self):
        wrong = sum(bool(find_habits(play_series(seed, missed=0.03)).highlights) for seed in range(60))
        self.assertLessEqual(wrong, 3)

    def test_a_player_who_opens_as_often_as_the_opponents_opener_is_no_highlight(self):
        style = Style(opener_share=0.4)
        wrong = sum(any(row.scope.player for row in find_habits(play_series(seed, 3, style)).highlights) for seed in range(40))
        self.assertLessEqual(wrong, 2)

    def test_few_complete_rounds_are_no_comparison(self):
        """Seen in a real series: 12 of 67 rounds complete, and one player the first to die in 7 of 10 of them."""

        rows = []
        for n in range(67):
            victim = "a" if n < 7 else "b"
            text = f"10 A>{victim}" if n < 10 else "10 a>A" if n == 10 else "10 a>B"
            rows.append(round_(n // 3 + 1, text, won=n % 2 == 0, game=f"g{n % 3}", side="attack" if n < 36 else "defense",
                               kills_known_until_ms=None if n < 12 else 0))
        row = found(rows, "first_death_of")
        self.assertEqual((row.count, row.total, row.opponent), (7, 10, (1, 2)))
        self.assertEqual((row.stands_out, row.tell), (None, None))
        self.assertIn("More than half of the rounds that could count for this finding were left out", row.sureness)

    def test_a_report_without_highlights_says_why(self):
        one, few = play_series(3, 1), [round_(n, "10 a>A", game=game) for game in ("g1", "g2") for n in range(1, 4)]
        gaps = [replace(row, kills_known_until_ms=0) for row in play_series(3, 2)]
        for rows, words in ((one, "All rounds that count are from one map"), (few, "at least two maps, at least 10 cases"),
                            ([*first_kills(("g1",)), round_(1, "10 a>A", game="other", won=None, kills_known_until_ms=0)], "All rounds that count are from one map"),
                            (gaps, "rounds the first kill is not known, so little can be said about kills"), (play_series(4, 3), "luck could explain every one of them")):
            with self.subTest(words):
                report = find_habits(rows)
                self.assertEqual(report.highlights, ())
                self.assertIn(words, report.why_none)
        self.assertIsNone(find_habits(first_kills()).why_none)

    def test_a_question_that_no_round_answers_is_said_once(self):
        rows = [round_(n, "10 a>A" if n < 3 else "", game=game, kills_known_until_ms=0 if n >= 3 else 11_000)
                for game in ("g1", "g2") for n in range(1, 9)]
        asked = dict(find_habits(rows).unanswered)
        self.assertNotIn("first_kill", asked)
        self.assertEqual({reason: len(refs) for reason, refs in asked["won_after_first_death"]}, {NOT_COMPLETE: 12})
        self.assertEqual(find_habits([round_(1, "10 a>A, 12 B>a")]).unanswered, ())  # Not asked is not unknown.
        nothing = find_habits([round_(n, won=None, kills_known_until_ms=0, game=game) for game in ("g1", "g2") for n in (1, 2)])
        self.assertIn("No round answers any of the questions", nothing.why_none)

    def test_a_finding_that_one_or_two_misread_rounds_could_undo_says_so(self):
        """What it says is held against the whole report made again with one or two rounds read the other way."""

        def rows(theirs, reviewed=False):
            """The opponent gets the first kill in `theirs` of 32 rounds."""

            return [round_(n, "10 A>a, 30 b>B" if 16 * at + n <= theirs else "10 a>A, 30 B>b", won=n % 2 == 0, game=game,
                           side="attack" if n <= 8 else "defense", reviewed=reviewed)
                    for at, game in enumerate(("g1", "g2")) for n in range(1, 17)]

        kinds = Counter()
        for theirs in range(12):
            row = found(rows(theirs), "first_kill")
            if not row.stands_out:
                self.assertIsNone(found(rows(theirs + 1), "first_kill").stands_out)
                continue
            kinds[row.fragile] += 1
            still = [found(rows(theirs + more), "first_kill").stands_out for more in (1, 2)]
            self.assertEqual(row.fragile, None in still, theirs)
            self.assertEqual("one or two misread rounds could undo this" in row.sureness, row.fragile)
            self.assertFalse(found(rows(theirs, reviewed=True), "first_kill").fragile)
        self.assertTrue(kinds[True] and kinds[False], kinds)
        # Of a player too: whoever just stands out is undone by two rounds of another one.
        def first_deaths(his):
            names = "a" * his + "bcde" * 5
            lines = [round_(n // 2 + 1, f"10 {'ABCDE'[n % 5]}>{name}", game=f"g{n % 2}", reviewed=False) for n, name in enumerate(names[:24])]
            lines += [round_(13 + n // 2, f"10 {'abcde'[n % 5]}>{'ABCDE'[n % 5]}", game=f"g{n % 2}", side="defense", reviewed=False)
                      for n in range(24)]
            return found(lines, "first_death_of")

        shown = [row for row in map(first_deaths, range(8, 24)) if row.stands_out]
        self.assertTrue(shown[0].fragile and not shown[-1].fragile, [(row.count, row.fragile) for row in shown])
        self.assertEqual([row.fragile for row in shown], sorted((row.fragile for row in shown), reverse=True))

    def test_the_limits_for_a_comparison(self):
        def report(lost, theirs):
            """`theirs` rounds in which the opponent loses the first player, 20 in which the Target Team does, `lost` unknown."""

            rows = [round_(n // 2 + 1, "10 A>a" if n < 20 else f"10 a>{'ABCDE'[n % 5]}", game=f"g{n % 2}",
                           side="attack" if n < 24 else "defense") for n in range(20 + theirs)]
            rows += [round_(n + 1, "10 A>a", game="h", side="attack" if n < 12 else "defense", kills_known_until_ms=0)
                     for n in range(24)][:lost]
            return found(rows, "first_death_of")

        self.assertEqual(report(0, 10).stands_out, "often")
        self.assertIsNone(report(0, 9).stands_out)
        self.assertIn("fewer than 10 cases for Rivers", report(0, 9).sureness)
        self.assertEqual(report(20, 20).stands_out, "often")  # Exactly half left out.
        self.assertIsNone(report(20, 19).stands_out)

    def test_the_weaker_of_two_comparisons_counts(self):
        def rows(defense):
            """First kills in 11 of 12 attack rounds and in `defense` of 12 defense rounds, on each of four maps."""

            return [round_(n, "10 a>A" if (n <= 11 if n <= 12 else n - 12 <= defense) else "10 A>a", game=f"g{game}",
                           side="attack" if n <= 12 else "defense") for game in range(4) for n in range(1, 25)]

        # As often on defense: far above the opponent on attack, but not special to attack.
        self.assertIsNone(found(rows(11), "first_kill", "side=attack").stands_out)
        self.assertEqual(found(rows(6), "first_kill", "side=attack").stands_out, "often")

    def test_sides_are_compared_map_by_map(self):
        """Both sides always answer on two maps and never on two others. Only the number of rounds differs."""

        rows = []
        for game, text, attack, defense in (("g1", "10 A>a, 12 b>A", 12, 2), ("g2", "10 A>a, 30 b>B", 2, 12),
                                            ("g3", "10 A>a, 12 b>A", 12, 2), ("g4", "10 A>a, 30 b>B", 2, 12)):
            rows += [round_(n, text, game=game) for n in range(1, attack + 1)]
            rows += [round_(12 + n, text, game=game, side="defense") for n in range(1, defense + 1)]
        row = found(rows, "first_death_answered", "side=attack")
        self.assertEqual((row.count, row.total, row.elsewhere), (24, 28, (4, 28)))
        self.assertIsNone(row.stands_out)

    def test_seldom_shows_the_rounds_without_it_and_its_own_advice(self):
        often = found(first_kills(), "first_kill")
        seldom = found([replace(row, kills=kills("10 A>a, 30 b>B")) for row in first_kills()], "first_kill")
        self.assertEqual((often.stands_out, often.count, len(often.pattern_rounds)), ("often", 48, 48))
        self.assertEqual((seldom.stands_out, seldom.count, len(seldom.pattern_rounds)), ("seldom", 0, 48))
        self.assertEqual(seldom.pattern_rounds, seldom.other_rounds)
        self.assertIn("prepare for that fight", often.suggestion)
        self.assertIn("looking for the first fight", seldom.suggestion)

    def test_five_players_could_have_been_the_top_one(self):
        names = ["abcde"[0 if n < 9 else 1 + n % 4] + ">A" if n < 20 else "ABCDE"[n % 5] + ">a" for n in range(120)]
        rows = [round_(n // 5 + 1, f"10 {name}", game=f"g{n % 5}", side="attack" if n < 60 else "defense")
                for n, name in enumerate(names)]
        row = found(rows, "first_kill_by")
        self.assertEqual((row.count, row.total, row.opponent), (9, 20, (20, 100)))
        # Exactly: 9 or more of 20 at one in five is 0.00998, and any of five players could have had them.
        self.assertAlmostEqual(row.chance, 0.0499, places=3)

    def test_the_page_says_what_each_finding_is_held_against(self):
        for words in ("over all rounds is held against the opponent", "side or one map", "also against the team's own other rounds",
                      "opponent's attack rounds", "equal share of five", "one-sided"):
            self.assertIn(words, RULE)

    def test_a_planted_habit_is_found(self):
        style = Style(attack_wait_s=20.0)
        hits = sum(any(row.topic == "pace" for row in find_habits(play_series(seed, 3, style)).highlights) for seed in range(20))
        self.assertGreaterEqual(hits, 16)

    def test_at_most_five_highlights_and_one_for_each_topic(self):
        style = Style(attack_first_kill=0.95, answers=0.95, attack_wait_s=30.0, first_kill_player=0.9)
        report = find_habits(play_series(1, 8, style))
        self.assertEqual(len(report.highlights), 5)
        self.assertEqual(len({row.topic for row in report.highlights}), 5)
        self.assertEqual(sorted(row.chance for row in report.highlights), [row.chance for row in report.highlights])
        self.assertTrue(all(row.suggestion for row in report.highlights))
        self.assertFalse(any(row.suggestion for row in report.findings))

    def test_no_percentages_and_no_words_about_what_the_app_does_not_know(self):
        report = find_habits(play_series(1, 8, Style(attack_first_kill=0.95, answers=0.95)))
        for row in (*report.highlights, *report.findings):
            text = " ".join(filter(None, (row.sentence, row.comparison, row.sureness, row.checked, row.suggestion)))
            self.assertNotRegex(text.casefold(), r"%|percent|smoke|flash|ability|econom|\bsite\b|\bbuy\b")

    def test_the_page_escapes_names(self):
        rows = [replace(row, context=replace(row.context, target_team="<b>Owls")) for row in play_series(1, 3, NO_HABIT)]
        text = page(find_habits(rows), rows)
        self.assertIn("&lt;b&gt;Owls", text)
        self.assertNotIn("<b>Owls", text)


def plant(second=30, site="A", ending="detonation", **changes):
    return Spike(**{"planted": True, "plant_ms": second and second * 1000, "site": site, "ending": ending, **changes})


NO_PLANT = Spike(False, ending="time")


def plants_on(ours, theirs, maps=2, **options):
    """On each of these games of Ascent, the Target Team plants once for each letter of ours, and the opponent for each of theirs."""

    return [round_(n, game=f"g{game}", side=side, plant=plant(site=site), **options)
            for game in range(maps) for first, side, sites in ((1, "attack", ours), (13, "defense", theirs))
            for n, site in enumerate(sites, first)]


def about_plants(report):
    return [row for row in (*report.highlights, *report.findings) if row.kind in UNCHECKED_KINDS]


class PlantTests(unittest.TestCase):
    def test_every_question_about_the_spike_counts_its_own_rounds(self):
        rows = [
            round_(1, plant=plant(20, "A", "detonation")),
            round_(2, plant=plant(30, "B", "elimination")),
            round_(3, plant=plant(40, "A", "defuse"), won=False),
            round_(4, plant=NO_PLANT, won=False),
            round_(5, plant=Spike(False, ending="elimination")),
            round_(13, side="defense", plant=plant(50, "B", "defuse")),
            round_(14, side="defense", plant=plant(60, "B", "detonation"), won=False),
            round_(15, side="defense", plant=NO_PLANT),
        ]
        for kind, scope, count, theirs in (
                ("planted", "side=attack", (3, 5), (2, 3)), ("won_after_plant", "side=attack", (2, 3), (1, 2)),
                ("won_after_other_plant", "side=defense", (1, 2), (1, 3)), ("plant_exploded", "side=attack", (1, 3), (1, 2)),
                ("plant_defused", "side=attack", (1, 3), (1, 2)), ("plant_won_by_kills", "side=attack", (1, 3), (0, 2)),
                # The thirds of 20, 30, 40, 50 and 60 seconds end at 30 and 50.
                ("plant_early", "side=attack", (2, 3), (0, 2)), ("plant_late", "side=attack", (0, 3), (1, 2))):
            with self.subTest(kind):
                row = found(rows, kind, scope)
                self.assertEqual(((row.count, row.total), row.opponent, row.left_out), (count, theirs, ()))
        sites = {row.id: (row.count, row.total, row.opponent) for row in find_habits(rows).findings if row.kind == PLANT_SITE}
        self.assertEqual(sites, {"plant_site:official_map=Ascent/site=A": (2, 3, (0, 2)), "plant_site:official_map=Ascent/site=B": (1, 3, (2, 2))})
        row = found(rows, "planted", "side=attack")
        self.assertEqual((row.sentence, row.comparison), ("Owls planted the Spike in 3 of 5 attack rounds.", "Rivers on attack: 2 of 3."))
        self.assertEqual([ref.round_number for ref in row.rounds], [1, 2, 3])
        self.assertIn("(within 30 seconds)", found(rows, "plant_early", "side=attack").sentence)
        self.assertEqual(found(rows, PLANT_SITE, "official_map=Ascent").sentence, "Owls planted on A in 2 of 3 plants on Ascent.")

    def test_a_round_that_cannot_answer_is_left_out_with_its_reason_and_never_counted(self):
        kinds = {"planted": 1, "won_after_plant": 1, "plant_early": 1, "plant_exploded": 1, PLANT_SITE: 1}
        for name, line, reasons in (
                ("never read", {"plant": None}, dict.fromkeys(kinds, SPIKE_NOT_READ)),
                ("plant unknown", {"plant": Spike(None)}, dict.fromkeys(kinds, PLANT_UNKNOWN)),
                ("reason of the source", {"plant": Spike(None, unknown={"planted": "why"})}, dict.fromkeys(kinds, "why")),
                ("too late", {"plant": plant(101)}, dict.fromkeys(kinds, PLANT_TOO_LATE)),
                ("time unknown", {"plant": plant(None)}, {"plant_early": PLANT_TIME_UNKNOWN}),
                ("before the start", {"plant": plant(5), "live_start_ms": 6_000}, {"plant_early": PLANT_BEFORE_START}),
                ("start unknown", {"plant": plant(), "live_start_ms": None}, {"plant_early": NO_START}),
                ("site unknown", {"plant": plant(site=None)}, {PLANT_SITE: SITE_UNKNOWN}),
                ("ending unknown", {"plant": plant(ending=None)}, {"plant_exploded": ENDING_UNKNOWN}),
                ("winner unknown", {"plant": plant(), "won": None}, {"won_after_plant": NO_WINNER, "plant_exploded": NO_WINNER}),
                ("attackers dead", {"plant": plant(ending="elimination"), "won": False}, {"plant_exploded": ENDING_DOES_NOT_FIT}),
                ("exploded and lost", {"plant": plant(), "won": False}, {"plant_exploded": ENDING_DOES_NOT_FIT}),
                ("side unknown", {"plant": plant(), "side": "unknown"}, dict.fromkeys(kinds, NO_SIDE)),
                ("side unknown, no plant", {"plant": NO_PLANT, "side": "unknown"}, {"planted": NO_SIDE}),
                ("no plant", {"plant": NO_PLANT}, {}),
                ("at the last moment", {"plant": plant(100)}, {})):
            rows = [round_(1, plant=plant()), round_(2, plant=plant()), round_(3, plant=plant()), round_(30, **line)]
            for kind in kinds:
                with self.subTest(name, kind=kind):
                    row = found(rows, kind, "official_map=Ascent" if kind == PLANT_SITE else "side=attack")
                    self.assertEqual(dict(row.left_out), {reasons[kind]: 1} if kind in reasons else {})
                    self.assertEqual(30 in {ref.round_number for ref in (*row.rounds, *row.other_rounds)},
                                     kind not in reasons and (kind == "planted" or line["plant"] is not NO_PLANT))

    def test_a_site_never_stands_out(self):
        rows = plants_on("AAAAAAAAAAAA", "BCBCBCBCBCBC", 5)
        rows += [replace(row, context=replace(row.context, map_game_id="h", official_map="Haven")) for row in rows[:24]]
        report = find_habits(rows)
        sites = [row for row in about_plants(report) if row.kind == PLANT_SITE]
        self.assertEqual({row.id.split("=", 1)[1]: (row.count, row.total, row.opponent) for row in sites}, {
            "Ascent/site=A": (60, 60, (0, 60)), "Ascent/site=B": (0, 60, (30, 60)), "Ascent/site=C": (0, 60, (30, 60)),
            "Haven/site=A": (12, 12, (0, 12)), "Haven/site=B": (0, 12, (6, 12)), "Haven/site=C": (0, 12, (6, 12))})
        self.assertFalse({row.kind for row in report.highlights} & {PLANT_SITE})
        for row in sites:
            self.assertEqual((row.stands_out, row.chance, row.tell, row.suggestion, row.elsewhere), (None,) * 5)
            self.assertIn("This is only counted: a team can like one site on one day", row.sureness)

    def test_what_rests_on_one_map_of_both_teams_is_never_highlighted(self):
        """On the first map only they plant. The second one adds a few attack rounds of theirs, or one half of each team."""

        half = lambda game, side, count, site: [round_(n + (12 if side == "defense" else 0), game=game, side=side, won=side == "attack" or n % 2 == 0,
                                                       plant=site) for n in range(1, count + 1)]
        early, late = plant(10), plant(60, ending="elimination")
        for name, ours, theirs, kind in (("how often", early, NO_PLANT, "planted"), ("when", early, late, "plant_early"),
                                         ("who won", early, plant(10, ending="defuse"), "won_after_plant")):
            with self.subTest(name):
                one = [*half("g1", "attack", 12, ours), *half("g1", "defense", 12, theirs)]
                if kind == "won_after_plant":  # The opponent loses each of its plants.
                    one = [replace(row, context=replace(row.context, won=True)) for row in one]
                first = [*one, *half("g2", "attack", 6, ours)]
                row = found(first, kind, "side=attack")
                self.assertEqual((row.maps, row.stands_out), (2, None))
                self.assertIn(ONE_MAP_OF_BOTH, row.sureness)
                both = [*first, *(replace(line, context=replace(line.context, map_game_id="g2")) for line in one[12:])]
                self.assertEqual(found(both, kind, "side=attack").stands_out, "often")

    def test_a_second_map_on_which_everybody_planted_does_not_carry_a_highlight(self):
        half = lambda game, side, count, found_: [round_(n + 12 * (side == "defense"), game=game, side=side, plant=found_) for n in range(1, count + 1)]
        one = [*half("g1", "attack", 12, plant()), *half("g1", "defense", 12, NO_PLANT)]
        row = found([*one, *half("g2", "attack", 3, plant()), *half("g2", "defense", 3, plant())], "planted", "side=attack")
        self.assertEqual((row.maps, row.stands_out), (2, None))
        self.assertIn(ONE_MAP_OF_BOTH, row.sureness)

    def test_both_winning_lines_are_one_question_and_what_followed_is_only_counted(self):
        """They win every round with a plant, on both sides, and the opponent loses every one."""

        rows = [round_(n, game=game, side="attack" if n <= 12 else "defense", won=True,
                       plant=plant(ending="detonation" if n <= 12 else "defuse")) for game in ("g1", "g2") for n in range(1, 25)]
        report = find_habits(rows)
        self.assertEqual([row.stands_out for row in about_plants(report) if row.kind == "won_after_plant"], ["often"])
        for row in about_plants(report):
            if row.kind in ("won_after_other_plant", "plant_exploded", "plant_defused", "plant_won_by_kills"):
                self.assertEqual((row.stands_out, row.chance, row.suggestion), (None, None, None))
                self.assertIn("compares the same numbers" if row.kind == "won_after_other_plant" else "only counted", row.sureness)
        self.assertEqual(found(rows, "won_after_other_plant", "side=defense").count, 24)

    def test_the_plants_of_a_team_are_held_against_the_opponent(self):
        rows = lambda ours, theirs: [round_(n, game=game, side="attack" if n <= 12 else "defense", won=n % 2 == 0,
                                            plant=plant(ending=None) if (n <= ours if n <= 12 else n - 12 <= theirs) else NO_PLANT)
                                     for game in ("g1", "g2", "g3") for n in range(1, 25)]
        self.assertEqual(found(rows(12, 4), "planted", "side=attack").stands_out, "often")
        self.assertEqual(found(rows(3, 11), "planted", "side=attack").stands_out, "seldom")
        self.assertIsNone(found(rows(12, 12), "planted", "side=attack").stands_out)
        # These are other rounds, so the opponent's number is shown also where it happens to be the rest of ours.
        self.assertEqual(found(rows(4, 8), "planted", "side=attack").comparison, "Rivers on attack: 24 of 36.")
        for words in ("held against the opponent alone", "rounds on two maps", "how a round with a plant ended are only counted"):
            self.assertIn(words, PLANT_RULE)

    def test_nobody_has_checked_the_spike_so_it_stays_a_candidate(self):
        def rows(ours, theirs, **options):
            """The teams plant in so many of their 12 attack rounds on each map."""

            return [round_(n, game=game, side="attack" if n <= 12 else "defense", won=n % 2 == 0, reviewed=True,
                           plant=plant() if (n <= ours if n <= 12 else n - 12 <= theirs) else NO_PLANT, **options)
                    for game in ("g1", "g2", "g3") for n in range(1, 25)]

        row = found(rows(11, 1, official="agrees"), "planted", "side=attack")
        self.assertEqual((row.stands_out, row.tell, row.to_confirm, row.reviewed_only, row.reviewed), ("often", "candidate_tell", (), None, 36))
        self.assertIn("nobody has checked it", row.checked)
        self.assertTrue(row.checked.endswith("So this stays a Candidate Tell."))
        self.assertNotIn("A person reviewed", row.checked)
        # A round that a person confirmed can still have a misread plant.
        close = [row for ours in range(1, 12) if (row := found(rows(ours, 1), "planted", "side=attack")).stands_out]
        self.assertTrue(close[0].fragile and not close[-1].fragile)
        result = next(row for row in about_plants(find_habits(
            [round_(n, game=game, side="attack" if n <= 12 else "defense", plant=plant(), reviewed=False)
             for game in ("g1", "g2") for n in range(1, 25)])) if row.kind == "won_after_plant")
        self.assertEqual((result.stands_out, result.tell, result.to_confirm), ("often", None, ()))

    def test_what_no_round_answers_about_the_spike_is_said_for_each_map(self):
        rows = [round_(1, plant=plant(site=None)), round_(1, game="g2", map_="Haven", plant=plant())]
        unanswered = find_habits(rows).unanswered
        self.assertEqual([(kind, reasons) for kind, reasons in unanswered if kind == PLANT_SITE],
                         [(PLANT_SITE, ((SITE_UNKNOWN, (RoundRef("g1", 1),)),))])
        self.assertLessEqual(UNCHECKED_KINDS, set(KIND_ASKS))
        self.assertIn("planted", dict(find_habits([round_(1, plant=Spike(None))]).unanswered))

    def test_without_the_spike_nothing_about_it_is_asked_or_said(self):
        rows = play_series(5, 3)
        plain, read = find_habits(rows), find_habits(play_series(5, 3, plants=True))
        self.assertEqual((plain.rule, about_plants(plain)), (RULE, []))
        self.assertFalse(UNCHECKED_KINDS & {kind for kind, _ in plain.unanswered})
        self.assertEqual(read.rule, RULE + PLANT_RULE)
        # Beside the findings about the Spike, a report has the same ones.
        without = lambda row: (row.id, row.sentence, row.comparison, row.rounds, row.other_rounds, row.left_out_rounds, row.chance)
        self.assertEqual({without(row) for row in (*read.highlights, *read.findings) if row.kind not in UNCHECKED_KINDS},
                         {without(row) for row in (*plain.highlights, *plain.findings)})

    def test_the_words_say_planted_and_nothing_about_an_attack_that_was_not_seen(self):
        for style in (Style(plants=0.95), Style(plants=0.1, plant_wait_s=20), Style(lost_plants=0.0)):
            for row in about_plants(find_habits(play_series(2, 10, style, plants=True))):
                text = " ".join(filter(None, (row.sentence, row.comparison, row.sureness, row.checked, row.suggestion)))
                self.assertNotRegex(text.casefold(), r"%|percent|\benemy|\bhit\b|went to|execut|attacked|\bally|econom")

    def test_equal_teams_seldom_get_a_highlight_with_the_spike_and_a_habit_is_found(self):
        report = lambda seed, *options, **more: find_habits(play_series(seed, *options, plants=True, **more)).highlights
        self.assertLessEqual(sum(bool(report(seed)) for seed in range(60)), 3)
        self.assertLessEqual(sum(bool(report(seed, 2, half=True)) for seed in range(30)), 2)
        found_ = sum(any(row.topic == "plant_time" for row in report(seed, 4, Style(plant_wait_s=30))) for seed in range(10))
        self.assertGreaterEqual(found_, 8)


if __name__ == "__main__":
    unittest.main()
