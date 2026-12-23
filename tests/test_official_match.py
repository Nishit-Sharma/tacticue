"""The app finds the one official map that a recording shows, or says why it does not. All matches are invented."""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from tests.official_matches import Service, game, team, winners
from tests.recognized_video import LEAGUE, TYPES, draw
from wayfinder.extraction import killfeed
from wayfinder.extraction.contract import Frame
from wayfinder.extraction.decode import DecodePlan
from wayfinder.extraction.hud import HUDSignal
from wayfinder.extraction.killfeed import OCRBox
from wayfinder.extraction.layout_recognition import SCOREBOARD_TYPES
from wayfinder.extraction.layouts import load_layout_registry
from wayfinder.official_match import (
    CLOSEST, Match, NoMatch, SavedMatch, ShownMap, check_rounds, choose, find_match, killfeed_texts, map_part, match_file, matches_file,
    event_facts, official_maps, one_event, picked, settle, shown_maps,
)
from wayfinder.scoreboard_maps import OVERTIME_LABEL
from wayfinder.recorded_context import default_recorded_context, waiting_choices

ROOT = Path(__file__).resolve().parents[1]


def league(rng, *, teams=6, meetings=6):
    """A few teams that meet often, so many maps have the same two teams."""

    service, rows = Service(), [team(rng, number) for number in range(1, teams + 1)]
    for first in range(teams):
        for second in range(first + 1, teams):
            for _ in range(meetings):
                pair = [rows[first], rows[second]]
                service.add(pair, [game(rng, pair, ordinal) for ordinal in (1, 2)])
    maps = [row for key, series in service.series.items() for row in official_maps(series, service.states[key])]
    return service, maps


def shown(rng, official, left, *, late=0, stop=99, missing=0.0, wrong=0, tags="both", named=0, garbled=0.0):
    scores = {0: (0, 0)}
    for finished in range(max(1, late), min(stop, len(official.rounds)) + 1):
        if rng.random() >= missing:
            score = official.scores[finished]
            scores[finished] = (score[left], score[1 - left])
    for finished in rng.sample([key for key in scores if key], min(wrong, len(scores) - 1)):
        first, second = scores[finished]
        scores[finished] = (first + 1, second - 1) if second else (first - 1, second + 1)
    names = []
    for players in official.players:
        for name in rng.sample(sorted(players), named):
            if rng.random() < garbled:
                place = rng.randrange(len(name))
                name = f"{name[:place]}#{name[place + 1:]}"
            names.append(name)
    read = {"both": (official.tags[left], official.tags[1 - left]), "one": (official.tags[left], None), "none": (None, None)}
    return ShownMap(dict(sorted(scores.items())), read[tags], tuple(names))


def broadcast(official, tags, insert=None, start=0):
    """The scoreboard of a whole map, read every second. insert puts another scoreboard after one round, as
    (round, seconds, score, tags)."""

    readings, moment = [], start

    def show(seconds, score=None, number=0, names=tags, clock=lambda second: None):
        nonlocal moment
        for second in range(seconds):
            readings.append(HUDSignal(timestamp_ms=moment, overlay_present=False) if score is None else HUDSignal(
                timestamp_ms=moment, overlay_present=True, round_number=number if number <= 24 else None,
                left_score=score[0], right_score=score[1], left_team_name=names[0], right_team_name=names[1],
                timer_seconds=clock(second), confidence=0.9,
                evidence=("scoreboard_ocr", OVERTIME_LABEL) if number > 24 else ("scoreboard_ocr",)))
            moment += 1_000

    for number, (before, after) in enumerate(zip(official.scores, official.scores[1:]), 1):
        show(60, before, number, clock=lambda second: 30 - second if second < 30 else 130 - second)
        show(5, after, number)
        if insert and number == insert[0]:
            show(insert[1], insert[2], sum(insert[2]) + 1, insert[3], lambda second: 50)
        else:
            show(8)
    show(6, official.scores[-1], len(official.rounds))
    return readings


FAULTS = {
    "complete": lambda rng: {},
    "scores missing": lambda rng: {"missing": rng.choice((0.1, 0.3))},
    "starts late": lambda rng: {"late": rng.randint(2, 9)},
    "stops early": lambda rng: {"stop": rng.randint(3, 20)},
    "a misread score": lambda rng: {"wrong": 1},
    "three misread scores": lambda rng: {"wrong": 3},
    "one tag unreadable": lambda rng: {"tags": "one", "named": 1},
    "only garbled player names": lambda rng: {"tags": "none", "named": 3, "garbled": 0.4},
    "no names at all": lambda rng: {"tags": "none"},
    "all at once": lambda rng: {"late": rng.randint(1, 5), "missing": 0.1, "wrong": 1, "tags": "none", "named": 3},
}


class FindingTests(unittest.TestCase):
    def test_a_wrong_map_is_never_taken_whatever_was_misread(self):
        rng = random.Random(5)
        _service, maps = league(rng)
        by_team = defaultdict(list)
        for row in maps:
            for name in row.teams:
                by_team[name].append(row)
        found = defaultdict(Counter)
        for name, fault in FAULTS.items():
            for official in rng.sample(maps, 60):
                left = rng.randint(0, 1)
                seen, pool = shown(rng, official, left, **fault(rng)), by_team[rng.choice(official.teams)]
                result = choose(seen, pool)
                if isinstance(result, Match):
                    self.assertIs(result.official, official, name)
                    self.assertEqual(result.left, left, name)
                found[name][isinstance(result, Match)] += 1
                # The same recording when the service does not list its match.
                self.assertIsInstance(choose(seen, [row for row in pool if row is not official]), NoMatch, name)
        self.assertGreater(found["complete"][True], 50)
        self.assertGreater(found["only garbled player names"][True], 40)
        self.assertEqual(found["no names at all"][True], 0)
        self.assertEqual(found["three misread scores"][True], 0)

    def test_the_first_16_scores_are_enough_and_15_are_not(self):
        rng = random.Random(1)
        _service, maps = league(rng, teams=3, meetings=3)
        for official in (row for row in maps if len(row.rounds) > 17):
            self.assertIsInstance(choose(shown(rng, official, 0, stop=16), [official]), Match)
            refused = choose(shown(rng, official, 0, stop=15), [official])
            self.assertIn("read the score after 15 rounds. It needs 16", refused.reason)
            self.assertEqual(refused.closest, (official,))

    def test_a_misread_score_needs_19_readings(self):
        rng = random.Random(6)
        _service, maps = league(rng, teams=3, meetings=3)
        for official in (row for row in maps if len(row.rounds) > 20):
            self.assertIsInstance(choose(shown(rng, official, 0, stop=19, wrong=1), [official]), Match)
            refused = choose(shown(rng, official, 0, stop=18, wrong=1), [official])
            self.assertIn("No official map fits", refused.reason)
            self.assertEqual(refused.closest, (official,))

    def test_players_of_only_one_team_are_not_enough(self):
        rng = random.Random(7)
        _service, (official, *_rest) = league(rng, teams=2, meetings=1)
        for tags in ("one", "none"):
            for first, second, enough in ((5, 0, False), (5, 1, False), (0, 5, False), (2, 2, True)):
                names = (*sorted(official.players[0])[:first], *sorted(official.players[1])[:second])
                result = choose(replace(shown(rng, official, 0, tags=tags), names=names), [official])
                self.assertEqual(isinstance(result, Match), enough, (tags, names))
                self.assertTrue(enough or result.needs_names)

    def test_two_maps_with_the_same_scores_are_shown_and_not_chosen(self):
        rng = random.Random(2)
        service, pair = Service(), [team(rng, 1), team(rng, 2)]
        won = [row % 2 for row in range(24)] + [0, 0]
        for _ in range(2):
            service.add(pair, [game(rng, pair, 1, won=won)])
        with tempfile.TemporaryDirectory() as folder:
            maps = [row for key, series in service.series.items() for row in official_maps(series, service.states[key])]
            result = find_match(service.data(folder), shown(rng, maps[0], 0), [pair[0]["name"]])
        self.assertIn("Several official maps fit", result.reason)
        self.assertEqual(len(result.closest), 2)

    def test_a_recap_or_a_replay_does_not_hide_the_match(self):
        rng = random.Random(4)
        service, pair = Service(), [team(rng, 1), team(rng, 2)]
        for won in ([0, 1] * 11 + [0, 1, 0, 0], [0] * 6 + [1] * 6 + [0, 1] * 3 + [0] * 4):
            service.add(pair, [game(rng, pair, 1, won=won)])
        maps = [row for key, series in service.series.items() for row in official_maps(series, service.states[key])]
        others = ("QQQ", "ZZZ")
        for official in maps:
            own = official.tags
            for name, insert in {
                "a recap of another match": (4, 6, (11, 8), others), "a long one": (4, 30, (11, 8), others),
                "an earlier map of the same teams": (4, 30, (13, 4), own), "a replay of round 2": (10, 8, official.scores[1], own),
            }.items():
                with self.subTest(name, rounds=len(official.rounds)):
                    readings = broadcast(official, own, insert)
                    seen, = shown_maps(readings)
                    match = choose(seen, maps)
                    self.assertIsInstance(match, Match, getattr(match, "reason", None))
                    self.assertIs(match.official, official)
                    elsewhere = {row.timestamp_ms for row in readings if row.score == insert[2] and row.timer_seconds == 50}
                    self.assertEqual(len(elsewhere), insert[1])
                    if insert[3] == others:
                        self.assertFalse(elsewhere.intersection(seen.seen_ms), "names there are of other players")

    def test_names_are_read_in_the_same_picture_as_the_kills(self):
        layout = next(row for row in load_layout_registry(SCOREBOARD_TYPES).layouts if row.layout_id == LEAGUE)
        layout = replace(layout, width=1280, height=720, killfeed_scale=1.5)
        frame = Frame("generated", 0, 0, 1280, 720, draw(9, regions=TYPES[LEAGUE], rows=((8, 12),)))
        asked = []

        def look(_source, plan, visit, **_kwargs):
            asked.append(plan)
            visit(frame)

        def read(pixels, _roster):
            asked.append(pixels)
            return (OCRBox("someone", 0.9, 0.1, 0.1, 0.2, 0.1),)

        with mock.patch("wayfinder.official_match.visit_selective", look), mock.patch.object(killfeed, "_apple_vision_ocr", read):
            texts = killfeed_texts(Path("map.mp4"), source_sha256="ab" * 32, layout=layout, times=(9_000,))
        self.assertEqual(texts, ("someone",))
        self.assertEqual(asked[0], DecodePlan.requested(timestamps_ms=(9_000,)))
        self.assertTrue(np.array_equal(asked[1], killfeed.killfeed_pixels(frame, layout)))

    def test_one_unreadable_map_does_not_block_its_team(self):
        damages = {
            "no name": lambda row: row.update(map={"name": None}), "no map": lambda row: row.pop("map"),
            "no teams": lambda row: row.update(teams=None), "no players": lambda row: row["teams"][0].pop("players"),
            "no rounds": lambda row: row.update(segments=None), "odd round": lambda row: row["segments"].append(None),
            "odd kills": lambda row: row["segments"][0]["teams"][0]["players"][0].update(kills="3"),
        }
        for name, damage in damages.items():
            for same_series in (False, True):
                with self.subTest(damage=name, same_series=same_series), tempfile.TemporaryDirectory() as folder:
                    rng = random.Random(9)
                    service, pair = Service(), [team(rng, 1), team(rng, 2)]
                    good, odd = game(rng, pair, 1), game(rng, pair, 2 if same_series else 1)
                    key = service.add(pair, [good, odd] if same_series else [good])
                    if not same_series:
                        service.add(pair, [odd])
                    official, *_rest = official_maps(service.series[key], service.states[key])
                    damage(odd)
                    data, seen = service.data(folder), shown(rng, official, 0)
                    match = find_match(data, seen, [pair[0]["name"]])
                    self.assertIsInstance(match, Match)
                    self.assertEqual((match.official.series_id, match.official.ordinal), (key, 1))
                    saved = match_file("ab" * 32, match, seen, data=data, context=default_recorded_context(ROOT), window=None,
                                       closest=())
                    self.assertEqual([row["ordinal"] for row in saved["snapshot"]["match"]["maps"]], [1])

    def test_it_tells_how_many_matches_were_checked(self):
        rng = random.Random(10)
        service, maps = league(rng, teams=3, meetings=2)
        told = []
        with tempfile.TemporaryDirectory() as folder:
            find_match(service.data(folder), shown(rng, maps[0], 0, tags="none"), [maps[0].teams[0]],
                       lambda done, total: told.append((done, total)))
        self.assertEqual(told, [(number, 4) for number in range(5)])

    def test_a_found_match_comes_with_others_to_choose_from(self):
        rng = random.Random(11)
        _service, maps = league(rng, teams=2, meetings=4)
        match = choose(shown(rng, maps[3], 0), maps)
        self.assertIs(match.closest[0], maps[3])
        self.assertEqual(len(match.closest), 5)

    def test_an_incomplete_official_map_is_never_used(self):
        rng = random.Random(4)
        for damage in ("round missing", "no winner", "score differs", "not finished"):
            service, pair = Service(), [team(rng, 1), team(rng, 2)]
            row = game(rng, pair, 1)
            if damage == "round missing":
                del row["segments"][4]
            elif damage == "no winner":
                row["segments"][4]["teams"][0]["won"] = row["segments"][4]["teams"][1]["won"] = False
            elif damage == "score differs":
                row["teams"][0]["score"] += 1
            else:
                row["finished"] = False
            key = service.add(pair, [row])
            self.assertEqual(official_maps(service.series[key], service.states[key]), (), damage)


class SeveralMapsTests(unittest.TestCase):
    """Recordings with several maps: each has its own match, and the others only settle doubt."""

    def setUp(self):
        self.rng = random.Random(31)
        self.service, self.pair = Service(), [team(self.rng, 1), team(self.rng, 2)]

    def add(self, *won, **event):
        """A series of the two teams, with the winners of each map."""

        key = self.service.add(self.pair, [game(self.rng, self.pair, ordinal, won=rows) for ordinal, rows in enumerate(won, 1)],
                               **event)
        return official_maps(self.service.series[key], self.service.states[key])

    def found(self, seen, *pools):
        pool = [row for rows in pools for row in rows]
        return settle(seen, [choose(row, pool) for row in seen])

    def test_every_map_is_matched_on_its_own_whatever_comes_between(self):
        rng, tags = self.rng, [row["tag"] for row in self.pair]
        series = self.add(winners(rng), winners(rng), winners(rng))
        others, own = ("QQQ", "ZZZ"), tuple(tags)
        recap = lambda moment, seconds, score, names, clock: [HUDSignal(
            timestamp_ms=moment + second * 1_000, overlay_present=True, round_number=sum(score) + 1, left_score=score[0],
            right_score=score[1], left_team_name=names[0], right_team_name=names[1], timer_seconds=clock, confidence=0.9,
            evidence=("scoreboard_ocr",)) for second in range(seconds)]
        for name, breaks in {
            "a desk": (), "a recap of the map before": (40, series[0].scores[-3], own, 40),
            "a recap of another match": (60, (11, 8), others, 50), "the setup board": (9, (0, 0), own, 30),
        }.items():
            for count in (2, 3):
                with self.subTest(name, maps=count):
                    readings, spans, moment = [], [], 0
                    for official in series[:count]:
                        # The teams change places, as they do between maps.
                        turned = replace(official, tags=own)
                        rows = broadcast(turned, own, start=moment)
                        readings += rows
                        spans.append((moment, rows[-1].timestamp_ms))
                        if breaks:
                            readings += recap(rows[-1].timestamp_ms + 60_000, *breaks)
                        moment = rows[-1].timestamp_ms + 300_000
                    seen = shown_maps(readings)
                    self.assertEqual(len(seen), count)
                    for row, (start, end) in zip(seen, spans):
                        self.assertLessEqual(row.start_ms, start)
                        self.assertLess(end, row.end_ms)
                        self.assertLessEqual(row.end_ms - end, 15_001)
                    self.assertTrue(all(before.end_ms <= after.start_ms for before, after in zip(seen, seen[1:])))
                    matches = self.found(seen, series, self.add(winners(rng)))
                    self.assertEqual([row.official.ordinal for row in matches], list(range(1, count + 1)))
                    self.assertEqual({row.official.series_id for row in matches}, {series[0].series_id})
                    # What belongs to a map is enough to read it again on its own.
                    for row in seen:
                        alone, = shown_maps([value for value in readings if row.start_ms <= value.timestamp_ms < row.end_ms])
                        self.assertEqual(alone.scores, row.scores)

    def test_a_map_nobody_lists_is_left_out_and_the_others_count(self):
        rng = self.rng
        series, unlisted = self.add(winners(rng), winners(rng)), self.add(winners(rng))
        seen = [shown(rng, row, 0) for row in (series[0], unlisted[0], series[1])]
        first, second, third = self.found(seen, series)
        self.assertEqual((first.official, third.official), series)
        self.assertIsInstance(second, NoMatch)

    def test_neighbors_settle_which_of_several_fitting_maps_it_is(self):
        rng = self.rng
        same = [row % 2 for row in range(24)] + [0, 0]
        one, two = (winners(rng, [start] * 3 + same[:17]) for start in (0, 1))
        this, twin = self.add(one, same, two), self.add(two, same)
        seen = [shown(rng, row, 0) for row in this]
        self.assertEqual(len(choose(seen[1], [*this, *twin]).fitting), 2)
        self.assertEqual([row.official for row in self.found(seen, this, twin)], list(this))
        # Alone, or beside a map of another series, nothing settles it.
        self.assertIsInstance(self.found(seen[1:2], this, twin)[0], NoMatch)
        stranger = self.add(winners(rng, (0, 1, 1, 0) * 5))
        self.assertIsInstance(self.found([shown(rng, stranger[0], 0), seen[1]], this, twin, stranger)[1], NoMatch)
        # Between map 1 and map 3 only map 2 can be. Before map 1 none can.
        self.assertIsInstance(self.found([seen[1], seen[0]], this, twin)[0], NoMatch)
        # The neighbors do not make up for names that were not read.
        nameless = replace(seen[1], tags=(None, None))
        self.assertIsInstance(self.found([seen[0], nameless, seen[2]], this, twin)[1], NoMatch)

    def test_neighbors_never_force_a_map_that_does_not_fit(self):
        rng = self.rng
        series = self.add(winners(rng), winners(rng), winners(rng))
        for doubt in ({"wrong": 3}, {"stop": 12}):
            seen = [shown(rng, series[0], 0), shown(rng, series[1], 0, **doubt), shown(rng, series[2], 0)]
            first, second, third = self.found(seen, series)
            self.assertIsInstance(second, NoMatch, doubt)
            self.assertEqual((first.official, third.official), (series[0], series[2]))

    def test_a_neighbor_that_is_left_out_itself_settles_nothing(self):
        rng = self.rng
        third = winners(rng)
        this, twin = self.add(winners(rng), winners(rng), third), self.add(winners(rng), winners(rng), third)
        seen = [shown(rng, row, 0) for row in (this[1], this[0], this[2])]
        first, second, last = self.found(seen, this, twin)
        for row in (first, second):
            self.assertIn("another order", row.reason)
        self.assertIsInstance(last, NoMatch)
        self.assertEqual({row.series_id for row in last.closest[:2]}, {this[0].series_id, twin[0].series_id})
        # Beside a neighbor that stays, the same map is sure.
        self.assertEqual(self.found(seen[1:], this, twin)[1].official, this[2])

    def test_two_maps_never_get_the_same_official_map(self):
        rng = self.rng
        series = self.add(winners(rng), winners(rng))
        seen = [shown(rng, row, 0) for row in (series[0], series[0], series[1])]
        first, second, third = self.found(seen, series)
        for row in (first, second):
            self.assertIn("fit the same official map", row.reason)
            self.assertEqual(row.closest[0], series[0])
        self.assertEqual(third.official, series[1])
        for stays, reason in ((SavedMatch(series[0].series_id, 1, "app"), "fit the same official map"),
                              (SavedMatch(series[0].series_id, 1, "person"), "A person chose the official map")):
            kept, new = settle(seen[:2], [stays, Match(series[0], 0)])
            self.assertIs(kept, stays)
            self.assertIn(reason, new.reason)

    def test_maps_in_another_order_than_the_official_one_are_left_out(self):
        rng = self.rng
        series = self.add(winners(rng), winners(rng), winners(rng))
        seen = [shown(rng, series[place], 0) for place in (0, 2, 1)]
        first, second, third = self.found(seen, series)
        self.assertEqual(first.official, series[0])
        for row in (second, third):
            self.assertIn("another order", row.reason)
        chosen = Match(series[2], 0, "person")
        self.assertIs(settle(seen, [Match(series[0], 0), chosen, Match(series[1], 0)])[1], chosen)

    def test_one_report_covers_one_event(self):
        rng = self.rng
        here = self.add(winners(rng), winners(rng))
        there = self.add(winners(rng), winners(rng), event="VCT Elsewhere", date="2031-03-02T17:00:00Z")
        found = [Match(row, 0) for row in (*here, there[0])]
        events = ["Nowhere", "Nowhere", "Elsewhere"]
        first, second, third = one_event(found, (), events)
        self.assertEqual((first, second), tuple(found[:2]))
        self.assertIn("from Elsewhere, and the report of this recording covers Nowhere", third.reason)
        self.assertEqual(third.closest[0], there[0])
        self.assertEqual(one_event(found, {"Elsewhere"}, events)[2], found[2])
        missing = NoMatch("No official map fits")
        tied = one_event([*found, missing, Match(there[1], 0)], (), [*events, None, "Elsewhere"])
        self.assertIs(tied[3], missing)
        for row in (*tied[:3], tied[4]):
            self.assertIn("as many maps from Elsewhere as from Nowhere. Choose the match of one map", row.reason)
            self.assertLessEqual(len(row.closest), CLOSEST)

    def test_a_match_is_looked_at_once_for_all_maps(self):
        rng = self.rng
        series = self.add(winners(rng), winners(rng))
        with tempfile.TemporaryDirectory() as folder:
            data, known = self.service.data(folder), {}
            find_match(data, shown(rng, series[0], 0), [self.pair[0]["name"]], known=known)
            with mock.patch.object(data, "rounds", side_effect=AssertionError("asked twice")):
                found = find_match(data, shown(rng, series[1], 0), [self.pair[0]["name"]], known=known)
        self.assertEqual((found.official.series_id, found.official.ordinal), (series[1].series_id, 2))


class SavedMatchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.rng, self.service = random.Random(8), Service()
        self.pair = [team(self.rng, 1), team(self.rng, 2)]
        self.series = self.service.add(self.pair, [game(self.rng, self.pair, ordinal, name=name)
                                                   for ordinal, name in ((1, "ascent"), (2, "newmap"))])
        self.data = self.service.data(folder.name)
        self.context = default_recorded_context(ROOT, self.data.matches)
        self.sha = "ab" * 32

    def save(self, ordinal=2, sha=None, window=None):
        maps = official_maps(self.service.series[self.series], self.service.states[self.series])
        seen = shown(self.rng, maps[ordinal - 1], 1)
        match = find_match(self.data, seen, [self.pair[0]["name"]])
        self.data.save(self.data.matches / f"{sha or self.sha}.json", match_file(
            sha or self.sha, match, seen, data=self.data, context=self.context, window=window, closest=()))
        return maps[ordinal - 1], self.context.reloaded()

    def test_a_saved_match_gives_teams_players_map_and_event(self):
        official, context = self.save()
        binding, window = context.source_binding(self.sha), context.source_window(self.sha)
        self.assertEqual((binding.series_key, binding.map_ordinal), (f"grid-{self.series}", 2))
        game_facts = context.map_game_context(binding.series_key, 2)
        self.assertEqual(game_facts["official_map"], "Newmap")
        for place, row in enumerate(self.pair):
            key = context.metadata.resolve_team(row["tag"])
            self.assertEqual(key, context.metadata.resolve_team(row["name"]))
            self.assertEqual(set(game_facts["compositions"][key]), set(row["players"]))
            self.assertEqual(game_facts["scores"][key], official.scores[-1][place])
        self.assertEqual(window.competition_phase_id, "vct-nowhere-stage-2-2031-regular-season")
        self.assertEqual(window.patch_window_id, "patch-31.07")
        # The kill reader needs a revision for the map, also for one that no reviewed file knows.
        context.maps.resolve("Newmap", source_date=window.start.date(), patch_window_id=window.patch_window_id)

    def test_a_reviewed_match_of_another_event_is_not_this_one(self):
        # The same teams, map, place and score as a reviewed match.
        series = "vct-emea-2025-stage2-koi-fnatic"
        reviewed, window = self.context.map_game_context(series, 1), self.context.series_window(series)
        teams = list(reviewed["scores"])
        played = lambda date: self.context.recorded_series(
            teams, 1, reviewed["official_map"], [reviewed["scores"][key] for key in teams], date)
        self.assertEqual(played(window.start.isoformat()), series)
        self.assertIsNone(played("2031-07-25T17:00:00Z"))
        self.assertIsNone(played(window.end.isoformat()))

    def test_a_match_that_is_not_saved_yet_can_be_tried(self):
        _official, context = self.save()
        saved = json.loads((self.data.matches / f"{self.sha}.json").read_text())
        changed = context.reloaded({**saved, "record": {**saved["record"], "chosen_by": "person"}})
        self.assertEqual(changed.official_record(self.sha)["chosen_by"], "person")
        with self.assertLogs("wayfinder.recorded_context", "WARNING"):
            self.assertIsNone(context.reloaded({**saved, "record": {}}).official_record(self.sha))
        self.assertEqual(context.reloaded().official_record(self.sha), saved["record"])

    def test_the_reviewed_windows_and_facts_stay_the_same(self):
        _official, context = self.save()
        before = default_recorded_context(ROOT)
        self.assertEqual(context.choices()[: len(before.choices())], before.choices())
        self.assertEqual(context.context.facts[: len(before.context.facts)], before.context.facts)

    def test_two_recordings_of_one_series_share_its_event(self):
        self.save(1)
        self.context = self.context.reloaded()
        _official, context = self.save(2, "cd" * 32)
        self.assertEqual(context.source_window(self.sha), context.source_window("cd" * 32))
        self.assertEqual(len(context.choices()), len(default_recorded_context(ROOT).choices()) + 1)

    def test_a_damaged_file_is_left_out_and_the_rest_still_works(self):
        self.save()
        good = json.loads((self.data.matches / f"{self.sha}.json").read_text())
        for number, damage in enumerate((
            "not json", "[]", "{}", json.dumps({**good, "schema_version": "9"}),
            json.dumps({**good, "source_sha256": "ef" * 32, "binding": {**good["binding"], "source_sha256": "ef" * 32,
                                                                          "map_ordinal": 7}}),
        )):
            (self.data.matches / f"{number}.json").write_text(damage)
        with self.assertLogs("wayfinder.recorded_context", "WARNING") as logs:
            context = self.context.reloaded()
        self.assertEqual(len(logs.output), 5)
        self.assertIsNotNone(context.source_binding(self.sha))
        self.assertIsNone(context.source_binding("ef" * 32))

    def test_a_person_can_choose_a_map_whose_scores_were_hardly_read(self):
        official = official_maps(self.service.series[self.series], self.service.states[self.series])[1]
        seen = shown(self.rng, official, 1, stop=4)
        self.assertIsInstance(find_match(self.data, seen, [self.pair[0]["name"]]), NoMatch)
        match = picked(self.data, seen, self.series, 2, [self.pair[0]["name"]])
        self.assertEqual((match.official.ordinal, match.left, match.chosen_by), (2, 1, "person"))
        with self.assertRaisesRegex(ValueError, "no finished map 5"):
            picked(self.data, seen, self.series, 5, [self.pair[0]["name"]])


class SeveralSavedMatchesTests(unittest.TestCase):
    """The saved matches of one recording with several maps."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.rng, self.service, self.sha = random.Random(12), Service(), "ab" * 32
        self.pair = [team(self.rng, 1), team(self.rng, 2)]
        self.series = [self.add(date) for date in ("2031-07-25T17:00:00Z", "2031-07-26T17:00:00Z")]
        self.data = self.service.data(folder.name)
        self.context = default_recorded_context(ROOT, self.data.matches)

    def add(self, date, **event):
        return self.service.add(self.pair, [game(self.rng, self.pair, ordinal, name=name)
                                            for ordinal, name in ((1, "ascent"), (2, "bind"), (3, "lotus"))], date=date, **event)

    def part(self, place, series, ordinal, **options):
        """The map at this place in the recording, as an hour of it."""

        official = official_maps(self.service.series[series], self.service.states[series])[ordinal - 1]
        seen = replace(shown(self.rng, official, 1), start_ms=place * 3_600_000, end_ms=place * 3_600_000 + 3_000_000)
        return map_part(Match(official, 1), seen, data=self.data, context=self.context,
                        event=lambda: event_facts(self.data, [official], None), closest=(), **options)

    def saved(self, *places, left_out=()):
        parts = [self.part(place, *asked) for place, asked in enumerate(places)]
        return matches_file(self.sha, [part for part, _snapshot in parts], left_out, [row for _part, row in parts])

    def test_every_map_is_found_by_its_recording_and_its_own_place(self):
        left = {"start_ms": 7_200_000, "end_ms": 9_000_000, "reason": "No official match fits", "closest": []}
        context = self.context.reloaded(self.saved((self.series[0], 1), (self.series[0], 3), left_out=[left]))
        key = f"grid-{self.series[0]}"
        self.assertEqual(context.source_maps(self.sha), {(key, 1), (key, 3)})
        self.assertEqual([context.official_record(self.sha, key, ordinal)["official_map"] for ordinal in (1, 3)], ["Ascent", "Lotus"])
        self.assertIsNone(context.official_record(self.sha, key, 2))
        self.assertIsNone(context.official_record(self.sha), "no map was named")
        self.assertIsNone(context.source_binding(self.sha), "no match belongs to the whole recording")
        self.assertEqual(context.source_binding(self.sha, key, 3).start_ms, 3_600_000)
        self.assertEqual([(row.map_ordinal, row.start_ms, row.end_ms) for row in context.source_segments(self.sha)],
                         [(1, 0, 3_000_000), (3, 3_600_000, 6_600_000)])
        self.assertTrue(context.is_official(self.sha))
        self.assertEqual(context.source_window(self.sha).patch_window_id, "patch-31.07")
        self.assertEqual(context.several_official(self.sha)["left_out"], [left])

    def test_maps_of_two_series_of_one_event_count_together(self):
        context = self.context.reloaded(self.saved((self.series[0], 1), (self.series[1], 1)))
        self.assertEqual(len(context.source_maps(self.sha)), 2)
        self.assertEqual(context.source_window(self.sha).competition_phase_id, "vct-nowhere-stage-2-2031-regular-season")

    def test_a_series_that_comes_twice_keeps_the_team_tags_of_both(self):
        first, second = (self.part(place, self.series[0], place + 1)[1] for place in (0, 1))
        first["match"]["teams"][0]["aliases"].append("OLDTAG")
        snapshot, = matches_file(self.sha, [self.part(0, self.series[0], 1)[0]], [], [first, second])["snapshots"]
        self.assertEqual(snapshot["match"]["teams"][0]["aliases"], [self.pair[0]["tag"], "OLDTAG"])

    def test_a_file_that_contradicts_itself_is_refused_as_a_whole(self):
        elsewhere = self.add("2031-03-02T17:00:00Z", event="VCT Elsewhere - Stage 1 2031 (Playoffs: Final)")
        good = self.saved((self.series[0], 1), (self.series[0], 2))
        self.assertEqual(len(self.context.reloaded(good).source_maps(self.sha)), 2)
        before = self.context.reloaded()

        def changed(change):
            saved = json.loads(json.dumps(good))
            change(saved)
            return saved

        # What a person chose for another event waits beside the matches of this one.
        choice, snapshot = self.part(3, elsewhere, 1)
        choice["record"]["chosen_by"] = "person"
        waiting = {**good, "snapshots": [*good["snapshots"], snapshot], "left_out": [
            {"start_ms": choice.pop("start_ms"), "end_ms": choice.pop("end_ms"), "reason": "x", "closest": [], "choice": choice}]}
        context = self.context.reloaded(waiting)
        self.assertEqual(waiting_choices(context.several_official(self.sha))[0]["record"], choice["record"])
        self.assertEqual(len(context.source_maps(self.sha)), 2)

        def waits(**change):
            saved = json.loads(json.dumps(waiting))
            saved["left_out"][0]["choice"]["record"].update(change)
            return saved

        damaged = {
            "a waiting choice that no person made": waits(chosen_by="app"),
            "a waiting choice for a map that has its match": waits(series_id=self.series[0]),
            "a waiting choice without a team name": waits(teams=[None, "Fnatic"]),
            "a waiting choice of a series nobody knows": {**waiting, "snapshots": good["snapshots"]},
            "a team without a name": changed(lambda row: row["maps"][1]["record"].update(teams=[None, "Fnatic"])),
            "a map without rounds": changed(lambda row: row["maps"][1]["record"].update(rounds=[])),
            "no maps": changed(lambda row: row.update(maps=[])),
            "a record without its score": changed(lambda row: row["maps"][1]["record"].pop("score")),
            "parts that overlap": changed(lambda row: row["maps"][1].update(start_ms=2_000_000)),
            "a part that ends before it starts": changed(lambda row: row["maps"][1].update(end_ms=3_600_000)),
            "one official map twice": self.saved((self.series[0], 1), (self.series[0], 1)),
            "two events": self.saved((self.series[0], 1), (elsewhere, 1)),
            "a series nobody knows": changed(lambda row: row.update(snapshots=[])),
            "a team on the left that the match doesn't have": changed(lambda row: row["maps"][1]["record"].update(left=3)),
            "an unknown left team that no person chose": changed(lambda row: row["maps"][1]["record"].update(left=None)),
            "a round without a winner": changed(lambda row: row["maps"][1]["record"]["rounds"][4].pop("winner")),
            "a round won by nobody": changed(lambda row: row["maps"][0]["record"]["rounds"][4].update(winner=2)),
            "a round that is no round": changed(lambda row: row["maps"][1]["record"]["rounds"].append("x")),
            "a map without a name": changed(lambda row: row["snapshots"][0]["match"]["maps"][2].update(map=None)),
            "a left-out map without a reason": changed(lambda row: row.update(
                left_out=[{"start_ms": 8_000_000, "end_ms": 9_000_000, "reason": None, "closest": []}])),
            "no text at all": "{",
        }
        for name, saved in damaged.items():
            with self.subTest(name):
                self.data.save(self.data.matches / f"{self.sha}.json", saved)
                if isinstance(saved, str):
                    (self.data.matches / f"{self.sha}.json").write_text(saved)
                with self.assertLogs("wayfinder.recorded_context", "WARNING"):
                    context = self.context.reloaded()
                self.assertEqual((context.source_maps(self.sha), context.several_official(self.sha)), (set(), None))
                self.assertEqual((context.context.facts, context.windows), (before.context.facts, before.windows))
                self.assertEqual(context.refused_matches, {self.sha})

    def test_a_reviewed_recording_keeps_its_own_parts(self):
        reviewed = next(rows for rows in self.context._source_bindings.values() if len(rows) > 1)
        sha = next(key for key, rows in self.context._source_bindings.items() if rows is reviewed)
        self.sha, second = sha, reviewed[1]
        part, _snapshot = self.part(0, self.series[0], 2, reviewed=second)
        context = self.context.reloaded(matches_file(sha, [part], [], []))
        self.assertEqual(context.source_segments(sha), reviewed)
        self.assertFalse(context.is_official(sha))
        self.assertEqual(context.official_record(sha, second.series_key, second.map_ordinal), part["record"])


class CheckingTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(21)
        pair = [team(rng, 1), team(rng, 2)]
        service = Service()
        key = service.add(pair, [game(rng, pair, 1)])
        self.official, = official_maps(service.series[key], service.states[key])
        self.keys = [row["name"].casefold() for row in pair]
        self.names = dict(zip(self.keys, self.official.teams))
        self.record = {**self.official.to_dict(), "team_keys": self.keys, "left": 1, "chosen_by": "app", "rounds": [
            {"winner": row.winner, "sides": list(row.sides), "kills": dict(row.kills), "deaths": dict(row.deaths)}
            for row in self.official.rounds]}

    def rows(self):
        """The Rounds as the app reads them when it reads everything right."""

        rows = []
        for number, row in enumerate(self.official.rounds, 1):
            killers = [name for name, count in row.kills.items() for _ in range(count)]
            victims = [name for name, count in row.deaths.items() for _ in range(count)]
            rows.append({
                "number": number, "winner": self.keys[row.winner], "side": row.sides[0], "critical_ambiguities": [],
                "score_before": list(self.official.scores[number - 1][::-1]), "score_after": list(self.official.scores[number][::-1]),
                "observations": [{"attributes": {"vision_kind": "kill", "vision_value": {"killer": killer, "victim": victim}}}
                                 for killer, victim in zip(killers, victims, strict=True)],
            })
        return rows

    def check(self, rows, **options):
        return check_rounds(rows, self.record, self.keys[0], **{"kills_read": True, "name_of": self.names, **options})

    def test_right_readings_agree_in_every_round(self):
        checked, summary = self.check(self.rows())
        self.assertEqual(summary["agreed"], [row["number"] for row in checked])
        self.assertEqual((summary["differ"], summary["filled"], summary["not_read"]), ([], [], []))
        self.assertTrue(all(row["official"] == {"differences": [], "unread": [], "winner": None, "score_before": None, "score_after": None}
                            for row in checked))

    def test_a_difference_is_named_on_its_own_round_and_changes_no_reading(self):
        other = {"attack": "defense", "defense": "attack"}
        changes = {
            "winner": lambda row: row.update(winner=self.keys[row["winner"] == self.keys[0]]),
            "side": lambda row: row.update(side=other[row["side"]]),
            "score": lambda row: row.update(score_after=[row["score_after"][0] + 1, row["score_after"][1]]),
            "a kill missing": lambda row: row["observations"].pop(),
            "a kill too many": lambda row: row["observations"].append(row["observations"][0]),
            "another victim": lambda row: row["observations"][0]["attributes"]["vision_value"].update(victim="nobody"),
        }
        for name, change in changes.items():
            for number in (1, len(self.official.rounds) // 2, len(self.official.rounds)):
                with self.subTest(change=name, round=number):
                    rows = self.rows()
                    change(rows[number - 1])
                    before = json.dumps(rows)
                    checked, summary = self.check(rows)
                    self.assertEqual(summary["differ"], [number])
                    self.assertEqual(len(summary["agreed"]), len(rows) - 1)
                    self.assertEqual([row["number"] for row in checked if row["official"]["differences"]], [number])
                    self.assertEqual(json.dumps(rows), before)
                    self.assertEqual(json.dumps([{key: value for key, value in row.items() if key != "official"}
                                                 for row in checked]), before)

    def test_a_different_score_names_the_teams_in_both_records(self):
        ours, theirs = (self.names[key] for key in self.keys)
        right = self.official.scores[4]
        for left, read in ((1, (right[1] + 1, right[0])), (0, (right[0], right[1] + 1)), (None, (right[1] + 1, right[0]))):
            for target, order in ((0, (0, 1)), (1, (1, 0))):
                with self.subTest(left=left, target=target):
                    self.record["left"] = left
                    row = {**self.rows()[3], "score_before": None, "score_after": list(read), "side": None}
                    checked, _summary = check_rounds([row], self.record, self.keys[target], kills_read=True, name_of=self.names)
                    named = [", ".join(f"{(ours, theirs)[place]} {score[place]}" for place in order)
                             for score in ((right[0], right[1] + 1), right)]
                    if left is None:
                        named[0] = f"{read[0]}:{read[1]}, in the order on screen,"
                    self.assertEqual(checked[0]["official"]["differences"], [
                        f"The app read the score {named[0]} after this round, but in the official record it is {named[1]}"])

    def test_a_hidden_end_takes_the_winner_and_score_with_its_source(self):
        rows = self.rows()
        rows[3].update(winner=None, score_after=None)
        checked, summary = self.check(rows)
        self.assertIsNone(checked[3]["winner"])
        self.assertEqual(checked[3]["official"]["winner"], self.keys[self.official.rounds[3].winner])
        self.assertEqual(checked[3]["official"]["score_after"], dict(zip(self.keys, self.official.scores[4])))
        self.assertIsNone(checked[3]["official"]["score_before"])
        self.assertEqual((summary["filled"], summary["differ"]), ([4], []))
        self.assertNotIn(4, summary["agreed"])

    def test_a_kill_is_not_read_where_play_was_hidden_and_a_kill_too_many_still_differs(self):
        for code, hidden in (("view_interrupted", True), ("live_start_not_shown", True), ("live_play_not_shown", True),
                             ("round_end_not_shown", True), ("after_end_not_shown", False), ("side_not_shown", False)):
            for extra in (False, True):
                with self.subTest(code=code, extra=extra):
                    rows = self.rows()
                    rows[4]["critical_ambiguities"] = [{"code": code, "message": "x"}]
                    kill = rows[4]["observations"].pop()["attributes"]["vision_value"]
                    if extra:
                        rows[4]["observations"] += [{"attributes": {"vision_kind": "kill", "vision_value": {
                            "killer": "nobody", "victim": kill["victim"]}}}]
                    checked, summary = self.check(rows)
                    unread = hidden and not extra
                    self.assertEqual((summary["partly_read"], summary["differ"]), ([5], []) if unread else ([], [5]))
                    self.assertNotIn(5, summary["agreed"])
                    official = checked[4]["official"]
                    self.assertEqual((bool(official["unread"]), bool(official["differences"])), (unread, not unread))
                    if unread:
                        self.assertIn(f"{kill['killer']}: 1 kill", official["unread"])

    def test_rounds_that_were_not_read_are_listed_and_unread_kills_are_not_a_difference(self):
        rows = [row for row in self.rows() if row["number"] not in {2, 5}]
        for row in rows:
            row["observations"] = []
        _checked, summary = self.check(rows, kills_read=False)
        self.assertEqual((summary["not_read"], summary["differ"], summary["kills_compared"]), ([2, 5], [], False))

    def test_a_map_without_any_kill_is_compared_by_everything_else(self):
        rows = self.rows()
        for row in rows:
            row["observations"] = [{"attributes": {"vision_kind": "trade", "vision_value": {}}}]
        checked, summary = self.check(rows)
        self.assertEqual((summary["agreed"], summary["kills_compared"]), ([row["number"] for row in checked], False))
        rows[4]["winner"] = self.keys[rows[4]["winner"] == self.keys[0]]
        self.assertEqual(self.check(rows)[1]["differ"], [5])

    def test_one_kill_on_a_map_is_enough_to_compare_the_kills(self):
        rows = self.rows()
        for row in rows[1:]:
            row["observations"] = []
        _checked, summary = self.check(rows)
        self.assertEqual((summary["agreed"][:1], summary["kills_compared"]), ([1], True))
        self.assertTrue(summary["differ"])


if __name__ == "__main__":
    unittest.main()
