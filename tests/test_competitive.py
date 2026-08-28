import json
import unittest
from pathlib import Path

from wayfinder.competitive import (
    CompetitiveSnapshotError,
    derive_team_map_profiles,
    normalize_snapshot,
    reconcile_snapshots,
)
from wayfinder.meta import RosterWindow, TimeWindow, build_meta_windows
from wayfinder.recorded_context import default_recorded_context


FIXTURES = Path(__file__).parent / "fixtures" / "competitive"


def load_fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class CompetitiveContextTests(unittest.TestCase):
    def test_providers_normalize_independently_with_complete_provenance(self):
        vlr = normalize_snapshot(load_fixture("vlr-fnatic-giantx.json"))
        rib = normalize_snapshot(load_fixture("rib-fnatic-giantx.json"))
        required = {
            "team",
            "roster",
            "series",
            "map_game",
            "composition",
            "veto",
            "patch_window",
            "competition_phase",
        }

        self.assertEqual(vlr.entity_types, required)
        self.assertEqual(rib.entity_types, required)
        for snapshot in (vlr, rib):
            for fact in snapshot.facts:
                self.assertEqual(fact.provenance.provider, snapshot.provider)
                self.assertTrue(fact.provenance.upstream_lineage)
                self.assertTrue(fact.provenance.source_url)
                self.assertTrue(fact.provenance.retrieved_at)
                self.assertTrue(fact.provenance.provider_object_id)
                self.assertIsNotNone(fact.provenance.raw_value)
            json.dumps(snapshot.to_dict())

    def test_conflicts_surface_without_overwriting_provider_facts(self):
        snapshots = [
            normalize_snapshot(load_fixture("vlr-fnatic-giantx.json")),
            normalize_snapshot(load_fixture("rib-fnatic-giantx.json")),
        ]
        context = reconcile_snapshots(snapshots)
        score_conflict = next(
            conflict
            for conflict in context.conflicts
            if conflict.entity_key == "vct-emea-2025-stage2-fnatic-giantx:1"
            and conflict.field == "score.giantx"
        )

        self.assertEqual({fact.value for fact in score_conflict.facts}, {9, 10})
        self.assertEqual({fact.provenance.provider for fact in score_conflict.facts}, {"vlr", "rib"})
        self.assertEqual(len(context.facts), sum(len(item.facts) for item in snapshots))
        json.dumps(context.to_dict())

    def test_unknown_provider_fails_closed(self):
        payload = load_fixture("vlr-fnatic-giantx.json")
        payload["capture"]["provider"] = "unknown"
        with self.assertRaises(CompetitiveSnapshotError):
            normalize_snapshot(payload)

    def test_map_profiles_are_derived_from_multi_map_scores_and_vetoes(self):
        payload = json.loads(
            (Path("data/competitive/vlr-nrg-giantx-542267.json")).read_text(
                encoding="utf-8"
            )
        )
        profiles = {
            (row.team, row.official_map): row
            for row in derive_team_map_profiles(
                normalize_snapshot(payload).facts,
                meta_window_id="champions-2025-patch-11.05&valorant-champions-2025",
            )
        }

        self.assertEqual(profiles[("nrg", "Lotus")].preference, 1.0)
        self.assertEqual(profiles[("nrg", "Lotus")].strength, 1.0)
        self.assertEqual(profiles[("giantx", "Haven")].preference, 1.0)
        self.assertEqual(profiles[("giantx", "Haven")].weakness, 1.0)
        self.assertEqual(profiles[("nrg", "Sunset")].avoidance, 1.0)
        self.assertEqual(profiles[("nrg", "Abyss")].opportunities, 1)

    def test_recorded_champions_final_preserves_all_five_map_games(self):
        context = default_recorded_context(Path(__file__).parents[1])

        games = [
            context.map_game_context(
                "valorant-champions-2025-nrg-fnatic-final", ordinal
            )
            for ordinal in range(1, 6)
        ]

        self.assertEqual(
            [game["official_map"] for game in games],
            ["Corrode", "Lotus", "Abyss", "Ascent", "Sunset"],
        )
        self.assertEqual(games[2]["scores"], {"fnatic": 15, "nrg": 13})
        self.assertEqual(games[4]["compositions"]["nrg"]["mada"], "Neon")

    def test_map_profiles_do_not_cross_meta_windows(self):
        context = default_recorded_context(Path(__file__).parents[1])
        emea = context.choices()[0]["id"]
        profiles = context.team_map_profiles(emea)

        self.assertEqual({row.team for row in profiles}, {"fnatic", "koi"})
        self.assertNotIn("Abyss", {row.official_map for row in profiles})

    def test_recorded_context_accepts_veto_only_maps_without_fake_patch_assets(self):
        context = default_recorded_context(Path(__file__).parents[1])

        self.assertIn("abyss", context.maps.map_ids)
        self.assertEqual(
            context.maps.resolve(
                "Haven",
                source_date=TimeWindow.from_iso(
                    "champions",
                    "2025-09-12T00:00:00Z",
                    "2025-10-06T00:00:00Z",
                ).start.date(),
                patch_window_id="champions-2025-patch-11.05",
            ).asset_state,
            "missing",
        )

    def test_meta_window_is_exact_intersection_and_preserves_roster_splits(self):
        patch = TimeWindow.from_iso(
            "vct-emea-stage2-patch-a", "2025-07-15T00:00:00Z", "2025-08-20T00:00:00Z"
        )
        phase = TimeWindow.from_iso(
            "vct-emea-2025-stage2-groups", "2025-07-16T00:00:00Z", "2025-08-18T00:00:00Z"
        )
        split = TimeWindow.from_iso(
            "split", "2025-08-01T00:00:00Z", "2025-08-02T00:00:00Z"
        ).start
        roster_one = RosterWindow("fnatic", "roster-a", phase.start, split)
        roster_two = RosterWindow("fnatic", "roster-b", roster_one.end, phase.end)

        windows = build_meta_windows([patch], [phase], [roster_one, roster_two])

        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0].start, phase.start)
        self.assertEqual(windows[-1].end, phase.end)
        self.assertEqual(windows[0].end, windows[1].start)
        self.assertEqual(windows[0].roster_revisions, (("fnatic", "roster-a"),))
        self.assertEqual(windows[1].roster_revisions, (("fnatic", "roster-b"),))
        self.assertEqual(
            sum((window.end - window.start).total_seconds() for window in windows),
            (phase.end - phase.start).total_seconds(),
        )


if __name__ == "__main__":
    unittest.main()
