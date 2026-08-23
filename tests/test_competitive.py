import json
import unittest
from pathlib import Path

from wayfinder.competitive import (
    CompetitiveSnapshotError,
    normalize_snapshot,
    reconcile_snapshots,
)
from wayfinder.meta import RosterWindow, TimeWindow, build_meta_windows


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
