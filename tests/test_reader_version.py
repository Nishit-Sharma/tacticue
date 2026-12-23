"""Saved results are found by the version of the readers, not by the text of their source files."""
from __future__ import annotations

import hashlib
import unittest
from unittest import mock

from wayfinder import reader_version

OLD = {name: hashlib.sha256(name.encode()).hexdigest() for name in (
    "scoreboard", "layout_recognition", "contract", "abilities", "killfeed", "champions_killfeed")}


def vision_input(**changed):
    files = {**OLD, **changed}
    return {"source_sha256": "a" * 64, "contract_hash": files["contract"],
            "detector_hashes": {name: files[name] for name in ("abilities", "killfeed")},
            "template_hashes": {"killfeed_reader": files["killfeed"], "runtime_manifest": "b" * 64}}


class VersionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(reader_version.LAST_RELEASE, OLD, clear=True))

    def test_a_number_says_who_read_a_result(self):
        with mock.patch.object(reader_version, "READER_VERSION", 3):
            self.assertEqual([reader_version.read_by({"reader_version": number}) for number in (2, 3, 4)],
                             ["older", "current", "newer"])

    def test_the_hashes_of_the_last_release_count_as_version_1(self):
        champions = {**vision_input(), "template_hashes": {"killfeed_reader": OLD["champions_killfeed"],
                                                           "killfeed_base": OLD["killfeed"]}}
        for saved in (vision_input(), champions, {"reader_sha256": OLD["scoreboard"]},
                      {"reader_sha256": OLD["scoreboard"], "rule_sha256": OLD["layout_recognition"]}):
            with self.subTest(saved=saved):
                self.assertEqual(reader_version.read_by(saved), "current")
                with mock.patch.object(reader_version, "READER_VERSION", 2):
                    self.assertEqual(reader_version.read_by(saved), "older")

    def test_any_other_hash_counts_as_older(self):
        other = "f" * 64
        for saved in (vision_input(contract=other), vision_input(abilities=other), vision_input(killfeed=other),
                      {"reader_sha256": other}, {"reader_sha256": OLD["scoreboard"], "rule_sha256": other},
                      {**vision_input(), "detector_hashes": {"unknown": other}}, {}):
            with self.subTest(saved=saved):
                self.assertEqual(reader_version.read_by(saved), "older")

    def test_words_are_no_readings_but_codes_and_times_are(self):
        gap = {"code": "round_not_shown", "message": "The round is not shown.", "start_ms": 1, "round_number": 2}
        saved = {"rounds": [{"number": 2, "winner": None, "critical_ambiguities": [gap]}]}
        for change, same in (({"message": "Not on screen."}, True), ({"code": "side_not_shown"}, False),
                             ({"start_ms": 2}, False)):
            new = {"rounds": [{**saved["rounds"][0], "critical_ambiguities": [{**gap, **change}]}]}
            with self.subTest(change=change):
                self.assertEqual(reader_version.same_readings(saved, new), same)


if __name__ == "__main__":
    unittest.main()
