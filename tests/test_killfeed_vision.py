import unittest
import sys
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import numpy as np

from wayfinder.extraction.contract import CoverageState, Frame
from wayfinder.extraction.killfeed import (
    KillfeedIconRead,
    KillfeedReader,
    KillfeedTracker,
    OCRBox,
    OCRRead,
    RosterPlayer,
    TRADE_RULE_VERSION,
    TextRecognitionUnavailable,
    _apple_vision_modules,
    _apple_vision_ocr,
    _structural_presence,
    _tesseract_ocr,
    add_trade_candidates,
    resolve_roster_player,
)
from wayfinder.extraction.killfeed_rounds import KILLFEED_POST_OUTCOME_GRACE_MS
from wayfinder.extraction.layouts import (
    LayoutProfile,
    LayoutRegion,
    NormalizedROI,
)
from wayfinder.extraction.observations import ObservationKind, TeamRole


def _layout(layout_id="layout-a"):
    return LayoutProfile(
        layout_id,
        "1.0",
        "package-a",
        120,
        60,
        (),
        (LayoutRegion("killfeed", NormalizedROI(0.5, 0.0, 0.5, 1.0)),),
    )


def _frame(timestamp_ms):
    pixels = np.zeros((60, 120, 3), dtype=np.uint8)
    pixels[:, 60:] = 255
    return Frame("source", timestamp_ms, timestamp_ms // 100, 120, 60, pixels)


ROSTER = (
    RosterPlayer("Alpha", TeamRole.TARGET, "Jett"),
    RosterPlayer("Bravo", TeamRole.TARGET, "Sova"),
    RosterPlayer("Charlie", TeamRole.OPPONENT, "Omen"),
    RosterPlayer("Delta", TeamRole.OPPONENT, "Raze"),
)


class KillfeedVisionTests(unittest.TestCase):
    def test_killfeed_allows_the_reviewed_hud_settlement_window(self):
        # The game counts kills for seven seconds after the outcome, and the official totals of
        # two reviewed matches include them.
        self.assertEqual(KILLFEED_POST_OUTCOME_GRACE_MS, 7_000)

    def test_presence_gate_requires_both_broadcast_team_colors(self):
        row = np.zeros((36, 100, 3), dtype=np.uint8)
        row[:, :50] = (80, 80, 210)
        row[:, 50:] = (160, 180, 100)
        self.assertGreater(_structural_presence(row), 0.2)
        self.assertEqual(_structural_presence(np.zeros_like(row)), 0.0)

    def test_default_ocr_keeps_the_longest_name_token_and_its_confidence(self):
        adapter = SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=lambda *_args, **_kwargs: {
                "text": ("FNC", "Alfajer", ""),
                "conf": (80, 44, -1),
            },
        )
        with mock.patch.dict(sys.modules, {"pytesseract": adapter}):
            self.assertEqual(_tesseract_ocr(np.zeros((36, 230, 3)), "killer"), OCRRead("Alfajer", 0.44))

    def test_default_ocr_preserves_uppercase_roster_names(self):
        adapter = SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=lambda *_args, **_kwargs: {
                "text": ("MKOI", "MONSTEERR"),
                "conf": (91, 87),
            },
        )
        with mock.patch.dict(sys.modules, {"pytesseract": adapter}):
            self.assertEqual(
                _tesseract_ocr(np.zeros((36, 230, 3)), "victim"),
                OCRRead("MONSTEERR", 0.87),
            )

    def test_a_stalled_tesseract_read_has_a_deadline_and_abstains(self):
        def stalled_read(_pixels, *, timeout=0, **_kwargs):
            self.assertGreater(timeout, 0, "OCR subprocesses need a deadline")
            self.assertLessEqual(timeout, 5)
            raise RuntimeError("Tesseract process timeout")

        reader = KillfeedReader(
            roi_ocr=lambda *_args: None,
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )
        with mock.patch("pytesseract.image_to_data", side_effect=stalled_read):
            sample = reader.read(_frame(1000), _layout(), ROSTER, round_id="round-1")
        self.assertEqual(sample.rows, ())
        self.assertEqual(sample.coverage, CoverageState.UNREADABLE)

    def test_a_timeout_gap_cannot_duplicate_a_persistent_killfeed_row(self):
        reader = KillfeedReader(
            roi_ocr=lambda *_args: None,
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )
        tracker = KillfeedTracker()

        names = iter(("Alpha", "Charlie", "Alpha", "Charlie"))

        def recognized(_pixels, **_kwargs):
            return {"text": (next(names),), "conf": (99,)}

        with mock.patch("pytesseract.image_to_data", side_effect=recognized):
            first = reader.read(_frame(1000), _layout(), ROSTER, round_id="round-1")
        self.assertEqual(len(first.rows), 1)
        facts = tracker.observe(first)
        with mock.patch("pytesseract.image_to_data", side_effect=RuntimeError("Tesseract process timeout")):
            missing = reader.read(_frame(6100), _layout(), ROSTER, round_id="round-1")
        facts += tracker.observe(missing)
        with mock.patch("pytesseract.image_to_data", side_effect=recognized):
            resumed = reader.read(_frame(6200), _layout(), ROSTER, round_id="round-1")
        self.assertEqual(len(resumed.rows), 1)
        facts += tracker.observe(resumed) + tracker.flush()

        self.assertEqual(len(facts), 1)
        self.assertEqual((facts[0].value.killer, facts[0].value.victim), ("Alpha", "Charlie"))
        self.assertEqual((facts[0].timestamp_ms, facts[0].end_ms), (1000, 1001))

    def test_reader_localizes_complete_team_color_bands_before_ocr(self):
        pixels = np.zeros((60, 120, 3), dtype=np.uint8)
        killfeed = pixels[:, 60:]
        for start, end in ((8, 26), (31, 51)):
            killfeed[start:end, :30] = (80, 80, 210)
            killfeed[start:end, 30:] = (160, 180, 100)
        frame = Frame("source", 1_000, 10, 120, 60, pixels)
        reads = iter(("Alpha", "Charlie", "Bravo", "Delta"))

        def complete_band(row):
            active_rows = np.any(row != 0, axis=(1, 2)).sum()
            return 1.0 if active_rows >= 18 else 0.0

        reader = KillfeedReader(
            ocr=lambda _pixels, _field: OCRRead(next(reads), 0.99),
            row_presence=complete_band,
            row_count=3,
        )

        sample = reader.read(frame, _layout(), ROSTER, round_id="round-1")

        self.assertEqual(
            [(row.killer.player, row.victim.player) for row in sample.rows],
            [("Alpha", "Charlie"), ("Bravo", "Delta")],
        )

    def test_reader_pairs_one_full_roi_ocr_pass_by_row_and_side(self):
        pixels = np.zeros((60, 120, 3), dtype=np.uint8)
        killfeed = pixels[:, 60:]
        killfeed[8:26, :30] = (80, 80, 210)
        killfeed[8:26, 30:] = (160, 180, 100)
        calls = []

        def roi_ocr(_pixels, roster):
            calls.append(tuple(player.player for player in roster))
            return (
                OCRBox("TEAM Alpha", 0.99, 0.20, 0.13, 0.25, 0.20),
                OCRBox("TEAM Charlie", 0.98, 0.70, 0.13, 0.25, 0.20),
            )

        reader = KillfeedReader(
            ocr=lambda *_args: self.fail("per-crop OCR should not run"),
            roi_ocr=roi_ocr,
            row_count=3,
        )
        sample = reader.read(
            Frame("source", 1_000, 10, 120, 60, pixels),
            _layout(),
            ROSTER,
            round_id="round-1",
        )

        self.assertEqual([row.key for row in sample.rows], [("alpha", "charlie")])
        self.assertEqual(len(calls), 1)

    def _names_on_one_row(self, *boxes):
        """Read one row whose texts stand at the given places from left (0) to right (1)."""
        pixels = np.zeros((60, 120, 3), dtype=np.uint8)
        pixels[8:26, 60:90] = (80, 80, 210)
        pixels[8:26, 90:] = (160, 180, 100)
        reader = KillfeedReader(
            ocr=lambda *_args: self.fail("per-crop OCR should not run"),
            roi_ocr=lambda *_args: tuple(
                OCRBox(text, 0.99, middle - 0.05, 0.13, 0.10, 0.20) for text, middle in boxes
            ),
            row_count=3,
        )
        frame = Frame("source", 1_000, 10, 120, 60, pixels)
        sample = reader.read(frame, _layout(), ROSTER, round_id="round-1")
        return [(row.killer.player, row.victim.player) for row in sample.rows]

    def test_the_left_name_is_the_killer_even_when_it_reaches_past_the_middle(self):
        for left, right in ((0.30, 0.80), (0.56, 0.80), (0.20, 0.60)):
            with self.subTest(left=left, right=right):
                self.assertEqual(
                    self._names_on_one_row(("Alpha", left), ("Charlie", right)), [("Alpha", "Charlie")]
                )
                self.assertEqual(
                    self._names_on_one_row(("Alpha", right), ("Charlie", left)), [("Charlie", "Alpha")]
                )

    def test_a_row_without_two_clear_names_is_no_kill(self):
        for boxes in (
            (("Alpha", 0.30),),
            (("Alpha", 0.30), ("Alpha", 0.80)),
            (("Alpha", 0.30), ("Bravo", 0.50), ("Charlie", 0.80)),
            (("Alpha", 0.30), ("Charlie", 0.60), ("Alpha", 0.80)),
        ):
            with self.subTest(boxes=boxes):
                self.assertEqual(self._names_on_one_row(*boxes), [])

    def test_a_half_read_row_does_not_take_a_name_from_elsewhere(self):
        """A stray name left of the row, or two rows that run together in one band of color."""
        first, second = 0.09, 0.23
        for case, *boxes in (
            ("a stray name and the killer", ("Charlie", 0.08, first), ("Alpha", 0.45, first)),
            ("the victims of two rows", ("Charlie", 0.78, first), ("Alpha", 0.80, second)),
            ("the killers of two rows", ("Charlie", 0.45, first), ("Alpha", 0.48, second)),
            ("the killer of one row and the victim of the next", ("Charlie", 0.45, first), ("Alpha", 0.78, second)),
        ):
            with self.subTest(case):
                self.assertEqual(self._names_in_one_band(*boxes), [])
        self.assertEqual(
            self._names_in_one_band(("Charlie", 0.45, first), ("Alpha", 0.78, first + 0.03)),
            [("Charlie", "Alpha")],
        )

    def test_two_teammates_in_a_band_of_both_colors_are_read_once(self):
        self.assertEqual(self._names_in_one_band(("Alpha", 0.45, 0.09), ("Bravo", 0.78, 0.09)), [("Alpha", "Bravo")])

    def _names_in_one_band(self, *boxes):
        """Read one band of color, one and a half rows high, with names at the given (x, y) middles."""
        pixels = np.zeros((240, 480, 3), dtype=np.uint8)
        pixels[4:62, 240:360] = (80, 80, 210)
        pixels[4:62, 360:] = (160, 180, 100)
        reader = KillfeedReader(
            ocr=lambda *_args: OCRRead("", 0.0),
            roi_ocr=lambda *_args: tuple(
                OCRBox(text, 0.99, x - 0.05, y - 0.03, 0.10, 0.06) for text, x, y in boxes
            ),
        )
        layout = replace(_layout(), width=480, height=240)
        sample = reader.read(Frame("source", 1_000, 10, 480, 240, pixels), layout, ROSTER, round_id="round-1")
        return [(row.killer.player, row.victim.player) for row in sample.rows]

    def test_two_teammates_on_a_row_are_no_kill_without_text_positions(self):
        for victim, kills in (("Bravo", 0), ("Charlie", 1)):
            with self.subTest(victim=victim):
                reader = KillfeedReader(
                    ocr=lambda _pixels, field: OCRRead("Alpha" if field == "killer" else victim, 0.99),
                    roi_ocr=lambda *_args: None,
                    row_presence=lambda _pixels: 1.0,
                    row_count=1,
                )
                sample = reader.read(_frame(1_000), _layout(), ROSTER, round_id="round-1")
                self.assertEqual([(row.killer.player, row.victim.player) for row in sample.rows], [("Alpha", victim)])
                tracker = KillfeedTracker()
                self.assertEqual(len((*tracker.observe(sample), *tracker.flush())), kills)

    def test_a_name_with_one_or_two_look_alike_letters_wrong_is_read(self):
        roster = tuple(
            RosterPlayer(name, TeamRole.TARGET) for name in ("flomi", "Quenche", "Marnod", "Tessik", "Bo1t")
        )
        for text, name in (
            ("Ilomi", "flomi"),
            ("homi", "flomi"),
            ("Quencne", "Quenche"),
            ("Ouenohe", None),
            ("Mamod", "Marnod"),
            ("Te55ik", "Tessik"),
            ("TEAM Ilomi", "flomi"),
            # One letter of any kind wrong in a long name.
            ("Quenchx", "Quenche"),
            # Two letters that look like one count as two wrong letters.
            ("Mam0d", None),
            ("fxomi", None),
            ("IIoml", None),
            ("Bolt", "Bo1t"),
            ("8olt", None),
        ):
            with self.subTest(text=text):
                player = resolve_roster_player(text, roster) or resolve_roster_player(text.split()[-1], roster)
                self.assertEqual(player.player if player else None, name)

    def test_a_misread_name_close_to_two_players_stays_unread(self):
        for names, text in (
            (("flomi", "fioma"), "fiomi"),
            (("Kelso", "Kelsa"), "Ke1so"),
            (("Darrek", "Darek"), "Darrck"),
            (("ivo", "invo"), "inv0"),
        ):
            for sides in ((TeamRole.TARGET, TeamRole.TARGET), (TeamRole.TARGET, TeamRole.OPPONENT)):
                with self.subTest(names=names, text=text, sides=sides):
                    roster = tuple(RosterPlayer(name, side) for name, side in zip(names, sides))
                    self.assertIsNone(resolve_roster_player(text, roster))
                    for player in roster:
                        self.assertEqual(resolve_roster_player(player.player, roster), player)

    def test_another_player_two_unlike_letters_away_does_not_hide_a_name(self):
        roster = (RosterPlayer("flomi", TeamRole.TARGET), RosterPlayer("fiona", TeamRole.OPPONENT))
        self.assertEqual(resolve_roster_player("fiomi", roster), roster[0])

    def test_successful_empty_roi_read_does_not_spawn_crop_ocr_without_color_bands(self):
        reader = KillfeedReader(
            ocr=lambda *_args: self.fail("a successful empty ROI read needs no crop OCR"),
            roi_ocr=lambda *_args: (),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )
        sample = reader.read(_frame(1000), _layout(), ROSTER, round_id="round-1")
        self.assertEqual(sample.coverage, CoverageState.VISIBLE)
        self.assertEqual(sample.rows, ())

    def test_unlocalized_text_or_unavailable_roi_ocr_keeps_the_crop_fallback(self):
        for roi_result in (None, (OCRBox("Alpha", 0.99, 0.1, 0.1, 0.2, 0.2),)):
            with self.subTest(roi_result=roi_result):
                reader = KillfeedReader(
                    ocr=lambda _pixels, field: OCRRead("Alpha" if field == "killer" else "Charlie", 0.99),
                    roi_ocr=lambda *_args: roi_result,
                    row_presence=lambda _pixels: 1.0,
                    row_count=1,
                )
                sample = reader.read(_frame(1000), _layout(), ROSTER, round_id="round-1")
                self.assertEqual([row.key for row in sample.rows], [("alpha", "charlie")])

    def test_native_framework_failure_is_unreadable_instead_of_an_empty_read(self):
        for failure in ((False, "framework unavailable"), RuntimeError("framework failed")):
            with self.subTest(failure=failure):
                request_type = mock.Mock()
                request_type.alloc.return_value.init.return_value.results.return_value = ()
                handler_type = mock.Mock()
                perform = handler_type.alloc.return_value.initWithCIImage_options_.return_value.performRequests_error_
                if isinstance(failure, Exception):
                    perform.side_effect = failure
                else:
                    perform.return_value = failure
                modules = (mock.Mock(), mock.Mock(), handler_type, request_type, 1, list, nullcontext)
                reader = KillfeedReader(
                    ocr=lambda *_args: self.fail("native framework failure must remain explicit"),
                    roi_ocr=_apple_vision_ocr,
                    row_count=1,
                )
                frame = _frame(1000)
                frame.pixels[:, 60:90] = (80, 80, 210)
                frame.pixels[:, 90:] = (160, 180, 100)
                with mock.patch("wayfinder.extraction.killfeed._apple_vision_modules", return_value=modules):
                    sample = reader.read(frame, _layout(), ROSTER, round_id="round-1")
                self.assertEqual(sample.coverage, CoverageState.UNREADABLE)
                self.assertEqual(sample.rows, ())

    def test_a_mac_that_cannot_read_a_language_says_so_instead_of_reading_english(self):
        request_type = mock.Mock()
        request = request_type.alloc.return_value.init.return_value
        request.supportedRecognitionLanguagesAndReturnError_.return_value = (("en-US", "fr-FR"), None)
        request.results.return_value = ()
        handler_type = mock.Mock()
        perform = handler_type.alloc.return_value.initWithCIImage_options_.return_value.performRequests_error_
        perform.return_value = (True, None)
        modules = (mock.Mock(), mock.Mock(), handler_type, request_type, 1, list, nullcontext)
        pixels = np.zeros((60, 120, 3), dtype=np.uint8)
        with mock.patch("wayfinder.extraction.killfeed._apple_vision_modules", return_value=modules):
            with self.assertRaisesRegex(TextRecognitionUnavailable, "cannot read Chinese"):
                _apple_vision_ocr(pixels, (), "zh-Hans")
            perform.assert_not_called()
            self.assertEqual(_apple_vision_ocr(pixels, ()), ())
            request.supportedRecognitionLanguagesAndReturnError_.return_value = (("en-US", "zh-Hans"), None)
            self.assertEqual(_apple_vision_ocr(pixels, (), "zh-Hans"), ())

    def test_text_recognition_is_given_macos_text_that_outlives_python(self):
        modules = _apple_vision_modules()
        if modules is None:
            self.skipTest("macOS text recognition is unavailable")
        import objc

        handler_type, request_type = mock.Mock(), mock.Mock()
        request = request_type.alloc.return_value.init.return_value
        request.results.return_value = ()
        perform = handler_type.alloc.return_value.initWithCIImage_options_.return_value.performRequests_error_
        perform.return_value = (True, None)
        fakes = (mock.Mock(), mock.Mock(), handler_type, request_type, *modules[4:])
        with mock.patch("wayfinder.extraction.killfeed._apple_vision_modules", return_value=fakes):
            _apple_vision_ocr(np.zeros((60, 120, 3), dtype=np.uint8), ROSTER)

        lists = [call.call_args.args[0] for call in (request.setCustomWords_, request.setRecognitionLanguages_, perform)]
        for value in lists:
            self.assertIsInstance(value, objc.lookUpClass("NSArray"))
            self.assertNotIsInstance(value, list)
        words = [word for value in lists[:2] for word in value]
        self.assertEqual(words, [*(player.player for player in ROSTER), "en-US"])
        self.assertEqual({type(word) for word in words}, {objc.pyobjc_unicode})

    def test_reader_reuses_successful_rows_until_the_ocr_refresh(self):
        pixels = np.zeros((60, 120, 3), dtype=np.uint8)
        pixels[8:26, 60:90] = (80, 80, 210)
        pixels[8:26, 90:] = (160, 180, 100)
        calls = []

        def ocr(_pixels, field):
            calls.append(field)
            return OCRRead("Alpha" if field == "killer" else "Charlie", 0.99)

        reader = KillfeedReader(ocr=ocr, row_count=3, ocr_refresh_ms=500)
        frame = Frame("source", 1_000, 10, 120, 60, pixels)

        first = reader.read(frame, _layout(), ROSTER, round_id="round-1")
        cached = reader.read(
            replace(frame, timestamp_ms=1_100), _layout(), ROSTER, round_id="round-1"
        )
        refreshed = reader.read(
            replace(frame, timestamp_ms=1_500), _layout(), ROSTER, round_id="round-1"
        )

        self.assertTrue(first.rows and cached.rows and refreshed.rows)
        self.assertEqual(calls, ["killer", "victim", "killer", "victim"])

    def test_reader_ignores_non_name_video_jitter_inside_a_cached_row(self):
        pixels = np.zeros((60, 120, 3), dtype=np.uint8)
        pixels[8:26, 60:90] = (80, 80, 210)
        pixels[8:26, 90:] = (160, 180, 100)
        calls = []

        def ocr(_pixels, field):
            calls.append(field)
            return OCRRead("Alpha" if field == "killer" else "Charlie", 0.99)

        reader = KillfeedReader(ocr=ocr, row_count=3, ocr_refresh_ms=500)
        frame = Frame("source", 1_000, 10, 120, 60, pixels)
        jittered = pixels.copy()
        jittered[10:20, 92:98] = 255

        reader.read(frame, _layout(), ROSTER, round_id="round-1")
        reader.read(
            replace(frame, timestamp_ms=1_100, pixels=jittered),
            _layout(),
            ROSTER,
            round_id="round-1",
        )

        self.assertEqual(calls, ["killer", "victim"])

    def test_reader_refreshes_ocr_when_row_content_changes_inside_the_same_bounds(self):
        pixels = np.zeros((60, 120, 3), dtype=np.uint8)
        pixels[8:26, 60:90] = (80, 80, 210)
        pixels[8:26, 90:] = (160, 180, 100)
        reads = iter(("Alpha", "Charlie", "Bravo", "Delta"))
        reader = KillfeedReader(
            ocr=lambda _pixels, _field: OCRRead(next(reads), 0.99),
            row_count=3,
            ocr_refresh_ms=500,
        )
        frame = Frame("source", 1_000, 10, 120, 60, pixels)
        changed_pixels = pixels.copy()
        changed_pixels[10:20, 66:78] = 255

        first = reader.read(frame, _layout(), ROSTER, round_id="round-1")
        changed = reader.read(
            replace(frame, timestamp_ms=1_100, pixels=changed_pixels),
            _layout(),
            ROSTER,
            round_id="round-1",
        )

        self.assertEqual(first.rows[0].key, ("alpha", "charlie"))
        self.assertEqual(changed.rows[0].key, ("bravo", "delta"))

    def test_reader_carries_structural_onset_into_a_later_roster_read(self):
        pixels = np.zeros((60, 120, 3), dtype=np.uint8)
        pixels[8:26, 60:90] = (80, 80, 210)
        pixels[8:26, 90:] = (160, 180, 100)
        changed_pixels = pixels.copy()
        changed_pixels[10:20, 66:78] = 255
        phase = 0

        def roi_ocr(_pixels, _roster):
            if phase == 1:
                return ()
            killer, victim = (("Alpha", "Charlie") if phase == 0 else ("Bravo", "Delta"))
            return (
                OCRBox(killer, 0.99, 0.20, 0.13, 0.25, 0.20),
                OCRBox(victim, 0.99, 0.70, 0.13, 0.25, 0.20),
            )

        reader = KillfeedReader(roi_ocr=roi_ocr, row_count=3, ocr_refresh_ms=500)
        frame = Frame("source", 1_000, 10, 120, 60, pixels)
        reader.read(frame, _layout(), ROSTER, round_id="round-1")
        phase = 1
        pending = reader.read(
            replace(frame, timestamp_ms=1_100, pixels=changed_pixels),
            _layout(),
            ROSTER,
            round_id="round-1",
        )
        phase = 2
        resolved = reader.read(
            replace(frame, timestamp_ms=1_200, pixels=changed_pixels),
            _layout(),
            ROSTER,
            round_id="round-1",
        )

        self.assertEqual(pending.rows, ())
        self.assertEqual(resolved.rows[0].key, ("bravo", "delta"))
        self.assertEqual(resolved.rows[0].first_seen_ms, 1_100)

    def test_reader_binds_unique_roster_names_and_only_explicit_icons(self):
        def ocr(_pixels, field):
            return OCRRead("Alpha" if field == "killer" else "Charlie", 0.99)

        reader = KillfeedReader(
            ocr=ocr,
            row_presence=lambda _pixels: 0.98,
            icons=lambda _pixels: KillfeedIconRead(
                confidence=0.97,
                weapon="Vandal",
                headshot=True,
                wallbang=False,
                environmental=False,
                assist_tokens=("Bravo",),
            ),
            row_count=1,
        )

        sample = reader.read(
            _frame(1_000),
            _layout(),
            ROSTER,
            round_id="round-1",
        )

        self.assertEqual(len(sample.rows), 1)
        row = sample.rows[0]
        self.assertEqual((row.killer.player, row.victim.player), ("Alpha", "Charlie"))
        self.assertEqual((row.killer.agent, row.victim.agent), ("Jett", "Omen"))
        self.assertEqual(row.assists, ("Bravo",))
        self.assertTrue(row.icon.headshot)
        self.assertTrue(row.evidence[0].startswith("crop-sha256:"))

    def test_reader_fails_closed_for_ambiguous_or_missing_ocr(self):
        ambiguous = ROSTER + (RosterPlayer("Alphaa", TeamRole.TARGET, "Neon"),)
        reader = KillfeedReader(
            ocr=lambda _pixels, field: OCRRead(
                "Alpha" if field == "killer" else "Charlie", 0.99
            ),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
            match_margin=0.2,
        )
        self.assertFalse(
            reader.read(_frame(1_000), _layout(), ambiguous, round_id="round-1").rows
        )

        no_ocr = KillfeedReader(row_presence=lambda _pixels: 1.0, row_count=1)
        self.assertFalse(
            no_ocr.read(_frame(1_000), _layout(), ROSTER, round_id="round-1").rows
        )

        mismatched = replace(_frame(1_000), width=121)
        result = reader.read(mismatched, _layout(), ROSTER, round_id="round-1")
        self.assertEqual(result.coverage, CoverageState.UNKNOWN_LAYOUT)
        self.assertFalse(result.rows)

    def test_reader_retries_calibrated_name_crops_after_broad_ocr_abstains(self):
        killer_reads = iter(
            (OCRRead("noise", 0.90), OCRRead("Alpha", 0.90), OCRRead("Alpha", 0.85))
        )
        reader = KillfeedReader(
            ocr=lambda _pixels, field: (
                next(killer_reads) if field == "killer" else OCRRead("Charlie", 0.90)
            ),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )

        sample = reader.read(_frame(1_000), _layout(), ROSTER, round_id="round-1")

        self.assertEqual([row.key for row in sample.rows], [("alpha", "charlie")])

    def test_reader_abstains_when_calibrated_name_crops_disagree(self):
        killer_reads = iter(
            (OCRRead("noise", 0.90), OCRRead("Alpha", 0.90), OCRRead("Bravo", 0.90))
        )
        reader = KillfeedReader(
            ocr=lambda _pixels, field: (
                next(killer_reads) if field == "killer" else OCRRead("Charlie", 0.90)
            ),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )

        self.assertFalse(
            reader.read(_frame(1_000), _layout(), ROSTER, round_id="round-1").rows
        )

    def test_icon_jitter_does_not_duplicate_one_persistent_row(self):
        reads = iter(
            (
                KillfeedIconRead(0.99, weapon="Vandal", headshot=True),
                KillfeedIconRead(0.99, weapon="Vandal", headshot=None),
            )
        )
        reader = KillfeedReader(
            ocr=lambda _pixels, field: OCRRead(
                "Alpha" if field == "killer" else "Charlie", 0.99
            ),
            row_presence=lambda _pixels: 1.0,
            icons=lambda _pixels: next(reads),
            row_count=1,
        )
        tracker = KillfeedTracker()
        first = reader.read(_frame(1_000), _layout(), ROSTER, round_id="round-1")
        second = reader.read(_frame(1_100), _layout(), ROSTER, round_id="round-1")
        tracker.observe(first)
        tracker.observe(second)
        self.assertEqual(tracker.observe(replace(second, timestamp_ms=1_200, rows=())), ())
        facts = tracker.observe(replace(second, timestamp_ms=6_101, rows=()))
        self.assertEqual(len(facts), 1)
        self.assertTrue(facts[0].value.headshot)

    def test_tracker_emits_one_visibility_interval_and_resets_on_replay(self):
        reader = KillfeedReader(
            ocr=lambda _pixels, field: OCRRead(
                "Alpha" if field == "killer" else "Charlie", 0.99
            ),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )
        tracker = KillfeedTracker()

        first = reader.read(_frame(1_000), _layout(), ROSTER, round_id="round-1")
        second = reader.read(_frame(1_100), _layout(), ROSTER, round_id="round-1")
        gone = replace(second, timestamp_ms=1_200, rows=())
        self.assertEqual(tracker.observe(first), ())
        self.assertEqual(tracker.observe(second), ())
        self.assertEqual(tracker.observe(gone), ())
        facts = tracker.observe(replace(gone, timestamp_ms=6_101))

        self.assertEqual(len(facts), 1)
        fact = facts[0]
        self.assertEqual(fact.kind, ObservationKind.KILL)
        self.assertEqual((fact.timestamp_ms, fact.end_ms), (1_000, 1_101))
        self.assertEqual(
            (fact.value.first_seen_ms, fact.value.last_visible_ms), (1_000, 1_100)
        )

        later = replace(first, timestamp_ms=7_000)
        tracker.observe(later)
        replay = replace(later, timestamp_ms=7_150, coverage=CoverageState.REPLAY, rows=())
        self.assertEqual(len(tracker.observe(replay)), 1)
        resumed = replace(later, timestamp_ms=7_200)
        self.assertEqual(tracker.observe(resumed), ())
        self.assertEqual(tracker.observe(replace(resumed, timestamp_ms=7_300, rows=())), ())
        self.assertEqual(tracker.flush(), ())

    def test_tracker_keeps_one_row_across_a_short_ocr_outage(self):
        reader = KillfeedReader(
            ocr=lambda _pixels, field: OCRRead(
                "Alpha" if field == "killer" else "Charlie", 0.99
            ),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )
        tracker = KillfeedTracker()
        first = reader.read(_frame(1_000), _layout(), ROSTER, round_id="round-1")
        missing = replace(first, timestamp_ms=5_101, rows=())
        resumed = replace(first, timestamp_ms=5_200)

        tracker.observe(first)
        self.assertEqual(tracker.observe(missing), ())
        self.assertEqual(tracker.observe(resumed), ())
        facts = tracker.flush()

        self.assertEqual(len(facts), 1)
        self.assertEqual((facts[0].timestamp_ms, facts[0].end_ms), (1_000, 5_201))

    def test_tracker_bounds_repeated_frame_evidence(self):
        reader = KillfeedReader(
            ocr=lambda _pixels, field: OCRRead(
                "Alpha" if field == "killer" else "Charlie", 0.99
            ),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )
        sample = reader.read(_frame(1_000), _layout(), ROSTER, round_id="round-1")
        tracker = KillfeedTracker()

        for index in range(40):
            row = replace(sample.rows[0], evidence=(f"frame:{index}",))
            tracker.observe(replace(sample, timestamp_ms=1_000 + index, rows=(row,)))

        evidence = tracker.flush()[0].evidence
        self.assertLessEqual(len(evidence), 16)
        self.assertIn("frame:0", evidence)
        self.assertIn("frame:39", evidence)

    def test_tracker_starts_a_new_fact_when_the_same_pair_returns_after_a_long_gap(self):
        reader = KillfeedReader(
            ocr=lambda _pixels, field: OCRRead(
                "Alpha" if field == "killer" else "Charlie", 0.99
            ),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )
        tracker = KillfeedTracker()
        first = reader.read(_frame(1_000), _layout(), ROSTER, round_id="round-1")
        repeated = replace(first, timestamp_ms=6_001)

        emitted = tracker.observe(first) + tracker.observe(repeated)
        facts = emitted + tracker.flush()

        self.assertEqual([row.timestamp_ms for row in facts], [1_000, 6_001])

    def test_round_scoped_trade_keeps_versioned_rule(self):
        tracker = KillfeedTracker(max_gap_ms=0)
        reader = KillfeedReader(
            ocr=lambda _pixels, field: OCRRead(
                "Alpha" if field == "killer" else "Charlie", 0.99
            ),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )
        one = reader.read(_frame(1_000), _layout(), ROSTER, round_id="round-1")
        self.assertEqual(tracker.observe(one), ())
        first = tracker.observe(replace(one, timestamp_ms=1_100, rows=()))[0]
        reverse_reader = KillfeedReader(
            ocr=lambda _pixels, field: OCRRead(
                "Delta" if field == "killer" else "Alpha", 0.99
            ),
            row_presence=lambda _pixels: 1.0,
            row_count=1,
        )
        two = reverse_reader.read(_frame(2_000), _layout(), ROSTER, round_id="round-1")
        second = tracker.observe(two)
        self.assertEqual(second, ())
        second_fact = tracker.observe(replace(two, timestamp_ms=2_100, rows=()))[0]

        derived = add_trade_candidates(
            (first, second_fact), group_key=lambda _fact: "round-1"
        )
        trade = next(row for row in derived if row.kind == ObservationKind.TRADE)
        self.assertEqual(trade.rule_version, TRADE_RULE_VERSION)
        groups = {first.detection_id: "round-1", second_fact.detection_id: "round-2"}
        self.assertFalse(
            any(
                row.kind == ObservationKind.TRADE
                for row in add_trade_candidates(
                    (first, second_fact), group_key=lambda fact: groups[fact.detection_id]
                )
            )
        )


if __name__ == "__main__":
    unittest.main()
