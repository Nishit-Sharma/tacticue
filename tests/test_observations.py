import hashlib
import json
import subprocess
import tempfile
import unittest
import unittest.mock
from datetime import date
from pathlib import Path

from wayfinder.artifacts import ArtifactStore
from wayfinder.extraction.clips import ClipSpec
from wayfinder.extraction.contract import ContractError
from wayfinder.extraction import (
    BroadcastInterval,
    BroadcastState,
    CombatEvent,
    Composition,
    DetectedFact,
    DetectorVersion,
    EconomyState,
    ObjectiveState,
    ObservationContext,
    ObservationKind,
    PlayerAgentAssignment,
    SideAssignment,
    TeamIdentity,
    TeamRole,
    UtilityUse,
    extract_observations,
    evidence_clip,
    regenerate_clip,
    store_clip_spec,
)
from wayfinder.game_state import reconstruct_game_state
from wayfinder.maps import OfficialMapRegistry
from wayfinder.rounds import RoundSide, RoundSignal, RoundSignalKind, SpikeState


ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "observations" / "golden_sequence.json"
REGISTRY = ROOT / "data" / "maps" / "registry.json"


def _game_state():
    intervals = (
        BroadcastInterval(0, 2_000, BroadcastState.PRE_MAP, 1.0),
        BroadcastInterval(2_000, 12_000, BroadcastState.LIVE_OBSERVER_FEED, 1.0),
        BroadcastInterval(12_000, 13_000, BroadcastState.REPLAY_TRANSITION, 1.0),
        BroadcastInterval(13_000, 15_000, BroadcastState.REPLAY, 1.0),
        BroadcastInterval(15_000, 16_000, BroadcastState.REPLAY_TRANSITION, 1.0),
        BroadcastInterval(16_000, 28_000, BroadcastState.LIVE_OBSERVER_FEED, 1.0),
        BroadcastInterval(28_000, 29_000, BroadcastState.MAP_END, 1.0),
    )
    signals = []
    for timestamp, kind, number in (
        (2_000, RoundSignalKind.SETUP, 1),
        (3_000, RoundSignalKind.LIVE_START, 1),
        (11_000, RoundSignalKind.ROUND_OUTCOME, 1),
        (16_000, RoundSignalKind.SETUP, 2),
        (17_000, RoundSignalKind.LIVE_START, 2),
        (27_000, RoundSignalKind.FINAL_ROUND_OUTCOME, 2),
    ):
        signals.append(RoundSignal(timestamp, kind, "reviewed", number, reviewed=True))
    return reconstruct_game_state(intervals, signals)


def _role(value):
    return TeamRole(value) if value is not None else TeamRole.UNKNOWN


def _fact(row, source_id):
    kind = ObservationKind(row["kind"])
    value = row["value"]
    if kind == ObservationKind.TEAM_IDENTITY:
        payload = TeamIdentity(_role(value["team_role"]), value["team_name"])
    elif kind == ObservationKind.PLAYER_AGENT:
        payload = PlayerAgentAssignment(
            _role(value["team_role"]), value["player"], value["agent"]
        )
    elif kind == ObservationKind.COMPOSITION:
        payload = Composition(
            _role(value["team_role"]),
            tuple(value["agents"]) if value["agents"] is not None else None,
        )
    elif kind == ObservationKind.SIDE:
        payload = SideAssignment(
            _role(value["team_role"]),
            RoundSide(value["side"]) if value["side"] is not None else None,
        )
    elif kind == ObservationKind.ECONOMY:
        payload = EconomyState(
            _role(value["team_role"]),
            value["buy"],
            value["credits"],
            value["loadout_value"],
        )
    elif kind == ObservationKind.OBJECTIVE:
        payload = ObjectiveState(
            SpikeState(value["spike_state"]) if value["spike_state"] else None,
            _role(value["team_role"]),
            value["player"],
            value["site"],
        )
    elif kind == ObservationKind.KILL:
        payload = CombatEvent(
            value["killer"],
            value["victim"],
            _role(value["killer_role"]),
            _role(value["victim_role"]),
            value["weapon"],
            tuple(value["assists"]) if value["assists"] is not None else None,
        )
    else:
        payload = UtilityUse(
            _role(value["team_role"]),
            value["player"],
            value["agent"],
            value["utility"],
            value["target"],
        )
    return DetectedFact(
        row["id"],
        source_id,
        row["timestamp_ms"],
        kind,
        payload,
        DetectorVersion("recorded-hud", "1.2.0", "hud-semantic", "3.1.0"),
        row["confidence"],
        row["channel"],
        evidence=(f"fixture:{row['id']}",),
    )


class ObservationExtractionTests(unittest.TestCase):
    def test_regenerated_clip_excludes_frames_before_requested_interval(self):
        import cv2

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=64x64:r=10:d=5",
                "-f", "lavfi", "-i", "color=blue:s=64x64:r=10:d=2",
                "-f", "lavfi", "-i", "color=green:s=64x64:r=10:d=3", "-filter_complex",
                "[0:v][1:v][2:v]concat=n=3:v=1:a=0", "-c:v", "libx264", "-g", "1000",
                "-sc_threshold", "0", "-y", str(source),
            ], check=True)
            store = ArtifactStore(root / "artifacts")
            spec = ClipSpec("fixture", hashlib.sha256(source.read_bytes()).hexdigest(), 5000, 7000)
            reference = regenerate_clip(spec, source, store)
            self.assertEqual(reference.media_type, "video/mp4")
            legacy = root / "legacy.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-ss", "5", "-i", str(source), "-t", "2", "-c", "copy", "-y", str(legacy)], check=True)
            self.assertNotEqual(reference.sha256, hashlib.sha256(legacy.read_bytes()).hexdigest())
            capture = cv2.VideoCapture(str(store.resolve(reference)))
            frames = []
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    frames.append(frame[32, 32].tolist())
            finally:
                capture.release()
            self.assertEqual(len(frames), 20)
            self.assertTrue(all(blue > 200 and red < 40 for blue, _green, red in frames))
            with self.assertRaises(ContractError):
                regenerate_clip(ClipSpec("fixture", spec.source_sha256, 9000, 11000), source, store)
            with self.assertRaises(ContractError):
                ClipSpec("fixture", spec.source_sha256, 2000, 2000)
            with self.assertRaises(subprocess.CalledProcessError):
                regenerate_clip(spec, source, store, ffmpeg="false")

    def _clip_frames(self, store, reference):
        import cv2

        capture = cv2.VideoCapture(str(store.resolve(reference)))
        frames = []
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    return frames
                frames.append(frame[32, 32].tolist())
        finally:
            capture.release()

    def test_unaligned_clip_excludes_the_frame_after_its_interval(self):
        for audio in (False, True):
            with self.subTest(audio=audio), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "source.mp4"
                subprocess.run([
                    "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=64x64:r=30:d=5",
                    "-f", "lavfi", "-i", "color=red:s=64x64:r=30:d=2",
                    *(("-f", "lavfi", "-i", "sine=frequency=440:duration=7") if audio else ()),
                    "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]",
                    *(("-map", "2:a", "-c:a", "aac") if audio else ()),
                    "-c:v", "libx264", "-g", "300", "-sc_threshold", "0", "-y", str(source),
                ], check=True)
                store = ArtifactStore(root / "artifacts")
                sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
                # Expected counts are the source frames whose own time is inside [start, 5000).
                for timestamp_ms, expected in ((4000, 120), (4010, 119), (4020, 119), (4025, 119)):
                    with self.subTest(timestamp_ms=timestamp_ms):
                        spec = evidence_clip(source_id="fixture", source_sha256=sha256,
                            timestamp_ms=timestamp_ms, interval_start_ms=0, interval_end_ms=5000)
                        reference = regenerate_clip(spec, source, store)
                        frames = self._clip_frames(store, reference)
                        self.assertTrue(all(blue > 200 and red < 40 for blue, _green, red in frames), frames[-1])
                        self.assertEqual(len(frames), expected)
                        streams = subprocess.run(
                            ("ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                             str(store.resolve(reference))), capture_output=True, text=True, check=True).stdout.split()
                        self.assertEqual("audio" in streams, audio)

    def test_clip_requires_video_across_the_whole_claimed_span(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tail, hole = root / "tail.mp4", root / "hole.mp4"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=64x64:r=10:d=4",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=7", "-c:v", "libx264",
                "-c:a", "aac", "-y", str(tail),
            ], check=True)
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=64x64:r=10:d=7",
                "-vf", "select='not(between(t,2,3.5))'", "-fps_mode", "passthrough",
                "-c:v", "libx264", "-y", str(hole),
            ], check=True)
            store = ArtifactStore(root / "artifacts")
            for source, start_ms, end_ms, covered in (
                (tail, 2000, 6800, False), (tail, 2000, 4200, False), (tail, 2000, 4000, True),
                (hole, 1000, 5000, False), (hole, 1000, 2500, False), (hole, 3000, 5000, False),
                (hole, 4000, 6000, True),
            ):
                with self.subTest(source=source.name, start_ms=start_ms, end_ms=end_ms):
                    spec = ClipSpec("fixture", hashlib.sha256(source.read_bytes()).hexdigest(), start_ms, end_ms)
                    if covered:
                        self.assertEqual(len(self._clip_frames(store, regenerate_clip(spec, source, store))),
                                         (end_ms - start_ms) // 100)
                    else:
                        with self.assertRaisesRegex(ContractError, "video does not cover"):
                            regenerate_clip(spec, source, store)

    def test_clip_spans_exactly_the_time_its_pictures_are_on_screen(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stutter, tail = root / "stutter.mp4", root / "tail.mp4"
            # Frames 121 and 122 are missing, so the picture at 4000 stays on screen until 4100.
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=96x64:r=30:d=8",
                "-vf", "select='not(between(n,121,122))'", "-fps_mode", "passthrough",
                "-c:v", "libx264", "-y", str(stutter),
            ], check=True)
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=64x64:r=10:d=4",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=7", "-c:v", "libx264",
                "-c:a", "aac", "-y", str(tail),
            ], check=True)
            store = ArtifactStore(root / "artifacts")
            for source, start_ms, end_ms, span, frames in (
                (stutter, 1000, 4099, (1000, 4099), 91),
                (stutter, 1000, 4060, (1000, 4060), 91),
                (stutter, 4000, 8000, (4000, 8000), 118),
                # The picture at 4000 began before the interval, so it is neither shown nor claimed.
                (stutter, 4010, 8000, (4100, 8000), 117),
                # Frames start at 1066.667 and 1100; both round to a whole millisecond.
                (stutter, 1067, 1101, (1067, 1101), 2),
                (stutter, 1067, 1100, (1067, 1100), 1),
                (tail, 1040, 4045, (1100, 4000), 29),
            ):
                with self.subTest(source=source.name, start_ms=start_ms, end_ms=end_ms):
                    spec = ClipSpec("fixture", hashlib.sha256(source.read_bytes()).hexdigest(), start_ms, end_ms)
                    clip = regenerate_clip(spec, source, store)
                    self.assertEqual((clip.start_ms, clip.end_ms), span)
                    self.assertEqual(len(self._clip_frames(store, clip)), frames)

    def test_clip_rejects_audio_only_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "short-video.mp4"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=64x64:r=10:d=1",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=5", "-c:v", "libx264",
                "-c:a", "aac", "-y", str(source),
            ], check=True)
            store = ArtifactStore(root / "artifacts")
            spec = ClipSpec("fixture", hashlib.sha256(source.read_bytes()).hexdigest(), 3000, 4000)
            with self.assertRaisesRegex(ContractError, "no decodable video"):
                regenerate_clip(spec, source, store)
            def empty_output(command, check):
                Path(command[-1]).touch()
            with self.assertRaisesRegex(ContractError, "no decodable video"):
                regenerate_clip(spec, source, store, runner=empty_output)
            self.assertEqual(list(store.root.iterdir()), [])

    def setUp(self):
        self.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        revision = OfficialMapRegistry(REGISTRY).resolve(
            "Ascent",
            source_date=date(2025, 7, 20),
            patch_window_id="vct-emea-stage2-patch-a",
        )
        self.context = ObservationContext(
            self.fixture["source_id"],
            self.fixture["source_sha256"],
            self.fixture["map_game_id"],
            revision.display_name,
            revision.revision_id,
            self.fixture["target_team"],
            self.fixture["opponent"],
        )
        self.facts = tuple(
            _fact(row, self.fixture["source_id"]) for row in self.fixture["facts"]
        )

    def test_golden_sequence_is_typed_owned_deduplicated_and_replay_free(self):
        observations = extract_observations(
            self.facts, context=self.context, game_state=_game_state()
        )
        payloads = [row.to_dict() for row in observations]

        self.assertTrue(observations)
        self.assertEqual({row.round_number for row in observations}, {1})
        self.assertTrue(all(row.source_id == self.fixture["source_id"] for row in observations))
        self.assertTrue(all(row.map_game_id == self.fixture["map_game_id"] for row in observations))
        self.assertTrue(all(row.detector_versions for row in observations))
        self.assertTrue(all(0 <= row.detector_confidence <= 1 for row in observations))
        self.assertFalse(any("replay-kill" in row.supporting_detection_ids for row in observations))

        derke = next(row for row in observations if row.kind == ObservationKind.PLAYER_AGENT)
        self.assertEqual(derke.value.agent, "Jett")
        self.assertEqual(
            set(derke.supporting_detection_ids),
            {"select-derke", "hud-derke-1", "hud-derke-2"},
        )
        composition = next(row for row in observations if row.kind == ObservationKind.COMPOSITION)
        self.assertEqual(set(composition.value.agents), {"Jett", "Omen", "Killjoy", "KAY/O", "Sova"})

        kills = [row for row in observations if row.kind == ObservationKind.KILL]
        trades = [row for row in observations if row.kind == ObservationKind.TRADE]
        utilities = [row for row in observations if row.kind == ObservationKind.UTILITY_USE]
        self.assertEqual(len(kills), 2)
        self.assertEqual(len(trades), 1)
        self.assertEqual(len(utilities), 1)
        self.assertEqual(set(kills[0].supporting_detection_ids), {"kill-1a", "kill-1b"})
        self.assertEqual(trades[0].value.trader, "Westside")
        self.assertTrue(all(row.clip.sha256 == row.to_dict()["clip"]["sha256"] for row in observations))

        economy = next(row for row in observations if row.kind == ObservationKind.ECONOMY)
        self.assertIsNone(economy.value.buy)
        self.assertIsNone(payloads[[row.kind for row in observations].index(ObservationKind.ECONOMY)]["value"]["credits"])

    def test_conflicting_agent_sources_preserve_unknown(self):
        conflict = (
            DetectedFact(
                "select",
                self.context.source_id,
                1_000,
                ObservationKind.PLAYER_AGENT,
                PlayerAgentAssignment(TeamRole.TARGET, "Derke", "Jett"),
                DetectorVersion("select", "1"),
                0.9,
                "agent_select",
            ),
            DetectedFact(
                "hud",
                self.context.source_id,
                2_500,
                ObservationKind.PLAYER_AGENT,
                PlayerAgentAssignment(TeamRole.TARGET, "Derke", "Raze"),
                DetectorVersion("hud", "1"),
                0.9,
                "live_hud",
            ),
        )

        observation = extract_observations(
            conflict, context=self.context, game_state=_game_state()
        )[0]

        self.assertIsNone(observation.value.agent)
        self.assertIn("player_agent_conflict:Jett|Raze", observation.conflicts)

    def test_assignment_support_stays_in_round_and_out_of_replay(self):
        facts = (
            DetectedFact(
                "select-jett",
                self.context.source_id,
                1_000,
                ObservationKind.PLAYER_AGENT,
                PlayerAgentAssignment(TeamRole.TARGET, "Derke", "Jett"),
                DetectorVersion("select", "1"),
                0.95,
                "agent_select",
            ),
            DetectedFact(
                "live-jett",
                self.context.source_id,
                2_500,
                ObservationKind.PLAYER_AGENT,
                PlayerAgentAssignment(TeamRole.TARGET, "Derke", "Jett"),
                DetectorVersion("hud", "1"),
                0.9,
                "live_hud",
            ),
            DetectedFact(
                "replay-raze",
                self.context.source_id,
                13_000,
                ObservationKind.PLAYER_AGENT,
                PlayerAgentAssignment(TeamRole.TARGET, "Derke", "Raze"),
                DetectorVersion("hud", "1"),
                0.99,
                "live_hud",
            ),
            DetectedFact(
                "round-two-raze",
                self.context.source_id,
                16_500,
                ObservationKind.PLAYER_AGENT,
                PlayerAgentAssignment(TeamRole.TARGET, "Derke", "Raze"),
                DetectorVersion("hud", "1"),
                0.9,
                "live_hud",
            ),
        )

        observations = extract_observations(
            facts, context=self.context, game_state=_game_state()
        )
        round_one = next(row for row in observations if row.round_number == 1)
        round_two = next(row for row in observations if row.round_number == 2)

        self.assertEqual(round_one.value.agent, "Jett")
        self.assertEqual(set(round_one.supporting_detection_ids), {"select-jett", "live-jett"})
        self.assertFalse(round_one.conflicts)
        self.assertIsNone(round_two.value.agent)
        self.assertNotIn("replay-raze", round_two.supporting_detection_ids)
        self.assertIn("player_agent_conflict:Jett|Raze", round_two.conflicts)

    def test_clip_spec_and_regenerated_clip_are_content_addressed(self):
        observation = extract_observations(
            self.facts, context=self.context, game_state=_game_state()
        )[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"source bytes")
            source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
            spec = type(observation.clip)(
                observation.clip.source_id,
                source_sha,
                observation.clip.start_ms,
                observation.clip.end_ms,
            )
            store = ArtifactStore(root / "artifacts")
            spec_reference = store_clip_spec(store, spec)

            def fake_ffmpeg(command, check):
                self.assertTrue(check)
                Path(command[-1]).write_bytes(b"regenerated evidence clip")
                Path(command[command.index("framecrc") + 1]).write_text("0, 0, 0, 1, 1, 0x00000000\n")

            with unittest.mock.patch(
                "wayfinder.extraction.clips.file_sha256",
                side_effect=AssertionError("verified source should not be rehashed"),
            ), unittest.mock.patch("wayfinder.extraction.clips.probe_duration_ms", return_value=spec.end_ms), unittest.mock.patch("wayfinder.extraction.clips.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps({"frames": [
                {"best_effort_timestamp_time": str(value / 10), "duration_time": "0.1"} for value in range((spec.end_ms - spec.start_ms) // 100)]}))):
                clip_reference = regenerate_clip(
                    spec,
                    source,
                    store,
                    runner=fake_ffmpeg,
                    verified_source_sha256=source_sha,
                )

            self.assertEqual(spec_reference.sha256, spec.sha256)
            self.assertEqual(
                clip_reference.sha256,
                hashlib.sha256(b"regenerated evidence clip").hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
