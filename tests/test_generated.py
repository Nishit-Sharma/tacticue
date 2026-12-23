"""What the tests share about a generated recording must be what the app's own decoder and clip cutter give."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from backend import workflow
from tests import generated
from wayfinder.artifacts import ArtifactStore, file_sha256
from wayfinder.extraction import decode, vision
from wayfinder.extraction.clips import ClipSpec, regenerate_clip
from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.decode import DecodePlan


def draw(path, shade):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    for index in range(40):
        frame = np.full((180, 320, 3), shade, np.uint8)
        frame[:, index * 8 : index * 8 + 8] = 255
        writer.write(frame)
    writer.release()


def seen(visit, source, times):
    frames = []
    visit(source, DecodePlan.requested(times), frames.append, source_id="recording")
    return [(frame.metadata(), frame.pixels.tobytes()) for frame in frames]


class DecodedOnceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "map.mp4"
        draw(self.source, 40)
        # Two decoders would not give the same pixels, and the one of a virtual Mac fails now and then.
        self.enterContext(mock.patch.object(decode, "_videotoolbox_gate", return_value=(False, "not in this test")))
        self.enterContext(mock.patch.dict(generated._kept, clear=True))
        self.enterContext(mock.patch.dict(generated._decoded, clear=True))
        self.enterContext(generated.decoded_once())

    def test_every_look_gives_the_pictures_and_times_of_the_real_decoder(self):
        for times in ((0, 500, 1_000), (400, 500, 610, 3_900), (1_000, 0), (90_000,)):
            with self.subTest(times=times):
                self.assertEqual(seen(vision.visit_selective, self.source, times), seen(decode.visit_selective, self.source, times))

    def test_a_picture_is_decoded_once_and_nobody_can_change_it_for_others(self):
        first = seen(vision.visit_selective, self.source, (0, 500))
        with mock.patch.object(decode, "visit_selective", side_effect=AssertionError("decoded again")):
            vision.visit_selective(self.source, DecodePlan.requested((0, 500)), lambda frame: frame.pixels.fill(7))
            self.assertEqual(seen(workflow.visit_selective, self.source, (500, 0)), first)

    def test_a_changed_recording_is_read_again(self):
        first = seen(vision.visit_selective, self.source, (500,))
        length = workflow.probe_duration_ms(self.source)
        draw(self.source, 90)
        self.assertNotEqual(seen(vision.visit_selective, self.source, (500,)), first)
        self.source.write_bytes(b"no recording")
        for look in (lambda: seen(vision.visit_selective, self.source, (500,)), lambda: workflow.probe_duration_ms(self.source)):
            with self.assertRaises(ContractError):
                look()
        self.assertGreater(length, 0)

    def test_an_empty_box_makes_another_file_with_the_same_pictures(self):
        before = generated._content(self.source)
        data = self.source.read_bytes()
        self.source.write_bytes(data + b"\0\0\0\x10free" + bytes(8))
        self.assertEqual(generated._content(self.source), before)
        for other in (data + b"\0\0\0\x10more" + bytes(8), data[:-1] + bytes([data[-1] ^ 1]), data + b"\0"):
            self.source.write_bytes(other)
            self.assertNotEqual(generated._content(self.source), before)

    def test_every_store_gets_the_clip_that_the_app_would_cut(self):
        spec = ClipSpec("1", file_sha256(self.source), 500, 1_500)
        stores = [ArtifactStore(self.root / name) for name in ("one", "two", "real")]
        first = workflow.regenerate_clip(spec, self.source, stores[0])
        with mock.patch.object(generated.clips, "regenerate_clip", side_effect=AssertionError("cut again")):
            self.assertEqual(workflow.regenerate_clip(spec, self.source, stores[1]), first)
        self.assertEqual(regenerate_clip(spec, self.source, stores[2]), first)
        self.assertEqual(len({file_sha256(store.resolve(first)) for store in stores}), 1)
        draw(self.source, 90)
        with self.assertRaisesRegex(ContractError, "does not match"):
            workflow.regenerate_clip(spec, self.source, stores[0])

    def test_another_process_takes_what_the_first_one_made_and_never_a_failure(self):
        made = []

        def make():
            made.append(1)
            if len(made) == 1:
                raise OSError("disk full")
            return {"pictures": 3}

        with mock.patch.dict("os.environ", {generated.SHARED: str(self.root)}):
            with self.assertRaises(OSError):
                generated.kept("key", make)
            for _process in range(2):
                self.assertEqual(generated.kept("key", make), {"pictures": 3})
                generated._kept.clear()
            self.assertEqual(generated.kept("other key", lambda: 4), 4)
        self.assertEqual(len(made), 2)


if __name__ == "__main__":
    unittest.main()
