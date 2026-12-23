import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.decode import DecodePlan, decode_selective, videotoolbox_available


@unittest.skipUnless(
    videotoolbox_available() and shutil.which("ffmpeg"),
    "Apple decode parity requires macOS FFmpeg with VideoToolbox",
)
class VideoToolboxDecodeTests(unittest.TestCase):
    def test_hardware_decode_selection_and_copy_reporting(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "tiny.mp4"
            created = subprocess.run(
                (
                    shutil.which("ffmpeg"),
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=size=640x360:rate=10:duration=11",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(source),
                ),
                capture_output=True,
                text=True,
                check=False,
            )
            if created.returncode:
                self.skipTest(f"FFmpeg H.264 fixture unavailable: {created.stderr.strip()}")
            try:
                result = decode_selective(
                    source,
                    DecodePlan.requested(timestamps_ms=tuple(range(200, 10_300, 100))),
                    backend="videotoolbox",
                )
            except ContractError as exc:
                self.skipTest(f"VideoToolbox runtime gate: {exc}")

        self.assertEqual(
            [frame.frame_index for frame in result.frames], list(range(2, 103))
        )
        self.assertEqual(result.stats.backend, "ffmpeg-videotoolbox-corevideo")
        self.assertTrue(result.stats.hardware_decode)
        self.assertTrue(result.stats.optimized)
        self.assertEqual(result.stats.seeks, 1)
        self.assertEqual(result.stats.copies, 101)
        self.assertTrue(all(frame.pixel_format == "rgb24" for frame in result.frames))


if __name__ == "__main__":
    unittest.main()
