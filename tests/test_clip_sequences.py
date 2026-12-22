"""Random requests against real recordings: a clip claims only time its own pictures are on screen."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.generated import check_seeds, main
from wayfinder.artifacts import ArtifactStore, file_sha256
from wayfinder.extraction.clips import ClipSpec, regenerate_clip
from wayfinder.extraction.contract import ContractError
from wayfinder.extraction.decode import probe_duration_ms

RATES = (10, 24000 / 1001, 25, 30000 / 1001, 30, 60000 / 1001, 60)
# The documented limits: longest time without a new picture, and how far a request may run past the last one.
GAP_MS, TAIL_MS = 250, 50
# Encoded times are rounded, so a request this close to a limit may go either way.
ROUNDING_MS = 2


def numbered_frames(count):
    """64 x 64 pictures whose sixteen blocks spell the picture's own number."""
    bits = (np.arange(count)[:, None] >> np.arange(16)) & 1
    return (bits.reshape(count, 4, 4).repeat(16, axis=1).repeat(16, axis=2) * 255).astype(np.uint8).tobytes()


def numbers(path):
    """The picture numbers a video shows, in order."""
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0', '-fps_mode', 'passthrough', '-f', 'rawvideo',
                          '-pix_fmt', 'gray', '-'], capture_output=True, check=True).stdout
    blocks = np.frombuffer(raw, np.uint8).reshape(-1, 4, 16, 4, 16).mean(axis=(2, 4)) > 127
    return (blocks.reshape(-1, 16) << np.arange(16)).sum(axis=1).tolist()


class Recording:
    def __init__(self, rng, log, root, held_end=False):
        """held_end: the last pictures are each held for a while, and the sound runs on after them."""
        self.path = root / f'recording{"-held" if held_end else ""}.{rng.choice(["mp4", "mp4", "mkv"])}'
        fps, seconds = rng.choice(RATES), rng.uniform(1.5, 5)
        count = int(fps * seconds)
        missing = []
        kind = 'held end' if held_end else rng.choice(['steady', 'stutter', 'stutter', 'hole'])
        if kind == 'stutter':
            missing = [(at, at + rng.randint(0, max(0, int(fps * 0.2) - 2))) for at in rng.sample(range(1, count), 6)]
        elif kind == 'hole':
            at = rng.randint(1, count - 1)
            missing = [(at, at + int(fps * rng.uniform(0.25, 1.2)))]
        elif kind == 'held end':
            at = count - 1
            for _ in range(3):
                held = rng.randint(1, max(1, int(fps * 0.2) - 1))
                missing.append((at - held, at - 1))
                at -= held + 1
        audio = rng.uniform(0.3, 2) if held_end else rng.choice([None, 0, rng.uniform(0, 0.1), rng.uniform(0.1, 2)])
        late = rng.choice([0, 0, rng.randint(1, 240)]) if audio is not None else 0
        offset = rng.choice([0, 0, 0, 5])
        log(f'{self.path.suffix} {fps:.3f} fps, {count} pictures without {missing}, audio {audio if audio is None else round(audio, 3)} s '
            f'longer, pictures {late} ms late, times from {offset} s')
        kept = '*'.join(f'not(between(n,{first},{last}))' for first, last in missing) or '1'
        subprocess.run([
            'ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', '64x64', '-r', f'{fps:.6f}', '-i', 'pipe:0',
            *(('-f', 'lavfi', '-i', f'sine=duration={count / fps + audio:.3f}', '-c:a', 'aac') if audio is not None else ()),
            '-vf', f"select='{kept}',setpts=PTS+{late / 1000}/TB", '-fps_mode', 'passthrough', '-c:v', 'libx264', '-preset', 'ultrafast',
            '-bf', str(rng.choice([0, 2])), '-g', str(rng.choice([1, 12, 300])), '-pix_fmt', 'yuv420p',
            '-output_ts_offset', str(offset), '-y', str(self.path),
        ], input=numbered_frames(count), check=True)
        probe = json.loads(subprocess.run([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
            'frame=best_effort_timestamp_time,duration_time:format=start_time', '-of', 'json', str(self.path),
        ], capture_output=True, check=True).stdout)
        start = float(probe['format']['start_time'])
        times = [(float(frame['best_effort_timestamp_time']) - start) * 1000 for frame in probe['frames']]
        # A picture stays on screen until the next one; the last one for as long as the recording says.
        ends = [*times[1:], times[-1] + float(probe['frames'][-1].get('duration_time', 0)) * 1000]
        self.pictures = list(zip(numbers(self.path), times, ends))
        self.duration = probe_duration_ms(self.path)
        self.sha = file_sha256(self.path)

    def request(self, rng):
        """Mostly edges next to the time a picture appears or the recording ends."""
        def edge():
            time = rng.choice([rng.choice(self.pictures)[rng.choice([1, 2])], self.pictures[-1][2], self.duration,
                               rng.uniform(0, self.duration)])
            return min(self.duration + 1, max(0, round(time) + rng.choice([-20, -2, -1, 0, 0, 1, 2, 20, 45, 60])))
        start = edge()
        end = rng.choice([edge(), edge(), start + rng.randint(1, 60)])
        return (start, end) if start < end else (end, start + 1)

    def request_of_the_last_pictures(self, rng):
        first = self.pictures[-rng.randint(1, 3)]
        start = round(first[1]) - rng.randint(0, 3)
        return start, min(self.duration, max(start + 1, round(self.pictures[-1][2]) + rng.randint(-5, 200)))

    def check(self, start, end, store):
        shown, other = ([row for row in self.pictures if start <= round(row[1] + tie) < end] for tie in (-0.01, 0.01))
        if shown != other:
            return 'skipped: a picture at an exact half millisecond may count for either side'
        waits = [after - before for before, after in zip([start, *(row[1] for row in shown)], [row[1] for row in shown])]
        # A picture held for longer than the limit counts as shown only up to it.
        tail = end - min(shown[-1][2], shown[-1][1] + GAP_MS) if shown else end - start
        excess = max(max(waits, default=0) - GAP_MS, tail - TAIL_MS, end - self.duration)
        try:
            clip = regenerate_clip(ClipSpec('recording', self.sha, start, end), self.path, store)
        except ContractError as error:
            assert not shown or excess > -ROUNDING_MS, f'refused a covered request: {error}'
            return 'refused'
        assert shown and excess < ROUNDING_MS, f'accepted a request with {excess:.1f} ms too much missing, claims {clip.start_ms}..{clip.end_ms}'
        found = numbers(store.resolve(clip))
        assert found == [row[0] for row in shown], f'shows pictures {found}, requested {[row[0] for row in shown]}'
        assert start <= clip.start_ms < clip.end_ms <= end, f'claims {clip.start_ms}..{clip.end_ms}'
        assert clip.start_ms == round(shown[0][1]), f'claims from {clip.start_ms}, first picture at {shown[0][1]:.1f}'
        assert clip.end_ms <= max(shown[-1][2] + 1, clip.start_ms + 1), f'claims to {clip.end_ms}, last picture leaves at {shown[-1][2]:.1f}'
        assert clip.end_ms >= min(end, shown[-1][2], shown[-1][1] + GAP_MS) - 1, f'claims only to {clip.end_ms}, last picture leaves at {shown[-1][2]:.1f}'
        return f'{clip.start_ms}..{clip.end_ms}'


def run(rng, log, requests=8):
    with tempfile.TemporaryDirectory() as directory:
        recording = Recording(rng, log, Path(directory))
        store = ArtifactStore(Path(directory) / 'artifacts')
        for _ in range(requests):
            start, end = recording.request(rng)
            log(f'request {start}..{end} of {recording.duration}')
            log(f'  {recording.check(start, end, store)}')
        recording = Recording(rng, log, Path(directory), held_end=True)
        for _ in range(3):
            start, end = recording.request_of_the_last_pictures(rng)
            log(f'last pictures {start}..{end} of {recording.duration}')
            log(f'  {recording.check(start, end, store)}')


class ClipSequenceTests(unittest.TestCase):
    def test_random_requests_claim_only_the_pictures_they_show(self):
        check_seeds(run, [*range(6), 206, 310])


if __name__ == '__main__':
    main(run)
