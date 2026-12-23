"""Seeded generated checks: a few fixed seeds in the suite, any number of fresh ones from the command line."""
import argparse
import fcntl
import functools
import hashlib
import os
import pickle
import random
import tempfile
import time
import zlib
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from backend import workflow
from wayfinder import official_match
from wayfinder.extraction import automatic_broadcast, clips, decode, layout_recognition, scoreboard, vision


# tools/verify.py names a folder here, so that the test processes it runs side by side share what each would make alone.
SHARED = "TACTICUE_TEST_SHARED"
_kept = {}


def kept(key, make):
    """Return make(), made once for each key. Nobody may change what this returns."""

    if key not in _kept:
        folder = os.environ.get(SHARED)
        _kept[key] = _shared(Path(folder) / hashlib.sha256(repr(key).encode()).hexdigest(), make) if folder else make()
    return _kept[key]


def _shared(path, make):
    # Another process that makes the same thing holds the lock, and waiting for it is cheaper than making it twice.
    with open(f"{path}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            value = make()
            unfinished = Path(f"{path}.part")
            unfinished.write_bytes(pickle.dumps(value))
            os.replace(unfinished, path)
            return value
    return pickle.loads(path.read_bytes())


def made_once(write):
    """Draw a recording once. Every test still gets a file of its own."""

    @functools.wraps(write)
    def copy(path, *args, **kwargs):
        def draw():
            write(path, *args, **kwargs)
            return path.read_bytes()

        what = repr((args, sorted(kwargs.items())))
        if " at 0x" in what:  # An address does not say what the object draws.
            write(path, *args, **kwargs)
        else:
            path.write_bytes(kept(("recording", write.__module__, write.__qualname__, what), draw))

    return copy


@functools.lru_cache(maxsize=64)
def _digest(path, _state):
    data, digest, start = Path(path).read_bytes(), hashlib.sha256(), 0
    while start < len(data):
        size, kind = int.from_bytes(data[start : start + 4]), data[start + 4 : start + 8]
        if not 8 <= size <= len(data) - start:  # The last box, a large one, or no MP4 at all.
            kind, size = b"", len(data) - start
        if kind != b"free":
            digest.update(data[start : start + size])
        start += size
    return digest.hexdigest()


def _content(path):
    """The SHA-256 of an MP4 file without its empty boxes, read again after any change to the file.

    Tests add an empty box to get another file with the same pictures.
    """

    state = Path(path).stat()
    return _digest(str(path), (state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns))


class _Decoded:
    """What the real decoder gave for one recording: each picture packed, by its place in the recording."""

    def __init__(self, source):
        self.times, self.pictures, self.stats, self.fps = decode._picture_times(source), {}, None, None

    def read(self, source, wanted, source_id):
        """Decode the pictures that are still missing, and return all that belong to the wanted times."""

        def keep(frame):
            shape = frame.pixels.shape if isinstance(frame.pixels, np.ndarray) else None
            pictures[frame.frame_index] = replace(frame, pixels=None), shape, zlib.compress(frame.pixels, 1)

        pictures = {index: self.pictures[index] for index in wanted.values() if index in self.pictures}
        missing = tuple(timestamp for timestamp, index in wanted.items() if index not in pictures)
        return pictures, *decode.visit_selective(source, decode.DecodePlan(missing), keep, source_id=source_id)

    def frame(self, index, source_id):
        frame, shape, packed = self.pictures[index]
        pixels = bytearray(zlib.decompress(packed))
        return replace(frame, source_id=source_id, pixels=memoryview(pixels) if shape is None else
                       np.frombuffer(pixels, np.uint8).reshape(shape))


_decoded: dict[str, _Decoded] = {}


def _visit_once(source, plan, visitor, *, source_id=None, **options):
    """visit_selective, except that the real decoder reads each picture of a recording only once."""

    if options or not plan.timestamps_ms or not Path(source).is_file():
        return decode.visit_selective(source, plan, visitor, source_id=source_id, **options)
    content = _content(source)
    recording = _decoded.get(content) or _Decoded(source)
    wanted = {timestamp: recording.times._nearest(timestamp) for timestamp in plan.timestamps_ms}
    if not recording.pictures.keys() >= set(wanted.values()):
        pictures, recording.stats, recording.fps = kept(
            ("pictures", content, plan.timestamps_ms), lambda: recording.read(source, wanted, source_id))
        recording.pictures.update(pictures)
        _decoded[content] = recording
    indices = sorted(set(wanted.values()))
    for index in indices:
        visitor(recording.frame(index, source_id or str(source)))
    count = len(indices)
    return replace(recording.stats, planned_frames=count, frames_read=count, decode_ms=0.0), recording.fps


def _cut_once(spec, source_path, store, **options):
    """regenerate_clip, except that ffmpeg cuts each clip of a recording only once."""

    def cut():
        clip = clips.regenerate_clip(spec, source_path, store, **options)
        return clip, store.resolve(clip).read_bytes()

    clip, content = kept(("clip", spec.sha256, _content(source_path), repr(sorted(options.items()))), cut)
    store.put_bytes(content, clip.media_type)
    return clip


def _measured_once(measure):
    def measured(source, **options):
        if not Path(source).is_file():
            return measure(source, **options)
        return kept((measure.__name__, _content(source), repr(sorted(options.items()))), lambda: measure(source, **options))

    return measured


@contextmanager
def decoded_once():
    """Let the app decode and cut each recording once, however often and in however many tests it analyzes it.

    What is kept belongs to the bytes of the recording, so one that a test changes is read again. Every analysis gets
    pictures and clip files of its own. The tests of the decoder and of the clips themselves do not use this.

    Three things differ from the real decoder: when it fails halfway, the app gets none of the pictures before the failure,
    a decoder that a test replaces is not asked for a recording already seen, and only new pictures count as seeks and copies.
    """

    with ExitStack() as stack:
        for module in (official_match, automatic_broadcast, layout_recognition, scoreboard, vision, workflow):
            stack.enter_context(mock.patch.object(module, "visit_selective", _visit_once))
        stack.enter_context(mock.patch.object(workflow, "regenerate_clip", _cut_once))
        for name in ("probe_duration_ms", "probe_readable_end_ms"):
            stack.enter_context(mock.patch.object(workflow, name, _measured_once(getattr(decode, name))))
        yield


def hold_hardware_decoder(test):
    """Let one test at a time use the hardware decoder of this machine. On the virtual Macs of GitHub it fails when several do."""
    lock = open(Path(tempfile.gettempdir()) / "tacticue-hardware-decoder.lock", "w")
    test.addCleanup(lock.close)
    fcntl.flock(lock, fcntl.LOCK_EX)


class GeneratedFailure(AssertionError):
    pass


def check_seeds(run, seeds):
    """Call run(rng, log) once per seed; a failure names the seed and every step that was logged."""
    for seed in seeds:
        steps = []
        try:
            run(random.Random(seed), steps.append)
        except Exception as error:
            lines = '\n'.join(f'  {number}. {step}' for number, step in enumerate(steps, 1))
            raise GeneratedFailure(f'seed {seed} failed: {type(error).__name__}: {error}\n{lines}') from error


def main(run):
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=int(time.time()), help='first seed; later ones count up')
    parser.add_argument('--count', type=int, help='number of seeds to run')
    parser.add_argument('--seconds', type=float, default=60, help='time to run for when --count is not given')
    parser.add_argument('--keep-going', action='store_true', help='report every failing seed')
    options = parser.parse_args()
    started, seed, failed = time.monotonic(), options.seed, []
    while seed - options.seed < options.count if options.count else time.monotonic() - started < options.seconds:
        try:
            check_seeds(run, [seed])
        except GeneratedFailure as error:
            failed.append(seed)
            print(error, flush=True)
            if not options.keep_going:
                break
        seed += 1
    print(f'seeds {options.seed}..{seed - 1}: {seed - options.seed - len(failed)} passed, {len(failed)} failed {failed[:20]}, '
          f'{time.monotonic() - started:.0f} s')
    raise SystemExit(bool(failed))
