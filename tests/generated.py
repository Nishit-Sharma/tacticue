"""Seeded generated checks: a few fixed seeds in the suite, any number of fresh ones from the command line."""
import argparse
import functools
import random
import time


def made_once(write):
    """Draw a recording once in each test process. Every test still gets a file of its own."""
    made = {}

    @functools.wraps(write)
    def copy(path, *args, **kwargs):
        key = repr((args, sorted(kwargs.items())))
        if key not in made:
            write(path, *args, **kwargs)
            made[key] = path.read_bytes()
        else:
            path.write_bytes(made[key])

    return copy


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
