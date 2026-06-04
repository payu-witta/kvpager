import argparse
import io
import random
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from . import oracle
from .run import check, driver_args, driver_rows
from .schedule import with_finals
from .trace import Event, write

COVERAGE = ("evictions", "cow_copies", "fork_copies", "realloc_moves", "realloc_inplace", "hit_blocks", "seal_dups", "ooms", "confirm_fails")


def random_events(rng):
    events, live, waiting = [], [], set()
    seqs = 0
    heads = [tuple(rng.randrange(3) for _ in range(rng.randrange(1, 30))) for _ in range(rng.randrange(1, 4))]
    for t in range(rng.randrange(20, 250)):
        r = rng.random()
        sealed = [s for s in live if s not in waiting]
        if r < 0.18 or not live:
            prompt = rng.choice(heads)[:rng.randrange(1, 31)] + tuple(rng.randrange(3) for _ in range(rng.randrange(1, 8)))
            events += [Event(t, "C", seqs), Event(t, "P", seqs, toks=prompt)]
            if rng.random() < 0.5:
                events.append(Event(t, "K", seqs))
            else:
                waiting.add(seqs)
            live.append(seqs)
            seqs += 1
        elif r < 0.28 and waiting:
            s = rng.choice(sorted(waiting))
            waiting.remove(s)
            events.append(Event(t, "K", s))
        elif r < 0.43 and sealed:
            events.append(Event(t, "F", seqs, parent=rng.choice(sealed)))
            live.append(seqs)
            seqs += 1
        elif r < 0.55:
            s = live.pop(rng.randrange(len(live)))
            if s in waiting:
                waiting.remove(s)
                events.append(Event(t, "K", s))
            events.append(Event(t, "R", s))
        elif r < 0.6 and sealed:
            s = rng.choice(sealed)
            events += [Event(t, "P", s, toks=tuple(rng.randrange(3) for _ in range(rng.randrange(1, 20)))), Event(t, "K", s)]
        elif sealed:
            events.append(Event(t, "D", rng.choice(sealed), toks=tuple(rng.randrange(3) for _ in range(rng.choice((1, 1, 1, 2, 7))))))
    return with_finals(events)


def random_config(rng):
    block = rng.choice((1, 2, 3, 4, 8, 16))
    policy = rng.choice(oracle.POLICIES)
    limit = rng.choice((0, 0, 24, 40, 100, 4000))
    if policy == "contig_reserve" and not limit:
        limit = rng.choice((24, 64, 400))
    pool = rng.choice((1, 2, 4, 8, 16, 32, 64, 400)) * 2 * block + rng.randrange(2 * block)
    cfg = oracle.Config(layers=1, kv_heads=1, head_dim=1, dtype_bytes=1, block_tokens=block, policy=policy, pool_bytes=pool, max_seq_tokens=limit)
    knobs = dict(keep_cached=rng.random() < 0.7, hash_bits=rng.choice((1, 2, 5, 64, 64)), realloc_min_tokens=rng.choice((0, 1, 5, 16)))
    knobs |= dict(realloc_growth_pct=rng.choice((0, 10, 50, 100, 250)), realloc_round_tokens=rng.choice((1, 3, 8)), best_fit=rng.random() < 0.5)
    return replace(cfg, **knobs)


def compare(driver, path, events, cfg, oracle_length, expected=None):
    write(path, [], events)
    argv = driver_args(driver, path, cfg, oracle_length, samples="/dev/stdout", summary="/dev/null")
    run = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    if run.returncode:
        raise RuntimeError(f"driver exited {run.returncode}: {run.stderr[-600:]}")
    return list(check(driver_rows(events, io.StringIO(run.stdout)), oracle.replay(events, expected or cfg, oracle_length)))


def control(driver, path):
    events = random_events(random.Random(0))
    cfg = oracle.Config(layers=1, kv_heads=1, head_dim=1, dtype_bytes=1, block_tokens=4, policy="kvpager", pool_bytes=3200)
    try:
        compare(driver, path, events, cfg, False, replace(cfg, policy="paged_cow"))
    except RuntimeError as e:
        return str(e)
    raise SystemExit("negative control failed: a mismatched policy went unnoticed")


def main():
    p = argparse.ArgumentParser(description="Compare the replay driver with the oracle on random traces and configs.")
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--cases", type=int, default=20000)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--seconds", type=float, default=600)
    args = p.parse_args()
    statuses, covered = Counter(), Counter()
    started = time.monotonic()
    done = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "case.trace"
        print("negative control detected:", control(args.driver, path)[:100])
        for seed in range(args.first_seed, args.first_seed + args.cases):
            if time.monotonic() - started > args.seconds:
                break
            rng = random.Random(seed)
            events, cfg = random_events(rng), random_config(rng)
            oracle_length = rng.random() < 0.15
            try:
                rows = compare(args.driver, path, events, cfg, oracle_length)
            except RuntimeError as e:
                raise SystemExit(f"seed {seed}: {str(e)[:900]} {cfg}")
            statuses.update(status for _, status, _ in rows)
            covered.update((cfg.policy, k) for k in COVERAGE if rows and rows[-1][2][k])
            done += 1
    print(f"{done} cases with identical samples, events by status: {dict(statuses)}")
    for policy in oracle.POLICIES:
        print(policy, {k: covered[policy, k] for k in COVERAGE if covered[policy, k]})


if __name__ == "__main__":
    main()
