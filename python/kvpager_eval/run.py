import argparse
import csv
import hashlib
import itertools
import json
import platform
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from fnmatch import fnmatch
from pathlib import Path

from . import oracle
from .metrics import summarize
from .trace import read, sha256

UNCOMPARED = ("meta_bytes", "confirm_fails")


def demand(events, block):
    length, pages, live = {}, 0, 0
    peak = dict.fromkeys(("live", "pages", "tokens"), 0)
    for ev in events:
        if ev.op in ("C", "F"):
            length[ev.seq] = length[ev.parent] if ev.op == "F" else 0
            pages += (length[ev.seq] + block - 1) // block
            live += 1
        elif ev.op == "R":
            pages -= (length.pop(ev.seq) + block - 1) // block
            live -= 1
        else:
            old = length[ev.seq]
            length[ev.seq] = old + len(ev.toks)
            pages += (length[ev.seq] + block - 1) // block - (old + block - 1) // block
            peak["tokens"] = max(peak["tokens"], length[ev.seq])
        peak["live"] = max(peak["live"], live)
        peak["pages"] = max(peak["pages"], pages)
    return peak


def expand(grid):
    keys = sorted(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def jobs(spec, traces):
    for path in traces:
        head, events = read(path)
        meta = dict(head)
        if meta["role"] not in spec.get("roles", [meta["role"]]):
            continue
        for policy_set in spec["policies"]:
            for knobs in expand(policy_set.get("grid", {})):
                block = knobs.get("block_tokens", spec["geometry"]["block_tokens"])
                need = demand(events, block)
                for pool in policy_set.get("pools", spec["pools"]):
                    for policy in policy_set["names"]:
                        cfg = spec["geometry"] | knobs | {"policy": policy, "max_seq_tokens": need["tokens"]}
                        token = oracle.Config(**cfg).token_bytes
                        if pool == "ample":
                            pages = (spec.get("ample_factor", 2) * need["live"] * need["tokens"] + block - 1) // block
                        else:
                            pages = max(1, int(float(pool) * need["pages"]))
                        cfg["pool_bytes"] = pages * block * token
                        yield path, pool, oracle.Config(**cfg), bool(policy_set.get("oracle_length", False)), policy_set.get("label"), meta


def in_scope(meta, pool, cfg, block, seed):
    if meta["workload"] == "hash":
        return True
    if meta["role"] != "primary" or pool != "ample":
        return False
    return int(meta["seed"]) == seed or (cfg.policy in ("paged", "kvpager") and cfg.block_tokens == block)


def driver_args(binary, trace, cfg, oracle_length, **output):
    flags = {"trace": trace, "policy": cfg.policy, "layers": cfg.layers, "kv-heads": cfg.kv_heads, "head-dim": cfg.head_dim, "dtype-bytes": cfg.dtype_bytes}
    flags |= {"block-tokens": cfg.block_tokens, "pool-bytes": cfg.pool_bytes, "max-seq-tokens": cfg.max_seq_tokens, "keep-cached": int(cfg.keep_cached)}
    flags |= {"hash-bits": cfg.hash_bits, "realloc-min": cfg.realloc_min_tokens, "realloc-growth": cfg.realloc_growth_pct, "realloc-round": cfg.realloc_round_tokens}
    flags |= {"best-fit": int(cfg.best_fit), "oracle-length": int(oracle_length)} | output
    return [str(binary)] + [str(x) for key, val in flags.items() for x in (f"--{key}", val)]


def driver_rows(events, stream):
    reader = csv.reader(stream)
    header = next(reader, [])
    for i, (ev, row) in enumerate(itertools.zip_longest(events, reader)):
        if ev is None or row is None or row[:4] != [str(i), str(ev.t), ev.op, str(ev.seq)]:
            raise RuntimeError(f"sample {i} does not line up with the trace")
        yield ev, row[4], dict(zip(header[5:], map(int, row[5:])))


def check(rows, expected):
    for i, ((ev, status, got), (_, want_status, want)) in enumerate(zip(rows, expected)):
        diff = {k: (got[k], want[k]) for k in want if k not in UNCOMPARED and got[k] != want[k]}
        if status != want_status:
            diff["status"] = status, want_status
        if diff:
            raise RuntimeError(f"mismatch at event {i} ({ev.op} seq {ev.seq}), driver then oracle: {diff}")
        yield ev, status, got


def run_job(args):
    spec = json.loads(Path(args.job).read_text(encoding="utf-8"))
    cfg = oracle.Config(**spec["config"])
    events = read(spec["trace"]).events
    out = Path(spec["out"])
    started = time.monotonic()
    expected = oracle.replay(events, cfg, spec["oracle_length"])
    if spec["driver"]:
        argv = driver_args(spec["driver"], spec["trace"], cfg, spec["oracle_length"], samples="/dev/stdout", summary="/dev/null")
        with subprocess.Popen(argv, stdout=subprocess.PIPE, text=True) as driver:
            rows = driver_rows(events, driver.stdout)
            if spec["agreement"]:
                rows = check(rows, expected)
            metrics = summarize(rows, cfg)
        if driver.returncode:
            raise SystemExit(f"driver exited with {driver.returncode}")
    else:
        metrics = summarize(expected, cfg)
    if spec["pool"] == "ample" and metrics["ooms"]:
        raise SystemExit("the ample pool ran out of memory")
    record = spec | {"metrics": metrics, "seconds": round(time.monotonic() - started, 3)}
    part = out.with_suffix(".part")
    part.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
    part.replace(out)


def run_experiment(args):
    with open(args.config, "rb") as f:
        spec = tomllib.load(f)
    traces = sorted(p for pattern in spec["traces"] for p in args.traces.glob(pattern))
    if args.only:
        traces = [p for p in traces if any(fnmatch(p.name, pattern) for pattern in args.only)]
    if not traces:
        raise SystemExit("no traces match the config")
    args.out.mkdir(parents=True, exist_ok=True)
    hashes = {p: sha256(p) for p in traces}
    env = {"python": platform.python_version(), "platform": platform.platform(), "driver_sha256": sha256(args.driver) if args.driver else None}
    def pending():
        for path, pool, cfg, oracle_length, label, meta in jobs(spec, traces):
            agreement = spec.get("agreement", True)
            if args.scope_seed is not None:
                agreement = agreement and in_scope(meta, pool, cfg, spec["geometry"]["block_tokens"], args.scope_seed)
            job = {"trace": str(path), "trace_sha256": hashes[path], "pool": pool, "config": asdict(cfg), "oracle_length": oracle_length, "commit": args.commit, "env": env}
            job |= {"driver": str(args.driver) if args.driver else None, "agreement": agreement, "timeout": spec["timeout_s"]}
            if label:
                job["label"] = label
            key = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:20]
            out = args.out / f"{path.stem}-{cfg.policy}-{key}.json"
            if not out.exists():
                yield job | {"out": str(out)}

    def launch(job):
        spec_path = Path(job["out"]).with_suffix(".job")
        spec_path.write_text(json.dumps(job), encoding="utf-8")
        log = args.logs / (spec_path.stem + ".log")
        with open(log, "w", encoding="utf-8") as f:
            try:
                code = subprocess.run([sys.executable, "-I", "-B", "-m", "kvpager_eval.run", "job", str(spec_path)], stdout=f, stderr=f, timeout=job["timeout"]).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        if code == 0:
            spec_path.unlink()
            log.unlink()
        return job["out"], code

    args.logs.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as ex:
        queued = [(job["agreement"], ex.submit(launch, job)) for job in pending()]
        print(f"{len(queued)} jobs, {sum(checked for checked, _ in queued)} with the oracle check", flush=True)
        failed = [(out, code) for out, code in (f.result() for _, f in queued) if code != 0]
    for out, code in failed[:20]:
        print(f"failed ({code}): {out}")
    if failed:
        raise SystemExit(f"{len(failed)} jobs failed, logs in {args.logs}")


def main():
    p = argparse.ArgumentParser(description="Replay traces under every policy, check driver against oracle and write metrics.")
    sub = p.add_subparsers(required=True)
    one = sub.add_parser("job", help="run a single job file")
    one.add_argument("job")
    one.set_defaults(func=run_job)
    many = sub.add_parser("experiment", help="run every job of an experiment config")
    many.add_argument("config", type=Path)
    many.add_argument("--traces", type=Path, required=True)
    many.add_argument("--out", type=Path, required=True)
    many.add_argument("--logs", type=Path, required=True)
    many.add_argument("--commit", required=True)
    many.add_argument("--driver", type=Path, help="kvreplay binary, without it the oracle alone produces the metrics")
    many.add_argument("--workers", type=int, default=4)
    many.add_argument("--scope-seed", type=int, help="check against the oracle only paged and kvpager on primary ample traces at the config's block size, every ample job of this seed's primary traces, and every hash trace job")
    many.add_argument("--only", nargs="+", help="file name patterns, for short runs on a part of the traces")
    many.set_defaults(func=run_experiment)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
