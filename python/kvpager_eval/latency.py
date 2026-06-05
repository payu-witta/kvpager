import argparse
import json
import subprocess
import tomllib
from dataclasses import replace
from pathlib import Path
from statistics import median

from .run import driver_args, jobs


def spread(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def main():
    p = argparse.ArgumentParser(description="Time manager operations over repeated replays of one trace.")
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True, help="experiment config, its ample pool jobs are timed")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arena", choices=("null", "host", "cuda"), default="null")
    p.add_argument("--geometry", type=int, nargs=3, metavar=("LAYERS", "KV_HEADS", "HEAD_DIM"), help="replaces the geometry of the config")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--timeout", type=float, default=900)
    args = p.parse_args()
    with open(args.config, "rb") as f:
        spec = tomllib.load(f)
    if args.geometry:
        spec["geometry"] |= dict(zip(("layers", "kv_heads", "head_dim"), args.geometry))
    cap = None
    if args.arena == "cuda":
        query = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "--id=0"]
        cap = int(subprocess.run(query, check=True, capture_output=True, text=True, timeout=60).stdout) * 2**20 - 2**30
    out = {"trace": args.trace.name, "arena": args.arena, "geometry": spec["geometry"], "repeats": args.repeats, "policies": {}}
    for _, pool, cfg, oracle_length, label, _ in jobs(spec, [args.trace]):
        if pool != "ample" or oracle_length or cfg.block_tokens != spec["geometry"]["block_tokens"]:
            continue
        if cap and cfg.pool_bytes > cap:
            page = cfg.block_tokens * cfg.token_bytes
            cfg = replace(cfg, pool_bytes=cap // page * page)
        argv = driver_args(args.driver, args.trace, cfg, False, samples="", summary="/dev/stdout", arena=args.arena, repeats=args.repeats, warmup=1)
        result = json.loads(subprocess.run(argv, check=True, capture_output=True, text=True, timeout=args.timeout).stdout)
        name = cfg.policy + ("_best_fit" if cfg.best_fit and cfg.policy == "contig_reserve" else "") + (f"_{label}" if label else "")
        if result["final"]["ooms"]:
            raise SystemExit(f"{name} ran out of memory with a pool of {cfg.pool_bytes} bytes")
        runs = result["repeats"]
        ops = {op: {"n": runs[0][op]["n"], "p50_ns": spread([r[op]["p50_ns"] for r in runs]), "p99_ns": spread([r[op]["p99_ns"] for r in runs])} for op in runs[0]}
        out["policies"][name] = {"pool_bytes": cfg.pool_bytes, "clock_overhead_ns": result["clock_overhead_ns"], "ops": ops}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
