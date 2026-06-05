import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, geometric_mean

from .report import load_results
from .trace import read

REALLOC_KNOBS = ("realloc_min_tokens", "realloc_growth_pct", "realloc_round_tokens", "best_fit")
SLACK = 1.02


def forked_tokens(events):
    length, total = {}, 0
    for ev in events:
        match ev.op:
            case "C":
                length[ev.seq] = 0
            case "F":
                length[ev.seq] = length[ev.parent]
                total += length[ev.seq]
            case "P" | "D":
                length[ev.seq] += len(ev.toks)
    return total


def primary(results, traces):
    seen = {}
    for r in results:
        if r["name"] not in seen:
            t = read(traces / f"{r['name']}.trace")
            seen[r["name"]] = dict(t.meta), forked_tokens(t.events)
        meta, forked = seen[r["name"]]
        if meta["split"] != "dev":
            raise SystemExit("tuning reads dev results only")
        if meta["role"] == "primary":
            yield r | {"forked_tokens": forked}


def grouped(results, key):
    out = defaultdict(list)
    for r in results:
        out[key(r)].append(r)
    jobs = {len(v) for v in out.values()}
    if len(jobs) > 1:
        raise SystemExit(f"grid points cover different numbers of jobs: {sorted(jobs)}")
    return out


def block_choice(results):
    mine = [r for r in results if r["pool"] == "ample" and r["config"]["policy"] in ("paged", "kvpager") and r["config"]["keep_cached"]]
    found = grouped(mine, lambda r: r["config"]["block_tokens"])
    score = {b: geometric_mean(r["metrics"]["peak_bytes"] for r in v) for b, v in found.items()}
    best = max(b for b in score if score[b] <= SLACK * min(score.values()))
    return {"block_tokens": best, "score": score}


def keep_cached_choice(results, block):
    mine = [r for r in results if r["pool"] != "ample" and r["config"]["policy"] == "kvpager" and r["config"]["block_tokens"] == block]
    found = grouped(mine, lambda r: r["config"]["keep_cached"])
    admitted = {k: fmean(r["metrics"]["admitted_share"] for r in v) for k, v in found.items()}
    return {"keep_cached": admitted[True] >= admitted[False], "admitted_share": admitted}


def realloc_choice(results):
    mine = [r for r in results if r["pool"] == "ample" and r["config"]["policy"] == "contig_realloc"]
    found = grouped(mine, lambda r: tuple(r["config"][k] for k in REALLOC_KNOBS))
    table = []
    for knobs, v in found.items():
        copied = sum(r["metrics"]["copied_tokens"] for r in v)
        forked = sum(r["forked_tokens"] for r in v)
        appended = sum(r["metrics"]["appended_tokens"] for r in v)
        row = dict(zip(REALLOC_KNOBS, knobs))
        row |= {"peak_bytes": geometric_mean(r["metrics"]["peak_bytes"] for r in v), "copied_per_appended": copied / appended, "moved_per_appended": (copied - forked) / appended}
        table.append(row)
    table.sort(key=lambda r: (r["peak_bytes"], r["copied_per_appended"]))
    bounded = [r for r in table if r["moved_per_appended"] <= 1]
    return {"chosen": bounded[0] if bounded else None, "unconstrained": table[0], "grid": table}


def main():
    p = argparse.ArgumentParser(description="Apply the pre-stated knob selection rules to dev results.")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results = list(primary(load_results(args.results), args.traces))
    block = block_choice(results)
    out = {"block": block, "keep_cached": keep_cached_choice(results, block["block_tokens"]), "contig_realloc": realloc_choice(results)}
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
