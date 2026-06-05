import argparse
import csv
import json
import tomllib
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median

from .analytic import every_prefix, predict
from .oracle import CONTIG, PAGED
from .trace import read

SHARING = ("W1", "W2", "W3", "W4", "W5")
METRICS = ("peak_bytes", "mean_bytes", "admitted_share", "peak_live_seqs", "ooms", "occupancy_at_oom", "hit_share", "copied_bytes", "cow_copies", "fork_copies", "realloc_moves", "realloc_inplace", "internal_frag_at_peak", "internal_frag_mean", "peak_cached_bytes", "mean_cached_bytes", "peak_resident_bytes", "peak_footprint", "peak_meta_bytes", "dedup_at_peak", "dedup_mean", "jw_measure3", "jw_measure4")
OPTIONAL = ("unused_tokens_per_seq", "unusable_index_at_peak", "unusable_index_mean", "largest_free_share_at_peak", "largest_free_share_mean")
CELL = ("role", "workload", "variant", "load", "prefill_us", "pool", "block_tokens", "keep_cached")


def load_results(folder):
    out = []
    for path in sorted(folder.glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        r["name"] = Path(r["trace"]).stem
        out.append(r)
    return out


def per_trace(results):
    groups = defaultdict(dict)
    for r in results:
        policy = r["config"]["policy"] + ("_oracle_length" if r["oracle_length"] else "")
        if r["config"]["best_fit"] and policy == "contig_reserve":
            policy += "_best_fit"
        if "label" in r:
            policy += "_" + r["label"]
        key = r["name"], r["pool"], r["config"]["block_tokens"], r["config"]["keep_cached"]
        if policy in groups[key]:
            raise SystemExit(f"two results for {key} {policy}: give one of them a label")
        groups[key][policy] = r
    return groups


def rows(groups, traces):
    load = lru_cache(maxsize=1)(read)
    for (name, pool, block, keep), got in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        trace = load(traces / f"{name}.trace")
        meta = dict(trace.meta)
        row = {"trace": name, "pool": pool, "block_tokens": block, "keep_cached": keep, "trace_sha256": got[next(iter(got))]["trace_sha256"]}
        row |= {k: meta[k] for k in ("workload", "variant", "load", "seed", "split", "role", "sealing")}
        row["prefill_us"] = json.loads(meta["timing"])["prefill_us"]
        for policy, r in sorted(got.items()):
            m = r["metrics"]
            row |= {f"{policy}.{k}": m[k] for k in METRICS}
            row |= {f"{policy}.{k}": m[k] for k in OPTIONAL if k in m}
        base = got["paged"]["metrics"]["peak_bytes"] if "paged" in got else None
        if base:
            for policy, r in got.items():
                row[f"{policy}.saving"] = 1 - r["metrics"]["peak_bytes"] / base
        contig = [p for p in got if got[p]["config"]["policy"] in CONTIG]
        for group, names in (("contig_best", [p for p in contig if not got[p]["oracle_length"]]), ("contig_or_oracle", contig)):
            if not names:
                continue
            row[f"{group}.admitted_share"] = max(got[p]["metrics"]["admitted_share"] for p in names)
            if pool != "ample":
                continue
            best = min(names, key=lambda p: got[p]["metrics"]["peak_bytes"])
            row[group] = best
            row |= {f"{group}.{k}": got[best]["metrics"][k] for k in ("peak_bytes", "copied_bytes")}
            if "kvpager" in got:
                row[f"kvpager.saving_vs_{group}"] = 1 - got["kvpager"]["metrics"]["peak_bytes"] / got[best]["metrics"]["peak_bytes"]
        if set(got) & set(PAGED):
            row["half_page_tokens"] = (block - 1) / 2
        if pool == "ample" and base and meta["workload"] != "hash":
            for column, tree in (("predicted_saving", None), ("every_prefix_saving", every_prefix(trace, block))):
                plain, shared = predict(trace, block, tree)
                row[column] = (plain - shared) / plain
        yield row


def cell_rows(table):
    by = defaultdict(list)
    for r in table:
        by[tuple(r[k] for k in CELL)].append(r)
    for key, group in sorted(by.items(), key=lambda kv: tuple(map(str, kv[0]))):
        columns = dict.fromkeys(k for r in group for k in r if "." in k)
        for policy in dict.fromkeys(k.split(".")[0] for k in columns):
            row = dict(zip(CELL, key)) | {"policy": policy, "seeds": len(group)}
            for column in (k for k in columns if k.startswith(policy + ".")):
                values = [r[column] for r in group if r.get(column) is not None]
                name = column.removeprefix(policy + ".")
                if values:
                    row |= {f"{name}.median": median(values), f"{name}.min": min(values), f"{name}.max": max(values), f"{name}.seeds": len(values)}
            yield row


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prediction_holds(measured, predicted):
    if predicted >= 0.02:
        return abs(measured - predicted) <= 0.05 * predicted
    return abs(measured - predicted) <= 0.01


def spread(rows):
    s = [r["kvpager.saving"] for r in rows]
    return {"traces": len(s), "median_saving": median(s), "min": min(s), "max": max(s), "share_at_least_25": sum(x >= 0.25 for x in s) / len(s)}


def summary(rows):
    out = spread(rows)
    for name, keys in (("per_load", ("load",)), ("per_cell", ("variant", "load"))):
        by = defaultdict(list)
        for r in rows:
            by["-".join(r[k] for k in keys)].append(r)
        out[name] = {k: spread(v) for k, v in sorted(by.items(), key=lambda kv: (len(kv[0]), kv[0]))}
    predicted = [r for r in rows if "predicted_saving" in r]
    out["prediction_misses"] = [r["trace"] for r in predicted if not prediction_holds(r["kvpager.saving"], r["predicted_saving"])]
    if predicted:
        out["largest_gap_to_every_prefix"] = max(abs(r["kvpager.saving"] - r["every_prefix_saving"]) for r in predicted)
    return out


def verdicts(table, block):
    ample = [r for r in table if r["pool"] == "ample" and "kvpager.saving" in r]
    cells = defaultdict(list)
    other = defaultdict(list)
    for r in ample:
        if r["block_tokens"] == block:
            cells[r["role"], r["workload"]].append(r)
        elif r["role"] == "primary":
            other[r["block_tokens"], r["workload"]].append(r)
    out = {"block_tokens": block, "workloads": {w: summary(v) for (role, w), v in sorted(cells.items()) if role == "primary"}}
    for (b, w), v in sorted(other.items()):
        out.setdefault("secondary_block_sizes", {}).setdefault(str(b), {})[w] = summary(v)
    for (role, w), v in sorted(cells.items()):
        if role == "primary":
            continue
        by = defaultdict(list)
        for r in v:
            by[f"{r['variant']}-prefill{r['prefill_us']}"].append(r)
        out.setdefault(role, {})[w] = {k: summary(x) for k, x in sorted(by.items())}
    found = out["workloads"]
    passing = [w for w in SHARING if w in found and found[w]["median_saving"] >= 0.25]
    out["H1"] = {"passing": passing, "met": len(passing) >= 3, "complete": all(w in found for w in SHARING)}
    out["H2"] = {"met": not any(found[w]["prediction_misses"] for w in found if w in SHARING)}
    if "W0" in found:
        out["H3"] = {"met": all(abs(r["kvpager.saving"]) <= 0.01 for r in cells["primary", "W0"])}
    return out


def main():
    p = argparse.ArgumentParser(description="Collect job results into a per-trace table and evaluate the thresholds.")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True, help="experiment config, the thresholds apply to its block size")
    p.add_argument("--table", type=Path, required=True, help="one row per trace and pool")
    p.add_argument("--cells", type=Path, required=True, help="median and range over the seeds of every cell and policy")
    p.add_argument("--verdicts", type=Path, required=True)
    args = p.parse_args()
    with open(args.config, "rb") as f:
        block = tomllib.load(f)["geometry"]["block_tokens"]
    table = list(rows(per_trace(load_results(args.results)), args.traces))
    write_csv(args.table, table)
    write_csv(args.cells, list(cell_rows(table)))
    args.verdicts.write_text(json.dumps(verdicts(table, block), indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
