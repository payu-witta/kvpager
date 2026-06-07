import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
COLORS = {"kvpager": "#257de0", "contig_best": "#f47230", "paged_prefix": "#00b894", "paged_cow": "#f2a600"}
NAMES = {"kvpager": "kvpager (prefix index + copy-on-write)", "contig_best": "lowest contiguous peak (mostly by unlimited copying)", "paged_prefix": "prefix index only", "paged_cow": "copy-on-write only"}


def load(path, block):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["role"] == "primary" and r["pool"] == "ample" and int(r["block_tokens"]) == block]
    out = {}
    for r in rows:
        key = r["workload"] if r["workload"] != "W5" else f"W5 {r['variant']}"
        out.setdefault(key, []).append(r)
    return dict(sorted(out.items()))


def ratio(r, policy):
    return float(r[f"{policy}.peak_bytes"]) / float(r["paged.peak_bytes"])


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bars(ax, groups, policies, value, labeled):
    w = 0.8 / len(policies)
    for i, p in enumerate(policies):
        for j, rows in enumerate(groups.values()):
            vals = [value(r, p) for r in rows]
            x = j - 0.4 + w * (i + 0.5)
            ax.bar(x, median(vals), w * 0.86, color=COLORS[p], label=NAMES[p] if j == 0 else None)
            ax.plot([x, x], [min(vals), max(vals)], color=INK, linewidth=1)
            if p == labeled:
                ax.text(x, max(vals), f" {median(vals):.2f}", ha="center", va="bottom", fontsize=8, color=INK, rotation=90)
    ax.set_xticks(range(len(groups)), list(groups))
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left", bbox_to_anchor=(0, 1.14), ncols=len(policies))


def peak(groups, block, out):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars(ax, groups, ["contig_best", "kvpager"], ratio, "kvpager")
    ax.axhline(1, color=INK, linewidth=1)
    ax.text(len(groups) - 0.45, 1, "plain paging (B2)", ha="right", va="bottom", fontsize=9, color=INK)
    ax.set_ylabel("peak KV bytes relative to plain paging", fontsize=9, color=MUTED)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    style(ax)
    ax.set_title(f"Peak KV memory in allocator-level replay, ample pool, {block}-token pages (bar: median over traces, line: min to max)", fontsize=10, color=INK, loc="left", pad=28)
    fig.tight_layout()
    fig.savefig(out / "peak_vs_paged.png", dpi=160)
    plt.close(fig)


def ablation(groups, block, out):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars(ax, groups, ["paged_prefix", "paged_cow", "kvpager"], lambda r, p: 1 - ratio(r, p), "kvpager")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.set_ylabel("saving of peak KV bytes against plain paging", fontsize=9, color=MUTED)
    style(ax)
    ax.set_title(f"Which mechanism saves what in allocator-level replay, ample pool, {block}-token pages (bar: median, line: min to max)", fontsize=10, color=INK, loc="left", pad=28)
    fig.tight_layout()
    fig.savefig(out / "saving_by_mechanism.png", dpi=160)
    plt.close(fig)


def prediction(groups, block, out):
    names = [k for k in groups if k != "W0"]
    fig, axes = plt.subplots(1, len(names), figsize=(1.6 * len(names), 2.4), sharex=True, sharey=True)
    for ax, name in zip(axes, names):
        xs = [float(r["predicted_saving"]) for r in groups[name]]
        ys = [1 - ratio(r, "kvpager") for r in groups[name]]
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1)
        ax.scatter(xs, ys, s=22, color=COLORS["kvpager"], edgecolors="white", linewidths=0.8, zorder=3)
        ax.set_title(name, fontsize=9, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        style(ax)
    axes[0].set_ylabel("measured saving", fontsize=9, color=MUTED)
    fig.supxlabel(f"saving predicted from the declared shared prefix (allocator-level replay, {block}-token pages, one dot per trace)", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(out / "measured_vs_predicted.png", dpi=160)
    plt.close(fig)


p = argparse.ArgumentParser()
p.add_argument("--table", type=Path, required=True, help="per-trace table written by kvpager_eval.report")
p.add_argument("--out", type=Path, required=True)
p.add_argument("--block", type=int, default=8)
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
groups = load(args.table, args.block)
peak(groups, args.block, args.out)
ablation(groups, args.block, args.out)
prediction(groups, args.block, args.out)
