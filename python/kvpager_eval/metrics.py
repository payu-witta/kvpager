from .oracle import OK, OOM, PAGED, SKIP

COUNTERS = ("creates", "forks", "releases", "appends", "appended_tokens", "page_allocs", "region_allocs", "evictions", "cow_copies", "fork_copies", "realloc_moves", "realloc_inplace", "copied_tokens", "lookups", "lookup_blocks", "hit_blocks", "seals", "seal_dups", "ooms")


def ratio(a, b):
    return a / b if b else None


def summarize(rows, cfg):
    paged = cfg.policy in PAGED
    token, page = cfg.token_bytes, cfg.page_bytes
    capacity = cfg.pool_bytes // (page if paged else token)
    total = dict.fromkeys(("reserved", "used", "cached", "logical", "active", "live", "unused", "unusable", "largest", "free_dt"), 0)
    peak = dict.fromkeys(("cached_bytes", "resident_bytes", "live_seqs", "meta_bytes", "footprint", "used_bytes"), 0)
    at_peak = at_footprint = last = None
    start = None
    sequences = completed = prompts = oom_events = 0
    full = 0.0
    for ev, status, s in rows:
        if start is None:
            start = ev.t
        if last is not None:
            dt = ev.t - last[0]
            prev = last[1]
            total["reserved"] += prev["reserved_bytes"] * dt
            total["used"] += prev["used_bytes"] * dt
            total["cached"] += prev["cached_pages"] * page * dt
            total["logical"] += prev["logical_blocks"] * dt
            total["active"] += prev["active_pages"] * dt
            total["live"] += prev["live_seqs"] * dt
            total["unused"] += (prev["active_pages"] * cfg.block_tokens - prev["filled_tokens"]) * dt
            if not paged:
                free = prev["free_tokens"]
                total["unusable"] += (prev["unusable_free_tokens"] / free if free else 1) * dt
                if free:
                    total["largest"] += prev["largest_free_tokens"] / free * dt
                    total["free_dt"] += dt
        last = ev.t, s
        sequences += ev.op in ("C", "F")
        completed += ev.op == "R" and status == OK
        if ev.op == "P" and status != SKIP:
            prompts += len(ev.toks)
        if status == OOM:
            oom_events += 1
            full += (s["active_pages"] if paged else s["reserved_tokens"]) / capacity
        footprint = s["reserved_bytes"] if paged else s["top_tokens"] * token
        if at_peak is None or s["reserved_bytes"] > at_peak["reserved_bytes"]:
            at_peak = s
        if at_footprint is None or footprint > peak["footprint"]:
            at_footprint = s
        peak["footprint"] = max(peak["footprint"], footprint)
        peak["used_bytes"] = max(peak["used_bytes"], s["used_bytes"])
        peak["cached_bytes"] = max(peak["cached_bytes"], s["cached_pages"] * page)
        peak["resident_bytes"] = max(peak["resident_bytes"], s["reserved_bytes"] + s["cached_pages"] * page)
        peak["live_seqs"] = max(peak["live_seqs"], s["live_seqs"])
        peak["meta_bytes"] = max(peak["meta_bytes"], s["meta_bytes"])
    span = last[0] - start
    final = last[1]
    out = {k: final[k] for k in COUNTERS}
    out["peak_bytes"] = final["peak_reserved_bytes"]
    out["mean_bytes"] = ratio(total["reserved"], span)
    out["mean_cached_bytes"] = ratio(total["cached"], span)
    out.update({f"peak_{k}": v for k, v in peak.items()})
    out["sequences"] = sequences
    out["completed"] = completed
    out["admitted_share"] = ratio(completed, sequences)
    out["occupancy_at_oom"] = ratio(full, oom_events)
    out["prompt_tokens"] = prompts
    out["hit_share"] = ratio(final["hit_blocks"] * cfg.block_tokens, prompts)
    out["copied_bytes"] = final["copied_tokens"] * token
    out["dedup_at_peak"] = ratio(at_peak["logical_blocks"], at_peak["active_pages"])
    out["dedup_mean"] = ratio(total["logical"], total["active"])
    out["internal_frag_at_peak"] = ratio(at_peak["reserved_bytes"] - at_peak["used_bytes"], at_peak["reserved_bytes"])
    out["internal_frag_mean"] = ratio(total["reserved"] - total["used"], total["reserved"])
    held = at_footprint["reserved_bytes"] if paged else at_footprint["top_tokens"] * token
    m3 = ratio(held, at_footprint["used_bytes"])
    m4 = ratio(peak["footprint"], peak["used_bytes"])
    out["jw_measure3"] = None if m3 is None else m3 - 1
    out["jw_measure4"] = None if m4 is None else m4 - 1
    if paged:
        out["unused_tokens_per_seq"] = ratio(total["unused"], total["live"])
        return out
    free = at_peak["free_tokens"]
    out["unusable_index_at_peak"] = at_peak["unusable_free_tokens"] / free if free else 1
    out["unusable_index_mean"] = ratio(total["unusable"], span)
    out["largest_free_share_at_peak"] = ratio(at_peak["largest_free_tokens"], free)
    out["largest_free_share_mean"] = ratio(total["largest"], total["free_dt"])
    return out
