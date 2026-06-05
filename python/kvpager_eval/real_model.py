import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch
from kvpager_native import Pool
from transformers import AutoModelForCausalLM, DynamicCache
from transformers.cache_utils import Cache, CacheLayerMixin

from .analytic import common_prefix
from .trace import read


class PagedLayer(CacheLayerMixin):
    def __init__(self, pool, seq, layer, filled):
        super().__init__()
        self.pool = pool
        self.seq = seq
        self.layer = layer
        self.filled = filled

    def lazy_initialization(self, key_states, value_states):
        self.dtype, self.device = key_states.dtype, key_states.device
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        batch, heads, n, dim = key_states.shape
        if batch != 1:
            raise ValueError("one sequence per paged cache")
        k, v = key_states[0].contiguous(), value_states[0].contiguous()
        self.pool.write_kv(self.seq, self.layer, self.filled, n, k.data_ptr(), v.data_ptr())
        self.filled += n
        keys, values = gather(self.pool, self.seq, self.layer, self.filled, (heads, dim), self.dtype, self.device)
        return keys[None], values[None]

    def get_mask_sizes(self, query_length):
        return self.filled + query_length, 0

    def get_seq_length(self):
        return self.filled

    def get_max_cache_shape(self):
        return -1


def gather(pool, seq, layer, n, shape, dtype, device):
    keys = torch.empty((shape[0], n, shape[1]), dtype=dtype, device=device)
    values = torch.empty_like(keys)
    pool.read_kv(seq, layer, 0, n, keys.data_ptr(), values.data_ptr())
    return keys, values


def ok(status):
    if status != "ok":
        raise RuntimeError(f"manager returned {status}")


class Bench:
    def __init__(self, folder, device, block, dtype):
        self.dtype = getattr(torch, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(folder, dtype=self.dtype).to(device).eval()
        c = self.model.config
        self.device = device
        self.block = block
        self.layers = c.num_hidden_layers
        self.heads = c.num_key_value_heads
        self.dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.manager_ns = []

    def pool(self, prompts, extra, policy="kvpager"):
        pages = sum((len(p) + extra) // self.block + 1 for p in prompts)
        size = torch.finfo(self.dtype).bits // 8
        page_bytes = 2 * self.layers * self.heads * self.dim * size * self.block
        return Pool(layers=self.layers, kv_heads=self.heads, head_dim=self.dim, pool_bytes=pages * page_bytes, policy=policy, block_tokens=self.block, dtype_bytes=size, arena="cuda", device=torch.device(self.device).index or 0)

    def forward(self, tokens, cache):
        ids = torch.tensor([tokens], device=self.device)
        return self.model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()

    def timed(self, call, *args):
        start = time.perf_counter_ns()
        out = call(*args)
        self.manager_ns.append(time.perf_counter_ns() - start)
        return out

    def open(self, pool, prompt):
        status, seq = pool.create()
        ok(status)
        hit = pool.match_prefix(seq, prompt)
        ok(pool.append(seq, prompt[hit:], False))
        cache = Cache(layers=[PagedLayer(pool, seq, i, hit) for i in range(self.layers)])
        logits = self.forward(prompt[hit:], cache)
        ok(pool.seal(seq))
        return seq, hit, cache, logits

    def synced(self, call, *args):
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        out = call(*args)
        torch.cuda.synchronize(self.device)
        return out, time.perf_counter() - start


def shared_blocks(prompts, block):
    n = min(len(p) - 1 for p in prompts)
    for p in prompts[1:]:
        n = min(n, common_prefix(prompts[0], p))
    return n // block * block


def prefill(bench, prompt, cut=0, blocks=None):
    cache = DynamicCache(config=bench.model.config)
    if blocks is not None:
        for end in range(bench.block, cut + 1, bench.block):
            for layer, (k, v) in enumerate(blocks[tuple(prompt[:end])]):
                cache.update(k, v, layer)
    elif cut:
        bench.forward(prompt[:cut], cache)
    return cache, bench.forward(prompt[cut:], cache)


def remember(bench, tokens, cache, blocks, hit):
    for end in range(bench.block, cache.get_seq_length() + 1, bench.block):
        key = tuple(tokens[:end])
        if key not in blocks:
            blocks[key] = [(x.keys[:, :, end - bench.block:end].clone(), x.values[:, :, end - bench.block:end].clone()) for x in cache.layers]
        elif end > hit:
            break


@torch.inference_mode()
def compare(bench, prompts, steps, policy=None, same_reuse=False, cuts=None):
    pool = bench.pool(prompts, steps, policy) if policy else None
    rows, blocks, manager, decode = [], {}, [], []
    for i, p in enumerate(prompts):
        if pool:
            seq, hit, cache, b = bench.open(pool, p)
        else:
            hit = cuts[i]
            cache, b = prefill(bench, p, hit)
        ref, a = prefill(bench, p, hit, blocks) if same_reuse else prefill(bench, p)
        tokens, flips, worst, own, ref_s = list(p), [], 0.0, [], []
        for step in range(steps):
            d = (a - b).abs().max().item()
            worst = max(worst, d)
            tok = int(a.argmax())
            if tok != int(b.argmax()):
                top = a.topk(2).values
                flips.append({"step": step, "reference_margin": (top[0] - top[1]).item(), "largest_logit_difference": d})
            tokens.append(tok)
            a, seconds = bench.synced(bench.forward, [tok], ref)
            ref_s.append(seconds)
            if pool:
                bench.manager_ns.clear()
                ok(bench.timed(pool.append, seq, [tok], False))
                b = bench.forward([tok], cache)
                ok(bench.timed(pool.seal, seq))
                own.append(sum(bench.manager_ns))
            else:
                b = bench.forward([tok], cache)
        if same_reuse:
            remember(bench, tokens, ref, blocks, hit)
        diff = scale = 0.0
        for layer, x in enumerate(ref.layers):
            if pool:
                got = gather(pool, seq, layer, len(tokens), (bench.heads, bench.dim), bench.dtype, bench.device)
            else:
                got = cache.layers[layer].keys[0], cache.layers[layer].values[0]
            for g, r in zip(got, (x.keys[0], x.values[0])):
                diff = max(diff, (g.float() - r.float()).abs().max().item())
                scale = max(scale, r.float().abs().max().item())
        row = {"prompt_tokens": len(p), "hit_tokens": hit, "largest_logit_difference": worst, "flips": flips}
        row |= {"largest_kv_difference": diff, "relative_kv_difference": diff / scale, "reference_decode_seconds_per_token": median(ref_s)}
        if pool:
            row["manager_ns_per_token"] = median(own)
            manager += own
        decode += ref_s
        rows.append(row)
    out = {"requests": len(prompts), "steps": steps}
    for key in ("largest_logit_difference", "largest_kv_difference", "relative_kv_difference"):
        out[key] = max(r[key] for r in rows)
    out["requests_with_a_changed_token"] = sum(bool(r["flips"]) for r in rows)
    out["changed_steps"] = sum(len(r["flips"]) for r in rows)
    out["first_flip_margins"] = [r["flips"][0]["reference_margin"] for r in rows if r["flips"]]
    out |= {"hit_tokens": sum(r["hit_tokens"] for r in rows), "prompt_tokens": sum(map(len, prompts)), "stock_decode_seconds_per_token": median(decode)}
    if pool:
        out["paged_active_bytes"] = pool.stats()["reserved_bytes"]
        out["manager_ns_per_token"] = median(manager)
        out["manager_share_of_decode"] = median(m / 1e9 / d for m, d in zip(manager, decode))
    out["per_request"] = rows
    return out


@torch.inference_mode()
def independent_pages(bench, prompts):
    pool = bench.pool(prompts, 0, "paged")
    shared = shared_blocks(prompts, bench.block)
    if not shared:
        raise RuntimeError("the prompts share no full block")
    seqs = [bench.open(pool, p)[0] for p in prompts]
    worst = scale = 0.0
    first = None
    for layer in range(bench.layers):
        base, *rest = [gather(pool, s, layer, shared, (bench.heads, bench.dim), bench.dtype, bench.device) for s in seqs]
        diff = max((x.float() - y.float()).abs().max().item() for pair in rest for x, y in zip(pair, base))
        scale = max(scale, *(x.float().abs().max().item() for x in base))
        worst = max(worst, diff)
        if diff and first is None:
            first = layer
    out = {"shared_tokens": shared, "prompt_tokens": [len(p) for p in prompts], "largest_kv_difference": worst}
    return out | {"relative_kv_difference": worst / scale, "first_layer_with_a_difference": first}


@torch.inference_mode()
def held_memory(bench, prompts):
    torch.cuda.empty_cache()
    start = torch.cuda.memory_allocated(bench.device)
    caches = [prefill(bench, p)[0] for p in prompts]
    out = {"stock_allocated_bytes": torch.cuda.memory_allocated(bench.device) - start}
    del caches
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info(bench.device)[0]
    pool = bench.pool(prompts, 0)
    out["arena_device_bytes"] = free - torch.cuda.mem_get_info(bench.device)[0]
    for p in prompts:
        bench.open(pool, p)
    out["paged_reserved_bytes"] = pool.stats()["reserved_bytes"]
    return out


@torch.inference_mode()
def prefill_time(bench, prompts, repeats):
    out = {}
    for policy in ("paged", "kvpager"):
        runs = []
        for r in range(repeats + 1):
            pool = bench.pool(prompts, 0, policy)
            seconds = [bench.synced(bench.open, pool, p)[1] for p in prompts]
            if r:
                runs.append({"median_s": median(seconds[1:]), "max_s": max(seconds[1:]), "per_request_s": seconds})
        out[policy] = runs
    return out


def check(bench, prompts, steps, repeats, label):
    out = {}
    runs = [("storage_only", {"policy": "paged"}), ("exact_structure", {"policy": "kvpager", "same_reuse": True}), ("against_full_prefill", {"policy": "kvpager"}), ("stock_split", {})]
    for name, kw in runs:
        if name == "stock_split":
            kw = {"cuts": [r["hit_tokens"] for r in out["against_full_prefill"]["per_request"]]}
        start = time.perf_counter()
        out[name] = compare(bench, prompts, steps, **kw)
        print(f"{label} {name}: {len(prompts)} requests in {time.perf_counter() - start:.0f} s, largest logit difference {out[name]['largest_logit_difference']:.3g}, changed requests {out[name]['requests_with_a_changed_token']}", flush=True)
    out["independent_pages"] = independent_pages(bench, prompts[:4])
    out["held_memory"] = held_memory(bench, prompts)
    out["prefill"] = prefill_time(bench, prompts, repeats)
    out["c1_storage_exact"] = all(out[k]["largest_logit_difference"] <= 1e-5 and not out[k]["changed_steps"] for k in ("storage_only", "exact_structure"))
    if bench.dtype == torch.float32:
        full = out["against_full_prefill"]
        out["c2_float32"] = full["largest_logit_difference"] <= 1e-3 and not full["changed_steps"]
    return out


def main():
    p = argparse.ArgumentParser(description="Compare a real model on kvpager pages with the stock KV cache.")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--traces", type=Path, nargs="+", required=True, help="traces whose first prompts are used")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--block", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    bench = Bench(args.model, args.device, args.block, args.dtype)
    out = {"device": torch.cuda.get_device_name(args.device), "torch": torch.__version__, "dtype": args.dtype, "block": args.block}
    for path in args.traces:
        prompts = [list(ev.toks) for ev in read(path).events if ev.op == "P"][:args.requests]
        out[path.stem] = check(bench, prompts, args.steps, args.repeats, path.stem)
        args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
