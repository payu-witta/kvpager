from itertools import count

from .trace import Event
from .workloads import jsonl

UNIQUE_BASE = 1 << 31


def convert(path, block, window_s, ms_per_unit, timing):
    rows = jsonl(path)
    origin = min(r["timestamp"] for r in rows)
    lo, hi = (s * 1000 / ms_per_unit for s in window_s)
    rows = sorted((r for r in rows if lo <= r["timestamp"] - origin < hi), key=lambda r: r["timestamp"])
    ids, fresh = {}, count(UNIQUE_BASE)
    events = []
    for seq, row in enumerate(rows):
        blocks = [ids.setdefault(h, len(ids)) for h in row["hash_ids"]]
        n = row["input_length"]
        prompt = tuple(blocks[j // block] * block + j % block if j // block < len(blocks) else next(fresh) for j in range(n))
        t = round((row["timestamp"] - origin - lo) * ms_per_unit * 1000)
        out = row["output_length"]
        prefilled = t + n * timing.prefill_us
        events += [Event(t, "C", seq, final=n + out), Event(t, "P", seq, toks=prompt), Event(t if timing.in_flight else prefilled, "K", seq)]
        t = prefilled
        end = t
        for k in range(0, out, block):
            end = t + k * timing.step_us
            events.append(Event(end, "D", seq, toks=tuple(next(fresh) for _ in range(min(block, out - k)))))
        events.append(Event(end, "R", seq))
    events.sort(key=lambda ev: ev.t)
    return events
