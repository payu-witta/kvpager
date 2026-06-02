import hashlib
import random
from itertools import count
from typing import NamedTuple

from .trace import Event


class Timing(NamedTuple):
    prefill_us: int = 200
    step_us: int = 20000
    in_flight: bool = False


class Request(NamedTuple):
    groups: tuple
    prompt: tuple
    samples: tuple = ()
    beams: tuple = ()


def split_of(dataset, key):
    digest = hashlib.sha256(f"kvpager-split-v1|{dataset}|{key}".encode()).digest()
    return "confirm" if digest[0] % 2 else "dev"


def play(req, t, seqs, timing):
    root = next(seqs)
    end = t + len(req.prompt) * timing.prefill_us
    events = [Event(t, "C", root), Event(t, "P", root, toks=req.prompt), Event(t if timing.in_flight else end, "K", root)]
    t = end
    if req.beams:
        return with_finals(events + play_beams(req, root, t, seqs, timing.step_us))
    ids = [root]
    for _ in req.samples[1:]:
        ids.append(next(seqs))
        events.append(Event(t, "F", ids[-1], parent=root))
    for k in range(max(map(len, req.samples))):
        at = t + k * timing.step_us
        for sid, out in zip(ids, req.samples):
            if k < len(out):
                events.append(Event(at, "D", sid, toks=(out[k],)))
            if k == len(out) - 1:
                events.append(Event(at, "R", sid))
    return with_finals(events)


def with_finals(events):
    length = {}
    for ev in events:
        if ev.op == "C":
            length[ev.seq] = 0
        elif ev.op == "F":
            length[ev.seq] = length[ev.parent]
        else:
            length[ev.seq] += len(ev.toks)
    return [ev._replace(final=length[ev.seq]) if ev.op in ("C", "F") else ev for ev in events]


def play_beams(req, root, t, seqs, step_us):
    live = [root]
    events = []
    for k, beams in enumerate(req.beams):
        at = t + k * step_us
        parents = {parent for parent, _, _ in beams}
        events += [Event(at, "R", sid) for i, sid in enumerate(live) if sid is not None and i not in parents]
        used = set()
        ids = []
        for parent, _, _ in beams:
            if parent in used:
                ids.append(next(seqs))
                events.append(Event(at, "F", ids[-1], parent=live[parent]))
            else:
                ids.append(live[parent])
                used.add(parent)
        events += [Event(at, "D", sid, toks=(tok,)) for sid, (_, tok, _) in zip(ids, beams)]
        events += [Event(at, "R", sid) for sid, (_, _, done) in zip(ids, beams) if done]
        live = [None if done else sid for sid, (_, _, done) in zip(ids, beams)]
    end = t + (len(req.beams) - 1) * step_us
    return events + [Event(end, "R", sid) for sid in live if sid is not None]


def busy_us(events):
    born = {}
    total = 0
    for ev in events:
        if ev.op in ("C", "F"):
            born[ev.seq] = ev.t
        elif ev.op == "R":
            total += ev.t - born[ev.seq]
    return total


def poisson(n, mean_gap_us, rng):
    t = 0.0
    out = []
    for _ in range(n):
        t += rng.expovariate(1.0) * mean_gap_us
        out.append(round(t))
    return out


def assemble(units, load, seed, timing=Timing(), think_us=20_000_000, arrivals=None):
    rng = random.Random(seed)
    seqs = count()
    played, groups, busy = [], {}, 0
    for unit in units:
        at = 0
        events = []
        for i, req in enumerate(unit):
            if i:
                at += round(rng.expovariate(1.0) * think_us)
            turn = play(req, at, seqs, timing)
            groups.update({ev.seq: req.groups for ev in turn if ev.op in ("C", "F")})
            busy += busy_us(turn)
            at = turn[-1].t
            events += turn
        played.append(events)
    if arrivals is None:
        arrivals = poisson(len(units), busy / len(units) / load, rng)
    merged = sorted((ev._replace(t=ev.t + start) for start, events in zip(arrivals, played) for ev in events), key=lambda ev: ev.t)
    ids = {}
    out = []
    for ev in merged:
        if ev.op in ("C", "F"):
            ids[ev.seq] = len(ids)
        out.append(ev._replace(seq=ids[ev.seq], parent=ids[ev.parent] if ev.op == "F" else 0))
    meta = [("path", f"{ids[old]} {' '.join(path)}") for old, path in groups.items()]
    meta.sort(key=lambda kv: int(kv[1].split()[0]))
    return meta, out
