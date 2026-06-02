import hashlib
from typing import NamedTuple

HEADER = "kvtrace 2"


class Event(NamedTuple):
    t: int
    op: str
    seq: int
    parent: int = 0
    final: int = 0
    toks: tuple = ()


class Trace(NamedTuple):
    meta: list
    events: list


def parse(line):
    f = line.split(" ")
    t, op, seq = int(f[0]), f[1], int(f[2])
    if op == "C":
        _, _, _, final = f
        return Event(t, op, seq, final=int(final))
    if op == "F":
        _, _, _, parent, final = f
        return Event(t, op, seq, parent=int(parent), final=int(final))
    if op in ("P", "D"):
        toks = tuple(map(int, f[4:]))
        if int(f[3]) != len(toks) or not toks:
            raise ValueError("token count mismatch")
        return Event(t, op, seq, toks=toks)
    if op in ("K", "R"):
        _, _, _ = f
        return Event(t, op, seq)
    raise ValueError(f"unknown op {op}")


def read(path):
    meta, events, seen, unsealed = [], [], set(), set()
    with open(path, encoding="ascii", newline="\n") as f:
        if f.readline() != HEADER + "\n":
            raise ValueError(f"{path}: not a version 2 trace")
        for i, line in enumerate(f, 2):
            line = line.removesuffix("\n")
            if line.startswith("#"):
                continue
            try:
                if line.startswith("meta "):
                    if events:
                        raise ValueError("meta after first event")
                    _, key, val = line.split(" ", 2)
                    meta.append((key, val))
                    continue
                ev = parse(line)
                if events and ev.t < events[-1].t:
                    raise ValueError("time goes backwards")
                if ev.op in ("C", "F"):
                    if ev.seq in seen:
                        raise ValueError("sequence id reused")
                    seen.add(ev.seq)
                if (ev.op in ("P", "D", "R") and ev.seq in unsealed) or (ev.op == "F" and ev.parent in unsealed):
                    raise ValueError("prompt not sealed yet")
                if ev.op == "K":
                    unsealed.remove(ev.seq)
                if ev.op == "P":
                    unsealed.add(ev.seq)
            except (ValueError, IndexError, KeyError) as e:
                raise ValueError(f"{path}:{i}: {e}") from e
            events.append(ev)
    if unsealed:
        raise ValueError(f"{path}: {len(unsealed)} prompts never sealed")
    return Trace(meta, events)


def format_event(ev):
    head = f"{ev.t} {ev.op} {ev.seq}"
    if ev.op == "C":
        return f"{head} {ev.final}"
    if ev.op == "F":
        return f"{head} {ev.parent} {ev.final}"
    if ev.op in ("K", "R"):
        return head
    return f"{head} {len(ev.toks)} {' '.join(map(str, ev.toks))}"


def write(path, meta, events):
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(HEADER + "\n")
        for key, val in meta:
            f.write(f"meta {key} {val}\n")
        for ev in events:
            f.write(format_event(ev) + "\n")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
