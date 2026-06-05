from collections import Counter
from itertools import count, takewhile


def paths(meta):
    out = {}
    for key, val in meta:
        if key == "path":
            seq, *groups = val.split(" ")
            out[int(seq)] = groups
    return out


def common_prefix(a, b):
    return sum(1 for _ in takewhile(lambda p: p[0] == p[1], zip(a, b)))


def shared_lengths(trace):
    groups = paths(trace.meta)
    first, length = {}, {}
    for ev in trace.events:
        if ev.op != "P":
            continue
        for g in groups.get(ev.seq, ()):
            head = first.setdefault(g, ev.toks)
            length[g] = min(length.get(g, len(head)), common_prefix(head, ev.toks))
    return length


def shared_block(path, length, i, tokens):
    return next(((g, i) for g in path if (i + 1) * tokens <= length[g]), None)


def drop(held, label):
    held[label] -= 1
    if not held[label]:
        del held[label]


def every_prefix(trace, b):
    ids, chains = {}, {}
    for ev in trace.events:
        if ev.op != "P":
            continue
        node = 0
        chains[ev.seq] = chain = []
        for end in range(b, len(ev.toks) + 1, b):
            node = ids.setdefault((node, ev.toks[end - b:end]), len(ids) + 1)
            chain.append(node)
    held = Counter(x for chain in chains.values() for x in chain)
    groups = {seq: [x for x in chain if held[x] > 1] for seq, chain in chains.items()}
    return groups, {x: end * b for chain in chains.values() for end, x in enumerate(chain, 1)}


def predict(trace, b, tree=None):
    groups, length = tree or (paths(trace.meta), shared_lengths(trace))
    held = Counter()
    ready = set()
    seqs, prompts = {}, {}
    private = count()
    pages = 0
    peak_plain = peak_shared = 0
    for ev in trace.events:
        if ev.op == "C":
            seqs[ev.seq] = [0, []]
        elif ev.op == "F":
            n, labels = seqs[ev.parent]
            seqs[ev.seq] = [n, list(labels)]
            held.update(labels)
            pages += len(labels)
        elif ev.op == "R":
            _, labels = seqs.pop(ev.seq)
            pages -= len(labels)
            for x in labels:
                drop(held, x)
        elif ev.op == "K":
            n, labels = seqs[ev.seq]
            for i in range(prompts[ev.seq] // b):
                block = shared_block(groups.get(ev.seq, ()), length, i, b)
                if block is None or (labels[i] != block and block in ready):
                    break
                if labels[i] != block:
                    drop(held, labels[i])
                    labels[i] = block
                    held[block] += 1
                    ready.add(block)
        else:
            s = seqs[ev.seq]
            n, labels = s
            if ev.op == "D" and n % b and held[labels[-1]] > 1:
                drop(held, labels[-1])
                labels[-1] = next(private)
                held[labels[-1]] += 1
            s[0] = n + len(ev.toks)
            matching = ev.op == "P"
            if matching:
                prompts[ev.seq] = len(ev.toks)
            for i in range(len(labels), (s[0] + b - 1) // b):
                block = shared_block(groups.get(ev.seq, ()), length, i, b) if matching else None
                matching = block in ready and (i + 1) * b < len(ev.toks)
                labels.append(block if matching else next(private))
                held[labels[-1]] += 1
                pages += 1
        peak_plain = max(peak_plain, pages)
        peak_shared = max(peak_shared, len(held))
    return peak_plain, peak_shared
