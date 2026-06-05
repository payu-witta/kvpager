import csv
import gzip
import json
import random
from functools import cached_property
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from .fetch import locate, manifest
from .schedule import Request, split_of

FIRST_UNIQUE = 8


def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def table(path):
    csv.field_size_limit(1 << 27)
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def chat(turns):
    return "".join(f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text in turns) + "<|im_start|>assistant\n"


def requests_of(rng, groups, mixed):
    pools = {key: rng.sample(rows, len(rows)) for key, rows in groups.items()}
    if not mixed:
        for key in rng.sample(list(pools), len(pools)):
            for row in pools[key]:
                yield key, row
        return
    while pools:
        key = rng.choice(list(pools))
        yield key, pools[key].pop()
        if not pools[key]:
            del pools[key]


def longest_path(node):
    replies = sorted(node.get("replies") or [], key=lambda r: (r.get("rank") is None, r.get("rank") or 0))
    return [node] + max((longest_path(r) for r in replies), key=len, default=[])


class Corpus:
    def __init__(self, root, split, max_tokens):
        self.root = Path(root)
        self.split = split
        self.max_tokens = max_tokens
        self.items = manifest()

    def file(self, name):
        return locate(self.root, name, self.items)

    def mine(self, dataset, rows, key):
        return [r for r in rows if split_of(dataset, key(r)) == self.split]

    @cached_property
    def tokenizer(self):
        return Tokenizer.from_file(str(self.file("tokenizer")))

    def encode(self, text):
        return tuple(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def request(self, groups, turns, reply):
        eot = self.tokenizer.token_to_id("<|im_end|>")
        return Request(groups, self.encode(chat(turns)), (self.encode(reply) + (eot,),))

    def fits(self, req):
        return len(req.prompt) + max(map(len, req.samples)) <= self.max_tokens

    @cached_property
    def dolly(self):
        return self.mine("dolly", jsonl(self.file("dolly")), lambda r: r["instruction"] + "\n" + r["context"])

    def dolly_turn(self, row):
        context = "\n\n" + row["context"] if row["context"] else ""
        return "user", row["instruction"] + context

    @cached_property
    def system_prompts(self):
        rows = [r for r in table(self.file("prompts")) if r["type"] == "TEXT"]
        return self.mine("prompts", rows, lambda r: r["prompt"])

    @cached_property
    def mmlu(self):
        out = {}
        for name in ("mmlu-dev", "mmlu-test"):
            for row in pq.read_table(self.file(name)).to_pylist():
                out.setdefault(row["subject"], {"mmlu-dev": [], "mmlu-test": []})[name].append(row)
        return {s: v for s, v in sorted(out.items()) if split_of("mmlu-subject", s) == self.split}

    @cached_property
    def narrativeqa(self):
        summaries = {r["document_id"]: r["summary"] for r in table(self.file("narrativeqa-summaries"))}
        out = {}
        for row in table(self.file("narrativeqa-qaps")):
            out.setdefault(row["document_id"], []).append(row)
        keep = self.mine("narrativeqa", sorted(out), lambda d: d)
        return {d: (summaries[d], out[d]) for d in keep}

    @cached_property
    def conversations(self):
        out = []
        for tree in self.mine("oasst1", jsonl(self.file("oasst1")), lambda t: t["message_tree_id"]):
            path = longest_path(tree["prompt"])
            path = path[:len(path) // 2 * 2]
            if len(path) >= 4:
                out.append((tree["message_tree_id"], path))
        return out

    def build(self, workload, rng, n, variant, index):
        match workload:
            case "W0":
                return self.w0(rng, n, variant != "nofilter")
            case "W1":
                return self.w1(rng, n, index)
            case "W2":
                return self.w2(rng, n, variant == "mixed")
            case "W3":
                return self.w3(rng, n, variant == "mixed")
            case "W4":
                return self.w4(rng, n)
            case "W5":
                return self.w5(rng, n, variant)
        raise ValueError(f"unknown workload {workload}")

    def w0(self, rng, n, unique):
        rows = rng.sample(self.dolly, len(self.dolly))
        seen, units = set(), []
        for row in rows:
            req = self.request(("all",), [self.dolly_turn(row)], row["response"])
            head = req.prompt[:FIRST_UNIQUE]
            if not (unique and head in seen) and self.fits(req):
                seen.add(head)
                units.append([req])
            if len(units) == n:
                return units
        raise ValueError("not enough unique prompts")

    def w1(self, rng, n, index):
        order = random.Random(f"system-prompts|{self.split}").sample(self.system_prompts, len(self.system_prompts))
        system = "system", order[index]["prompt"]
        units = []
        for row in rng.sample(self.dolly, len(self.dolly)):
            req = self.request(("all",), [system, self.dolly_turn(row)], row["response"])
            if self.fits(req):
                units.append([req])
            if len(units) == n:
                return units
        raise ValueError("not enough requests")

    def few_shot(self, subject):
        shots = self.mmlu[subject]["mmlu-dev"]
        head = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
        return head + "".join(f"{question_block(r)} {'ABCD'[r['answer']]}\n\n" for r in shots)

    def w2(self, rng, n, mixed):
        groups = {subject: rows["mmlu-test"] for subject, rows in self.mmlu.items()}
        units = []
        for subject, row in islice(requests_of(rng, groups, mixed), n):
            text = self.few_shot(subject) + question_block(row)
            units.append([self.request(("all", subject), [("user", text)], "ABCD"[row["answer"]])])
        return units

    def w3(self, rng, n, mixed):
        groups = {doc: rows for doc, (_, rows) in self.narrativeqa.items()}
        units = []
        for doc, row in islice(requests_of(rng, groups, mixed), n):
            text = f"Read the story summary and answer the question.\n\nSummary: {self.narrativeqa[doc][0]}\n\nQuestion: {row['question']}"
            units.append([self.request(("all", doc), [("user", text)], row["answer1"])])
        return units

    def w4(self, rng, n):
        units = []
        for tree, path in rng.sample(self.conversations, len(self.conversations)):
            turns, unit = [], []
            for user, reply in zip(path[::2], path[1::2]):
                turns.append(("user", user["text"]))
                unit.append(self.request(("all", tree), turns, reply["text"]))
                turns.append(("assistant", reply["text"]))
            if all(map(self.fits, unit)):
                units.append(unit)
            if len(units) == n:
                return units
        raise ValueError("not enough conversations")

    @cached_property
    def w5_pool(self):
        code = self.mine("humaneval", jsonl(self.file("humaneval")), lambda r: r["task_id"])
        math = self.mine("gsm8k", jsonl(self.file("gsm8k")), lambda r: r["question"])
        math = random.Random(f"w5-pool|{self.split}").sample(math, len(code))
        return [(r["task_id"], r["prompt"]) for r in code] + [(r["question"], r["question"]) for r in math]

    def w5(self, rng, n, variant):
        rows = jsonl(self.file(f"w5-{self.split}"))
        if [r["id"] for r in rows] != [key for key, _ in self.w5_pool]:
            raise ValueError("the W5 outputs do not hold the whole pool of this split")
        items = rng.sample(rows, n)
        units = []
        for i, item in enumerate(items):
            groups = "all", f"req{i}"
            if variant == "beam":
                units.append([Request(groups, tuple(item["prompt"]), beams=item["beams"])])
            else:
                samples = tuple(map(tuple, item["samples"][:int(variant.removeprefix("n"))]))
                units.append([Request(groups, tuple(item["prompt"]), samples)])
        return units


def question_block(row):
    options = "".join(f"{letter}. {choice}\n" for letter, choice in zip("ABCD", row["choices"]))
    return f"{row['question']}\n{options}Answer:"
