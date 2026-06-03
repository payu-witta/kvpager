import argparse
import json
import random
import tomllib
from functools import partial
from pathlib import Path

from .hashtraces import convert
from .schedule import Timing, assemble
from .sweep import sweep
from .trace import sha256, write
from .workloads import Corpus

USES = {
    "W0": ("dolly",),
    "W1": ("dolly", "prompts"),
    "W2": ("mmlu-dev", "mmlu-test"),
    "W3": ("narrativeqa-qaps", "narrativeqa-summaries"),
    "W4": ("oasst1",),
    "W5": ("w5-{split}",)
}


def require_unlock(split, unlock, commit):
    if split == "confirm" and (unlock is None or unlock.name != "CONFIRM_UNLOCKED.md" or not unlock.is_file() or commit not in unlock.read_text(encoding="utf-8")):
        raise SystemExit("the confirm split is locked: pass --unlock with a CONFIRM_UNLOCKED.md that names this commit")


def cells(cfg, split, workload):
    spec = cfg["workloads"][workload]
    base = Timing(cfg["timing"]["prefill_us"], cfg["timing"]["step_us"])
    for variant in spec["variants"] + spec.get("secondary", []):
        for load in cfg["loads"]:
            primary = variant in spec["variants"]
            yield "primary" if primary else "secondary", variant, load, base
            if primary:
                yield "in_flight", variant, load, base._replace(in_flight=True)
    extra = cfg["sensitivity"]
    if split == "dev" and workload in extra["workloads"]:
        for load in cfg["loads"]:
            for us in extra["prefill_us"]:
                yield "prefill_rate", extra["variant"], load, base._replace(prefill_us=us)


def build(corpus, cfg, workload, variant, load, seed, timing):
    split = corpus.split
    rng = random.Random(f"{workload}|{split}|{seed}")
    index = cfg["seeds"][split].index(seed)
    units = corpus.build(workload, rng, cfg["workloads"][workload]["requests"], variant, index)
    return assemble(units, load, f"arrivals|{workload}|{split}|{seed}", timing, cfg["timing"]["think_us"])


def trace_name(cfg, workload, variant, load, seed, timing):
    name = f"{workload}-{variant}-{load}-s{seed}"
    if timing.in_flight:
        name += "-inflight"
    if timing.prefill_us != cfg["timing"]["prefill_us"]:
        name += f"-prefill{timing.prefill_us}"
    return name + ".trace"


def workload_traces(cfg, corpus, workload):
    inputs = [name.format(split=corpus.split) for name in ("tokenizer",) + USES[workload]]
    for role, variant, load, timing in cells(cfg, corpus.split, workload):
        for seed in cfg["seeds"][corpus.split]:
            meta = {"workload": workload, "variant": variant, "load": load, "seed": seed, "role": role}
            make = partial(build, corpus, cfg, workload, variant, load, seed, timing)
            yield trace_name(cfg, workload, variant, load, seed, timing), meta, timing, inputs, make


def hash_traces(cfg, corpus):
    base = Timing(cfg["timing"]["prefill_us"], cfg["timing"]["step_us"])
    for name, spec in cfg["hash"].items():
        for timing in (base, base._replace(in_flight=True)):
            meta = {"workload": "hash", "variant": name, "load": "trace", "seed": 0, "role": "hash", "block": spec["block"]}

            def make(name=name, spec=spec, timing=timing):
                return [], convert(corpus.file(name), spec["block"], spec[corpus.split], spec["ms_per_unit"], timing)

            yield trace_name(cfg, "hash", name, "trace", 0, timing), meta, timing, [name], make


def sweep_traces(cfg):
    base = Timing(cfg["timing"]["prefill_us"], cfg["timing"]["step_us"])
    for n in cfg["sweep"]["n"]:
        for fraction in cfg["sweep"]["fraction"]:
            for timing in (base, base._replace(in_flight=True)):
                meta = {"workload": "sweep", "variant": f"f{fraction}", "load": n, "seed": 0, "role": "sweep"}
                yield trace_name(cfg, "sweep", f"f{fraction}", n, 0, timing), meta, timing, [], partial(sweep, n, fraction, timing)


def main():
    p = argparse.ArgumentParser(description="Write workload traces in trace format 2.")
    p.add_argument("--cache", type=Path, required=True, help="directory with one folder per downloaded input")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "confirm"), default="dev")
    p.add_argument("--commit", required=True)
    p.add_argument("--unlock", type=Path)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("traces.toml"))
    p.add_argument("--workloads", nargs="+", required=True, help="any of W0 to W5, hash and sweep")
    args = p.parse_args()
    require_unlock(args.split, args.unlock, args.commit)
    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    corpus = Corpus(args.cache, args.split, cfg["max_tokens"])
    out = args.out / args.split
    out.mkdir(parents=True, exist_ok=True)
    digests = {}
    for workload in args.workloads:
        match workload:
            case "hash":
                todo = hash_traces(cfg, corpus)
            case "sweep":
                todo = sweep_traces(cfg)
            case _:
                todo = workload_traces(cfg, corpus, workload)
        for name, meta, timing, used, make in todo:
            path = out / name
            if path.exists():
                continue
            structure, events = make()
            for source in used:
                if source not in digests:
                    digests[source] = sha256(corpus.file(source))
            head = [*meta.items(), ("split", args.split), ("sealing", "at_prompt" if timing.in_flight else "prefill_end"), ("commit", args.commit)]
            head.append(("timing", json.dumps(timing._asdict() | {"think_us": cfg["timing"]["think_us"]}, sort_keys=True)))
            head += [("input", f"{source} {digests[source]}") for source in used]
            part = path.with_suffix(".part")
            write(part, head + structure, events)
            part.replace(path)
            print(f"{path.name}\t{len(events)}\t{sha256(path)}", flush=True)


if __name__ == "__main__":
    main()
