import argparse
import json
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .generate import require_unlock
from .workloads import Corpus, chat, jsonl


@torch.inference_mode()
def beam_search(model, ids, width, max_new, eos):
    out = model(ids, use_cache=True)
    cache = out.past_key_values
    logits = out.logits[:, -1]
    beams = [(0, 0.0)]
    finished = 0
    steps = []
    for _ in range(max_new):
        logp = torch.tensor([score for _, score in beams], device=ids.device)[:, None] + logits.float().log_softmax(-1)
        top, flat = logp.flatten().topk((len(eos) + 1) * width)
        step, kept, rows = [], [], []
        for rank, (score, i) in enumerate(zip(top.tolist(), flat.tolist())):
            row, token = divmod(i, logp.shape[1])
            if token not in eos:
                kept.append((len(step), score))
                rows.append(row)
                step.append((beams[row][0], token, False))
            elif rank < width:
                finished += 1
                step.append((beams[row][0], token, True))
            if len(kept) == width:
                break
        steps.append(step)
        if finished >= width or len(steps) == max_new:
            break
        cache.reorder_cache(torch.tensor(rows, device=ids.device))
        next_ids = torch.tensor([[step[at][1]] for at, _ in kept], device=ids.device)
        out = model(next_ids, past_key_values=cache, use_cache=True)
        logits = out.logits[:, -1]
        beams = kept
    return steps


def main():
    p = argparse.ArgumentParser(description="Generate the parallel samples and beam searches used by W5.")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "confirm"), default="dev")
    p.add_argument("--commit", required=True)
    p.add_argument("--unlock", type=Path)
    p.add_argument("--outputs-unlock", type=Path, help="CONFIRM_W5_OUTPUTS_UNLOCKED.md, which unlocks this step and nothing else")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--max-new", type=int, default=256)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    partial = args.outputs_unlock
    if partial is None or partial.name != "CONFIRM_W5_OUTPUTS_UNLOCKED.md" or not partial.is_file():
        require_unlock(args.split, args.unlock, args.commit)
    torch.set_num_threads(args.threads)
    corpus = Corpus(args.cache, args.split, 0)
    folder = corpus.file("model-weights").parent
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).to(args.device).eval()
    stop = GenerationConfig.from_pretrained(folder).eos_token_id
    eos = set(stop if isinstance(stop, list) else [stop])
    out = corpus.file(f"w5-{args.split}")
    out.parent.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(args.device) if args.device != "cpu" else None
    run = {"commit": args.commit, "samples": args.samples, "width": args.width, "max_new": args.max_new, "seed": args.seed, "device": args.device, "gpu": gpu, "dtype": "float32", "threads": args.threads}
    run |= {"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__, "sampling": GenerationConfig.from_pretrained(folder).to_diff_dict()}
    record_file = out.with_suffix(".run.json")
    if record_file.exists() and json.loads(record_file.read_text(encoding="utf-8")) != run:
        raise SystemExit(f"{out} was started with other settings, see {record_file}")
    record_file.write_text(json.dumps(run, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    done = {r["id"] for r in jsonl(out)} if out.exists() else set()
    todo = [x for x in corpus.w5_pool if x[0] not in done]
    start = time.monotonic()
    for n, (key, text) in enumerate(todo, 1):
        ids = torch.tensor([tokenizer.encode(chat([("user", text)]), add_special_tokens=False)], device=args.device)
        torch.manual_seed(args.seed)
        sampled = model.generate(ids, do_sample=True, num_return_sequences=args.samples, max_new_tokens=args.max_new, pad_token_id=tokenizer.pad_token_id)
        samples = []
        for row in sampled[:, ids.shape[1]:].tolist():
            end = next((i for i, t in enumerate(row) if t in eos), len(row) - 1)
            samples.append(row[:end + 1])
        beams = beam_search(model, ids, args.width, args.max_new, eos)
        record = {"id": key, "prompt": ids[0].tolist(), "samples": samples, "beams": beams}
        with open(out, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record) + "\n")
        left = len(todo) - n
        print(f"{len(corpus.w5_pool) - left}/{len(corpus.w5_pool)} items, {(time.monotonic() - start) / n:.1f} s per item", flush=True)


if __name__ == "__main__":
    main()
