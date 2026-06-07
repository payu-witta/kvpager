# kvpager

A memory manager for the key-value (KV) cache of a language model on the GPU, and an experiment that measures how much memory it saves by storing shared prompt text only once.

When a model serves a request, it keeps a cache entry for every token it has read so that it never has to process those tokens again. On a busy server this cache is what fills the GPU. Many requests begin with the same tokens (a system prompt, a document, a set of examples), and normally each one stores its own copy of that part.

kvpager borrows three ideas from operating systems to avoid the copies. It cuts the cache into fixed-size pages, lets several requests point at the same page, and copies a shared page only when one of them needs to write to it (copy-on-write). It is written from scratch in C++20 and CUDA.

The mechanisms are not new: vLLM pages the KV cache and caches prompt prefixes, SGLang shares prefixes through a radix tree, and VMware ESX shared identical memory pages long before that. What I wanted was my own implementation that I understand end to end, and a side-by-side measurement I could not find in one place.

## The question

Does storing shared prefixes once, with copy-on-write, reduce the memory the KV cache needs? By how much, for which kinds of traffic, and at what cost?

To answer it I ran the same recorded streams of requests (called traces in the code) through three ways of managing the cache:

contiguous
- every request gets one unbroken region, either reserved at full length up front or grown as the request gets longer

plain paging
- the cache is cut into pages and nothing is shared

kvpager
- pages, plus sharing of common prefixes, plus copy-on-write when a request splits into several continuations

The main number is peak memory: the most cache memory in use at any moment while a stream is served.

## The experiment

I built six kinds of traffic from public datasets and tokenized them with a real tokenizer (Qwen2.5-0.5B-Instruct), so how much gets shared is a property of the data and not a knob I picked.

| Id | Requests | What they share |
|---|---|---|
| W0 | Dolly-15k instructions, filtered so no two start alike | nothing (the control) |
| W1 | a prompts.chat system prompt in front of Dolly instructions | the system prompt |
| W2 | MMLU questions with five worked examples in front | the five examples of a subject |
| W3 | NarrativeQA summaries with questions | the document |
| W4 | OpenAssistant conversations, where each turn resends the history | the history, one turn at a time |
| W5 | HumanEval and GSM8K prompts answered several times in parallel or by beam search, using real model output | the prompt, across samples or beams |

Four traces from two public production sources (Mooncake FAST'25 and Alibaba's Qwen-Bailian) are replayed as well. They carry only hashes of the token blocks, not the text.

Every dataset was split into a development half and a held-out half that do not overlap. All tuning happened on the development half. The held-out streams (called `confirm` in the file names) were generated and run once, after the evaluation plan was fixed.

Before that run I wrote down what I expected: a cut of at least 25% in peak memory against plain paging on at least three of the five workloads that share something, a saving on every stream that matches what a formula predicts from the stream itself, and nothing on the control.

The memory numbers are byte counts for the cache of an 8B-class model. That model was never loaded: the bookkeeping is exact, the memory behind it is simulated. Timings and the checks with a real model (Qwen2.5-0.5B) ran on a laptop GPU and a Colab T4.

## Results

Peak cache memory on the held-out data. Pages hold 8 tokens, and there is enough memory that no request is turned away. The saving is against plain paging: the median over 30 streams, with the range in parentheses.

| Workload | best contiguous | plain paging | kvpager | saving against plain paging |
|---|---|---|---|---|
| W0 unrelated prompts (control) | 1.668 GiB | 1.479 GiB | 1.479 GiB | 0.0% (0.0 to 0.0) |
| W1 one shared system prompt | 3.472 | 3.173 | 1.979 | 36.8% (6.6 to 83.9) |
| W2 examples in front, one subject at a time | 3.693 | 3.668 | 2.608 | 23.7% (1.5 to 57.7) |
| W3 questions on a shared document | 6.020 | 5.947 | 5.436 | 10.9% (0.5 to 50.4) |
| W4 multi-turn chat | 1.803 | 1.706 | 1.706 | 0.0% (0.00 to 0.05) |
| W5 beam search, width 4 | 1.962 | 1.926 | 0.784 | 60.3% (54.8 to 67.1) |
| W5 parallel sampling, 4 samples | 1.923 | 1.896 | 1.310 | 30.3% (24.3 to 34.6) |

Percentages are rounded to the nearest 0.1 (W2 is 23.685%). "Best contiguous" is the lowest peak any contiguous setting reached on each stream, and it usually gets there by copying the cache many times over.

![peak memory](results/figures/peak_vs_paged.png)

So the answer is yes, but on fewer workloads than I had bet on. Two of the five cleared the 25% bar (W1, and W5 at 32.0% over all its variants). W2 missed by 1.3 points, and W3 and W4 were nowhere near. That prediction is a miss. So is the one about the formula, which held on 239 of 240 streams and not on all of them. The control came out at exactly zero.

The places where sharing did not help taught me the most:

- Sharing only lowers the peak when the requests that share a prefix are alive at the same time as a finished copy of it. A page cannot be shared before someone has computed it. For W3 the saving is 37.0% at light load and 1.2% at heavy load, which I read as most of the questions about a document arriving while the first one is still being processed.
- Multi-turn chat saves nothing at the peak, because two turns of one conversation are never alive together. Yet 78.0% of its prompt tokens are served from pages that already exist. The production traces point the same way: 25% to 52% of prompt tokens come from the cache, and the peak moves by 1.4% to 8.3%.
- Under a fixed memory budget the gain is larger than the peak suggests. Given half the memory plain paging needs at its peak, kvpager got 99% of W1's requests through against 82%, and 97% against 77% for W2.
- For requests that split into several continuations, copy-on-write and the prefix lookup turned out to do the same job. Either one alone gets the whole W5 saving.

The cost is small here:

- Reading the cache through pages makes the attention step slower than reading one unbroken region. On the laptop GPU the median slowdown is 5.7% for the small model's shape and 1.4% for an 8B-class layer shape (2.3% and 0.9% on a T4).
- The manager's own bookkeeping takes 0.04% to 0.06% of the time it takes to generate one token.
- With the real model, keeping the cache in pages leaves the model's raw outputs bit-identical to the stock cache computed the same way.
- Reusing a prefix in half precision does change a generated token now and then (in 2 of 64 requests). The stock cache does the same when its own processing of the prompt is split at the same point (5 of 64).

The tables behind these numbers are in `results/`.

## How it works

One block of GPU memory is allocated up front and cut into fixed-size pages. A page holds the cache entries for a fixed number of tokens across all layers of the model.

page pool
- a free list, plus a count of how many page tables point at each page

page table
- one per request or continuation, mapping each stretch of its text to the page that holds it

fork
- when a request splits into several continuations (beam search, or sampling several answers), the child copies the page table and the counts go up. No cache data moves.

copy-on-write
- the first write into a page that someone else also uses copies that page first. Full pages are never written again, so only the partly filled last page ever gets copied.

prefix index
- a lookup from the tokens of a full page to the page that already holds them. A match is accepted only after comparing the actual tokens, so a hash collision cannot make two different texts share memory.

eviction
- pages that no request uses stay cached for later requests, and are reclaimed oldest first when memory runs short

A page becomes shareable only once its cache entries exist, which is when the model has finished processing that part of the prompt and not when the tokens arrive. My first version shared pages the moment a request arrived, and that made the peaks look much better than they are.

The C++ manager is checked against a Python reference simulator that was written independently from the same written rules. The two must report identical counters after every event.

## Layout

include/kvpager/
- the manager interface, the counters it reports, and the trace format

src/
- the manager, the contiguous and paged allocators, and the CUDA memory and attention kernels

tests/
- unit tests, randomized tests against a simple model, and GPU kernel tests

bench/
- `replay` plays a trace through an allocator, `micro` times single operations and kernels

python/kvpager_eval/
- trace generation from the datasets, the reference simulator, the experiment runner, the report, the figures and the real-model check

python/experiments/
- one TOML file per experiment

env/
- pinned toolchain and Python lock files

scripts/
- setup, build and test, and the experiment runners

results/
- tables and figures from the held-out run

## Run

Linux or WSL2 on x86-64. Nothing is installed system-wide: a pinned toolchain (GCC 13.4, CUDA 13.3.0, CMake, Ninja) and pinned Python environments go under `~/kv`, and downloads go into the cache directory you pass.

| step | command |
|---|---|
| memory results | `bash scripts/reproduce.sh <cache dir> <out dir>` |
| GPU and real-model checks, after the step above | `bash scripts/reproduce.sh <cache dir> <out dir> gpu` |
| tests | `bash scripts/build_and_test.sh ~/kv/build/test` (add `-DKVPAGER_CUDA=ON` for the GPU ones) |

The first command downloads the pinned inputs (about 1.2 GB), regenerates all 638 held-out streams, replays them and writes the tables. On my laptop (i7-14650HX, 12 jobs in parallel) that took a little over two hours. At the end it compares the stream hashes with `results/traces-confirm.sha256`.

The memory numbers should come out identical, with one exception. The W5 streams are built from text the model sampled on a Colab T4, and that text is not in this repository. The command samples it again, which needs an NVIDIA GPU (about 50 minutes on a T4), and on different hardware the W5 rows can differ a little. Everything else in that command runs on the CPU.

I tested `reproduce.sh` on the full regeneration (all 638 hashes matched) and on a replay of a few streams. The full run itself went through the script underneath it, `scripts/experiment.sh`.

`scripts/colab_repro.py` does the GPU part on a Colab T4 in about 20 minutes.

## Limitations

- The memory results come from a replay with a fixed timing model. There is no scheduler, and finding a prefix in the cache does not make a request finish sooner. The W2 and W3 numbers are sensitive to that.
- The workloads are built from datasets, not production logs. For W2 and W3 the order in which requests arrive is an assumption, and it matters a lot.
- The attention kernel is a simple reference version. Against an optimized one, the cost of reading through pages would likely look different.
- One laptop GPU under WSL2, plus a Colab T4. Timings are never compared across the two.
- The 8B-class numbers are simulated.

## How this was built

I built this with AI coding agents (Claude Code) doing most of the typing, and I would rather say so than not. I set the question, the baselines, the predictions and the rules up front. The manager and the reference simulator were written by separate agent sessions that never saw each other's code, and another session that had written neither rebuilt everything from a clean checkout and reran the jobs behind the main results, with identical numbers, before any number went into this README.

## License and data

MIT for the code. No dataset rows are redistributed here, `results/` holds aggregates only. Sources: Dolly-15k (CC BY-SA 3.0), prompts.chat (CC0), MMLU (MIT), NarrativeQA (Apache-2.0, summaries CC BY-SA 3.0), OpenAssistant oasst1 (Apache-2.0), HumanEval (MIT), GSM8K (MIT), Mooncake traces, Qwen-Bailian traces (Apache-2.0), Qwen2.5-0.5B-Instruct (Apache-2.0).
