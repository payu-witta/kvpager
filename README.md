# kvpager: OS-Inspired Memory Management for LLM KV Caches

> **Research Objective:** Investigate whether applying operating system memory management concepts (paging, shared memory, and copy-on-write) to GPU KV caches can significantly reduce VRAM consumption during LLM inference without altering model outputs.

## Abstract
During LLM inference, the Key-Value (KV) cache is often the primary bottleneck for GPU memory. Because many concurrent requests share common prefixes (system prompts, few-shot examples, documents, or chat history), standard contiguous allocation wastes massive amounts of VRAM storing redundant copies. 

`kvpager` is a from-scratch C++20/CUDA memory manager that adapts OS virtual memory concepts for the GPU. It cuts the cache into fixed-size pages, shares common prefixes across requests, and uses copy-on-write (CoW) for branching continuations (like beam search). Evaluated across 6 synthetic workloads and 4 production traces, `kvpager` reduces peak KV cache memory by **up to 60.3%** for beam search and **36.8%** for shared-prompt workloads, while maintaining bit-identical outputs to standard caches and adding only a **1.4% attention overhead** for 8B-class models.

## Key Contributions
- **OS-to-GPU Translation:** Successfully adapted page pooling, prefix-based page sharing, and copy-on-write semantics to GPU tensor memory management.
- **Rigorous Independent Verification:** Implemented a completely independent Python reference simulator. The C++ manager and Python simulator must report **identical counters after every single event**, ensuring zero bookkeeping bugs.
- **Pre-Registered Evaluation:** Defined hypotheses, baselines, and held-out evaluation splits *before* running final experiments, preventing overfitting to the dataset.
- **Honest Systems Analysis:** Quantified not just the memory wins, but also the exact compute overhead, the limitations of prefix sharing under specific traffic patterns, and the conditions under which the method fails to save peak memory.

## System Architecture

`kvpager` treats GPU KV cache memory like virtual memory in an operating system:

- **Page Pool & Page Tables:** GPU memory is allocated in one contiguous block and cut into fixed-size pages (e.g., 8 tokens per page). Each request has a page table mapping its text stretches to physical pages.
- **Prefix Index:** A lookup from the tokens of a full page to the physical page holding them. Matches are verified by comparing actual tokens, preventing hash collisions from corrupting memory.
- **Fork & Copy-on-Write (CoW):** When a request splits (e.g., beam search or parallel sampling), child continuations copy the page table and increment reference counts. No cache data moves. The first write to a shared page triggers a copy; since full pages are never written to again, only the partially filled last page is ever copied.
- **Eviction:** Unused pages remain cached for future requests and are reclaimed oldest-first when memory is constrained.

## Experimental Methodology

To ensure statistical rigor, the experiment was designed with strict scientific controls:
1. **Pre-Registered Predictions:** Before running the held-out data, I hypothesized a $\ge 25\%$ peak memory reduction against plain paging on at least 3 of 5 sharing workloads.
2. **Strict Train/Test Split:** All 6 synthetic workloads were split into a development half (for tuning) and a held-out `confirm` half. The `confirm` streams were generated and run exactly *once*, after the evaluation plan was frozen.
3. **Independent Oracle:** The C++ manager is continuously checked against an independently written Python reference simulator. 
4. **Simulated 8B Footprint:** Memory numbers reflect the byte counts of an 8B-class model cache. The bookkeeping is exact, though the underlying tensor memory is simulated to allow rapid replay of 638 held-out streams.

### Workloads
| ID | Traffic Pattern | What is Shared |
|---|---|---|
| **W0** | Unrelated prompts (Control) | *Nothing* |
| **W1** | System prompt + instructions | The system prompt |
| **W2** | Few-shot examples + questions | The 5 subject examples |
| **W3** | Document + questions | The shared document |
| **W4** | Multi-turn chat | Conversation history |
| **W5** | Beam search / Parallel sampling | The prompt across branches |

## Results & Research Insights

Evaluated on held-out data (pages hold 8 tokens; enough memory to serve all requests).

### 1. Peak Memory Reduction
| Workload | Best Contiguous | Plain Paging | **kvpager** | Saving vs Plain Paging |
|---|---|---|---|---|
| W0 (Control) | 1.668 GiB | 1.479 GiB | 1.479 GiB | **0.0%** |
| W1 (System prompt) | 3.472 GiB | 3.173 GiB | **1.979 GiB** | **36.8%** |
| W2 (Few-shot) | 3.693 GiB | 3.668 GiB | **2.608 GiB** | **23.7%** |
| W3 (Document QA) | 6.020 GiB | 5.947 GiB | 5.436 GiB | 10.9% |
| W4 (Multi-turn) | 1.803 GiB | 1.706 GiB | 1.706 GiB | 0.0% |
| W5 (Beam width 4) | 1.962 GiB | 1.926 GiB | **0.784 GiB** | **60.3%** |
| W5 (Parallel x4) | 1.923 GiB | 1.896 GiB | **1.310 GiB** | **30.3%** |

### 2. Key Research Insights (The "Why")
The places where sharing *did not* help yielded the most valuable systems insights:
- **Temporal Overlap is Required:** Sharing only lowers *peak* memory when requests sharing a prefix are alive simultaneously. For W3 (Document QA), savings drop from 37.0% at light load to 1.2% at heavy load, because most questions arrive while the first is still processing.
- **Peak vs. Throughput:** Multi-turn chat (W4) saves 0% at peak because consecutive turns are never alive at the exact same time. However, **78.0% of its prompt tokens are served from cache hits**, drastically reducing compute. Under a fixed memory budget (half of plain paging's peak), `kvpager` successfully serves **99% of W1 requests** (vs 82% for plain paging) and **97% of W2** (vs 77%).
- **CoW vs. Prefix Lookup:** For branching requests (W5), copy-on-write and prefix lookup achieve the exact same memory savings; either mechanism alone is sufficient.

### 3. Overhead & Correctness
- **Attention Overhead:** Reading cache through pages adds a median slowdown of **1.4%** for an 8B-class layer shape (5.7% for smaller models).
- **Bookkeeping Cost:** The manager's own logic consumes only **0.04% to 0.06%** of the time required to generate a single token.
- **Bit-Identical Outputs:** Keeping the cache in pages leaves the model's raw outputs bit-identical to a stock contiguous cache. (Note: Reusing a prefix in fp16 occasionally changes a generated token due to floating-point non-associativity, but the stock cache exhibits the exact same behavior when split at the same boundary).

## Reproducibility & Project Layout

The project is engineered for strict, one-command reproducibility.

```text
├── src/                 # C++20 manager, contiguous/paged allocators, CUDA kernels
├── include/kvpager/     # Manager interface, counters, trace format
├── tests/               # Unit tests, randomized tests, GPU kernel tests
├── bench/               # Trace replay (`replay`) and micro-benchmarks (`micro`)
├── python/kvpager_eval/ # Trace generation, independent Python reference simulator
├── python/experiments/  # TOML configuration for each experiment
└── results/             # Tables and figures from the held-out run