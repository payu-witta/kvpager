import random
from dataclasses import asdict

import pytest

from kvpager_eval import trace
from kvpager_eval.analytic import every_prefix, predict
from kvpager_eval.generate import require_unlock
from kvpager_eval.oracle import OK, Config, replay
from kvpager_eval.report import per_trace
from kvpager_eval.run import in_scope, jobs
from kvpager_eval.schedule import Request, Timing, assemble, split_of
from kvpager_eval.sweep import PROMPT, sweep
from kvpager_eval.tune import forked_tokens

CFG = dict(layers=1, kv_heads=1, head_dim=1, dtype_bytes=1, pool_bytes=2 * 10**7)


def peak(events, policy, block):
    rows = list(replay(events, Config(policy=policy, block_tokens=block, max_seq_tokens=4096, **CFG)))
    assert all(status == OK for _, status, _ in rows)
    last = rows[-1][2]
    assert last["live_seqs"] == 0
    return last["peak_reserved_bytes"] // (2 * block)


def beam_steps(rng, width, length):
    live, steps = [0], []
    for k in range(length):
        step = []
        for _ in range(width):
            done = k > 2 and rng.random() < 0.05
            step.append((rng.choice(live), rng.randrange(50), done))
        live = [i for i, (_, _, done) in enumerate(step) if not done]
        steps.append(step)
        if not live:
            break
    return steps


def mixed_units(seed):
    rng = random.Random(seed)
    head = tuple(range(1000, 1040))
    units = []
    for r in range(12):
        prompt = head + tuple(rng.randrange(10**6) for _ in range(rng.randrange(5, 70)))
        if r % 3:
            samples = tuple(tuple(rng.randrange(10**6) for _ in range(rng.randrange(1, 30))) for _ in range(rng.randrange(1, 5)))
            units.append([Request(("all", f"u{r}"), prompt, samples)])
        else:
            units.append([Request(("all", f"u{r}"), prompt, beams=beam_steps(rng, 4, 30))])
    return units


def test_round_trip(tmp_path):
    meta, events = assemble(mixed_units(0), 3, 0)
    trace.write(tmp_path / "t.trace", meta, events)
    got = trace.read(tmp_path / "t.trace")
    assert got.meta == meta and got.events == events


@pytest.mark.parametrize("line", ["0 P 0 2 5", "0 P 0 0", "0 C 0", "0 R 0 1", "0 K 0", "0 X 0", "0  C 0 0", "meta"])
def test_bad_lines_are_rejected(tmp_path, line):
    path = tmp_path / "t.trace"
    path.write_text(f"{trace.HEADER}\n{line}\n", encoding="ascii", newline="\n")
    with pytest.raises(ValueError):
        trace.read(path)


@pytest.mark.parametrize("text", ["1 C 0 0\n0 R 0\n", "0 C 0 0\n0 C 0 0\n", "0 C 0 0\nmeta a b\n", "0 C 0 0\n0 P 0 1 5\n0 D 0 1 6\n0 K 0\n", "0 C 0 0\n0 P 0 1 5\n0 F 1 0 0\n0 K 0\n", "0 C 0 0\n0 P 0 1 5\n"])
def test_bad_order_is_rejected(tmp_path, text):
    path = tmp_path / "t.trace"
    path.write_text(f"{trace.HEADER}\n{text}", encoding="ascii", newline="\n")
    with pytest.raises(ValueError):
        trace.read(path)


@pytest.mark.parametrize("seed", range(5))
def test_assembled_events_are_causal(seed):
    meta, events = assemble(mixed_units(seed), 4, seed)
    assert [ev.t for ev in events] == sorted(ev.t for ev in events)
    born = [ev.seq for ev in events if ev.op in ("C", "F")]
    assert born == list(range(len(born)))
    assert len(meta) == len(born)
    live = set()
    for ev in events:
        if ev.op == "F":
            assert ev.parent in live
        if ev.op in ("C", "F"):
            live.add(ev.seq)
        else:
            assert ev.seq in live
        if ev.op == "R":
            live.remove(ev.seq)
    assert not live


def test_conversation_turns_do_not_overlap():
    turn = Request(("all",), tuple(range(20)), ((1, 2, 3),))
    _, events = assemble([[turn, turn, turn]], 1, 0)
    assert [ev.op for ev in events] == ["C", "P", "K", "D", "D", "D", "R"] * 3


def test_prompts_that_arrive_together_share_only_in_flight():
    head = tuple(range(64))
    units = [[Request(("all",), head + (100 + i,), ((1, 2),))] for i in range(4)]
    saved = []
    for in_flight in (False, True):
        meta, events = assemble(units, 4, 0, Timing(in_flight=in_flight), arrivals=[0] * 4)
        plain, shared = predict(trace.Trace(meta, events), 16)
        assert (plain, shared) == (peak(events, "paged", 16), peak(events, "kvpager", 16))
        saved.append(plain - shared)
    assert saved == [0, 12]


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("block", [4, 16])
@pytest.mark.parametrize("in_flight", [False, True])
def test_every_prefix_sees_sharing_the_groups_do_not_declare(seed, block, in_flight):
    rng = random.Random(seed)
    stems = [tuple(range(k * 100, k * 100 + 40)) for k in range(1, 4)]
    units = [[Request(("all",), rng.choice(stems)[:rng.randrange(1, 41)] + (1000 + r,), ((1, 2, 3),))] for r in range(20)]
    meta, events = assemble(units, 6, seed, Timing(in_flight=in_flight))
    t = trace.Trace(meta, events)
    plain, shared = predict(t, block, every_prefix(t, block))
    assert (plain, shared) == (peak(events, "paged", block), peak(events, "kvpager", block))
    assert predict(t, block)[1] >= shared


def test_confirm_stays_locked_without_the_named_file(tmp_path):
    full, partial = tmp_path / "CONFIRM_UNLOCKED.md", tmp_path / "CONFIRM_W5_OUTPUTS_UNLOCKED.md"
    for path in (full, partial):
        path.write_text("commit abc123", encoding="utf-8")
    require_unlock("confirm", full, "abc123")
    require_unlock("dev", None, "abc123")
    for unlock, commit in ((None, "abc123"), (partial, "abc123"), (full, "def456")):
        with pytest.raises(SystemExit):
            require_unlock("confirm", unlock, commit)


@pytest.mark.parametrize("seed", range(4))
def test_forked_tokens_are_what_a_reservation_copies(seed):
    _, events = assemble(mixed_units(seed), 6, seed)
    rows = list(replay(events, Config(policy="contig_reserve", max_seq_tokens=4096, **CFG)))
    assert all(status == OK for _, status, _ in rows)
    assert rows[-1][2]["copied_tokens"] == forked_tokens(events) > 0


def test_a_labeled_policy_set_stays_apart_in_the_report(tmp_path):
    spec = {"geometry": CFG | {"block_tokens": 16}, "pools": ["ample"], "policies": [{"names": ["contig_realloc"]}, {"names": ["contig_realloc"], "label": "unbounded"}]}
    meta, events = assemble(mixed_units(0), 3, 0)
    trace.write(tmp_path / "t.trace", [*meta, ("role", "primary")], events)
    results = [{"name": "t", "pool": pool, "config": asdict(cfg), "oracle_length": oracle, **({"label": label} if label else {})} for _, pool, cfg, oracle, label, _ in jobs(spec, [tmp_path / "t.trace"])]
    assert list(per_trace(results).values())[0].keys() == {"contig_realloc", "contig_realloc_unbounded"}


def test_oracle_scope_is_the_threshold_jobs_one_seed_and_the_hash_traces():
    def checked(policy="contig_reserve", block=8, pool="ample", seed="102", role="primary", workload="W1"):
        return in_scope({"workload": workload, "role": role, "seed": seed}, pool, Config(policy=policy, block_tokens=block, **CFG), 8, 101)

    assert all((checked("kvpager"), checked("paged"), checked(seed="101"), checked("paged_cow", 16, seed="101"), checked(pool=0.5, workload="hash", role="hash", seed="0")))
    assert not any((checked(), checked("paged_cow"), checked("kvpager", 16), checked("kvpager", pool=0.5), checked("kvpager", role="in_flight"), checked(pool=0.25, seed="101")))


def test_split_is_stable():
    assert [split_of("dolly", str(i)) for i in range(8)] == [split_of("dolly", str(i)) for i in range(8)]
    share = sum(split_of("dolly", str(i)) == "dev" for i in range(4000)) / 4000
    assert 0.45 < share < 0.55


@pytest.mark.parametrize("n", [2, 8, 32])
@pytest.mark.parametrize("fraction", [0.0, 0.25, 0.5, 0.95, 1.0])
@pytest.mark.parametrize("block", [8, 64])
@pytest.mark.parametrize("in_flight", [False, True])
def test_sweep_matches_closed_form(n, fraction, block, in_flight):
    meta, events = sweep(n, fraction, Timing(in_flight=in_flight))
    saved = peak(events, "paged", block) - peak(events, "kvpager", block)
    want = (n - 1) * (min(int(PROMPT * fraction), PROMPT - 1) // block)
    assert saved == want
    plain, shared = predict(trace.Trace(meta, events), block)
    assert plain - shared == want


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("block", [4, 16])
@pytest.mark.parametrize("in_flight", [False, True])
def test_prediction_matches_oracle_with_forks(seed, block, in_flight):
    meta, events = assemble(mixed_units(seed), 6, seed, Timing(in_flight=in_flight))
    t = trace.Trace(meta, events)
    for tree in (None, every_prefix(t, block)):
        plain, shared = predict(t, block, tree)
        assert peak(events, "paged", block) == plain
        assert peak(events, "kvpager", block) == shared
