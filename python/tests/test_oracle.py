import random

import pytest

from kvpager_eval.oracle import BADSEQ, OK, OOM, POLICIES, SKIP, TOOLONG, Config, make_manager, replay
from kvpager_eval.trace import Event


def make(policy, pages=100, **kw):
    cfg = dict(layers=1, kv_heads=1, head_dim=1, dtype_bytes=1, block_tokens=4, policy=policy)
    return make_manager(Config(**cfg, pool_bytes=pages * 8, **kw))


def new(m, toks=()):
    status, sid = m.create(0)
    assert status == OK
    if toks:
        assert m.append(sid, toks, True) == OK
    return sid


def pick(m, *names):
    s = m.stats()
    return tuple(s[k] for k in names)


def prompt(m, toks):
    sid = new(m)
    k = m.match_prefix(sid, toks)
    assert m.append(sid, toks[k:], False) == OK
    assert m.seal(sid) == OK
    return sid, k


def test_paged_gauges():
    m = make("paged", pages=10)
    new(m, (1, 2, 3, 4, 5))
    assert pick(m, "active_pages", "free_pages", "filled_tokens", "logical_blocks") == (2, 8, 5, 2)
    assert pick(m, "reserved_bytes", "used_bytes", "peak_reserved_bytes", "page_allocs") == (16, 10, 16, 2)


@pytest.mark.parametrize("n", [2, 5])
def test_shared_prefix_saves_n_minus_one_times_blocks(n):
    kv, plain = make("kvpager"), make("paged")
    for i in range(n):
        toks = tuple(range(11)) + (100 + i, 200 + i)
        prompt(kv, toks)
        prompt(plain, toks)
    saved = plain.stats()["active_pages"] - kv.stats()["active_pages"]
    assert saved == (n - 1) * (11 // 4)


def test_match_leaves_one_token_unmapped():
    m = make("paged_prefix")
    prompt(m, tuple(range(8)))
    _, k = prompt(m, tuple(range(8)))
    assert k == 4
    assert pick(m, "lookups", "lookup_blocks", "hit_blocks", "seal_dups", "seals") == (2, 2, 1, 1, 3)


def test_no_match_without_prefix_index():
    m = make("paged_cow")
    prompt(m, tuple(range(9)))
    assert prompt(m, tuple(range(9)))[1] == 0
    assert pick(m, "lookups", "seals") == (0, 0)


def test_chain_stops_after_unindexed_parent():
    m = make("paged_prefix")
    new(m, tuple(range(8)))
    b = new(m, tuple(range(8)))
    assert pick(m, "seals", "seal_dups") == (4, 1)
    m.fork(b, 0)
    assert pick(m, "fork_copies", "copied_tokens", "shared_pages") == (2, 8, 0)


def test_cow_fork_shares_then_copies_partial_block():
    m = make("kvpager")
    a = new(m, (1, 2, 3, 4, 5, 6))
    _, b = m.fork(a, 0)
    assert pick(m, "active_pages", "shared_pages", "fork_copies") == (2, 2, 0)
    assert m.append(b, (7,), True) == OK
    assert pick(m, "active_pages", "shared_pages", "cow_copies", "copied_tokens", "filled_tokens") == (3, 1, 1, 2, 9)
    assert m.append(a, (8,), True) == OK
    assert pick(m, "active_pages", "cow_copies") == (3, 1)


def test_eager_fork_copies_every_page():
    m = make("paged")
    a = new(m, tuple(range(6)))
    m.fork(a, 0)
    assert pick(m, "active_pages", "fork_copies", "copied_tokens", "shared_pages") == (4, 2, 6, 0)


def test_prefix_fork_shares_indexed_blocks_only():
    m = make("paged_prefix")
    a = new(m, tuple(range(10)))
    m.fork(a, 0)
    assert pick(m, "active_pages", "shared_pages", "fork_copies", "copied_tokens") == (4, 2, 1, 2)


def test_cached_tail_is_evicted_first():
    m = make("kvpager", pages=3)
    a = new(m, tuple(range(12)))
    m.release(a)
    assert pick(m, "cached_pages", "free_pages", "active_pages") == (3, 0, 0)
    b = new(m, (50,))
    assert m.stats()["evictions"] == 1
    m.release(b)
    assert prompt(m, tuple(range(9)))[1] == 8
    assert m.stats()["evictions"] == 1


def test_without_keep_cached_pages_return_to_free():
    m = make("kvpager", pages=3, keep_cached=False)
    a = new(m, tuple(range(12)))
    m.release(a)
    assert pick(m, "cached_pages", "free_pages") == (0, 3)
    assert prompt(m, tuple(range(9)))[1] == 0


def test_oom_changes_nothing_but_the_counter():
    m = make("paged", pages=2)
    a = new(m, tuple(range(5)))
    before = m.stats()
    assert m.append(a, tuple(range(4)), True) == OOM
    status, _ = m.fork(a, 0)
    assert status == OOM
    assert m.stats() == before | {"ooms": 2}


def test_too_long_wins_over_oom():
    m = make("paged", pages=1, max_seq_tokens=6)
    a = new(m)
    assert m.append(a, tuple(range(7)), True) == TOOLONG
    assert m.stats()["ooms"] == 0


def test_first_fit_and_best_fit():
    for best, base in ((False, 0), (True, 10)):
        m = make("contig_reserve", pages=5, max_seq_tokens=8, best_fit=best)
        a = m.create(8)[1]
        m.create(2)
        c = m.create(4)[1]
        m.create(2)
        m.release(a)
        m.release(c)
        d = m.create(3)[1]
        assert m.seqs[d].base == base


def test_contig_reserve_gauges():
    m = make("contig_reserve", pages=5, max_seq_tokens=8)
    a = m.create(0)[1]
    b = m.create(3)[1]
    m.append(a, (1, 2), True)
    m.release(a)
    assert pick(m, "reserved_tokens", "free_tokens", "free_extents", "largest_free_tokens") == (3, 17, 2, 9)
    assert pick(m, "unusable_free_tokens", "top_tokens", "regions", "logical_blocks") == (0, 11, 1, 0)
    assert m.append(b, tuple(range(4)), True) == TOOLONG
    status, _ = m.fork(b, 0)
    assert status == OK


def test_unusable_free_counts_short_extents():
    m = make("contig_reserve", pages=5, max_seq_tokens=8)
    a = m.create(5)[1]
    m.create(8)
    m.release(a)
    assert pick(m, "free_tokens", "largest_free_tokens", "unusable_free_tokens") == (12, 7, 12)


def test_realloc_in_place_then_move_peak_holds_both():
    m = make("contig_realloc", pages=10, realloc_min_tokens=4)
    a = new(m, (1, 2, 3))
    assert pick(m, "reserved_tokens", "region_allocs") == (4, 1)
    m.append(a, (4, 5), True)
    assert pick(m, "reserved_tokens", "realloc_inplace", "realloc_moves", "copied_tokens") == (8, 1, 0, 0)
    new(m, (9,))
    m.append(a, tuple(range(4)), True)
    assert pick(m, "reserved_tokens", "realloc_moves", "copied_tokens", "region_allocs") == (20, 1, 5, 3)
    assert m.stats()["peak_reserved_bytes"] == (8 + 4 + 16) * 2


def test_realloc_falls_back_to_exact_need():
    m = make("contig_realloc", pages=4, realloc_min_tokens=4)
    a = new(m, (1, 2, 3, 4))
    new(m, tuple(range(6)))
    assert m.append(a, (5,), True) == OK
    assert pick(m, "reserved_tokens", "realloc_moves", "free_tokens") == (11, 1, 5)
    assert m.append(a, tuple(range(8)), True) == OOM
    assert pick(m, "live_tokens", "reserved_tokens") == (11, 11)


def test_realloc_rounds_and_clamps():
    m = make("contig_realloc", pages=10, max_seq_tokens=11, realloc_round_tokens=4, realloc_growth_pct=50)
    a = new(m, (1,))
    assert m.stats()["reserved_tokens"] == 4
    m.append(a, (2, 3, 4, 5), True)
    assert m.stats()["reserved_tokens"] == 8
    m.append(a, tuple(range(4)), True)
    assert m.stats()["reserved_tokens"] == 11
    m.fork(a, 0)
    assert m.stats()["reserved_tokens"] == 22


def test_replay_drops_a_sequence_on_failed_append():
    cfg = Config(layers=1, kv_heads=1, head_dim=1, dtype_bytes=1, block_tokens=4, policy="paged", pool_bytes=8)
    events = [Event(0, "C", 0), Event(1, "P", 0, toks=(1, 2, 3)), Event(1, "K", 0), Event(2, "D", 0, toks=(4, 5)), Event(3, "D", 0, toks=(6,))]
    events += [Event(4, "F", 1, parent=0), Event(5, "R", 0), Event(6, "R", 1)]
    rows = list(replay(events, cfg))
    assert [status for _, status, _ in rows] == [OK, OK, OK, OOM, SKIP, SKIP, SKIP, SKIP]
    final = rows[-1][2]
    assert (final["live_seqs"], final["appends"], final["releases"], final["ooms"]) == (0, 2, 1, 1)


def test_invalid_configs():
    for bad in (dict(policy="contig_reserve"), dict(policy="paged", realloc_round_tokens=0), dict(policy="paged", hash_bits=65), dict(policy="paged", pages=0)):
        with pytest.raises(ValueError):
            make(**bad)


def random_ops(m, rng, steps):
    live = []
    for _ in range(steps):
        r = rng.random()
        toks = tuple(rng.randrange(3) for _ in range(rng.randrange(1, 11)))
        if r < 0.15 or not live:
            status, sid = m.create(rng.choice((0, 5)))
            if status == OK:
                live.append(sid)
                k = m.match_prefix(sid, toks)
                m.append(sid, toks[k:], rng.random() < 0.5)
        elif r < 0.3:
            status, sid = m.fork(rng.choice(live), rng.choice((0, 40)))
            if status == OK:
                live.append(sid)
        elif r < 0.45:
            m.release(live.pop(rng.randrange(len(live))))
        elif r < 0.55:
            m.seal(rng.choice(live))
        else:
            m.append(rng.choice(live), toks, rng.random() < 0.5)
        yield live


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("seed", range(4))
def test_invariants_under_random_operations(policy, seed):
    m = make(policy, pages=24, max_seq_tokens=40, realloc_min_tokens=3, realloc_growth_pct=40, best_fit=seed % 2 == 1)
    for live in random_ops(m, random.Random(seed), 600):
        s = m.stats()
        assert s["live_seqs"] == len(live)
        assert s["live_tokens"] == sum(m.seqs[i].len for i in live)
        if policy.startswith("contig"):
            spans = sorted([(q.base, q.cap, True) for q in m.seqs.values() if q.cap] + [(a, n, False) for a, n in zip(m.starts, m.sizes)])
            assert sum(n for _, n, _ in spans) == m.total
            assert all(a + n == b for (a, n, _), (b, _, _) in zip(spans, spans[1:]))
            assert all(x[2] or y[2] for x, y in zip(spans, spans[1:]))
            assert s["top_tokens"] == max((q.base + q.cap for q in m.seqs.values() if q.cap), default=0)
        else:
            held = [q for seq in m.seqs.values() for q in seq.pages]
            assert all(q.refs == held.count(q) for q in set(held))
            assert len(set(held)) == s["active_pages"]
            assert s["filled_tokens"] == sum(q.fill for q in set(held))
            assert s["shared_pages"] == sum(q.refs > 1 for q in set(held))
            assert s["active_pages"] + s["cached_pages"] + s["free_pages"] == 24
            assert all(len(seq.pages) == m.blocks_of(seq.len) for seq in m.seqs.values())
            for seq in m.seqs.values():
                full = len(seq.pend) // 4
                assert len(seq.pend) % 4 == (seq.len % 4 if m.prefix else 0)
                assert all(q.refs == 1 and q.key is None for q in seq.pages[seq.len // 4 - full:seq.len // 4])
    for sid in list(m.seqs):
        m.release(sid)
    assert m.stats()["live_tokens"] == 0 and m.stats()["active_pages"] == 0 and m.stats()["reserved_tokens"] == 0


@pytest.mark.parametrize("policy", ["paged", "kvpager"])
@pytest.mark.parametrize("seed", range(6))
def test_block_chunked_append_equals_token_by_token(policy, seed):
    whole, single = make(policy, pages=40), make(policy, pages=40)
    rng = random.Random(seed)
    ids = []
    for _ in range(80):
        toks = tuple(rng.randrange(2) for _ in range(rng.randrange(1, 14)))
        r = rng.random()
        if r < 0.2 or not ids:
            ids.append(new(whole))
            assert new(single) == ids[-1]
        elif r < 0.35:
            parent = rng.choice(ids)
            a, b = whole.fork(parent, 0), single.fork(parent, 0)
            assert a == b
            if a[0] == OK:
                ids.append(a[1])
        elif r < 0.45:
            sid = ids.pop(rng.randrange(len(ids)))
            whole.release(sid)
            single.release(sid)
        else:
            sid = rng.choice(ids)
            seal = rng.random() < 0.5
            if whole.append(sid, toks, seal) == OK:
                assert all(single.append(sid, (t,), False) == OK for t in toks)
                if seal:
                    single.seal(sid)
        skip = {"appends", "ooms"}
        assert {k: v for k, v in whole.stats().items() if k not in skip} == {k: v for k, v in single.stats().items() if k not in skip}


def test_pending_blocks_cannot_be_matched():
    m = make("kvpager")
    a = new(m)
    m.append(a, tuple(range(9)), False)
    assert prompt(m, tuple(range(9)))[1] == 0
    assert m.seal(a) == OK
    assert pick(m, "seals", "seal_dups") == (4, 1)


def test_prompts_in_flight_together_keep_private_copies():
    m = make("kvpager")
    ids = [new(m), new(m)]
    for sid in ids:
        assert m.match_prefix(sid, tuple(range(9))) == 0
        m.append(sid, tuple(range(9)), False)
    for sid in ids:
        m.seal(sid)
    assert pick(m, "active_pages", "shared_pages", "seals", "seal_dups") == (6, 0, 4, 1)
    assert prompt(m, tuple(range(9)))[1] == 8
    assert pick(m, "active_pages", "shared_pages") == (7, 2)


def test_sequence_with_a_pending_block_matches_nothing():
    m = make("paged_prefix")
    prompt(m, tuple(range(9)))
    b = new(m)
    m.append(b, tuple(range(4)), False)
    assert m.match_prefix(b, tuple(range(4, 9))) == 0
    m.seal(b)
    assert pick(m, "seal_dups") == (1,)


def test_empty_append_never_copies():
    m = make("kvpager", pages=2)
    a = new(m, tuple(range(6)))
    m.fork(a, 0)
    assert m.append(a, (), False) == OK
    assert pick(m, "cow_copies", "ooms", "appends") == (0, 0, 2)
    assert m.append(a, (1,), False) == OOM


def test_fork_seals_the_parent_even_when_it_fails():
    m = make("paged_prefix", pages=2)
    a = new(m)
    m.append(a, tuple(range(6)), False)
    status, _ = m.fork(a, 0)
    assert status == OOM
    assert pick(m, "seals", "forks") == (1, 0)
    assert m.seqs[a].pages[0].key is not None


def test_released_pending_blocks_are_freed_not_cached():
    m = make("kvpager", pages=4)
    a = new(m)
    m.append(a, tuple(range(8)), False)
    m.release(a)
    assert pick(m, "cached_pages", "free_pages", "seals") == (0, 4, 0)


@pytest.mark.parametrize("policy", POLICIES)
def test_seal_needs_a_live_sequence(policy):
    m = make(policy, max_seq_tokens=8)
    assert m.seal(7) == BADSEQ
    assert m.seal(m.create(0)[1]) == OK
