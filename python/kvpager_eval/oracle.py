from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass
from itertools import count

FIELDS = tuple("""live_seqs live_tokens logical_blocks active_pages shared_pages cached_pages
free_pages filled_tokens regions reserved_tokens free_tokens free_extents largest_free_tokens
unusable_free_tokens top_tokens reserved_bytes used_bytes peak_reserved_bytes meta_bytes creates
forks releases appends appended_tokens page_allocs region_allocs evictions cow_copies fork_copies
realloc_moves realloc_inplace copied_tokens lookups lookup_blocks hit_blocks seals seal_dups
confirm_fails ooms""".split())

PAGED = ("paged", "paged_prefix", "paged_cow", "kvpager")
CONTIG = ("contig_reserve", "contig_realloc")
POLICIES = CONTIG + PAGED

OK = "ok"
OOM = "oom"
TOOLONG = "toolong"
BADSEQ = "badseq"
SKIP = "skip"


@dataclass(frozen=True)
class Config:
    layers: int
    kv_heads: int
    head_dim: int
    dtype_bytes: int = 2
    block_tokens: int = 16
    policy: str = "kvpager"
    pool_bytes: int = 0
    max_seq_tokens: int = 0
    keep_cached: bool = True
    hash_bits: int = 64
    realloc_min_tokens: int = 0
    realloc_growth_pct: int = 100
    realloc_round_tokens: int = 1
    best_fit: bool = False

    @property
    def token_bytes(self):
        return 2 * self.layers * self.kv_heads * self.head_dim * self.dtype_bytes

    @property
    def page_bytes(self):
        return self.token_bytes * self.block_tokens


class Page:
    def __init__(self):
        self.refs = 1
        self.fill = 0
        self.key = None


class Seq:
    def __init__(self):
        self.len = 0
        self.pages = []
        self.pend = []
        self.base = 0
        self.cap = 0


class Manager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.b = cfg.block_tokens
        self.seqs = {}
        self.ids = count()
        self.n = dict.fromkeys(FIELDS, 0)
        self.tokens = 0
        self.blocks = 0

    def blocks_of(self, length):
        return (length + self.b - 1) // self.b

    def grow(self, s, k):
        self.blocks += self.blocks_of(s.len + k) - self.blocks_of(s.len)
        self.tokens += k
        s.len += k

    def add(self, s):
        sid = next(self.ids)
        self.seqs[sid] = s
        return OK, sid

    def too_long(self, length):
        return 0 < self.cfg.max_seq_tokens < length

    def oom(self):
        self.n["ooms"] += 1
        return OOM

    def appended(self, n):
        self.n["appends"] += 1
        self.n["appended_tokens"] += n
        return OK

    def stats(self):
        out = dict(self.n)
        out.update(live_seqs=len(self.seqs), live_tokens=self.tokens, logical_blocks=self.blocks)
        return out


class Paged(Manager):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.total = cfg.pool_bytes // cfg.page_bytes
        self.free = self.total
        self.cached = OrderedDict()
        self.index = {}
        self.shared = 0
        self.filled = 0
        self.prefix = cfg.policy in ("paged_prefix", "kvpager")
        self.cow = cfg.policy in ("paged_cow", "kvpager")

    def available(self):
        return self.free + len(self.cached)

    def take_page(self):
        if self.free:
            self.free -= 1
        else:
            old, _ = self.cached.popitem(last=False)
            del self.index[old.key]
            self.n["evictions"] += 1
        self.n["page_allocs"] += 1
        return Page()

    def ref(self, q):
        q.refs += 1
        if q.refs == 2:
            self.shared += 1

    def unref(self, q):
        q.refs -= 1
        if q.refs == 1:
            self.shared -= 1

    def drop_ref(self, q):
        self.unref(q)
        if q.refs:
            return
        self.filled -= q.fill
        if q.key is not None and self.cfg.keep_cached:
            self.cached[q] = None
            return
        if q.key is not None:
            del self.index[q.key]
        self.free += 1

    def duplicate(self, q):
        r = self.take_page()
        r.fill = q.fill
        self.filled += r.fill
        return r

    def done(self):
        reserved = (self.total - self.available()) * self.cfg.page_bytes
        self.n["peak_reserved_bytes"] = max(self.n["peak_reserved_bytes"], reserved)
        return OK

    def create(self, reserve):
        self.n["creates"] += 1
        return self.add(Seq())

    def append(self, sid, toks, seal):
        s = self.seqs.get(sid)
        if s is None:
            return BADSEQ
        n = len(toks)
        if self.too_long(s.len + n):
            return TOOLONG
        cow = int(n > 0 and s.len % self.b != 0 and s.pages[-1].refs > 1)
        if self.blocks_of(s.len + n) - self.blocks_of(s.len) + cow > self.available():
            return self.oom()
        self.appended(n)
        i = 0
        while i < n:
            if s.len % self.b == 0:
                q = self.take_page()
                s.pages.append(q)
            else:
                q = s.pages[-1]
                if q.refs > 1:
                    r = self.duplicate(q)
                    self.unref(q)
                    s.pages[-1] = q = r
                    self.n["cow_copies"] += 1
                    self.n["copied_tokens"] += r.fill
            k = min(self.b - s.len % self.b, n - i)
            q.fill += k
            self.filled += k
            self.grow(s, k)
            if self.prefix:
                s.pend.extend(toks[i:i + k])
            i += k
        if seal:
            self.seal_pending(s)
        return self.done()

    def seal(self, sid):
        s = self.seqs.get(sid)
        if s is None:
            return BADSEQ
        self.seal_pending(s)
        return OK

    def seal_pending(self, s):
        b = self.b
        full = len(s.pend) // b
        first = s.len // b - full
        for k in range(full):
            i = first + k
            self.n["seals"] += 1
            parent = s.pages[i - 1] if i else None
            if i and parent.key is None:
                continue
            key = (parent, tuple(s.pend[k * b:(k + 1) * b]))
            if key in self.index:
                self.n["seal_dups"] += 1
                continue
            q = s.pages[i]
            self.index[key] = q
            q.key = key
        del s.pend[:full * b]

    def match_prefix(self, sid, toks):
        s = self.seqs.get(sid)
        if s is None or not self.prefix:
            return 0
        self.n["lookups"] += 1
        if s.len % self.b or s.pend or (s.len and s.pages[-1].key is None):
            return 0
        b = self.b
        limit = self.cfg.max_seq_tokens
        j = 0
        while (j + 1) * b < len(toks) and (limit == 0 or s.len + b <= limit):
            self.n["lookup_blocks"] += 1
            parent = s.pages[-1] if s.len else None
            q = self.index.get((parent, tuple(toks[j * b:(j + 1) * b])))
            if q is None:
                break
            if q in self.cached:
                del self.cached[q]
                q.refs = 1
                self.filled += q.fill
            else:
                self.ref(q)
            s.pages.append(q)
            self.grow(s, b)
            self.n["hit_blocks"] += 1
            j += 1
        self.done()
        return j * b

    def fork(self, parent, reserve):
        p = self.seqs.get(parent)
        if p is None:
            return BADSEQ, None
        self.seal_pending(p)
        if self.cow:
            shared = len(p.pages)
        elif self.prefix:
            shared = next((i for i, q in enumerate(p.pages) if q.key is None), len(p.pages))
        else:
            shared = 0
        need = len(p.pages) - shared
        if need > self.available():
            return self.oom(), None
        s = Seq()
        for q in p.pages[:shared]:
            self.ref(q)
            s.pages.append(q)
        for q in p.pages[shared:]:
            s.pages.append(self.duplicate(q))
        if need:
            self.n["fork_copies"] += need
            self.n["copied_tokens"] += p.len - shared * self.b
        self.grow(s, p.len)
        s.pend = list(p.pend)
        self.n["forks"] += 1
        self.done()
        return self.add(s)

    def release(self, sid):
        s = self.seqs.pop(sid, None)
        if s is None:
            return BADSEQ
        for q in reversed(s.pages):
            self.drop_ref(q)
        self.blocks -= self.blocks_of(s.len)
        self.tokens -= s.len
        self.n["releases"] += 1
        return OK

    def stats(self):
        out = super().stats()
        active = self.total - self.available()
        out.update(active_pages=active, shared_pages=self.shared, cached_pages=len(self.cached), free_pages=self.free, filled_tokens=self.filled)
        out.update(reserved_bytes=active * self.cfg.page_bytes, used_bytes=self.filled * self.cfg.token_bytes)
        return out


class Contig(Manager):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.total = cfg.pool_bytes // cfg.token_bytes
        self.starts = [0]
        self.sizes = [self.total]
        self.reserved = 0
        self.regions = 0
        self.growable = cfg.policy == "contig_realloc"

    def round_up(self, x):
        r = self.cfg.realloc_round_tokens
        return (x + r - 1) // r * r

    def clamp(self, x):
        limit = self.cfg.max_seq_tokens
        return min(x, limit) if limit else x

    def take(self, i, c):
        if self.sizes[i] == c:
            del self.starts[i], self.sizes[i]
        else:
            self.starts[i] += c
            self.sizes[i] -= c
        self.reserved += c
        self.n["peak_reserved_bytes"] = max(self.n["peak_reserved_bytes"], self.reserved * self.cfg.token_bytes)

    def alloc(self, c):
        fits = (i for i, size in enumerate(self.sizes) if size >= c)
        i = min(fits, key=self.sizes.__getitem__, default=None) if self.cfg.best_fit else next(fits, None)
        if i is None:
            return None
        base = self.starts[i]
        self.take(i, c)
        self.n["region_allocs"] += 1
        return base

    def free_region(self, base, cap):
        self.reserved -= cap
        i = bisect_left(self.starts, base)
        if i < len(self.starts) and base + cap == self.starts[i]:
            cap += self.sizes[i]
            del self.starts[i], self.sizes[i]
        if i and self.starts[i - 1] + self.sizes[i - 1] == base:
            self.sizes[i - 1] += cap
        else:
            self.starts.insert(i, base)
            self.sizes.insert(i, cap)

    def region(self, s, c):
        base = self.alloc(c)
        if base is None:
            return False
        s.base, s.cap = base, c
        self.regions += 1
        return True

    def reservation(self, reserve):
        limit = self.cfg.max_seq_tokens
        return min(reserve, limit) if reserve else limit

    def create(self, reserve):
        s = Seq()
        if self.growable:
            c = self.clamp(self.round_up(max(reserve, self.cfg.realloc_min_tokens))) if reserve else 0
        else:
            c = self.reservation(reserve)
        if c and not self.region(s, c):
            return self.oom(), None
        self.n["creates"] += 1
        return self.add(s)

    def fork(self, parent, reserve):
        p = self.seqs.get(parent)
        if p is None:
            return BADSEQ, None
        if self.growable:
            c = self.clamp(self.round_up(max(p.len, reserve, self.cfg.realloc_min_tokens)))
        else:
            c = self.reservation(reserve)
            if c < p.len:
                return TOOLONG, None
        s = Seq()
        if c and not self.region(s, c):
            return self.oom(), None
        if p.len:
            self.n["fork_copies"] += 1
            self.n["copied_tokens"] += p.len
        self.grow(s, p.len)
        self.n["forks"] += 1
        return self.add(s)

    def append(self, sid, toks, seal):
        s = self.seqs.get(sid)
        if s is None:
            return BADSEQ
        n = len(toks)
        need = s.len + n
        if self.growable:
            if self.too_long(need):
                return TOOLONG
            if need > s.cap and not self.extend(s, need):
                return self.oom()
        elif need > s.cap:
            return TOOLONG
        self.grow(s, n)
        return self.appended(n)

    def extend(self, s, need):
        grown = s.cap + s.cap * self.cfg.realloc_growth_pct // 100
        want = self.clamp(self.round_up(max(need, grown, self.cfg.realloc_min_tokens)))
        for c in (want,) if want == need else (want, need):
            end = s.base + s.cap
            i = bisect_left(self.starts, end)
            if s.cap and i < len(self.starts) and self.starts[i] == end and self.sizes[i] >= c - s.cap:
                self.take(i, c - s.cap)
                s.cap = c
                self.n["realloc_inplace"] += 1
                return True
            base = self.alloc(c)
            if base is None:
                continue
            if s.cap and s.len:
                self.n["realloc_moves"] += 1
                self.n["copied_tokens"] += s.len
            if s.cap:
                self.free_region(s.base, s.cap)
            else:
                self.regions += 1
            s.base, s.cap = base, c
            return True
        return False

    def seal(self, sid):
        return OK if sid in self.seqs else BADSEQ

    def match_prefix(self, sid, toks):
        return 0

    def release(self, sid):
        s = self.seqs.pop(sid, None)
        if s is None:
            return BADSEQ
        if s.cap:
            self.free_region(s.base, s.cap)
            self.regions -= 1
        self.blocks -= self.blocks_of(s.len)
        self.tokens -= s.len
        self.n["releases"] += 1
        return OK

    def stats(self):
        out = super().stats()
        limit = self.cfg.max_seq_tokens
        free = self.total - self.reserved
        top = self.total
        if self.starts and self.starts[-1] + self.sizes[-1] == self.total:
            top = self.starts[-1]
        out.update(regions=self.regions, reserved_tokens=self.reserved, free_tokens=free, free_extents=len(self.sizes))
        out.update(largest_free_tokens=max(self.sizes, default=0), top_tokens=top)
        out["unusable_free_tokens"] = sum(size for size in self.sizes if size < limit)
        out.update(reserved_bytes=self.reserved * self.cfg.token_bytes, used_bytes=self.tokens * self.cfg.token_bytes)
        return out


def make_manager(cfg):
    dims = (cfg.layers, cfg.kv_heads, cfg.head_dim, cfg.dtype_bytes, cfg.block_tokens)
    if cfg.policy not in POLICIES or min(dims) <= 0:
        raise ValueError("bad policy or geometry")
    if cfg.pool_bytes < (cfg.page_bytes if cfg.policy in PAGED else cfg.token_bytes):
        raise ValueError("pool too small")
    if not 1 <= cfg.hash_bits <= 64 or cfg.realloc_round_tokens == 0:
        raise ValueError("bad hash_bits or realloc_round_tokens")
    if cfg.policy == "contig_reserve" and cfg.max_seq_tokens == 0:
        raise ValueError("contig_reserve needs max_seq_tokens")
    return (Paged if cfg.policy in PAGED else Contig)(cfg)


def step(m, live, ev, oracle_len):
    if ev.op in ("C", "F"):
        if ev.op == "F" and ev.parent not in live:
            return SKIP
        hint = ev.final if oracle_len else 0
        status, sid = m.create(hint) if ev.op == "C" else m.fork(live[ev.parent], hint)
        if status == OK:
            live[ev.seq] = sid
        return status
    if ev.seq not in live:
        return SKIP
    sid = live[ev.seq]
    if ev.op == "R":
        del live[ev.seq]
        return m.release(sid)
    if ev.op == "K":
        return m.seal(sid)
    if ev.op == "P":
        chunks = (ev.toks[m.match_prefix(sid, ev.toks):],)
    else:
        chunks = ((t,) for t in ev.toks)
    for chunk in chunks:
        status = m.append(sid, chunk, ev.op == "D")
        if status != OK:
            del live[ev.seq]
            m.release(sid)
            return status
    return OK


def replay(events, cfg, oracle_len=False):
    m = make_manager(cfg)
    live = {}
    for ev in events:
        status = step(m, live, ev, oracle_len)
        yield ev, status, m.stats()
