"""sort on the npu: a bitonic network per row whose partners tl.gather reads, as the v6e sorts; a row is an
[L, D] tile padded to a power of two, its key an integer (float bits made ordered, flipped when descending)
carried as two int32 words, one of a 32-bit key, with the int32 index, so every sort is stable. 64-bit keys and places
are read and written as two tensors of their halves, as XLA's sort does. Needs PTB #335's tl.gather."""

import torch
import triton
import triton.language as tl
from torch.library import wrap_triton
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._prims_common import canonicalize_dim

from pytorchsim import config
from pytorchsim.frontend.inductor.halves import HALVES, JOINED
from pytorchsim.frontend.inductor.triton_kernels import fits_scratchpad
from pytorchsim.frontend.inductor.lowering import NpuLowering, Decline

_KEYS = (torch.int32, torch.int64, torch.float32)
BLOCK_COLUMNS = 512
"""The most columns of a tile: the compiler unrolls a gather along them into a select for each pair of register groups,
so that its time grows with their square (32768 rows 114 s, 131072 none in 9 minutes)."""


class Sort(NpuLowering):
    name = "sort"
    ops = (torch.ops.aten.sort.stable, torch.ops.aten.sort.default)

    def arguments(self, op, x, *args, **kwargs):
        """(x, a non-negative dim, descending) of sort.stable's keywords or sort's positionals."""
        if op is torch.ops.aten.sort.stable:
            dim, descending = kwargs.get("dim", -1), kwargs.get("descending", False)
        else:
            dim, descending = (list(args) + [-1, False][len(args):])[:2]
            dim, descending = kwargs.get("dim", dim), kwargs.get("descending", descending)
        return x, canonicalize_dim(x.dim(), dim), bool(descending)

    def plan(self, x, dim, descending):
        """The [L, D] tile of a row of the last axis padded to n on L = min(lanes, n) lanes: the whole row, which one
        kernel then sorts as XLA does, or a block of it where that is over BLOCK_COLUMNS or the scratchpad, sorted and
        merged. D is not offered as configs (the launches depend on it); a declined row falls back to aten ops."""
        if x.dtype not in _KEYS:
            return Decline(f"{x.dtype} is not a key the kernel orders")
        if x.dim() == 0 or x.numel() == 0:
            return Decline("an empty or 0-d input")
        if dim != x.dim() - 1:
            return Decline(f"dim {dim} is not the last of {x.dim()}")
        n = next_power_of_2(x.shape[-1])
        lanes = min(int(config.CONFIG_MACHINE.vector_lanes), n)
        d = min(n // lanes, BLOCK_COLUMNS)
        while d > 1 and not fits_scratchpad(_tiles(lanes, d)):
            d //= 2
        if not fits_scratchpad(_tiles(lanes, d)):
            return Decline(f"a row of {x.shape[-1]} overruns the scratchpad budget")
        return {"L": lanes, "D": d, "LOG": n.bit_length() - 1, "N": n}

    def impl(self, plan, x, dim, descending, index=torch.int64):
        """aten.sort's results; `index`: the dtype of the places the kernels read and move, which topk takes in 32 bits as
        XLA's sort for it does. The kernels' tensors of 64 bits are their two halves."""
        pair = lambda t: HALVES(t) if t.dtype == torch.int64 else (t, None)
        empty = lambda t: t if t is None else torch.empty(x.shape, dtype=t.dtype, device=x.device)
        whole = lambda t: t[0] if t[1] is None else JOINED(*t)
        e = int(x.shape[-1])
        rows, lanes, d, n = x.numel() // e, plan["L"], plan["D"], plan["N"]
        one = rows == 1
        launch = lambda kernel: wrap_triton(_ONE_ROW[kernel] if one else kernel)
        flt = x.dtype == torch.float32
        keys, at = pair(x.contiguous()), pair(places(x, index))
        v, i = (tuple(map(empty, t)) for t in (keys, at))
        if lanes * d == n:
            launch(_sort_kernel)[(rows, 1, 1)](
                *keys, *at, *v, *i, e, lanes, d, plan["LOG"], descending, flt, one)
            return whole(v), whole(i)
        block = lanes * d
        log_b = block.bit_length() - 1
        k = torch.empty((rows * n,), dtype=torch.int64 if x.dtype == torch.int64 else torch.int32, device=x.device)
        j = torch.empty((rows * n,), dtype=torch.int32, device=x.device)
        launch(_sort_blocks)[(rows, n // block, 1)](
            *keys, at[0], k, j, e, n, lanes, d, log_b, descending, flt, one)
        for s in range(log_b + 1, plan["LOG"] + 1):
            for far in range(s - 1, log_b - 1, -1):
                launch(_merge_far)[(rows, n // (2 * block), 1)](k, j, n, s, 1 << (far - log_b), lanes, d, one)
            launch(_merge_near)[(rows, n // block, 1)](
                k, j, *v, *i, e, n, s, lanes, d, log_b, descending, flt, s == plan["LOG"], one)
        return whole(v), whole(i)

    def words(self, plan, w):
        """The rows of the int32 `w`, words that hold their places, in descending order; of rows of one tile."""
        e, rows = int(w.shape[-1]), w.numel() // w.shape[-1]
        kernel, out = _ONE_ROW[_sort_words_kernel] if rows == 1 else _sort_words_kernel, torch.empty_like(w)
        wrap_triton(kernel)[(rows, 1, 1)](w.contiguous(), out, e, plan["L"], plan["D"], plan["LOG"], rows == 1)
        return out

    def npu_fallback(self, x, dim, descending):
        return _network(x, dim, descending)


SORT = Sort()


def places(x, dtype):
    """The place of each element of `x` in its row, a tensor XLA's sort reads and moves with the keys."""
    return torch.arange(x.shape[-1], dtype=dtype, device=x.device).expand(x.shape).contiguous()


@triton.jit
def _keys(x_ptr, xh_ptr, at, live, DESCENDING: tl.constexpr, FLOAT: tl.constexpr):
    """The int32 words, the high one first, of the ordered keys at `at` (float bits made ordered, flipped when
    descending), the largest past the row's end: a key equal to it has the lower index."""
    if FLOAT:
        got = tl.load(x_ptr + at, mask=live, other=0.0)
        bits = tl.where(got != got, 0x7FC00000, tl.where(got == 0, 0, got.to(tl.int32, bitcast=True)))
        key = bits ^ ((bits >> 31) & 0x7FFFFFFF)
        return (tl.where(live, ~key if DESCENDING else key, 0x7FFFFFFF),)
    last = 0x80000000 if DESCENDING else 0x7FFFFFFF
    high = tl.load((x_ptr if xh_ptr is None else xh_ptr) + at, mask=live, other=last).to(tl.int32, bitcast=True)
    if xh_ptr is None:
        return (~high if DESCENDING else high,)
    low = tl.load(x_ptr + at, mask=live, other=0 if DESCENDING else 0xFFFFFFFF).to(tl.int32, bitcast=True)
    return (~high, ~low) if DESCENDING else (high, low)


@triton.jit
def _words(key):
    """The int32 words of `key`, the high one first."""
    if key.dtype == tl.int64:
        return (key >> 32).to(tl.int32), key.to(tl.int32)
    else:
        return (key,)


@triton.jit
def _joined(words):
    """The key of _words."""
    if len(words) == 2:
        return (words[0].to(tl.int64) << 32) | words[1].to(tl.uint32, bitcast=True).to(tl.int64)
    else:
        return words[0]


@triton.jit
def _precedes(words, i, others, ip):
    """Whether key `words` of index `i` goes before key `others` of `ip`."""
    less = i < ip
    if len(words) == 2:
        lo, lp = words[1].to(tl.uint32, bitcast=True), others[1].to(tl.uint32, bitcast=True)
        less = (lo < lp) | ((lo == lp) & less)
    return (words[0] < others[0]) | ((words[0] == others[0]) & less)


@triton.jit
def _places(at_ptr, at, live):
    """The places in the row at `at`, one above all others past the row's end."""
    return tl.load(at_ptr + at, mask=live, other=0x7FFFFFFF).to(tl.int32)


@triton.jit
def _store_sorted(v_ptr, vh_ptr, i_ptr, ih_ptr, at, live, words, i, high, DESCENDING: tl.constexpr,
                  FLOAT: tl.constexpr):
    """The keys back as the input's values, and the indices, of 64 bits with their upper halves `high`, where `live`."""
    for n in tl.static_range(len(words)):
        word = words[n]
        if DESCENDING:
            word = ~word
        if FLOAT:
            word = (word ^ ((word >> 31) & 0x7FFFFFFF)).to(tl.float32, bitcast=True)
        if n == len(words) - 1:
            tl.store(v_ptr + at, word.to(v_ptr.dtype.element_ty), mask=live)
        else:
            tl.store(vh_ptr + at, word.to(vh_ptr.dtype.element_ty), mask=live)
    tl.store(i_ptr + at, i.to(i_ptr.dtype.element_ty), mask=live)
    if ih_ptr is not None:
        tl.store(ih_ptr + at, high[0], mask=live)


@triton.jit
def _exchange(words, i, moved, lane, reg, pos, up, STEP: tl.constexpr, L: tl.constexpr, D: tl.constexpr):
    """One compare-exchange of the network at distance STEP inside the [L, D] tile; `up` where the
    pair is put in ascending order; `moved` goes with the index."""
    if STEP < L:
        at = tl.broadcast_to(lane ^ STEP, (L, D))
        AXIS: tl.constexpr = 0
    else:
        at = tl.broadcast_to(reg ^ (STEP // L), (L, D))
        AXIS: tl.constexpr = 1
    others, kept, carried = (), (), ()
    for n in tl.static_range(len(words)):
        others = others + (tl.gather(words[n], at, AXIS),)
    ip = tl.gather(i, at, AXIS)
    lower = (pos & STEP) == 0
    take = (_precedes(words, i, others, ip) == lower) == up
    for n in tl.static_range(len(words)):
        kept = kept + (tl.where(take, words[n], others[n]),)
    for n in tl.static_range(len(moved)):
        carried = carried + (tl.where(take, moved[n], tl.gather(moved[n], at, AXIS)),)
    return kept, tl.where(take, i, ip), carried


@triton.jit
def _sort_kernel(x_ptr, xh_ptr, at_ptr, ah_ptr, v_ptr, vh_ptr, i_ptr, ih_ptr, E: tl.constexpr, L: tl.constexpr,
                 D: tl.constexpr, LOG: tl.constexpr, DESCENDING: tl.constexpr, FLOAT: tl.constexpr,
                 ONE_ROW: tl.constexpr):
    row = 0 if ONE_ROW else tl.program_id(0)
    lane = tl.arange(0, L)[:, None]
    reg = tl.arange(0, D)[None, :]
    pos = reg * L + lane
    live = pos < E
    words = _keys(x_ptr, xh_ptr, row * E + pos, live, DESCENDING, FLOAT)
    i, high = _places(at_ptr, row * E + pos, live), ()
    if ah_ptr is not None:
        high = (tl.load(ah_ptr + row * E + pos, mask=live, other=0),)
    for s in tl.static_range(1, LOG + 1):
        up = (pos & (1 << s)) == 0
        for j in tl.static_range(s):
            words, i, high = _exchange(words, i, high, lane, reg, pos, up, 1 << (s - 1 - j), L, D)
    _store_sorted(v_ptr, vh_ptr, i_ptr, ih_ptr, row * E + pos, live, words, i, high, DESCENDING, FLOAT)


@triton.jit
def _sort_words_kernel(w_ptr, o_ptr, E: tl.constexpr, L: tl.constexpr, D: tl.constexpr, LOG: tl.constexpr,
                       ONE_ROW: tl.constexpr):
    """_sort_kernel's network on rows of int32 words that hold their places, the largest first."""
    row = 0 if ONE_ROW else tl.program_id(0)
    lane = tl.arange(0, L)[:, None]
    reg = tl.arange(0, D)[None, :]
    pos = reg * L + lane
    live = pos < E
    t = tl.load(w_ptr + row * E + pos, mask=live, other=-0x80000000)
    for s in tl.static_range(1, LOG + 1):
        for j in tl.static_range(s):
            if 1 << (s - 1 - j) < L:
                far = tl.gather(t, tl.broadcast_to(lane ^ (1 << (s - 1 - j)), (L, D)), 0)
            else:
                far = tl.gather(t, tl.broadcast_to(reg ^ ((1 << (s - 1 - j)) // L), (L, D)), 1)
            first = ((pos & (1 << (s - 1 - j))) == 0) == ((pos & (1 << s)) == 0)
            t = tl.where(first, tl.maximum(t, far), tl.minimum(t, far))
    tl.store(o_ptr + row * E + pos, t, mask=live)


@triton.jit
def _sort_blocks(x_ptr, xh_ptr, at_ptr, k_ptr, j_ptr, E: tl.constexpr, N, L: tl.constexpr, D: tl.constexpr,
                 LOGB: tl.constexpr, DESCENDING: tl.constexpr, FLOAT: tl.constexpr, ONE_ROW: tl.constexpr):
    """Each [L, D] block of a row sorted, ascending or descending by its place, as the network's
    first LOGB stages leave it: keys and indices into the row's scratch."""
    row = 0 if ONE_ROW else tl.program_id(0)
    lane = tl.arange(0, L)[:, None]
    reg = tl.arange(0, D)[None, :]
    pos = tl.program_id(1) * (L * D) + reg * L + lane
    live = pos < E
    words = _keys(x_ptr, xh_ptr, row * E + pos, live, DESCENDING, FLOAT)
    i = _places(at_ptr, row * E + pos, live)
    for s in tl.static_range(1, LOGB + 1):
        up = (pos & (1 << s)) == 0
        for j in tl.static_range(s):
            words, i, _ = _exchange(words, i, (), lane, reg, pos, up, 1 << (s - 1 - j), L, D)
    tl.store(k_ptr + row * N + pos, _joined(words))
    tl.store(j_ptr + row * N + pos, i)


@triton.jit
def _merge_far(k_ptr, j_ptr, N, S, FAR, L: tl.constexpr, D: tl.constexpr, ONE_ROW: tl.constexpr):
    """Stage S's compare-exchange FAR blocks apart: one block of the pairs' lower halves against
    the block FAR above it, element by element."""
    row = 0 if ONE_ROW else tl.program_id(0)
    pair = tl.program_id(1)
    block = (pair // FAR) * (2 * FAR) + pair % FAR
    t = tl.arange(0, D)[None, :] * L + tl.arange(0, L)[:, None]
    pos = block * (L * D) + t
    at = row * N + pos
    above = row * N + (block + FAR) * (L * D) + t
    k = tl.load(k_ptr + at)
    kp = tl.load(k_ptr + above)
    i = tl.load(j_ptr + at)
    ip = tl.load(j_ptr + above)
    take = _precedes(_words(k), i, _words(kp), ip) == ((pos & (1 << S)) == 0)
    tl.store(k_ptr + at, tl.where(take, k, kp))
    tl.store(k_ptr + above, tl.where(take, kp, k))
    tl.store(j_ptr + at, tl.where(take, i, ip))
    tl.store(j_ptr + above, tl.where(take, ip, i))


@triton.jit
def _merge_near(k_ptr, j_ptr, v_ptr, vh_ptr, i_ptr, ih_ptr, E: tl.constexpr, N, S, L: tl.constexpr,
                D: tl.constexpr, LOGB: tl.constexpr, DESCENDING: tl.constexpr, FLOAT: tl.constexpr,
                FINAL: tl.constexpr, ONE_ROW: tl.constexpr):
    """Stage S's compare-exchanges inside each block, below distance L * D; FINAL writes the
    sorted values and indices, else the keys and indices go back to the scratch."""
    row = 0 if ONE_ROW else tl.program_id(0)
    lane = tl.arange(0, L)[:, None]
    reg = tl.arange(0, D)[None, :]
    pos = tl.program_id(1) * (L * D) + reg * L + lane
    words = _words(tl.load(k_ptr + row * N + pos))
    i = tl.load(j_ptr + row * N + pos)
    up = (pos & (1 << S)) == 0
    for j in tl.static_range(LOGB):
        words, i, _ = _exchange(words, i, (), lane, reg, pos, up, 1 << (LOGB - 1 - j), L, D)
    if FINAL:
        _store_sorted(v_ptr, vh_ptr, i_ptr, ih_ptr, row * E + pos, pos < E, words, i, (0,), DESCENDING, FLOAT)
    else:
        tl.store(k_ptr + row * N + pos, _joined(words))
        tl.store(j_ptr + row * N + pos, i)


_sort_kernel.sorts = True


def _of_one_row(kernel, *args):
    """`kernel` for tensors of one row, whose tiles start in lane 0: it takes `args` from the scratchpad."""
    sorts, kernel = getattr(kernel, "sorts", False), triton.jit(kernel.fn)
    kernel.scratchpad_args, kernel.sorts = args, sorts
    return kernel


_ONE_ROW = {
    _sort_kernel: _of_one_row(_sort_kernel, "x_ptr", "xh_ptr", "at_ptr", "ah_ptr", "v_ptr", "vh_ptr", "i_ptr",
                              "ih_ptr"),
    _sort_words_kernel: _of_one_row(_sort_words_kernel, "w_ptr", "o_ptr"),
    _sort_blocks: _of_one_row(_sort_blocks, "x_ptr", "xh_ptr", "at_ptr", "k_ptr", "j_ptr"),
    _merge_far: _of_one_row(_merge_far, "k_ptr", "j_ptr"),
    _merge_near: _of_one_row(_merge_near, "k_ptr", "j_ptr", "v_ptr", "vh_ptr", "i_ptr", "ih_ptr"),
}


def _tiles(lanes, d):
    """One program's tiles: the int64 key, four words and their partners, a step's masks, the index."""
    return [(lanes, d, 8)] + [(lanes, d, 4)] * 10 + [(lanes, d, 8)]


def _network(x, dim, descending):
    """The kernel's network as aten ops along `dim`: (values, int64 indices), equal keys in their order."""
    if x.dim() == 0:
        v, i = _network(x.view(1), 0, descending)
        return v.view(()), i.view(())
    if x.shape[dim] == 0:
        return x.clone(), torch.empty(x.shape, dtype=torch.int64, device=x.device)
    t = x.movedim(dim, -1)
    e = int(t.shape[-1])
    n = next_power_of_2(e)
    if t.is_floating_point():
        f = t.double() if t.element_size() == 8 else t.float()
        f = torch.where(f == 0, torch.zeros_like(f), f)
        bits = torch.where(f.isnan(), torch.full_like(f, float("nan")), f)
        bits = bits.view(torch.int64 if f.element_size() == 8 else torch.int32)
        key = (bits ^ ((bits >> (8 * f.element_size() - 1)) & torch.iinfo(bits.dtype).max)).to(torch.int64)
    else:
        key = t.to(torch.int64)
    if descending:
        key = ~key
    key = torch.cat([key, key.new_full((*key.shape[:-1], n - e), torch.iinfo(torch.int64).max)], -1)
    pos = torch.arange(n, device=x.device).expand(key.shape)
    idx = pos
    for s in range(1, n.bit_length()):
        for j in range(s):
            partner = pos ^ (1 << (s - 1 - j))
            kp, ip = key.gather(-1, partner), idx.gather(-1, partner)
            less = (key < kp) | ((key == kp) & (idx < ip))
            take = (less == ((pos & (1 << (s - 1 - j))) == 0)) == ((pos & (1 << s)) == 0)
            key, idx = torch.where(take, key, kp), torch.where(take, idx, ip)
    idx = idx[..., :e]
    return t.gather(-1, idx).movedim(-1, dim), idx.movedim(-1, dim)
