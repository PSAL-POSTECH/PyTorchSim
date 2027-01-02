"""topk on the npu, as XLA picks it for the v6e: a power-of-two row of at least two chunks (2 x lanes) by a network
that keeps the first KP of each word's registers, then of the register's words; any other row sorted whole. A program
takes a row a lane, one alone or a long one lies across the lanes; the index is int32, widened by its readers. A row of
bfloat16 sorted whole is one of 32-bit words, the value above the index."""

import torch
import triton
import triton.language as tl
from torch.library import wrap_triton
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._prims_common import canonicalize_dim
from triton.language.extra import pytorchsim as pytorchsim_extra

from pytorchsim import config
from pytorchsim.frontend.inductor.triton_kernels import fits_scratchpad
from pytorchsim.frontend.inductor.lowering import NpuLowering, Decline
from pytorchsim.frontend.inductor.triton_kernels.sort import SORT, places

_lib = torch.library.Library("torchsim", "FRAGMENT")
_lib.define("topk_rows(Tensor self, int k, int dim, bool largest) -> (Tensor, Tensor)",
            tags=torch.Tag.pt2_compliant_tag)


def _topk_rows(x, k, dim, largest):
    values, at = x.topk(k, dim, largest)
    return values, at.to(torch.int32)


torch.library.impl("torchsim::topk_rows", "CompositeExplicitAutograd", lib=_lib)(_topk_rows)
torch.library.register_fake("torchsim::topk_rows", lib=_lib)(_topk_rows)

TOPK_ROWS = torch.ops.torchsim.topk_rows.default
"""aten.topk with the places in 32 bits, as XLA has them: assign_layouts.py puts it in place of aten.topk."""


class TopK(NpuLowering):
    name = "topk"
    ops = (torch.ops.aten.topk.default, TOPK_ROWS)

    def arguments(self, op, x, k, dim=-1, largest=True, sorted=True):
        """A non-negative dim; the values are always sorted."""
        return x, int(k), canonicalize_dim(x.dim(), dim), bool(largest)

    def outputs(self, op, result, *args):
        """The values, and the places in the integers `op` returns."""
        values, at = result
        return values, at.to(torch.int32 if op is TOPK_ROWS else torch.int64)

    def plan(self, x, k, dim, largest):
        """{form: its kernel's blocks}: "prefix", "whole", "row" for one row alone or a long one, sort's kernel, or "one"
        for a row of one element, which takes none."""
        if not x.is_floating_point() or x.dtype.itemsize > 4:
            return Decline(f"{x.dtype} is no floating dtype of 32 bits or fewer")
        if x.dim() == 0 or x.numel() == 0 or k == 0:
            return Decline("an empty or 0-d input, or none to take")
        if dim != x.dim() - 1:
            return Decline(f"dim {dim} is not the last of {x.dim()}")
        if x.shape[-1] == 1:
            return {"one": {}}
        machine = config.CONFIG_MACHINE
        lanes, words, e = int(machine.vector_lanes), int(machine.vlen_bits) // 32, int(x.shape[-1])
        kp, ep = next_power_of_2(k), max(next_power_of_2(e), words)
        prefix = e == ep and 2 * lanes <= e <= 4 * lanes and k <= 2 * words
        if ep > 4 * lanes or (x.numel() == e and not prefix):
            plan = SORT.plan(x.to(torch.float32), dim, largest)
            return plan if isinstance(plan, Decline) else {"row": plan}
        if not fits_scratchpad([(lanes, ep, 4)] * 4):
            return Decline(f"a row of {ep} overruns the scratchpad budget")
        blocks = {"XBLOCK": lanes, "EP": ep}
        if prefix:
            return {"prefix": {**blocks, "KP": kp, "LOG": kp.bit_length() - 1,
                               "LOG_PARTS": (ep // (kp * words)).bit_length() - 1, "LOG_WORDS": words.bit_length() - 1}}
        return {"whole": {**blocks, "WORDS": words, "LOG": ep.bit_length() - 1, "LOG_WORDS": words.bit_length() - 1}}

    def impl(self, plan, x, k, dim, largest):
        (form, blocks), = plan.items()
        if form == "one":
            return x.clone(), torch.zeros(x.shape, dtype=torch.int32, device=x.device)
        if form == "row" and x.dtype == torch.bfloat16 and blocks["L"] * blocks["D"] == blocks["N"] <= 1 << 16:
            return _unpacked(SORT.words(blocks, _packed(x, largest))[..., :k], largest)
        if form == "row":
            v, i = SORT.impl(blocks, x.to(torch.float32), dim, largest, torch.int32)
            return v[..., :k].to(x.dtype), i[..., :k]
        E = int(x.shape[-1])
        rows = x.numel() // E
        if form == "whole" and x.dtype == torch.bfloat16:
            best = torch.empty(*x.shape[:-1], k, dtype=torch.int32, device=x.device)
            wrap_triton(_sort_words_kernel)[(triton.cdiv(rows, blocks["XBLOCK"]), 1, 1)](
                _packed(x, largest), best, E, K=k, ROWS=rows, **blocks)
            return _unpacked(best, largest)
        v = torch.empty(*x.shape[:-1], k, dtype=x.dtype, device=x.device)
        i = torch.empty(*x.shape[:-1], k, dtype=torch.int32, device=x.device)
        kernel, read = _prefix_kernel, (x.contiguous(),)
        if form == "whole":
            kernel, read = _sort_kernel, (*read, places(x, torch.int32))
        wrap_triton(kernel)[(triton.cdiv(rows, blocks["XBLOCK"]), 1, 1)](
            *read, v, i, E, K=k, ROWS=rows, LARGEST=largest, **blocks)
        return v, i

    def npu_fallback(self, x, k, dim, largest):
        return _rounds(x, k, dim, largest)


TOPK = TopK()


def _packed(x, largest):
    """Words in the order topk takes the rows of the bfloat16 `x`: a value's ordered bits, below them its index's
    complement, so that of equal values the first is above."""
    bits = x.to(torch.float32).view(torch.int32)
    keys = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    return ((keys if largest else ~keys) | 0xFFFF) ^ torch.arange(x.shape[-1], dtype=torch.int32, device=x.device)


def _unpacked(words, largest):
    """The bfloat16 values and the int32 indices of `_packed`'s words."""
    keys = words if largest else ~words
    bits = (keys ^ ((keys >> 31) & 0x7FFFFFFF)) & -0x10000
    return bits.view(torch.float32).to(torch.bfloat16), (words ^ 0xFFFF) & 0xFFFF


@triton.jit
def _exchange(ka, ia, kb, ib):
    """(key, index) a and b, the one that comes first in the order before the other."""
    first = (ka > kb) | ((ka == kb) & (ia < ib))
    return tl.maximum(ka, kb), tl.where(first, ia, ib), tl.minimum(ka, kb), tl.where(first, ib, ia)


@triton.jit
def _exchange_at(t, a: tl.constexpr, b: tl.constexpr, N: tl.constexpr):
    """`t`, N keys and their N indices, with the pairs at a and b exchanged, the first to a."""
    ka, ia, kb, ib = _exchange(t[a], t[N + a], t[b], t[N + b])
    t = t[:a] + (ka,) + t[a + 1:N + a] + (ia,) + t[N + a + 1:]
    return t[:b] + (kb,) + t[b + 1:N + b] + (ib,) + t[N + b + 1:]


@triton.jit
def _sort(t, N: tl.constexpr, LOG: tl.constexpr):
    """N = 2^LOG keys and their indices in order: Batcher's odd-even merge sort, 63 exchanges of 16."""
    for lp in tl.static_range(LOG):
        for lk in tl.static_range(lp, -1, -1):
            for j in tl.static_range((1 << lk) % (1 << lp), N - (1 << lk), 2 << lk):
                for i in tl.static_range(1 << lk):
                    if i + j + (1 << lk) < N and (i + j) >> (lp + 1) == (i + j + (1 << lk)) >> (lp + 1):
                        t = _exchange_at(t, i + j, i + j + (1 << lk), N)
    return t


@triton.jit
def _merge(s, t, N: tl.constexpr, LOG: tl.constexpr):
    """The first N of two orders of N: each against the other's from its end, then a bitonic merge."""
    keys, idxs = (), ()
    for n in tl.static_range(N):
        k, i, _, _ = _exchange(s[n], s[N + n], t[N - 1 - n], t[2 * N - 1 - n])
        keys, idxs = keys + (k,), idxs + (i,)
    t = keys + idxs
    for l in tl.static_range(LOG - 1, -1, -1):
        for n in tl.static_range(N):
            if (n >> l) % 2 == 0:
                t = _exchange_at(t, n, n + (1 << l), N)
    return t


@triton.jit
def _halves(x):
    """The halves of a [rows, columns] tile along its columns."""
    return tl.split(tl.permute(tl.reshape(x, (x.shape[0], 2, x.shape[1] // 2)), (0, 2, 1)))


@triton.jit
def _registers(x, LOG: tl.constexpr):
    """The 2^LOG parts of a [rows, columns] tile along its columns, a tile each."""
    t = (x,)
    for l in tl.static_range(LOG):
        half = ()
        for n in tl.static_range(1 << l):
            a, b = _halves(t[n])
            half = half + (a, b)
        t = half
    return t


@triton.jit
def _prefix_kernel(x_ptr, v_ptr, i_ptr, E: tl.constexpr, EP: tl.constexpr, K: tl.constexpr,
                   KP: tl.constexpr, LOG: tl.constexpr, LOG_PARTS: tl.constexpr, LOG_WORDS: tl.constexpr,
                   ROWS: tl.constexpr, XBLOCK: tl.constexpr, LARGEST: tl.constexpr):
    PARTS: tl.constexpr = 1 << LOG_PARTS
    r = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:, None]
    c = tl.arange(0, EP)[None, :]
    live = r < ROWS
    x = tl.load(x_ptr + r * E + c, mask=live & (c < E), other=float("-inf") if LARGEST else float("inf"))
    x = pytorchsim_extra.layout_constraint(x.to(tl.float32), pytorchsim_extra.lane_layout((1, 0)))
    x = pytorchsim_extra.layout_constraint(x, pytorchsim_extra.lane_layout((0, 1)))
    keys = x.to(tl.int32, bitcast=True)
    keys = keys ^ ((keys >> 31) & 0x7FFFFFFF)
    if not LARGEST:
        keys = ~keys
    keys = _registers(keys, LOG + LOG_PARTS)
    idxs = _registers(tl.broadcast_to(c, (XBLOCK, EP)), LOG + LOG_PARTS)
    parts = ()
    for p in tl.static_range(PARTS):
        parts = parts + (_sort(keys[p * KP:p * KP + KP] + idxs[p * KP:p * KP + KP], KP, LOG),)
    for l in tl.static_range(LOG_PARTS):
        half = ()
        for p in tl.static_range(PARTS >> (l + 1)):
            half = half + (_merge(parts[2 * p], parts[2 * p + 1], KP, LOG),)
        parts = half
    t = parts[0]
    for l in tl.static_range(LOG_WORDS):
        left, right = (), ()
        for n in tl.static_range(2 * KP):
            a, b = _halves(t[n])
            left, right = left + (a,), right + (b,)
        t = _merge(left, right, KP, LOG)
    vals = tl.zeros([XBLOCK, KP], dtype=tl.int32)
    at = tl.zeros([XBLOCK, KP], dtype=tl.int32)
    j = tl.arange(0, KP)[None, :]
    for n in tl.static_range(K):
        vals = tl.where(j == n, t[n], vals)
        at = tl.where(j == n, t[KP + n], at)
    if not LARGEST:
        vals = ~vals
    vals = (vals ^ ((vals >> 31) & 0x7FFFFFFF)).to(tl.float32, bitcast=True)
    out = live & (j < K)
    tl.store(v_ptr + r * K + j, vals.to(v_ptr.dtype.element_ty), mask=out)
    tl.store(i_ptr + r * K + j, at, mask=out)


_prefix_kernel.scratchpad_args = ("x_ptr", "v_ptr", "i_ptr")


@triton.jit
def _exchange_words(t, at, pos, n: tl.constexpr, s: tl.constexpr, j: tl.constexpr, N: tl.constexpr):
    """`t`, N keys and their N indices, with register n, the row's words `pos`, exchanged in merge s with its words
    `at`, 2^j away."""
    k, i = t[n], t[N + n]
    kp, ip = tl.gather(k, at, 1), tl.gather(i, at, 1)
    take = ((k > kp) | ((k == kp) & (i < ip))) == ((((pos >> j) ^ (pos >> (s + 1))) & 1) == 0)
    return t[:n] + (tl.where(take, k, kp),) + t[n + 1:N + n] + (tl.where(take, i, ip),) + t[N + n + 1:]


@triton.jit
def _sort_kernel(x_ptr, at_ptr, v_ptr, i_ptr, E: tl.constexpr, EP: tl.constexpr, K: tl.constexpr,
                 WORDS: tl.constexpr, LOG: tl.constexpr, LOG_WORDS: tl.constexpr, ROWS: tl.constexpr,
                 XBLOCK: tl.constexpr, LARGEST: tl.constexpr):
    """A row a lane, sorted whole with the places at_ptr holds by a bitonic network, LOG merges; its first K are
    stored, the last of their registers cut to the power of two that holds them."""
    N: tl.constexpr = EP // WORDS
    r = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:, None]
    c = tl.arange(0, EP)[None, :]
    live = r < ROWS
    x = tl.load(x_ptr + r * E + c, mask=live & (c < E), other=float("-inf") if LARGEST else float("inf"))
    x = pytorchsim_extra.layout_constraint(x.to(tl.float32), pytorchsim_extra.lane_layout((1, 0)))
    x = pytorchsim_extra.layout_constraint(x, pytorchsim_extra.lane_layout((0, 1)))
    k = x.to(tl.int32, bitcast=True)
    k = k ^ ((k >> 31) & 0x7FFFFFFF)
    if not LARGEST:
        k = ~k
    i = tl.load(at_ptr + r * E + c, mask=live & (c < E), other=0x7FFFFFFF)
    i = pytorchsim_extra.layout_constraint(i, pytorchsim_extra.lane_layout((1, 0)))
    i = pytorchsim_extra.layout_constraint(i, pytorchsim_extra.lane_layout((0, 1)))
    w = tl.arange(0, WORDS)[None, :]
    t = _registers(k, LOG - LOG_WORDS) + _registers(i, LOG - LOG_WORDS)
    for s in tl.static_range(LOG):
        for j in tl.static_range(s, -1, -1):
            at = tl.broadcast_to(w ^ (1 << j), (XBLOCK, WORDS))
            at = pytorchsim_extra.layout_constraint(at, pytorchsim_extra.lane_layout((0, 1)))
            for n in tl.static_range(N):
                if j < LOG_WORDS:
                    t = _exchange_words(t, at, n * WORDS + w, n, s, j, N)
                elif (n >> (j - LOG_WORDS)) % 2 == 0:
                    if (n >> (s + 1 - LOG_WORDS)) % 2 == 0:
                        t = _exchange_at(t, n, n + (1 << (j - LOG_WORDS)), N)
                    else:
                        t = _exchange_at(t, n + (1 << (j - LOG_WORDS)), n, N)
    for n in tl.static_range((K + WORDS - 1) // WORDS):
        k, i, c = t[n], t[N + n], w
        for l in tl.static_range(1, LOG_WORDS + 1):
            if K - n * WORDS <= WORDS >> l:
                k, _ = _halves(k)
                i, _ = _halves(i)
                c = tl.arange(0, WORDS >> l)[None, :]
        if not LARGEST:
            k = ~k
        vals = (k ^ ((k >> 31) & 0x7FFFFFFF)).to(tl.float32, bitcast=True)
        out = live & (n * WORDS + c < K)
        tl.store(v_ptr + r * K + n * WORDS + c, vals.to(v_ptr.dtype.element_ty), mask=out)
        tl.store(i_ptr + r * K + n * WORDS + c, i, mask=out)


_sort_kernel.scratchpad_args = ("x_ptr", "at_ptr", "v_ptr", "i_ptr")
_sort_kernel.sorts = True


@triton.jit
def _order_at(t, a: tl.constexpr, b: tl.constexpr, FIRST: tl.constexpr):
    """The registers `t` with the larger of each pair at a < b in a if FIRST, else in b."""
    high, low = tl.maximum(t[a], t[b]), tl.minimum(t[a], t[b])
    if FIRST:
        return t[:a] + (high,) + t[a + 1:b] + (low,) + t[b + 1:]
    return t[:a] + (low,) + t[a + 1:b] + (high,) + t[b + 1:]


@triton.jit
def _sort_words_kernel(x_ptr, w_ptr, E: tl.constexpr, EP: tl.constexpr, K: tl.constexpr, WORDS: tl.constexpr,
                       LOG: tl.constexpr, LOG_WORDS: tl.constexpr, ROWS: tl.constexpr, XBLOCK: tl.constexpr):
    """_sort_kernel's network on rows of single words, the largest first; the first K are stored."""
    N: tl.constexpr = EP // WORDS
    r = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:, None]
    c = tl.arange(0, EP)[None, :]
    live = r < ROWS
    x = tl.load(x_ptr + r * E + c, mask=live & (c < E), other=-0x80000000)
    x = pytorchsim_extra.layout_constraint(x, pytorchsim_extra.lane_layout((1, 0)))
    x = pytorchsim_extra.layout_constraint(x, pytorchsim_extra.lane_layout((0, 1)))
    w = tl.arange(0, WORDS)[None, :]
    t = _registers(x, LOG - LOG_WORDS)
    for s in tl.static_range(LOG):
        for j in tl.static_range(s, -1, -1):
            at = tl.broadcast_to(w ^ (1 << j), (XBLOCK, WORDS))
            at = pytorchsim_extra.layout_constraint(at, pytorchsim_extra.lane_layout((0, 1)))
            for n in tl.static_range(N):
                if j < LOG_WORDS:
                    pos = n * WORDS + w
                    far = tl.gather(t[n], at, 1)
                    first = (((pos >> j) ^ (pos >> (s + 1))) & 1) == 0
                    t = t[:n] + (tl.where(first, tl.maximum(t[n], far), tl.minimum(t[n], far)),) + t[n + 1:]
                elif (n >> (j - LOG_WORDS)) % 2 == 0:
                    t = _order_at(t, n, n + (1 << (j - LOG_WORDS)), (n >> (s + 1 - LOG_WORDS)) % 2 == 0)
    for n in tl.static_range((K + WORDS - 1) // WORDS):
        x, c = t[n], w
        for l in tl.static_range(1, LOG_WORDS + 1):
            if K - n * WORDS <= WORDS >> l:
                x, _ = _halves(x)
                c = tl.arange(0, WORDS >> l)[None, :]
        tl.store(w_ptr + r * K + n * WORDS + c, x, mask=live & (n * WORDS + c < K))


_sort_words_kernel.scratchpad_args = ("x_ptr", "w_ptr")


def _spent(dtype, largest):
    """The value a taken element is replaced with, so it cannot win again."""
    info = torch.finfo(dtype) if dtype.is_floating_point else torch.iinfo(dtype)
    return info.min if largest else info.max


def _rounds(x, k, dim, largest):
    """The kernel's rounds as aten ops: (values, int64 indices), the first index of each best."""
    if x.dim() == 0:
        v, i = _rounds(x.view(1), k, 0, largest)
        return v.view(x.shape[:0] if k else (0,)), i.view(x.shape[:0] if k else (0,))
    if k == 0:
        shape = [*x.shape[:dim], 0, *x.shape[dim + 1:]]
        return x.new_empty(shape), x.new_empty(shape, dtype=torch.int64)
    n = int(x.shape[dim])
    seat_t = torch.int32 if n < 2**31 else torch.int64
    shape = [1] * x.dim()
    shape[dim] = n
    ar = torch.arange(n, dtype=seat_t, device=x.device).view(shape)
    seat = ar.expand(x.shape)
    late = torch.full(x.shape, n, dtype=seat_t, device=x.device)
    gone = torch.full(x.shape, _spent(x.dtype, largest), dtype=x.dtype, device=x.device)
    work, vals, idxs = x, [], []
    for _ in range(k):
        best = work.amax(dim, keepdim=True) if largest else work.amin(dim, keepdim=True)
        where = torch.where(work == best, seat, late).amin(dim, keepdim=True)
        vals.append(best)
        idxs.append(where.to(torch.int64))
        work = torch.where(ar == where, gone, work)
    return torch.cat(vals, dim), torch.cat(idxs, dim)
