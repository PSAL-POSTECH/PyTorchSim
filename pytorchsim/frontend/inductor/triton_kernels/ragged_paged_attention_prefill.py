"""torchsim::rpa_prefill, a prompt's step of vLLM TPU's ragged paged attention v3 (tpu-inference kernels/
ragged_paged_attention/v3, its mixed case) from an empty cache: every query block over the KV blocks up to it, K and V
read from the step's own and written into their pages with the last one. Importing this module defines the op."""

import torch
import triton
import triton.language as tl
from triton.language.extra.pytorchsim import lane_layout, layout_constraint
from torch.library import wrap_triton
from torch._inductor.runtime.runtime_utils import is_power_of_2, next_power_of_2

from pytorchsim import config
from pytorchsim.frontend.inductor.lowering import NpuLowering, Decline
from pytorchsim.frontend.inductor.triton_kernels import fits_scratchpad


@torch.library.custom_op("torchsim::rpa_prefill", mutates_args=("kv_cache",))
def rpa_prefill(q: torch.Tensor, kv: torch.Tensor, kv_cache: torch.Tensor, kv_lens: torch.Tensor,
                page_indices: torch.Tensor, sm_scale: float) -> torch.Tensor:
    """The step as aten ops: kv put into each sequence's pages (in place), then causal attention in float32 over
    its first kv_len tokens, K at row 2h and V at 2h + 1; q's layout and dtype out."""
    N = kv_lens.shape[0]
    HKV, T, G, D = q.shape
    PS, L = kv_cache.shape[1], T // N
    pages = page_indices.view(N, -1)[:, :L // PS].reshape(-1).long()
    kv_cache.index_copy_(0, pages, kv.reshape(-1, PS, 2 * HKV, D))
    w = kv.view(N, L, 2 * HKV, D).float()
    s = torch.einsum("hnqgd,nkhd->nhgqk", q.view(HKV, N, L, G, D).float(), w[:, :, 0::2]) * sm_scale
    at = torch.arange(L, device=q.device)
    live = (at[None, :] <= at[:, None])[None] & (at[None, None, :] < kv_lens.long()[:, None, None])
    p = torch.softmax(s.masked_fill(~live[:, None, None], float("-inf")), dim=-1)
    return torch.einsum("nhgqk,nkhd->hnqgd", p, w[:, :, 1::2]).reshape(HKV, T, G, D).to(q.dtype)


@rpa_prefill.register_fake
def _rpa_prefill_fake(q, kv, kv_cache, kv_lens, page_indices, sm_scale):
    return torch.empty_like(q)


class RaggedPagedAttentionPrefill(NpuLowering):
    """Launched with v3's own blocks; a call it declines has no lowering on npu, so its compile stops."""

    name = "rpa_prefill"
    ops = (torch.ops.torchsim.rpa_prefill.default,)

    def plan(self, q, kv, kv_cache, kv_lens, page_indices, sm_scale):
        """v3's mixed blocks, declined where they do not divide the prompt or the page, or overrun the scratchpad
        budget."""
        why = _refuse(q, kv, kv_cache, kv_lens, page_indices)
        if why is not None:
            return why
        N = kv_lens.shape[0]
        HKV, T, G, D = q.shape
        PS, L = kv_cache.shape[1], T // N
        BQ, BQC, BKVC = _mixed_blocks(G, T, page_indices.numel() // N * PS, PS)
        if L % BQ or L % BKVC or BKVC % PS or not is_power_of_2(BKVC):
            return Decline(f"query blocks of {BQ} and KV blocks of {BKVC} over a prompt of {L}, pages of {PS}")
        lanes, GP = int(config.CONFIG_MACHINE.vector_lanes), next_power_of_2(G)
        if not fits_scratchpad(_tiles(GP, BQ, BQC, BKVC, D, HKV, lanes)):
            return Decline(f"query blocks of {BQ} and KV blocks of {BKVC} overrun the scratchpad budget")
        return {"GP": GP, "BQ": BQ, "BQC": BQC, "BKVC": BKVC, "LANES": lanes}

    def impl(self, plan, q, kv, kv_cache, kv_lens, page_indices, sm_scale):
        N = kv_lens.shape[0]
        HKV, T, G, D = q.shape
        o = torch.empty_like(q)
        wrap_triton(_rpa_prefill_kernel)[(N, 1, 1)](
            q, kv, kv_cache, kv_lens, page_indices, o, HKV, T, G, plan["GP"], D, T // N, kv_cache.shape[1],
            page_indices.numel() // N, plan["BQ"], plan["BQC"], plan["BKVC"], plan["LANES"], sm_scale)
        return o


RPA_PREFILL = RaggedPagedAttentionPrefill()


def _mixed_blocks(g, max_q, max_kv, page):
    """v3's get_default_block_sizes for the mixed case on v5 and v6, in tokens: the query block, the part of it one
    matmul takes, and the KV block one matmul takes."""
    def up(n):
        return -(-n // page) * page

    g, max_q = next_power_of_2(g), next_power_of_2(max_q)
    bq = max(1, min(1024 // g, max_q // 2))
    return bq, min(bq, max(1, min(512 // g, max_q))), up(min(512, up(max_kv // 2)))


def _refuse(q, kv, kv_cache, kv_lens, page_indices):
    """A Decline for what the kernel does not state: a dtype other than bf16, a layout other than [HKV, T, G, D],
    [T, 2 * HKV, D] and [pages, page, 2 * HKV, D], prompts of unequal length; None for a call it takes."""
    if not q.dtype == kv.dtype == kv_cache.dtype == torch.bfloat16:
        return Decline(f"q {q.dtype}, kv {kv.dtype}, cache {kv_cache.dtype}")
    if q.dim() != 4 or kv_cache.dim() != 4 or kv.shape != (q.shape[1], 2 * q.shape[0], q.shape[3]):
        return Decline(f"q {tuple(q.shape)}, kv {tuple(kv.shape)}, cache {tuple(kv_cache.shape)}")
    HKV, T, G, D = q.shape
    N = kv_lens.shape[0]
    if kv.shape[1:] != kv_cache.shape[2:] or not is_power_of_2(D):
        return Decline(f"cache {tuple(kv_cache.shape)} for q {tuple(q.shape)}")
    if T % N or page_indices.numel() % N or page_indices.numel() // N * kv_cache.shape[1] < T // N:
        return Decline(f"{T} tokens and {page_indices.numel()} page indices for {N} sequences")
    if not all(t.is_contiguous() for t in (q, kv, kv_cache, kv_lens, page_indices)):
        return Decline("a strided operand")
    return None


def _tiles(GP, BQ, BQC, BKVC, D, HKV, LANES):
    """One query block's tiles: every head's q, the next block's, accumulator and output, its max, sum and decay; every
    head's K, V and live V and the next KV block's; and for the two heads in flight at once, each one's f32 scores, mask
    and probabilities."""
    held = ([(BQC * GP, D, 2)] * 4 + [(BQC * GP, LANES, 2)] * 3) * (HKV * (BQ // BQC))
    return held + [(BKVC, D, 2)] * 5 * HKV + ([(BQC * GP, BKVC, 4)] * 4 + [(BKVC, D, 2)]) * 2


@triton.jit
def _rpa_queries(q_ptr, first, HKV: tl.constexpr, T: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
                 D: tl.constexpr, BQC: tl.constexpr, NC: tl.constexpr):
    """The query rows of the block at token `first`, piece by piece and head by head: GP a token, those past G zero."""
    r, rd = tl.arange(0, BQC * GP), tl.arange(0, D)
    qs = ()
    for c in tl.static_range(NC):
        for h in tl.static_range(HKV):
            if G == GP:
                at = (h * T + first + c * BQC) * G + r
                qs = qs + (tl.load(q_ptr + at[:, None] * D + rd[None, :]),)
            else:
                at, live = _rpa_heads_at(h * T + first + c * BQC, G, GP, D, BQC)
                qs = qs + (tl.reshape(tl.load(q_ptr + at, mask=live, other=0.0), (BQC * GP, D)),)
    return qs


@triton.jit
def _rpa_heads_at(token, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BQC: tl.constexpr):
    """The offsets (BQC, GP, D) of the heads of BQC tokens from `token` in a tensor of G heads a token, and which of
    them are there."""
    g = tl.arange(0, GP)[None, :, None]
    return ((token + tl.arange(0, BQC)[:, None, None]) * G + g) * D + tl.arange(0, D)[None, None, :], g < G


@triton.jit
def _rpa_empty(HKV: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BQC: tl.constexpr, NC: tl.constexpr,
               LANES: tl.constexpr):
    """A query block's state before its first KV block: (max, sum, accumulator) tuples. A row's max, sum and decay are
    LANES equal bf16 copies, as v3 keeps them."""
    ms, ls, accs = (), (), ()
    for i in tl.static_range(NC * HKV):
        ms = ms + (tl.full((BQC * GP, LANES), -1.0e30, dtype=tl.bfloat16),)
        ls = ls + (tl.zeros((BQC * GP, LANES), dtype=tl.bfloat16),)
        accs = accs + (tl.zeros((BQC * GP, D), dtype=tl.bfloat16),)
    return ms, ls, accs


@triton.jit
def _rpa_kv_block(kv_ptr, base, start, HKV: tl.constexpr, D: tl.constexpr, BKVC: tl.constexpr):
    """The KV block at token `start`: every head's (BKVC, D, 2) of K and V."""
    r2 = tl.arange(0, 2 * D)
    kvs = ()
    for h in tl.static_range(HKV):
        at = (base + start + tl.arange(0, BKVC))[:, None] * (2 * HKV) + 2 * h
        kvs = kvs + (tl.permute(tl.reshape(tl.load(kv_ptr + at * D + r2[None, :]), (BKVC, 2, D)), (0, 2, 1)),)
    return kvs


@triton.jit
def _rpa_write_block(c_ptr, pg, ks, vs, HKV: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
                     BKVC: tl.constexpr):
    """A KV block stored into its pages `pg`."""
    rd = tl.arange(0, D)
    slot = tl.reshape(pg[:, None] * PS + tl.arange(0, PS)[None, :], (BKVC,)) * (2 * HKV * D)
    for h in tl.static_range(HKV):
        tl.store(c_ptr + (slot[:, None] + (2 * h) * D + rd[None, :]), ks[h])
        tl.store(c_ptr + (slot[:, None] + (2 * h + 1) * D + rd[None, :]), vs[h])


@triton.jit
def _rpa_broadcast_minor(x, K: tl.constexpr):
    """v3's broadcast_minor: a row's equal copies in x as K columns, the first K of them or all of them repeated."""
    R: tl.constexpr = x.shape[0]
    W: tl.constexpr = x.shape[1]
    if K < W:
        x, _ = tl.split(tl.permute(tl.reshape(x, (R, 2, W // 2)), (0, 2, 1)))
        x = _rpa_broadcast_minor(x, K)
    elif K > W:
        x = tl.reshape(tl.broadcast_to(x[:, None, :], (R, K // W, W)), (R, K))
    return x


@triton.jit
def _rpa_accumulate(x, a, new):
    """v3's update of a sum over the KV blocks, in bf16: decay * x + new."""
    return _rpa_broadcast_minor(a, x.shape[1]) * x + new.to(tl.bfloat16)


@triton.jit
def _rpa_softmax(s, live, m, l, SCALE: tl.constexpr):
    """v3's step 1 after the scores: (p, max, sum, decay), all in bf16."""
    s = tl.where(live, s * SCALE, -1.0e30)
    m_new = tl.maximum(m, tl.max(s, axis=1, keep_dims=True)).to(tl.bfloat16)
    p = tl.exp(s - _rpa_broadcast_minor(m_new, s.shape[1]).to(tl.float32)).to(tl.bfloat16)
    a = tl.exp(m - m_new)
    l = _rpa_accumulate(l, a, tl.sum(p, axis=1, keep_dims=True))
    return p, m_new, l, a


@triton.jit
def _rpa_put1(t, at: tl.constexpr, x):
    """The tuple `t` with x in place of its entry at `at`."""
    out = ()
    for i in tl.static_range(len(t)):
        if i == at:
            out = out + (x,)
        else:
            out = out + (t[i],)
    return out


@triton.jit
def _rpa_attend(qs, ks, ws, ms, ls, accs, first, start, n, HKV: tl.constexpr, GP: tl.constexpr,
                BQC: tl.constexpr, NC: tl.constexpr, BKVC: tl.constexpr, SCALE: tl.constexpr):
    """v3's attention_loop: each head's scores, with the p @ V of the head before it issued beside them."""
    key = start + tl.arange(0, BKVC)
    kts, vs = (), ()
    for h in tl.static_range(HKV):
        kts = kts + (tl.trans(ks[h]),)
        vs = vs + (tl.where(key[:, None] < n, ws[h], 0.0),)
    lives = ()
    for c in tl.static_range(NC):
        row = first + c * BQC + tl.arange(0, BQC * GP) // GP
        lives = lives + ((row[:, None] >= key[None, :]) & (key[None, :] < n),)
    s = tl.dot(qs[0], kts[0], out_dtype=tl.float32)
    p, m, l, a = _rpa_softmax(s, lives[0], ms[0], ls[0], SCALE)
    ms, ls = _rpa_put1(ms, 0, m), _rpa_put1(ls, 0, l)
    for i in tl.static_range(1, NC * HKV):
        s = tl.dot(qs[i], kts[i % HKV], out_dtype=tl.float32)
        pv = tl.dot(p, vs[(i - 1) % HKV], out_dtype=tl.float32)
        p, m, l, a2 = _rpa_softmax(s, lives[i // HKV], ms[i], ls[i], SCALE)
        accs = _rpa_put1(accs, i - 1, _rpa_accumulate(accs[i - 1], a, pv))
        ms, ls = _rpa_put1(ms, i, m), _rpa_put1(ls, i, l)
        a = a2
    I: tl.constexpr = NC * HKV - 1
    pv = tl.dot(p, vs[HKV - 1], out_dtype=tl.float32)
    accs = _rpa_put1(accs, I, _rpa_accumulate(accs[I], a, pv))
    return ms, ls, accs


@triton.jit
def _rpa_put_block(o_ptr, first, ls, accs, HKV: tl.constexpr, T: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
                   D: tl.constexpr, BQC: tl.constexpr, NC: tl.constexpr):
    """The query block's output, accumulator over sum, stored at token `first`, a token's G heads alone."""
    r, rd = tl.arange(0, BQC * GP), tl.arange(0, D)
    for c in tl.static_range(NC):
        for h in tl.static_range(HKV):
            acc, l = accs[c * HKV + h].to(tl.float32), _rpa_broadcast_minor(ls[c * HKV + h], D).to(tl.float32)
            out = (acc / l).to(o_ptr.dtype.element_ty)
            if G == GP:
                at = (h * T + first + c * BQC) * G + r
                tl.store(o_ptr + at[:, None] * D + rd[None, :], out)
            else:
                at, live = _rpa_heads_at(h * T + first + c * BQC, G, GP, D, BQC)
                tl.store(o_ptr + at, tl.reshape(out, (BQC, GP, D)), mask=live)


@triton.jit
def _rpa_prefill_kernel(q_ptr, kv_ptr, c_ptr, lens_ptr, pages_ptr, o_ptr, HKV: tl.constexpr, T: tl.constexpr,
                        G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, L: tl.constexpr, PS: tl.constexpr,
                        PPS: tl.constexpr, BQ: tl.constexpr, BQC: tl.constexpr, BKVC: tl.constexpr,
                        LANES: tl.constexpr, SCALE: tl.constexpr):
    """Sequence pid's prompt of L tokens, its first kv_len live: v3's query blocks in order, each over the KV blocks up
    to it and both read one block ahead; the last one writes the prompt's K and V into the cache."""
    b = tl.program_id(0)
    n = tl.load(lens_ptr + b)
    NC: tl.constexpr = BQ // BQC
    LAST: tl.constexpr = L - BQ
    qs = _rpa_queries(q_ptr, b * L, HKV, T, G, GP, D, BQC, NC)
    kv0, ks, ws = _rpa_kv_block(kv_ptr, b * L, 0, HKV, D, BKVC), (), ()
    for h in tl.static_range(HKV):
        k0, w0 = tl.split(layout_constraint(kv0[h], lane_layout((1, 0, 2))))
        ks, ws = ks + (k0,), ws + (w0,)
    for first in range(0, LAST, BQ):
        ms, ls, accs = _rpa_empty(HKV, GP, D, BQC, NC, LANES)
        q_next = _rpa_queries(q_ptr, b * L + first + BQ, HKV, T, G, GP, D, BQC, NC)
        for start in range(0, first + BQ, BKVC):
            after = tl.where(start + BKVC < first + BQ, start + BKVC, 0)
            kvs, k_next, w_next = _rpa_kv_block(kv_ptr, b * L, after, HKV, D, BKVC), (), ()
            for h in tl.static_range(HKV):
                kb, wb = tl.split(layout_constraint(kvs[h], lane_layout((1, 0, 2))))
                k_next, w_next = k_next + (kb,), w_next + (wb,)
            ms, ls, accs = _rpa_attend(qs, ks, ws, ms, ls, accs, first, start, n, HKV, GP, BQC, NC, BKVC, SCALE)
            ks, ws = k_next, w_next
        _rpa_put_block(o_ptr, b * L + first, ls, accs, HKV, T, G, GP, D, BQC, NC)
        qs = q_next
    ml, ll, accl = _rpa_empty(HKV, GP, D, BQC, NC, LANES)
    for start in range(0, L, BKVC):
        pg = tl.load(pages_ptr + b * PPS + start // PS + tl.arange(0, BKVC // PS))
        after = tl.where(start + BKVC < L, start + BKVC, 0)
        kvs, k_next, w_next = _rpa_kv_block(kv_ptr, b * L, after, HKV, D, BKVC), (), ()
        for h in tl.static_range(HKV):
            kb, wb = tl.split(layout_constraint(kvs[h], lane_layout((1, 0, 2))))
            k_next, w_next = k_next + (kb,), w_next + (wb,)
        _rpa_write_block(c_ptr, pg, ks, ws, HKV, D, PS, BKVC)
        ml, ll, accl = _rpa_attend(qs, ks, ws, ml, ll, accl, LAST, start, n, HKV, GP, BQC, NC, BKVC, SCALE)
        ks, ws = k_next, w_next
    _rpa_put_block(o_ptr, b * L + LAST, ll, accl, HKV, T, G, GP, D, BQC, NC)
