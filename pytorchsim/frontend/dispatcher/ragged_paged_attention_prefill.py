"""torchsim::rpa_prefill, a prompt's step of vLLM TPU's ragged paged attention v3 (tpu-inference kernels/
ragged_paged_attention/v3, its mixed case) from an empty cache, on the tensors v3's prepare_inputs makes: every query
block over the KV blocks up to it, K and V read from the step's own and written into their pages with the last one."""

import torch
import triton
import triton.language as tl
from triton.language.extra.pytorchsim import lane_layout, layout_constraint
from torch.library import wrap_triton

from pytorchsim.frontend.dispatcher.custom_fused_kernel import (
    CustomFusedKernel, Decline, fits_scratchpad, next_pow2)

RPA_PREFILL = "torchsim::rpa_prefill"
RPA_PREFILL_SCHEMA = ("rpa_prefill(Tensor q, Tensor kv, Tensor(a!) kv_cache, Tensor kv_lens, "
                      "Tensor page_indices, float sm_scale) -> Tensor")


class RaggedPagedAttentionPrefill(CustomFusedKernel):
    name = "torchsim::rpa_prefill_fused"
    takes = (RPA_PREFILL,)
    mutates = ("kv_cache",)

    def kernels(self):
        return (_rpa_prefill_kernel,)

    def arguments(self, op, q, kv, kv_cache, kv_lens, page_indices, sm_scale):
        return q, kv, kv_cache, kv_lens, page_indices, float(sm_scale)

    def plan(self, q, kv, kv_cache, kv_lens, page_indices, sm_scale):
        """v3's mixed blocks (rpa_mixed_blocks), declined where they do not divide the prompt or the page, or
        overrun the scratchpad budget."""
        why = _refuse(q, kv, kv_cache, kv_lens, page_indices)
        if why is not None:
            return why
        N = kv_lens.shape[0]
        HKV, T, G, D = q.shape
        PS, L = kv_cache.shape[1], T // N
        BQ, _, BQC, BKVC = rpa_mixed_blocks(G, T, page_indices.numel() // N * PS, PS)
        BQC = min(BQC, BQ)
        if L % BQ or L % BKVC or BKVC % PS or BKVC & (BKVC - 1):
            return Decline(f"query blocks of {BQ} and KV blocks of {BKVC} over a prompt of {L}, pages of {PS}")
        if not fits_scratchpad(_tiles(G, BQ, BQC, BKVC, D, HKV)):
            return Decline(f"query blocks of {BQ} and KV blocks of {BKVC} overrun the scratchpad budget")
        return {"BQ": BQ, "BQC": BQC, "BKVC": BKVC}

    def launch(self, plan, q: torch.Tensor, kv: torch.Tensor, kv_cache: torch.Tensor, kv_lens: torch.Tensor,
               page_indices: torch.Tensor, sm_scale: float) -> torch.Tensor:
        N = kv_lens.shape[0]
        HKV, T, G, D = q.shape
        o = torch.empty_like(q)
        wrap_triton(_rpa_prefill_kernel)[(N, 1, 1)](
            q, kv, kv_cache, kv_lens, page_indices, o, HKV, T, G, D, T // N, kv_cache.shape[1],
            page_indices.numel() // N, plan["BQ"], plan["BQC"], plan["BKVC"], sm_scale)
        return o

    def fallback(self, q, kv, kv_cache, kv_lens, page_indices, sm_scale):
        return rpa_prefill_math(q, kv, kv_cache, kv_lens, page_indices, sm_scale)


RPA_PROMPT = RaggedPagedAttentionPrefill()

_lib = None


def install():
    """Define torchsim::rpa_prefill (its math everywhere but the npu), then register RPA_PROMPT as its npu kernel."""
    global _lib
    if _lib is None:
        _lib = torch.library.Library("torchsim", "FRAGMENT")
        _lib.define(RPA_PREFILL_SCHEMA)
        _lib.impl("rpa_prefill", rpa_prefill_math, "CompositeExplicitAutograd")
        torch.library.register_fake(RPA_PREFILL)(lambda q, *rest, **kw: torch.empty_like(q))
    RPA_PROMPT.install()


def rpa_mixed_blocks(g, max_q, max_kv, page):
    """v3's get_default_block_sizes for the mixed case on v5 and v6: (bq_sz, bkv_sz, bq_csz, bkv_csz) in tokens."""
    up = lambda n: -(-n // page) * page
    g, max_q = next_pow2(g), next_pow2(max_q)
    return (max(1, min(1024 // g, max_q // 2)), up(min(1024, max_kv)), max(1, min(512 // g, max_q)),
            up(min(512, up(max_kv // 2))))


def rpa_prefill_math(q, kv, kv_cache, kv_lens, page_indices, sm_scale):
    """The step as aten ops: kv put into each sequence's pages (in place), then causal attention in float32 over
    its first kv_len tokens, K at row 2h and V at 2h + 1; q's layout and dtype out."""
    N = kv_lens.shape[0]
    HKV, T, G, D = q.shape
    PS, L = kv_cache.shape[1], T // N
    pages = page_indices.view(N, -1)[:, :L // PS].reshape(-1).long()
    bits = torch.int16
    kv_cache.view(bits).index_copy_(0, pages, kv.reshape(-1, PS, 2 * HKV, D).view(bits))
    w = kv.view(N, L, 2 * HKV, D).float()
    s = torch.einsum("hnqgd,nkhd->nhgqk", q.view(HKV, N, L, G, D).float(), w[:, :, 0::2]) * sm_scale
    at = torch.arange(L, device=q.device)
    live = (at[None, :] <= at[:, None])[None] & (at[None, None, :] < kv_lens.long()[:, None, None])
    p = torch.softmax(s.masked_fill(~live[:, None, None], float("-inf")), dim=-1)
    return torch.einsum("nhgqk,nkhd->hnqgd", p, w[:, :, 1::2]).reshape(HKV, T, G, D).to(q.dtype)


def _refuse(q, kv, kv_cache, kv_lens, page_indices):
    """A Decline for what the kernel does not state: a dtype other than bf16, a layout other than [HKV, T, G, D],
    [T, 2 * HKV, D] and [pages, page, 2 * HKV, D], prompts of unequal length; None for a call it takes."""
    if not q.dtype == kv.dtype == kv_cache.dtype == torch.bfloat16:
        return Decline(f"q {q.dtype}, kv {kv.dtype}, cache {kv_cache.dtype}")
    if q.dim() != 4 or kv.dim() != 3 or kv_cache.dim() != 4 or kv.shape != (q.shape[1], 2 * q.shape[0], q.shape[3]):
        return Decline(f"q {tuple(q.shape)}, kv {tuple(kv.shape)}, cache {tuple(kv_cache.shape)}")
    HKV, T, G, D = q.shape
    N = kv_lens.shape[0]
    if kv.shape[1:] != kv_cache.shape[2:] or HKV % 2 or G & (G - 1) or D & (D - 1):
        return Decline(f"cache {tuple(kv_cache.shape)} for q {tuple(q.shape)}")
    if T % N or page_indices.numel() % N or page_indices.numel() // N * kv_cache.shape[1] < T // N:
        return Decline(f"{T} tokens and {page_indices.numel()} page indices for {N} sequences")
    if not all(t.is_contiguous() for t in (q, kv, kv_cache, kv_lens, page_indices)):
        return Decline("a strided operand")
    return None


def _tiles(G, BQ, BQC, BKVC, D, HKV):
    """One query block's tiles: every head's q, the next block's, accumulator and output; every head's K, V and live V
    and the next KV block's; and for the two heads in flight at once, each one's f32 scores, mask and probabilities."""
    held = [(BQC * G, D, 2)] * 4 * (HKV * (BQ // BQC))
    return held + [(BKVC, D, 2)] * 5 * HKV + ([(BQC * G, BKVC, 4)] * 4 + [(BKVC, D, 2)]) * 2


@triton.jit
def _rpa_queries(q_ptr, first, HKV: tl.constexpr, T: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                 BQC: tl.constexpr, NC: tl.constexpr):
    """The query rows of the block at token `first`, piece by piece and head by head."""
    r, rd = tl.arange(0, BQC * G), tl.arange(0, D)
    qs = ()
    for c in tl.static_range(NC):
        for h in tl.static_range(HKV):
            at = (h * T + first + c * BQC) * G + r
            qs = qs + (tl.load(q_ptr + at[:, None] * D + rd[None, :]),)
    return qs


@triton.jit
def _rpa_empty(HKV: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BQC: tl.constexpr, NC: tl.constexpr):
    """A query block's state before its first KV block: (max, sum, accumulator) tuples."""
    ms, ls, accs = (), (), ()
    for i in tl.static_range(NC * HKV):
        ms = ms + (tl.full((BQC * G,), -1.0e30, dtype=tl.bfloat16),)
        ls = ls + (tl.zeros((BQC * G,), dtype=tl.bfloat16),)
        accs = accs + (tl.zeros((BQC * G, D), dtype=tl.bfloat16),)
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
def _rpa_softmax(s, live, m, l, SCALE: tl.constexpr):
    """v3's step 1 after the scores: (p, max, sum, decay), the state in bf16."""
    s = tl.where(live, s * SCALE, -1.0e30)
    m_new = tl.maximum(m, tl.max(s, axis=1).to(tl.bfloat16)).to(tl.bfloat16)
    p = tl.exp(s - m_new[:, None].to(tl.float32))
    a = tl.exp(m.to(tl.float32) - m_new.to(tl.float32))
    l = (a * l.to(tl.float32) + tl.sum(p, axis=1)).to(tl.bfloat16)
    return p.to(tl.bfloat16), m_new, l, a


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
def _rpa_attend(qs, ks, ws, ms, ls, accs, first, start, n, HKV: tl.constexpr, G: tl.constexpr,
                BQC: tl.constexpr, NC: tl.constexpr, BKVC: tl.constexpr, SCALE: tl.constexpr):
    """v3's attention_loop: each head's scores, with the p @ V of the head before it issued beside them."""
    key = start + tl.arange(0, BKVC)
    kts, vs = (), ()
    for h in tl.static_range(HKV):
        kts = kts + (tl.trans(ks[h]),)
        vs = vs + (tl.where(key[:, None] < n, ws[h], 0.0),)
    lives = ()
    for c in tl.static_range(NC):
        row = first + c * BQC + tl.arange(0, BQC * G) // G
        lives = lives + ((row[:, None] >= key[None, :]) & (key[None, :] < n),)
    s = tl.dot(qs[0], kts[0], out_dtype=tl.float32)
    p, m, l, a = _rpa_softmax(s, lives[0], ms[0], ls[0], SCALE)
    ms, ls = _rpa_put1(ms, 0, m), _rpa_put1(ls, 0, l)
    for i in tl.static_range(1, NC * HKV):
        s = tl.dot(qs[i], kts[i % HKV], out_dtype=tl.float32)
        pv = tl.dot(p, vs[(i - 1) % HKV], out_dtype=tl.float32)
        p, m, l, a2 = _rpa_softmax(s, lives[i // HKV], ms[i], ls[i], SCALE)
        accs = _rpa_put1(accs, i - 1, (a[:, None] * accs[i - 1].to(tl.float32) + pv).to(tl.bfloat16))
        ms, ls = _rpa_put1(ms, i, m), _rpa_put1(ls, i, l)
        a = a2
    I: tl.constexpr = NC * HKV - 1
    pv = tl.dot(p, vs[HKV - 1], out_dtype=tl.float32)
    accs = _rpa_put1(accs, I, (a[:, None] * accs[I].to(tl.float32) + pv).to(tl.bfloat16))
    return ms, ls, accs


@triton.jit
def _rpa_put_block(o_ptr, first, ls, accs, HKV: tl.constexpr, T: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                   BQC: tl.constexpr, NC: tl.constexpr):
    """The query block's output, accumulator over sum, stored at token `first`."""
    r, rd = tl.arange(0, BQC * G), tl.arange(0, D)
    for c in tl.static_range(NC):
        for h in tl.static_range(HKV):
            at = (h * T + first + c * BQC) * G + r
            acc, l = accs[c * HKV + h].to(tl.float32), ls[c * HKV + h].to(tl.float32)
            tl.store(o_ptr + at[:, None] * D + rd[None, :], (acc / l[:, None]).to(o_ptr.dtype.element_ty))


@triton.jit
def _rpa_prefill_kernel(q_ptr, kv_ptr, c_ptr, lens_ptr, pages_ptr, o_ptr, HKV: tl.constexpr, T: tl.constexpr,
                        G: tl.constexpr, D: tl.constexpr, L: tl.constexpr, PS: tl.constexpr, PPS: tl.constexpr,
                        BQ: tl.constexpr, BQC: tl.constexpr, BKVC: tl.constexpr, SCALE: tl.constexpr):
    """Sequence pid's prompt of L tokens, its first kv_len live: v3's query blocks in order, each over the KV blocks up
    to it and both read one block ahead; the last one writes the prompt's K and V into the cache (lens and pages
    prefetched)."""
    b = tl.program_id(0)
    n = tl.load(lens_ptr + b)
    NC: tl.constexpr = BQ // BQC
    LAST: tl.constexpr = L - BQ
    qs = _rpa_queries(q_ptr, b * L, HKV, T, G, D, BQC, NC)
    kv0, ks, ws = _rpa_kv_block(kv_ptr, b * L, 0, HKV, D, BKVC), (), ()
    for h in tl.static_range(HKV):
        k0, w0 = tl.split(layout_constraint(kv0[h], lane_layout(1, 3, (0, 2))))
        ks, ws = ks + (k0,), ws + (w0,)
    for first in range(0, LAST, BQ):
        ms, ls, accs = _rpa_empty(HKV, G, D, BQC, NC)
        q_next = _rpa_queries(q_ptr, b * L + first + BQ, HKV, T, G, D, BQC, NC)
        for start in range(0, first + BQ, BKVC):
            after = tl.where(start + BKVC < first + BQ, start + BKVC, 0)
            kvs, k_next, w_next = _rpa_kv_block(kv_ptr, b * L, after, HKV, D, BKVC), (), ()
            for h in tl.static_range(HKV):
                kb, wb = tl.split(layout_constraint(kvs[h], lane_layout(1, 3, (0, 2))))
                k_next, w_next = k_next + (kb,), w_next + (wb,)
            ms, ls, accs = _rpa_attend(qs, ks, ws, ms, ls, accs, first, start, n, HKV, G, BQC, NC, BKVC, SCALE)
            ks, ws = k_next, w_next
        _rpa_put_block(o_ptr, b * L + first, ls, accs, HKV, T, G, D, BQC, NC)
        qs = q_next
    ml, ll, accl = _rpa_empty(HKV, G, D, BQC, NC)
    for start in range(0, L, BKVC):
        pg = tl.load(pages_ptr + b * PPS + start // PS + tl.arange(0, BKVC // PS))
        after = tl.where(start + BKVC < L, start + BKVC, 0)
        kvs, k_next, w_next = _rpa_kv_block(kv_ptr, b * L, after, HKV, D, BKVC), (), ()
        for h in tl.static_range(HKV):
            kb, wb = tl.split(layout_constraint(kvs[h], lane_layout(1, 3, (0, 2))))
            k_next, w_next = k_next + (kb,), w_next + (wb,)
        _rpa_write_block(c_ptr, pg, ks, ws, HKV, D, PS, BKVC)
        ml, ll, accl = _rpa_attend(qs, ks, ws, ml, ll, accl, LAST, start, n, HKV, G, BQC, NC, BKVC, SCALE)
        ks, ws = k_next, w_next
    _rpa_put_block(o_ptr, b * L + LAST, ll, accl, HKV, T, G, D, BQC, NC)


_rpa_prefill_kernel.pytorchsim_prefetch = ("lens_ptr", "pages_ptr")
