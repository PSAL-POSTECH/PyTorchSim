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
    """One query block's tiles: every head's q, f32 accumulators and output; a KV block's K and V of every head; and
    for the two heads computed at once, each one's f32 scores, mask and probabilities."""
    held = ([(BQC * G, D, 2)] * 2 + [(BQC * G, D, 4)]) * (HKV * (BQ // BQC))
    return held + [(BKVC, D, 2)] * 4 * HKV + ([(BQC * G, BKVC, 4)] * 4 + [(BKVC, D, 2)]) * 2


@triton.jit
def _rpa_put2(t, at: tl.constexpr, x, y):
    """The tuple `t` with x in place of its entry at `at` and y in place of the next."""
    out = ()
    for i in tl.static_range(len(t)):
        if i == at:
            out = out + (x,)
        elif i == at + 1:
            out = out + (y,)
        else:
            out = out + (t[i],)
    return out


@triton.jit
def _rpa_queries(q_ptr, first, HKV: tl.constexpr, T: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                 BQC: tl.constexpr, NC: tl.constexpr):
    """The query block at token `first`, piece by piece and head by head, with each one's empty state: (query rows,
    max, sum, accumulator) tuples."""
    r, rd = tl.arange(0, BQC * G), tl.arange(0, D)
    qs, ms, ls, accs = (), (), (), ()
    for c in tl.static_range(NC):
        for h in tl.static_range(HKV):
            at = (h * T + first + c * BQC) * G + r
            qs = qs + (tl.load(q_ptr + at[:, None] * D + rd[None, :]),)
            ms = ms + (tl.full((BQC * G,), -1.0e30, dtype=tl.float32),)
            ls = ls + (tl.zeros((BQC * G,), dtype=tl.float32),)
            accs = accs + (tl.zeros((BQC * G, D), dtype=tl.float32),)
    return qs, ms, ls, accs


@triton.jit
def _rpa_kv_block(kv_ptr, c_ptr, pages_ptr, base, table, start, HKV: tl.constexpr, D: tl.constexpr,
                  PS: tl.constexpr, BKVC: tl.constexpr, WRITE: tl.constexpr):
    """The KV block at token `start` read for every head and, where WRITE, stored into its pages: each head's
    (BKVC, D, 2) of K and V."""
    r2 = tl.arange(0, 2 * D)
    kvs = ()
    for h in tl.static_range(HKV):
        at = (base + start + tl.arange(0, BKVC))[:, None] * (2 * HKV) + 2 * h
        kvs = kvs + (tl.load(kv_ptr + at * D + r2[None, :]),)
    if WRITE:
        pg = tl.load(pages_ptr + table + start // PS + tl.arange(0, BKVC // PS))
        slot = tl.reshape(pg[:, None] * PS + tl.arange(0, PS)[None, :], (BKVC,)) * (2 * HKV * D)
        for h in tl.static_range(HKV):
            tl.store(c_ptr + (slot[:, None] + (2 * h) * D + r2[None, :]), kvs[h])
    out = ()
    for h in tl.static_range(HKV):
        out = out + (tl.permute(tl.reshape(kvs[h], (BKVC, 2, D)), (0, 2, 1)),)
    return out


@triton.jit
def _rpa_scores_causal(q, kb, row, key, n, SCALE: tl.constexpr):
    """A head's scores q @ K^T of one block, scaled, kept where the key is at or before the row and under n."""
    s = tl.dot(q, tl.trans(kb), out_dtype=tl.float32) * SCALE
    return tl.where((row[:, None] >= key[None, :]) & (key[None, :] < n), s, -1.0e30)


@triton.jit
def _rpa_pair(qs, ks, vs, ms, ls, accs, row, key, n, I: tl.constexpr, H: tl.constexpr, SCALE: tl.constexpr):
    """One KV block's online-softmax step of KV heads H and H + 1, whose query rows and state are entries I and I + 1:
    (max, sum, accumulator) tuples; both heads' scores are issued before either's p @ V."""
    sa = _rpa_scores_causal(qs[I], ks[H], row, key, n, SCALE)
    sb = _rpa_scores_causal(qs[I + 1], ks[H + 1], row, key, n, SCALE)
    ma, mb = tl.maximum(ms[I], tl.max(sa, axis=1)), tl.maximum(ms[I + 1], tl.max(sb, axis=1))
    aa, ab = tl.exp(ms[I] - ma), tl.exp(ms[I + 1] - mb)
    pa, pb = tl.exp(sa - ma[:, None]), tl.exp(sb - mb[:, None])
    la, lb = ls[I] * aa + tl.sum(pa, axis=1), ls[I + 1] * ab + tl.sum(pb, axis=1)
    va = tl.dot(pa.to(tl.bfloat16), vs[H], out_dtype=tl.float32)
    vb = tl.dot(pb.to(tl.bfloat16), vs[H + 1], out_dtype=tl.float32)
    return (_rpa_put2(ms, I, ma, mb), _rpa_put2(ls, I, la, lb),
            _rpa_put2(accs, I, accs[I] * aa[:, None] + va, accs[I + 1] * ab[:, None] + vb))


@triton.jit
def _rpa_attend(qs, ks, vs, ms, ls, accs, first, start, n, HKV: tl.constexpr, G: tl.constexpr,
                BQC: tl.constexpr, NC: tl.constexpr, BKVC: tl.constexpr, SCALE: tl.constexpr):
    """Every piece of the query block at token `first` over the KV block at `start`, two KV heads at a time: the
    (max, sum, accumulator) tuples after it."""
    key = start + tl.arange(0, BKVC)
    for c in tl.static_range(NC):
        row = first + c * BQC + tl.arange(0, BQC * G) // G
        for hp in tl.static_range(HKV // 2):
            ms, ls, accs = _rpa_pair(qs, ks, vs, ms, ls, accs, row, key, n, c * HKV + 2 * hp, 2 * hp, SCALE)
    return ms, ls, accs


@triton.jit
def _rpa_put_block(o_ptr, first, ls, accs, HKV: tl.constexpr, T: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                   BQC: tl.constexpr, NC: tl.constexpr):
    """The query block's output, accumulator over sum, stored at token `first`."""
    r, rd = tl.arange(0, BQC * G), tl.arange(0, D)
    for c in tl.static_range(NC):
        for h in tl.static_range(HKV):
            at = (h * T + first + c * BQC) * G + r
            tl.store(o_ptr + at[:, None] * D + rd[None, :],
                     (accs[c * HKV + h] / ls[c * HKV + h][:, None]).to(o_ptr.dtype.element_ty))


@triton.jit
def _rpa_prefill_kernel(q_ptr, kv_ptr, c_ptr, lens_ptr, pages_ptr, o_ptr, HKV: tl.constexpr, T: tl.constexpr,
                        G: tl.constexpr, D: tl.constexpr, L: tl.constexpr, PS: tl.constexpr, PPS: tl.constexpr,
                        BQ: tl.constexpr, BQC: tl.constexpr, BKVC: tl.constexpr, SCALE: tl.constexpr):
    """Sequence pid's prompt of L tokens, its first kv_len live: v3's query blocks in order, each over the KV blocks
    up to it; the last one writes the prompt's K and V into the cache (lens and pages prefetched)."""
    b = tl.program_id(0)
    n = tl.load(lens_ptr + b)
    NC: tl.constexpr = BQ // BQC
    LAST: tl.constexpr = L - BQ
    for first in range(0, LAST, BQ):
        qs, ms, ls, accs = _rpa_queries(q_ptr, b * L + first, HKV, T, G, D, BQC, NC)
        for start in range(0, first + BQ, BKVC):
            pairs = _rpa_kv_block(kv_ptr, c_ptr, pages_ptr, b * L, b * PPS, start, HKV, D, PS, BKVC, False)
            ks, vs = (), ()
            for h in tl.static_range(HKV):
                kb, vb = tl.split(layout_constraint(pairs[h], lane_layout(1, 3, (0, 2))))
                ks, vs = ks + (kb,), vs + (tl.where((start + tl.arange(0, BKVC))[:, None] < n, vb, 0.0),)
            ms, ls, accs = _rpa_attend(qs, ks, vs, ms, ls, accs, first, start, n, HKV, G, BQC, NC, BKVC, SCALE)
        _rpa_put_block(o_ptr, b * L + first, ls, accs, HKV, T, G, D, BQC, NC)
    ql, ml, ll, accl = _rpa_queries(q_ptr, b * L + LAST, HKV, T, G, D, BQC, NC)
    for start in range(0, L, BKVC):
        pairs = _rpa_kv_block(kv_ptr, c_ptr, pages_ptr, b * L, b * PPS, start, HKV, D, PS, BKVC, True)
        ks, vs = (), ()
        for h in tl.static_range(HKV):
            kb, vb = tl.split(layout_constraint(pairs[h], lane_layout(1, 3, (0, 2))))
            ks, vs = ks + (kb,), vs + (tl.where((start + tl.arange(0, BKVC))[:, None] < n, vb, 0.0),)
        ml, ll, accl = _rpa_attend(ql, ks, vs, ml, ll, accl, LAST, start, n, HKV, G, BQC, NC, BKVC, SCALE)
    _rpa_put_block(o_ptr, b * L + LAST, ll, accl, HKV, T, G, D, BQC, NC)


_rpa_prefill_kernel.pytorchsim_prefetch = ("lens_ptr", "pages_ptr")
