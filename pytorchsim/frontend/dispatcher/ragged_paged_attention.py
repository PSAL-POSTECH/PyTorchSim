"""torchsim::rpa_decode, a decode step of vLLM TPU's ragged paged attention v3 (tpu-inference kernels/
ragged_paged_attention/v3): the new K and V written into their page, then every query head over its sequence's
pages, the cache bf16 or float8_e4m3fn with per-tensor k_scale and v_scale, in v3's default decode block."""

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra.pytorchsim import lane_layout, layout_constraint
from torch.library import wrap_triton

from pytorchsim import config
from pytorchsim.frontend.dispatcher.custom_fused_kernel import (
    CustomFusedKernel, Decline, fits_scratchpad, next_pow2)

RPA_DECODE = "torchsim::rpa_decode"
RPA_DECODE_SCHEMA = ("rpa_decode(Tensor q, Tensor k, Tensor v, Tensor(a!) kv_cache, Tensor kv_lens, "
                     "Tensor page_indices, float sm_scale, float? k_scale=None, float? v_scale=None) -> Tensor")
_KV_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)


class RaggedPagedAttentionDecode(CustomFusedKernel):
    name = "torchsim::rpa_decode_fused"
    takes = (RPA_DECODE,)
    mutates = ("kv_cache",)

    def kernels(self):
        return (_rpa_decode_kernel,)

    def arguments(self, op, q, k, v, kv_cache, kv_lens, page_indices, sm_scale, k_scale=None, v_scale=None):
        """The schema's defaults made explicit, the scales as floats or None."""
        return (q, k, v, kv_cache, kv_lens, page_indices, float(sm_scale),
                None if k_scale is None else float(k_scale), None if v_scale is None else float(v_scale))

    def plan(self, q, k, v, kv_cache, kv_lens, page_indices, sm_scale, k_scale, v_scale):
        """v3's decode block (rpa_block_tokens) over the sequence's pages, declined where a tile is not a power
        of two, the pages do not divide into blocks, the KV heads are odd, or the block overruns the budget."""
        why = _refuse(q, k, v, kv_cache, kv_lens, page_indices)
        if why is not None:
            return why
        B, HQ, D = q.shape
        HKV, PS = k.shape[1], kv_cache.shape[1]
        PPS = page_indices.numel() // B
        BKV = rpa_block_tokens(kv_cache.dtype, HKV, D, PS, PPS * PS)
        if BKV & (BKV - 1) or (PPS * PS) % BKV:
            return Decline(f"a block of {BKV} tokens over {PPS * PS}: not a power of two dividing it")
        if HKV % 2:
            return Decline(f"{HKV} KV heads: the kernel carries two at a time")
        GP = next_pow2(HQ // HKV)
        ahead = rpa_ahead(BKV, D, kv_cache.dtype.itemsize)
        while ahead and not fits_scratchpad(_tiles(GP, BKV, D, q.dtype.itemsize, kv_cache.dtype.itemsize, HKV, ahead)):
            ahead -= 1
        if not fits_scratchpad(_tiles(GP, BKV, D, q.dtype.itemsize, kv_cache.dtype.itemsize, HKV, ahead)):
            return Decline(f"a block of {BKV} tokens overruns the scratchpad budget")
        return {"BKV": BKV, "GP": GP, "PPS": PPS, "AHEAD": ahead}

    def launch(self, plan, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kv_cache: torch.Tensor,
               kv_lens: torch.Tensor, page_indices: torch.Tensor, sm_scale: float,
               k_scale: Optional[float], v_scale: Optional[float]) -> torch.Tensor:
        B, HQ, D = q.shape
        HKV, PS = k.shape[1], kv_cache.shape[1]
        o = torch.empty_like(q)
        scale = sm_scale * (1.0 if k_scale is None else k_scale)
        wrap_triton(_rpa_decode_kernel)[(B, 1, 1)](
            q, k, v, kv_cache, kv_lens, page_indices, o, HKV, HQ // HKV, plan["GP"], D, PS, plan["PPS"],
            plan["BKV"], scale, v_scale is not None, 1.0 if v_scale is None else v_scale,
            plan["AHEAD"])
        return o

    def fallback(self, q, k, v, kv_cache, kv_lens, page_indices, sm_scale, k_scale, v_scale):
        return rpa_decode_math(q, k, v, kv_cache, kv_lens, page_indices, sm_scale, k_scale, v_scale)


RPA = RaggedPagedAttentionDecode()

_lib = None


def install():
    """Define torchsim::rpa_decode (its math everywhere but the npu), then register RPA as its npu kernel."""
    global _lib
    if _lib is None:
        _lib = torch.library.Library("torchsim", "FRAGMENT")
        _lib.define(RPA_DECODE_SCHEMA)
        _lib.impl("rpa_decode", rpa_decode_math, "CompositeExplicitAutograd")
        torch.library.register_fake(RPA_DECODE)(lambda q, *rest, **kw: torch.empty_like(q))
    RPA.install()


def rpa_ahead(BKV, D, kvsize):
    """The head pairs a sequence reads beyond the next one before it computes a pair: 2 where a pair's K and V are
    at most 2 MiB, else 1; plan takes fewer where they overrun the scratchpad budget."""
    return 2 if 2 * BKV * 2 * D * kvsize <= 2 * 1024 * 1024 else 1


def rpa_block_tokens(kv_dtype, hkv, d, page, max_kv):
    """v3's get_default_block_sizes for a decode on v5 and v6: the tokens a block of 16 MiB of KV holds, at most
    max_kv, rounded up to whole pages."""
    packing = 4 // kv_dtype.itemsize
    heads_x2 = next_pow2(-(-2 * hkv // packing) * packing)
    head = -(-d // 128) * 128
    tokens = min(16 * 1024 * 1024 * packing // 4 // head // heads_x2, max_kv)
    return -(-tokens // page) * page


def rpa_decode_math(q, k, v, kv_cache, kv_lens, page_indices, sm_scale, k_scale=None, v_scale=None):
    """The step as aten ops: k and v put at position kv_len - 1 of each sequence (in place, through the cache's
    bits), then attention in float32 over its first kv_len tokens, K at row 2h and V at 2h + 1; q's dtype out."""
    B, HQ, D = q.shape
    HKV, PS = k.shape[1], kv_cache.shape[1]
    PPS = page_indices.numel() // B
    pages = page_indices.view(B, PPS).long()
    pos = kv_lens.long() - 1
    slot = pages.gather(1, (pos // PS)[:, None])[:, 0] * PS + pos % PS
    bits = torch.int8 if kv_cache.element_size() == 1 else torch.int16
    flat = kv_cache.view(bits).view(-1, 2 * HKV, D)
    flat.index_copy_(0, slot, torch.stack((k, v), dim=2).reshape(B, 2 * HKV, D).view(bits))
    kv = flat.view(-1, PS, 2 * HKV, D)[pages].view(kv_cache.dtype).reshape(B, PPS * PS, 2 * HKV, D).float()
    keys = kv[:, :, 0::2].repeat_interleave(HQ // HKV, dim=2)
    vals = kv[:, :, 1::2].repeat_interleave(HQ // HKV, dim=2)
    s = torch.einsum("bhd,bthd->bht", q.float(), keys) * (sm_scale * (1.0 if k_scale is None else k_scale))
    live = torch.arange(PPS * PS, device=q.device)[None, :] < kv_lens.long()[:, None]
    s = s.masked_fill(~live[:, None, :], float("-inf"))
    out = torch.einsum("bht,bthd->bhd", torch.softmax(s, dim=-1), vals)
    return (out * (1.0 if v_scale is None else v_scale)).to(q.dtype)


def _refuse(q, k, v, kv_cache, kv_lens, page_indices):
    """A Decline for what the kernel does not state: dtypes, a layout other than [pages, page, 2 * HKV, D] and
    [B, H, D], one query token per sequence; None for a call it takes."""
    if q.dtype != torch.bfloat16:
        return Decline(f"q {q.dtype}")
    if kv_cache.dtype not in _KV_DTYPES or k.dtype != kv_cache.dtype or v.dtype != kv_cache.dtype:
        return Decline(f"cache {kv_cache.dtype}, k {k.dtype}, v {v.dtype}")
    if q.dim() != 3 or k.shape != v.shape or k.dim() != 3 or kv_cache.dim() != 4:
        return Decline(f"q {tuple(q.shape)}, k {tuple(k.shape)}, v {tuple(v.shape)}, cache {tuple(kv_cache.shape)}")
    B, HQ, D = q.shape
    HKV = k.shape[1]
    if k.shape[0] != B or k.shape[2] != D or kv_cache.shape[2] != 2 * HKV or kv_cache.shape[3] != D:
        return Decline(f"k {tuple(k.shape)} and cache {tuple(kv_cache.shape)} for q {tuple(q.shape)}")
    if HQ % HKV or D & (D - 1) or kv_lens.shape != (B,) or page_indices.numel() % B:
        return Decline(f"{HQ} query heads over {HKV}, D {D}, {kv_lens.shape[0]} lengths, "
                       f"{page_indices.numel()} page indices for {B} sequences")
    if not all(t.is_contiguous() for t in (q, k, v, kv_cache, kv_lens, page_indices)):
        return Decline("a strided operand")
    return None


def _tiles(GP, BKV, D, qsize, kvsize, HKV, ahead):
    """A sequence's tiles: every KV head's q and f32 accumulators; the K and V of the two heads computed and of
    the `ahead` pairs read beyond the next; for the two heads computed at once, each one's bf16 V and its f32 scores and
    probabilities; and the page rows of the blocks they come from."""
    held = [(GP, D, qsize)] + [(GP, D, 4)] * 3
    kv = [(BKV, D, kvsize), (BKV, D, kvsize)]
    step = [(BKV, D, 2)] + [(GP, BKV, 4)] * 4
    pairs = 2 + ahead
    return held * HKV + kv * 2 * pairs + step * 2 + [(1, BKV, 4)] * 2 * pairs


@triton.jit
def _rpa_new_token(q_ptr, k_ptr, v_ptr, b, h, HKV: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
                   D: tl.constexpr):
    """KV head h of sequence b: its query rows (GP, past G zero) and its new token's key and value in the cache's
    type."""
    rd = tl.arange(0, D)
    rg = tl.arange(0, GP)
    q = tl.load(q_ptr + ((b * HKV + h) * G + rg[:, None]) * D + rd[None, :], mask=rg[:, None] < G, other=0.0)
    kn = tl.load(k_ptr + (b * HKV + h) * D + rd)
    vn = tl.load(v_ptr + (b * HKV + h) * D + rd)
    return q, kn, vn


@triton.jit
def _rpa_start(vn, GP: tl.constexpr, D: tl.constexpr, HAS_V_SCALE: tl.constexpr, V_SCALE: tl.constexpr):
    """A head before its first block, over its new token alone: (running sum, accumulator)."""
    acc = tl.zeros((GP, D), dtype=tl.float32) + vn.to(tl.float32)[None, :]
    if HAS_V_SCALE:
        acc = acc * V_SCALE
    return tl.full((GP,), 1.0, dtype=tl.float32), acc


@triton.jit
def _rpa_new_score(q, kn, SCALE: tl.constexpr):
    """A head's score of its new token, the running max before its first block."""
    return tl.sum(q.to(tl.float32) * kn.to(tl.float32)[None, :], axis=1) * SCALE


@triton.jit
def _rpa_scores(q, kb, live, SCALE: tl.constexpr):
    """One block's scores q @ K^T of a head, scaled and masked to its live tokens."""
    s = tl.dot(q, tl.trans(kb.to(tl.bfloat16)), out_dtype=tl.float32) * SCALE
    return tl.where(live[None, :], s, -1.0e30)


@triton.jit
def _rpa_pv(p, vb, acc, alpha, HAS_V_SCALE: tl.constexpr, V_SCALE: tl.constexpr):
    """The accumulator rescaled by alpha plus one block's p @ V, scaled by V_SCALE."""
    pv = tl.dot(p.to(tl.bfloat16), vb.to(tl.bfloat16), out_dtype=tl.float32)
    if HAS_V_SCALE:
        pv = pv * V_SCALE
    return acc * alpha[:, None] + pv


@triton.jit
def _rpa_pages(pages_ptr, b, start, PPS: tl.constexpr, PS: tl.constexpr, BKV: tl.constexpr):
    """The page table's entries of sequence b's block of BKV tokens from token `start`."""
    return tl.load(pages_ptr + b * PPS + start // PS + tl.arange(0, BKV // PS))


@triton.jit
def _rpa_block_kv(c_ptr, pg, h, HKV: tl.constexpr, D: tl.constexpr, PS: tl.constexpr, BKV: tl.constexpr):
    """KV head h's K and V rows of the block whose pages are `pg`, one DMA a token row, (BKV, 2, D)."""
    base = (pg[:, None, None] * PS + tl.arange(0, PS)[None, :, None]) * (2 * HKV * D)
    return tl.reshape(tl.load(c_ptr + (base + (2 * h) * D + tl.arange(0, 2 * D)[None, None, :])), (BKV, 2, D))


@triton.jit
def _put2(t, at: tl.constexpr, x, y):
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
def _rpa_pair_kv(c_ptr, pages_ptr, b, it: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
                 PPS: tl.constexpr, BKV: tl.constexpr):
    """Item `it` of a sequence's blocks times head pairs: the K and V rows of its two heads in its block."""
    pg = _rpa_pages(pages_ptr, b, (it // (HKV // 2)) * BKV, PPS, PS, BKV)
    h: tl.constexpr = 2 * (it % (HKV // 2))
    return _rpa_block_kv(c_ptr, pg, h, HKV, D, PS, BKV), _rpa_block_kv(c_ptr, pg, h + 1, HKV, D, PS, BKV)


@triton.jit
def _rest(t):
    """The tuple `t` without its first entry."""
    out = ()
    for i in tl.static_range(1, len(t)):
        out = out + (t[i],)
    return out


@triton.jit
def _rpa_decode_kernel(q_ptr, k_ptr, v_ptr, c_ptr, lens_ptr, pages_ptr, o_ptr, HKV: tl.constexpr,
                       G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
                       PPS: tl.constexpr, BKV: tl.constexpr, SCALE: tl.constexpr,
                       HAS_V_SCALE: tl.constexpr, V_SCALE: tl.constexpr, AHEAD: tl.constexpr):
    """Sequence pid, block by block as v3 runs a decode, two KV heads at a time: every head's query and new token
    read first, each pair's K and V read AHEAD + 1 pairs before it is computed (lens and pages prefetched); then
    the new K and V stored at token kv_len - 1. The score scaled by SCALE and p @ V by V_SCALE."""
    b = tl.program_id(0)
    rd = tl.arange(0, D)
    rg = tl.arange(0, GP)
    rows = rg[:, None] < G
    NP: tl.constexpr = HKV // 2
    NI: tl.constexpr = PPS * PS // BKV * NP
    qs, kns, vns = (), (), ()
    for h in tl.static_range(HKV):
        q, kn, vn = _rpa_new_token(q_ptr, k_ptr, v_ptr, b, h, HKV, G, GP, D)
        qs, kns, vns = qs + (q,), kns + (kn,), vns + (vn,)
    ahead = ()
    for k in tl.static_range(AHEAD + 1):
        if k < NI:
            ahead = ahead + (_rpa_pair_kv(c_ptr, pages_ptr, b, k, HKV, D, PS, PPS, BKV),)
    pos = tl.load(lens_ptr + b) - 1
    slot = tl.load(pages_ptr + b * PPS + pos // PS) * PS + pos % PS
    ls, accs = (), ()
    for h in tl.static_range(HKV):
        l, acc = _rpa_start(vns[h], GP, D, HAS_V_SCALE, V_SCALE)
        ls, accs = ls + (l,), accs + (acc,)
    ms = ls
    for i in tl.static_range(NI // NP):
        live = i * BKV + tl.arange(0, BKV) < pos
        for hp in tl.static_range(NP):
            if i * NP + hp + AHEAD + 1 < NI:
                ahead = ahead + (_rpa_pair_kv(c_ptr, pages_ptr, b, i * NP + hp + AHEAD + 1, HKV, D, PS, PPS, BKV),)
            kva, kvb = ahead[0]
            ahead = _rest(ahead)
            kba, vba = tl.split(layout_constraint(tl.permute(kva, (0, 2, 1)), lane_layout(1, 3, (0, 2))))
            kbb, vbb = tl.split(layout_constraint(tl.permute(kvb, (0, 2, 1)), lane_layout(1, 3, (0, 2))))
            sa = _rpa_scores(qs[2 * hp], kba, live, SCALE)
            sb = _rpa_scores(qs[2 * hp + 1], kbb, live, SCALE)
            if i == 0:
                ma = _rpa_new_score(qs[2 * hp], kns[2 * hp], SCALE)
                mb = _rpa_new_score(qs[2 * hp + 1], kns[2 * hp + 1], SCALE)
            else:
                ma, mb = ms[2 * hp], ms[2 * hp + 1]
            na = tl.maximum(ma, tl.max(sa, axis=1))
            nb = tl.maximum(mb, tl.max(sb, axis=1))
            aa, ab = tl.exp(ma - na), tl.exp(mb - nb)
            pa, pb = tl.exp(sa - na[:, None]), tl.exp(sb - nb[:, None])
            ls = _put2(ls, 2 * hp, ls[2 * hp] * aa + tl.sum(pa, axis=1), ls[2 * hp + 1] * ab + tl.sum(pb, axis=1))
            ms = _put2(ms, 2 * hp, na, nb)
            acca = _rpa_pv(pa, tl.where(live[:, None], vba, 0.0), accs[2 * hp], aa, HAS_V_SCALE, V_SCALE)
            accb = _rpa_pv(pb, tl.where(live[:, None], vbb, 0.0), accs[2 * hp + 1], ab, HAS_V_SCALE, V_SCALE)
            accs = _put2(accs, 2 * hp, acca, accb)
    for h in tl.static_range(HKV):
        tl.store(o_ptr + ((b * HKV + h) * G + rg[:, None]) * D + rd[None, :],
                 (accs[h] / ls[h][:, None]).to(o_ptr.dtype.element_ty), mask=rows)
    row = c_ptr + slot * (2 * HKV * D) + rd
    for h in tl.static_range(HKV):
        tl.store(row + (2 * h) * D, kns[h])
        tl.store(row + (2 * h + 1) * D, vns[h])


_rpa_decode_kernel.pytorchsim_prefetch = ("lens_ptr", "pages_ptr")
