"""torchsim::rpa_decode, a decode step of vLLM TPU's ragged paged attention v3 (tpu-inference kernels/
ragged_paged_attention/v3): the new K and V written into their page, then every query head over its sequence's
pages, the cache bf16 or float8_e4m3fn with per-tensor k_scale and v_scale, in v3's default decode block."""

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import pytorchsim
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
        if not fits_scratchpad(_tiles(GP, BKV, D, q.dtype.itemsize, kv_cache.dtype.itemsize)):
            return Decline(f"a block of {BKV} tokens overruns the scratchpad budget")
        return {"BKV": BKV, "GP": GP, "PPS": PPS}

    def launch(self, plan, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kv_cache: torch.Tensor,
               kv_lens: torch.Tensor, page_indices: torch.Tensor, sm_scale: float,
               k_scale: Optional[float], v_scale: Optional[float]) -> torch.Tensor:
        B, HQ, D = q.shape
        HKV, PS = k.shape[1], kv_cache.shape[1]
        o = torch.empty_like(q)
        scale = sm_scale * (1.0 if k_scale is None else k_scale)
        wrap_triton(_rpa_decode_kernel)[(B, 1, 1)](
            q, k, v, kv_cache, kv_lens, page_indices, o, HKV, HQ // HKV, plan["GP"], D, PS, plan["PPS"],
            plan["BKV"], scale, v_scale is not None, 1.0 if v_scale is None else v_scale)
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


def _tiles(GP, BKV, D, qsize, kvsize):
    """One block's tiles for the two KV heads it carries at once: per head q, K, V and its bf16, the f32 scores
    and probabilities, the f32 accumulators; and the page rows they share."""
    head = ([(GP, D, qsize), (BKV, D, kvsize), (BKV, D, kvsize), (BKV, D, 2)]
            + [(GP, BKV, 4)] * 4 + [(GP, D, 4)] * 3)
    return head * 2 + [(1, BKV, 4), (1, BKV, 4)]


@triton.jit
def _rpa_new_token(q_ptr, k_ptr, v_ptr, b, h, HKV: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
                   D: tl.constexpr):
    """KV head h of sequence b: its query rows (GP, past G zero) and its new token's key and value in f32."""
    rd = tl.arange(0, D)
    rg = tl.arange(0, GP)
    q = tl.load(q_ptr + ((b * HKV + h) * G + rg[:, None]) * D + rd[None, :], mask=rg[:, None] < G, other=0.0)
    kn = tl.load(k_ptr + (b * HKV + h) * D + rd).to(tl.float32)
    vn = tl.load(v_ptr + (b * HKV + h) * D + rd).to(tl.float32)
    return q, kn, vn


@triton.jit
def _rpa_start(vn, GP: tl.constexpr, D: tl.constexpr, HAS_V_SCALE: tl.constexpr, V_SCALE: tl.constexpr):
    """A head before its first block, over its new token alone: (running sum, accumulator)."""
    acc = tl.zeros((GP, D), dtype=tl.float32) + vn[None, :]
    if HAS_V_SCALE:
        acc = acc * V_SCALE
    return tl.full((GP,), 1.0, dtype=tl.float32), acc


@triton.jit
def _rpa_new_score(q, kn, SCALE: tl.constexpr):
    """A head's score of its new token, the running max before its first block."""
    return tl.sum(q.to(tl.float32) * kn[None, :], axis=1) * SCALE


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
def _rpa_decode_kernel(q_ptr, k_ptr, v_ptr, c_ptr, lens_ptr, pages_ptr, o_ptr, HKV: tl.constexpr,
                       G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
                       PPS: tl.constexpr, BKV: tl.constexpr, SCALE: tl.constexpr,
                       HAS_V_SCALE: tl.constexpr, V_SCALE: tl.constexpr):
    """Sequence pid: its new K and V stored at token kv_len - 1, then two KV heads at a time, step by step as v3
    interleaves its heads, over BKV-token blocks of pages gathered through the page table; the score scaled by
    SCALE and p @ V by V_SCALE."""
    b = tl.program_id(0)
    rd = tl.arange(0, D)
    rg = tl.arange(0, GP)
    rh = tl.arange(0, HKV)
    rows = rg[:, None] < G
    pos = tl.load(lens_ptr + b) - 1
    slot = tl.load(pages_ptr + b * PPS + pos // PS) * PS + pos % PS
    row0 = c_ptr + slot * (2 * HKV * D)
    tl.store(row0 + (2 * rh[:, None]) * D + rd[None, :], tl.load(k_ptr + (b * HKV + rh[:, None]) * D + rd[None, :]))
    tl.store(row0 + (2 * rh[:, None] + 1) * D + rd[None, :],
             tl.load(v_ptr + (b * HKV + rh[:, None]) * D + rd[None, :]))
    for hp in range(HKV // 2):
        ha = 2 * hp
        hb = ha + 1
        qa, kna, vna = _rpa_new_token(q_ptr, k_ptr, v_ptr, b, ha, HKV, G, GP, D)
        qb, knb, vnb = _rpa_new_token(q_ptr, k_ptr, v_ptr, b, hb, HKV, G, GP, D)
        la, acca = _rpa_start(vna, GP, D, HAS_V_SCALE, V_SCALE)
        lb, accb = _rpa_start(vnb, GP, D, HAS_V_SCALE, V_SCALE)
        for start in tl.static_range(0, PPS * PS, BKV):
            live = start + tl.arange(0, BKV) < pos
            pg = tl.load(pages_ptr + b * PPS + start // PS + tl.arange(0, BKV // PS))
            base = (pg[:, None, None] * PS + tl.arange(0, PS)[None, :, None]) * (2 * HKV * D)
            r2 = tl.arange(0, 2 * D)
            kva = tl.reshape(tl.load(c_ptr + base + (2 * ha) * D + r2[None, None, :]), (BKV, 2, D))
            kba, vba = tl.split(pytorchsim.layout_constraint(tl.permute(kva, (0, 2, 1)),
                                                             pytorchsim.lane_layout(1, 3, (0, 2))))
            kvb = tl.reshape(tl.load(c_ptr + base + (2 * hb) * D + r2[None, None, :]), (BKV, 2, D))
            kbb, vbb = tl.split(pytorchsim.layout_constraint(tl.permute(kvb, (0, 2, 1)),
                                                             pytorchsim.lane_layout(1, 3, (0, 2))))
            sa = _rpa_scores(qa, kba, live, SCALE)
            sb = _rpa_scores(qb, kbb, live, SCALE)
            if start == 0:
                ma = _rpa_new_score(qa, kna, SCALE)
                mb = _rpa_new_score(qb, knb, SCALE)
            na = tl.maximum(ma, tl.max(sa, axis=1))
            nb = tl.maximum(mb, tl.max(sb, axis=1))
            aa, ab = tl.exp(ma - na), tl.exp(mb - nb)
            pa, pb = tl.exp(sa - na[:, None]), tl.exp(sb - nb[:, None])
            la, lb = la * aa + tl.sum(pa, axis=1), lb * ab + tl.sum(pb, axis=1)
            ma, mb = na, nb
            acca = _rpa_pv(pa, tl.where(live[:, None], vba, 0.0), acca, aa, HAS_V_SCALE, V_SCALE)
            accb = _rpa_pv(pb, tl.where(live[:, None], vbb, 0.0), accb, ab, HAS_V_SCALE, V_SCALE)
        tl.store(o_ptr + ((b * HKV + ha) * G + rg[:, None]) * D + rd[None, :],
                 (acca / la[:, None]).to(o_ptr.dtype.element_ty), mask=rows)
        tl.store(o_ptr + ((b * HKV + hb) * G + rg[:, None]) * D + rd[None, :],
                 (accb / lb[:, None]).to(o_ptr.dtype.element_ty), mask=rows)
