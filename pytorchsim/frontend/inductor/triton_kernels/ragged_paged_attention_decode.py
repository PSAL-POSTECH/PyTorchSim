"""torchsim::rpa_decode, a decode step of vLLM TPU's ragged paged attention v3 (tpu-inference kernels/
ragged_paged_attention/v3): the new K and V written into their page, then every query head over its sequence's
pages, the cache bf16 or float8_e4m3fn, in v3's default decode block. Importing this module defines the op."""

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra.pytorchsim import lane_layout, layout_constraint
from torch.library import wrap_triton
from torch._inductor.runtime.runtime_utils import is_power_of_2, next_power_of_2

from pytorchsim.frontend.inductor.lowering import NpuLowering, Decline
from pytorchsim.frontend.inductor.triton_kernels import fits_scratchpad

_KV_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)


@torch.library.custom_op("torchsim::rpa_decode", mutates_args=("kv_cache",))
def rpa_decode(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kv_cache: torch.Tensor, kv_lens: torch.Tensor,
               page_indices: torch.Tensor, sm_scale: float, k_scale: Optional[float] = None,
               v_scale: Optional[float] = None) -> torch.Tensor:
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


@rpa_decode.register_fake
def _rpa_decode_fake(q, k, v, kv_cache, kv_lens, page_indices, sm_scale, k_scale=None, v_scale=None):
    return torch.empty_like(q)


class RaggedPagedAttentionDecode(NpuLowering):
    """Launched with v3's own block; a call it declines has no lowering on npu, so its compile stops."""

    name = "rpa_decode"
    ops = (torch.ops.torchsim.rpa_decode.default,)

    def arguments(self, op, q, k, v, kv_cache, kv_lens, page_indices, sm_scale, k_scale=None, v_scale=None):
        return q, k, v, kv_cache, kv_lens, page_indices, sm_scale, k_scale, v_scale

    def plan(self, q, k, v, kv_cache, kv_lens, page_indices, sm_scale, k_scale, v_scale):
        """v3's decode block over the sequence's pages, declined where it is not a power of two dividing them or the
        block overruns the scratchpad budget."""
        why = _refuse(q, k, v, kv_cache, kv_lens, page_indices)
        if why is not None:
            return why
        B, HQ, D = q.shape
        HKV, PS = k.shape[1], kv_cache.shape[1]
        PPS = page_indices.numel() // B
        BKV = _decode_block(kv_cache.dtype, HKV, D, PS, PPS * PS)
        if not is_power_of_2(BKV) or (PPS * PS) % BKV:
            return Decline(f"a block of {BKV} tokens over {PPS * PS}: not a power of two dividing it")
        GP, ahead = next_power_of_2(HQ // HKV), _pairs_ahead(BKV, D, kv_cache.dtype.itemsize)
        while ahead and not fits_scratchpad(_tiles(GP, BKV, D, q.dtype.itemsize, kv_cache.dtype.itemsize, HKV, ahead)):
            ahead -= 1
        if not fits_scratchpad(_tiles(GP, BKV, D, q.dtype.itemsize, kv_cache.dtype.itemsize, HKV, ahead)):
            return Decline(f"a block of {BKV} tokens overruns the scratchpad budget")
        return {"BKV": BKV, "GP": GP, "PPS": PPS, "AHEAD": ahead, "W": 1 if HKV % 2 else 2}

    def impl(self, plan, q, k, v, kv_cache, kv_lens, page_indices, sm_scale, k_scale, v_scale):
        B, HQ, D = q.shape
        HKV, PS = k.shape[1], kv_cache.shape[1]
        o = torch.empty_like(q)
        wrap_triton(_rpa_decode_kernel)[(B, 1, 1)](
            q, k, v, kv_cache, kv_lens, page_indices, o, HKV, HQ // HKV, plan["GP"], D, PS, plan["PPS"], plan["BKV"],
            sm_scale * (1.0 if k_scale is None else k_scale), v_scale is not None,
            1.0 if v_scale is None else v_scale, plan["AHEAD"], plan["W"])
        return o


RPA_DECODE = RaggedPagedAttentionDecode()


def _pairs_ahead(BKV, D, kvsize):
    """The head pairs a sequence reads beyond the next one before it computes a pair: 2 where a pair's K and V are
    at most 2 MiB, else 1; plan takes fewer where they overrun the scratchpad budget."""
    return 2 if 2 * BKV * 2 * D * kvsize <= 2 * 1024 * 1024 else 1


def _decode_block(kv_dtype, hkv, d, page, max_kv):
    """v3's get_default_block_sizes for a decode on v5 and v6: the tokens a block of 16 MiB of KV holds, at most
    max_kv, rounded up to whole pages."""
    packing = 4 // kv_dtype.itemsize
    heads_x2 = next_power_of_2(-(-2 * hkv // packing) * packing)
    head = -(-d // 128) * 128
    tokens = min(16 * 1024 * 1024 * packing // 4 // head // heads_x2, max_kv)
    return -(-tokens // page) * page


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
    if HQ % HKV or not is_power_of_2(D) or kv_lens.shape != (B,) or page_indices.numel() % B:
        return Decline(f"{HQ} query heads over {HKV}, D {D}, {kv_lens.shape[0]} lengths, "
                       f"{page_indices.numel()} page indices for {B} sequences")
    if not all(t.is_contiguous() for t in (q, k, v, kv_cache, kv_lens, page_indices)):
        return Decline("a strided operand")
    return None


def _tiles(GP, BKV, D, qsize, kvsize, HKV, ahead):
    """A sequence's tiles: every KV head's q and f32 accumulators; the K and V of the two heads computed (one, of an
    odd number) and of the `ahead` pairs read beyond the next; for the heads computed at once, each one's bf16 V and its
    f32 scores and probabilities; and the page rows of the blocks they come from."""
    held = [(GP, D, qsize)] + [(GP, D, 4)] * 3
    kv = [(BKV, D, kvsize), (BKV, D, kvsize)]
    step = [(BKV, D, 2)] + [(GP, BKV, 4)] * 4
    pairs, W = 2 + ahead, 1 if HKV % 2 else 2
    return held * HKV + kv * W * pairs + step * W + [(1, BKV, 4)] * W * pairs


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
    """KV head h's K and V rows of the block whose pages are `pg`, gathered from all of them, (BKV, 2, D)."""
    base = (pg[:, None, None] * PS + tl.arange(0, PS)[None, :, None]) * (2 * HKV * D)
    return tl.reshape(tl.load(c_ptr + (base + (2 * h) * D + tl.arange(0, 2 * D)[None, None, :])), (BKV, 2, D))


@triton.jit
def _put(t, at: tl.constexpr, xs):
    """The tuple `t` with those of `xs` in place of its entries from `at` on."""
    out = ()
    for i in tl.static_range(len(t)):
        if at <= i and i < at + len(xs):
            out = out + (xs[i - at],)
        else:
            out = out + (t[i],)
    return out


@triton.jit
def _rpa_pair_kv(c_ptr, pages_ptr, b, it: tl.constexpr, HKV: tl.constexpr, W: tl.constexpr, D: tl.constexpr,
                 PS: tl.constexpr, PPS: tl.constexpr, BKV: tl.constexpr):
    """Item `it` of a sequence's blocks times groups of W heads: the K and V rows of its heads in its block."""
    pg = _rpa_pages(pages_ptr, b, (it // (HKV // W)) * BKV, PPS, PS, BKV)
    out = ()
    for j in tl.static_range(W):
        out = out + (_rpa_block_kv(c_ptr, pg, W * (it % (HKV // W)) + j, HKV, D, PS, BKV),)
    return out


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
                       HAS_V_SCALE: tl.constexpr, V_SCALE: tl.constexpr, AHEAD: tl.constexpr, W: tl.constexpr):
    """Sequence pid, block by block as v3 runs a decode, W KV heads at a time: every head's query and new token read
    first, each group's K and V read AHEAD + 1 groups before it is computed; then the new K and V stored at token
    kv_len - 1. The score scaled by SCALE and p @ V by V_SCALE."""
    b = tl.program_id(0)
    rd = tl.arange(0, D)
    rg = tl.arange(0, GP)
    rows = rg[:, None] < G
    NP: tl.constexpr = HKV // W
    NI: tl.constexpr = PPS * PS // BKV * NP
    pos = tl.load(lens_ptr + b) - 1  # first: the first block computed needs it
    qs, kns, vns = (), (), ()
    for h in tl.static_range(HKV):
        q, kn, vn = _rpa_new_token(q_ptr, k_ptr, v_ptr, b, h, HKV, G, GP, D)
        qs, kns, vns = qs + (q,), kns + (kn,), vns + (vn,)
    ahead = ()
    for k in tl.static_range(AHEAD + 1):
        if k < NI:
            ahead = ahead + (_rpa_pair_kv(c_ptr, pages_ptr, b, k, HKV, W, D, PS, PPS, BKV),)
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
                ahead = ahead + (_rpa_pair_kv(c_ptr, pages_ptr, b, i * NP + hp + AHEAD + 1, HKV, W, D, PS, PPS, BKV),)
            kvs = ahead[0]
            ahead = _rest(ahead)
            kbs, vbs, ss, mos, mns, als, ps, lns, acs = (), (), (), (), (), (), (), (), ()
            for j in tl.static_range(W):
                kb, vb = tl.split(layout_constraint(tl.permute(kvs[j], (0, 2, 1)), lane_layout((1, 0, 2))))
                kbs, vbs = kbs + (kb,), vbs + (vb,)
            for j in tl.static_range(W):
                ss = ss + (_rpa_scores(qs[W * hp + j], kbs[j], live, SCALE),)
            for j in tl.static_range(W):
                if i == 0:
                    mos = mos + (_rpa_new_score(qs[W * hp + j], kns[W * hp + j], SCALE),)
                else:
                    mos = mos + (ms[W * hp + j],)
            for j in tl.static_range(W):
                mns = mns + (tl.maximum(mos[j], tl.max(ss[j], axis=1)),)
            for j in tl.static_range(W):
                als = als + (tl.exp(mos[j] - mns[j]),)
            for j in tl.static_range(W):
                ps = ps + (tl.exp(ss[j] - mns[j][:, None]),)
            for j in tl.static_range(W):
                lns = lns + (ls[W * hp + j] * als[j] + tl.sum(ps[j], axis=1),)
            for j in tl.static_range(W):
                v0 = tl.where(live[:, None], vbs[j], 0.0)
                acs = acs + (_rpa_pv(ps[j], v0, accs[W * hp + j], als[j], HAS_V_SCALE, V_SCALE),)
            ls, ms, accs = _put(ls, W * hp, lns), _put(ms, W * hp, mns), _put(accs, W * hp, acs)
    for h in tl.static_range(HKV):
        tl.store(o_ptr + ((b * HKV + h) * G + rg[:, None]) * D + rd[None, :],
                 (accs[h] / ls[h][:, None]).to(o_ptr.dtype.element_ty), mask=rows)
    row = c_ptr + slot * (2 * HKV * D) + rd
    for h in tl.static_range(HKV):
        tl.store(row + (2 * h) * D, kns[h])
        tl.store(row + (2 * h + 1) * D, vns[h])
