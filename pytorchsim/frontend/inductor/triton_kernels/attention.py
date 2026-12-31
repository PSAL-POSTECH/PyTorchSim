"""SDPA's overrideable op on the npu: a splash-style prefill, or, for one query row over a headwise KV cache
(a tokenwise one: attention_tokenwise.py), its math with both products summed on the vector unit, where `fused_plan`
takes the call; the math backend's op elsewhere."""

import math
from typing import Optional

import torch
import triton
import triton.language as tl
from torch.library import wrap_triton
from torch._inductor.runtime.runtime_utils import ceildiv, is_power_of_2, next_power_of_2
from torch.utils.flop_counter import register_flop_formula

from pytorchsim import config
from pytorchsim.frontend.decomposition.matmul import summed_products
from pytorchsim.frontend.inductor.triton_kernels import fits_scratchpad
from pytorchsim.frontend.inductor.lowering import NpuLowering, Decline

SPLASH_SCOPED_BYTES = (64 << 20) - (32 << 10)


@torch.library.custom_op("torchsim::sdpa_in_parts", mutates_args=())
def sdpa_in_parts(query: list[torch.Tensor], key: list[torch.Tensor], value: torch.Tensor,
                  attn_bias: Optional[torch.Tensor], dropout_p: float, is_causal: bool, scale: float) -> torch.Tensor:
    """SDPA of a query and a key each given as the parts of its last dimension, which no kernel has to join."""
    return _math(torch.cat(query, -1), torch.cat(key, -1), value, attn_bias, dropout_p, is_causal, scale=scale)


@sdpa_in_parts.register_fake
def _(query, key, value, attn_bias, dropout_p, is_causal, scale):
    return value.new_empty(*query[0].shape[:3], value.shape[3])


class FusedSDPA(NpuLowering):
    name = "sdpa_fused"
    ops = (torch.ops.aten._scaled_dot_product_fused_attention_overrideable.default,)

    def arguments(self, op, query, key, value, *rest, **kwargs):
        """The call as plan, impl and npu_fallback take it: SDPA's default scale, 1 / sqrt(D), made explicit
        and no debug mask."""
        return _sdpa_arguments(query, key, value, *rest, **kwargs)

    def plan(self, query, key, value, attn_bias, dropout_p, is_causal, scale, split=None):
        """Dropout declines (the op can be called directly with it), as does a mask whose axes neither
        kernel can read. `split`: the head's columns as (DA, DB), where the call gives them."""
        if dropout_p:
            return Decline(f"a dropout of {dropout_p}")
        refused = _refuse_bias(query, key, attn_bias) if attn_bias is not None else None
        if refused is not None:
            return refused
        return fused_plan(query, key, value, is_causal, masked=attn_bias is not None, split=split)

    def impl(self, plan, query, key, value, attn_bias, dropout_p, is_causal, scale):
        if query.shape[2] == 1:
            return _one_row(query, key, value, attn_bias, scale)
        return _splash(plan, [query], [key], value, attn_bias, is_causal, scale)

    def npu_fallback(self, query, key, value, attn_bias, dropout_p, is_causal, scale):
        return _math(query, key, value, attn_bias, dropout_p, is_causal, scale=scale)

    def outputs(self, op, out, query, key, *rest):
        """The aten op's nine outputs from the attention output, the backward-only ones empty."""
        B, Hq, L, D = query.shape
        empty = lambda dtype: torch.empty(0, dtype=dtype, device=query.device)
        lse = torch.empty(B, Hq, L, dtype=torch.float32, device=query.device)
        return (out, lse, empty(torch.int32), empty(torch.int32), L, key.shape[-2],
                empty(torch.int64), empty(torch.int64), empty(query.dtype))


FUSED_SDPA = FusedSDPA()


class SDPAInParts(FusedSDPA):
    """FusedSDPA of a query and a key in the same two parts: a splash whose dot takes them as its two column ranges
    reads each where it lies, the query's second also as two halves; any other call joins them, for one query row in
    the kernel that sums the products."""
    name = "sdpa_in_parts"
    ops = (torch.ops.torchsim.sdpa_in_parts.default,)

    def arguments(self, op, *args):
        return args

    def plan(self, query, key, value, *rest):
        query, key, widths = torch.cat(query, -1), torch.cat(key, -1), tuple(t.shape[-1] for t in key)
        splits = _enumerate_head_splits(sum(widths), _register_rows(query.dtype))
        return super().plan(query, key, value, *rest, split=widths if widths in splits else None)

    def impl(self, plan, query, key, value, attn_bias, dropout_p, is_causal, scale):
        if query[0].shape[2] == 1:
            key = [_keys_in_a_run(k) for k in key]
        if query[0].shape[2] == 1 or plan["HEADS"] > 1 or [t.shape[-1] for t in key] != [plan["DA"], plan["DB"]]:
            return super().impl(plan, torch.cat(query, -1), torch.cat(key, -1), value, attn_bias, dropout_p, is_causal,
                                scale)
        if plan["QROWS"] or plan["DW"] or len({t.stride() for t in query[1:]}) > 1:
            query = [query[0], torch.cat(query[1:], -1)]
        return _splash(plan, query, key, value, attn_bias, is_causal, scale)

    def npu_fallback(self, query, key, *rest):
        return super().npu_fallback(torch.cat(query, -1), torch.cat(key, -1), *rest)

    def outputs(self, op, out, *args):
        return out


SDPA_IN_PARTS = SDPAInParts()


@register_flop_formula(torch.ops.aten._scaled_dot_product_fused_attention_overrideable)
def _sdpa_flops(query, key, value, *args, out_shape=None, **kwargs):
    """Query by key and scores by value, a multiply and an add an element; a KV head serves each of its query heads,
    so upstream's sdpa_flop, which wants as many heads in both, does not count it."""
    B, Hq, L, D = query
    return 2 * B * Hq * L * key[-2] * (D + value[-1])


@register_flop_formula(torch.ops.torchsim.sdpa_in_parts)
def _sdpa_in_parts_flops(query, key, value, *args, out_shape=None, **kwargs):
    """_sdpa_flops of the parts' columns together."""
    return _sdpa_flops((*query[0][:3], sum(q[3] for q in query)), key[0], value)


def _splash(plan, query, key, value, attn_bias, is_causal, scale):
    """The prefill kernel of `plan` launched on a query and a key in one part or in the two its dot takes, the query's
    second whole or as two halves."""
    (q, *qx), (k, *kx), (v,) = ([t if t.stride(-1) == 1 else t.contiguous() for t in ts] for ts in (query, key, [value]))
    if plan["APART"]:
        v = v.contiguous()      # XLA slices the values out of the product that makes them with the keys
    B, Hq, L, _ = q.shape
    H, S, DV = k.shape[1], k.shape[2], v.shape[3]
    o = q.new_empty(B, Hq, L, DV)
    m, kind, mstride = _bias_as_strides(attn_bias, (B, Hq, L, S))
    qs, ks, vs, os_ = q.stride()[:3], k.stride()[:3], v.stride()[:3], o.stride()[:3]
    heads = plan["HEADS"]
    kernel, per = (_prefill_heads_kernel, {"HEADS": heads}) if heads > 1 else (_prefill_kernel, {})
    if qx:
        per = {"qx_ptr": qx[0], "kx_ptr": kx[0], **dict(zip(("QXB", "QXH", "QXS"), qx[0].stride())),
               **dict(zip(("KXB", "KXH", "KXS"), kx[0].stride())), **({"qy_ptr": qx[1]} if qx[1:] else {})}
    if plan["APART"]:
        blocks = {name: plan[name] for name in ("LP", "SP", "BQ", "BKV", "QROWS", "KEYS")}
        scores = q.new_empty(B, Hq, plan["LP"], plan["SP"])
        wrap_triton(_scores_kernel)[(B, 1, 1)](
            q, k, scores, m, **per, **blocks, HQ=Hq, G=Hq // H, DA=plan["DA"], DB=plan["DB"], CAUSAL=is_causal,
            SCALE=scale, DW=plan["DW"], MKIND=kind, QB=qs[0], QH=qs[1], QS=qs[2], KB=ks[0], KH=ks[1], KS=ks[2],
            MB=mstride[0], MH=mstride[1], MQ=mstride[2], MK=mstride[3])
        wrap_triton(_online_softmax_kernel)[(B, 1, 1)](
            scores, v, o, **blocks, HQ=Hq, G=Hq // H, DV=plan["DV"], VW=plan["VW"], MKIND=kind,
            VB=vs[0], VH=vs[1], VS=vs[2], OB=os_[0], OH=os_[1], OS=os_[2])
        return o
    wrap_triton(kernel)[(B * Hq // heads, 1, 1)](
        q, k, v, o, m, **per, HQ=Hq, G=Hq // H, LP=plan["LP"], SP=plan["SP"], DA=plan["DA"], DB=plan["DB"],
        DV=plan["DV"], BQ=plan["BQ"], BKV=plan["BKV"], CAUSAL=is_causal, SCALE=scale,
        QROWS=plan["QROWS"], KEYS=plan["KEYS"], DW=plan["DW"], VW=plan["VW"], MKIND=kind,
        QB=qs[0], QH=qs[1], QS=qs[2], KB=ks[0], KH=ks[1], KS=ks[2], VB=vs[0], VH=vs[1], VS=vs[2],
        OB=os_[0], OH=os_[1], OS=os_[2], MB=mstride[0], MH=mstride[1], MQ=mstride[2], MK=mstride[3])
    return o


def _keys_in_a_run(key):
    """`key` copied with a feature's keys one after another in memory, and so over the lanes: scores of one query row lie
    that way, and XLA lays K as the result of the sum over the features. One key repeated for its heads stays."""
    return key if 0 in key.stride() else key.mT.contiguous().mT


def _one_row(query, key, value, attn_bias, scale):
    """SDPA's math for one query row, both products summed on the vector unit in f32: a KV head is broadcast over the
    G heads that read it, not copied for each as torch.matmul's bmm has it. The probabilities of a row with every key
    masked are 0, as torch._safe_softmax has them."""
    B, Hq, L, D = query.shape
    H, G = key.shape[1], Hq // key.shape[1]
    scores = summed_products(query.reshape(B, H, G, L, D).float() * scale, key.unsqueeze(2).mT)
    if attn_bias is not None:
        mask = attn_bias.reshape((1,) * (4 - attn_bias.dim()) + tuple(attn_bias.shape))
        mask = mask.unflatten(1, (H, G) if mask.shape[1] == Hq else (1, 1))
        if mask.dtype == torch.bool:
            mask = torch.where(mask, 0.0, float("-inf"))
        scores = scores + mask
    probabilities = torch.softmax(scores, dim=-1)
    if attn_bias is not None:
        probabilities = probabilities.masked_fill((mask == float("-inf")).all(dim=-1, keepdim=True), 0.0)
    return summed_products(probabilities, value.unsqueeze(2)).to(query.dtype).reshape(B, Hq, L, value.shape[3])


def _sdpa_arguments(query, key, value, attn_bias=None, dropout_p=0.0, is_causal=False,
                    return_debug_mask=False, *, scale=None):
    scale = 1.0 / math.sqrt(query.shape[-1]) if scale is None else scale
    return query, key, value, attn_bias, float(dropout_p), bool(is_causal), float(scale)


@triton.jit
def _within(i, limit: tl.constexpr):
    """Which of `i` a padded tile really holds: those under `limit`, or all of them where it is 0."""
    return i < limit if limit > 0 else i >= 0


@triton.jit
def _load_query(q_ptr, qbase, rm, QS: tl.constexpr, DA: tl.constexpr, DB: tl.constexpr, QROWS: tl.constexpr,
                DW: tl.constexpr, qx_ptr=None, qxbase=0, QXS: tl.constexpr = 0, qy_ptr=None):
    """Query rows `rm`, QS apart: their first DA columns, and the DB after them (DB 0: the first again), those at
    qx_ptr, QXS apart, where they are a tensor of their own, or the half of them there and the other at qy_ptr."""
    ra = tl.arange(0, DA)
    qp = q_ptr + qbase + rm[:, None] * QS + ra[None, :]
    if QROWS > 0 or DW > 0:
        q = tl.load(qp, mask=_within(rm, QROWS)[:, None] & _within(ra, DW)[None, :], other=0.0)
    else:
        q = tl.load(qp)
    qx = q
    if qy_ptr is not None:
        at = qxbase + rm[:, None] * QXS + tl.arange(0, DB // 2)[None, :]
        halves = tl.join(tl.load(qx_ptr + at), tl.load(qy_ptr + at))
        qx = tl.reshape(tl.permute(halves, (0, 2, 1)), (rm.shape[0], DB))
    elif DB > 0:
        rb = tl.arange(0, DB)
        if qx_ptr is None:
            bp = q_ptr + qbase + rm[:, None] * QS + DA + rb[None, :]
        else:
            bp = qx_ptr + qxbase + rm[:, None] * QXS + rb[None, :]
        if QROWS > 0 or DW > 0:
            qx = tl.load(bp, mask=_within(rm, QROWS)[:, None] & _within(DA + rb, DW)[None, :], other=0.0)
        else:
            qx = tl.load(bp)
    return q, qx


@triton.jit
def _load_key(k_ptr, kbase, n, KS: tl.constexpr, DA: tl.constexpr, DB: tl.constexpr, KEYS: tl.constexpr,
              DW: tl.constexpr, kx_ptr=None, kxbase=0, KXS: tl.constexpr = 0):
    """Keys `n`, KS apart: K^T's first DA rows, the DB after them (DB 0: the first again), those at kx_ptr, KXS apart,
    where they are a tensor of their own."""
    ra = tl.arange(0, DA)
    kp = k_ptr + kbase + n[None, :] * KS + ra[:, None]
    if KEYS > 0 or DW > 0:
        kt = tl.load(kp, mask=_within(n, KEYS)[None, :] & _within(ra, DW)[:, None], other=0.0)
    else:
        kt = tl.load(kp)
    kx = kt
    if DB > 0:
        rb = tl.arange(0, DB)
        if kx_ptr is None:
            bp = k_ptr + kbase + n[None, :] * KS + DA + rb[:, None]
        else:
            bp = kx_ptr + kxbase + n[None, :] * KXS + rb[:, None]
        if KEYS > 0 or DW > 0:
            kx = tl.load(bp, mask=_within(n, KEYS)[None, :] & _within(DA + rb, DW)[:, None], other=0.0)
        else:
            kx = tl.load(bp)
    return kt, kx


@triton.jit
def _load_value(v_ptr, vbase, n, VS: tl.constexpr, DV: tl.constexpr, KEYS: tl.constexpr, VW: tl.constexpr):
    """The values of keys `n`, VS apart."""
    rv = tl.arange(0, DV)
    vp = v_ptr + vbase + n[:, None] * VS + rv[None, :]
    if KEYS > 0 or VW > 0:
        return tl.load(vp, mask=_within(n, KEYS)[:, None] & _within(rv, VW)[None, :], other=0.0)
    return tl.load(vp)


@triton.jit
def _load_key_value(k_ptr, v_ptr, kbase, vbase, n, KS: tl.constexpr, VS: tl.constexpr, DA: tl.constexpr,
                    DB: tl.constexpr, DV: tl.constexpr, KEYS: tl.constexpr, DW: tl.constexpr, VW: tl.constexpr,
                    kx_ptr=None, kxbase=0, KXS: tl.constexpr = 0):
    """_load_key's two parts of keys `n` and _load_value's V."""
    kt, kx = _load_key(k_ptr, kbase, n, KS, DA, DB, KEYS, DW, kx_ptr, kxbase, KXS)
    return kt, kx, _load_value(v_ptr, vbase, n, VS, DV, KEYS, VW)


@triton.jit
def _score(q, qx, kt, kx, rm, n, DB: tl.constexpr, SCALE: tl.constexpr, DIAG: tl.constexpr,
           KEYS: tl.constexpr, QROWS: tl.constexpr, m_ptr=None, mbase=0, MQ: tl.constexpr = 0,
           MK: tl.constexpr = 0, MKIND: tl.constexpr = 0):
    """(scores of rows `rm` and keys `n`, -1e30 where masked; which the mask keeps, for MKIND): DIAG keeps the keys at or
    before the row, MKIND 1/2 those a boolean or additive mask at m_ptr allows, KEYS those a padded tile has (0: all)."""
    qk = tl.dot(q, kt, out_dtype=tl.float32)
    if DB > 0:
        qk += tl.dot(qx, kx, out_dtype=tl.float32)
    qk = qk * SCALE
    keep = qk
    if MKIND > 0:
        mp = m_ptr + mbase + rm[:, None] * MQ + n[None, :] * MK
        live = _within(rm, QROWS)[:, None] & _within(n, KEYS)[None, :]
    if MKIND == 1:
        keep = tl.load(mp, mask=live, other=1) != 0
        qk = tl.where(keep, qk, -1.0e30)
    elif MKIND == 2:
        bias = tl.load(mp, mask=live, other=0.0).to(tl.float32)
        keep = bias > -1.0e30
        qk = tl.where(keep, qk + bias, -1.0e30)
    if KEYS > 0:
        qk = tl.where(n[None, :] < KEYS, qk, -1.0e30)
    if DIAG:
        qk = tl.where(rm[:, None] >= n[None, :], qk, -1.0e30)
    return qk, keep


@triton.jit
def _weigh(q, qx, kt, kx, m_i, rm, n, DB: tl.constexpr, SCALE: tl.constexpr, DIAG: tl.constexpr,
           KEYS: tl.constexpr, QROWS: tl.constexpr, m_ptr=None, mbase=0, MQ: tl.constexpr = 0,
           MK: tl.constexpr = 0, MKIND: tl.constexpr = 0):
    """(each row's largest score so far, exp(score - it) for rows `rm` and keys `n`), masked as _score has them."""
    qk, keep = _score(q, qx, kt, kx, rm, n, DB, SCALE, DIAG, KEYS, QROWS, m_ptr, mbase, MQ, MK, MKIND)
    m_new = tl.maximum(m_i, tl.max(qk, axis=1))
    p = tl.exp(qk - m_new[:, None])
    if MKIND > 0:
        p = tl.where(keep, p, 0.0)
    return m_new, p


@triton.jit
def _attend(q, qx, m_i, l_i, acc, k_ptr, v_ptr, kbase, vbase, rm, n, KS: tl.constexpr, VS: tl.constexpr,
            DA: tl.constexpr, DB: tl.constexpr, DV: tl.constexpr, SCALE: tl.constexpr, DIAG: tl.constexpr,
            KEYS: tl.constexpr, DW: tl.constexpr, VW: tl.constexpr, QROWS: tl.constexpr, m_ptr=None, mbase=0,
            MQ: tl.constexpr = 0, MK: tl.constexpr = 0, MKIND: tl.constexpr = 0, kx_ptr=None, kxbase=0,
            KXS: tl.constexpr = 0):
    """One KV block's online-softmax step for query rows `rm`, keys `n` (a key KS, a value VS apart): DIAG
    keeps the keys at or before the row, MKIND 1/2 those a boolean or additive mask at m_ptr allows, KEYS and
    DW/VW those a padded tile has (0: none)."""
    kt, kx, v = _load_key_value(k_ptr, v_ptr, kbase, vbase, n, KS, VS, DA, DB, DV, KEYS, DW, VW, kx_ptr, kxbase, KXS)
    m_new, p = _weigh(q, qx, kt, kx, m_i, rm, n, DB, SCALE, DIAG, KEYS, QROWS, m_ptr, mbase, MQ, MK, MKIND)
    alpha = tl.exp(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
    return m_new, l_i, acc


@triton.jit
def _prefill_kernel(q_ptr, k_ptr, v_ptr, o_ptr, m_ptr, HQ: tl.constexpr, G: tl.constexpr,
                    LP: tl.constexpr, SP: tl.constexpr, DA: tl.constexpr, DB: tl.constexpr,
                    DV: tl.constexpr, BQ: tl.constexpr, BKV: tl.constexpr, CAUSAL: tl.constexpr,
                    SCALE: tl.constexpr,
                    QROWS: tl.constexpr, KEYS: tl.constexpr, DW: tl.constexpr, VW: tl.constexpr,
                    MKIND: tl.constexpr,
                    QB: tl.constexpr, QH: tl.constexpr, QS: tl.constexpr, KB: tl.constexpr, KH: tl.constexpr,
                    KS: tl.constexpr, VB: tl.constexpr, VH: tl.constexpr, VS: tl.constexpr, OB: tl.constexpr,
                    OH: tl.constexpr, OS: tl.constexpr, MB: tl.constexpr = 0, MH: tl.constexpr = 0,
                    MQ: tl.constexpr = 0, MK: tl.constexpr = 0, qx_ptr=None, kx_ptr=None,
                    QXB: tl.constexpr = 0, QXH: tl.constexpr = 0, QXS: tl.constexpr = 0,
                    KXB: tl.constexpr = 0, KXH: tl.constexpr = 0, KXS: tl.constexpr = 0, qy_ptr=None):
    """One (batch, query head) a program, LP query rows over SP keys; q, k, v, o and the MKIND (0: none) mask
    at m_ptr each by its batch, head and row strides, a row's last dimension contiguous, so a transposed view
    is read where it lies; the DB columns of q and k are at qx_ptr and kx_ptr where those are given. QROWS, KEYS, DW and VW (0: none) are what the padding is masked back to."""
    pid = tl.program_id(0)
    b = pid // HQ
    h = pid % HQ
    qbase = b * QB + h * QH
    kbase = b * KB + (h // G) * KH
    qxbase = b * QXB + h * QXH
    kxbase = b * KXB + (h // G) * KXH
    vbase = b * VB + (h // G) * VH
    mbase = b * MB + h * MH
    rn = tl.arange(0, BKV)
    rv = tl.arange(0, DV)
    for qb in tl.static_range(LP // BQ):
        rm = qb * BQ + tl.arange(0, BQ)
        q, qx = _load_query(q_ptr, qbase, rm, QS, DA, DB, QROWS, DW, qx_ptr, qxbase, QXS, qy_ptr)
        m_i = tl.full((BQ,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((BQ,), dtype=tl.float32)
        acc = tl.zeros((BQ, DV), dtype=tl.float32)
        if CAUSAL:
            for start in range(0, qb * BQ, BKV):
                m_i, l_i, acc = _attend(q, qx, m_i, l_i, acc, k_ptr, v_ptr, kbase, vbase, rm, start + rn,
                                        KS, VS, DA, DB, DV, SCALE, False, KEYS, DW, VW, QROWS, m_ptr, mbase,
                                        MQ, MK, MKIND, kx_ptr, kxbase, KXS)
            m_i, l_i, acc = _attend(q, qx, m_i, l_i, acc, k_ptr, v_ptr, kbase, vbase, rm, qb * BQ + rn,
                                    KS, VS, DA, DB, DV, SCALE, True, KEYS, DW, VW, QROWS, m_ptr, mbase,
                                    MQ, MK, MKIND, kx_ptr, kxbase, KXS)
        else:
            for start in range(0, SP, BKV):
                m_i, l_i, acc = _attend(q, qx, m_i, l_i, acc, k_ptr, v_ptr, kbase, vbase, rm, start + rn,
                                        KS, VS, DA, DB, DV, SCALE, False, KEYS, DW, VW, QROWS, m_ptr, mbase,
                                        MQ, MK, MKIND, kx_ptr, kxbase, KXS)
        op = o_ptr + b * OB + h * OH + rm[:, None] * OS + rv[None, :]
        out = (acc / l_i[:, None]).to(o_ptr.dtype.element_ty)
        if QROWS > 0 or VW > 0:
            tl.store(op, out, mask=_within(rm, QROWS)[:, None] & _within(rv, VW)[None, :])
        else:
            tl.store(op, out)


_prefill_kernel.scoped_bytes = SPLASH_SCOPED_BYTES
_prefill_kernel.scratchpad_args = ("q_ptr", "k_ptr", "v_ptr", "o_ptr", "qx_ptr", "kx_ptr", "qy_ptr")


@triton.jit
def _scores_kernel(q_ptr, k_ptr, s_ptr, m_ptr, HQ: tl.constexpr, G: tl.constexpr, LP: tl.constexpr, SP: tl.constexpr,
                   DA: tl.constexpr, DB: tl.constexpr, BQ: tl.constexpr, BKV: tl.constexpr, CAUSAL: tl.constexpr,
                   SCALE: tl.constexpr, QROWS: tl.constexpr, KEYS: tl.constexpr, DW: tl.constexpr,
                   MKIND: tl.constexpr, QB: tl.constexpr, QH: tl.constexpr, QS: tl.constexpr, KB: tl.constexpr,
                   KH: tl.constexpr, KS: tl.constexpr, MB: tl.constexpr = 0, MH: tl.constexpr = 0,
                   MQ: tl.constexpr = 0, MK: tl.constexpr = 0, qx_ptr=None, kx_ptr=None, QXB: tl.constexpr = 0,
                   QXH: tl.constexpr = 0, QXS: tl.constexpr = 0, KXB: tl.constexpr = 0, KXH: tl.constexpr = 0,
                   KXS: tl.constexpr = 0, qy_ptr=None):
    """The masked scores of every head of a batch, a program, at s_ptr, LP rows of SP a head: the fusion XLA makes
    before an online-softmax, which scales the query, not the larger product. The arguments are _prefill_kernel's; the
    query's rotary halves come from DRAM, their tokens over the lanes, which a slot of three dimensions does not hold."""
    b = tl.program_id(0)
    rn = tl.arange(0, BKV)
    for h in range(0, HQ):
        for qb in tl.static_range(LP // BQ):
            rm = qb * BQ + tl.arange(0, BQ)
            q, qx = _load_query(q_ptr, b * QB + h * QH, rm, QS, DA, DB, QROWS, DW, qx_ptr, b * QXB + h * QXH, QXS,
                                qy_ptr)
            q, qx = (q.to(tl.float32) * SCALE).to(q.dtype), (qx.to(tl.float32) * SCALE).to(qx.dtype)
            for kb in tl.static_range(SP // BKV):
                n = kb * BKV + rn
                kt, kx = _load_key(k_ptr, b * KB + (h // G) * KH, n, KS, DA, DB, KEYS, DW, kx_ptr,
                                   b * KXB + (h // G) * KXH, KXS)
                qk, _ = _score(q, qx, kt, kx, rm, n, DB, 1.0, CAUSAL, KEYS, QROWS, m_ptr, b * MB + h * MH, MQ, MK,
                               MKIND)
                tl.store(s_ptr + ((b * HQ + h) * LP + rm[:, None]) * SP + n[None, :], qk.to(s_ptr.dtype.element_ty))


_scores_kernel.scoped_bytes = SPLASH_SCOPED_BYTES
_scores_kernel.scratchpad_args = ("q_ptr", "k_ptr", "s_ptr", "kx_ptr")


@triton.jit
def _online_softmax_kernel(s_ptr, v_ptr, o_ptr, HQ: tl.constexpr, G: tl.constexpr, LP: tl.constexpr,
                           SP: tl.constexpr, DV: tl.constexpr, BQ: tl.constexpr, BKV: tl.constexpr,
                           QROWS: tl.constexpr, KEYS: tl.constexpr, VW: tl.constexpr, MKIND: tl.constexpr,
                           VB: tl.constexpr, VH: tl.constexpr, VS: tl.constexpr, OB: tl.constexpr, OH: tl.constexpr,
                           OS: tl.constexpr):
    """XLA's online-softmax: the values of every head of a batch, a program, summed by the softmax of _scores_kernel's
    scores at s_ptr, its exp in the scores' own type and a row's sum in f32, which the
    lanes fold; each row is divided by one reciprocal. The other arguments are _prefill_kernel's."""
    b = tl.program_id(0)
    rn = tl.arange(0, BKV)
    rv = tl.arange(0, DV)
    for h in range(0, HQ):
        for qb in tl.static_range(LP // BQ):
            rm = qb * BQ + tl.arange(0, BQ)
            m_i = tl.full((BQ,), -1.0e30, dtype=tl.float32)
            l_i = tl.zeros((BQ,), dtype=tl.float32)
            acc = tl.zeros((BQ, DV), dtype=tl.float32)
            for kb in tl.static_range(SP // BKV):
                n = kb * BKV + rn
                qk = tl.load(s_ptr + ((b * HQ + h) * LP + rm[:, None]) * SP + n[None, :])
                v = _load_value(v_ptr, b * VB + (h // G) * VH, n, VS, DV, KEYS, VW)
                m_new = tl.maximum(m_i, tl.max(qk, axis=1))
                p = tl.exp(qk - m_new.to(qk.dtype)[:, None])
                if MKIND > 0:
                    p = tl.where(qk > -9.0e29, p, 0.0)
                alpha = tl.exp(m_i - m_new)
                l_i = l_i * alpha + tl.sum(p.to(tl.float32), axis=1)
                acc = acc * alpha[:, None] + tl.dot(p, v, out_dtype=tl.float32)
                m_i = m_new
            op = o_ptr + b * OB + h * OH + rm[:, None] * OS + rv[None, :]
            out = (acc * (1.0 / l_i)[:, None]).to(o_ptr.dtype.element_ty)
            if QROWS > 0 or VW > 0:
                tl.store(op, out, mask=_within(rm, QROWS)[:, None] & _within(rv, VW)[None, :])
            else:
                tl.store(op, out)


_online_softmax_kernel.scoped_bytes = SPLASH_SCOPED_BYTES
_online_softmax_kernel.scratchpad_args = ("s_ptr", "v_ptr", "o_ptr")


@triton.jit
def _prefill_heads_kernel(q_ptr, k_ptr, v_ptr, o_ptr, m_ptr, HEADS: tl.constexpr, HQ: tl.constexpr,
                          G: tl.constexpr, LP: tl.constexpr, SP: tl.constexpr, DA: tl.constexpr, DB: tl.constexpr,
                          DV: tl.constexpr, BQ: tl.constexpr, BKV: tl.constexpr, CAUSAL: tl.constexpr,
                          SCALE: tl.constexpr,
                          QROWS: tl.constexpr, KEYS: tl.constexpr, DW: tl.constexpr, VW: tl.constexpr,
                          MKIND: tl.constexpr,
                          QB: tl.constexpr, QH: tl.constexpr, QS: tl.constexpr, KB: tl.constexpr, KH: tl.constexpr,
                          KS: tl.constexpr, VB: tl.constexpr, VH: tl.constexpr, VS: tl.constexpr, OB: tl.constexpr,
                          OH: tl.constexpr, OS: tl.constexpr, MB: tl.constexpr = 0, MH: tl.constexpr = 0,
                          MQ: tl.constexpr = 0, MK: tl.constexpr = 0):
    """_prefill_kernel for a sequence that is one block of queries and of keys: HEADS heads of a batch a program, all
    their probabilities before the first sum of values, so one head's exp runs beside the next one's product."""
    pid = tl.program_id(0)
    b = pid * HEADS // HQ
    first = pid * HEADS % HQ
    rm = tl.arange(0, BQ)
    rn = tl.arange(0, BKV)
    rv = tl.arange(0, DV)
    queries, keys, values, weights, totals, outs = (), (), (), (), (), ()
    for i in tl.static_range(HEADS):
        h = first + i
        q, qx = _load_query(q_ptr, b * QB + h * QH, rm, QS, DA, DB, QROWS, DW)
        kt, kx, v = _load_key_value(k_ptr, v_ptr, b * KB + (h // G) * KH, b * VB + (h // G) * VH, rn, KS, VS,
                                    DA, DB, DV, KEYS, DW, VW)
        queries += ((q, qx),)
        keys += ((kt, kx),)
        values += (v,)
    for i in tl.static_range(HEADS):
        m_i = tl.full((BQ,), -1.0e30, dtype=tl.float32)
        _, p = _weigh(queries[i][0], queries[i][1], keys[i][0], keys[i][1], m_i, rm, rn, DB, SCALE, CAUSAL, KEYS,
                      QROWS, m_ptr, b * MB + (first + i) * MH, MQ, MK, MKIND)
        totals += (tl.sum(p, axis=1),)
        weights += (p.to(q_ptr.dtype.element_ty),)
    for i in tl.static_range(HEADS):
        acc = tl.dot(weights[i], values[i], out_dtype=tl.float32)
        outs += ((acc / totals[i][:, None]).to(o_ptr.dtype.element_ty),)
    for i in tl.static_range(HEADS):
        op = o_ptr + b * OB + (first + i) * OH + rm[:, None] * OS + rv[None, :]
        if QROWS > 0 or VW > 0:
            tl.store(op, outs[i], mask=_within(rm, QROWS)[:, None] & _within(rv, VW)[None, :])
        else:
            tl.store(op, outs[i])


_prefill_heads_kernel.scratchpad_args = ("q_ptr", "k_ptr", "v_ptr", "o_ptr")


@triton.jit
def _decode_kernel(q_ptr, k_ptr, v_ptr, o_ptr, m_ptr, HKV: tl.constexpr, G: tl.constexpr,
                   GP: tl.constexpr, S: tl.constexpr, SP: tl.constexpr, D: tl.constexpr,
                   DA: tl.constexpr, DB: tl.constexpr, DV: tl.constexpr, DVT: tl.constexpr,
                   BKV: tl.constexpr, SCALE: tl.constexpr, KEYS: tl.constexpr, DW: tl.constexpr,
                   VW: tl.constexpr, MKIND: tl.constexpr = 0, MB: tl.constexpr = 0,
                   MH: tl.constexpr = 0, MK: tl.constexpr = 0):
    """q and K rows are D wide and covered by DA + DB (DB 0, or MLA's rope part), V rows DVT covered by DV; a
    row is a query head, so the MKIND (0: none) mask at m_ptr is read at the head its row is, its one query
    row at 0. The KV steps run to SP, and KEYS, DW, VW (0: none) are what that padding is masked back to."""
    pid = tl.program_id(0)
    rg = tl.arange(0, GP)
    ra = tl.arange(0, DA)
    rv = tl.arange(0, DV)
    rows = rg[:, None] < G
    qbase = pid * (G * D)
    kbase = pid * (S * D)
    vbase = pid * (S * DVT)
    mbase = (pid // HKV) * MB + ((pid % HKV) * G + tl.where(rows, rg[:, None], 0)) * MH
    pos = tl.full((GP,), S - 1, dtype=tl.int32)
    qp = q_ptr + qbase + rg[:, None] * D + ra[None, :]
    if DW > 0:
        q = tl.load(qp, mask=rows & (ra < DW)[None, :], other=0.0)
    else:
        q = tl.load(qp, mask=rows, other=0.0)
    qx = q
    if DB > 0:
        rb = tl.arange(0, DB)
        bp = q_ptr + qbase + rg[:, None] * D + DA + rb[None, :]
        if DW > 0:
            qx = tl.load(bp, mask=rows & (DA + rb < DW)[None, :], other=0.0)
        else:
            qx = tl.load(bp, mask=rows, other=0.0)
    m_i = tl.full((GP,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((GP,), dtype=tl.float32)
    acc = tl.zeros((GP, DV), dtype=tl.float32)
    for start in range(0, SP, BKV):
        m_i, l_i, acc = _attend(q, qx, m_i, l_i, acc, k_ptr, v_ptr, kbase, vbase, pos,
                                start + tl.arange(0, BKV), D, DVT, DA, DB, DV, SCALE,
                                False, KEYS, DW, VW, 0, m_ptr, mbase, 0, MK, MKIND)
    op = o_ptr + pid * (G * DVT) + rg[:, None] * DVT + rv[None, :]
    out = (acc / l_i[:, None]).to(o_ptr.dtype.element_ty)
    if VW > 0:
        tl.store(op, out, mask=rows & (rv < VW)[None, :])
    else:
        tl.store(op, out, mask=rows)


_DOT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

SPLASH_BLOCK = 1024

SPLASH_TOKENS = 512

RPA_BLOCK = 2048

SEMAPHORES = 64


def _register_rows(dtype):
    """Rows of `dtype` in one vector register, the least a dot dimension is padded to."""
    return int(config.CONFIG_MACHINE.vlen_bits) // (8 * dtype.itemsize)


def _prefill_tiles(BQ, BKV, D, esize, causal, DV=None, extra=0):
    """One query block's tiles: q, K^T, V, f32 scores, p, the f32 accumulators, the output; `extra`
    more f32 score tiles (a mask's, a padded shape's)."""
    DV = D if DV is None else DV
    tiles = [(BQ, D, esize), (D, BKV, esize), (BKV, DV, esize), (BQ, BKV, esize), (BQ, DV, esize)]
    tiles += [(BQ, BKV, 4)] * ((5 if causal else 4) + extra) + [(BQ, DV, 4)] * 4
    return tiles


def _decode_tiles(GP, BKV, DK, DV, esize, extra=0):
    """The tiles one KV step of _decode_kernel creates: q, K^T DK wide, the rest as prefill's at DV."""
    return [(GP, DK, esize), (DK, BKV, esize)] + _prefill_tiles(GP, BKV, DV, esize, False, extra=extra)[2:]


def _enumerate_head_splits(D, rows):
    """Every (DA, DB) a dot can take a head of `D` as: powers of two of whole `rows`-row registers, DB 0
    or one more, together covering D -- what they cover past it a zero-padded q contributes nothing for."""
    top = max(rows, next_power_of_2(D))
    widths = [w for w in (rows << i for i in range(top.bit_length())) if w <= top]
    return [(da, db) for da in widths for db in (0, *widths) if da + db >= D]


def _choose_head_split(D, rows):
    """k's head dimension as DA + DB: the fewest rounds of the lanes, which is what the matrix unit takes at once, one
    dot before two, then the narrowest cover, the wider DA first."""
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    return min(_enumerate_head_splits(D, rows), key=lambda s: (
        ceildiv(s[0], lanes) + ceildiv(s[1], lanes), 1 if s[1] else 0, s[0] + s[1], -s[0]))


def _prefill_cap(n, rows):
    """The most rows of a block over an extent of `n`: SPLASH_BLOCK, or what covers it."""
    return min(SPLASH_BLOCK, max(rows, next_power_of_2(n)))


def _choose_prefill_blocks(L, S, DP, DVP, esize, causal, extra, rows):
    """BQ over L and BKV over S, each a power of two from min(SPLASH_BLOCK, what covers it) down to one
    row a lane, halved together until one query block's tiles fit the scratchpad; None when none does."""
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    qcap, kcap = _prefill_cap(L, rows), _prefill_cap(S, rows)
    qfloor, kfloor = min(qcap, lanes), min(kcap, lanes)
    for t in range(max(qcap // qfloor, kcap // kfloor).bit_length()):
        bq, bkv = max(qfloor, qcap >> t), max(kfloor, kcap >> t)
        if fits_scratchpad(_prefill_tiles(bq, bkv, DP, esize, causal, DVP, extra)):
            return bq, bkv
    return None


def _choose_heads(Hq, tokens, tiles, loads):
    """The heads a program takes at once: one from SPLASH_TOKENS on, the shortest the v6e's dumps show in Splash (at 128
    they show fusions; two heads of 1,024 spill vector registers). Below, the most that divide Hq whose `tiles` a head
    fit the scratchpad together and whose `loads` a head stay within SEMAPHORES, a program's in PTB's togsim.hpp."""
    return 1 if tokens >= SPLASH_TOKENS else max(n for n in range(1, Hq + 1) if Hq % n == 0 and (
        n == 1 or n * loads <= SEMAPHORES and fits_scratchpad(tiles * n)))


def _choose_decode_step(GP, S, DP, DVP, esize, extra, rows):
    """The KV step: a power of two up to RPA_BLOCK, halved until one step's tiles fit the scratchpad."""
    kcap = min(RPA_BLOCK, max(rows, next_power_of_2(S)))
    for t in range((kcap // rows).bit_length()):
        bkv = max(rows, kcap >> t)
        if fits_scratchpad(_decode_tiles(GP, bkv, DP, DVP, esize, extra)):
            return bkv
    return None


def _padding_masks(L, LP, S, SP, D, DP, DV, DVP):
    """What a kernel masks the padding it was handed back to: each true extent where its tile is
    wider, 0 where it is not -- and a 0 is what tells the kernel to read that axis unmasked."""
    QROWS, KEYS, DW, VW = (n if n != p else 0
                           for n, p in ((L, LP), (S, SP), (D, DP), (DV, DVP)))
    return {"QROWS": QROWS, "KEYS": KEYS, "DW": DW, "VW": VW}


def _refuse_bias(query, key, bias):
    """A Decline for a mask neither fused kernel can read -- a dtype no dot takes, or axes that are
    not [B, Hq, L, S] with every broadcast one a 1 -- and None for a mask they can."""
    want = (query.shape[0], query.shape[1], query.shape[2], key.shape[2])
    if bias.dtype != torch.bool and bias.dtype not in _DOT_DTYPES:
        return Decline(f"a mask of {bias.dtype}")
    if bias.dim() > 4:
        return Decline(f"a {bias.dim()}-D mask")
    got = (1,) * (4 - bias.dim()) + tuple(bias.shape)
    if any(n not in (1, w) for n, w in zip(got, want)):
        return Decline(f"a mask of {got}, which is not {want} with its broadcast axes 1")
    return None


def _bias_as_strides(bias, want):
    """(the mask, its MKIND, its batch/head/row/key strides) for the fused kernels: a broadcast axis
    carries stride 0, so one row or one head is read for all of them; (None, 0, zeros) for no mask."""
    if bias is None:
        return None, 0, (0, 0, 0, 0)
    m = bias.contiguous()
    shape = (1,) * (4 - m.dim()) + tuple(m.shape)
    strides = (0,) * (4 - m.dim()) + tuple(m.stride())
    return (m, 1 if m.dtype == torch.bool else 2,
            tuple(0 if n == 1 and w != 1 else t for n, t, w in zip(shape, strides, want)))


def fused_plan(query, key, value, is_causal, masked=False, split=None):
    """The fused kernel and its blocks, or a Decline. Query rows, keys and both head widths are padded to
    the blocks a dot takes and masked back, so a shape is declined for what the kernel cannot state (a
    top-left causal L != S, a scratchpad it overruns), not for its size. APART: the scores are a kernel of their own, as
    on the v6e for values not as wide as the keys (DeepSeek's), which its one-kernel attention is not seen to take."""
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4 or value.shape[:3] != key.shape[:3]:
        return Decline("q, k, v not 4-D, or v's batch, heads or S not k's")
    dtype = query.dtype
    if dtype not in _DOT_DTYPES or key.dtype != dtype or value.dtype != dtype:
        return Decline(f"q {dtype}, k {key.dtype}, v {value.dtype}")
    B, Hq, L, D = query.shape
    H, S, DV = key.shape[1], key.shape[2], value.shape[3]
    if H == 0 or Hq % H or key.shape[0] != B or key.shape[3] != D:
        return Decline(f"{H} KV heads for {Hq} query heads, or k's batch or D not q's")
    if min(B, Hq, L, S, D, DV) < 1:
        return Decline(f"an empty B {B}, Hq {Hq}, L {L}, S {S}, k's D {D} or v's {DV}")
    if is_causal and L != S:
        return Decline(f"a top-left causal L {L} that is not S {S}")
    rows = _register_rows(dtype)
    DA, DB = split or _choose_head_split(D, rows)
    DVP = max(rows, next_power_of_2(DV))
    esize = dtype.itemsize
    exact = DA + DB == D and DVP == DV and is_power_of_2(S) and S >= rows
    extra = 2 if masked else 0
    if L == 1 and S != 1:
        GP = max(rows, next_power_of_2(Hq // H))
        BKV = _choose_decode_step(GP, S, DA + DB, DVP, esize, extra + (0 if exact else 2), rows)
        if BKV is None:
            return Decline(f"a KV step of {rows} overruns the scratchpad budget")
        sp = ceildiv(S, BKV) * BKV
        return {"kernel": _decode_kernel, "GP": GP, "DA": DA, "DB": DB, "DV": DVP, "BKV": BKV, "SP": sp,
                **_padding_masks(1, 1, S, sp, D, DA + DB, DV, DVP)}
    extra += 0 if exact and is_power_of_2(L) and L >= rows else 2
    blocks = _choose_prefill_blocks(L, S, DA + DB, DVP, esize, is_causal, extra, rows)
    if blocks is None:
        return Decline(f"no query block of L {L} over S {S} fits the scratchpad budget")
    bq, bkv = blocks
    lp, sp = ceildiv(L, bq) * bq, ceildiv(S, bkv) * bkv
    one_block = lp == bq and sp == bkv
    apart = DV != D and max(L, S) >= SPLASH_TOKENS
    heads = _choose_heads(Hq, max(L, S), _prefill_tiles(bq, bkv, DA + DB, esize, is_causal, DVP, extra),
                          3 + 2 * (DB > 0) + masked) if one_block else 1
    return {"kernel": _prefill_kernel, "HEADS": heads, "APART": apart, "DA": DA, "DB": DB, "DV": DVP, "BQ": bq,
            "BKV": bkv, "LP": lp, "SP": sp, **_padding_masks(L, lp, S, sp, D, DA + DB, DV, DVP)}


def _math(query, key, value, attn_bias=None, dropout_p=0.0, is_causal=False, *, scale=None):
    """SDPA by its math backend's op: masks, dropout, top-left is_causal; differentiable."""
    return torch.ops.aten._scaled_dot_product_attention_math(
        query, key, value, attn_bias, dropout_p, is_causal, None, scale=scale,
        enable_gqa=query.size(-3) != key.size(-3))[0]

