"""SDPA's overrideable op on the npu: a splash-style prefill, or, for one query row over a headwise KV cache (a
tokenwise one: attention_tokenwise.py) and a short prefill (_choose_form), its math left to Inductor's fusions, or the
scores and an online-softmax (online_softmax.py), where `fused_plan` takes the call; the math backend's op elsewhere."""

import math
from typing import Optional

import torch
import triton
import triton.language as tl
from torch._prims_common import get_computation_dtype
from torch.library import wrap_triton
from torch._inductor.runtime.runtime_utils import ceildiv, is_power_of_2, next_power_of_2
from torch.utils.flop_counter import register_flop_formula
from triton.experimental.gluon.language import BlockedLayout
from triton.language.extra.pytorchsim import layout_constraint

from pytorchsim import config
from pytorchsim.frontend.decomposition.matmul import summed_by_row, summed_products
from pytorchsim.frontend.decomposition.softmax import ROW, maximum
from pytorchsim.frontend.inductor import memory_space_assignment
from pytorchsim.frontend.inductor.attention_fusion import Attention
from pytorchsim.frontend.inductor.triton_kernels import fits_scratchpad, online_softmax
from pytorchsim.frontend.inductor.lowering import NpuLowering, Decline
from pytorchsim.frontend.inductor.triton_kernels.online_softmax import _within

SPLASH_SCOPED_BYTES = (64 << 20) - (32 << 10)

SPLASH_STEPS = (1024, 768, 512, 256)

LOG2_E = tl.constexpr(math.log2(math.e))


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

    def plan(self, query, key, value, attn_bias, dropout_p, is_causal, scale):
        """Dropout declines (the op can be called directly with it), as does a mask whose axes neither
        kernel can read."""
        if dropout_p:
            return Decline(f"a dropout of {dropout_p}")
        refused = _refuse_bias(query, key, attn_bias) if attn_bias is not None else None
        if refused is not None:
            return refused
        return fused_plan(query, key, value, is_causal, masked=attn_bias is not None)

    def impl(self, plan, query, key, value, attn_bias, dropout_p, is_causal, scale):
        B, Hq, L, D = query.shape
        H, S, DV = key.shape[1], key.shape[2], value.shape[3]
        if plan["kernel"] in (_decode_kernel, _fusions):
            return _fusions(query, key, value, attn_bias, is_causal, scale)
        if plan["kernel"] is online_softmax.launch:
            return self.apart(plan, [query], [key], value, attn_bias, is_causal, scale)
        q, k, v = (t if t.stride(-1) == 1 and not is_causal else t.contiguous() for t in (query, key, value))
        o = q.new_empty(B, Hq, L, DV)
        m, kind, mstride = _bias_as_strides(attn_bias, (B, Hq, L, S))
        qs, ks, vs, os_ = q.stride()[:3], k.stride()[:3], v.stride()[:3], o.stride()[:3]
        lanes = int(config.CONFIG_MACHINE.vector_lanes)
        wrap_triton(_prefill_kernel)[(B * Hq, 1, 1)](
            q, k, v, o, m, LANES=lanes if min(plan["BKV"], plan["DV"]) >= lanes else 0, HQ=Hq, G=Hq // H,
            LP=plan["LP"], SP=plan["SP"], DA=plan["DA"], DB=plan["DB"], DV=plan["DV"], BQ=plan["BQ"], BKV=plan["BKV"],
            QBLOCK=plan["QBLOCK"], KBLOCK=plan["KBLOCK"], STEP=plan["STEP"], CAUSAL=is_causal, SCALE=scale,
            QROWS=plan["QROWS"], KEYS=plan["KEYS"], DW=plan["DW"], VW=plan["VW"], MKIND=kind,
            QB=qs[0], QH=qs[1], QS=qs[2], KB=ks[0], KH=ks[1], KS=ks[2], VB=vs[0], VH=vs[1], VS=vs[2],
            OB=os_[0], OH=os_[1], OS=os_[2], MB=mstride[0], MH=mstride[1], MQ=mstride[2], MK=mstride[3])
        return o

    def apart(self, plan, query, key, value, attn_bias, is_causal, scale):
        """The scores of a query and a key in parts, and their online-softmax over the values, which XLA slices out of
        the product that makes them with the keys."""
        query, key = ([t if t.stride(-1) == 1 else t.contiguous() for t in ts] for ts in (query, key))
        B, Hq, L, _ = query[0].shape
        H, S, DV = value.shape[1:]
        return online_softmax.launch(query, key, value.contiguous(), _bias_as_strides(attn_bias, (B, Hq, L, S)),
                                     value.new_empty(B, Hq, L, DV), Hq // H, plan["DA"], plan["DB"], plan["DV"],
                                     is_causal, scale)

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
    """FusedSDPA of a query and a key in the same two parts: the scores before an online-softmax read each where it
    lies, if their dot takes the two widths, the query's second also as two halves; any other call joins them."""
    name = "sdpa_in_parts"
    ops = (torch.ops.torchsim.sdpa_in_parts.default,)

    def arguments(self, op, *args):
        return args

    def plan(self, query, key, value, *rest):
        return super().plan(torch.cat(query, -1), torch.cat(key, -1), value, *rest)

    def impl(self, plan, query, key, value, attn_bias, dropout_p, is_causal, scale):
        widths = tuple(t.shape[-1] for t in key)
        if plan["kernel"] is online_softmax.launch and widths in _enumerate_head_splits(
                sum(widths), _register_rows(value.dtype)):
            if len({t.stride() for t in query[1:]}) > 1:
                query = [query[0], torch.cat(query[1:], -1)]
            plan = {**plan, "DA": widths[0], "DB": widths[1]}
            return self.apart(plan, query, key, value, attn_bias, is_causal, scale)
        return super().impl(plan, torch.cat(query, -1), torch.cat(key, -1), value, attn_bias, dropout_p, is_causal,
                            scale)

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


def _fusions(query, key, value, attn_bias, is_causal, scale):
    """SDPA's math in the dtypes TorchTPU's has them: the scores and the probabilities as the operands are, between them
    the exponentials and their sum in f32. A KV head is read by its G query heads, which are a dimension of a product's
    rows, not copied for each. A product of one row, or of fewer heads and rows than half the lanes each, is a sum,
    as XLA's ShouldStrengthReduceDotToReduce has it, and then the probabilities and their product with the values have
    the query heads, though the sums have the KV heads. A row with every key masked has probabilities of 0. The product
    with the values subtracts the rows' maxima again, or reads the differences from a buffer, and the kernel of the sums
    computes the scores again, or first, as attention_fusion.py has it; under a mask argument, whose reads that does not
    count, both read the scores."""
    B, Hq, L, D = query.shape
    H, G, S, dtype = key.shape[1], Hq // key.shape[1], key.shape[2], query.dtype

    few = int(config.CONFIG_MACHINE.vector_lanes) // 2
    summed = G * L == 1 or B * H > 1 and max(B * H, G * L) < few

    def product(a, b):
        if G > 1:
            return torch.ops.torchsim.rows_mm(a, b)
        return torch.matmul(a.reshape(B, H, L, a.shape[-1]), b).reshape(B, H, 1, L, b.shape[-1])

    scaled = query.reshape(B, H, G, L, D) * scale

    def scored():
        return summed_by_row(scaled, key.unsqueeze(2)).to(dtype) if summed else product(scaled, key.mT)

    again, with_matmul = True, False
    if not summed and attn_bias is None and dtype.itemsize == 2 and min(B * Hq, L, S) > 1 and S <= ROW:
        again, with_matmul = Attention(B * Hq, B * H, L, S, D, is_causal).fusions()
    scores = scored()
    masked = lambda x: x
    if is_causal:
        rows, keys = (torch.arange(n, device=query.device).view(shape).expand(scores.shape)
                      for n, shape in ((L, (L, 1)), (S, (S,))))
        masked = lambda x: torch.where(rows < keys, float("-inf"), x)
        scores = masked(scores)
    if attn_bias is not None:
        mask = attn_bias.reshape((1,) * (4 - attn_bias.dim()) + tuple(attn_bias.shape))
        mask = mask.unflatten(1, (H, G) if mask.shape[1] == Hq else (1, 1))
        if mask.dtype == torch.bool:
            mask = torch.where(mask, 0.0, float("-inf"))
        scores = scores + mask.to(dtype).clamp(min=torch.finfo(dtype).min)
    raised = lambda x: x.to(get_computation_dtype(dtype)).exp()
    if again:
        highest = maximum(scores, -1)
        folded = masked(scored()) if with_matmul else scores
        less = folded - (maximum(folded, -1, with_matmul) if with_matmul else highest)
        total = raised(less).sum(dim=-1, keepdim=True)
        by_head = summed and min(H, G) > 1
        if by_head:
            scores, highest, total = (x.flatten(1, 2) for x in (scores, highest, total))
        weights = raised(scores - highest)
    else:
        less, by_head = torch.ops.torchsim.made_once(scores - maximum(scores, -1, with_matmul)), False
        weights, total = raised(less), raised(less).sum(dim=-1, keepdim=True)
    probabilities = weights / total
    if attn_bias is not None:
        hidden = (mask == float("-inf")).all(dim=-1, keepdim=True)
        probabilities = probabilities.masked_fill(hidden.flatten(1, 2) if by_head else hidden, 0.0)
    probabilities = probabilities.to(dtype)
    if by_head:
        repeated = value.unsqueeze(2).expand(B, H, G, S, value.shape[3]).reshape(B, Hq, S, value.shape[3])
        return summed_products(torch.ops.torchsim.made_once(probabilities), repeated).to(dtype)
    out = summed_products(probabilities, value.unsqueeze(2)).to(dtype) if summed else product(probabilities, value)
    return out.reshape(B, Hq, L, value.shape[3])


def _sdpa_arguments(query, key, value, attn_bias=None, dropout_p=0.0, is_causal=False,
                    return_debug_mask=False, *, scale=None):
    scale = 1.0 / math.sqrt(query.shape[-1]) if scale is None else scale
    return query, key, value, attn_bias, float(dropout_p), bool(is_causal), float(scale)


@triton.jit
def _held(i, start, step: tl.constexpr, tile: tl.constexpr, limit: tl.constexpr):
    """Which rows `i` of a tile from `start` on are its own: its first `step`, none from `limit` on (0: no limit)."""
    if step < tile and limit > 0:
        return (i < step) & (start + i < limit)
    elif step < tile:
        return i < step
    else:
        return _within(start + i, limit)


@triton.jit
def _load_query(q_ptr, qbase, rm, rows, QS: tl.constexpr, DA: tl.constexpr, DB: tl.constexpr, QROWS: tl.constexpr,
                DW: tl.constexpr):
    """Query rows `rm`, QS apart, the `rows` of them where QROWS: their first DA columns, and the DB after them (DB 0:
    the first again)."""
    ra = tl.arange(0, DA)
    qp = q_ptr + qbase + rm[:, None] * QS + ra[None, :]
    if QROWS > 0 or DW > 0:
        q = tl.load(qp, mask=rows[:, None] & _within(ra, DW)[None, :], other=0.0)
    else:
        q = tl.load(qp)
    qx = q
    if DB > 0:
        rb = tl.arange(0, DB)
        bp = q_ptr + qbase + rm[:, None] * QS + DA + rb[None, :]
        if QROWS > 0 or DW > 0:
            qx = tl.load(bp, mask=rows[:, None] & _within(DA + rb, DW)[None, :], other=0.0)
        else:
            qx = tl.load(bp)
    return q, qx


@triton.jit
def _load_key_value(k_ptr, v_ptr, kbase, vbase, n, keys, KS: tl.constexpr, VS: tl.constexpr, DA: tl.constexpr,
                    DB: tl.constexpr, DV: tl.constexpr, KEYS: tl.constexpr, DW: tl.constexpr, VW: tl.constexpr):
    """Keys `n`, a key KS and a value VS apart, the `keys` of them where KEYS: K^T's first DA rows, the DB after them
    (DB 0: the first again), V."""
    ra = tl.arange(0, DA)
    rv = tl.arange(0, DV)
    kp = k_ptr + kbase + n[None, :] * KS + ra[:, None]
    vp = v_ptr + vbase + n[:, None] * VS + rv[None, :]
    if KEYS > 0 or DW > 0:
        kt = tl.load(kp, mask=keys[None, :] & _within(ra, DW)[:, None], other=0.0)
    else:
        kt = tl.load(kp)
    if KEYS > 0 or VW > 0:
        v = tl.load(vp, mask=keys[:, None] & _within(rv, VW)[None, :], other=0.0)
    else:
        v = tl.load(vp)
    kx = kt
    if DB > 0:
        rb = tl.arange(0, DB)
        bp = k_ptr + kbase + n[None, :] * KS + DA + rb[:, None]
        if KEYS > 0 or DW > 0:
            kx = tl.load(bp, mask=keys[None, :] & _within(DA + rb, DW)[:, None], other=0.0)
        else:
            kx = tl.load(bp)
    return kt, kx, v


@triton.jit
def _over_lanes(x, LANES: tl.constexpr):
    """A dot's product, its columns over the LANES and a lane's rows in turn, as Mosaic lays every tile of the v6e's
    flash attention, whatever reads it; as the compiler lays it where LANES is 0."""
    if LANES > 0:
        x = layout_constraint(x, BlockedLayout([x.shape[0], 1], [1, LANES], [1, 1], [0, 1]))
    return x


@triton.jit
def _weigh(q, qx, kt, kx, m_i, rm, rows, n, keys, DB: tl.constexpr, SCALE: tl.constexpr, DIAG: tl.constexpr,
           KEYS: tl.constexpr, m_ptr=None, mbase=0, MQ: tl.constexpr = 0, MK: tl.constexpr = 0,
           MKIND: tl.constexpr = 0, LANES: tl.constexpr = 0):
    """(each row's largest score so far, 2^(score - it)) for rows `rm`, keys `n`; the scores are times log2(e).
    DIAG keeps the keys at or before the row, MKIND 1/2 those a boolean or additive mask at m_ptr allows, KEYS the
    `keys` of a padded tile (0: all)."""
    qk = tl.dot(q, kt, out_dtype=tl.float32)
    if DB > 0:
        qk += tl.dot(qx, kx, out_dtype=tl.float32)
    qk = _over_lanes(qk, LANES) * (SCALE * LOG2_E)
    if MKIND > 0:
        mp = m_ptr + mbase + rm[:, None] * MQ + n[None, :] * MK
        live = rows[:, None] & keys[None, :]
    if MKIND == 1:
        keep = tl.load(mp, mask=live, other=1) != 0
        qk = tl.where(keep, qk, -1.0e30)
    elif MKIND == 2:
        bias = tl.load(mp, mask=live, other=0.0).to(tl.float32)
        keep = bias > -1.0e30
        qk = tl.where(keep, qk + bias, -1.0e30)
    if KEYS > 0:
        qk = tl.where(keys[None, :], qk, float("-inf"))
    if DIAG:
        qk = tl.where(rm[:, None] >= n[None, :], qk, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(qk, axis=1))
    p = tl.exp2(qk - m_new[:, None])
    if MKIND > 0:
        p = tl.where(keep, p, 0.0)
    if KEYS > 0:
        p = tl.where(keys[None, :], p, 0.0)
    if DIAG:
        p = tl.where(rm[:, None] >= n[None, :], p, 0.0)
    return m_new, p


@triton.jit
def _attend(q, qx, m_i, l_i, acc, k_ptr, v_ptr, kbase, vbase, rm, rows, n, keys, KS: tl.constexpr, VS: tl.constexpr,
            DA: tl.constexpr, DB: tl.constexpr, DV: tl.constexpr, SCALE: tl.constexpr, DIAG: tl.constexpr,
            KEYS: tl.constexpr, DW: tl.constexpr, VW: tl.constexpr, m_ptr=None, mbase=0, MQ: tl.constexpr = 0,
            MK: tl.constexpr = 0, MKIND: tl.constexpr = 0, LANES: tl.constexpr = 0):
    """_accumulate for keys `n` (a key KS, a value VS apart), loaded here: DW/VW are the columns a padded tile has."""
    kt, kx, v = _load_key_value(k_ptr, v_ptr, kbase, vbase, n, keys, KS, VS, DA, DB, DV, KEYS, DW, VW)
    return _accumulate(q, qx, kt, kx, v, m_i, l_i, acc, rm, rows, n, keys, DB, SCALE, DIAG, KEYS, m_ptr, mbase, MQ, MK,
                       MKIND, LANES)


@triton.jit
def _accumulate(q, qx, kt, kx, v, m_i, l_i, acc, rm, rows, n, keys, DB: tl.constexpr, SCALE: tl.constexpr,
                DIAG: tl.constexpr, KEYS: tl.constexpr, m_ptr=None, mbase=0, MQ: tl.constexpr = 0,
                MK: tl.constexpr = 0, MKIND: tl.constexpr = 0, LANES: tl.constexpr = 0):
    """One KV step's online-softmax for the `rows` of query rows `rm`, the `keys` of keys `n`: DIAG keeps the keys at or
    before the row, MKIND 1/2 those a boolean or additive mask at m_ptr allows, KEYS a padded tile's own (0: all)."""
    m_new, p = _weigh(q, qx, kt, kx, m_i, rm, rows, n, keys, DB, SCALE, DIAG, KEYS, m_ptr, mbase, MQ, MK, MKIND, LANES)
    alpha = tl.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + _over_lanes(tl.dot(p.to(v.dtype), v, out_dtype=tl.float32), LANES)
    return m_new, l_i, acc


@triton.jit
def _store_rows(o_ptr, obase, rm, rows, acc, l_i, DV: tl.constexpr, OS: tl.constexpr, QROWS: tl.constexpr,
                VW: tl.constexpr):
    """The output rows `rm`, OS apart, the `rows` of them where QROWS: summed values over the sum of their weights."""
    rv = tl.arange(0, DV)
    op = o_ptr + obase + rm[:, None] * OS + rv[None, :]
    out = (acc / l_i[:, None]).to(o_ptr.dtype.element_ty)
    if QROWS > 0 or VW > 0:
        tl.store(op, out, mask=rows[:, None] & _within(rv, VW)[None, :])
    else:
        tl.store(op, out)


@triton.jit
def _causal_block(q_ptr, k_ptr, v_ptr, o_ptr, qbase, kbase, vbase, obase, first, DA: tl.constexpr, DB: tl.constexpr,
                  DV: tl.constexpr, BLOCK: tl.constexpr, STEP: tl.constexpr, BKV: tl.constexpr, SCALE: tl.constexpr,
                  QROWS: tl.constexpr, KEYS: tl.constexpr, DW: tl.constexpr, VW: tl.constexpr, QS: tl.constexpr,
                  KS: tl.constexpr, VS: tl.constexpr, OS: tl.constexpr, LANES: tl.constexpr):
    """BLOCK query rows from `first` on over the keys up to them, STEP of either at once in a tile of BKV, as the v6e's
    flash attention cuts a block: the keys before it for all its rows, then its own for the rows from them on, masked
    where the rows are the keys' own."""
    rn = tl.arange(0, BKV)
    queries, sums = (), ()
    for i in tl.static_range(BLOCK // STEP):
        at = first + i * STEP
        queries += (_load_query(q_ptr, qbase, at + rn, _held(rn, at, STEP, BKV, QROWS), QS, DA, DB,
                                QROWS if STEP == BKV else BKV, DW),)
        sums += ((tl.full((BKV,), float("-inf"), dtype=tl.float32), tl.zeros((BKV,), dtype=tl.float32),
                  tl.zeros((BKV, DV), dtype=tl.float32)),)
    for start in range(0, first, STEP):
        n, keys = start + rn, _held(rn, start, STEP, BKV, KEYS)
        kt, kx, v = _load_key_value(k_ptr, v_ptr, kbase, vbase, n, keys, KS, VS, DA, DB, DV,
                                    KEYS if STEP == BKV else BKV, DW, VW)
        after = ()
        for i in tl.static_range(BLOCK // STEP):
            rm = first + i * STEP + rn
            after += (_accumulate(queries[i][0], queries[i][1], kt, kx, v, sums[i][0], sums[i][1], sums[i][2], rm,
                                  _within(rm, 0), n, keys, DB, SCALE, False, KEYS if STEP == BKV else BKV,
                                  LANES=LANES),)
        sums = after
    for j in tl.static_range(BLOCK // STEP):
        n, keys = first + j * STEP + rn, _held(rn, first + j * STEP, STEP, BKV, KEYS)
        kt, kx, v = _load_key_value(k_ptr, v_ptr, kbase, vbase, n, keys, KS, VS, DA, DB, DV,
                                    KEYS if STEP == BKV else BKV, DW, VW)
        after = ()
        for i in tl.static_range(BLOCK // STEP):
            if i < j:
                after += (sums[i],)
            else:
                rm = first + i * STEP + rn
                after += (_accumulate(queries[i][0], queries[i][1], kt, kx, v, sums[i][0], sums[i][1], sums[i][2], rm,
                                      _within(rm, 0), n, keys, DB, SCALE, i == j, KEYS if STEP == BKV else BKV,
                                      LANES=LANES),)
        sums = after
    for i in tl.static_range(BLOCK // STEP):
        at = first + i * STEP
        _store_rows(o_ptr, obase, at + rn, _held(rn, at, STEP, BKV, QROWS), sums[i][2], sums[i][1], DV, OS,
                    QROWS if STEP == BKV else BKV, VW)


@triton.jit
def _prefill_kernel(q_ptr, k_ptr, v_ptr, o_ptr, m_ptr, HQ: tl.constexpr, G: tl.constexpr,
                    LP: tl.constexpr, SP: tl.constexpr, DA: tl.constexpr, DB: tl.constexpr,
                    DV: tl.constexpr, BQ: tl.constexpr, BKV: tl.constexpr, QBLOCK: tl.constexpr,
                    KBLOCK: tl.constexpr, STEP: tl.constexpr, CAUSAL: tl.constexpr, SCALE: tl.constexpr,
                    QROWS: tl.constexpr, KEYS: tl.constexpr, DW: tl.constexpr, VW: tl.constexpr,
                    MKIND: tl.constexpr,
                    QB: tl.constexpr, QH: tl.constexpr, QS: tl.constexpr, KB: tl.constexpr, KH: tl.constexpr,
                    KS: tl.constexpr, VB: tl.constexpr, VH: tl.constexpr, VS: tl.constexpr, OB: tl.constexpr,
                    OH: tl.constexpr, OS: tl.constexpr, MB: tl.constexpr = 0, MH: tl.constexpr = 0,
                    MQ: tl.constexpr = 0, MK: tl.constexpr = 0, LANES: tl.constexpr = 0):
    """One (batch, query head) a program, LP query rows over SP keys; q, k, v, o and the MKIND (0: none) mask at m_ptr
    each by its strides, a row's elements contiguous. QBLOCK rows (a tile of BQ) meet KBLOCK keys a trip, STEP at a
    time (a tile of BKV). QROWS, KEYS, DW and VW (0: none) are what the padding is masked back to."""
    pid = tl.program_id(0)
    b = pid // HQ
    h = pid % HQ
    qbase = b * QB + h * QH
    kbase = b * KB + (h // G) * KH
    vbase = b * VB + (h // G) * VH
    mbase = b * MB + h * MH
    rn = tl.arange(0, BKV)
    for qb in tl.static_range(LP // QBLOCK):
        if CAUSAL:
            _causal_block(q_ptr, k_ptr, v_ptr, o_ptr, qbase, kbase, vbase, b * OB + h * OH, qb * QBLOCK, DA, DB, DV,
                          QBLOCK, STEP, BKV, SCALE, QROWS, KEYS, DW, VW, QS, KS, VS, OS, LANES)
        else:
            rm = qb * QBLOCK + tl.arange(0, BQ)
            rows = _held(tl.arange(0, BQ), qb * QBLOCK, QBLOCK, BQ, QROWS)
            q, qx = _load_query(q_ptr, qbase, rm, rows, QS, DA, DB, QROWS if QBLOCK == BQ else BQ, DW)
            m_i = tl.full((BQ,), float("-inf"), dtype=tl.float32)
            l_i = tl.zeros((BQ,), dtype=tl.float32)
            acc = tl.zeros((BQ, DV), dtype=tl.float32)
            for block in range(0, SP, KBLOCK):
                for step in tl.static_range(0, KBLOCK, STEP):
                    n = block + step + rn
                    m_i, l_i, acc = _attend(q, qx, m_i, l_i, acc, k_ptr, v_ptr, kbase, vbase, rm, rows, n,
                                            _held(rn, block + step, STEP, BKV, KEYS), KS, VS, DA, DB, DV, SCALE, False,
                                            KEYS if STEP == BKV else BKV, DW, VW, m_ptr, mbase, MQ, MK, MKIND, LANES)
            if MKIND > 0:
                l_i = tl.maximum(l_i, 1.0e-30)
            _store_rows(o_ptr, b * OB + h * OH, rm, rows, acc, l_i, DV, OS, QROWS if QBLOCK == BQ else BQ, VW)


_prefill_kernel.scoped_bytes = SPLASH_SCOPED_BYTES
_prefill_kernel.is_a_call = True
_prefill_kernel.scratchpad_args = ("q_ptr", "k_ptr", "v_ptr", "o_ptr")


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
        n = start + tl.arange(0, BKV)
        m_i, l_i, acc = _attend(q, qx, m_i, l_i, acc, k_ptr, v_ptr, kbase, vbase, pos, _within(pos, 0), n,
                                _within(n, KEYS), D, DVT, DA, DB, DV, SCALE, False, KEYS, DW, VW, m_ptr, mbase, 0, MK,
                                MKIND)
    if MKIND > 0:
        l_i = tl.maximum(l_i, 1.0e-30)
    op = o_ptr + pid * (G * DVT) + rg[:, None] * DVT + rv[None, :]
    out = (acc / l_i[:, None]).to(o_ptr.dtype.element_ty)
    if VW > 0:
        tl.store(op, out, mask=rows & (rv < VW)[None, :])
    else:
        tl.store(op, out, mask=rows)


_DOT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

RPA_BLOCK = 2048


def _register_rows(dtype):
    """Rows of `dtype` in one vector register, the least a dot dimension is padded to."""
    return int(config.CONFIG_MACHINE.vlen_bits) // (8 * dtype.itemsize)


def _decode_tiles(GP, BKV, DK, DV, esize, extra=0):
    """The tiles one KV step of _decode_kernel creates: q, K^T DK wide, V, p, the output, four of f32 scores and `extra`
    more (a mask's, a padded shape's), the f32 accumulators."""
    tiles = [(GP, DK, esize), (DK, BKV, esize), (BKV, DV, esize), (GP, BKV, esize), (GP, DV, esize)]
    return tiles + [(GP, BKV, 4)] * (4 + extra) + [(GP, DV, 4)] * 4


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


def _half_scratchpad():
    """Bytes of half the scratchpad, without what libtpu keeps of it: torch_tpu's limit for an attention's tiles."""
    machine = config.CONFIG_MACHINE
    reserved = memory_space_assignment.OVERLAY_ROWS * machine.vlen_bits // 8
    return (machine.spad_size - reserved) * machine.vector_lanes // 2


def _choose_form(L, S, D, G, masked):
    """What the v6e has for L query rows over S keys, D wide, G query heads a KV head: torch_tpu's own kernel, by its
    AtenFusedSdpChoice (tpu-reversing-notes evidence/custom-kernels.md); else what XLA's FlashAttention makes of the
    ops: of a KV head a query head, of as many rows as keys and no mask one kernel, by a tile that divides them, of any
    other an online-softmax of the scores, by a step of either side; else its fusions."""
    if (D < 128 or D % 128 == 0) and max(L, S) > 256 and (
            min(L, S) >= 128 or G * 2 * L * S * 4 > _half_scratchpad()):
        return _prefill_kernel
    if G == 1 and L == S and not masked:
        tile = min(L, 512)
        return _prefill_kernel if tile % 128 == 0 and L % tile == 0 else _fusions
    steps = online_softmax.choose_step(L), online_softmax.choose_step(S)
    return online_softmax.launch if G == 1 and None not in steps else _fusions


def _attention_bytes(BQ, BK, D, DV, esize):
    """What torch_tpu's CreateTiling counts for a block of BQ query rows by BK keys (tpu-reversing-notes
    evidence/custom-kernels.md, "Attention tile"): tiles of 8 rows by 128 lanes of 4 bytes, an MXU's of 128 columns."""
    rows, tile = ceildiv(BQ, 8), 8 * 128 * 4
    q, v = (ceildiv(n, 128) * 128 * 32 for n in (D, DV))
    rq, rk = (ceildiv(n, 32 // esize) for n in (BQ, BK))
    scores = rows * (ceildiv(BK, 128) * tile + v)
    return 2 * (ceildiv(BQ, 128) * tile + rows * tile + (rq + rk) * (q + v)) + rows * v + scores + \
        2 * (q * rq + rows * tile)


def _choose_blocks(L, S, D, DV, esize, causal):
    """(queries a block, keys a block, keys a step) by torch_tpu's CreateTiling: whole sequences in 256s, the longer
    side halved until the bytes fit half the scratchpad, a causal one's block then as long as its shorter side; the keys
    in steps of a divisor up to 1,024. The terms a mask adds to the bytes are not counted."""
    bq, bk = (128 if n <= 128 else ceildiv(n, 256) * 256 for n in (L, S))
    while _attention_bytes(bq, bk, D, DV, esize) > _half_scratchpad() and max(bq, bk) > 256:
        if bq > bk:
            bq = ceildiv(bq // 2, 256) * 256
        else:
            bk = ceildiv(bk // 2, 256) * 256
    if causal:
        bq = bk = min(bq, bk)
    return bq, bk, bk if bk < SPLASH_STEPS[0] else next((n for n in SPLASH_STEPS if bk % n == 0), 128)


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


def fused_plan(query, key, value, is_causal, masked=False):
    """The fused kernel and its blocks, or a Decline. Query rows, keys and both head widths are padded to
    the blocks a dot takes and masked back, so a shape is declined for what the kernel cannot state (a
    top-left causal L != S), not for its size."""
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
    DA, DB = _choose_head_split(D, rows)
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
    form = _choose_form(L, S, D, Hq // H, is_causal or masked)
    if form is not _prefill_kernel:
        return {"kernel": form, "DA": DA, "DB": DB, "DV": DVP}
    qblock, kblock, step = _choose_blocks(L, S, D, DV, esize, is_causal)
    lp, sp = ceildiv(L, qblock) * qblock, ceildiv(S, kblock) * kblock
    return {"kernel": _prefill_kernel, "DA": DA, "DB": DB, "DV": DVP, "BQ": next_power_of_2(qblock),
            "BKV": next_power_of_2(step), "QBLOCK": qblock, "KBLOCK": kblock, "STEP": step, "LP": lp, "SP": sp,
            **_padding_masks(L, lp, S, sp, D, DA + DB, DV, DVP)}


def _math(query, key, value, attn_bias=None, dropout_p=0.0, is_causal=False, *, scale=None):
    """SDPA by its math backend's op: masks, dropout, top-left is_causal; differentiable."""
    return torch.ops.aten._scaled_dot_product_attention_math(
        query, key, value, attn_bias, dropout_p, is_causal, None, scale=scale,
        enable_gqa=query.size(-3) != key.size(-3))[0]

