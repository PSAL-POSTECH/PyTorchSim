"""XLA's attention where its FlashAttention pass takes the softmax alone: a fusion of the scores, then an online-softmax
that reads them. The pass makes one kernel of q, k and v only of as many rows as keys without a mask (attention.py)."""

import itertools
import math

import triton
import triton.language as tl

from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch.library import wrap_triton

from pytorchsim.frontend.inductor.matmul_window import Load, Matmul, Side, window_bytes
from pytorchsim.frontend.inductor.memory_space_assignment import window_trips

GRANULE, LONGEST = 256, 1536


def choose_step(n):
    """The rows or keys a step of the online-softmax takes of `n`: the most of 256, 512, ... 1536 that divide it, or
    None, where XLA leaves the softmax to its fusions."""
    return next((step for step in range(LONGEST, 0, -GRANULE) if n % step == 0), None)


def launch(query, key, value, mask, out, G, DA, DB, DV, is_causal, scale):
    """The two kernels on a query and a key each in one part or in the two its dot takes, the query's second whole or as
    two halves. mask: attention.py's _bias_as_strides. Every part's pointer and strides are passed, None and 0 where
    there is none: an argument left to its default has no value to compile with. Returns `out`, written."""
    (q, *qx), (k, *kx) = query, key
    B, HQ, L, S = *q.shape[:3], k.shape[2]
    m, kind, (MB, MH, MQ, MK) = mask

    def strides(name, t):
        return dict(zip((name + "B", name + "H", name + "S"), (0, 0, 0) if t is None else t.stride()))

    x, y = qx[0] if qx else None, kx[0] if kx else None
    parts = dict(qx_ptr=x, kx_ptr=y, qy_ptr=qx[1] if qx[1:] else None, **strides("QX", x), **strides("KX", y))
    D = sum(t.shape[3] for t in query)
    sizes = {"HQ": HQ, "G": G, "L": L, "S": S, "BQ": choose_step(L), "BKV": choose_step(S)}
    scores = q.new_empty(B, HQ, L, S)
    wrap_triton(_scores_kernel)[(B, 1, 1)](
        q, k, scores, m, **parts, **sizes, HEADS=1, DA=DA, DB=DB, CAUSAL=is_causal, SCALE=scale,
        DW=0 if DA + DB == D else D, MKIND=kind, **strides("Q", q), **strides("K", k), MB=MB, MH=MH, MQ=MQ, MK=MK)
    wrap_triton(_online_softmax_kernel)[(B, 1, 1)](
        scores, value, out, **sizes, DV=DV, VW=0 if DV == value.shape[3] else value.shape[3], MKIND=kind,
        TQ=next_power_of_2(sizes["BQ"]), TKV=next_power_of_2(sizes["BKV"]), **strides("V", value), **strides("O", out))
    return out


@triton.jit
def _within(i, limit: tl.constexpr):
    """Which of `i` a padded tile really holds: those under `limit`, or all of them where it is 0."""
    return i < limit if limit > 0 else i >= 0


@triton.jit
def _load_query(query, h, row, DA: tl.constexpr, DB: tl.constexpr, DW: tl.constexpr):
    """Rows `row` ([1, rows, 1]) of heads `h` ([heads, 1, 1]): their first DA columns, and the DB after them (DB 0: the
    first again), those at qx_ptr where they are a tensor of their own, or half there and half at qy_ptr."""
    q_ptr, qbase, QH, QS, qx_ptr, qxbase, QXH, QXS, qy_ptr = query
    ra = tl.arange(0, DA)
    qp = q_ptr + qbase + h * QH + row * QS + ra
    if DW > 0:
        q = tl.load(qp, mask=_within(ra, DW), other=0.0)
    else:
        q = tl.load(qp)
    qx = q
    if qy_ptr is not None:
        rb = tl.arange(0, DB)
        at = qxbase + h * QXH + row * QXS + rb
        qx = tl.maximum(tl.load(qx_ptr + at, mask=rb < DB // 2, other=float("-inf")),
                        tl.load(qy_ptr + at - DB // 2, mask=rb >= DB // 2, other=float("-inf"))).to(q.dtype)
    elif DB > 0:
        rb = tl.arange(0, DB)
        if qx_ptr is None:
            bp = q_ptr + qbase + h * QH + row * QS + DA + rb
        else:
            bp = qx_ptr + qxbase + h * QXH + row * QXS + rb
        if DW > 0:
            qx = tl.load(bp, mask=_within(DA + rb, DW), other=0.0)
        else:
            qx = tl.load(bp)
    return q, qx


@triton.jit
def _load_key(key, h, column, DA: tl.constexpr, DB: tl.constexpr, DW: tl.constexpr):
    """Keys `column` ([1, 1, keys]) of KV heads `h` ([heads, 1, 1]): K^T's first DA rows, the DB after them (DB 0: the
    first again), those at kx_ptr where they are a tensor of their own."""
    k_ptr, kbase, KH, KS, kx_ptr, kxbase, KXH, KXS = key
    ra = tl.arange(0, DA)[:, None]
    kp = k_ptr + kbase + h * KH + column * KS + ra
    if DW > 0:
        kt = tl.load(kp, mask=_within(ra, DW), other=0.0)
    else:
        kt = tl.load(kp)
    kx = kt
    if DB > 0:
        rb = tl.arange(0, DB)[:, None]
        if kx_ptr is None:
            bp = k_ptr + kbase + h * KH + column * KS + DA + rb
        else:
            bp = kx_ptr + kxbase + h * KXH + column * KXS + rb
        if DW > 0:
            kx = tl.load(bp, mask=_within(DA + rb, DW), other=0.0)
        else:
            kx = tl.load(bp)
    return kt, kx


@triton.jit
def _score(q, qx, kt, kx, mask, h, row, key, DB: tl.constexpr, CAUSAL: tl.constexpr, MKIND: tl.constexpr):
    """The scores of rows `row` and keys `key`, -1e30 where masked: CAUSAL keeps the keys at or before the row, MKIND
    1/2 those a boolean or additive mask allows."""
    m_ptr, mbase, MH, MQ, MK = mask
    qk = tl.dot(q, kt, out_dtype=tl.float32)
    if DB > 0:
        qk += tl.dot(qx, kx, out_dtype=tl.float32)
    if MKIND > 0:
        mp = m_ptr + mbase + h * MH + row * MQ + key * MK
    if MKIND == 1:
        qk = tl.where(tl.load(mp) != 0, qk, -1.0e30)
    elif MKIND == 2:
        bias = tl.load(mp).to(tl.float32)
        qk = tl.where(bias > -1.0e30, qk + bias, -1.0e30)
    if CAUSAL:
        qk = tl.where(row >= key, qk, -1.0e30)
    return qk


@triton.jit
def _run(start, SIZE: tl.constexpr, i: tl.constexpr):
    """The 2 ** i indices of one tile among those a window of SIZE has from `start` on, longer tiles before it."""
    return start + SIZE // (2 << i) * (2 << i) + tl.arange(0, 1 << i)


@triton.jit
def _load_queries(query, first, m, HEADS: tl.constexpr, ROWS: tl.constexpr, DA: tl.constexpr, DB: tl.constexpr,
                  DW: tl.constexpr, SCALE: tl.constexpr):
    """_load_query's two parts, scaled, of each tile of a window: HEADS heads from `first` by ROWS rows from `m`."""
    tiles = ()
    for i in tl.static_range(13):
        for j in tl.static_range(13):
            tile = (None, None)
            if (HEADS >> i) % 2 * ((ROWS >> j) % 2) == 1:
                h, row = _run(first, HEADS, i)[:, None, None], _run(m, ROWS, j)[None, :, None]
                q, qx = _load_query(query, h, row, DA, DB, DW)
                tile = ((q.to(tl.float32) * SCALE).to(q.dtype), (qx.to(tl.float32) * SCALE).to(qx.dtype))
            tiles += (tile,)
    return tiles


@triton.jit
def _load_keys(key, first, n, HEADS: tl.constexpr, KEYS: tl.constexpr, G: tl.constexpr, DA: tl.constexpr,
               DB: tl.constexpr, DW: tl.constexpr):
    """_load_key's two parts of each tile of a window: HEADS heads from `first` by KEYS keys from `n`."""
    tiles = ()
    for i in tl.static_range(13):
        for j in tl.static_range(13):
            tile = (None, None)
            if (HEADS >> i) % 2 * ((KEYS >> j) % 2) == 1:
                tile = _load_key(key, (_run(first, HEADS, i) // G)[:, None, None], _run(n, KEYS, j)[None, None, :], DA,
                                 DB, DW)
            tiles += (tile,)
    return tiles


@triton.jit
def _store_scores(queries, keys, s_ptr, mask, first, m, n, HEADS: tl.constexpr, ROWS: tl.constexpr,
                  KEYS: tl.constexpr, L: tl.constexpr, S: tl.constexpr, DB: tl.constexpr, CAUSAL: tl.constexpr,
                  MKIND: tl.constexpr):
    """The masked scores of a window's tiles, _load_queries' by _load_keys'."""
    for i in tl.static_range(13):
        for j in tl.static_range(13):
            for l in tl.static_range(13):
                if (HEADS >> i) % 2 * ((ROWS >> j) % 2) * ((KEYS >> l) % 2) == 1:
                    h, row = _run(first, HEADS, i)[:, None, None], _run(m, ROWS, j)[None, :, None]
                    key = _run(n, KEYS, l)[None, None, :]
                    q, qx = queries[i * 13 + j]
                    kt, kx = keys[i * 13 + l]
                    qk = _score(q, qx, kt, kx, mask, h, row, key, DB, CAUSAL, MKIND)
                    tl.store(s_ptr + (h * L + row) * S + key, qk.to(s_ptr.dtype.element_ty))


@triton.jit
def _score_keys(query, queries, key, s_ptr, mask, first, n, HEADS: tl.constexpr, BQ: tl.constexpr, KEYS: tl.constexpr,
                G: tl.constexpr, L: tl.constexpr, S: tl.constexpr, DA: tl.constexpr, DB: tl.constexpr,
                CAUSAL: tl.constexpr, SCALE: tl.constexpr, DW: tl.constexpr, MKIND: tl.constexpr):
    """The windows of HEADS heads from `first` and KEYS keys from `n`, read once for every BQ rows of the query."""
    keys = _load_keys(key, first, n, HEADS, KEYS, G, DA, DB, DW)
    if BQ >= L:
        _store_scores(queries, keys, s_ptr, mask, first, 0, n, HEADS, L, KEYS, L, S, DB, CAUSAL, MKIND)
    else:
        for m in range(0, L // BQ * BQ, BQ):
            rows = _load_queries(query, first, m, HEADS, BQ, DA, DB, DW, SCALE)
            _store_scores(rows, keys, s_ptr, mask, first, m, n, HEADS, BQ, KEYS, L, S, DB, CAUSAL, MKIND)
        if L % BQ > 0:
            m = L // BQ * BQ
            rows = _load_queries(query, first, m, HEADS, L % BQ, DA, DB, DW, SCALE)
            _store_scores(rows, keys, s_ptr, mask, first, m, n, HEADS, L % BQ, KEYS, L, S, DB, CAUSAL, MKIND)


@triton.jit
def _score_heads(query, key, s_ptr, mask, first, HEADS: tl.constexpr, BQ: tl.constexpr, BKV: tl.constexpr,
                 G: tl.constexpr, L: tl.constexpr, S: tl.constexpr, DA: tl.constexpr, DB: tl.constexpr,
                 CAUSAL: tl.constexpr, SCALE: tl.constexpr, DW: tl.constexpr, MKIND: tl.constexpr):
    """The windows of HEADS heads from `first`, their queries read once where one window has every row."""
    queries = None
    if BQ >= L:
        queries = _load_queries(query, first, 0, HEADS, L, DA, DB, DW, SCALE)
    for n in range(0, S // BKV * BKV, BKV):
        _score_keys(query, queries, key, s_ptr, mask, first, n, HEADS, BQ, BKV, G, L, S, DA, DB, CAUSAL, SCALE, DW,
                    MKIND)
    if S % BKV > 0:
        _score_keys(query, queries, key, s_ptr, mask, first, S // BKV * BKV, HEADS, BQ, S % BKV, G, L, S, DA, DB,
                    CAUSAL, SCALE, DW, MKIND)


@triton.jit
def _scores_kernel(q_ptr, k_ptr, s_ptr, m_ptr, HQ: tl.constexpr, G: tl.constexpr, L: tl.constexpr, S: tl.constexpr,
                   DA: tl.constexpr, DB: tl.constexpr, HEADS: tl.constexpr, BQ: tl.constexpr, BKV: tl.constexpr,
                   CAUSAL: tl.constexpr, SCALE: tl.constexpr, DW: tl.constexpr, MKIND: tl.constexpr,
                   QB: tl.constexpr, QH: tl.constexpr, QS: tl.constexpr, KB: tl.constexpr, KH: tl.constexpr,
                   KS: tl.constexpr, MB: tl.constexpr = 0, MH: tl.constexpr = 0, MQ: tl.constexpr = 0,
                   MK: tl.constexpr = 0, qx_ptr=None, kx_ptr=None, QXB: tl.constexpr = 0, QXH: tl.constexpr = 0,
                   QXS: tl.constexpr = 0, KXB: tl.constexpr = 0, KXH: tl.constexpr = 0, KXS: tl.constexpr = 0,
                   qy_ptr=None):
    """The masked scores of every head of a batch, a program, at s_ptr, L rows of S a head: the fusion XLA makes before
    an online-softmax, which scales the query, not the larger product, in windows of HEADS heads, BQ rows and BKV keys,
    the last along each side what is left. DW (0: none) is the width the padding of DA + DB is masked back to."""
    b = tl.program_id(0)
    query = (q_ptr, b * QB, QH, QS, qx_ptr, b * QXB, QXH, QXS, qy_ptr)
    key = (k_ptr, b * KB, KH, KS, kx_ptr, b * KXB, KXH, KXS)
    mask = (m_ptr, b * MB, MH, MQ, MK)
    scores = s_ptr + b * HQ * L * S
    for first in range(0, HQ // HEADS * HEADS, HEADS):
        _score_heads(query, key, scores, mask, first, HEADS, BQ, BKV, G, L, S, DA, DB, CAUSAL, SCALE, DW, MKIND)
    if HQ % HEADS > 0:
        _score_heads(query, key, scores, mask, HQ // HEADS * HEADS, HQ % HEADS, BQ, BKV, G, L, S, DA, DB, CAUSAL, SCALE,
                     DW, MKIND)


def _scores_window(args, on_chip):
    """The HEADS, BQ and BKV of XLA's window of _scores_kernel launched on `args`, each tensor on chip or not; {} where
    none fits. A part of a query or a key is a load of its own, padded (2 ALU operations) and joined by a maximum."""
    da, db = args["DA"], args["DB"]
    query, key = ([(da + db, on_chip[name])] for name in ("q_ptr", "k_ptr"))
    if args.get("qx_ptr") is not None:
        rest = [name for name in ("qx_ptr", "qy_ptr") if args.get(name) is not None]
        query = [(da, on_chip["q_ptr"]), *((db // len(rest), on_chip[name]) for name in rest)]
        key = [(da, on_chip["k_ptr"]), (db, on_chip["kx_ptr"])]

    def side(parts, alu=0):
        starts = itertools.accumulate((width for width, _ in parts), initial=0)
        loads = (Load(2, held, part=(at, width) if len(parts) > 1 else None) for at, (width, held) in zip(starts, parts))
        return Side(tuple(loads), alu + (3 * len(parts) - 1 if len(parts) > 1 else 0))

    window = Matmul(args["L"], args["S"], da + db, "mnn", side(query, args["SCALE"] != 1), side(key),
                    Side((), 2 * args["CAUSAL"]), ((2, on_chip["s_ptr"]),), batch=args["HQ"]).window(window_bytes())
    return dict(BQ=window[0], BKV=window[1], HEADS=window[3]) if window and window[2] >= da + db else {}


def _scores_units(args, machine):
    """(products, sums, either): the operations of the vector units XLA counts for _scores_kernel launched on `args`, in
    the windows of window_trips. An element of the query or the key is a load, and three more for each further part,
    half a one to place the query; of the scores a sum a round of K, half a store, three the mask."""
    rows, keys, k = int(args["L"]), int(args["S"]), int(args["DA"] + args["DB"])
    heads = int(math.prod(args["s_ptr"].get_layout().size)) // (rows * keys)
    further = [sum(args.get(name) is not None for name in names) for names in (("qx_ptr", "qy_ptr"), ("kx_ptr",))]
    trips, again, _, parts, part = window_trips(rows, keys, k, machine, "mnn", further)
    query, key, scores = heads * rows * k * trips, heads * keys * k * again, heads * rows * keys
    return (query * (args["SCALE"] != 1), scores * (parts * part - 1),
            query * (1.5 + 3 * further[0]) + key * (1 + 3 * further[1]) + scores * (0.5 + 3 * args["CAUSAL"]))


_scores_kernel.units = _scores_units
_scores_kernel.window = _scores_window
_scores_kernel.scratchpad_args = ("q_ptr", "k_ptr", "s_ptr", "qx_ptr", "kx_ptr", "qy_ptr")


@triton.jit
def _online_softmax_kernel(s_ptr, v_ptr, o_ptr, HQ: tl.constexpr, G: tl.constexpr, L: tl.constexpr, S: tl.constexpr,
                           DV: tl.constexpr, BQ: tl.constexpr, BKV: tl.constexpr, TQ: tl.constexpr, TKV: tl.constexpr,
                           VW: tl.constexpr, MKIND: tl.constexpr, VB: tl.constexpr, VH: tl.constexpr, VS: tl.constexpr,
                           OB: tl.constexpr, OH: tl.constexpr, OS: tl.constexpr):
    """XLA's online-softmax: the values of every head of a batch, a program, summed by the softmax of _scores_kernel's
    scores at s_ptr, its exp in the scores' own type and a row's sum in f32, which the lanes fold; each row is divided
    by one reciprocal. BQ rows meet BKV keys at once in tiles of TQ and TKV, VW (0: none) values a row in one of DV."""
    b = tl.program_id(0)
    rq, rn, rv = tl.arange(0, TQ), tl.arange(0, TKV), tl.arange(0, DV)
    rows, keys = rq[:, None] < BQ, rn < BKV
    for h in range(0, HQ):
        for qb in tl.static_range(L // BQ):
            rm = qb * BQ + rq
            m_i = tl.full((TQ,), -1.0e30, dtype=tl.float32)
            l_i = tl.zeros((TQ,), dtype=tl.float32)
            acc = tl.zeros((TQ, DV), dtype=tl.float32)
            for kb in tl.static_range(S // BKV):
                n = kb * BKV + rn
                sp = s_ptr + ((b * HQ + h) * L + rm[:, None]) * S + n[None, :]
                vp = v_ptr + b * VB + (h // G) * VH + n[:, None] * VS + rv[None, :]
                if BQ < TQ or BKV < TKV:
                    qk = tl.load(sp, mask=rows & keys[None, :], other=-1.0e30)
                else:
                    qk = tl.load(sp)
                if BKV < TKV or VW > 0:
                    v = tl.load(vp, mask=keys[:, None] & _within(rv, VW)[None, :], other=0.0)
                else:
                    v = tl.load(vp)
                m_new = tl.maximum(m_i, tl.max(qk, axis=1))
                p = tl.exp(qk - m_new.to(qk.dtype)[:, None])
                if MKIND > 0:
                    p = tl.where(qk > -9.0e29, p, 0.0)
                alpha = tl.exp(m_i - m_new)
                l_i = l_i * alpha + tl.sum(p.to(tl.float32), axis=1)
                acc = acc * alpha[:, None] + tl.dot(p, v, out_dtype=tl.float32)
                m_i = m_new
            if MKIND > 0:
                l_i = tl.maximum(l_i, 1.0e-30)
            op = o_ptr + b * OB + h * OH + rm[:, None] * OS + rv[None, :]
            out = (acc * (1.0 / l_i)[:, None]).to(o_ptr.dtype.element_ty)
            if BQ < TQ or VW > 0:
                tl.store(op, out, mask=rows & _within(rv, VW)[None, :])
            else:
                tl.store(op, out)


_online_softmax_kernel.is_a_call = True
_online_softmax_kernel.scratchpad_args = ("s_ptr", "v_ptr", "o_ptr")
_online_softmax_kernel.operand_args = ("s_ptr", "v_ptr")
