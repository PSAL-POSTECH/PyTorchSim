"""torchsim::gmm_v2, the matmuls of a mixture's experts as vLLM TPU runs them (tokamax ops/gmm_v2, bf16 weights): rows
sorted by expert, each expert's times its own weight, gate and up as one matmul with their product after it. Importing
this module defines the op."""

from typing import Optional

import torch
import triton
import triton.language as tl
from torch.library import wrap_triton
from torch._inductor.runtime.hints import TRITON_MAX_TENSOR_NUMEL
from torch._inductor.runtime.runtime_utils import ceildiv

from pytorchsim.frontend.inductor.lowering import NpuLowering, Decline
from pytorchsim.frontend.inductor.triton_kernels import fits_scratchpad

_BUCKET, _MAX_BUCKETS, _COLUMNS, _SUBLANE = 128, 4, 256, 8


@torch.library.custom_op("torchsim::gmm_v2", mutates_args=())
def gmm_v2(x: torch.Tensor, w: torch.Tensor, sizes: torch.Tensor, act: Optional[str] = None) -> torch.Tensor:
    """The matmuls as aten ops, in float32: the next sizes[e] rows of x [M, K] times w[e] [K, N], the sizes adding up to
    M; with act "silu" the first N / 2 columns are the gate of the others. x's dtype out."""
    rows = []
    for e, part in enumerate(x.split(sizes.tolist())):
        y = part.float() @ w[e].float()
        if act is not None:
            gate, up = y.chunk(2, 1)
            y = torch.nn.functional.silu(gate) * up
        rows.append(y.to(x.dtype))
    return torch.cat(rows)


@gmm_v2.register_fake
def _gmm_v2_fake(x, w, sizes, act=None):
    return x.new_empty(x.shape[0], w.shape[2] // (1 if act is None else 2))


class GroupedMatmulV2(NpuLowering):
    """Launched with tokamax's own tiles; a call it declines has no lowering on npu, so its compile stops."""

    name = "gmm_v2"
    ops = (torch.ops.torchsim.gmm_v2.default,)

    def arguments(self, op, x, w, sizes, act=None):
        return x, w, sizes, act

    def plan(self, x, w, sizes, act):
        """tokamax's calculate_tiling for bf16 on v5 and v6, K and N whole and a step of up to four buckets of 128 rows;
        declined where a weight's three buffers overrun the scratchpad budget."""
        if not x.dtype == w.dtype == torch.bfloat16 or sizes.dtype != torch.int32:
            return Decline(f"rows {x.dtype}, weights {w.dtype}, sizes {sizes.dtype}")
        if x.dim() != 2 or w.dim() != 3 or w.shape[:2] != (sizes.shape[0], x.shape[1]) or act not in (None, "silu"):
            return Decline(f"rows {tuple(x.shape)}, weights {tuple(w.shape)}, sizes {tuple(sizes.shape)}, act {act}")
        M, K = x.shape
        H = 1 if act is None else 2
        N = w.shape[2] // H
        BN = min(_COLUMNS, N & -N)
        BK = min(K & -K, TRITON_MAX_TENSOR_NUMEL // BN)
        for buckets in range(max(1, min(_MAX_BUCKETS, M // _BUCKET)), 0, -1):
            TM = buckets * _BUCKET
            if fits_scratchpad(_tiles(TM, K, N, H, BK, BN), alone=True):
                return {"TM": TM, "BK": BK, "BN": BN}
        return Decline(f"weights of {K} x {N * H} in three buffers overrun the scratchpad budget")

    def impl(self, plan, x, w, sizes, act):
        M, K = x.shape
        H = 1 if act is None else 2
        N = w.shape[2] // H
        group, first, count = _steps(sizes, plan["TM"], M)
        o = x.new_empty(M, N)
        wrap_triton(_gmm_v2_kernel)[(1, 1, 1)](
            x, w, group, first, count, o, K, N, H, plan["TM"], plan["BK"], plan["BN"])
        return o


GMM_V2 = GroupedMatmulV2()


def _tiles(TM, K, N, H, BK, BN):
    """The kernel's tiles, [rows, columns, bytes]: three buffers of a step's rows and of its weight, the sums of its
    columns and its output."""
    buckets = TM // _BUCKET
    rows = [(_BUCKET, BK, 2)] * (3 * buckets * (K // BK))
    weight = [(BK, BN, 2)] * (3 * H * (N // BN) * (K // BK))
    return rows + weight + [(_BUCKET, BN, 4)] * (H * buckets) + [(_BUCKET, BN, 2)] * (buckets * (N // BN))


def _steps(sizes, TM, M):
    """tokamax's fill_metadata: each step's expert and first row, and the number of steps. A step is an expert's next
    rows up to TM from an 8-row boundary; the tables go on for three empty steps, which the kernel reads ahead."""
    end = torch.cumsum(sizes, 0, dtype=torch.int32)
    begin = end - sizes
    base = begin - begin % _SUBLANE
    steps = torch.where(sizes > 0, (end - base + TM - 1) // TM, 0)
    upto = torch.cumsum(steps, 0, dtype=torch.int32)
    at = torch.arange(sizes.shape[0] + ceildiv(M, TM) + 3, device=sizes.device, dtype=torch.int32)
    group = (upto[None, :] <= at[:, None]).sum(1).clamp(max=sizes.shape[0] - 1)
    first = base[group] + (at - (upto - steps)[group]) * TM
    return group.to(torch.int32), torch.maximum(first, begin[group]).clamp(max=M), upto[-1:]


@triton.jit
def _gmm2_meta(group_ptr, first_ptr, step):
    """(expert, first row, end row) of a step."""
    return tl.load(group_ptr + step), tl.load(first_ptr + step), tl.load(first_ptr + step + 1)


@triton.jit
def _gmm2_rows(x_ptr, meta, live, K: tl.constexpr, TM: tl.constexpr, BK: tl.constexpr):
    """lhs_index_map: a step's rows from the 8-row block its first is in, 128 a tile and K whole; none unless `live`."""
    e, first, end = meta
    xs = ()
    for b in tl.static_range(TM // 128):
        row, col = first - first % 8 + b * 128 + tl.arange(0, 128), tl.arange(0, BK)
        read = ((row < end) & live)[:, None]
        for k in tl.static_range(K // BK):
            xs = xs + (tl.load(x_ptr + row[:, None] * K + (k * BK + col)[None, :], mask=read, other=0.0),)
    return xs


@triton.jit
def _gmm2_weight(w_ptr, meta, live, K: tl.constexpr, N: tl.constexpr, H: tl.constexpr, BK: tl.constexpr,
                 BN: tl.constexpr):
    """rhs_weight_index_map: the step's expert's whole weight, BN columns a tile, gate and up in turn; none unless
    `live`."""
    e, first, end = meta
    row, col = tl.arange(0, BK), tl.arange(0, BN)
    ws = ()
    for n in tl.static_range(N // BN):
        for h in tl.static_range(H):
            for k in tl.static_range(K // BK):
                at = (k * BK + row)[:, None] * (H * N) + (h * N + n * BN + col)[None, :]
                ws = ws + (tl.load(w_ptr + e.to(tl.int64) * (K * H * N) + at, mask=live),)
    return ws


@triton.jit
def _gmm2_step(o_ptr, xs, ws, meta, K: tl.constexpr, N: tl.constexpr, H: tl.constexpr, BM: tl.constexpr,
               BK: tl.constexpr, BN: tl.constexpr):
    """inner_kernel for a bucket of BM rows: the columns BN at a time, all of K summed in float32, the gate's SiLU times
    up, then the step's own rows stored."""
    MB: tl.constexpr = BM // 128
    NK: tl.constexpr = K // BK
    e, first, end = meta
    outs = ()
    for n in tl.static_range(N // BN):
        ys = ()
        for h in tl.static_range(H):
            acc = ()
            for k in tl.static_range(NK):
                now = ()
                for b in tl.static_range(MB):
                    y = tl.dot(xs[b * NK + k], ws[(n * H + h) * NK + k], out_dtype=tl.float32)
                    if k > 0:
                        y = acc[b] + y
                    now = now + (y,)
                acc = now
            ys = ys + (acc,)
        for b in tl.static_range(MB):
            y = ys[0][b]
            if H == 2:
                y = y / (1.0 + tl.exp(-y)) * ys[1][b]
            outs = outs + (y.to(o_ptr.dtype.element_ty),)
    for n in tl.static_range(N // BN):
        for b in tl.static_range(MB):
            row, col = first - first % 8 + b * 128 + tl.arange(0, 128), n * BN + tl.arange(0, BN)
            own = ((row >= first) & (row < end))[:, None]
            tl.store(o_ptr + row[:, None] * N + col[None, :], outs[n * MB + b], mask=own)


@triton.jit
def _gmm_v2_kernel(x_ptr, w_ptr, group_ptr, first_ptr, count_ptr, o_ptr, K: tl.constexpr, N: tl.constexpr,
                   H: tl.constexpr, TM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    """tokamax's one program: step by step, the rows and the weight of the step after the next read while one computes,
    in the smallest bucket of 128 rows that covers the step's."""
    count = tl.load(count_ptr)
    m0, m1 = _gmm2_meta(group_ptr, first_ptr, 0), _gmm2_meta(group_ptr, first_ptr, 1)
    m2 = _gmm2_meta(group_ptr, first_ptr, 2)
    w0, x0 = _gmm2_weight(w_ptr, m0, True, K, N, H, BK, BN), _gmm2_rows(x_ptr, m0, True, K, TM, BK)
    w1, x1 = _gmm2_weight(w_ptr, m1, 1 < count, K, N, H, BK, BN), _gmm2_rows(x_ptr, m1, 1 < count, K, TM, BK)
    for step in range(0, count):
        m3 = _gmm2_meta(group_ptr, first_ptr, step + 3)
        w2 = _gmm2_weight(w_ptr, m2, step + 2 < count, K, N, H, BK, BN)
        x2 = _gmm2_rows(x_ptr, m2, step + 2 < count, K, TM, BK)
        rows = m0[2] - (m0[1] - m0[1] % 8)
        if TM == 128:
            _gmm2_step(o_ptr, x0, w0, m0, K, N, H, 128, BK, BN)
        elif rows <= 128:
            _gmm2_step(o_ptr, x0, w0, m0, K, N, H, 128, BK, BN)
        elif TM == 256:
            _gmm2_step(o_ptr, x0, w0, m0, K, N, H, 256, BK, BN)
        elif rows <= 256:
            _gmm2_step(o_ptr, x0, w0, m0, K, N, H, 256, BK, BN)
        elif TM == 384:
            _gmm2_step(o_ptr, x0, w0, m0, K, N, H, 384, BK, BN)
        elif rows <= 384:
            _gmm2_step(o_ptr, x0, w0, m0, K, N, H, 384, BK, BN)
        else:
            _gmm2_step(o_ptr, x0, w0, m0, K, N, H, 512, BK, BN)
        m0, m1, m2 = m1, m2, m3
        x0, w0 = x1, w1
        x1, w1 = x2, w2
