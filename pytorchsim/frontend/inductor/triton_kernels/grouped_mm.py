"""aten._grouped_mm and transformers' grouped_mm_fallback (2-D A grouped by offs, times 3-D B) as one Triton kernel, a
group a step as XLA's ragged dot: one program steps through the groups with rows, read from a table the TOG reads as
runtime attributes, each group's B read ahead into slots in turn. No backward: a gradient runs group by group."""

import torch
import triton
import triton.language as tl
from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2
from torch.library import wrap_triton

from pytorchsim import config
from pytorchsim.backend.compiler_bridge import compiler_contract
from pytorchsim.frontend.inductor.gemm_tiles import gemm_tile_candidates
from pytorchsim.frontend.inductor.lowering import NpuLowering, Decline

RAGGED_DOT_BUFFERS = 3


class GroupedMM(NpuLowering):
    name = "grouped_mm"
    ops = (torch.ops.aten._grouped_mm.default,)

    def arguments(self, op, a, b, offs=None, bias=None, out_dtype=None):
        """aten's call, and transformers' (A, B, offs) as the same call without bias or out_dtype."""
        return a, b, offs, bias, out_dtype

    def plan(self, a, b, offs, bias, out_dtype):
        """(BM, BN, BK, GROUPS, SLOTS) for 2-D A times 3-D B grouped by offs, in one dtype, with no bias (BM stays the
        lanes: a row block is a lane multiple)."""
        if a.dim() != 2 or b.dim() != 3 or offs is None:
            return Decline(f"A {a.dim()}-D, B {b.dim()}-D, offs {'given' if offs is not None else 'none'} "
                           "(it takes 2-D x 3-D)")
        if bias is not None or (out_dtype is not None and out_dtype != a.dtype):
            return Decline("a bias or another out_dtype")
        if a.dtype != b.dtype:
            return Decline(f"A {a.dtype} and B {b.dtype}")
        tile = _best_tile(b.shape[2], a.shape[1], a.element_size())
        if tile is None:
            return Decline(f"no mm tile of {config.CONFIG_MACHINE.vector_lanes} rows fits the scratchpad")
        bm = int(config.CONFIG_MACHINE.vector_lanes)
        return {"BM": bm, "BN": tile[0], "BK": tile[1], "GROUPS": min(b.shape[0], a.shape[0] + 1),
                "SLOTS": _slots(bm, *tile, a.shape[1], a.element_size())}

    def impl(self, plan, a, b, offs, bias, out_dtype):
        s, k = a.shape
        n, entries = b.shape[2], plan["GROUPS"] + 3 * plan["SLOTS"] - 2
        c, ends = a.new_empty(s, n), torch.empty_like(offs)
        wrap_triton(_group_ends_kernel)[(1,)](torch.diff(offs, prepend=offs.new_zeros(1)), ends, GROUPS=b.shape[0],
                                              BLOCK=plan["BM"], WINDOW=next_power_of_2(b.shape[0]))
        wrap_triton(_grouped_mm_kernel)[(plan["GROUPS"] if plan["SLOTS"] == 1 else 1, triton.cdiv(n, plan["BN"]), 1)](
            a.contiguous(), b, *_groups(ends, entries), c, b.stride(0), b.stride(1), b.stride(2),
            k, ROWS=s, KP=triton.cdiv(k, plan["BK"]) * plan["BK"], N=n, **plan)
        return c

    def npu_fallback(self, a, b, offs, bias, out_dtype):
        return _math(a, b, offs, bias, out_dtype)


GROUPED_MM = GroupedMM()


def _best_tile(n, k, esize):
    """The (BN, BK) of the machine's best mm tile for BM = lanes, as large as its Triton takes: all of K first (each
    weight read once), then one whose buffers fit (_slots), as XLA's windows of a ragged dot always have theirs, then
    the fewest N tiles; None for none."""
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    tiles = gemm_tile_candidates(lanes, n, k, 4 + esize, esize)
    least = lambda t: (t[2] < k, -_slots(lanes, *t[1:], k, esize), ceildiv(n, t[1]))
    return min(tiles, key=least)[1:] if tiles else None


def _slots(bm, bn, bk, k, esize):
    """The groups whose B is held at once: RAGGED_DOT_BUFFERS, the window buffering level XLA gives a ragged dot, where
    a B tile holds all of K and as many fit the scratchpad with their two A and C; else one, a program a group."""
    lanes, lane_bytes = int(config.CONFIG_MACHINE.vector_lanes), compiler_contract("scratchpad").tile_lane_bytes
    tiles = 2 * [(bm, bk, esize)] + [(bk, bn, esize), (bm, bn, 4 + esize)]
    group = sum(lane_bytes(t, size, lanes) for *t, size in tiles)
    fits = RAGGED_DOT_BUFFERS * group <= int(config.CONFIG_MACHINE.spad_budget)
    return RAGGED_DOT_BUFFERS if bk >= k and fits else 1


@triton.jit
def _grouped_mm_kernel(a_ptr, b_ptr, group_ptr, start_ptr, count_ptr, c_ptr,
                       sbg: tl.constexpr, sbk: tl.constexpr, sbn: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
                       KP: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                       SLOTS: tl.constexpr, GROUPS: tl.constexpr):
    """The rows of each group with rows times its B, by the blocks of BM rows of A that hold some of them. With several
    SLOTS one program steps through those groups, B (all of K) and the first 2 BM rows of A read SLOTS - 1 steps ahead
    into the slots in turn; with one a program is one of the GROUPS. One past the last with rows reads nothing."""
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    if SLOTS > 1:
        group, held = (), ()
        for i in tl.static_range(2 * SLOTS - 1):
            group = group + (_group(b_ptr, group_ptr, start_ptr, i, sbg, BM),)
        for i in tl.static_range(SLOTS - 1):
            held = held + (_read_group(a_ptr, group[i], rk, rn, sbk, sbn, K, ROWS, N, BM),)
        for i in range(0, tl.load(count_ptr).to(tl.int32), SLOTS):
            for j in tl.static_range(SLOTS):
                group = group + (_group(b_ptr, group_ptr, start_ptr, i + 2 * SLOTS - 1 + j, sbg, BM),)
            for j in tl.static_range(SLOTS):
                held = held + (_read_group(a_ptr, group[SLOTS - 1 + j], rk, rn, sbk, sbn, K, ROWS, N, BM),)
                _multiply_group(a_ptr, held[j], group[j], c_ptr, rk, rn, K, ROWS, N, BM)
            group, held = group[SLOTS:], held[SLOTS:]
    else:
        b, s, low, n = _group(b_ptr, group_ptr, start_ptr, tl.program_id(0), sbg, BM)
        for m0 in range(0, n, BM):
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, KP, BK):
                acc += tl.dot(_read_rows(a_ptr, s, m0, n, k0 + rk, K, ROWS, BM),
                              _read_weight(b, k0 + rk, rn, n, sbk, sbn, K, N))
            _write_rows(c_ptr, acc, s, m0, low, n, rn, N, BM)


_grouped_mm_kernel.scratchpad_args = ("a_ptr", "c_ptr")
_grouped_mm_kernel.copied_args = ("b_ptr",)


@triton.jit
def _group(b_ptr, group_ptr, start_ptr, i, sbg: tl.constexpr, BM: tl.constexpr):
    """Entry i of the table: the group's B, the row its first block starts at, whole blocks from A's first as XLA's
    windows are, and where from there its rows start and end (0 for one left over). Group 0 without rows is a step
    too, as in XLA's ragged dot: one block, no row of it written."""
    group, start, end = tl.load(group_ptr + i), tl.maximum(tl.load(start_ptr + i), 0), tl.load(start_ptr + i + 1)
    first = start // BM * BM
    return (b_ptr + group.to(tl.int64) * sbg, first, tl.where(end > start, start - first, 1),
            tl.where(end > start, end - first, tl.where(group == 0, 1, 0)))


@triton.jit
def _read_group(a_ptr, group, rk, rn, sbk: tl.constexpr, sbn: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
                N: tl.constexpr, BM: tl.constexpr):
    """The B of `group`, all of its K, and its first two blocks of A."""
    b, first, low, high = group
    return (_read_weight(b, rk, rn, high, sbk, sbn, K, N), _read_rows(a_ptr, first, 0, high, rk, K, ROWS, BM),
            _read_rows(a_ptr, first, BM, high, rk, K, ROWS, BM))


@triton.jit
def _multiply_group(a_ptr, held, group, c_ptr, rk, rn, K: tl.constexpr, ROWS: tl.constexpr, N: tl.constexpr,
                    BM: tl.constexpr):
    """The rows of `group` times its B, a block at a time from two slots in turn; `held` is what _read_group read, and
    each slot's next block is read once it is used."""
    (w, a, b), (_, first, low, high) = held, group
    for m0 in range(0, high, 2 * BM):
        _write_rows(c_ptr, tl.dot(a, w), first, m0, low, high, rn, N, BM)
        a = _read_rows(a_ptr, first, m0 + 2 * BM, high, rk, K, ROWS, BM)
        if high > m0 + BM:
            _write_rows(c_ptr, tl.dot(b, w), first, m0 + BM, low, high, rn, N, BM)
        b = _read_rows(a_ptr, first, m0 + 3 * BM, high, rk, K, ROWS, BM)


@triton.jit
def _read_weight(b_ptr, rows, cols, nr, sbk: tl.constexpr, sbn: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    """Rows `rows` and columns `cols` of a group's B, zeros past its K and N; nothing for a group of no rows."""
    return tl.load(b_ptr + rows[:, None] * sbk + cols[None, :] * sbn,
                   mask=((rows < K) & (nr > 0))[:, None] & (cols < N)[None, :], other=0.0)


@triton.jit
def _read_rows(a_ptr, first, m0, high, cols, K: tl.constexpr, ROWS: tl.constexpr, BM: tl.constexpr):
    """Columns `cols` of A's rows first + m0 .. first + m0 + BM, whichever group's they are, zeros past A's ends (a block
    that starts in A is all in it where BM divides ROWS); nothing for a block past the group's end `high`."""
    rm = first + m0 + tl.arange(0, BM)
    inside = (m0 < high) & (cols < K)[None, :]
    if ROWS % BM:
        inside = inside & (rm < ROWS)[:, None]
    return tl.load(a_ptr + rm[:, None] * K + cols[None, :], mask=inside, other=0.0)


@triton.jit
def _write_rows(c_ptr, acc, first, m0, low, high, cols, N: tl.constexpr, BM: tl.constexpr):
    """`acc` stored as columns `cols` of C's rows first + m0 .. first + m0 + BM, those of the group: low .. high."""
    rm = m0 + tl.arange(0, BM)
    tl.store(c_ptr + (first + rm)[:, None] * N + cols[None, :], acc.to(c_ptr.dtype.element_ty),
             mask=((rm >= low) & (rm < high))[:, None] & (cols < N)[None, :])


@triton.jit
def _group_ends_kernel(sizes_ptr, ends_ptr, GROUPS: tl.constexpr, BLOCK: tl.constexpr, WINDOW: tl.constexpr):
    """Each group's end row, the sum of the sizes in the window that ends at it: the reduce-window XLA's ragged dot
    gets its group ends from. A launch for each grouped matmul, as XLA's two in a graph each have their own."""
    of = tl.arange(0, WINDOW)
    sizes = tl.load(sizes_ptr + of, mask=of < GROUPS, other=0)
    for first in range(0, GROUPS, BLOCK):
        group = first + tl.arange(0, BLOCK)
        ends = tl.sum(tl.where(of[None, :] <= group[:, None], sizes[None, :], 0), axis=1)
        tl.store(ends_ptr + group, ends, mask=group < GROUPS)


def _groups(offs, entries):
    """From offs (each group's end row), for each of `entries` entries and one more: the i-th of group 0 and the groups
    with rows, the count of groups whose running count of those is at most i (all, for one left over), and its first
    row, the last end among those groups (the end of the rows, for one left over); and how many those groups are."""
    ranks = torch.cumsum(offs > torch.nn.functional.pad(offs[:-1], (1, 0), value=-1), 0)
    before = ranks[None, :] <= torch.arange(entries + 1, device=offs.device)[:, None]
    return before.sum(1), torch.where(before, offs[None, :], 0).amax(1), ranks[-1:]


def _math(a, b, offs, bias, out_dtype):
    """Group by group with matmul: rows offs[g-1]:offs[g] of A times B[g] into an [S, N] output whose rows
    past offs[-1] are zero, as transformers' fallback gives them; a bias is refused, as aten refuses it."""
    if bias is not None:
        raise RuntimeError("Bias not supported yet")
    c = a.new_zeros(a.shape[0], b.shape[-1])
    lo = 0
    for gi, hi in enumerate(offs.tolist()):
        c[lo:hi] = a[lo:hi] @ b[gi]
        lo = hi
    return c.to(out_dtype) if out_dtype is not None else c
