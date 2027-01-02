"""aten._grouped_mm and transformers' grouped_mm_fallback (2-D A grouped by offs, times 3-D B) as one Triton kernel, a
window of a group a step as XLA's ragged dot: one program steps through the windows of the groups with rows, which it
finds from the groups' ends, and keeps the rows a mask gives the group. A gradient runs group by group."""

import torch
import triton
import triton.language as tl
from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2
from torch.library import wrap_triton
from triton._utils import TRITON_MAX_TENSOR_NUMEL

from pytorchsim import config
from pytorchsim.frontend.inductor.lowering import NpuLowering, Decline
from pytorchsim.frontend.inductor.matmul_window import RAGGED_DOT_BUFFERS, RaggedDot


class GroupedMM(NpuLowering):
    name = "grouped_mm"
    ops = (torch.ops.aten._grouped_mm.default,)

    def arguments(self, op, a, b, offs=None, bias=None, out_dtype=None):
        """aten's call, and transformers' (A, B, offs) as the same call without bias or out_dtype."""
        return a, b, offs, bias, out_dtype

    def plan(self, a, b, offs, bias, out_dtype):
        """The window of 2-D A times 3-D B grouped by offs, in one dtype, with no bias: WM rows of A and WN columns of
        B, in blocks of BM and BN, all of K, SLOTS of A and of B held at once, and SUMS windows of the output held to the
        end (0: a step writes its own)."""
        if a.dim() != 2 or b.dim() != 3 or offs is None:
            return Decline(f"A {a.dim()}-D, B {b.dim()}-D, offs {'given' if offs is not None else 'none'} "
                           "(it takes 2-D x 3-D)")
        if bias is not None or (out_dtype is not None and out_dtype != a.dtype):
            return Decline("a bias or another out_dtype")
        if a.dtype != b.dtype:
            return Decline(f"A {a.dtype} and B {b.dtype}")
        dot = RaggedDot(b.shape[0], *a.shape, b.shape[2])
        if (window := dot.window()) is None:
            return Decline("no window of all of K fits the scratchpad")
        (rows, columns), k = window, a.shape[1]
        plan = {"BM": next_power_of_2(rows), "WM": rows, "BN": next_power_of_2(columns), "WN": columns,
                "BK": next_power_of_2(k), "SLOTS": RAGGED_DOT_BUFFERS,
                "SUMS": ceildiv(a.shape[0], rows) if dot.whole_output else 0}
        if not _is_held(plan, k, a.element_size()):
            return Decline(f"a window of {rows} x {columns} x {k} {a.dtype} in {RAGGED_DOT_BUFFERS} slots")
        return plan

    def impl(self, plan, a, b, group_sizes, bias, out_dtype):
        s, k = a.shape
        n, groups = b.shape[2], {"GROUPS": b.shape[0], "WINDOW": next_power_of_2(b.shape[0])}
        c, ends = a.new_empty(s, n), torch.empty_like(group_sizes)
        lanes = int(config.CONFIG_MACHINE.vector_lanes)
        wrap_triton(_group_ends_kernel)[(1,)](group_sizes, ends, BLOCK=lanes, **groups)
        made_once, pad = torch.ops.torchsim.made_once, torch.nn.functional.pad
        zero = made_once(ends.new_zeros(1, dtype=torch.int32))
        longer = made_once(pad(zero, (0, b.shape[0])) + pad(ends.to(torch.int32), (1, 0)))
        starts = longer.as_strided(ends.shape, (1,)) if b.shape[0] % lanes else made_once(longer[:-1])
        wrap_triton(_grouped_mm_kernel)[(triton.cdiv(n, plan["WN"]), 1, 1)](
            a.contiguous(), b, _output_mask(starts, ends, s), ends, zero, c, b.stride(0), b.stride(1), b.stride(2), k,
            ROWS=s, N=n, STEPS=min(b.shape[0], s + 1) + ceildiv(s, plan["WM"]), **groups, **plan)
        return c

    def prepare(self, op, a, b, offs=None, bias=None, out_dtype=None):
        """The call with the size of each group, not its end, for impl: a kernel for all grouped matmuls of the graph by
        the same `offs`, as XLA has one."""
        from torch._inductor.virtualized import V

        made = V.graph.__dict__.setdefault("npu_group_sizes", {})
        if id(offs) not in made:
            made[id(offs)] = offs, _group_sizes(offs)
        return (a, b, made[id(offs)][1], bias, out_dtype), {}

    def npu_fallback(self, a, b, offs, bias, out_dtype):
        return _math(a, b, offs, bias, out_dtype)


GROUPED_MM = GroupedMM()


def _is_held(plan, k, esize):
    """Whether the blocks of `plan` are ones Triton takes and its slots, each with a sum and its output, and its SUMS fit
    a lane."""
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    features, columns = ceildiv(k, lanes), ceildiv(plan["WN"], lanes)
    slot = (k * columns + plan["WM"] * features) * esize + plan["WM"] * (columns * (4 + esize) + 1)
    sums = plan["SUMS"] * plan["WM"] * columns * 4
    return (plan["BK"] * max(plan["BN"], plan["BM"]) <= TRITON_MAX_TENSOR_NUMEL
            and plan["SLOTS"] * slot + sums < int(config.CONFIG_MACHINE.spad_budget))


@triton.jit
def _grouped_mm_kernel(a_ptr, b_ptr, mask_ptr, ends_ptr, zero_ptr, c_ptr,
                       sbg: tl.constexpr, sbk: tl.constexpr, sbn: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
                       N: tl.constexpr, BM: tl.constexpr, WM: tl.constexpr, BN: tl.constexpr, WN: tl.constexpr,
                       BK: tl.constexpr, SLOTS: tl.constexpr, SUMS: tl.constexpr, STEPS: tl.constexpr,
                       GROUPS: tl.constexpr, WINDOW: tl.constexpr):
    """The rows of each group with rows times its B, a window of WM rows of A a step, a program for WN columns. A step's
    A, its mask and, where its group is another than the step's before, B (all of K) are read SLOTS - 1 steps ahead, B
    into the next slot in turn. A step past the last reads and multiplies nothing. A step adds the rows its mask
    keeps to the output, or to the SUMS windows of it, which are written at the end."""
    rn = tl.program_id(0) * WN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    cols = tl.arange(0, BN) < WN
    if N % WN:
        cols = cols & (rn < N)
    of = tl.arange(0, WINDOW)
    ends = tl.load(ends_ptr + of, mask=of < GROUPS, other=0).to(tl.int32)
    starts = tl.load(ends_ptr + of - 1, mask=(of > 0) & (of < GROUPS), other=tl.load(zero_ptr)).to(tl.int32)
    windows = tl.where(ends > starts, (ends - 1) // WM - starts // WM + 1, tl.where(of == 0, 1, 0))
    count = tl.minimum(tl.sum(windows, axis=0), STEPS)
    step, a, kept, w, sums = (), (), (), (), ()
    for q in tl.static_range(SUMS):
        sums = sums + (tl.zeros((BM, BN), dtype=tl.float32),)
    step = step + ((b_ptr, 0, 0, 0, tl.max(tl.where(of == 0, ends, 0), axis=0)),)
    for i in tl.static_range(2 * SLOTS - 2):
        step = step + (_step(b_ptr, step[i], ends, of, sbg, WM, SLOTS, GROUPS),)
    for q in tl.static_range(SLOTS):
        w = w + (_read_weight(step[0][0], rk, rn, cols, step[0][1] == q, sbk, sbn, K),)
    for i in tl.static_range(SLOTS - 1):
        a = a + (_read_rows(a_ptr, step[i], rk, K, ROWS, BM, WM),)
        kept = kept + (_read_mask(mask_ptr, step[i], ROWS, BM, WM),)
        if i > 0:
            w = _read_group(w, step[i - 1], step[i], i, rk, rn, cols, sbk, sbn, K, ROWS, WM, SLOTS)
    for i in range(0, count, SLOTS):
        for j in tl.static_range(SLOTS):
            step = step + (_step(b_ptr, step[2 * SLOTS - 2 + j], ends, of, sbg, WM, SLOTS, GROUPS),)
        for j in tl.static_range(SLOTS):
            a = a + (_read_rows(a_ptr, step[SLOTS - 1 + j], rk, K, ROWS, BM, WM),)
            kept = kept + (_read_mask(mask_ptr, step[SLOTS - 1 + j], ROWS, BM, WM),)
            w = _read_group(w, step[SLOTS - 2 + j], step[SLOTS - 1 + j], (SLOTS - 1 + j) % SLOTS, rk, rn, cols, sbk,
                            sbn, K, ROWS, WM, SLOTS)
            if step[j][1] >= 0:
                acc = _multiply(a[j], w if ROWS > WM else w[j:j + 1], step[j][1], 0)
                if SUMS > 0:
                    sums = _add_rows(sums, acc, step[j][2], kept[j], WM)
                else:
                    _add_to_output(c_ptr, acc, step[j][2], kept[j], rn, cols, N, ROWS, BM, WM)
        step, a, kept = step[SLOTS:], a[SLOTS:], kept[SLOTS:]
    for q in tl.static_range(SUMS):
        _write_window(c_ptr, sums[q], q * WM, rn, cols, N, ROWS, BM, WM)


_grouped_mm_kernel.scratchpad_args = ("a_ptr", "mask_ptr", "ends_ptr", "zero_ptr", "c_ptr")
_grouped_mm_kernel.picked_args = ("mask_ptr",)
_grouped_mm_kernel.uncounted_args = ("b_ptr",)
_grouped_mm_kernel.operand_args = ("b_ptr", "mask_ptr", "a_ptr", "ends_ptr", "zero_ptr")
_grouped_mm_kernel.flops = lambda args: 2 * args["ROWS"] * args["N"] * args["K"]


@triton.jit
def _step(b_ptr, before, ends, of, sbg: tl.constexpr, WM: tl.constexpr, SLOTS: tl.constexpr, GROUPS: tl.constexpr):
    """The step after `before`: the B of its group and the slot it is in, -1 past the last, the first row of its window,
    its group and the end of that. It is the group's next window with rows, else the first of the next group with rows,
    whose end is the least of `ends` past the group's."""
    _, slot, row, group, end = before
    later = ends > end
    following = tl.min(tl.where(later, of, GROUPS), axis=0)
    until = tl.min(tl.where(later, ends, 2147483647), axis=0)
    more, found = row + WM < end, following < GROUPS
    turn = tl.where(slot + 1 == SLOTS, 0, slot + 1)
    slot = tl.where(more, slot, tl.where(found, turn, -1))
    row = tl.maximum(tl.where(more, row + WM, end // WM * WM), 0)
    group = tl.where(more, group, following)
    end = tl.where(more, end, tl.where(found, until, end))
    return b_ptr + group.to(tl.int64) * sbg, slot, row, group, end


@triton.jit
def _in_window(row, ROWS: tl.constexpr, BM: tl.constexpr, WM: tl.constexpr):
    """Which rows of a block are of the window of WM at `row` of A, which is all in A where WM divides ROWS."""
    inside = tl.arange(0, BM) < WM
    if ROWS % WM:
        inside = inside & (row + tl.arange(0, BM) < ROWS)
    return inside


@triton.jit
def _read_mask(mask_ptr, step, ROWS: tl.constexpr, BM: tl.constexpr, WM: tl.constexpr):
    """Which rows of the window of `step` are its group's; nothing for a step past the last."""
    _, slot, row, group, _ = step
    inside = (slot >= 0) & _in_window(row, ROWS, BM, WM)
    return tl.load(mask_ptr + group * ROWS + row + tl.arange(0, BM), mask=inside, other=0).to(tl.int1)


@triton.jit
def _read_group(w, before, step, turn: tl.constexpr, rk, rn, cols, sbk: tl.constexpr, sbn: tl.constexpr,
                K: tl.constexpr, ROWS: tl.constexpr, WM: tl.constexpr, SLOTS: tl.constexpr):
    """The slots `w` of B with the B of `step` in its own, read where the step `before` is of another group. Where all
    of A is one window each step is, and the slot is its `turn`."""
    out = ()
    for q in tl.static_range(SLOTS):
        held = w[q]
        if ROWS > WM or q == turn:
            if (step[1] == q) & (before[1] != q):
                held = _read_weight(step[0], rk, rn, cols, True, sbk, sbn, K)
        out = out + (held,)
    return out


@triton.jit
def _read_weight(b_ptr, rows, rn, cols, wanted, sbk: tl.constexpr, sbn: tl.constexpr, K: tl.constexpr):
    """Rows `rows` and the columns `rn` that `cols` leaves of a group's B, zeros past them; nothing where not
    `wanted`."""
    return tl.load(b_ptr + rows[:, None] * sbk + rn[None, :] * sbn,
                   mask=((rows < K) & wanted)[:, None] & cols[None, :], other=0.0)


@triton.jit
def _read_rows(a_ptr, step, cols, K: tl.constexpr, ROWS: tl.constexpr, BM: tl.constexpr, WM: tl.constexpr):
    """Columns `cols` of the window of A of `step`, whichever group's its rows are, zeros past A's ends (a window that
    starts in A is all in it where WM divides ROWS); nothing for a step past the last."""
    rm = step[2] + tl.arange(0, BM)
    inside = (step[1] >= 0) & _in_window(step[2], ROWS, BM, WM)[:, None] & (cols < K)[None, :]
    return tl.load(a_ptr + rm[:, None] * K + cols[None, :], mask=inside, other=0.0)


@triton.jit
def _multiply(a, w, slot, q: tl.constexpr):
    """`a` times the B of `w` in `slot`, which is `q` or one behind it: one branch with an arm a slot, as one of them
    runs, so that a step holds one output."""
    if q + 1 == len(w):
        return tl.dot(a, w[q])
    else:
        if slot == q:
            acc = tl.dot(a, w[q])
        else:
            acc = _multiply(a, w, slot, q + 1)
        return acc


@triton.jit
def _add_rows(sums, acc, row, kept, WM: tl.constexpr):
    """`sums` with the rows of `acc` that are `kept` added to the window that starts at `row`."""
    part = tl.where(kept[:, None], acc, 0.0)
    out = ()
    for q in tl.static_range(len(sums)):
        held = sums[q]
        if row == q * WM:
            held = held + part
        out = out + (held,)
    return out


@triton.jit
def _add_to_output(c_ptr, acc, row, kept, rn, cols, N: tl.constexpr, ROWS: tl.constexpr, BM: tl.constexpr,
                   WM: tl.constexpr):
    """The window of the output that starts at `row` read, with the rows of `acc` that are `kept` in it, and written, as
    XLA does where it does not hold all of the output."""
    inside = _in_window(row, ROWS, BM, WM)[:, None] & cols[None, :]
    held = tl.load(c_ptr + (row + tl.arange(0, BM))[:, None] * N + rn[None, :], mask=inside, other=0.0)
    _write_window(c_ptr, tl.where(kept[:, None], acc, held.to(tl.float32)), row, rn, cols, N, ROWS, BM, WM)


@triton.jit
def _write_window(c_ptr, acc, row, rn, cols, N: tl.constexpr, ROWS: tl.constexpr, BM: tl.constexpr, WM: tl.constexpr):
    """`acc` stored as the columns `rn` that `cols` leaves of the window of the output that starts at `row`."""
    tl.store(c_ptr + (row + tl.arange(0, BM))[:, None] * N + rn[None, :], acc.to(c_ptr.dtype.element_ty),
             mask=_in_window(row, ROWS, BM, WM)[:, None] & cols[None, :])


@triton.jit
def _group_ends_kernel(sizes_ptr, ends_ptr, GROUPS: tl.constexpr, BLOCK: tl.constexpr, WINDOW: tl.constexpr):
    """Each group's end row, the sum of the sizes in the window that ends at it: the reduce-window XLA's ragged dot
    gets its group ends from. A launch for each grouped matmul, as XLA's two in a graph each have their own; its 2
    instructions there, beside the bitcasts before it and behind, are the window and its constant."""
    of = tl.arange(0, WINDOW)
    sizes = tl.load(sizes_ptr + of, mask=of < GROUPS, other=0)
    for first in range(0, GROUPS, BLOCK):
        group = first + tl.arange(0, BLOCK)
        ends = tl.sum(tl.where(of[None, :] <= group[:, None], sizes[None, :], 0), axis=1)
        tl.store(ends_ptr + group, ends, mask=group < GROUPS)


_group_ends_kernel.scratchpad_args = ("sizes_ptr", "ends_ptr")
_group_ends_kernel.takes_a_constant = True
_group_ends_kernel.instructions = 2
_group_ends_kernel.sums_a_column = True


def _output_mask(starts, ends, rows):
    """Which of `rows` rows are each group's, [groups, rows]: a kernel of its own for each grouped matmul, as XLA's
    output_mask."""
    row = torch.arange(rows, dtype=torch.int32, device=ends.device)
    return (starts[:, None] <= row) & (row < ends[:, None])


def _group_sizes(offs):
    """The buffer of the rows of each group, from its end row and that of the one before."""
    from torch._inductor import ir
    from torch._inductor.virtualized import ops

    end = offs.make_loader()

    def size(idx):
        later = ops.ge(ops.index_expr(idx[0], torch.int64), ops.constant(1, torch.int64))
        before = ops.masked(later, lambda: end([idx[0] - 1]), 0)
        return ops.sub(end(idx), before)

    sizes = ir.Pointwise.create(device=offs.get_device(), dtype=offs.get_dtype(), inner_fn=size, ranges=offs.get_size())
    sizes.realize()
    return sizes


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
