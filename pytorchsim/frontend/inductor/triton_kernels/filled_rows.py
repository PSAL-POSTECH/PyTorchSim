"""torchsim.filled_rows: rows written at their indices into a matrix filled with one value, one Triton kernel that fills
it and then writes them, as XLA fuses the broadcast a scatter writes into with the scatter of a matrix."""

import torch
import triton
import triton.language as tl
from torch.library import wrap_triton
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch.utils._python_dispatch import _disable_current_modes

from pytorchsim.frontend.inductor.lowering import NpuLowering, Decline
from pytorchsim.frontend.inductor.triton_kernels import fits_scratchpad

_lib = torch.library.Library("torchsim", "FRAGMENT")
_lib.define("filled_rows(Tensor at, Tensor values, int rows, Scalar fill, bool from_end=True) -> Tensor",
            tags=torch.Tag.pt2_compliant_tag)


def _filled_rows(at, values, rows, fill, from_end=True):
    """A negative index counts from the end, or, where not `from_end`, as one of `rows` at least, writes nothing."""
    if not from_end:
        made = values.new_full((rows + 1, values.shape[1]), fill)
        return made.index_put((torch.where((at < 0) | (at >= rows), rows, at),), values)[:rows]
    return values.new_full((rows, values.shape[1]), fill).index_put((at,), values)


torch.library.impl("torchsim::filled_rows", "CompositeExplicitAutograd", lib=_lib)(_filled_rows)
torch.library.register_fake("torchsim::filled_rows", lib=_lib)(_filled_rows)


class FilledRows(NpuLowering):
    name = "filled_rows"
    ops = (torch.ops.torchsim.filled_rows.default,)
    has_slot = True

    def plan(self, at, values, rows, fill, from_end=True):
        """The rows of a tile of the matrix and of one of the values, which have all the columns: a power of two, or the
        rows are no tiles'."""
        columns, length = values.shape[1], next_power_of_2(values.shape[0])
        if columns != next_power_of_2(columns):
            return Decline(f"{columns} columns are not a power of two")
        block = max(next_power_of_2(rows), length)
        while block > 8 and not fits_scratchpad([(block, columns, values.element_size())] * 2):
            block //= 2
        if not fits_scratchpad([(block, columns, values.element_size())] * 2):
            return Decline(f"{columns} columns overrun the scratchpad budget")
        return {"BR": min(block, next_power_of_2(rows)), "BN": min(block, length)}

    def impl(self, plan, at, values, rows, fill, from_end=True):
        out = values.new_empty(rows, values.shape[1])
        wrap_triton(_filled_rows_kernel)[(1, 1, 1)](
            at, values.contiguous(), out, _bits(fill, values.dtype),
            values.shape[0], rows, values.shape[1], FROM_END=from_end, **plan)
        return out

    def npu_fallback(self, at, values, rows, fill, from_end=True):
        return _filled_rows(at, values, rows, fill, from_end)


FILLED_ROWS = FilledRows()


def _bits(fill, dtype):
    """The integer that has the bits of `fill` as `dtype`: a kernel's constant has no name for an infinity."""
    with _disable_current_modes():
        held = torch.full((), fill, dtype=dtype)
        if dtype.is_floating_point:
            held = held.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[dtype.itemsize])
        return int(held)


@triton.jit
def _filled(rows: tl.constexpr, columns: tl.constexpr, BITS: tl.constexpr, dtype: tl.constexpr):
    """A tile of the value of `dtype` whose bits are the integer BITS, one dimension of one column."""
    shape: tl.constexpr = (rows,) if columns == 1 else (rows, columns)
    size: tl.constexpr = dtype.primitive_bitwidth
    held: tl.constexpr = tl.int16 if size == 16 else tl.int32 if size == 32 else tl.int64
    return tl.full(shape, BITS, held).to(dtype, bitcast=True) if dtype.is_floating() else tl.full(shape, BITS, dtype)


@triton.jit
def _row_at(at, is_row, R: tl.constexpr, FROM_END: tl.constexpr):
    """The row each index names and whether it is written."""
    if FROM_END:
        return tl.where(at < 0, at + R, at), is_row
    return at, is_row & (at >= 0) & (at < R)


@triton.jit
def _filled_rows_kernel(at_ptr, v_ptr, o_ptr, BITS: tl.constexpr, N: tl.constexpr, R: tl.constexpr, C: tl.constexpr,
                        BR: tl.constexpr, BN: tl.constexpr, FROM_END: tl.constexpr):
    """Every row of the matrix filled, and then each row of the values written where its index says, from the end where
    that is negative, or not where it is outside unless FROM_END; rows of one element are one tile of them."""
    if C == 1:
        for start in range(0, R, BR):
            row = start + tl.arange(0, BR)
            tl.store(o_ptr + row, _filled(BR, C, BITS, o_ptr.dtype.element_ty), mask=row < R)
        for start in range(0, N, BN):
            row = start + tl.arange(0, BN)
            at = tl.load(at_ptr + row, mask=row < N, other=0)
            at, written = _row_at(at, row < N, R, FROM_END)
            tl.store(o_ptr + at, tl.load(v_ptr + row, mask=row < N), mask=written)
    else:
        column = tl.arange(0, C)[None, :]
        for start in range(0, R, BR):
            row = start + tl.arange(0, BR)[:, None]
            tl.store(o_ptr + row * C + column, _filled(BR, C, BITS, o_ptr.dtype.element_ty), mask=row < R)
        for start in range(0, N, BN):
            row = start + tl.arange(0, BN)
            at = tl.load(at_ptr + row, mask=row < N, other=0)
            at, written = _row_at(at, row < N, R, FROM_END)
            row = row[:, None]
            tl.store(o_ptr + at[:, None] * C + column, tl.load(v_ptr + row * C + column, mask=row < N),
                     mask=written[:, None])


_filled_rows_kernel.scratchpad_args = ("at_ptr", "v_ptr", "o_ptr")
_filled_rows_kernel.fills_and_scatters = True
_filled_rows_kernel.takes_a_constant = True
