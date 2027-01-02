"""The kernel that copies a tensor, or a piece of one, between DRAM and its slot in the scratchpad: in before the graph's
first kernel (XLA's cross-program prefetch) or beside the kernels, ahead of its reader; out beside them, for a result
memory_space_assignment evicts. Each tile is one DMA."""

import triton
import triton.language as tl
from torch._inductor import ir
from torch._inductor.codegen.wrapper import PythonWrapperCodegen
from torch._inductor.runtime.hints import TRITON_MAX_TENSOR_NUMEL
from torch._inductor.runtime.runtime_utils import ceildiv, last_power_of_2, next_power_of_2
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.inductor import memory_space_assignment
from pytorchsim.frontend.inductor.backend_options import options, tensor_arg


@triton.jit
def _prefetch_kernel(x_ptr, o_ptr, FIRST: tl.constexpr, FIRST_BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
                     RUN_ROWS: tl.constexpr, INNER_STEP: tl.constexpr, ROWS: tl.constexpr, ROW_STEP: tl.constexpr,
                     LANE_COLUMNS: tl.constexpr, COLUMNS: tl.constexpr, COLUMN_STEP: tl.constexpr,
                     ROW_BLOCK: tl.constexpr, COLUMN_BLOCK: tl.constexpr):
    row, column = tl.arange(0, ROW_BLOCK)[:, None], tl.arange(0, COLUMN_BLOCK)[None, :]
    for block in range(FIRST_BLOCK, FIRST_BLOCK + BLOCKS):
        run, part = block // tl.cdiv(ROWS, ROW_BLOCK), block % tl.cdiv(ROWS, ROW_BLOCK)
        inner, piece = run // (RUN_ROWS // ROWS), run % (RUN_ROWS // ROWS)
        before = (inner // INNER_STEP * RUN_ROWS + piece * ROWS) * INNER_STEP + inner % INNER_STEP
        first = FIRST + before // COLUMN_STEP * LANE_COLUMNS * COLUMN_STEP + before % COLUMN_STEP
        at = first + (part * ROW_BLOCK + row) * ROW_STEP + column * COLUMN_STEP
        if ROWS % ROW_BLOCK == 0:
            live = column < COLUMNS
        else:
            live = (part * ROW_BLOCK + row < ROWS) & (column < COLUMNS)
        tl.store(o_ptr + at, tl.load(x_ptr + at, mask=live), mask=live)


def launch(wrapper, name, start=0, size=None, out=False, **launched):
    """Write the launch that copies `name` in or `out`, or the blocks of rows (of a single row the columns) that begin in
    its `size` bytes from byte `start` on, launched as generate_kernel_call's `launched` says: one program, in blocks of a
    power of two of whole rows, the largest a lane's scratchpad budget and a piece of a copy hold."""
    buffer = ir.InputsKernel.unwrap_storage_for_input(V.graph.get_buffer(name))
    machine, layout = config.CONFIG_MACHINE, buffer.get_layout()
    at, itemsize = memory_space_assignment.slot_layout(name), layout.dtype.itemsize
    row_step = at.inner_step // at.step * at.columns * at.step + at.inner_step % at.step
    rows = min(at.run_rows, at.step // at.inner_step) if at.inner_step < at.step else at.run_rows
    columns = at.columns
    room = min(machine.spad_budget // itemsize * machine.vector_lanes, TRITON_MAX_TENSOR_NUMEL)
    piece = memory_space_assignment.Options().slice_bytes // (columns * itemsize)
    row_block = min(next_power_of_2(rows), *(last_power_of_2(max(n, 1))
                                            for n in (room // next_power_of_2(columns), piece)))

    def begun(byte):
        """How many blocks, of a single row columns, begin before byte `byte` of the slot."""
        element = min(ceildiv(byte, itemsize), at.rows * at.columns)
        row = ceildiv(element, at.columns)
        return element if at.rows == 1 else row // rows * ceildiv(rows, row_block) + ceildiv(row % rows, row_block)

    low, high = begun(start), begun(at.rows * at.columns * itemsize if size is None else start + size)
    first, first_block, blocks = 0, low, high - low
    if at.rows == 1:
        first, columns, first_block, blocks = low, high - low, 0, 1
    column_block = next_power_of_2(columns)
    slot = tensor_arg("in" if out else "out", layout, memory_space_assignment.SCRATCHPAD)
    slot.update(memory_space_assignment.slot_fields(name))
    args = [slot, tensor_arg("out", layout)] if out else [tensor_arg("in", layout), slot]
    spec = options(args, (1, 1, 1), ["z", "y", "x"], True)
    tensors = {"x_ptr": buffer, "o_ptr": buffer}
    shape = {"FIRST": first, "FIRST_BLOCK": first_block, "BLOCKS": blocks, "RUN_ROWS": at.run_rows,
             "INNER_STEP": at.inner_step, "ROWS": rows, "ROW_STEP": row_step, "LANE_COLUMNS": at.columns,
             "COLUMNS": columns, "COLUMN_STEP": at.step, "ROW_BLOCK": row_block, "COLUMN_BLOCK": column_block}
    kernel, triton_meta, inductor_meta, grid = PythonWrapperCodegen.define_user_defined_triton_kernel(
        wrapper, _prefetch_kernel, [], {**tensors, **shape, **spec}, None, None, [(1, 1, 1)], None, tuple(spec))
    wrapper.generate_kernel_call(
        kernel, [name, name, *grid], arg_types=[layout.dtype, layout.dtype, *map(type, grid)],
        raw_keys=[*tensors, *[""] * len(grid)], raw_args=[*tensors.values(), *grid], triton_meta=triton_meta,
        inductor_meta=inductor_meta, device=buffer.get_device(), **launched)
