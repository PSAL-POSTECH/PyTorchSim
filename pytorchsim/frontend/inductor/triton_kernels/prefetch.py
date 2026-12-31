"""The kernel that copies a tensor, or a piece of one, between DRAM and its slot in the scratchpad: in before the graph's
first kernel (XLA's cross-program prefetch) or beside the kernels, ahead of its reader; out beside them, for a result
memory_space_assignment evicts. Each tile is one DMA."""

import triton
import triton.language as tl
from torch._inductor import ir
from torch._inductor.codegen.wrapper import PythonWrapperCodegen
from torch._inductor.runtime.hints import TRITON_MAX_TENSOR_NUMEL
from torch._inductor.runtime.runtime_utils import last_power_of_2, next_power_of_2
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.inductor import memory_space_assignment
from pytorchsim.frontend.inductor.backend_options import options, tensor_arg


@triton.jit
def _prefetch_kernel(x_ptr, o_ptr, FIRST: tl.constexpr, RUNS: tl.constexpr, RUN_STEP: tl.constexpr,
                     ROWS: tl.constexpr, ROW_STEP: tl.constexpr, COLUMNS: tl.constexpr, COLUMN_STEP: tl.constexpr,
                     ROW_BLOCK: tl.constexpr, COLUMN_BLOCK: tl.constexpr):
    row, column = tl.arange(0, ROW_BLOCK)[:, None], tl.arange(0, COLUMN_BLOCK)[None, :]
    for run in range(0, RUNS):
        for block in range(0, ROWS // ROW_BLOCK):
            at = FIRST + run * RUN_STEP + (block * ROW_BLOCK + row) * ROW_STEP + column * COLUMN_STEP
            tl.store(o_ptr + at, tl.load(x_ptr + at, mask=column < COLUMNS), mask=column < COLUMNS)
        if ROWS % ROW_BLOCK != 0:
            at = FIRST + run * RUN_STEP + (ROWS // ROW_BLOCK * ROW_BLOCK + row) * ROW_STEP + column * COLUMN_STEP
            live = (row < ROWS % ROW_BLOCK) & (column < COLUMNS)
            tl.store(o_ptr + at, tl.load(x_ptr + at, mask=live), mask=live)


def launch(wrapper, name, start=0, size=None, out=False, **launched):
    """Write the launch that copies `name` in or `out`, or its `size` bytes from byte `start` on (whole rows, or a part of
    an only row), launched as generate_kernel_call's `launched` says: one program, in the largest blocks of whole
    rows a lane's scratchpad budget holds, a power of two, and one of the rows left."""
    buffer = ir.InputsKernel.unwrap_storage_for_input(V.graph.get_buffer(name))
    machine, layout = config.CONFIG_MACHINE, buffer.get_layout()
    at, itemsize = memory_space_assignment.slot_layout(name), layout.dtype.itemsize
    first, count = start // itemsize, at.rows * at.columns
    count = count - first if size is None else min(size // itemsize, count - first)
    rows, columns = (1, count) if at.rows == 1 else (count // at.columns, at.columns)
    runs, rows, row_step = (1, rows, at.columns) if at.step == 1 else (rows // at.step, at.step, 1)
    room = min(machine.spad_budget // itemsize * machine.vector_lanes, TRITON_MAX_TENSOR_NUMEL)
    column_block = next_power_of_2(columns)
    row_block = min(next_power_of_2(rows), last_power_of_2(max(room // column_block, 1)))
    slot = tensor_arg("in" if out else "out", layout, memory_space_assignment.SCRATCHPAD)
    slot["sizes"], slot["strides"] = memory_space_assignment.slot_shape(name)
    slot["readers"] = memory_space_assignment.readers((name,))
    args = [slot, tensor_arg("out", layout)] if out else [tensor_arg("in", layout), slot]
    spec = options(args, (1, 1, 1), ["z", "y", "x"], True)
    tensors = {"x_ptr": buffer, "o_ptr": buffer}
    blocks = {"FIRST": first, "RUNS": runs, "RUN_STEP": at.columns * at.step, "ROWS": rows, "ROW_STEP": row_step,
              "COLUMNS": columns, "COLUMN_STEP": at.step, "ROW_BLOCK": row_block, "COLUMN_BLOCK": column_block}
    kernel, triton_meta, inductor_meta, grid = PythonWrapperCodegen.define_user_defined_triton_kernel(
        wrapper, _prefetch_kernel, [], {**tensors, **blocks, **spec}, None, None, [(1, 1, 1)], None, tuple(spec))
    wrapper.generate_kernel_call(
        kernel, [name, name, *grid], arg_types=[layout.dtype, layout.dtype, *map(type, grid)],
        raw_keys=[*tensors, *[""] * len(grid)], raw_args=[*tensors.values(), *grid], triton_meta=triton_meta,
        inductor_meta=inductor_meta, device=buffer.get_device(), **launched)
