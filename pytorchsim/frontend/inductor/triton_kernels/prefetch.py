"""The kernel that copies a graph input, or a piece of one, from DRAM into the scratchpad: before the graph's first
kernel for the input memory_space_assignment keeps on chip from then on (XLA's cross-program prefetch), beside the
kernels for one it brings in ahead of its reader. Each tile is a DMA straight into the input's slot."""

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
def _prefetch_kernel(x_ptr, o_ptr, FIRST: tl.constexpr, ROWS: tl.constexpr, COLUMNS: tl.constexpr,
                         STRIDE: tl.constexpr, ROW_BLOCK: tl.constexpr, COLUMN_BLOCK: tl.constexpr):
    column = tl.arange(0, COLUMN_BLOCK)[None, :]
    for start in range(0, ROWS, ROW_BLOCK):
        row = start + tl.arange(0, ROW_BLOCK)[:, None]
        at, live = FIRST + row * STRIDE + column, column < COLUMNS
        tl.store(o_ptr + at, tl.load(x_ptr + at, mask=live), mask=live)


def launch(wrapper, name, start=0, size=None, out=False, **launched):
    """Write the launch that copies `name` in or `out`, or the blocks of rows (of a single row the columns) that begin in
    its `size` bytes from byte `start` on, launched as generate_kernel_call's `launched` says: one program, in blocks of a
    power of two of whole rows, the largest a lane's scratchpad budget and a piece of a copy hold."""
    buffer = ir.InputsKernel.unwrap_storage_for_input(V.graph.get_buffer(name))
    machine, layout = config.CONFIG_MACHINE, buffer.get_layout()
    at, itemsize = memory_space_assignment.slot_layout(name), layout.dtype.itemsize
    first, count = start // itemsize, at.rows * at.columns
    count = count - first if size is None else min(size // itemsize, count - first)
    rows, columns = (1, count) if at.rows == 1 else (count // at.columns, at.columns)
    room = min(machine.spad_budget // itemsize * machine.vector_lanes, TRITON_MAX_TENSOR_NUMEL)
    column_block = next_power_of_2(columns)
    row_block = min(rows & -rows, last_power_of_2(max(room // column_block, 1)))
    args = [tensor_arg("in", layout), tensor_arg("out", layout, memory_space_assignment.SCRATCHPAD)]
    spec = options(args, (1, 1, 1), ["z", "y", "x"], True)
    tensors = {"x_ptr": buffer, "o_ptr": buffer}
    blocks = {"FIRST": first, "ROWS": rows, "COLUMNS": columns, "STRIDE": at.columns, "ROW_BLOCK": row_block,
              "COLUMN_BLOCK": column_block}
    kernel, triton_meta, inductor_meta, grid = PythonWrapperCodegen.define_user_defined_triton_kernel(
        wrapper, _prefetch_kernel, [], {**tensors, **blocks, **spec}, None, None, [(1, 1, 1)], None, tuple(spec))
    wrapper.generate_kernel_call(
        kernel, [name, name, *grid], arg_types=[layout.dtype, layout.dtype, *map(type, grid)],
        raw_keys=[*tensors, *[""] * len(grid)], raw_args=[*tensors.values(), *grid], triton_meta=triton_meta,
        inductor_meta=inductor_meta, device=buffer.get_device(), **launched)
