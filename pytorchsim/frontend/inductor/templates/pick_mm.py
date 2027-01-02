"""torchsim.pick_mm by a template: every n-th element of the rows as a product with a matrix of ones and zeros, which
the kernel makes. The matrix unit takes no 32-bit integers, so the bits of the elements go through it a byte at a time, the upper
first, as the v6e has its 32-bit integer convolution."""

import torch
from torch._inductor import ir
from torch._inductor.lowering import user_lowerings
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate, autotune_select_algorithm
from torch._inductor.utils import triton_type
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.decomposition import matmul  # noqa: F401
from pytorchsim.frontend.inductor.templates.common import fits_scratchpad, next_power_of_2, with_spec

SOURCE = r"""
{{def_kernel("A")}}
    M = {{size("A", 0)}}
    N = {{size(None, 1)}}
    K = {{size("A", 1)}}
    rm = tl.program_id(0).to(INDEX_DTYPE) * BLOCK_M + tl.arange(0, BLOCK_M)
    rk, rn = tl.arange(0, BLOCK_K), tl.arange(0, BLOCK_N)
    idx_m = rm[:, None]
    idx_n = rk[None, :]
    {{load_input("A", "a", ("idx_m", "idx_n"), mask=None if WHOLE else "(idx_m < M) & (idx_n < K)", indent_width=4,
                 index_shape=("BLOCK_M", "BLOCK_K"))}}
    bits = a.to(tl.int{{8 * BYTES}}, bitcast=True).to(tl.int32)
    picks = (rk[:, None] == rn[None, :] * STEP + START).to(tl.float32)
    made = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for i in tl.static_range(BYTES):
        part = ((bits >> (8 * (BYTES - 1 - i))) & 255).to(tl.float32)
        made += tl.dot(part, picks, allow_tf32=False).to(tl.int32) << (8 * (BYTES - 1 - i))
    acc = made.to(tl.int{{8 * BYTES}}).to(ACC_TYPE, bitcast=True)
    idx_n = rn[None, :]
    mask = (idx_m < M) & (idx_n < N)
    {{store_output(("idx_m", "idx_n"), "acc", "mask", val_shape=("BLOCK_M", "BLOCK_N"))}}
"""


@SymbolicGridFn
def grid(m, n, meta, *, cdiv):
    return cdiv(m, meta["BLOCK_M"]), 1, 1


template = TritonTemplate(name="pick_mm", grid=grid, source=SOURCE,
                          cache_codegen_enabled_for_template=True, prologue_loads_all_inputs=True)


def _tile(m, n, k):
    """The rows of the largest tile, the whole `m` if that fits, which holds the input, a byte of it, the matrix and two
    sums."""
    rows, n, k = next_power_of_2(m), next_power_of_2(n), next_power_of_2(k)
    while rows > 1 and not fits_scratchpad([(rows, k, 4)] * 3 + [(k, n, 4)] + [(rows, n, 4)] * 3):
        rows //= 2
    return dict(BLOCK_M=rows, BLOCK_N=n, BLOCK_K=k)


def _lower(x, start, step):
    """The product in two dimensions; of more than a chunk of every row, where there are 16 rows or more in the
    sublanes, that of pieces of a chunk, which XLA has for rows."""
    from torch._inductor.lowering import lowerings
    from pytorchsim.frontend.postgrad.assign_layouts import SLOT, SUBLANES

    lanes, view = int(config.CONFIG_MACHINE.vector_lanes), lowerings[torch.ops.aten.view.default]
    *rows, k = (int(size) for size in x.get_size())
    shape, m = [*rows, len(range(start, k, step))], int(x.get_numel()) // k
    if shape[-1] > lanes and V.current_node.meta[SLOT][-2][0] >= 2 * SUBLANES:
        m, k = m * (k // (lanes * step)), lanes * step
    n = len(range(start, k, step))
    a = view(x, [m, k])
    a.realize()
    layout = ir.FixedLayout(x.get_device_or_error(), x.get_dtype(), [m, n], [n, 1])
    tile, choices = _tile(m, n, k), []
    with_spec(template, template.maybe_append_choice)(
        choices, input_nodes=[a.data], layout=layout, num_stages=1, num_warps=1, START=start, STEP=step,
        BYTES=x.get_dtype().itemsize, ACC_TYPE=triton_type(x.get_dtype()),
        WHOLE=(tile["BLOCK_K"], m % tile["BLOCK_M"]) == (k, 0), **tile)
    made, _ = autotune_select_algorithm("pick_mm", choices, [a.data], layout)
    made.data.data.origin_node = V.current_node
    return view(made, shape)


def install():
    user_lowerings[torch.ops.torchsim.pick_mm.default] = _lower
