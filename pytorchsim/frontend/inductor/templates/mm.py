"""The configs mm, bmm, addmm and baddbmm templates are offered on npu: this machine's gemm_tiles, the first only, or
the top k when the mapping strategy autotunes in timing mode, for upstream's selection to time on TOGSim; none when
no tile is a legal block. Registered with Inductor's template heuristics; `fit` settles the tile at codegen."""

import functools
import logging

import torch
from torch._inductor import ir
from torch._inductor.dependencies import MemoryDep, extract_read_writes
from torch._inductor.heuristics.template.registry import register_template_heuristic
from torch._inductor.heuristics.template.triton import BaseConfigHeuristic, GemmConfig, MMTemplateConfigMixin
from torch._inductor.heuristics.template.triton_addmm import AddMMConfigMixin
from torch._inductor.kernel.bmm import bmm_template
from torch._inductor.kernel.mm import mm_template
from torch._inductor.kernel.mm_common import mm_args, use_native_matmul
from torch._inductor.kernel_inputs import MMKernelInputs
from torch._inductor.lowering import user_lowerings
from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate, autotune_select_algorithm
from torch._inductor.utils import ModularIndexing
from torch._inductor.virtualized import V
from torch.utils._sympy.functions import FloorDiv

from pytorchsim import config
from pytorchsim.frontend.inductor import memory_space_assignment
from pytorchsim.frontend.inductor.backend_options import options, tensor_arg
from pytorchsim.frontend.inductor.gemm_tiles import batches_a_tile, fitting_tiles, gemm_tiles, placed_tile
from pytorchsim.frontend.inductor.kernel import NpuTemplateKernel

log = logging.getLogger(__name__)
logger = config.setup_logger()

BATCHED_BMM = r"""
{{def_kernel("A", "B")}}
    M = {{size("A", -2)}}
    N = {{size("B", -1)}}
    K = {{size("A", -1)}}
    BATCH = {{size("A", 0)}}

    grid_n = (N + BLOCK_N - 1) // BLOCK_N
    pid = tl.program_id(0).to(INDEX_DTYPE)
    rm = pid // grid_n * BLOCK_M + tl.arange(0, BLOCK_M).to(INDEX_DTYPE)
    rn = pid % grid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
    rq = tl.program_id(1).to(INDEX_DTYPE) * BLOCK_Q + tl.arange(0, BLOCK_Q).to(INDEX_DTYPE)
    rk = tl.arange(0, BLOCK_K).to(INDEX_DTYPE)

    acc = tl.zeros((BLOCK_Q, BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
    for k_idx in range(0, tl.cdiv(K, BLOCK_K)):
        {% if not EVEN_K %}
        a_mask = rk[None, None, :] < (K - k_idx * BLOCK_K)
        b_mask = rk[None, :, None] < (K - k_idx * BLOCK_K)
        {% endif %}
        idx_q = (rq % BATCH)[:, None, None]
        idx_m = (rm % M)[None, :, None]
        idx_n = rk[None, None, :] + k_idx * BLOCK_K
        {{load_input("A", "a", ("idx_q", "idx_m", "idx_n"), mask=None if EVEN_K else "a_mask",
                     indent_width=8, index_shape=("BLOCK_Q", "BLOCK_M", "BLOCK_K"))}}
        idx_m = rk[None, :, None] + k_idx * BLOCK_K
        idx_n = (rn % N)[None, None, :]
        {{load_input("B", "b", ("idx_q", "idx_m", "idx_n"), mask=None if EVEN_K else "b_mask",
                     indent_width=8, index_shape=("BLOCK_Q", "BLOCK_K", "BLOCK_N"))}}
        acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)

    idx_q, idx_m, idx_n = rq[:, None, None], rm[None, :, None], rn[None, None, :]
    mask = (idx_m < M) & (idx_n < N) & (idx_q < BATCH)
    {{store_output(("idx_q", "idx_m", "idx_n"), "acc", "mask", val_shape=("BLOCK_Q", "BLOCK_M", "BLOCK_N"))}}
"""

WINDOWED_MM = r"""
{{def_kernel("A", "B")}}
    M = {{size("A", 0)}}
    N = {{size("B", 1)}}
    K = {{size("A", 1)}}

    grid_m = (M + {{WINDOW_M}} - 1) // {{WINDOW_M}}
    pid = tl.program_id(0).to(INDEX_DTYPE)
    im, jn = tl.arange(0, BLOCK_M).to(INDEX_DTYPE), tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
    ik = tl.arange(0, BLOCK_K).to(INDEX_DTYPE)
    rm, rn = pid % grid_m * {{WINDOW_M}} + im, pid // grid_m * {{WINDOW_N}} + jn
    m_mask, n_mask = (im < {{WINDOW_M}}) & (rm < M), (jn < {{WINDOW_N}}) & (rn < N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
    for k_idx in range(0, tl.cdiv(K, {{WINDOW_K}})):
        rk = k_idx * {{WINDOW_K}} + ik
        k_mask = (ik < {{WINDOW_K}}) & (rk < K)
        a_mask = m_mask[:, None] & k_mask[None, :]
        b_mask = k_mask[:, None] & n_mask[None, :]

        idx_m = rm[:, None]
        idx_n = rk[None, :]
        {{load_input("A", "a", ("idx_m", "idx_n"), mask="a_mask", indent_width=8, index_shape=("BLOCK_M", "BLOCK_K"))}}

        idx_m = rk[:, None]
        idx_n = rn[None, :]
        {{load_input("B", "b", ("idx_m", "idx_n"), mask="b_mask", indent_width=8, index_shape=("BLOCK_K", "BLOCK_N"))}}

        acc += tl.dot(a, b, allow_tf32=ALLOW_TF32, out_dtype=ACC_TYPE)

    idx_m = rm[:, None]
    idx_n = rn[None, :]
    mask = m_mask[:, None] & n_mask[None, :]
    {{store_output(("idx_m", "idx_n"), "acc", "mask", val_shape=("BLOCK_M", "BLOCK_N"))}}
"""

HELD_MM = r"""
{{def_kernel("A", "B")}}
    M = {{size("A", 0)}}
    N = {{size("B", 1)}}
    K = {{size("A", 1)}}

    im, jn = tl.arange(0, BLOCK_M).to(INDEX_DTYPE), tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
    rk = tl.arange(0, BLOCK_K).to(INDEX_DTYPE)
    rn = tl.program_id(0).to(INDEX_DTYPE) * {{WINDOW_N}} + jn
    n_mask, k_mask = (jn < {{WINDOW_N}}) & (rn < N), rk < K
    b_mask = k_mask[:, None] & n_mask[None, :]
    b_row, b_column = rk[:, None], rn[None, :]
    {{load_input("B", "b", ("b_row", "b_column"), mask="b_mask", indent_width=4, index_shape=("BLOCK_K", "BLOCK_N"))}}
    xindex = im[:, None] + jn[None, :]  # load_input's own name: a loop keeps a name's shape, the store's here

    for m_idx in range(0, tl.cdiv(M, {{WINDOW_M}})):
        rm = m_idx * {{WINDOW_M}} + im
        m_mask = (im < {{WINDOW_M}}) & (rm < M)
        a_mask = m_mask[:, None] & k_mask[None, :]
        a_row, a_column = rm[:, None], rk[None, :]
        {{load_input("A", "a", ("a_row", "a_column"), mask="a_mask", indent_width=8, index_shape=("BLOCK_M", "BLOCK_K"))}}

        acc = tl.dot(a, b, allow_tf32=ALLOW_TF32, out_dtype=ACC_TYPE)

        idx_m = rm[:, None]
        idx_n = rn[None, :]
        mask = m_mask[:, None] & n_mask[None, :]
        {{store_output(("idx_m", "idx_n"), "acc", "mask", indent_width=8, val_shape=("BLOCK_M", "BLOCK_N"))}}
"""


@SymbolicGridFn
def held_mm_grid(m, n, meta, *, cdiv):
    return cdiv(n, meta["WINDOW_N"]), 1, 1


held_mm_template = TritonTemplate(name="held_mm", grid=held_mm_grid, source=HELD_MM, prologue_loads_all_inputs=True)


@SymbolicGridFn
def windowed_mm_grid(m, n, meta, *, cdiv):
    return cdiv(m, meta["WINDOW_M"]) * cdiv(n, meta["WINDOW_N"]), 1, 1


windowed_mm_template = TritonTemplate(name="windowed_mm", grid=windowed_mm_grid, source=WINDOWED_MM,
                                      prologue_loads_all_inputs=True)


@SymbolicGridFn
def batched_bmm_grid(b, m, n, meta, *, cdiv):
    return cdiv(m, meta["BLOCK_M"]) * cdiv(n, meta["BLOCK_N"]), cdiv(b, meta["BLOCK_Q"]), 1


batched_bmm_template = TritonTemplate(name="batched_bmm", grid=batched_bmm_grid, source=BATCHED_BMM,
                                      cache_codegen_enabled_for_template=True, prologue_loads_all_inputs=True)


def offered():
    """How many tiles a template is offered: the top k in timing mode when the strategy autotunes, else one."""
    if config.pytorchsim_timing_mode and config.codegen_mapping_strategy == "autotune":
        return config.codegen_autotune_template_topk
    return 1


class NPUMMTemplateConfigHeuristic(MMTemplateConfigMixin, BaseConfigHeuristic):
    """mm and bmm: the offered tiles of this machine, and the spec their choices are timed with."""

    bias = False
    a_on_chip = False

    def _get_template_configs_impl(self, kernel_inputs, op_name, **kwargs):
        """Upstream's, for the tiles of a GEMM whose A is where memory_space_assignment will have it: one another
        kernel makes, of no more bytes than the scratchpad gives a graph, is on chip; an input of the graph is read
        from DRAM."""
        a = kernel_inputs.nodes()[kernel_inputs._mat1_idx]
        held = memory_space_assignment._machine(config.CONFIG_MACHINE).budget
        size = V.graph.sizevars.optimization_hint(a.get_layout().storage_size()) * a.get_dtype().itemsize
        self.a_on_chip = a.get_name() not in V.graph.graph_inputs and size <= held
        yield from super()._get_template_configs_impl(kernel_inputs, op_name, **kwargs)

    def _tiles(self, m, n, k, dtype_size):
        """The tiles offered for an m x n x k GEMM, cheapest first."""
        return gemm_tiles(m, n, k, dtype_size, bias=self.bias, a_on_chip=self.a_on_chip)[:offered()]

    def _batches(self, kernel_inputs, tile):
        """How many matrices of the batch a program multiplies in `tile`: one, but in batched_bmm_template."""
        return 1

    def _get_config_generator(self):
        def configs(m, n, k, **kwargs):
            mnk = [int(V.graph.sizevars.optimization_hint(s)) for s in (m, n, k)]
            tiles = self._tiles(*mnk, kwargs.get("dtype_size", 4))
            if not tiles:
                log.warning("no mapped tile for %sx%sx%s is a legal Triton block", *mnk)
            yield from self._finalize_mm_configs(tiles)

        return configs

    def get_extra_kwargs(self, kernel_inputs, op_name):
        """Upstream's, and with several tiles the options a choice is compiled and timed with before its final
        kernel exists: the inputs' and output's spans, and the largest grid of the tiles (the final kernel's own
        options replace them)."""
        kwargs = super().get_extra_kwargs(kernel_inputs, op_name)
        hint = V.graph.sizevars.optimization_hint
        m, n, k = [int(hint(s)) for s in kernel_inputs.mnk_symbolic()]
        tiles = self._tiles(m, n, k, kernel_inputs.dtype().itemsize)
        if len(tiles) < 2:
            return kwargs
        out = kernel_inputs.output_layout()
        args = [tensor_arg("in", node.get_layout()) for node in kernel_inputs.nodes()] + [tensor_arg("out", out)]
        batch = max(ceildiv(int(hint(out.size[0])), self._batches(kernel_inputs, t)) for t in tiles) if len(
            out.size) == 3 else 1
        grid = [max(ceildiv(m, t.block_m) * ceildiv(n, t.block_n) for t in tiles), batch, 1]
        return {**kwargs, "triton_meta": {"backend_options": options(args, grid, ["z", "y", "x"], True)}}


class NPUAddmmTemplateConfigHeuristic(AddMMConfigMixin, NPUMMTemplateConfigHeuristic):
    """addmm and baddbmm: the same tiles with the bias tile counted."""

    bias = True


class NPUBatchedBMMTemplateConfigHeuristic(NPUMMTemplateConfigHeuristic):
    """bmm of several matrices a program: the same tiles and BLOCK_Q, as many of the batch as fit with each."""

    def _batches(self, kernel_inputs, tile):
        hint = V.graph.sizevars.optimization_hint
        batch, *gemm = (int(hint(n)) for n in (kernel_inputs.output_layout().size[0], *kernel_inputs.mnk_symbolic()))
        return batches_a_tile(batch, (tile.block_m, tile.block_n, tile.block_k), gemm, kernel_inputs.dtype().itemsize,
                              bias=self.bias)

    def _get_template_configs_impl(self, kernel_inputs, op_name, **kwargs):
        for choice in super()._get_template_configs_impl(kernel_inputs, op_name, **kwargs):
            tile = GemmConfig(choice["BLOCK_M"], choice["BLOCK_N"], choice["BLOCK_K"], 1, 4)
            if (batches := self._batches(kernel_inputs, tile)) > 1:
                yield {**choice, "BLOCK_Q": batches}


class NPUBatchedBaddbmmTemplateConfigHeuristic(AddMMConfigMixin, NPUBatchedBMMTemplateConfigHeuristic):
    """baddbmm of several matrices a program."""

    bias = True


def _freeze_buffers_read(x):
    """Fix, in their dimensions' own order, the layouts still open of the buffers that `x`, a view of a whole computed
    matrix, is computed from, where the view has strides in them in that order and none in the one Inductor would
    choose."""
    view = x.data if isinstance(x, ir.TensorBox) else x
    made = view.unwrap_view().data if isinstance(view, ir.ReinterpretView) else None
    if not isinstance(made, ir.ComputedBuffer) or not isinstance(made.data, ir.Pointwise) or \
            made.get_numel() != view.get_numel():
        return
    size, load = view.get_size(), made.data.make_loader()
    reindex = ir.View.dynamic_reshape_indexer(made.get_size(), size)

    def has_strides(buffer, layout):
        """Whether the view's index into `buffer` laid out as `layout` is a sum of strides."""
        flexible, allowed = buffer.layout, ir.FlexibleLayout.allow_indexing
        buffer.layout, ir.FlexibleLayout.allow_indexing = layout, True
        try:
            reads = extract_read_writes(lambda at: load(reindex(at)), size).reads
        finally:
            buffer.layout, ir.FlexibleLayout.allow_indexing = flexible, allowed
        return not any(dep.simplify_with_ranges().index.has(FloorDiv, ModularIndexing) for dep in reads
                       if dep.name == buffer.get_name() and isinstance(dep, MemoryDep))

    for buffer in map(V.graph.get_buffer, made.get_read_names()):
        order = buffer.get_fill_order() if isinstance(buffer.get_layout(), ir.FlexibleLayout) else None
        if order and not has_strides(buffer, buffer.layout.as_fill_order(order)) and has_strides(
                buffer, buffer.layout.get_fixed_layout_without_freezing()):
            buffer.freeze_layout()


def _batched_bmm(name, mat1, mat2, *bias, scalars=None, out_dtype=None, layout=None):
    """bmm or baddbmm by batched_bmm_template on npu, None, for Inductor's own, where a program holds one matrix."""
    if ir.get_device_type(mat1) != "npu" or use_native_matmul(mat1, mat2):
        return None
    _, _, _, layout, mat1, mat2, *bias = mm_args(mat1, mat2, *bias, layout=layout, out_dtype=out_dtype)
    for x in (mat1, mat2):
        _freeze_buffers_read(x)
    kernel_inputs = MMKernelInputs([*bias, mat1, mat2], scalars=scalars, out_dtype=out_dtype)
    choices = V.choices.get_template_configs(kernel_inputs, [batched_bmm_template], name)
    return autotune_select_algorithm(name, choices, kernel_inputs.nodes(), layout)[0] if choices else None


def _lower_bmm(mat1, mat2, out_dtype=None, *, layout=None):
    return _batched_bmm("bmm", mat1, mat2, out_dtype=out_dtype, layout=layout)


def _lower_baddbmm(inp, mat1, mat2, *, beta=1, alpha=1, layout=None):
    return _batched_bmm("baddbmm", mat1, mat2, inp, scalars=dict(alpha=alpha, beta=beta), layout=layout)


def _lower_mm_dtype(mat1, mat2, out_dtype=None, *, layout=None):
    """mm with its sums in `out_dtype` by mm_template on npu, which Inductor's own lowering refuses; else None."""
    if ir.get_device_type(mat1) != "npu":
        return None
    _, _, _, layout, mat1, mat2 = mm_args(mat1, mat2, layout=layout, out_dtype=out_dtype)
    kernel_inputs = MMKernelInputs([mat1, mat2], out_dtype=out_dtype)
    choices = V.choices.get_template_configs(kernel_inputs, [mm_template], "mm")
    return autotune_select_algorithm("mm", choices, kernel_inputs.nodes(), layout)[0]


def reduces_rows(nodes):
    """Whether scheduler nodes `nodes`, a template's kernel, reduce the rows of its output."""
    return any(not n.is_template() and n.is_reduction() for n in nodes)


def holds_rows(nodes):
    """Whether the kernel of scheduler nodes `nodes`, in order, is an mm's or a bmm's that `fit` finds a tile of whole
    rows of the output for, beside a tile of each tensor the others read or write."""
    at = next(i for i, n in enumerate(nodes) if n.is_template())
    node = nodes[at].node
    if not isinstance(node, ir.TritonTemplateBuffer) or node.make_kernel_render is None:
        return False
    _, render = node.make_kernel_render(node)
    if render.args[0] not in (mm_template.template, bmm_template.template):
        return False
    *bias, a, b = node.inputs
    sides = {**{x.get_name(): "mn" for x in (*bias, node)}, a.get_name(): "mk", b.get_name(): "kn"}
    for n in reversed(nodes[:at]):
        of = next(sides.pop(name) for name in n.get_buffer_names() if name in sides)
        sides = {**{dep.name: of for dep in n.read_writes.reads}, **sides}
    for n in nodes[at + 1:]:
        sides = {**{dep.name: "mn" for dep in (*n.read_writes.reads, *n.read_writes.writes)}, **sides}
    held = [(V.graph.get_dtype(name).itemsize, *of, False) for name, of in sides.items()]
    m, n, k = (int(V.graph.sizevars.optimization_hint(s)) for s in (*node.get_size()[-2:], a.get_size()[-1]))
    return any(tile[1] >= n for tile in fitting_tiles(m, n, k, a.get_dtype().itemsize, bool(bias), held))


def fit(kernel, render, node):
    """`render` of the template kernel of scheduler node `node`, now that it is fused and placed."""
    template, meta = render.args
    if template not in (mm_template.template, bmm_template.template, batched_bmm_template.template):
        return render
    hint = lambda size: int(V.graph.sizevars.optimization_hint(size))
    *bias, a, b = kernel.input_nodes
    m, k, n = (hint(s) for s in (*a.get_size()[-2:], b.get_size()[-1]))
    gemm, size = (m, n, k), a.get_dtype().itemsize
    tile, held = (meta["BLOCK_M"], meta["BLOCK_N"], meta["BLOCK_K"]), memory_space_assignment.template_tiles(node)
    whole = reduces_rows(node.get_nodes())
    if held is None and not whole:
        return render
    if template == batched_bmm_template.template:
        blocks = {"BLOCK_Q": min(meta["BLOCK_Q"], batches_a_tile(hint(a.get_size()[0]), tile, gemm, size, held=held))}
    else:
        if offered() > 1 and (tile[1] >= n or not whole) and tile in fitting_tiles(*gemm, size, bool(bias), held):
            return render
        *added, left, right, out = memory_space_assignment.template_sides(node)
        out = out._replace(reads=[read for side in added for read in side.reads] + out.reads)
        best = placed_tile(gemm, size, bool(bias), held, left, right, out, template == mm_template.template, whole)
        if best is None and whole:
            raise RuntimeError(f"{node.get_name()} reduces rows of {n}, and no tile of whole rows fits beside {held}")
        if best is None:
            return render
        blocks = dict(zip(("BLOCK_M", "BLOCK_N", "BLOCK_K"), map(next_power_of_2, best)), EVEN_K=k % best[2] == 0)
        if template == mm_template.template:
            holds = best[0] < m and best[2] >= k
            template, kernel.grid_fn = (held_mm_template.template, held_mm_grid) if holds else (
                windowed_mm_template.template, windowed_mm_grid)
            blocks.update(zip(("WINDOW_M", "WINDOW_N", "WINDOW_K"), best))
    if all(meta.get(name) == value for name, value in blocks.items()):
        return render
    logger.info("[mm tile] %s: %s, not %s, beside %s", node.get_name(), blocks, tile, held)
    kernel.meta = {**meta, **blocks}
    for name, value in meta.items():
        kernel.defines = kernel.defines.replace(f"{name} : tl.constexpr = {value}\n",
                                                f"{name} : tl.constexpr = {kernel.meta[name]}\n")
    return functools.partial(kernel.render, template, kernel.meta)


def install():
    """Register both for npu, under mm and bmm's templates and their addmm forms, whose kernels are NpuTemplateKernels,
    and the batched bmm's, whose lowerings Inductor asks before its own."""
    mm_template.kernel_type = bmm_template.kernel_type = NpuTemplateKernel
    register_template_heuristic(batched_bmm_template.uid, "npu")(NPUBatchedBMMTemplateConfigHeuristic)
    register_template_heuristic(batched_bmm_template.uid, "npu", op_name="baddbmm")(
        NPUBatchedBaddbmmTemplateConfigHeuristic)
    user_lowerings[torch.ops.aten.mm.dtype] = _lower_mm_dtype
    user_lowerings[torch.ops.aten.bmm.default] = _lower_bmm
    user_lowerings[torch.ops.aten.baddbmm.default] = _lower_baddbmm
    register_template_heuristic(mm_template.uid, "npu")(NPUMMTemplateConfigHeuristic)
    register_template_heuristic(bmm_template.uid, "npu")(NPUMMTemplateConfigHeuristic)
    register_template_heuristic(mm_template.uid, "npu", op_name="addmm")(NPUAddmmTemplateConfigHeuristic)
    register_template_heuristic(bmm_template.uid, "npu", op_name="baddbmm")(NPUAddmmTemplateConfigHeuristic)
