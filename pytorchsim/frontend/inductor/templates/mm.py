"""The configs mm, bmm, addmm and baddbmm templates are offered on npu: this machine's gemm_tiles, the first only, or
the top k when the mapping strategy autotunes in timing mode, for upstream's selection to time on TOGSim; none when
no tile is a legal block. Registered with Inductor's template heuristics."""

import itertools
import logging
import math

import sympy
from torch._inductor import ir
from torch._inductor.heuristics.template.registry import register_template_heuristic
from torch._inductor.heuristics.template.triton import BaseConfigHeuristic, MMTemplateConfigMixin
from torch._inductor.heuristics.template.triton_addmm import AddMMConfigMixin
from torch._inductor.kernel.bmm import bmm_template
from torch._inductor.kernel.mm import mm_template
from torch._inductor.kernel_inputs import MMKernelInputs
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._inductor.utils import sympy_dot
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.decomposition.matmul import folded
from pytorchsim.frontend.inductor import memory_space_assignment
from pytorchsim.frontend.inductor.gemm_tiles import gemm_tiles
from pytorchsim.frontend.inductor.matmul_window import Load, Matmul, Side
from pytorchsim.frontend.postgrad.assign_layouts import ORDERS, VIEWS
from pytorchsim.frontend.postgrad.compute_dot_operands import DOT_OPERANDS
from torch._inductor.runtime.runtime_utils import ceildiv
from pytorchsim.frontend.inductor.backend_options import options, tensor_arg

log = logging.getLogger(__name__)


def offered():
    """How many tiles a template is offered: the top k in timing mode when the strategy autotunes, else one."""
    if config.pytorchsim_timing_mode and config.codegen_mapping_strategy == "autotune":
        return config.codegen_autotune_template_topk
    return 1


class NPUMMTemplateConfigHeuristic(MMTemplateConfigMixin, BaseConfigHeuristic):
    """mm and bmm: the offered tiles of this machine, and the spec their choices are timed with."""

    bias = False
    def _get_template_configs_impl(self, kernel_inputs, op_name, **kwargs):
        """Upstream's, for the tiles of a GEMM whose A is where memory_space_assignment will have it: one another kernel
        makes, of no more bytes than the scratchpad gives a graph, is on chip; an input of the graph is read from DRAM."""
        a = kernel_inputs.nodes()[kernel_inputs._mat1_idx]
        held = memory_space_assignment._machine(config.CONFIG_MACHINE).budget
        size = V.graph.sizevars.optimization_hint(a.get_layout().storage_size()) * a.get_dtype().itemsize
        self.a_on_chip = a.get_name() not in V.graph.graph_inputs and size <= held
        yield from super()._get_template_configs_impl(kernel_inputs, op_name, **kwargs)

    def _tiles(self, m, n, k, dtype_size):
        """The tile offered for an m x n x k GEMM, the cheapest, or none."""
        return gemm_tiles(m, n, k, dtype_size, self.bias, self._matmul(m, n, k, dtype_size))[:1]

    def _matmul(self, m, n, k, dtype_size):
        """The Matmul of `batch` such GEMMs before what is fused is known."""
        pack = max(4 // int(dtype_size), 1)
        return Matmul(m, n, k, a=Side((Load(pack, self.a_on_chip),)), b=Side((Load(pack, False),)),
                      outputs=((pack, False),), batch=self.batch)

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
        batch = int(hint(out.size[0])) if len(out.size) == 3 else 1
        grid = [max(ceildiv(m, t.block_m) * ceildiv(n, t.block_n) for t in tiles), batch, 1]
        return {**kwargs, "triton_meta": {"backend_options": options(args, grid, ["z", "y", "x"], True)}}


class NPUAddmmTemplateConfigHeuristic(AddMMConfigMixin, NPUMMTemplateConfigHeuristic):
    """addmm and baddbmm: the same tiles with the bias tile counted."""

    bias = True


class RowsMMKernelInputs(MMKernelInputs):
    """A rows_mm's, M all the rows of a matrix."""

    def mnk_symbolic(self):
        _, m, n, k = gemm_of(*(x.get_size() for x in self.nodes()))
        return m, n, k


def gemm_of(a, b):
    """(matrices, M, N, K) of the product of tensors of sizes `a`, whose rows may have several dimensions, and `b`."""
    return math.prod(b[:-2]), math.prod(a[len(b) - 2:-1]), b[-1], a[-1]


def _in_parts(window, rows, some=None):
    """The constants of ROWS_MM for a `window` (M, N, K, matrices or None) of a product with (parts, rows of each)
    `rows`: `some` (parts, rows of each); or whole parts, or rows of one part where the window has fewer."""
    (m, n, k, matrices), (parts, part) = window, rows
    taken, each = some or (min(max(m // part, 1), parts), min(m, part))
    steps = dict(WINDOW_M=taken, WINDOW_R=each, WINDOW_N=n, WINDOW_K=k)
    blocks = {name.replace("WINDOW", "BLOCK"): next_power_of_2(step) for name, step in steps.items()}
    blocks["BLOCK_M"] *= blocks["BLOCK_R"]
    if matrices:
        steps, blocks = {**steps, "WINDOW_Q": matrices}, {**blocks, "BLOCK_Q": next_power_of_2(matrices)}
    return {**steps, **blocks, "M": parts * part, "PART_M": part}


def reduced_parts(nodes):
    """The elements of a row each reduction of scheduler nodes `nodes` folds into one."""
    return {int(node.group[1][1]) for node in nodes if node.is_reduction()}


def folded_axis(nodes, node):
    """The axis of the output of the template among scheduler nodes `nodes` that the reduction `node` folds: -1 each
    row or each of its equal parts, -2 the whole columns of each matrix, -3 each whole matrix, 0 the batch; else None."""
    template = next(n.node for n in nodes if n.is_template())
    size = template.get_layout().size
    if len(template.inputs) < 2:
        return None
    body = node._body.merge_loops()
    if len([n for n in size if n != 1]) < 2 or not all(
            isinstance(n, (int, sympy.Integer)) for n in (*size, *itertools.chain(*body.sizes))):
        return None
    (kept, folded), (kept_vars, folded_vars) = body.sizes, body.vars
    count, made = math.prod(folded), output_names(nodes)
    strides = {name: V.graph.get_buffer(name).get_layout().stride for name in made}
    reads = [(index, strides[name][-2] if len(strides[name]) > 1 else size[-1])
             for name in made for index in body.get_all_read_expr(name)]
    if not reads or math.prod(kept) * count != math.prod(size):
        return None
    dense = lambda ranges, variables: sympy_dot(ir.FlexibleLayout.contiguous_strides(ranges), variables)

    def walks(rows, columns):
        """Whether every read steps through the (lengths, variables) `rows`, outermost first, by the buffer's row, which
        Inductor may pad, and through `columns` one element after another."""
        row, column = dense(*rows), dense(*columns)
        return all(sympy.expand(index - row * stride - column) == 0 for index, stride in reads)

    if count == size[-1] and walks((kept, kept_vars), (folded, folded_vars)):
        return -1
    if (count == size[-1] or count == next_power_of_2(int(count)) and size[-1] % count == 0) and walks(
            ((), ()), ([*kept, *folded], [*kept_vars, *folded_vars])):
        return -1
    b = nodes[next(i for i, n in enumerate(nodes) if n.is_template())].node.inputs[-1]
    if len(size) == len(b.get_size()) == 3 and count == size[0] and all(sympy.expand(
            index - dense([*folded, *kept], [*folded_vars, *kept_vars])) == 0 for index, _ in reads):
        return 0
    if count == size[-2] and len(folded) == 1 and kept[-1] == size[-1] and walks(
            ([*kept[:-1], *folded], [*kept_vars[:-1], *folded_vars]), (kept[-1:], kept_vars[-1:])):
        return -2
    if count == size[-1] * size[-2] and all(stride == size[-1] and sympy.expand(
            index - dense([*kept, *folded], [*kept_vars, *folded_vars])) == 0 for index, stride in reads):
        return -3
    return None


def output_names(nodes):
    """The buffers in which the kernel of scheduler nodes `nodes` has its template's output or what a loop makes of it."""
    at = next(i for i, n in enumerate(nodes) if n.is_template())
    return {name for n in nodes[at:] if n.is_template() or not n.is_reduction() for name in n.get_buffer_names()}


def _folds(nodes, axis):
    """Whether a reduction of scheduler nodes `nodes`, a template's kernel, folds `axis` of its output (folded_axis)."""
    return any(not n.is_template() and n.is_reduction() and folded_axis(nodes[:i], n) == axis
               for i, n in enumerate(nodes))


def reduces_columns(nodes):
    """Whether a reduction of scheduler nodes `nodes`, a template's kernel, folds whole columns of its output."""
    return _folds(nodes, -2)


def reduces_matrices(nodes):
    """Whether a reduction of scheduler nodes `nodes`, a template's kernel, folds each whole matrix of its output."""
    return _folds(nodes, -3)


def install():
    """Register both for npu, under mm and bmm's templates and their addmm forms."""
    register_template_heuristic(mm_template.uid, "npu")(NPUMMTemplateConfigHeuristic)
    register_template_heuristic(bmm_template.uid, "npu")(NPUMMTemplateConfigHeuristic)
    register_template_heuristic(mm_template.uid, "npu", op_name="addmm")(NPUAddmmTemplateConfigHeuristic)
    register_template_heuristic(bmm_template.uid, "npu", op_name="baddbmm")(NPUAddmmTemplateConfigHeuristic)
