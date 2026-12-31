"""The configs mm, bmm, addmm and baddbmm templates are offered on npu: this machine's gemm_tiles, the first only, or
the top k when the mapping strategy autotunes in timing mode, for upstream's selection to time on TOGSim; none when
no tile is a legal block. Registered with Inductor's template heuristics."""

import logging

from torch._inductor.heuristics.template.registry import register_template_heuristic
from torch._inductor.heuristics.template.triton import BaseConfigHeuristic, MMTemplateConfigMixin
from torch._inductor.heuristics.template.triton_addmm import AddMMConfigMixin
from torch._inductor.kernel.bmm import bmm_template
from torch._inductor.kernel.mm import mm_template
from torch._inductor.runtime.runtime_utils import ceildiv
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.inductor import memory_space_assignment
from pytorchsim.frontend.inductor.backend_options import options, tensor_arg
from pytorchsim.frontend.inductor.gemm_tiles import gemm_tiles

log = logging.getLogger(__name__)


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


def install():
    """Register both for npu, under mm and bmm's templates and their addmm forms."""
    register_template_heuristic(mm_template.uid, "npu")(NPUMMTemplateConfigHeuristic)
    register_template_heuristic(bmm_template.uid, "npu")(NPUMMTemplateConfigHeuristic)
    register_template_heuristic(mm_template.uid, "npu", op_name="addmm")(NPUAddmmTemplateConfigHeuristic)
    register_template_heuristic(bmm_template.uid, "npu", op_name="baddbmm")(NPUAddmmTemplateConfigHeuristic)
