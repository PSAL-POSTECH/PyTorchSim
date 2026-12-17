"""The config conv templates are offered on npu: the first legal tile of this machine's one tap's GEMM, the first
of the lane table for a grouped conv or a conv no tile is legal for."""

import logging

import torch
from torch._inductor.heuristics.template.triton import BaseConfigHeuristic, ConvConfig
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.inductor.gemm_tiles import gemm_tiles

log = logging.getLogger(__name__)

CONV_MAX_BLOCK_M = 2048
CONV_MIN_BLOCK_N = 16


def conv_node():
    """The aten.convolution being lowered, None outside one."""
    node = V.graph.current_node
    if node is None or getattr(node.target, "overloadpacket", node.target) is not torch.ops.aten.convolution:
        return None
    return node


def conv_groups():
    """The groups of the aten.convolution being lowered (1 outside one): the conv lowering hands the configs
    its channels, not its groups."""
    node = conv_node()
    if node is None:
        return 1
    groups = node.kwargs.get("groups", node.args[8] if len(node.args) > 8 else 1)
    return groups if isinstance(groups, int) else 1


def conv_output_pixels(m):
    """The template's M axis, batch x the output's spatial sizes of the aten.convolution being lowered: the conv
    lowering hands the configs the input's pixels, m, kept outside one."""
    node = conv_node()
    if node is None:
        return m
    shape = [s.node.expr if isinstance(s, torch.SymInt) else s for s in node.meta["val"].shape]
    return sympy_product([shape[0], *shape[2:]])


class NPUConvConfigHeuristic(BaseConfigHeuristic):
    """npu's conv config: a tile for pixels x out channels x in channels, the lane table's for a grouped conv, as
    given (upstream's scaling of blocks to the sizes is off)."""

    def __init__(self):
        super().__init__()
        self.should_scale_configs = False
        self.lanes = int(config.CONFIG_MACHINE.vector_lanes)

    def get_conv_configs(self):
        def configs(m, n, k, **kwargs):
            groups = conv_groups()
            m = conv_output_pixels(m)
            mnk = [int(V.graph.sizevars.optimization_hint(s)) for s in (m, n, k)]
            tiles = [] if groups > 1 else [t for t in gemm_tiles(*mnk, kwargs.get("dtype_size", 4))
                                           if t.block_m <= CONV_MAX_BLOCK_M][:1]
            if groups == 1 and not tiles:
                log.warning("no mapped conv tile for %sx%sx%s; the lane table", *mnk)
            per_group = max(1, n // groups)
            lane_n = min(self.lanes, max(CONV_MIN_BLOCK_N, next_power_of_2(per_group)))
            tiles = [ConvConfig(t.block_m, t.block_n, t.block_k, 1, 4) for t in tiles] \
                or [ConvConfig(64, lane_n, 16, 1, 4)]
            return self.preprocess_mm_configs(m, per_group, k, configs=tiles,
                                              op_name="conv", **kwargs)

        return configs
