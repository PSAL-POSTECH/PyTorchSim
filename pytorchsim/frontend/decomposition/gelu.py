"""gelu kept whole through AOTAutograd, for its lowering (inductor/gelu.py) to expand; in f64 as upstream."""

import torch
from torch._refs.nn.functional import gelu as upstream_gelu


def gelu(x, approximate="none"):
    """The op stays one node of the graph, but in f64, for which the expansion has no coefficients."""
    return upstream_gelu(x, approximate) if x.dtype == torch.float64 else NotImplemented


DECOMPOSITIONS = {torch.ops.aten.gelu.default: gelu}
