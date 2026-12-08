"""npu's should_reinplace_scatter, which replaces Inductor's in reinplace.inplaceable_ops: it has no hook."""

import dataclasses

import torch
from torch import fx
from torch._inductor.fx_utils import get_fake


def install():
    """A view scatter onto another scatter's result is written in place on npu. Inductor's reinplace has no
    hook, so its rule (fx_passes/reinplace.py:241) is read and replaced; upstream's own veto is kept."""
    from torch._inductor.fx_passes import reinplace
    from torch._inductor.fx_utils import get_node_storage

    scatter = reinplace._generalized_scatter
    op = reinplace.inplaceable_ops[scatter]
    if getattr(op.extra_check, "npu_chain", False):
        return
    upstream = op.extra_check

    def should_reinplace_scatter(node):
        """Upstream's answer, plus a chain of npu scatters, which it leaves functional one copy at a time."""
        inp, src = node.args[0], node.args[1]
        if isinstance(inp, fx.Node) and isinstance(src, fx.Node):
            storage = get_node_storage(inp)
            if storage is not None and storage == get_node_storage(src):
                return False
        base = reinplace._get_view_base(inp)
        chained = base.target in (scatter, reinplace._inplace_generalized_scatter)
        value = get_fake(node, None)
        on_npu = isinstance(value, torch.Tensor) and value.is_npu
        return (on_npu and chained) or upstream(node)

    should_reinplace_scatter.npu_chain = True
    reinplace.inplaceable_ops[scatter] = dataclasses.replace(op, extra_check=should_reinplace_scatter)
