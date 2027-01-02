"""npu's should_reinplace_scatter, which replaces Inductor's in reinplace.inplaceable_ops: it has no hook."""

import dataclasses

import torch
from torch import fx
from torch._inductor.fx_utils import get_fake


def install():
    """A view scatter onto a computed tensor is written in place on npu. Inductor's reinplace has no
    hook, so its rule (fx_passes/reinplace.py:241) is read and replaced; upstream's own veto is kept."""
    from torch._inductor.fx_passes import reinplace
    from torch._inductor.fx_utils import get_node_storage

    scatter = reinplace._generalized_scatter
    op = reinplace.inplaceable_ops[scatter]
    if getattr(op.extra_check, "npu_chain", False):
        return
    upstream = op.extra_check

    def should_reinplace_scatter(node):
        """Upstream's answer, plus an npu scatter into what the graph computes, a constant aside, as XLA's."""
        inp, src = node.args[0], node.args[1]
        if isinstance(inp, fx.Node) and isinstance(src, fx.Node):
            storage = get_node_storage(inp)
            if storage is not None and storage == get_node_storage(src):
                return False
        base = reinplace._get_view_base(inp)
        computed = base.op == "call_function" and base.target is not torch.ops.aten.full.default
        value = get_fake(node, None)
        on_npu = isinstance(value, torch.Tensor) and value.is_npu
        return (on_npu and computed) or upstream(node)

    should_reinplace_scatter.npu_chain = True
    reinplace.inplaceable_ops[scatter] = dataclasses.replace(op, extra_check=should_reinplace_scatter)
