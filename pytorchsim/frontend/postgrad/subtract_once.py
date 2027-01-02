"""The post-grad pass subtract_once: a softmax takes no value off its input that the input less its own maximum loses
again, as TorchTPU's pass fold-concat-softmax leaves out."""

import torch
from torch._dynamo.utils import counters
from torch._inductor.fx_utils import get_fake

from pytorchsim.frontend.decomposition.softmax import ROW_MAX, folded

aten = torch.ops.aten


def subtract_once(graph):
    """Rewrite each (x - s) - max(x - s), s of one element along what the maximum folds, as x - max(x); how many."""
    changed = 0
    for n in graph.find_nodes(op="call_function", target=aten.sub.Tensor):
        less, top = n.args[:2]
        if not get_fake(n, None).is_npu or not all(isinstance(x, torch.fx.Node) for x in (less, top)) or n.kwargs:
            continue
        if top.target not in (aten.amax.default, ROW_MAX) or top.args[0] is not less or not _is_shift(less, top):
            continue
        x = less.args[0]
        with graph.inserting_before(n):
            new = graph.call_function(top.target, (x, *top.args[1:]), top.kwargs)
        new.meta.update(top.meta)
        n.args = (x, new)
        changed += 1
    counters["inductor"]["npu_subtract_once"] += changed
    return changed


def _is_shift(less, top):
    """Whether `less` takes a value off a tensor of its own shape and type that has one element along what `top` folds."""
    if less.target is not aten.sub.Tensor or less.kwargs or not isinstance(less.args[1], torch.fx.Node):
        return False
    val, x, shift = (get_fake(a, None) for a in (less, *less.args))
    if not isinstance(x, torch.Tensor) or x.shape != val.shape or x.dtype != val.dtype:
        return False
    over = [folded(top)] if top.target is ROW_MAX else (top.args[1] if len(top.args) > 1 else []) or range(-val.dim(), 0)
    sizes = [1] * (val.dim() - shift.dim()) + list(shift.shape)
    return all(sizes[d] == 1 for d in over)
