"""The post-grad pass divide_once: a quotient divided again is one divide by the product of the divisors, and a divide by a
quotient one of the product with its divisor, as XLA's algebraic simplifier makes them: of any floating type, with or
without xla_allow_excess_precision, whoever else reads the quotient, and not through a conversion."""

import torch
from torch.fx import map_arg
from torch._dynamo.utils import counters
from torch._inductor.fx_utils import get_fake

aten = torch.ops.aten


def divide_once(graph):
    """Rewrite each such divide of npu tensors; how many. The first divides go before those that read them."""
    changed = 0
    for n in graph.find_nodes(op="call_function", target=aten.div.Tensor):
        if not get_fake(n, None).is_npu or not _is_quotient(n):
            continue
        (top, *under), (bottom, *over) = (x.args if _is_quotient(x) else (x,) for x in n.args)
        if not under and not over:
            continue
        with graph.inserting_before(n):
            for x in over:
                top = _multiply(graph, n, top, x)
            for x in under:
                bottom = _multiply(graph, n, x, bottom)
        n.args = (top, bottom)
        changed += 1
    counters["inductor"]["npu_divide_once"] += changed
    return changed


def _is_quotient(n):
    """Whether `n` is a divide of two floating-point tensors of its own type."""
    if n.target is not aten.div.Tensor:
        return False
    values = [get_fake(x, None) for x in (n, *n.args)]
    return all(isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype == values[0].dtype for x in values)


def _multiply(graph, n, a, b):
    """The product of `a` and `b`, in place of a part of `n`."""
    new = graph.call_function(aten.mul.Tensor, (a, b))
    new.meta.update({k: v for k, v in n.meta.items() if k != "val"}, val=new.target(*map_arg(new.args, lambda x: x.meta["val"])))
    return new
