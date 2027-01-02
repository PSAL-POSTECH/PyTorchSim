"""The post-grad pass attention_in_parts: an npu tensor written whole by slices is their concatenation, and an SDPA
whose query and key are concatenations of the same two widths takes the parts (sdpa_in_parts), as XLA computes a
concatenation in the kernel that reads it."""

import math

import torch
from torch._dynamo.utils import counters
from torch._inductor.fx_passes.slice_scatter_chunking import _get_full_tensor_slice_scatter_chain
from torch._inductor.fx_utils import get_fake
from torch.utils._ordered_set import OrderedSet

aten = torch.ops.aten
SDPA = aten._scaled_dot_product_fused_attention_overrideable.default


def attention_in_parts(graph):
    """Rewrite both; how many SDPAs and tensors changed."""
    changed, examined = 0, OrderedSet()
    for n in reversed(graph.find_nodes(op="call_function", target=aten.slice_scatter.default)):
        chain = _get_full_tensor_slice_scatter_chain(n, examined) if get_fake(n, None).is_npu else None
        if chain is not None:
            _replace(graph, n, n, aten.cat.default, (chain.sources, chain.dim))
            changed += 1
    for n in graph.find_nodes(op="call_function", target=SDPA):
        query, key, value, bias, dropout, causal = (*n.args, *(None, 0.0, False)[len(n.args) - 3:])[:6]
        parts = [_get_parts(x) for x in (query, key)]
        if None in parts or parts[0][1] != parts[1][1] or not get_fake(value, None).is_npu \
                or any(user.args[1] != 0 for user in n.users):
            continue
        scale = n.kwargs.get("scale")
        scale = 1 / math.sqrt(sum(parts[0][1])) if scale is None else scale
        for out in list(n.users):
            _replace(graph, out, n, torch.ops.torchsim.sdpa_in_parts.default,
                     (_split_halves(parts[0][0]), parts[1][0], value, bias, dropout, causal, scale))
        counters["inductor"]["npu_attention_in_parts"] += 1
        changed += 1
    return changed


def _get_parts(n):
    """(the two tensors `n` concatenates along its last dimension, their widths), else None."""
    if n.target is not aten.cat.default or len(n.args[0]) != 2 or (n.args[1:] or (0,))[0] not in (-1, 3):
        return None
    return list(n.args[0]), [get_fake(x, None).shape[-1] for x in n.args[0]]


def _split_halves(parts):
    """`parts` of a query with its second as the two halves that one concatenates, as a rotary embedding makes it."""
    halves = _get_parts(parts[1])
    return [parts[0], *halves[0]] if halves is not None and len(set(halves[1])) == 1 else parts


def _replace(graph, n, at, target, args):
    """Read `target`(*args), put before `at`, in place of `n`."""
    with graph.inserting_before(at):
        new = graph.call_function(target, args)
    new.meta.update(n.meta)
    n.replace_all_uses_with(new)
