"""A strided convolution of one pixel as the same convolution, stride 1, of the pixels it reads, x[:, :, ::sh, ::sw], a
buffer of their own: the convolution is then a matmul to Inductor, and needs none of the image's other pixels."""

import torch
from torch._inductor.fx_utils import get_fake

aten = torch.ops.aten


def strided_pointwise_conv(graph):
    """Rewrite each npu conv2d of 1x1 weights, a stride and no padding; how many."""
    changed = 0
    for node in graph.find_nodes(op="call_function", target=aten.convolution.default):
        x, weight, _, stride, padding, _, transposed, _, groups = node.args
        kernel = tuple(get_fake(weight, None).shape[2:])
        if kernel != (1, 1) or all(s == 1 for s in stride) or any(padding) or transposed or groups != 1 or \
                not get_fake(node, None).is_npu:
            continue
        with graph.inserting_before(node):
            for dim, step in enumerate(stride, 2):
                if step != 1:
                    taken = graph.call_function(aten.slice.Tensor, (x, dim, 0, 9223372036854775807, step))
                    taken.meta["val"] = aten.slice.Tensor(get_fake(x, None), dim, 0, 9223372036854775807, step)
                    x = taken
            copy = graph.call_function(aten.clone.default, (x,))
            copy.meta.update(val=aten.clone.default(get_fake(x, None)), inductor_realize_to_strides=True)
        node.args = (copy, *node.args[1:3], [1] * len(stride), *node.args[4:])
        changed += 1
    return changed
