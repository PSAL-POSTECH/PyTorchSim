"""The ops npu keeps whole through AOTAutograd, so its lowering meets each as one op."""

import torch

aten = torch.ops.aten

PRESERVED_OPS = (
    aten.scaled_dot_product_attention.default,
    aten._scaled_dot_product_attention_math.default,
    aten._scaled_dot_product_fused_attention_overrideable.default,
    aten.mm.default,
    aten.bmm.default,
    aten.addmm.default,
    aten._grouped_mm.default,
    aten.convolution.default,
    aten.convolution_backward.default,
    aten.sort.default,
    aten.sort.stable,
    aten.topk.default,
)


def preserve(*args, **kwargs):
    """The op stays one node of the graph."""
    return NotImplemented
