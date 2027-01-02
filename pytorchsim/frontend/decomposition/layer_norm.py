"""A layer norm whose mean and variance are one pass over the input, as TorchTPU runs it: the sums of the elements and of
their squares."""

import math

import torch


def layer_norm(input, normalized_shape, weight, bias, eps):
    """((input - mean) * rsqrt(var + eps)) * weight + bias with var = mean(input^2) - mean^2, no less than 0; the weight
    and the bias on the result in the input's type."""
    dims = list(range(input.dim() - len(normalized_shape), input.dim()))
    count = math.prod(input.shape[d] for d in dims)
    if input.is_complex() or count == 0:
        return NotImplemented
    wide = input.to(torch._prims_common.get_computation_dtype(input.dtype))
    mean = wide.sum(dims, keepdim=True) * (1 / count)
    squares = wide.square().sum(dims, keepdim=True) * (1 / count)
    invstd = torch.rsqrt((squares - mean.square()).clamp_min(0) + eps)
    out = ((wide - mean) * invstd).to(input.dtype)
    if weight is not None:
        out = out * weight
    if bias is not None:
        out = out + bias
    return out.to(input.dtype), mean, invstd


DECOMPOSITIONS = {torch.ops.aten.native_layer_norm.default: layer_norm}
