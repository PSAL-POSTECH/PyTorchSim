"""An eval batch norm as one scale and one shift a channel, as XLA runs it."""

import torch


def batch_norm(input, weight, bias, running_mean, running_var, momentum, eps):
    """input * scale + shift, scale = weight * rsqrt(var + eps) and shift = bias - mean * scale."""
    wide = torch._prims_common.get_computation_dtype(input.dtype)
    mean, invstd = running_mean.to(wide, copy=True), torch.rsqrt(running_var.to(wide) + eps)
    scale = invstd if weight is None else weight.to(wide) * invstd
    shift = -mean * scale if bias is None else bias.to(wide) - mean * scale
    a_channel = [-1] + [1] * (input.dim() - 2)
    out = input * scale.reshape(a_channel) + shift.reshape(a_channel)
    return out.to(input.dtype), mean, invstd


DECOMPOSITIONS = {torch.ops.aten._native_batch_norm_legit_no_training.default: batch_norm}
