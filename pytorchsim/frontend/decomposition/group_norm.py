"""A group norm as TorchTPU runs it: the groups' mean and rsqrt, in the input's type, written out at every element of
the groups and again in the input's shape (torchsim.made_once), then the input less the one times the other."""

import torch


def group_norm(input, weight, bias, N, C, HxW, group, eps):
    """(input - mean) * rsqrt(var + eps) * weight + bias, every step rounded to the input's type."""
    made_once = torch.ops.torchsim.made_once
    grouped = input.to(torch._prims_common.get_computation_dtype(input.dtype)).reshape(N, group, C // group, *input.shape[2:])
    var, mean = (v.to(input.dtype) for v in torch.var_mean(grouped, dim=list(range(2, grouped.dim())), correction=0,
                                                       keepdim=True))
    mean, var = mean.reshape(N * group, 1), var.reshape(N * group, 1)
    invstd = torch.rsqrt(var + eps)

    def at_elements(v):
        every = made_once(v.expand(N * group, C // group * HxW))
        return made_once(every.reshape(input.shape))

    out = (input - at_elements(mean)) * at_elements(invstd)
    a_channel = [1, C] + [1] * (input.dim() - 2)
    if weight is not None:
        out = out * weight.reshape(a_channel)
    if bias is not None:
        out = out + bias.reshape(a_channel)
    return out, mean.reshape(N, group), invstd.reshape(N, group)


DECOMPOSITIONS = {torch.ops.aten.native_group_norm.default: group_norm}
