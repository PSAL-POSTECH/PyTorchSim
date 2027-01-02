"""var_mean as two sums, the way XLA runs it."""

import math

import torch


def _sum(x, dims):
    """The inner axes first, then the outermost over their partial sums: a group norm keeps its channels on the
    lanes until the last, short sum, where one sum over all the axes has only the groups to spread."""
    outer, *inner = sorted(dims)
    return (x.sum(inner, keepdim=True) if inner else x).sum(outer, keepdim=True)


def _at_partial_sums(mean, shape, dims):
    """`mean` written out once for every partial sum of _sum: a channel's squares then run over all the channels, where
    the groups' means would split them into groups and channels of one."""
    outer, *inner = sorted(dims)
    if not inner or shape[outer] == 1:
        return mean
    return torch.ops.torchsim.made_once(mean.expand([1 if d in inner else n for d, n in enumerate(shape)]))


def var_mean(input, dim=None, *, correction=None, keepdim=False):
    """The mean, then the sum of the squared deviations from it: plain sums, which a kernel folds a lane at a
    time, where Inductor's one-pass (Welford) reduction updates a running mean at every element."""
    if input.is_complex():
        return NotImplemented
    dims = list(range(input.dim())) if not dim else [d % input.dim() for d in dim]
    count = math.prod(input.shape[d] for d in dims)
    correction = 1 if correction is None else correction
    if count <= correction:
        return NotImplemented
    wide = input.to(torch._prims_common.get_computation_dtype(input.dtype))
    mean = _sum(wide, dims) * (1 / count)
    var = _sum((wide - _at_partial_sums(mean, wide.shape, dims)).square(), dims) * (1 / (count - correction))
    if not keepdim:
        mean, var = mean.squeeze(dims), var.squeeze(dims)
    return var.to(input.dtype), mean.to(input.dtype)


DECOMPOSITIONS = {torch.ops.aten.var_mean.correction: var_mean}
