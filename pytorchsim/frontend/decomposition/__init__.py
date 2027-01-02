"""npu's entries in Inductor's decomposition table, one module per kind; every other device keeps upstream's
decomposition, or none (remove_decompositions() would drop it for every device).

    preserved.py   the ops npu preserves through AOTAutograd
    batch_norm.py  an eval batch norm as a scale and a shift a channel
    gelu.py        gelu kept whole, but in f64
    gather_rows.py the ops of a gather of several rows by one list of places
    histc.py       histc as aten ops
    made_once.py   the op that keeps a value in a buffer
    var_mean.py    a variance and a mean as two sums, the innermost axis first
    group_norm.py  a group norm by its groups' mean and rsqrt written out at every element
    layer_norm.py  a layer norm by the sums of its input and of the squares, in one pass
    matmul.py      mm, bmm, addmm and baddbmm with a vector on one side as a multiply and a sum, or with a
                   zero-size axis as zeros
    scatter.py     a scatter along a dimension of one element as what it writes
    softmax.py     a softmax whose rows' maximum is computed where it is read
    triangle.py    tril and triu by places of the tensor's own shape
"""

import functools

import torch
from torch._inductor.decomposition import decompositions, fast_random_decomps
from torch.utils._pytree import tree_leaves

from pytorchsim.frontend.decomposition import (
    batch_norm, gelu, group_norm, histc, layer_norm, made_once, matmul, preserved, scatter, softmax,
    triangle, var_mean)

NPU_DECOMPOSITIONS = {**batch_norm.DECOMPOSITIONS, **histc.DECOMPOSITIONS, **matmul.DECOMPOSITIONS,
                      **var_mean.DECOMPOSITIONS, **group_norm.DECOMPOSITIONS,
                      **layer_norm.DECOMPOSITIONS, **gelu.DECOMPOSITIONS,
                      **scatter.DECOMPOSITIONS, **softmax.DECOMPOSITIONS,
                      **triangle.DECOMPOSITIONS}


def install():
    """Wrap the table's entry of every op npu decomposes or preserves, then drop the table Inductor cached
    without them."""
    made_once.install()
    softmax.install()
    for op in dict.fromkeys((*preserved.PRESERVED_OPS, *NPU_DECOMPOSITIONS)):
        upstream_decomposition = decompositions.get(op)
        if getattr(upstream_decomposition, "_dispatches_on_device", False) or (
            upstream_decomposition is None and op not in NPU_DECOMPOSITIONS
        ):
            continue
        decompositions[op] = dispatch_on_device(
            upstream_decomposition, NPU_DECOMPOSITIONS.get(op, preserved.preserve)
        )
    fast_random_decomps.cache_clear()


def dispatch_on_device(upstream_decomposition, npu_decomposition):
    """`npu_decomposition`'s answer when a tensor among the arguments is on npu, upstream's otherwise
    (NotImplemented, which leaves the op in the graph, where upstream_decomposition has none)."""
    def wrapper(*args, **kwargs):
        if any(isinstance(a, torch.Tensor) and a.is_npu for a in tree_leaves((args, kwargs))):
            return npu_decomposition(*args, **kwargs)
        if upstream_decomposition is None:
            return NotImplemented
        return upstream_decomposition(*args, **kwargs)

    if upstream_decomposition is not None:
        functools.update_wrapper(wrapper, upstream_decomposition)
    wrapper._dispatches_on_device = True
    return wrapper
