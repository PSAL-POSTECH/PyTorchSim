"""npu's entries in Inductor's decomposition table, one module per kind; every other device keeps upstream's
decomposition, or none (remove_decompositions() would drop it for every device).

    preserved.py         the ops npu preserves through AOTAutograd
    batch_norm.py        an eval batch norm as a scale and a shift a channel
    histc.py             histc as aten ops
    zero_size_matmul.py  mm, bmm, addmm and baddbmm with a zero-size axis as zeros
    row_matmul.py        a row times a matrix as vector work
"""

import functools

import torch
from torch._inductor.decomposition import decompositions, fast_random_decomps
from torch.utils._pytree import tree_leaves

from pytorchsim.frontend.decomposition import batch_norm, histc, preserved, row_matmul, zero_size_matmul

NPU_DECOMPOSITIONS = {**batch_norm.DECOMPOSITIONS, **histc.DECOMPOSITIONS, **zero_size_matmul.DECOMPOSITIONS,
                      **row_matmul.DECOMPOSITIONS}


def install():
    """Wrap the table's entry of every op npu decomposes or preserves, then drop the table Inductor cached
    without them."""
    row_matmul.install()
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
