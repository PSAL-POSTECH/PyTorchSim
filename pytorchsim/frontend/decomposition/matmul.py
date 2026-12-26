"""npu's mm, bmm, addmm and baddbmm: a product with a vector on one side as a multiply and a sum over K, on the vector
unit, as XLA rewrites a dot with an operand of rank below 2; one with a zero-size axis as zeros, where Inductor offers
only aten's call; any other preserved."""

import torch
from torch._prims_common import get_computation_dtype
from torch.fx.experimental.symbolic_shapes import statically_known_true

aten = torch.ops.aten


def summed_products(a, b):
    """a @ b, batch axes broadcast, as the sum over K of the products, not yet rounded back to a's dtype. A side is
    broadcast before it is converted, so what the reduction reads more than once is the value as the program has it."""
    dtype = get_computation_dtype(a.dtype)
    left, right = torch.broadcast_tensors(a.unsqueeze(-1), b.unsqueeze(-3))
    return (left.to(dtype) * right.to(dtype)).sum(dim=-2, dtype=dtype)


def _is_vector_product(a, b):
    """Whether a or b, its size-1 axes dropped, is a vector (of each batch): M, K or N is 1."""
    return any(statically_known_true(n == 1) for n in (a.shape[-2], a.shape[-1], b.shape[-1]))


def _zeros(like, shape, k=None):
    """Zeros of `shape` when a static product has no element, or `k`, the length it sums over, is zero; else
    NotImplemented."""
    if not all(isinstance(s, int) for s in (*shape, *like.shape)):
        return NotImplemented
    return like.new_zeros(shape) if 0 in shape or k == 0 else NotImplemented


def matmul(self, mat2):
    """mm and bmm: zeros for a zero-size output or K == 0, a multiply and a sum for a vector; else preserved."""
    zeros = _zeros(self, (*self.shape[:-1], mat2.shape[-1]), self.shape[-1])
    if zeros is not NotImplemented or not _is_vector_product(self, mat2):
        return zeros
    return summed_products(self, mat2).to(self.dtype)


def add_matmul(self, mat1, mat2, *, beta=1, alpha=1):
    """addmm and baddbmm: zeros for a zero-size output (a bias adds to K == 0, which stays whole), a multiply and a sum
    for a vector, the bias added to the sum before it is rounded; else preserved."""
    zeros = _zeros(mat1, (*mat1.shape[:-1], mat2.shape[-1]))
    if zeros is not NotImplemented or not _is_vector_product(mat1, mat2):
        return zeros
    out = alpha * summed_products(mat1, mat2)
    if beta != 0:
        out = out + beta * self.to(out.dtype)
    return out.to(mat1.dtype)


DECOMPOSITIONS = {
    aten.mm.default: matmul,
    aten.bmm.default: matmul,
    aten.addmm.default: add_matmul,
    aten.baddbmm.default: add_matmul,
}
