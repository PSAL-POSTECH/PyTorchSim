"""npu's mm, bmm, addmm and baddbmm: a product with a vector on one side as a multiply and a sum over K, on the vector
unit, as XLA rewrites a dot with an operand of rank below 2, and one of two vectors reads both from memory; one with a
zero-size axis as zeros, where Inductor offers only aten's call; any other preserved. torchsim.rows_mm: a product whose
rows have several dimensions, and its batch, each left one, as in an XLA dot, where torch.matmul folds them for bmm.
torchsim.pick_mm: every n-th element of a row, by a product with a matrix of ones and zeros."""

import math

import torch
from torch._prims_common import get_computation_dtype
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils.flop_counter import register_flop_formula

aten = torch.ops.aten

_lib = torch.library.Library("torchsim", "FRAGMENT")
_lib.define("rows_mm(Tensor self, Tensor mat2) -> Tensor",
            tags=(torch.Tag.pt2_compliant_tag, torch.Tag.flexible_layout))
_lib.define("pick_mm(Tensor self, int start, int step) -> Tensor",
            tags=(torch.Tag.pt2_compliant_tag, torch.Tag.flexible_layout))


def _rows_mm(a, b):
    """[*batch, *rows, K] @ [*batch, K, N] as [*batch, *rows, N]."""
    left, right = folded(a.shape, b.shape)
    return torch.bmm(a.reshape(left), b.reshape(right)).reshape(*a.shape[:-1], b.shape[-1])


def folded(a, b):
    """The shapes of a rows_mm's operands, `a` and `b`, as those of a bmm: one dimension of matrices, one of rows."""
    batch = math.prod(b[:-2])
    return (batch, math.prod(a[len(b) - 2:-1]), a[-1]), (batch, *b[-2:])


torch.library.impl("torchsim::rows_mm", "CompositeExplicitAutograd", lib=_lib)(_rows_mm)
torch.library.register_fake("torchsim::rows_mm", lib=_lib)(lambda a, b: a.new_empty(*a.shape[:-1], b.shape[-1]))


def _pick_mm(x, start, step):
    """Every `step`-th element of each row of `x` from `start` on, where no kernel computes it."""
    return x[..., start::step].contiguous()


torch.library.impl("torchsim::pick_mm", "CompositeExplicitAutograd", lib=_lib)(_pick_mm)
torch.library.register_fake("torchsim::pick_mm", lib=_lib)(
    lambda x, start, step: x.new_empty(*x.shape[:-1], len(range(start, x.shape[-1], step))))


@register_flop_formula(torch.ops.torchsim.rows_mm)
def _rows_mm_flops(a, b, *args, out_shape=None, **kwargs):
    return 2 * math.prod(a) * b[-1]


def summed_products(a, b):
    """a @ b, batch axes broadcast, as the sum over K of the products, not yet rounded back to a's dtype. A side is
    broadcast before it is converted, so that mm, a bf16 dot, repeats the value as the program has it; addmm, which
    TorchTPU expands as an fp32 dot, converts its sides first (add_matmul)."""
    dtype = get_computation_dtype(a.dtype)
    left, right = torch.broadcast_tensors(a.unsqueeze(-1), b.unsqueeze(-3))
    return (left.to(dtype) * right.to(dtype)).sum(dim=-2, dtype=dtype)


def summed_by_row(a, b):
    """summed_products of `a` and the transpose of `b`, each element from a row of either: XLA folds a dot's transposes,
    and multiplies in the order its operands have."""
    dtype = get_computation_dtype(a.dtype)
    left, right = torch.broadcast_tensors(a.unsqueeze(-2), b.unsqueeze(-3))
    return (left.to(dtype) * right.to(dtype)).sum(dim=-1, dtype=dtype)


def _apart(a, b):
    """a and b, made_once where they are two vectors: XLA reduces each to one axis before their dot, and fuses nothing
    behind a reduce."""
    if all(statically_known_true(n == 1) for n in (*a.shape[:-1], *b.shape[:-2], b.shape[-1])):
        return map(torch.ops.torchsim.made_once, (a, b))
    return a, b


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
    return summed_products(*_apart(self, mat2)).to(self.dtype)


def add_matmul(self, mat1, mat2, *, beta=1, alpha=1):
    """addmm and baddbmm: zeros for a zero-size output (a bias adds to K == 0, which stays whole), a multiply and a sum
    for a vector, the sides converted before one is repeated and the bias added before the sum is rounded; else
    preserved."""
    zeros = _zeros(mat1, (*mat1.shape[:-1], mat2.shape[-1]))
    if zeros is not NotImplemented or not _is_vector_product(mat1, mat2):
        return zeros
    dtype = get_computation_dtype(mat1.dtype)
    out = alpha * summed_products(*(x.to(dtype) for x in _apart(mat1, mat2)))
    if beta != 0:
        out = out + beta * self.to(out.dtype)
    return out.to(mat1.dtype)


DECOMPOSITIONS = {
    aten.mm.default: matmul,
    aten.bmm.default: matmul,
    aten.addmm.default: add_matmul,
    aten.baddbmm.default: add_matmul,
}
