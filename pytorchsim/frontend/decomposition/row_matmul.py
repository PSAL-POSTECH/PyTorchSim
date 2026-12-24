"""A 1 x K row times a K x N matrix as a broadcast, a multiply and a sum over K: vector work, as XLA runs a dot with a
vector side, where the mm template would run it on the matrix unit one row at a time. The row is a buffer of its own
first (torchsim.made_once), as XLA makes it: each of its elements goes into N products."""

import torch

from pytorchsim.frontend.decomposition import zero_size_matmul

aten = torch.ops.aten

_lib = torch.library.Library("torchsim", "FRAGMENT")
_lib.define("made_once(Tensor self) -> Tensor", tags=torch.Tag.pt2_compliant_tag)
torch.library.impl("torchsim::made_once", "CompositeExplicitAutograd", lib=_lib)(torch.clone)
torch.library.register_fake("torchsim::made_once", lib=_lib)(torch.clone)


def install():
    """Lower torchsim.made_once: its input written to a buffer, which its readers read."""
    from torch._inductor.lowering import lowerings, register_lowering

    if torch.ops.torchsim.made_once.default in lowerings:
        return

    @register_lowering(torch.ops.torchsim.made_once.default, type_promotion_kind=None)
    def made_once(x):
        x.realize()
        return x


def _row_times(row, mat):
    """The product, or NotImplemented when `row` has more rows than one, or no real floating element."""
    if not (row.shape[0] == 1 and row.is_floating_point() and mat.is_floating_point()):
        return NotImplemented
    return (torch.ops.torchsim.made_once(row).reshape(-1, 1) * mat).sum(0, keepdim=True)


def mm(self, mat2):
    """zero_size_matmul's answer where it has one, else a row's product; else preserved."""
    zeros = zero_size_matmul.mm(self, mat2)
    return _row_times(self, mat2) if zeros is NotImplemented else zeros


def addmm(self, mat1, mat2, *, beta=1, alpha=1):
    """mm plus the bias, for a plain addmm."""
    zeros = zero_size_matmul.addmm(self, mat1, mat2)
    if zeros is not NotImplemented or beta != 1 or alpha != 1:
        return zeros
    product = _row_times(mat1, mat2)
    return product if product is NotImplemented else product + self


DECOMPOSITIONS = {aten.mm.default: mm, aten.addmm.default: addmm}
