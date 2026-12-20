"""mm, bmm, addmm and baddbmm with a zero-size axis as zeros, where Inductor offers only aten's call."""

import torch

aten = torch.ops.aten


def _zeros(like, shape, k=None):
    """Zeros of `shape` when a static product has no element, or `k`, the length it sums over, is zero; else
    NotImplemented."""
    if not all(isinstance(s, int) for s in (*shape, *like.shape)):
        return NotImplemented
    return like.new_zeros(shape) if 0 in shape or k == 0 else NotImplemented


def mm(self, mat2):
    """Zeros for a zero-size output or K == 0, where Inductor offers only aten's call; else preserved."""
    return _zeros(self, (self.shape[0], mat2.shape[1]), self.shape[1])


def bmm(self, mat2):
    """Zeros for a zero-size output or K == 0, where Inductor offers only aten's call; else preserved."""
    return _zeros(self, (self.shape[0], self.shape[1], mat2.shape[2]), self.shape[2])


def addmm(self, mat1, mat2, **kwargs):
    """Zeros for a zero-size output (a bias adds to K == 0, which stays whole); else preserved."""
    return _zeros(mat1, (mat1.shape[0], mat2.shape[1]))


def baddbmm(self, batch1, batch2, **kwargs):
    """Zeros for a zero-size output (a bias adds to K == 0, which stays whole); else preserved."""
    return _zeros(batch1, (batch1.shape[0], batch1.shape[1], batch2.shape[2]))


DECOMPOSITIONS = {
    aten.mm.default: mm,
    aten.bmm.default: bmm,
    aten.addmm.default: addmm,
    aten.baddbmm.default: baddbmm,
}
