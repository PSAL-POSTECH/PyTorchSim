"""scatter along a dimension of one element, which every index into it names, as what it writes on npu, as XLA folds it."""

import torch

aten = torch.ops.aten


def scatter(self, dim, index, written):
    """The scalar or the elements of `written` in the shape of `self`, where the indices are as many as its elements."""
    if self.dim() == 0 or self.shape[dim] != 1 or index.shape != self.shape:
        return NotImplemented
    if isinstance(written, torch.Tensor):
        return written[tuple(slice(n) for n in self.shape)].clone()
    return torch.full_like(self, written)


DECOMPOSITIONS = {aten.scatter.value: scatter, aten.scatter.src: scatter}
