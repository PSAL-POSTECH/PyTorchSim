"""tril and triu on npu as a choice by places of the tensor's own shape, as XLA has them: a choice by places of the
last two dimensions alone would be a tensor of its own, as a broadcast reads what it repeats from memory."""

import operator

import torch

aten = torch.ops.aten


def _kept(compare):
    def triangle(x, diagonal=0):
        """`x` where its column less its row compares so with `diagonal`, else zeros."""
        rows, columns = x.shape[-2:]
        row = torch.arange(rows, device=x.device).unsqueeze(-1).expand(x.shape)
        column = torch.arange(columns, device=x.device).expand(x.shape)
        return torch.where(compare(column - row, diagonal), x, torch.zeros((), dtype=x.dtype, device=x.device))
    return triangle


DECOMPOSITIONS = {aten.tril.default: _kept(operator.le), aten.triu.default: _kept(operator.ge)}
