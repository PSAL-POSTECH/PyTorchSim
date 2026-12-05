"""The matmul family on the npu (mm, bmm, addmm, baddbmm): one with nothing to compute, an empty output or an
mm or bmm whose K is zero, as zeros of its output, where Inductor offers only aten's call (mm_common.py:262);
any other goes to Inductor's own lowering and its templates."""

import torch

from pytorchsim.frontend.inductor.lowering import NpuLowering

aten = torch.ops.aten
_WITH_BIAS = (aten.addmm.default, aten.baddbmm.default)


class Gemm(NpuLowering):
    name = "gemm"
    ops = (aten.mm.default, aten.bmm.default, *_WITH_BIAS)

    def arguments(self, op, *args, **kwargs):
        """The op with its arguments, which plan needs to find the output's shape."""
        return op, args, kwargs

    def plan(self, op, args, kwargs):
        """The output's shape and dtype when there is nothing to compute, else None: a static empty output, or
        K zero with no bias to add."""
        out, a = op(*args, **kwargs), args[1 if op in _WITH_BIAS else 0]
        if not all(isinstance(s, int) for s in (*out.shape, *a.shape)):
            return None
        if out.numel() == 0 or (op not in _WITH_BIAS and a.shape[-1] == 0):
            return {"shape": list(out.shape), "dtype": out.dtype}
        return None

    def impl(self, plan, op, args, kwargs):
        return args[0].new_zeros(plan["shape"], dtype=plan["dtype"])


GEMM = Gemm()
