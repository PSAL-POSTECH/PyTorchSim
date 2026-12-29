"""A reduction is one kernel on npu, however large and however few its outputs: sums and maxima of the size at which
Inductor splits them for a GPU's parallelism are compiled whole and right against the CPU. Breaks when Inductor's
split_reductions is on again, which makes a sum of 393,216 elements 18 times as long."""
import os
import sys

import torch
from torch._inductor.utils import run_and_get_kernels

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result  # noqa: E402

CASES = {
    "Sum": ((768, 512), lambda x: x.float().sum()),
    "Max": ((768, 512), lambda x: torch.max(x).float()),
    "Mean": ((1024, 512), lambda x: x.float().mean()),
    "Sum of rows": ((2, 65536), lambda x: x.float().sum(-1)),
    "Sum of columns": ((65536, 2), lambda x: x.float().sum(0)),
}


def test_a_large_reduction_is_one_kernel(name):
    shape, fn = CASES[name]
    x = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    torch._dynamo.reset()
    out, kernels = run_and_get_kernels(torch.compile(fn, dynamic=False), x.to("npu:0"))
    check_result(name, out, fn(x), rtol=1e-3, atol=1e-2)
    assert len(kernels) == 1, f"{name} is split into {len(kernels)} kernels"


if __name__ == "__main__":
    for case in CASES:
        test_a_large_reduction_is_one_kernel(case)
