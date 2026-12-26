"""A reduction is one kernel on npu, however large: sums and maxima of the size at which Inductor splits them for a GPU's
parallelism are compiled whole and right against the CPU. What reads one is a kernel of its own, as a mean's division is.
Breaks when Inductor's split_reductions is on again, which makes a sum of 393,216 elements 18 times as long."""
import os
import sys

import torch
from torch._inductor.utils import run_and_get_kernels

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result  # noqa: E402

CASES = {
    "Sum": ((768, 512), lambda x: x.float().sum(), 1),
    "Max": ((768, 512), lambda x: torch.max(x).float(), 1),
    "Mean": ((1024, 512), lambda x: x.float().mean(), 2),
    "Sum of rows": ((2, 65536), lambda x: x.float().sum(-1), 1),
    "Sum of columns": ((65536, 2), lambda x: x.float().sum(0), 1),
}


def test_a_large_reduction_is_one_kernel(name):
    shape, fn, expected = CASES[name]
    x = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    torch._dynamo.reset()
    out, kernels = run_and_get_kernels(torch.compile(fn, dynamic=False), x.to("npu:0"))
    check_result(name, out, fn(x), rtol=1e-3, atol=1e-2)
    assert len(kernels) == expected, f"{name} is {len(kernels)} kernels, not {expected}"


if __name__ == "__main__":
    for case in CASES:
        test_a_large_reduction_is_one_kernel(case)
