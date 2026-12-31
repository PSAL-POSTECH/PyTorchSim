"""A reduction is one kernel on npu, however large: sums and maxima that Inductor splits for a GPU's parallelism are
compiled whole and right against the CPU, and what reads one is a kernel of its own. Breaks when split_reductions is on
again (a sum of 393,216 elements takes 18 times as long), or when a tile is cut over the axis summed first."""
import os
import sys

import torch
from torch._inductor.utils import run_and_get_kernels

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from pytorchsim.frontend.inductor.reduction_window import Fusion  # noqa: E402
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


def test_a_window_over_the_tile_limit_is_cut_over_the_kept_axis():
    """1000 sums of 2048 products, all at once in XLA's window: 512 of the sums a tile, each of them whole."""
    fusion = Fusion([1000, 2048], [False, True], {("x", (1,)): (2, True), ("w", (0, 1)): (2, True)},
                    [(2, None)], [1], 1, 1.751e9)
    assert fusion.tile((125, 16), 1 << 20) == [512, 2048], fusion.tile((125, 16), 1 << 20)


if __name__ == "__main__":
    test_a_window_over_the_tile_limit_is_cut_over_the_kept_axis()
    for case in CASES:
        test_a_large_reduction_is_one_kernel(case)
