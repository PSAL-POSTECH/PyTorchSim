"""The read-ahead mm on the npu against the matrix unit's precision on the CPU: each axis streamed, in an odd and an
even count of tiles, cut by the sizes and whole, over one program and two, as addmm and with an epilogue."""

import os
import sys

import torch
from torch._dynamo.utils import counters

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result
from pytorchsim.frontend.inductor.templates.mm_read_ahead import K, M, N, read_ahead_tiles

SILU = torch.nn.functional.silu
CASES = {
    "K, three tiles": (K, 1024, 1024, 1536, None),
    "K, four tiles, two programs": (K, 300, 3000, 1000, None),
    "M, three tiles": (M, 3000, 700, 300, None),
    "M, ten tiles": (M, 5000, 300, 70, None),
    "N, three tiles": (N, 700, 3000, 300, None),
    "N, ten tiles": (N, 300, 5000, 70, None),
    "K, addmm": (K, 300, 700, 1500, "addmm"),
    "N, silu": (N, 700, 3000, 300, "silu"),
}


def run_case(name, device="npu:0"):
    """One case: the axis it streams, that the template took it, and its values."""
    axis, m, n, k, form = CASES[name]
    g = torch.Generator().manual_seed(0)
    a, b, bias = (torch.randn(s, generator=g).bfloat16() for s in ((m, k), (k, n), (n,)))
    b = b * 0.02

    def f(a, b, bias):
        if form == "addmm":
            return torch.addmm(bias, a, b)
        y = torch.mm(a, b)
        return SILU(y) if form == "silu" else y

    assert read_ahead_tiles(m, n, k, 2, bias=form == "addmm")[0].stream_axis == axis, f"{name}: another axis"
    before = counters["inductor"]["npu_mm_read_ahead"]
    with torch.no_grad():
        got = torch.compile(f, dynamic=False)(a.to(device), b.to(device), bias.to(device))
    assert counters["inductor"]["npu_mm_read_ahead"] > before, f"{name}: the mm template ran"
    want = f(a.float(), b.float(), bias.float()).bfloat16()
    check_result(f"Read-ahead matmul, {name}", got, want, rtol=5e-2, atol=5e-2)


if __name__ == "__main__":
    for case in CASES:
        run_case(case)
