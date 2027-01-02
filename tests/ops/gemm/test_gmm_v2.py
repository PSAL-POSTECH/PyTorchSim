"""torchsim::gmm_v2 on the npu against its aten math on the CPU, the output and that the kernel took the call: a
mixture's experts as vLLM TPU runs them (tokamax's gmm_v2). Cases: down (128-row steps, K no power of two), gate_up (the
SiLU product), buckets (steps of one to four 128-row buckets, an expert of two steps); [case ...] or all."""
import os
import sys

import torch
from torch._dynamo.utils import counters

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result
from pytorchsim.frontend.inductor.triton_kernels.gmm_v2 import gmm_v2

device = torch.device("npu:0")

CASES = {"down": ((3, 0, 140, 20, 0), 768, 512, None),
         "gate_up": ((3, 0, 140, 20, 0), 512, 1024, "silu"),
         "buckets": ((5, 300, 0, 230, 40, 600, 1, 400), 256, 256, None)}


def run_case(name):
    sizes, k, n, act = CASES[name]
    g = torch.Generator().manual_seed(0)
    x = torch.randn(sum(sizes), k, generator=g).to(torch.bfloat16)
    w = (torch.randn(len(sizes), k, n, generator=g) * k ** -0.5).to(torch.bfloat16)
    sizes = torch.tensor(sizes, dtype=torch.int32)

    def step(x, w, sizes):
        return gmm_v2(x, w, sizes, act)

    want = step(x, w, sizes)
    counters.clear()
    torch._dynamo.reset()
    got = torch.compile(step, dynamic=False)(x.to(device), w.to(device), sizes.to(device))
    check_result(f"{name} kernel", torch.tensor([counters["inductor"]["npu_gmm_v2_impl"]]), torch.tensor([1]))
    check_result(f"{name} output", got.cpu(), want, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    for c in sys.argv[1:] or list(CASES):
        run_case(c)
