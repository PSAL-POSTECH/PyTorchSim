"""A chain of view scatters, the delta rule's `attn[..., i, :i] = ...` loop, is written in place on the npu:
only attn's producer and the copies into and out of its layout cover all of attn; each write writes its own row.
What reads a value after a part of it was written sees the write, though it could compute the value again."""

import math
import os
import re
import sys

import torch
from torch._inductor.utils import run_and_get_code

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

B, L, STEPS = 4, 16, 8


def _delta_rule(x):
    attn = x * 2
    for i in range(1, STEPS):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    return attn


def _full_size_kernels(src):
    """The kernel calls in a wrapper, `name.run(buffers, sizes, stream=...)`, whose sizes are all of attn."""
    sizes = [[int(x) for x in re.findall(r"\b\d+\b", call)] for call in re.findall(r"\.run\(([^()]*), stream=", src)]
    assert sizes, "no kernel call in the wrapper"
    return [of for of in sizes if math.prod(of) == B * L * L]


def test_scatter_chain_in_place(device):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(B, L, L, generator=g) * 0.1
    cpu_out = _delta_rule(x)
    torch._dynamo.reset()
    npu_out, code = run_and_get_code(torch.compile(_delta_rule, dynamic=False), x.to(device))
    check_result("delta-rule scatter chain", npu_out, cpu_out)
    full = _full_size_kernels(code[0])
    assert len(full) == 1, f"{len(full)} kernels over all of attn, want 1 (its producer): {full}"


if __name__ == "__main__":
    device = torch.device("npu:0")
    test_scatter_chain_in_place(device)
