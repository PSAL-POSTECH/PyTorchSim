"""int8 matmuls on the npu against the CPU: one widened to int32, as torchao writes a W8A8 matmul, for a matrix, a
transposed weight and one row; and a W8A8 Linear with a scale per activation row (dynamic), one row of it, and one
calibrated scale (static). Runs the cases named on the command line, all without one."""
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

device = torch.device("npu:0")
K, N = 512, 256


def _quantized(t, scale):
    """`t` divided by `scale`, rounded and clamped to int8."""
    return torch.round(t / scale).clamp(-128, 127).to(torch.int8)


class W8A8Linear(nn.Module):
    """torchao's W8A8 Linear: an int8 weight with a scale per output channel, the input int8 with a scale per row, or
    `act_scale`, the int8 matmul in int32, then the product scaled back."""

    def __init__(self, linear, act_scale=None):
        super().__init__()
        w = linear.weight.detach()
        w_scale = w.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
        self.register_buffer("w_q", _quantized(w, w_scale))
        self.register_buffer("w_scale", w_scale.reshape(1, -1))
        self.register_buffer("bias", linear.bias.detach().clone())
        self.register_buffer("act_scale", act_scale)

    def forward(self, x):
        s = self.act_scale if self.act_scale is not None else x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127
        acc = torch.mm(_quantized(x, s).to(torch.int32), self.w_q.t().to(torch.int32))
        return acc.to(torch.float32) * s * self.w_scale + self.bias


def int_mm(name, a_shape, w_shape, turn):
    def fn(a, w):
        return torch.mm(a.to(torch.int32), (w.t() if turn else w).to(torch.int32))

    a, w = (torch.randint(-128, 128, s, dtype=torch.int8) for s in (a_shape, w_shape))
    check_result(name, torch.compile(fn, dynamic=False)(a.to(device), w.to(device)), fn(a, w))


def linear(name, m, static):
    x = torch.randn(m, K)
    model = W8A8Linear(nn.Linear(K, N), (x.abs().amax() / 127).reshape(1, 1) if static else None)
    want = model(x)
    check_result(name, torch.compile(model.to(device), dynamic=False)(x.to(device)), want, rtol=1e-5, atol=1e-5)


CASES = {
    "int_mm": (int_mm, (64, K), (K, N), False),
    "int_mm_weight_t": (int_mm, (64, K), (N, K), True),
    "int_mm_row": (int_mm, (1, K), (K, N), False),
    "w8a8_dynamic": (linear, 64, False),
    "w8a8_dynamic_row": (linear, 1, False),
    "w8a8_static": (linear, 64, True),
}

if __name__ == "__main__":
    for case in sys.argv[1:] or CASES:
        torch.manual_seed(0)
        with torch.no_grad():
            CASES[case][0](case, *CASES[case][1:])
