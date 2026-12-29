"""The max_pool2d template (templates/max_pool.py) against the CPU, bit for bit: both memory formats, windows, strides,
paddings, dilations and ceil_mode, few and many channels, a NaN, dtypes, a convolution before it and an op after it;
and the pools it leaves to Inductor's loops."""
import copy
import os
import sys

import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result


def run_pool(device, name, taken, x, model, dtype=torch.bfloat16, fmt=torch.channels_last, nan=False, tol=0.0):
    """`model` on an input of shape `x`, compiled for npu against float32 on the CPU, and whether the template took its
    pool."""
    from pytorchsim.frontend.inductor.templates import max_pool
    torch._dynamo.reset()
    torch.manual_seed(0)
    data = torch.randn(x).to(dtype)
    if nan:
        data[0, 1, 2, 3] = float("nan")
    routes, lower = [], max_pool.lower
    max_pool.lower = lambda *a, **k: routes.append(lower(*a, **k)) or routes[-1]
    with torch.no_grad():
        want = copy.deepcopy(model)(data.float().to(memory_format=fmt)).to(dtype)
        try:
            if isinstance(model, torch.nn.Module):
                model = model.eval().to(dtype).to(device)
            got = torch.compile(model, dynamic=False)(data.to(device, memory_format=fmt)).cpu()
        finally:
            max_pool.lower = lower
    check_result(f"{name} route", torch.tensor([bool(routes) and routes[-1] is not None]), torch.tensor([taken]))
    check_result(f"{name} strides", torch.tensor(got.stride()), torch.tensor(want.stride()))
    if nan:
        check_result(f"{name} NaNs", got.isnan(), want.isnan())
    check_result(name, got.float().nan_to_num(7.0), want.float().nan_to_num(7.0), rtol=tol, atol=tol)


pool = torch.nn.MaxPool2d
conv = torch.nn.Conv2d
FIRST = {"fmt": torch.contiguous_format}
CASES = [
    ("3x3 stride 2, ResNet's", True, (1, 64, 112, 112), pool(3, 2, 1), {}),
    ("3x3 stride 2, channels first", True, (1, 64, 28, 28), pool(3, 2, 1), FIRST),
    ("2x2, two images, 256 channels", True, (2, 256, 14, 14), pool(2), {}),
    ("2x2, 96 channels, channels first", True, (2, 96, 14, 10), pool(2), FIRST),
    ("5x5 stride 1", True, (1, 128, 13, 13), pool(5, 1, 2), {}),
    ("3x2, stride and padding by side", True, (1, 40, 11, 17), pool((3, 2), (1, 3), (1, 0)), {}),
    ("3x3 dilated", True, (1, 64, 17, 19), pool(3, 1, 1, dilation=2), {}),
    ("3x3 ceil_mode", True, (1, 64, 14, 16), pool(3, 2, ceil_mode=True), {}),
    ("one channel", True, (2, 1, 28, 28), pool(2), FIRST),
    ("three channels", True, (1, 3, 32, 32), pool(3, 2, 1), {}),
    ("a NaN", True, (1, 64, 12, 12), pool(3, 2, 1), {"nan": True}),
    ("float32", True, (1, 64, 12, 12), pool(3, 2, 1), {"dtype": torch.float32}),
    ("half precision", True, (1, 64, 12, 12), pool(3, 2, 1), {"dtype": torch.float16}),
    ("an op after it", True, (1, 64, 12, 12), lambda x: torch.nn.functional.max_pool2d(x, 3, 2, 1) * 2 + 1, {}),
    ("after a conv, channels first", True, (1, 3, 32, 32),
     torch.nn.Sequential(conv(3, 64, 3, padding=1), torch.nn.ReLU(), pool(3, 2, 1), conv(64, 64, 1)),
     {**FIRST, "tol": 2e-2}),
    ("one pixel out", True, (1, 64, 7, 7), pool(7), {}),
    ("8x8, too many taps", False, (1, 64, 16, 16), pool(8), {}),
    ("its indices", False, (1, 64, 12, 12),
     lambda x: torch.nn.functional.max_pool2d(x, 2, return_indices=True)[1], {}),
]


def test_max_pool(device, cases=CASES):
    for name, taken, x, model, options in cases:
        run_pool(device, name, taken, x, model, **options)


if __name__ == "__main__":
    test_max_pool(torch.device("npu:0"), [c for c in CASES if not sys.argv[1:] or c[0] in sys.argv[1:]])
