"""The conv2d template for few channels (templates/conv_columns.py) against the CPU: the convolutions it takes, at image
widths of 224 and others, with a batch norm fused and with two images; and one whose width padding leaves it to the
channels-last template. Breaks when the taps, the laid-out weights or the output size are wrong."""
import copy
import os
import sys

import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

conv = torch.nn.Conv2d
CASES = [
    ("2x2 stride 2, 224 wide", True, (1, 3, 8, 224), [conv(3, 64, 2, stride=2, bias=False)]),
    ("2x2 stride 2, 232 wide", True, (1, 3, 8, 232), [conv(3, 64, 2, stride=2, bias=False)]),
    ("7x7 stride 2, padded in height alone", True, (1, 3, 16, 37),
     [conv(3, 64, 7, stride=2, padding=(3, 0), bias=False)]),
    ("4x4 of 12 channels, BN and ReLU fused", True, (2, 12, 11, 19),
     [conv(12, 64, 4, bias=False), torch.nn.BatchNorm2d(64), torch.nn.ReLU()]),
    ("7x7 stride 2, padded in width", False, (1, 3, 16, 32), [conv(3, 64, 7, stride=2, padding=3, bias=False)]),
]


def run_columns(device, name, taken, x, modules):
    """`modules` on an input of shape `x`, compiled for npu against float32 on the CPU, and whether the template took
    the convolution (`taken`)."""
    from pytorchsim.frontend.inductor.templates import conv_columns
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = torch.nn.Sequential(*modules).eval().to(torch.bfloat16)
    data = torch.randn(x).to(torch.bfloat16)
    routes, lower = [], conv_columns.lower
    conv_columns.lower = lambda *a: routes.append(a) or lower(*a)
    try:
        with torch.no_grad():
            want = copy.deepcopy(model).float()(data.float())
            model = model.to(device, memory_format=torch.channels_last)
            got = torch.compile(model, dynamic=False)(data.to(device, memory_format=torch.channels_last))
    finally:
        conv_columns.lower = lower
    assert got.shape == want.shape, f"{name}: {list(got.shape)}, not {list(want.shape)}"
    check_result(name, got.cpu().float(), want, rtol=2e-2, atol=2e-2)
    check_result(f"{name} route", torch.tensor([bool(routes)]), torch.tensor([taken]))


def test_conv_columns(device, cases=CASES):
    for case in cases:
        run_columns(device, *case)


if __name__ == "__main__":
    test_conv_columns(torch.device("npu:0"))
