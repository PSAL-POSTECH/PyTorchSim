"""The channels-last conv2d template (templates/conv_channels_last.py) against the CPU: kernels, strides and paddings
that put zero, one or several border columns on either side, batches, bias and a fused epilogue in bf16; and the
convolutions it leaves to Inductor's template. One image of 16 columns with its padding is test_strips_conv.py's."""
import copy
import os
import sys

import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result


def run_conv(device, name, taken, x, conv, *after):
    """`conv` and the modules `after` it on an input of shape `x`, compiled for npu against float32 on the CPU, and
    whether the template took it (`taken`)."""
    from pytorchsim.frontend.inductor.templates import conv_channels_last
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = torch.nn.Sequential(conv, *after).eval()
    data = torch.randn(x).to(torch.bfloat16)
    with torch.no_grad():
        want = copy.deepcopy(model).to(torch.bfloat16).float()(data.float())
        routes, append = [], conv_channels_last.append_choices
        conv_channels_last.append_choices = lambda *a, **k: routes.append(append(*a, **k)) or routes[-1]
        try:
            model = model.to(torch.bfloat16).to(device, memory_format=torch.channels_last)
            got = torch.compile(model, dynamic=False)(data.to(device, memory_format=torch.channels_last)).cpu().float()
        finally:
            conv_channels_last.append_choices = append
    print(f"{name}: the template took it: {routes}")
    check_result(name, got, want, rtol=2e-2, atol=2e-2)
    check_result(f"{name} route", torch.tensor([bool(routes) and all(routes)]), torch.tensor([taken]))


conv = torch.nn.Conv2d
CASES = [
    ("3x3", True, (1, 64, 13, 13), [conv(64, 64, 3, padding=1, bias=False)]),
    ("3x3 stride 2, bias", True, (1, 32, 17, 13), [conv(32, 48, 3, stride=2, padding=1)]),
    ("3x3 no padding", True, (1, 16, 12, 12), [conv(16, 128, 3)]),
    ("7x7 stride 2, 3 channels", True, (1, 3, 32, 32), [conv(3, 64, 7, stride=2, padding=3, bias=False)]),
    ("7x7, six border columns", True, (2, 3, 16, 16), [conv(3, 64, 7, padding=3, bias=False)]),
    ("5x3, padding by side", True, (2, 24, 9, 20), [conv(24, 40, (5, 3), padding=(2, 1))]),
    ("1x1 stride 2, a matmul of the pixels it reads", False, (1, 64, 14, 14),
     [conv(64, 256, 1, stride=2, bias=False)]),
    ("3x3, 256 to 256", True, (1, 256, 7, 7), [conv(256, 256, 3, padding=1, bias=False)]),
    ("1x3, one row and one border column", True, (1, 16, 1, 10),
     [conv(16, 16, (1, 3), stride=2, padding=(0, 1))]),
    ("3x3 to one pixel", True, (2, 16, 3, 3), [conv(16, 40, 3, bias=False)]),
    ("3x3, 20 to 30 channels", True, (1, 20, 10, 10), [conv(20, 30, 3, padding=1)]),
    ("3x3, BN and ReLU fused", True, (1, 64, 13, 13),
     [conv(64, 64, 3, padding=1, bias=False), torch.nn.BatchNorm2d(64), torch.nn.ReLU()]),
    ("7x7, folded with two columns of padding in a strip", True, (2, 128, 14, 14),
     [conv(128, 256, 7, padding=3, bias=False)]),
    ("3x3 in groups", False, (1, 64, 14, 14), [conv(64, 64, 3, padding=1, groups=2, bias=False)]),
]


def test_conv_channels_last(device, cases=CASES):
    for name, taken, x, modules in cases:
        run_conv(device, name, taken, x, *modules)


def test_epilogue_of_inductors_template(device):
    """A contiguous conv2d, batch norm and SiLU of two programs in a graph that keeps values for its backward."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = torch.nn.Sequential(conv(32, 16, 1, bias=False), torch.nn.BatchNorm2d(16), torch.nn.SiLU()).eval()
    data = torch.randn(1, 32, 60, 60).to(torch.bfloat16)
    want = copy.deepcopy(model).to(torch.bfloat16).float()(data.float()).detach()
    got = torch.compile(model.to(torch.bfloat16).to(device), dynamic=False)(data.to(device)).detach().cpu().float()
    check_result("1x1 of two programs, kept for a backward", got, want, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    test_conv_channels_last(torch.device("npu:0"))
    test_epilogue_of_inductors_template(torch.device("npu:0"))
