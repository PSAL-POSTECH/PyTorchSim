import os
import sys
import torch
import torch._dynamo
from torch._inductor.async_compile import AsyncCompile
from pytorchsim.simulator.timing.togsim import TOGSimProcess
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

def test_group_convolution(
    device,
    groups=2,
    stride=1,
    padding=1,
    batch_size=2,
    c_per_group=8,
    out_per_group=12,
    spatial=16,
    kernel_size=3,
    seed=0,
):
    """``torch.compile`` on NPU vs CPU reference — same structure as ``test_matmul`` / ``test_conv2d``."""

    def custom_group_conv(a, weight, bias):
        return torch.convolution(
            a,
            weight,
            bias,
            (stride, stride),
            (padding, padding),
            (1, 1),
            False,
            (0, 0),
            groups,
        )

    torch.manual_seed(seed)
    c_in = c_per_group * groups
    c_out = out_per_group * groups
    k = kernel_size
    x = torch.randn(batch_size, c_in, spatial, spatial, dtype=torch.bfloat16)
    wgt = torch.randn(c_out, c_in // groups, k, k, dtype=torch.bfloat16)
    b = torch.randn(c_out, dtype=torch.bfloat16)

    x1 = x.to(device=device, memory_format=torch.channels_last)
    w1 = wgt.to(device=device, memory_format=torch.channels_last)
    b1 = b.to(device=device)
    x2 = x.to("cpu", memory_format=torch.channels_last)
    w2 = wgt.to("cpu", memory_format=torch.channels_last)
    b2 = b.to("cpu")

    opt_fn = torch.compile(dynamic=False)(custom_group_conv)
    res = opt_fn(x1, w1, b1)
    y = custom_group_conv(x2, w2, b2)
    label = f"Group Conv Forward (groups={groups}, stride={stride}, pad={padding})"
    check_result(label, res, y, rtol=5e-2, atol=5e-2)
    print("Max diff > ", torch.max(torch.abs(res.cpu() - y)))


def test_causal_conv1d(device, channels=300, length=70, kernel_size=4):
    """A depthwise 1-D conv between two transposes, cut to its input's length, as a linear attention's."""
    def causal(x, weight):
        out = torch.nn.functional.conv1d(x.transpose(1, 2) * 2, weight, padding=kernel_size - 1, groups=channels)
        return torch.nn.functional.silu(out[:, :, :length]).transpose(1, 2)

    torch.manual_seed(0)
    x = torch.randn(2, length, channels, dtype=torch.bfloat16)
    weight = torch.randn(channels, 1, kernel_size, dtype=torch.bfloat16)
    res = torch.compile(dynamic=False)(causal)(x.to(device), weight.to(device))
    check_result("Causal Conv1d", res, causal(x.float(), weight.float()), rtol=5e-2, atol=5e-2)


def test_folded_causal_conv1d(device, channels=512, length=1024, kernel_size=4):
    """XLA folds a depthwise 1-D conv over this many places into 8 strips, and computes their pads, the conv and the silu
    behind it in one kernel, whose result the parts of the channels are cut out of, one of them then cut into heads."""
    def causal(x, weight):
        out = torch.nn.functional.conv1d(x.transpose(1, 2) * 2, weight, padding=kernel_size - 1, groups=channels)
        out = torch.nn.functional.silu(out[:, :, :length]).transpose(1, 2)
        *parts, last = out.split([channels // 4, channels // 4, channels // 2], -1)
        return [*(part + i for i, part in enumerate(parts)), last.reshape(length, 8, channels // 16).square().sum(-1)]

    torch.manual_seed(0)
    x = torch.randn(1, length, channels, dtype=torch.bfloat16)
    weight = torch.randn(channels, 1, kernel_size, dtype=torch.bfloat16)
    made, upstream = {}, AsyncCompile.triton
    AsyncCompile.triton = lambda self, name, source, *rest, **kwargs: (
        made.update({name: source}), upstream(self, name, source, *rest, **kwargs))[1]
    try:
        res = torch.compile(dynamic=False)(causal)(x.to(device), weight.to(device))
    finally:
        AsyncCompile.triton = upstream
    for got, expected in zip(res, causal(x.float(), weight.float())):
        check_result("Folded causal Conv1d", got, expected, rtol=5e-2, atol=5e-2)
    kernel, = [str(source) for source in made.values() if "device.exp(" in str(source)]
    assert "-inf" in kernel, kernel


if __name__ == "__main__":
    device = torch.device("npu:0")
    with torch.no_grad():
        #test_group_convolution(device, batch_size=1, groups=2, stride=1, padding=1, seed=0)
        #test_group_convolution(device, batch_size=1, groups=4, stride=1, padding=1, seed=1)
        #test_group_convolution(device, batch_size=1, groups=2, stride=2, padding=1, seed=2)
        test_group_convolution(device, batch_size=1, groups=240, stride=2, padding=1, seed=2, c_per_group=1, out_per_group=1, spatial=40)

        #test_group_convolution(device, batch_size=1, groups=240, stride=2, padding=1, seed=2, c_per_group=1, out_per_group=1)
        test_causal_conv1d(device)
        test_folded_causal_conv1d(device)
    print("test_group_conv_decomposition: all passed")
