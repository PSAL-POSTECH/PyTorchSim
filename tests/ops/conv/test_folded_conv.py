"""A strided convolution of few channels with its batch norm, ReLU and max pool, over its image folded
(inductor/fold.py), against the CPU: images, sizes, kernels, strides, channels and pools; the copy of its weights, made
at the first call and again after a write; and those left to the other templates."""
import copy
import os
import sys

import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result


class Watched:
    """Within it, `folds` is what fold_convolutions took of each graph and `spread` how many copies of weights were
    made."""

    def __enter__(self):
        from pytorchsim.frontend.inductor import fold, weight_layout
        self.modules, self.held = (weight_layout, fold), (weight_layout.fold_convolutions, fold._SPREAD)
        self.folds, self.spread = [], 0
        outer = self

        class Copies(type(fold._SPREAD)):
            def __setitem__(self, weight, value):
                outer.spread += 1
                super().__setitem__(weight, value)

        fold._SPREAD = Copies()
        weight_layout.fold_convolutions = lambda *a: self.folds.append(self.held[0](*a)) or self.folds[-1]
        return self

    def __exit__(self, *_):
        self.modules[0].fold_convolutions, self.modules[1]._SPREAD = self.held


def stem(conv, pool, channels=64):
    """A convolution, a batch norm of made-up statistics, a ReLU and a max pool, for inference."""
    net = torch.nn.Sequential(conv, torch.nn.BatchNorm2d(channels), torch.nn.ReLU(), pool).eval()
    net[1].weight.data.uniform_(0.5, 1.5)
    net[1].running_mean.normal_()
    net[1].running_var.uniform_(0.5, 2.0)
    return net


def compiled(net, device):
    torch._dynamo.reset()
    reference = copy.deepcopy(net.to(torch.bfloat16)).float()
    net = net.to(device, memory_format=torch.channels_last)
    return net, reference, torch.compile(net, dynamic=False)


def close(name, model, reference, x, device):
    x = x.to(torch.bfloat16)
    got = model(x.to(device, memory_format=torch.channels_last)).cpu().float()
    check_result(name, got, reference(x.float()), rtol=2e-2, atol=2e-2)


def check(name, got, want):
    check_result(name, torch.tensor([got]), torch.tensor([want]))


conv, pool = torch.nn.Conv2d, torch.nn.MaxPool2d
resnet = {"stride": 2, "padding": 3, "bias": False}
CASES = [
    ("ResNet's, one image", True, (1, 3, 64, 64), lambda: stem(conv(3, 64, 7, **resnet), pool(3, 2, 1))),
    ("ResNet's, three images of odd sizes", True, (3, 3, 57, 75),
     lambda: stem(conv(3, 64, 7, **resnet), pool(3, 2, 1))),
    ("one channel to 32, a 2x2 pool", True, (2, 1, 40, 36),
     lambda: stem(conv(1, 32, 5, stride=2, padding=2, bias=False), pool(2), 32)),
    ("four channels to 128, stride 1", True, (1, 4, 24, 24),
     lambda: stem(conv(4, 128, 3, padding=1, bias=False), pool(3, 2, 1), 128)),
    ("ceil_mode", True, (1, 3, 50, 50), lambda: stem(conv(3, 64, 3, stride=2, bias=False), pool(3, 2, ceil_mode=True))),
    ("a pool of stride 3", False, (1, 3, 48, 48), lambda: stem(conv(3, 64, 7, **resnet), pool(3, 3))),
    ("a bias", False, (1, 3, 48, 48), lambda: stem(conv(3, 64, 7, stride=2, padding=3), pool(3, 2, 1))),
    ("more channels than an output line's share of the lanes", False, (1, 64, 16, 16),
     lambda: stem(conv(64, 64, 3, stride=2, padding=1, bias=False), pool(3, 2, 1))),
]


def test_values(device, cases=CASES):
    for name, taken, x, net in cases:
        torch.manual_seed(0)
        with torch.no_grad(), Watched() as watched:
            _, reference, model = compiled(net(), device)
            close(name, model, reference, torch.randn(x), device)
        check(f"{name}: taken", [bool(f) for f in watched.folds], [taken])


def test_weights_copied_once(device):
    torch.manual_seed(0)
    with torch.no_grad(), Watched() as watched:
        module, reference, model = compiled(stem(conv(3, 64, 7, **resnet), pool(3, 2, 1)), device)
        x = torch.randn(1, 3, 32, 32)
        close("first call", model, reference, x, device)
        close("second call", model, reference, x + 1, device)
        check("weights copied at the first call", watched.spread, 1)
        module[0].weight.data.mul_(-1)
        reference[0].weight.data.mul_(-1)
        close("weights written through .data", model, reference, x, device)
        check("weights written through .data: copied again", watched.spread, 2)


if __name__ == "__main__":
    npu = torch.device("npu:0")
    test_values(npu, [c for c in CASES if not sys.argv[1:] or c[0] in sys.argv[1:]])
    if not sys.argv[1:]:
        test_weights_copied_once(npu)
