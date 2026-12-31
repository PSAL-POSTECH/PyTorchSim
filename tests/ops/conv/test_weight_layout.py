"""An inference graph's convolution weights (inductor/weight_layout.py) against the CPU: copied in the order their
kernel reads at the first call and not at the next, again after a write no version records, no kernel turning them; and
the weights it leaves alone: one another op reads too, and a training graph's."""
import copy
import os
import sys

import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result


class Tied(torch.nn.Module):
    """A convolution whose weights the graph also sums, a sum an output channel."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(16, 16, 3, padding=1, bias=False)

    def forward(self, x):
        return self.conv(x) + self.conv.weight.sum((1, 2, 3)).view(1, -1, 1, 1)


class Counted:
    """Within it, `copied` is how many weights were copied and `taken` how many each compiled graph read so."""

    def __enter__(self):
        from pytorchsim.frontend.inductor import weight_layout
        self.module, self.get, self.held = weight_layout, weight_layout._get_weights, weight_layout._COPIES
        self.taken, self.copied = [], 0
        outer = self

        class Copies(type(self.held)):
            def __setitem__(self, weight, value):
                outer.copied += 1
                super().__setitem__(weight, value)

        weight_layout._COPIES = Copies()
        weight_layout._get_weights = lambda *a: self.taken.append(self.get(*a)) or self.taken[-1]
        return self

    def __exit__(self, *_):
        self.module._get_weights, self.module._COPIES = self.get, self.held


def check(name, got, want):
    check_result(name, torch.tensor([got]), torch.tensor([want]))


def close(name, model, reference, x, device):
    got = model(x.to(torch.bfloat16).to(device)).detach().cpu().float()
    check_result(name, got, reference(x.to(torch.bfloat16).float()).detach(), rtol=2e-2, atol=2e-2)


def compiled(module, device):
    torch._dynamo.reset()
    ref = copy.deepcopy(module.to(torch.bfloat16)).float()
    module = module.to(device)
    return module, ref, torch.compile(module, dynamic=False)


def test_copied_once(device):
    torch.manual_seed(0)
    conv = torch.nn.Conv2d
    net = torch.nn.Sequential(conv(3, 64, 7, stride=2, padding=3, bias=False), torch.nn.ReLU(),
                              conv(64, 64, 3, padding=1), torch.nn.ReLU(), conv(64, 128, 1)).eval()
    with torch.no_grad(), Counted() as counted:
        module, ref, model = compiled(net, device)
        x = torch.randn(1, 3, 28, 28)
        close("contiguous weights", model, ref, x, device)
        check("contiguous weights: all three taken", [len(t) for t in counted.taken], [3])
        close("contiguous weights, second call", model, ref, x + 1, device)
        check("contiguous weights: copied at the first call", counted.copied, 3)
        module[2].weight.data.mul_(-1)
        ref[2].weight.data.mul_(-1)
        close("weights written through .data", model, ref, x, device)
        check("weights written through .data: one copied again", counted.copied, 4)
        check("the module's own weights stay contiguous", module[2].weight.is_contiguous(), True)


def test_each_in_its_kernels_order(device):
    from pytorchsim.frontend.inductor.weight_layout import OUTPUTS_LAST
    torch.manual_seed(0)
    conv, channels_last = torch.nn.Conv2d, (3, 0, 2, 1)
    net = torch.nn.Sequential(conv(16, 64, 3, padding=1, bias=False), torch.nn.ReLU(),
                              conv(64, 64, 3, padding=1, groups=8, bias=False)).eval()
    with torch.no_grad(), Counted() as counted:
        _, ref, model = compiled(net, device)
        close("a convolution and one in groups", model, ref, torch.randn(1, 16, 14, 14), device)
    check("a convolution and one in groups: their orders", [list(t.values()) for t in counted.taken],
          [[OUTPUTS_LAST, channels_last]])


def test_left_alone(device):
    torch.manual_seed(0)
    with torch.no_grad():
        with Counted() as counted:
            _, ref, model = compiled(Tied().eval(), device)
            close("weights another op reads", model, ref, torch.randn(1, 16, 14, 14), device)
            check("weights another op reads: none taken", (sum(map(len, counted.taken)), counted.copied), (0, 0))


def test_training_graph(device):
    torch.manual_seed(0)
    with Counted() as counted:
        module, ref, model = compiled(torch.nn.Conv2d(64, 64, 3, padding=1, bias=False), device)
        x = torch.randn(1, 64, 14, 14)
        close("a training graph", model, ref, x, device)
        check("a training graph: none taken", (sum(map(len, counted.taken)), counted.copied), (0, 0))


if __name__ == "__main__":
    npu = torch.device("npu:0")
    test_copied_once(npu)
    test_each_in_its_kernels_order(npu)
    test_left_alone(npu)
    test_training_graph(npu)
