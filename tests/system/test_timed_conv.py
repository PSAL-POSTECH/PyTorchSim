"""Convolutions and a max pool in timing mode, which the route's sweep (functional mode) does not run: a stem of several
programs an image, whose tile graph the compiler must build, and a block it holds in one. Breaks when a template of
npu's is picked for a timed run that the compiler has no tile graph for, or the values change."""
import copy
import os
import sys

sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))
os.environ["TORCHSIM_TIMING_MODE"] = "1"

import torch  # noqa: E402
from torch.nn import BatchNorm2d, Conv2d, MaxPool2d, ReLU, Sequential  # noqa: E402

CASES = {
    "stem of 224 x 224": ((1, 3, 224, 224), lambda: (Conv2d(3, 32, 3, stride=2, padding=1, bias=False), BatchNorm2d(32),
                                                     ReLU(), MaxPool2d(3, 2, 1))),
    "3x3 of 14 x 14": ((1, 64, 14, 14), lambda: (Conv2d(64, 64, 3, padding=1, bias=False), ReLU())),
    "few channels, no padding": ((1, 12, 115, 115), lambda: (Conv2d(12, 64, 4, bias=False), ReLU())),
}


def test_timed(shape, modules):
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = Sequential(*modules()).eval().to(torch.bfloat16)
    x = torch.randn(shape).to(torch.bfloat16)
    with torch.no_grad():
        want = copy.deepcopy(model).float()(x.float())
        model = model.to("npu:0", memory_format=torch.channels_last)
        with torch.npu.TOGSimulator() as sim:
            got = torch.compile(model, dynamic=False)(x.to("npu:0", memory_format=torch.channels_last)).cpu().float()
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
    assert "LAUNCH_KERNEL" in sim.trace_log, sim.trace_log


if __name__ == "__main__":
    for name, case in CASES.items():
        test_timed(*case)
        print(f"PASS {name}")
