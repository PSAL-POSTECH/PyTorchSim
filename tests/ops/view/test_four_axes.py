"""A loop over four dimensions that no two of can be joined is a kernel of a tile axis for each, values as the CPU's."""
import os
import sys
import torch
from torch._inductor.utils import run_and_get_code
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result


def _compiled(device, name, program, x):
    """The code of `program` compiled, its result on `x` being the CPU's."""
    got, (code, *_) = run_and_get_code(torch.compile(program, dynamic=False), x.to(device))
    check_result(name, got.float(), program(x).float(), rtol=1e-2, atol=1e-2)
    return code


def test_four_axes(device):
    """An op on a tensor turned in all four of its dimensions."""
    for sizes in (6, 40, 24, 136), (3, 9, 130, 17):
        code = _compiled(device, f"four axes {sizes}", lambda x: x.permute(3, 1, 0, 2).contiguous() + 1,
                         torch.randn(*sizes).bfloat16())
        assert "WBLOCK" in code, sizes


def test_joined_axes(device):
    """One that goes over them in a row has fewer."""
    code = _compiled(device, "one axis", lambda x: x + 1,
                     torch.randn(6, 40, 24, 136).bfloat16())
    assert "WBLOCK" not in code


if __name__ == "__main__":
    device = torch.device("npu:0")
    test_four_axes(device)
    test_joined_axes(device)
