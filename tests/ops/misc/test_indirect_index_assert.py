"""A gather's kernel does not check its index, as XLA's does not, and gives the values of an index in range."""
import os
import sys

sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))

import torch  # noqa: E402
from result_check import check_result  # noqa: E402


def _gather(table, index):
    return table[index] * 2.0


def test_in_range_index_gathers(device):
    torch.manual_seed(0)
    table, index = torch.randn(64, 128), torch.randint(0, 64, [32])
    got = torch.compile(dynamic=False)(_gather)(table.to(device), index.to(device))
    check_result("in-range gather", got.cpu(), _gather(table, index))


if __name__ == "__main__":
    device = torch.device("npu:0")
    test_in_range_index_gathers(device)
