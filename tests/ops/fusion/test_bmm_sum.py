"""The sum over the batch of a product, one operand computed in its kernel, against the CPU's."""
import os
import sys
import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result


def test_bmm_sum(device, batch, m, n, k, gated=False, read=False):
    def summed(a, b):
        if gated:
            gate, up = a.chunk(2, dim=-1)
            a = torch.nn.functional.silu(gate) * up
        made = torch.bmm(a, b)
        return (made.sum(0), made) if read else made.sum(0)
    torch.manual_seed(0)
    a = torch.randn(batch, m, k * (2 if gated else 1), dtype=torch.bfloat16) / 8
    b = torch.randn(batch, k, n, dtype=torch.bfloat16) / 8
    got, want = torch.compile(dynamic=False)(summed)(a.to(device), b.to(device)), summed(a.float(), b.float())
    for x, y in zip(got, want) if read else [(got, want)]:
        check_result(f"Sum of {batch} Products", x, y.bfloat16(), rtol=5e-2, atol=5e-2)


if __name__ == "__main__":
    device = torch.device("npu:0")
    test_bmm_sum(device, 4, 256, 512, 128)
    test_bmm_sum(device, 3, 200, 640, 300)
    test_bmm_sum(device, 8, 1024, 1280, 256, gated=True)
    test_bmm_sum(device, 4, 256, 512, 128, read=True)
