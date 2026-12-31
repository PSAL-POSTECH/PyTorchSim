import os
import sys
import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

def test_BMM(device, batch_size=1, m=32, n=16, k=64):
    def bmm(a, b):
        return torch.bmm(a, b.transpose(1, 2))
    torch.manual_seed(0)
    a = torch.randn(batch_size, m, k, dtype=torch.bfloat16).to(device=device)
    b = torch.randn(batch_size, n, k, dtype=torch.bfloat16).to(device=device)
    opt_fn = torch.compile(dynamic=False)(bmm)
    res = opt_fn(a, b)
    out = bmm(a.cpu(), b.cpu())
    check_result("BMM Forward", res, out, rtol=5e-2, atol=5e-2)

def test_addBMM(device, batch_size=1, m=32, n=16, k=64, bias_rank=1):#TODO: Fusion should be implemented for this test
    def bmm(a, b, bias):
        return torch.bmm(a, b.transpose(1, 2)) + bias
    torch.manual_seed(0)
    a = torch.randn(batch_size, m, k, dtype=torch.bfloat16).to(device=device)
    b = torch.randn(batch_size, n, k, dtype=torch.bfloat16).to(device=device)
    bias = torch.randn(batch_size, n, dtype=torch.bfloat16) if bias_rank == 1 else torch.randn(batch_size, m, n, dtype=torch.bfloat16)
    bias = bias.to(device=device)
    opt_fn = torch.compile(dynamic=False)(bmm)
    res = opt_fn(a, b, bias)
    out = bmm(a.cpu(), b.cpu(), bias.cpu())
    check_result("BMM Forward", res, out, rtol=5e-2, atol=5e-2)

def test_batched_BMM(device, dtype, batch_size, m, n, k, expand=False):
    """Products subtracted from part of a tensor, and one operand by itself transposed."""
    def bmm(a, b, x):
        x = x.clone()
        x[:, m:2 * m] -= torch.bmm(a.expand(batch_size, m, k), b)
        return x, torch.bmm(b.transpose(1, 2), b) * 2
    torch.manual_seed(0)
    randn = lambda *size: torch.randn(size, dtype=torch.bfloat16).to(dtype)
    a, b, x = randn(1 if expand else batch_size, m, k), randn(batch_size, k, n), randn(batch_size, 3 * m, n)
    res = torch.compile(dynamic=False)(bmm)(a.to(device), b.to(device), x.to(device))
    for name, got, want in zip(("Subtracted", "Transposed"), res, bmm(a, b, x)):
        check_result(f"Batched BMM {name}", got, want, rtol=5e-2, atol=5e-2)

if __name__ == "__main__":
    device = torch.device("npu:0")
    test_BMM(device)
    test_BMM(device, 2, 256, 128, 256)
    test_BMM(device, 2, 128, 256, 256)
    test_BMM(device, 2, 256, 256, 128)
    test_BMM(device, 4, 256, 256, 256)
    test_BMM(device, 12, 512, 512, 64)
    test_BMM(device, 16, 512, 512, 64)
    test_batched_BMM(device, torch.float32, 32, 64, 128, 64)
    test_batched_BMM(device, torch.float32, 13, 30, 50, 70)
    test_batched_BMM(device, torch.bfloat16, 13, 64, 128, 128, expand=True)
    test_batched_BMM(device, torch.float32, 600, 64, 64, 128)
