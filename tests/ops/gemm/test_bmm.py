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

if __name__ == "__main__":
    device = torch.device("npu:0")
    test_BMM(device)
    test_BMM(device, 2, 256, 128, 256)
    test_BMM(device, 2, 128, 256, 256)
    test_BMM(device, 2, 256, 256, 128)
    test_BMM(device, 4, 256, 256, 256)
    test_BMM(device, 12, 512, 512, 64)
    test_BMM(device, 16, 512, 512, 64)