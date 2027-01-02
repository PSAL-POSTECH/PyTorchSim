import os
import sys
import torch
from torch._dynamo.utils import counters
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

def test_repeated_operand(device, batch_size=4, m=1024, k=512, n=32):
    """One operand is a result kept on chip that a matmul reads as it is and the other repeated along its batch."""
    def products(a, w, b):
        x = a + torch.mm(a, w)
        y = x.float()
        x = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-5)).type_as(x)
        return torch.mm(x, w), torch.bmm(x.repeat(batch_size, 1).view(batch_size, m, k), b)
    torch.manual_seed(0)
    inputs = [torch.randn(size, dtype=torch.bfloat16) * 0.1 for size in ((m, k), (k, k), (batch_size, k, n))]
    res = torch.compile(dynamic=False)(products)(*(x.to(device) for x in inputs))
    for name, got, want in zip(("an", "a Repeated"), res, products(*inputs)):
        check_result(f"BMM of {name} Operand", got, want, rtol=5e-2, atol=5e-2)

def test_rounded_results(device, batch_size=8, n=64):
    """fp32 results: one read by products alone, one moved into parts of a tensor that products read, one read besides.
    The reference rounds what its products read, which these sums of large terms of either sign show in their digits."""
    def products(a, w, x, bmm=torch.bmm):
        w = w.float()
        made = bmm(a.float(), w)
        scaled = (made.sort(-1).values * 0.01).sort(-1).values
        parts = torch.zeros(batch_size, 2 * n, n, device=a.device)
        parts[:, :n] = (scaled - x[:, :n]).cumsum(-1)
        parts[:, n:] = bmm(scaled, w)
        return bmm(parts, w), bmm(scaled.transpose(1, 2), scaled), parts.to(torch.bfloat16), made
    torch.manual_seed(0)
    randn = lambda *size: torch.randn(size, dtype=torch.bfloat16)
    inputs = randn(batch_size, n, n), randn(batch_size, n, n), randn(batch_size, 2 * n, n).float()
    rounded = lambda a, b: torch.bmm(a.to(torch.bfloat16).float(), b.to(torch.bfloat16).float())
    counters.clear()
    res = torch.compile(dynamic=False)(products)(*(x.to(device) for x in inputs))
    assert counters["inductor"]["npu_rounded_results"], "No fp32 result was made in bf16"
    for name, got, want in zip(("Parts", "Transposed", "Joined", "Kept"), res, products(*inputs, rounded)):
        check_result(f"BMM of Rounded Results {name}", got, want, rtol=5e-2, atol=5e-2)

def test_zeros_operand(device, batch_size=8, n=64):
    """A product with zeros that nothing else reads, which its kernel makes itself."""
    def product(a, x):
        return x - torch.bmm(a, torch.zeros_like(a))
    torch.manual_seed(0)
    a, x = torch.randn(batch_size, n, n), torch.randn(batch_size, n, n)
    res = torch.compile(dynamic=False)(product)(a.to(device), x.to(device))
    check_result("BMM with Zeros", res, product(a, x))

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
    test_repeated_operand(device)
    test_rounded_results(device)
    test_zeros_operand(device)
