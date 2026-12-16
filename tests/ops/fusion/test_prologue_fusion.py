import os
import sys
import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

def test_elem_broadcast_fusion(device):
    def matmul_fused(a, b, c):
        return torch.matmul(c * a, b)
    torch.manual_seed(0)
    input = torch.randn(128, 128, dtype=torch.bfloat16)
    weight = torch.randn(128, 128, dtype=torch.bfloat16)
    c = torch.randn(128, 1, dtype=torch.bfloat16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    c1 = c.to(device=device)
    x2 = input.to("cpu")
    w2 = weight.to("cpu")
    c2 = c.to("cpu")
    opt_fn = torch.compile(dynamic=False)(matmul_fused)
    res = opt_fn(x1, w1, c1)
    y = matmul_fused(x2, w2, c2)
    check_result("Matmul Scalar Fusion Forward", res, y, rtol=5e-2, atol=5e-2)

def test_elem_fusion(device):
    def matmul_fused(a, b, c):
        return torch.matmul(c * a, b)
    torch.manual_seed(0)
    input = torch.randn(128, 128, dtype=torch.bfloat16)
    weight = torch.randn(128, 128, dtype=torch.bfloat16)
    c = torch.randn(128, 128, dtype=torch.bfloat16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    c1 = c.to(device=device)
    x2 = input.to("cpu")
    w2 = weight.to("cpu")
    c2 = c.to("cpu")
    opt_fn = torch.compile(dynamic=False)(matmul_fused)
    res = opt_fn(x1, w1, c1)
    y = matmul_fused(x2, w2, c2)
    check_result("Matmul Element-wise Fusion Forward", res, y, rtol=5e-2, atol=5e-2)

def test_elem_bmm_weight_fusion(device, batch_size=1, m=512, n=512, k=64):
    def bmm(a, b, c, d):
        return torch.bmm(a , (d+b)*c)
    torch.manual_seed(0)
    a = torch.randn(batch_size, m, k, dtype=torch.bfloat16).to(device=device)
    b = torch.randn(batch_size, 1, n, dtype=torch.bfloat16).to(device=device)
    c = torch.randn(batch_size, 1, n, dtype=torch.bfloat16)
    c = c.to(device=device)
    d = torch.randn(batch_size, k, n, dtype=torch.bfloat16).to(device=device)
    opt_fn = torch.compile(dynamic=False)(bmm)
    res = opt_fn(a, b, c, d)
    out = bmm(a.cpu(), b.cpu(), c.cpu(), d.cpu())
    print(torch.max(torch.abs(res.cpu() - out)))
    check_result("BMM Element-wise Fusion Forward", res, out, rtol=5e-2, atol=5e-2)

def test_elem_bmm_input_fusion(device, batch_size=1, m=512, n=512, k=64):
    def bmm(a, b, c, d):
        return torch.bmm((a+b)*c , d)
    torch.manual_seed(0)
    a = torch.randn(batch_size, m, k, dtype=torch.bfloat16).to(device=device)
    b = torch.randn(batch_size, 1, k, dtype=torch.bfloat16).to(device=device)
    c = torch.randn(batch_size, 1, k, dtype=torch.bfloat16)
    c = c.to(device=device)
    d = torch.randn(batch_size, k, n, dtype=torch.bfloat16).to(device=device)
    opt_fn = torch.compile(dynamic=False)(bmm)
    res = opt_fn(a, b, c, d)
    out = bmm(a.cpu(), b.cpu(), c.cpu(), d.cpu())
    print(torch.max(torch.abs(res.cpu() - out)))
    check_result("BMM Element-wise Fusion Forward", res, out, rtol=5e-2, atol=5e-2)

if __name__ == "__main__":
    device = torch.device("npu:0")
    test_elem_broadcast_fusion(device)
    test_elem_fusion(device)
    test_elem_bmm_input_fusion(device, batch_size=4, m=512, n=512, k=64)
    test_elem_bmm_weight_fusion(device, batch_size=12, m=512, n=512, k=64)