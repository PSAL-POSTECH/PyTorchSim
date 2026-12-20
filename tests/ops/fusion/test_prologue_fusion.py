import os
import sys
import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

def mxu_ref(mm, prologue, prologue_args, other, prologue_is_rhs=False):
    # The matrix unit's precision: the prologue in f32, rounded once to bf16, then the matmul with f32 accumulation.
    p = prologue(*[x.float() for x in prologue_args]).bfloat16().float()
    return mm(other.float(), p) if prologue_is_rhs else mm(p, other.float())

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
    opt_fn = torch.compile(dynamic=False)(matmul_fused)
    res = opt_fn(x1, w1, c1)
    y = mxu_ref(torch.matmul, lambda a, c: c * a, (input, c), weight)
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
    opt_fn = torch.compile(dynamic=False)(matmul_fused)
    res = opt_fn(x1, w1, c1)
    y = mxu_ref(torch.matmul, lambda a, c: c * a, (input, c), weight)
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
    out = mxu_ref(torch.bmm, lambda d, b, c: (d + b) * c, (d.cpu(), b.cpu(), c.cpu()), a.cpu(), prologue_is_rhs=True)
    print(torch.max(torch.abs(res.cpu().float() - out)))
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
    out = mxu_ref(torch.bmm, lambda a, b, c: (a + b) * c, (a.cpu(), b.cpu(), c.cpu()), d.cpu())
    print(torch.max(torch.abs(res.cpu().float() - out)))
    check_result("BMM Element-wise Fusion Forward", res, out, rtol=5e-2, atol=5e-2)

if __name__ == "__main__":
    device = torch.device("npu:0")
    test_elem_broadcast_fusion(device)
    test_elem_fusion(device)
    test_elem_bmm_input_fusion(device, batch_size=4, m=512, n=512, k=64)
    test_elem_bmm_weight_fusion(device, batch_size=12, m=512, n=512, k=64)