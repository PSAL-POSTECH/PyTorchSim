import os
import sys
import torch
import torch._dynamo
import torch.utils.cpp_extension
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

def test_matmul_reduce(device, M=512, N=512, K=512):
    def matmul_fused(a, b):
        result = torch.matmul(a, b)
        return result, result.max(dim=-2).values
    torch.manual_seed(0)
    input = torch.randn(M, K, dtype=torch.bfloat16)
    weight = torch.randn(K, N, dtype=torch.bfloat16)
    #input = torch.arange(1, M * K + 1, dtype=torch.bfloat16).reshape(M, K).to(dtype=torch.bfloat16)
    #weight = torch.eye(K, dtype=torch.bfloat16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    x2 = input.to("cpu", torch.float64)
    w2 = weight.to("cpu", torch.float64)
    opt_fn = torch.compile(dynamic=False)(matmul_fused)
    res = opt_fn(x1, w1)
    y = [t.float() for t in matmul_fused(x2, w2)]
    check_result("Matmul Reduction Fusion activation", res[0], y[0], rtol=5e-2, atol=5e-2)
    check_result("Matmul Reduction Fusion reduction", res[1], y[1], rtol=5e-2, atol=5e-2)

def test_matmul_reduce_last_dim(device, M=256, N=96, K=96):
    """Each row of the matmul's output folded in the matmul's kernel, whose tile holds whole rows."""
    def matmul_fused(a, b):
        result = torch.matmul(a, b)
        return result - result.mean(dim=-1, keepdim=True)
    torch.manual_seed(0)
    input = torch.randn(M, K, dtype=torch.bfloat16)
    weight = torch.randn(K, N, dtype=torch.bfloat16)
    opt_fn = torch.compile(dynamic=False)(matmul_fused)
    res = opt_fn(input.to(device=device), weight.to(device=device))
    y = matmul_fused(input.to("cpu", torch.float64), weight.to("cpu", torch.float64)).float()
    check_result("Matmul reduce over contiguous axis", res, y, rtol=5e-2, atol=5e-2)

def test_matmul_residual_row_mean_square(device, M=1024, N=3584, K=1024):
    """A row of 3584 in one tile of 4096: the elements past the row's end are not counted."""
    def matmul_fused(a, b, r):
        result = torch.matmul(a, b) + r
        return result, result.float().pow(2).mean(dim=-1, keepdim=True)
    torch.manual_seed(0)
    inputs = [torch.randn(*s, dtype=torch.bfloat16) / 8 for s in ((M, K), (K, N), (M, N))]
    res = torch.compile(dynamic=False)(matmul_fused)(*[t.to(device=device) for t in inputs])
    y = matmul_fused(*inputs)
    check_result("Matmul+residual activation", res[0], y[0].float(), rtol=5e-2, atol=5e-2)
    check_result("Matmul+residual row mean square", res[1], y[1], rtol=5e-2, atol=5e-2)

def test_matmul_group_mean_square(device, M=256, N=1024, K=512, G=128):
    """Each part of G elements of a row folded in the matmul's kernel."""
    def matmul_fused(a, b):
        result = torch.matmul(a, b).view(M, N // G, G)
        return result, result.float().pow(2).mean(dim=-1, keepdim=True)
    torch.manual_seed(0)
    inputs = [torch.randn(*s, dtype=torch.bfloat16) / 8 for s in ((M, K), (K, N))]
    res = torch.compile(dynamic=False)(matmul_fused)(*[t.to(device=device) for t in inputs])
    y = matmul_fused(*inputs)
    check_result("Matmul in groups activation", res[0], y[0].float(), rtol=5e-2, atol=5e-2)
    check_result("Matmul in groups mean square", res[1], y[1], rtol=5e-2, atol=5e-2)

def test_matmul_var_mean(device, size=512):
    def matmul_fused(a, b, c):
        result = torch.matmul(a, b.T)
        var, mean = torch.var_mean(result, dim=-2)
        return result, var, mean
    torch.manual_seed(0)
    N = size
    input = torch.randn(1024, 768, dtype=torch.bfloat16)
    weight = torch.randn(512, 768, dtype=torch.bfloat16)
    #input = torch.arange(1, N * N + 1, dtype=torch.bfloat16).reshape(N, N).to(dtype=torch.bfloat16)
    #weight = torch.eye(N, dtype=torch.bfloat16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    x2 = input.to("cpu", torch.float64)
    w2 = weight.to("cpu", torch.float64)
    c = 7
    opt_fn = torch.compile(dynamic=False)(matmul_fused)
    res = opt_fn(x1, w1, c)
    y = [t.float() for t in matmul_fused(x2, w2, c)]
    check_result("Matmul var_mean Fusion activation", res[0], y[0], rtol=5e-2, atol=5e-2)
    check_result("Matmul var_mean Fusion reduction", res[1], y[1], rtol=5e-2, atol=5e-2)
    check_result("Matmul var_mean Fusion reduction", res[2], y[2], rtol=5e-2, atol=5e-2)

def test_matmul_add_var_mean(device, M=768, N=512, K=3072):
    def matmul_fused(a, b, c, d):
        result = torch.matmul(a, b.T) + c.T
        var, mean = torch.var_mean(result + d, dim=-2)
        return result, var, mean
    torch.manual_seed(0)
    input = torch.randn(M, K, dtype=torch.bfloat16)
    weight = torch.randn(N, K, dtype=torch.bfloat16)
    bias = torch.zeros(N, M, dtype=torch.bfloat16)
    residual = torch.randn(M,N, dtype=torch.bfloat16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    b1 = bias.to(device=device)
    r1 = residual.to(device=device)
    x2 = input.to("cpu", torch.float64)
    w2 = weight.to("cpu", torch.float64)
    b2 = bias.to("cpu", torch.float64)
    r2 = residual.to("cpu", torch.float64)
    opt_fn = torch.compile(dynamic=False)(matmul_fused)
    res = opt_fn(x1, w1, b1, r1)
    y = [t.float() for t in matmul_fused(x2, w2, b2, r2)]
    check_result("Matmul+residual+var_mean Fusion activation", res[0], y[0], rtol=5e-2, atol=5e-2)
    check_result("Matmul+residual+var_mean Fusion reduction", res[1], y[1], rtol=5e-2, atol=5e-2)
    check_result("Matmul+residual+var_mean Fusion reduction", res[2], y[2], rtol=5e-2, atol=5e-2)

if __name__ == "__main__":
    device = torch.device("npu:0")
    test_matmul_reduce(device, 3072, 512, 768)
    test_matmul_reduce_last_dim(device)
    test_matmul_residual_row_mean_square(device)
    test_matmul_group_mean_square(device)
    test_matmul_var_mean(device)
    test_matmul_add_var_mean(device)
