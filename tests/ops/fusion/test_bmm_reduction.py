import os
import sys
import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

def test_bmm_reduce(device, batch=12, size=512):
    def bmm(a, b):
        result = torch.bmm(a, b.transpose(1,2))
        return result, result.max(dim=1).values
    torch.manual_seed(0)
    N = size
    input = torch.randn(batch, N, 64, dtype=torch.bfloat16)
    weight = torch.randn(batch, N, 64, dtype=torch.bfloat16)
    #input = torch.arange(1, N * N + 1, dtype=torch.bfloat16).reshape(N, N).to(dtype=torch.bfloat16)
    #weight = torch.eye(N, dtype=torch.bfloat16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    x2 = input.to("cpu")
    w2 = weight.to("cpu")
    opt_fn = torch.compile(dynamic=False)(bmm)
    res = opt_fn(x1, w1)
    y = bmm(x2, w2)
    check_result("BMM Reduction Fusion activation", res[0], y[0], rtol=5e-2, atol=5e-2)
    check_result("BMM Reduction Fusion reduction", res[1], y[1], rtol=5e-2, atol=5e-2)

if __name__ == "__main__":
    device = torch.device("npu:0")
    #test_bmm_reduce(device)
    test_bmm_reduce(device, 12, 512)
    test_bmm_reduce(device, 4, 256)
    test_bmm_reduce(device, 6, 768)
    test_bmm_reduce(device, 2, 128)
