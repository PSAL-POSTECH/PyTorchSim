import os
import sys
import torch
import torch._inductor.config
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result, f32

def test_addmm_residual(device, input_size=128, hidden_size=128, output_size=128):
    def addmm_residual(a, b, c, d):
        return torch.addmm(a, b, c) + d
    torch.manual_seed(0)
    input = torch.randn(input_size, hidden_size, dtype=torch.bfloat16)
    weight = torch.randn(hidden_size, output_size, dtype=torch.bfloat16)
    bias = torch.randn(input_size, output_size, dtype=torch.bfloat16)
    residual = torch.randn(input_size, output_size, dtype=torch.bfloat16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    b1 = bias.to(device=device)
    r1 = residual.to(device=device)
    x2 = input.to("cpu")
    w2 = weight.to("cpu")
    b2 = bias.to("cpu")
    r2 = residual.to("cpu")
    opt_fn = torch.compile(dynamic=False)(addmm_residual)
    res = opt_fn(b1, x1, w1, r1)
    y = addmm_residual(*f32((b2, x2, w2, r2)))
    check_result("Addmm + Residual Fusion Forward", res, y, rtol=5e-2, atol=5e-2)

def test_matmul_residual_and_reduction(device, rows=256, columns=128):
    """A sum behind a matmul, read by a reduction and by what scales it: both it and the
    reduction are computed in the matmul's kernel, once."""
    def layer(x, w):
        out = (torch.matmul(x, w) + x).float()
        return out * out.square().mean(-1, keepdim=True).rsqrt()
    torch.manual_seed(0)
    x, w = (torch.randn(n, dtype=torch.bfloat16) for n in ((1, rows, columns), (columns, columns)))
    fused = []

    def look(nodes):
        fused.extend(len(n.get_nodes()) for n in nodes if n.is_template())
        return nodes
    with torch._inductor.config.patch(_post_fusion_custom_pass=look):
        res = torch.compile(dynamic=False)(layer)(x.to(device=device), w.to(device=device))
    assert fused == [3], f"the matmuls' kernels hold {fused} nodes, not [3]"
    check_result("Matmul + Residual, scaled by its Reduction", res, layer(x.float(), w.float()), rtol=5e-2, atol=5e-2)

if __name__ == "__main__":
    device = torch.device("npu:0")
    test_addmm_residual(device, 32, 32, 32)
    test_addmm_residual(device, 128, 128, 128)
    test_addmm_residual(device, 512, 512, 512)
    test_addmm_residual(device, 129, 61, 56)
    test_matmul_residual_and_reduction(device)
