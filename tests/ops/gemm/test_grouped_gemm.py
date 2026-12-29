import os
import sys
import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

def test_grouped_gemm(device, experts=8, tokens=64, topk=2, input_size=256, output_size=128):
    """The products of MoE experts: each token's topk copies, sorted by expert, times its expert's weight."""
    def grouped_gemm(x, w, offs):
        return torch.nn.functional.grouped_mm(x, w, offs=offs)
    torch.manual_seed(0)
    routing = torch.rand(tokens, experts).topk(topk).indices
    offs = torch.bincount(routing.flatten(), minlength=experts).cumsum(0).to(torch.int32)
    x = torch.randn(tokens * topk, input_size, dtype=torch.bfloat16)
    w = torch.randn(experts, input_size, output_size, dtype=torch.bfloat16) / input_size ** 0.5
    opt_fn = torch.compile(dynamic=False)(grouped_gemm)
    res = opt_fn(x.to(device=device), w.to(device=device), offs.to(device=device))
    y = grouped_gemm(x.float(), w.float(), offs)
    check_result("Grouped GEMM", res, y, rtol=5e-2, atol=5e-2)

if __name__ == "__main__":
    device = torch.device("npu:0")
    test_grouped_gemm(device)
