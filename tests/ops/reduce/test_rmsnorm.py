import os
import sys
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result, f32_reference

def test_RMSNorm(device, size=(256, 4096)):
    torch.manual_seed(0)
    input = torch.randn(size, dtype=torch.bfloat16)
    model = Qwen3RMSNorm(size[-1], eps=1e-6).to(torch.bfloat16)
    cpu_model = f32_reference(model)
    model.to(device=device)
    opt_fn = torch.compile(dynamic=False)(model)
    y = opt_fn(input.to(device=device))
    cpu_y = cpu_model(input.float())
    check_result("RMSNorm Forward", y, cpu_y, rtol=5e-2, atol=5e-2)

if __name__ == "__main__":
    device = torch.device("npu:0")
    with torch.no_grad():
        test_RMSNorm(device)
