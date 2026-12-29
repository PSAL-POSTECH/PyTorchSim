import os
import sys
import torch
import torch._dynamo
import torch.utils.cpp_extension
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result, f32_reference

def test_LayerNorm(device, size=(64, 64), dtype=torch.float32):
    torch.manual_seed(0)
    input = torch.randn(size, dtype=dtype)
    x1 = input.to(device=device)
    x2 = input.to("cpu")
    model = torch.nn.LayerNorm(size[-1], dtype=dtype)
    cpu_model = f32_reference(model)
    model.to(device=device)
    opt_fn = torch.compile(dynamic=False)(model)
    y = opt_fn(x1)
    cpu_y = cpu_model(x2.float())
    tol = 5e-2 if dtype == torch.bfloat16 else 1e-4
    check_result("LayerNorm Forward", y, cpu_y, rtol=tol, atol=tol)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run LayerNorm test with dynamic shape")
    parser.add_argument('--shape', type=str, help="Shape of the tensor in the format (batch_size, features)", default="(512,768)")
    args = parser.parse_args()
    shape = tuple(map(int, args.shape.strip('()').split(',')))

    device = torch.device("npu:0")
    with torch.no_grad():
        #test_LayerNorm(device)
        test_LayerNorm(device, shape)
        test_LayerNorm(device, (256, 768), torch.bfloat16)
