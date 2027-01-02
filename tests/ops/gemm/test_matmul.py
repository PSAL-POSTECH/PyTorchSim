import os
import sys
import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

def test_matmul(device, input_size=128, hidden_size=128, output_size=128):
    def custom_matmul(a, b):
        return torch.matmul(a, b)
    torch.manual_seed(0)
    input = torch.randn(input_size, hidden_size, dtype=torch.bfloat16)
    weight = torch.randn(hidden_size, output_size, dtype=torch.bfloat16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    x2 = input.to("cpu")
    w2 = weight.to("cpu")
    opt_fn = torch.compile(dynamic=False)(custom_matmul)
    res = opt_fn(x1, w1)
    y = custom_matmul(x2, w2)
    check_result("Matmul Forward", res, y, rtol=5e-2, atol=5e-2)

def test_addmm(device, input_size=128, hidden_size=128, output_size=128, bias_rank=1):
    def custom_matmul(bias, a, b):
        return torch.addmm(bias, a, b)
    torch.manual_seed(0)
    input = torch.randn(input_size, hidden_size, dtype=torch.bfloat16)
    weight = torch.randn(hidden_size, output_size, dtype=torch.bfloat16)
    bias = torch.randn(output_size, dtype=torch.bfloat16) if bias_rank == 1 else torch.randn(input_size, output_size, dtype=torch.bfloat16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    b1 = bias.to(device=device)
    x2 = input.to("cpu")
    w2 = weight.to("cpu")
    b2 = bias.to("cpu")
    opt_fn = torch.compile(dynamic=False)(custom_matmul)
    res = opt_fn(b1, x1, w1)
    y = custom_matmul(b2, x2, w2)
    check_result("Addmm Forward", res, y, rtol=5e-2, atol=5e-2)

def test_addmm2(device, input_size=128, hidden_size=128, output_size=128):
    def custom_matmul(bias, a, b):
        return torch.matmul(a, b) #+ bias
    torch.manual_seed(0)
    input = torch.randn(input_size, hidden_size, dtype=torch.bfloat16)
    weight = torch.randn(hidden_size, output_size, dtype=torch.bfloat16)
    bias = torch.randn(input_size, 1, dtype=torch.bfloat16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    b1 = bias.to(device=device)
    x2 = input.to("cpu")
    w2 = weight.to("cpu")
    b2 = bias.to("cpu")
    opt_fn = torch.compile(dynamic=False)(custom_matmul)
    res = opt_fn(b1, x1, w1)
    y = custom_matmul(b2, x2, w2)
    check_result("Addmm2 Forward", res, y, rtol=5e-2, atol=5e-2)

def test_linear(device, input_size=128, hidden_size=128, output_size=128):
    def custom_linear(a, b, bias):
        linear = torch.nn.Linear(hidden_size, output_size)
        linear.weight = torch.nn.Parameter(b)
        linear.bias = torch.nn.Parameter(bias)
        return linear(a)
    torch.manual_seed(0)
    input = torch.randn(input_size, hidden_size, dtype=torch.bfloat16)
    weight = torch.randn(output_size, hidden_size, dtype=torch.bfloat16)
    bias = torch.randn(output_size, dtype=torch.bfloat16)
    x1 = input.to(device=device)
    w1 = weight.to(device=device)
    b1 = bias.to(device=device)
    x2 = input.to("cpu")
    w2 = weight.to("cpu")
    b2 = bias.to("cpu")
    opt_fn = torch.compile(dynamic=False)(custom_linear)
    res = opt_fn(x1, w1, b1)
    y = custom_linear(x2, w2, b2)
    check_result("Linear Forward", res, y, rtol=5e-2, atol=5e-2)

if __name__ == "__main__":
    device = torch.device("npu:0")
    test_matmul(device, 32, 32, 32)
    test_matmul(device, 128, 128, 128)
    test_matmul(device, 256, 256, 256)
    test_matmul(device, 1, 256, 256)
    test_matmul(device, 128, 256, 256)
    test_matmul(device, 128, 63, 56)
    test_addmm(device, 128, 256, 512)
    test_addmm(device, 128, 256, 512, bias_rank=2)
    test_addmm(device, 129, 61, 56)
    test_addmm(device, 1024, 1280, 3840)
    test_addmm2(device, 129, 61, 56)
    test_addmm(device, 129*4, 61*4, 56*4)
    test_addmm2(device, 129*4, 61*4, 56*4)
