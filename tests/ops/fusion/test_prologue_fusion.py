import os
import sys

import torch
from torch._dynamo.utils import counters
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

def mxu_ref(mm, prologue, prologue_args, other, prologue_is_rhs=False):
    # The device's precision: each op of the prologue rounded to bf16, then the matmul with f32 accumulation.
    p = prologue(*prologue_args).float()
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

def test_operand_of_several_matmuls(device):
    """A norm two matmuls read is computed in both, and the product of the two in the kernel of one of them, not in the
    third matmul, which reads it. A sum two matmuls read, of two tensors as large as itself, is computed once, outside them."""
    def layer(x, scale, a, b, c):
        norm = x * scale
        out = torch.matmul(torch.nn.functional.silu(torch.matmul(norm, a)) * torch.matmul(norm, b), c)
        total = x + out
        return torch.matmul(total, a) * torch.matmul(total, b)
    torch.manual_seed(0)
    sizes = ((256, 128), (256, 1), (128, 128), (128, 128), (128, 128))
    inputs = [torch.randn(n, dtype=torch.bfloat16) * 0.1 for n in sizes]
    counters["inductor"].pop("npu_dot_operands", None)
    res = torch.compile(dynamic=False)(layer)(*(x.to(device=device) for x in inputs))
    copied = counters["inductor"]["npu_dot_operands"]
    assert copied == 2, f"{copied} operands are computed in the matmuls, not 2"
    check_result("Operand of Several Matmuls", res, layer(*(x.float() for x in inputs)), rtol=5e-2, atol=5e-2)

def test_matmuls_of_the_parts_of_a_split(device):
    """A product split in two, each part read by a matmul: the split is a list of tensors, not a view of all of one."""
    def layer(x, scale, a, b):
        left, right = (x * scale).split([128, 256], dim=1)
        return torch.matmul(left, a) * torch.matmul(right, b)
    torch.manual_seed(0)
    inputs = [torch.randn(n, dtype=torch.bfloat16) * 0.1 for n in ((256, 384), (256, 1), (128, 128), (256, 128))]
    res = torch.compile(dynamic=False)(layer)(*(x.to(device=device) for x in inputs))
    check_result("Matmuls of the Parts of a Split", res, layer(*(x.float() for x in inputs)), rtol=5e-2, atol=5e-2)

def test_ops_between_two_matmuls(device):
    """What is between two matmuls, the first one's bias included, is computed in the second, from fp32 sums."""
    def layer(x, a, b, c, d):
        return torch.addmm(d, torch.nn.functional.gelu(torch.addmm(b, x, a), approximate="tanh"), c)
    torch.manual_seed(0)
    inputs = [torch.randn(n, dtype=torch.bfloat16) * 0.1 for n in ((256, 128), (128, 512), (512,), (512, 128), (128,))]
    counters["inductor"].pop("npu_products_as_summed", None)
    res = torch.compile(dynamic=False)(layer)(*(x.to(device=device) for x in inputs))
    left = counters["inductor"]["npu_products_as_summed"]
    assert left == 1, f"{left} products are left as summed, not 1"
    check_result("Ops Between Two Matmuls", res, layer(*(x.float() for x in inputs)), rtol=5e-2, atol=5e-2)

def test_product_viewed_as_its_factor(device):
    """A product a matmul reads in rows of chunks, its factor read in the same by the matmul, by others, or by none."""
    chunks = lambda x: x.reshape(128, 64, x.shape[-1])
    beside = lambda k, b, c: chunks(k) @ chunks(k * b).transpose(1, 2)
    turned = lambda k, b, c: (c.transpose(1, 2) @ chunks(k * b), chunks(k) @ c.transpose(1, 2))
    alone = lambda k, b, c: c.transpose(1, 2) @ chunks(k * b)
    torch.manual_seed(0)
    inputs = [torch.randn(n, dtype=torch.bfloat16) * 0.1 for n in ((8, 1024, 128), (8, 1024, 1), (128, 64, 128))]
    for layer in (beside, turned, alone):
        res = torch.compile(dynamic=False)(layer)(*(x.to(device=device) for x in inputs))
        want = layer(*(x.float() for x in inputs))
        res, want = (x[0] if isinstance(x, tuple) else x for x in (res, want))
        check_result("Product Viewed as Its Factor", res, want, rtol=5e-2, atol=5e-2)

if __name__ == "__main__":
    device = torch.device("npu:0")
    test_operand_of_several_matmuls(device)
    test_elem_broadcast_fusion(device)
    test_elem_fusion(device)
    test_elem_bmm_input_fusion(device, batch_size=4, m=512, n=512, k=64)
    test_elem_bmm_weight_fusion(device, batch_size=12, m=512, n=512, k=64)
