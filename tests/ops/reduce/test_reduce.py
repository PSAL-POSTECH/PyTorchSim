import os
import sys
import torch
import torch._dynamo
import torch.utils.cpp_extension
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

def test_reduce_sum(device, size, dim, keepdim=False):
    def reduce_sum(a, b, dim, keepdim):
        return torch.sum(a + b, axis=dim, keepdim=keepdim)
    x = torch.randn(size).to(device=device)
    y = torch.randn(size).to(device=device)
    opt_fn = torch.compile(dynamic=False)(reduce_sum)
    res = opt_fn(x, y, dim, keepdim)
    out = reduce_sum(x.cpu(), y.cpu(), dim, keepdim)
    check_result("ReduceSum", res, out)

def test_reduce_sum2(device, size, dim=-1, keepdim=False):
    def reduce_sum(a, dim, keepdim):
        return torch.sum(a, axis=dim, keepdim=keepdim)
    x = torch.randn(size).to(device=device)
    opt_fn = torch.compile(dynamic=False)(reduce_sum)
    res = opt_fn(x, dim, keepdim)
    out = reduce_sum(x.cpu(), dim, keepdim)
    check_result("ReduceMax", res, out)

def test_sum(device, size=(256, 256)):
    def full_sum(a):
        return a.sum(dtype=torch.float32)
    torch.manual_seed(0)
    x = torch.randn(size, dtype=torch.bfloat16) + 0.5
    opt_fn = torch.compile(dynamic=False)(full_sum)
    res = opt_fn(x.to(device=device))
    out = full_sum(x)
    check_result("Sum", res, out, rtol=1e-3)

def test_reduce_gather_bias(device, NW=4, H=3, Q=32, K=32, T=64):
    """A reduction fused with an INDIRECT gather bias, as in SwinV2 cosine-window
    attention: score[w,h,q,k] + table[idx[q,k], h] -> amax over the key axis. The gather
    blocks the head*query dim-merge, so the reduction tile stays 4-D. The reduction axis
    must be hoisted to the outermost in-lane position; the 4-D reduction tile path used to
    skip that reorder and reduce a batch axis (head) instead of the key axis, so head 0's
    max picked up head 1's values (needs H>=2 and NW>=2 to expose the head bleed)."""
    def fn(score, idx, table):
        bias = table[idx.reshape(-1)].reshape(Q, K, H).permute(2, 0, 1).unsqueeze(0)
        return (score + bias).amax(dim=-1)
    torch.manual_seed(0)
    score = torch.randn(NW, H, Q, K).to(device=device)
    idx = torch.randint(0, T, (Q, K)).to(device=device)
    table = torch.randn(T, H).to(device=device)
    res = torch.compile(dynamic=False)(fn)(score, idx, table)
    out = fn(score.cpu(), idx.cpu(), table.cpu())
    check_result("ReduceGatherBias", res, out)

def test_reduce_joined(device):
    """A reduction of what a cat joins is one of each part, also through a view and beside another reader. A softmax's
    maximum is none: it is a row_max, as XLA has a reduce-window."""
    def fn(a, b):
        joined = torch.cat([a + 1, b * 2], 1)
        shifted = joined.unsqueeze(1)
        return joined.amax(1), shifted.sum((0, 2), keepdim=True), joined.amin((1, 2)), torch.softmax(joined, 1)
    torch.manual_seed(0)
    a, b = torch.randn(2, 3, 256), torch.randn(2, 13, 256)
    before = torch._dynamo.utils.counters["inductor"]["npu_reduced_parts"]
    out = torch.compile(dynamic=False)(fn)(a.to(device), b.to(device))
    for name, x, expected in zip(("max", "sum", "min", "softmax"), out, fn(a, b)):
        check_result(f"ReduceJoined {name}", x, expected)
    assert torch._dynamo.utils.counters["inductor"]["npu_reduced_parts"] - before == 3

def test_sum_of_broadcast_by_viewed(device):
    """A sum of a product whose viewed factor has fewer dimensions than the product."""
    def fn(v, w):
        return (v.expand(2, 16, 8, 4) * w.view(8, 4, 16).permute(2, 0, 1)).sum(-3)
    torch.manual_seed(0)
    v, w = torch.randn(8, 4), torch.randn(32, 16)
    torch._dynamo.reset()
    out = torch.compile(dynamic=False)(fn)(v.to(device), w.to(device))
    check_result("SumOfBroadcastByViewed", out, fn(v, w))

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run LayerNorm test with dynamic shape")
    parser.add_argument('--shape', type=str, default="(128,768)")
    args = parser.parse_args()
    shape = tuple(map(int, args.shape.strip('()').split(',')))

    device = torch.device("npu:0")
    test_reduce_sum(device, (29, 47), 1, keepdim=True)
    test_reduce_sum(device, (17, 68), 0, keepdim=True)
    test_reduce_sum(device, (327, 447), 1, keepdim=True)
    test_reduce_sum(device, (327, 447), 0, keepdim=True)
    test_reduce_sum2(device, shape)
    test_sum(device)
    test_reduce_gather_bias(device)
    test_reduce_joined(device)
    test_sum_of_broadcast_by_viewed(device)
