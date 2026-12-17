"""torchsim::rpa_decode on the npu against its aten math on the CPU: vLLM TPU's decode step (quantize_kv on the new
K and V, then ragged paged attention v3 writing them into the paged cache and attending over it), the output and the
whole cache after the write, and the route in RPA.calls. Cases: bf16, e4m3, two_blocks, eager; [case ...] or all."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

device = torch.device("npu:0")

CASES = {
    "bf16": ("_rpa_decode_kernel", 2, 256, 16, torch.bfloat16, None, None),
    "e4m3": ("_rpa_decode_kernel", 2, 256, 16, torch.float8_e4m3fn, 0.5, 0.75),
    "two_blocks": ("_rpa_decode_kernel", 1, 16384, 16, torch.float8_e4m3fn, 1.0, 1.0),
    "eager": ("fallback", 2, 256, 16, torch.float8_e4m3fn, 0.5, 0.75),
}
HQ, HKV, D = 32, 8, 128


def _inputs(seqs, kv_len, page, kv, seed=0):
    """q, the new k and v (bf16), the cache with its earlier tokens quantized as the new ones are, lengths and a
    shuffled page table."""
    g = torch.Generator().manual_seed(seed)
    pages = seqs * kv_len // page
    q = torch.randn(seqs, HQ, D, generator=g).to(torch.bfloat16)
    k = torch.randn(seqs, HKV, D, generator=g).to(torch.bfloat16)
    v = torch.randn(seqs, HKV, D, generator=g).to(torch.bfloat16)
    cache = torch.randn(pages, page, 2 * HKV, D, generator=g).to(torch.bfloat16).to(kv)
    lens = torch.full((seqs,), kv_len, dtype=torch.int32)
    table = torch.randperm(pages, generator=g).to(torch.int32)
    return q, k, v, cache, lens, table


def _step(kv, k_scale, v_scale):
    """The step as vLLM TPU runs it: quantize_kv's clip(x / scale).astype(kv) when the cache is quantized."""
    def quantize(x, scale):
        if kv == torch.bfloat16:
            return x
        lim = torch.finfo(kv).max
        return (x / scale).clamp(-lim, lim).to(kv)

    def step(q, k, v, cache, lens, table):
        return torch.ops.torchsim.rpa_decode(q, quantize(k, k_scale), quantize(v, v_scale), cache, lens, table,
                                             D ** -0.5, k_scale, v_scale)
    return step


def run_case(name):
    route, seqs, kv_len, page, kv, k_scale, v_scale = CASES[name]
    from pytorchsim.frontend.dispatcher import ragged_paged_attention as rpa
    args = _inputs(seqs, kv_len, page, kv)
    want_cache = args[3].clone()
    want = _step(kv, k_scale, v_scale)(*args[:3], want_cache, *args[4:])
    dev = [a.to(device) for a in args]
    rpa.RPA.calls.clear()
    torch._dynamo.reset()
    f = _step(kv, k_scale, v_scale) if route == "fallback" else torch.compile(_step(kv, k_scale, v_scale),
                                                                               dynamic=False)
    got = f(*dev)
    took = dict(rpa.RPA.calls)
    print(f"{name}: route={took} want={{'{route}': 1}}", flush=True)
    check_result(f"{name} route", torch.tensor([took == {route: 1}]), torch.tensor([True]))
    check_result(f"{name} cache", dev[3].cpu().view(torch.uint8).int(), want_cache.view(torch.uint8).int(), rtol=0, atol=0)
    check_result(f"{name} output", got.cpu(), want, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    for c in sys.argv[1:] or list(CASES):
        run_case(c)
