"""torchsim::rpa_decode on the npu against its aten math on the CPU: vLLM TPU's decode step (quantize_kv on the new K
and V, then ragged paged attention v3 writing them into the paged cache and attending over it), the output, the whole
cache after the write (a new token within one code: Inductor divides by 0.75 as a product with 4/3 rounded to bf16, the
CPU does not), and that the kernel took the call. Cases: bf16, e4m3, ragged (512 and 201 tokens), two_blocks (16384),
of 32 query and 8 KV heads, and one_kv_head (5 and 1, a chip's share of Llama 4's 40 and 8); [case ...] or all."""
import os
import sys

import torch
from torch._dynamo.utils import counters

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result
from pytorchsim.frontend.inductor.triton_kernels.ragged_paged_attention_decode import rpa_decode

device = torch.device("npu:0")

CASES = {
    "bf16": ((256, 256), 256, torch.bfloat16, None, None),
    "e4m3": ((256, 256), 256, torch.float8_e4m3fn, 0.5, 0.75),
    "ragged": ((512, 201), 512, torch.float8_e4m3fn, 0.5, 0.75),
    "two_blocks": ((16384,), 16384, torch.float8_e4m3fn, 1.0, 1.0),
    "one_kv_head": ((256,), 256, torch.bfloat16, None, None),
}
HEADS = {"one_kv_head": (5, 1)}
D, PAGE = 128, 16


def _inputs(lens, held, kv, HQ, HKV, seed=0):
    """q, the new k and v (bf16), the cache with its earlier tokens quantized as the new ones are, `held` tokens a
    sequence, lengths and a shuffled page table."""
    g = torch.Generator().manual_seed(seed)

    def bf(*s):
        return torch.randn(*s, generator=g).to(torch.bfloat16)

    B, pages = len(lens), len(lens) * held // PAGE
    return (bf(B, HQ, D), bf(B, HKV, D), bf(B, HKV, D), bf(pages, PAGE, 2 * HKV, D).to(kv),
            torch.tensor(lens, dtype=torch.int32), torch.randperm(pages, generator=g).to(torch.int32))


def _step(kv, k_scale, v_scale):
    """The step as vLLM TPU runs it: quantize_kv's clip(x / scale).astype(kv) when the cache is quantized."""
    def quantize(x, scale):
        if kv == torch.bfloat16:
            return x
        lim = torch.finfo(kv).max
        return (x / scale).clamp(-lim, lim).to(kv)

    def step(q, k, v, cache, lens, table):
        return rpa_decode(q, quantize(k, k_scale), quantize(v, v_scale), cache, lens, table, D ** -0.5, k_scale,
                          v_scale)
    return step


def run_case(name):
    lens, held, kv, k_scale, v_scale = CASES[name]
    args = _inputs(lens, held, kv, *HEADS.get(name, (32, 8)))
    step = _step(kv, k_scale, v_scale)
    want_cache = args[3].clone()
    want = step(*args[:3], want_cache, *args[4:])
    dev = [a.to(device) for a in args]
    counters.clear()
    torch._dynamo.reset()
    got = torch.compile(step, dynamic=False)(*dev)
    took = counters["inductor"]["npu_rpa_decode_impl"]
    check_result(f"{name} kernel", torch.tensor([took]), torch.tensor([1]))
    cache, want_cache, held_cache = (c.cpu().view(torch.uint8).int() for c in (dev[3], want_cache, args[3]))
    new = (want_cache != held_cache).flatten(2).any(-1)
    check_result(f"{name} cache, earlier tokens", cache[~new], want_cache[~new], rtol=0, atol=0)
    check_result(f"{name} cache, new tokens", cache[new], want_cache[new], rtol=0, atol=int(kv != torch.bfloat16))
    check_result(f"{name} output", got.cpu(), want, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    for c in sys.argv[1:] or list(CASES):
        run_case(c)
