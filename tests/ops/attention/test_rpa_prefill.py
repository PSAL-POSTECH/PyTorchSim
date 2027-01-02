"""torchsim::rpa_prefill on the npu against its aten math on the CPU: vLLM TPU's prefill step (ragged paged attention v3's
mixed case from an empty cache), the output, the whole cache after the write, and that the kernel took the call.
Cases: gqa8 (64 query heads, Llama-3.1-70B), gqa4 (32, 8B), short (200 of 256 tokens), long (512), one_kv_head (5 query
heads and 1 KV head, a chip's share of Llama 4's 40 and 8); [case ...] or all."""
import os
import sys

import torch
from torch._dynamo.utils import counters

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result
from pytorchsim.frontend.inductor.triton_kernels.ragged_paged_attention_prefill import rpa_prefill

device = torch.device("npu:0")

CASES = {"gqa8": (64, 8, 128, 128), "gqa4": (32, 8, 128, 128), "short": (32, 8, 256, 200), "long": (64, 8, 512, 512),
         "one_kv_head": (5, 1, 256, 256)}
D, PAGE = 128, 16


def _inputs(hq, HKV, seq, live, seed=0):
    """q [HKV, T, G, D] and kv [T, 2 * HKV, D] as v3's prepare_inputs makes them (bf16), a cache of random values,
    the live length and a shuffled page table."""
    g = torch.Generator().manual_seed(seed)

    def bf(*s):
        return torch.randn(*s, generator=g).to(torch.bfloat16)

    return (bf(HKV, seq, hq // HKV, D), bf(seq, 2 * HKV, D), bf(seq // PAGE, PAGE, 2 * HKV, D),
            torch.tensor([live], dtype=torch.int32), torch.randperm(seq // PAGE, generator=g).to(torch.int32))


def _step(q, kv, cache, lens, table):
    return rpa_prefill(q, kv, cache, lens, table, D ** -0.5)


def run_case(name):
    hq, hkv, seq, live = CASES[name]
    args = _inputs(hq, hkv, seq, live)
    want_cache = args[2].clone()
    want = _step(*args[:2], want_cache, *args[3:])
    dev = [a.to(device) for a in args]
    counters.clear()
    torch._dynamo.reset()
    got = torch.compile(_step, dynamic=False)(*dev)
    took = counters["inductor"]["npu_rpa_prefill_impl"]
    check_result(f"{name} kernel", torch.tensor([took]), torch.tensor([1]))
    check_result(f"{name} cache", dev[2].cpu().view(torch.int16).int(), want_cache.view(torch.int16).int(), rtol=0, atol=0)
    check_result(f"{name} output", got.cpu()[:, :live], want[:, :live], rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    for c in sys.argv[1:] or list(CASES):
        run_case(c)
