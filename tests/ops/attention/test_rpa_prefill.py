"""torchsim::rpa_prefill on the npu against its aten math on the CPU: vLLM TPU's prefill step (ragged paged attention v3's
mixed case from an empty cache), the output and the whole cache after the write, and the route in RPA_PROMPT.calls.
Cases: gqa8 (64 query heads, Llama-3.1-70B), gqa4 (32, 8B), short (200 of 256 tokens live), eager; [case ...] or all."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

device = torch.device("npu:0")

CASES = {
    "gqa8": ("_rpa_prefill_kernel", 64, 128, 128),
    "gqa4": ("_rpa_prefill_kernel", 32, 128, 128),
    "short": ("_rpa_prefill_kernel", 32, 256, 200),
    "eager": ("fallback", 32, 128, 128),
}
HKV, D, PAGE = 8, 128, 16


def _inputs(hq, seq, live, seed=0):
    """q [HKV, T, G, D] and kv [T, 2 * HKV, D] as v3's prepare_inputs makes them (bf16), a cache of random values,
    the live length and a shuffled page table."""
    g = torch.Generator().manual_seed(seed)
    bf = lambda *s: torch.randn(*s, generator=g).to(torch.bfloat16)  # noqa: E731
    return (bf(HKV, seq, hq // HKV, D), bf(seq, 2 * HKV, D), bf(seq // PAGE, PAGE, 2 * HKV, D),
            torch.tensor([live], dtype=torch.int32), torch.randperm(seq // PAGE, generator=g).to(torch.int32))


def _step(q, kv, cache, lens, table):
    return torch.ops.torchsim.rpa_prefill(q, kv, cache, lens, table, D ** -0.5)


def run_case(name):
    route, hq, seq, live = CASES[name]
    from pytorchsim.frontend.dispatcher.ragged_paged_attention_prefill import RPA_PROMPT
    args = _inputs(hq, seq, live)
    want_cache = args[2].clone()
    want = _step(*args[:2], want_cache, *args[3:])
    dev = [a.to(device) for a in args]
    RPA_PROMPT.calls.clear()
    torch._dynamo.reset()
    got = (_step if route == "fallback" else torch.compile(_step, dynamic=False))(*dev)
    took = dict(RPA_PROMPT.calls)
    print(f"{name}: route={took} want={{'{route}': 1}}", flush=True)
    check_result(f"{name} route", torch.tensor([took == {route: 1}]), torch.tensor([True]))
    check_result(f"{name} cache", dev[2].cpu().view(torch.uint8).int(), want_cache.view(torch.uint8).int(), rtol=0, atol=0)
    check_result(f"{name} output", got.cpu()[:, :live], want[:, :live], rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    for c in sys.argv[1:] or list(CASES):
        run_case(c)
