import sys
import os
import torch
import torch._dynamo
import torch.nn.functional as F
from transformers import Qwen3Config
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

base_dir = os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim")
sys.path.append(base_dir)

device = torch.device("npu:0")

# ---------------------------------------------------------------------------
# Default sweep configs - edit here to change what gets tested
# ---------------------------------------------------------------------------
SDPA_DEFAULTS = dict(
    n_batch_list  = [1, 4],
    n_head_list   = [4, 12],
    n_token_list  = [128, 512],
    head_dim_list = [32, 128],
    is_causal     = False,
)

GQA_DEFAULTS = dict(
    batch_list      = [1],
    num_kv_heads    = 1,
    gqa_ratios      = [4, 5, 8, 16],   # Hq = ratio * num_kv_heads
    seq_len_list    = [128, 256, 1024],
    head_dim_list   = [64, 128],
    query_len       = 1,               # decode shape: Lq == 1
    is_causal       = True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def clear_caches():
    from torch._functorch._aot_autograd.autograd_cache import AOTAutogradCache
    from torch._inductor.codecache import FxGraphCache
    AOTAutogradCache.clear()
    torch._dynamo.reset()
    FxGraphCache.clear()


def assert_close(name, out, cpu_out, rtol=5e-2, atol=5e-2):
    msg = f"|{name} Test Passed|"
    if torch.allclose(out.cpu(), cpu_out, rtol=rtol, atol=atol):
        print("-" * len(msg))
        print(msg)
        print("-" * len(msg))
    else:
        print(f"[FAIL] {name}")
        print("  device out:", out.cpu())
        print("  cpu    out:", cpu_out)
        exit(1)


def _run_sdpa(device, q, k, v, **kwargs):
    """Compile and run SDPA on device; return result on device."""
    opt_fn = torch.compile(dynamic=False)(F.scaled_dot_product_attention)
    return opt_fn(q.to(device), k.to(device), v.to(device), **kwargs)


def _cpu_sdpa(q, k, v, **kwargs):
    """Run reference SDPA on CPU."""
    return F.scaled_dot_product_attention(q.cpu(), k.cpu(), v.cpu(), **kwargs)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_sdpa(
    device,
    n_batch_list  = SDPA_DEFAULTS["n_batch_list"],
    n_head_list   = SDPA_DEFAULTS["n_head_list"],
    n_token_list  = SDPA_DEFAULTS["n_token_list"],
    head_dim_list = SDPA_DEFAULTS["head_dim_list"],
    is_causal     = SDPA_DEFAULTS["is_causal"],
):
    torch.manual_seed(0)
    sdpa_kwargs = dict(attn_mask=None, dropout_p=0.0, is_causal=is_causal)

    for B in n_batch_list:
        for H in n_head_list:
            for S in n_token_list:
                for D in head_dim_list:
                    clear_caches()
                    q = torch.rand(B, H, S, D, dtype=torch.bfloat16)
                    k = torch.rand(B, H, S, D, dtype=torch.bfloat16)
                    v = torch.rand(B, H, S, D, dtype=torch.bfloat16)

                    out     = _run_sdpa(device, q, k, v, **sdpa_kwargs)
                    cpu_out = _cpu_sdpa(q, k, v, **sdpa_kwargs)

                    assert_close(f"SDPA(B:{B}, H:{H}, S:{S}, D:{D})", out, cpu_out)

    print("All SDPA tests passed!")


def test_gqa(
    device,
    batch_list   = GQA_DEFAULTS["batch_list"],
    num_kv_heads = GQA_DEFAULTS["num_kv_heads"],
    gqa_ratios   = GQA_DEFAULTS["gqa_ratios"],
    seq_len_list = GQA_DEFAULTS["seq_len_list"],
    head_dim_list= GQA_DEFAULTS["head_dim_list"],
    query_len    = GQA_DEFAULTS["query_len"],
    is_causal    = GQA_DEFAULTS["is_causal"],
):
    """
    GQA sweep: q shape (B, Hq, Lq, D), kv shape (B, H, S, D).
    Hq = ratio * num_kv_heads for each ratio in gqa_ratios.
    """
    torch.manual_seed(0)
    sdpa_kwargs = dict(attn_mask=None, dropout_p=0.0, is_causal=is_causal, enable_gqa=True)

    for B in batch_list:
        for S in seq_len_list:
            for D in head_dim_list:
                for ratio in gqa_ratios:
                    Hq = ratio * num_kv_heads
                    clear_caches()
                    q = torch.rand(B, Hq, query_len, D, dtype=torch.bfloat16)
                    k = torch.rand(B, num_kv_heads, S, D, dtype=torch.bfloat16)
                    v = torch.rand(B, num_kv_heads, S, D, dtype=torch.bfloat16)

                    out     = _run_sdpa(device, q, k, v, **sdpa_kwargs)
                    cpu_out = _cpu_sdpa(q, k, v, **sdpa_kwargs)

                    assert_close(
                        f"GQA(B:{B}, Hq:{Hq}, H:{num_kv_heads}, S:{S}, D:{D})",
                        out, cpu_out,
                    )

    print("All GQA tests passed!")


def test_qwen3_attention(device, seq_len=256, decode=False, num_heads=32, num_kv_heads=8, head_dim=128):
    """The attention a Qwen3 layer runs through transformers: a causal prefill of seq_len tokens, or one decode step
    over seq_len cached tokens under the model's bool mask."""
    torch.manual_seed(0)
    config = Qwen3Config(hidden_size=num_heads * head_dim, num_attention_heads=num_heads,
                         num_key_value_heads=num_kv_heads, head_dim=head_dim, num_hidden_layers=1)
    with torch.device("meta"):
        module = Qwen3Attention(config, layer_idx=0)

    def attention(q, k, v, mask=None):
        return sdpa_attention_forward(module, q, k, v, mask, scaling=module.scaling)[0]

    clear_caches()
    q = torch.randn(1, num_heads, 1 if decode else seq_len, head_dim, dtype=torch.bfloat16)
    k, v = (torch.randn(1, num_kv_heads, seq_len, head_dim, dtype=torch.bfloat16) for _ in range(2))
    mask = [torch.ones(1, 1, 1, seq_len, dtype=torch.bool)] if decode else []
    out = torch.compile(dynamic=False)(attention)(*[x.to(device) for x in (q, k, v, *mask)])
    cpu_out = attention(q.float(), k.float(), v.float(), *mask)
    assert_close(f"Qwen3 {'decode' if decode else 'prefill'}(S:{seq_len})", out.float(), cpu_out)


def test_masked_row(device):
    """A row whose keys are all masked is 0, as on the CPU, in the fusions, the online-softmax, the prefill
    kernel and a decode step, under a bool mask and one of -inf."""
    torch.manual_seed(0)
    for L, S, D in (64, 64, 64), (256, 256, 64), (512, 512, 128), (1, 512, 64):
        q = torch.randn(2, 4, L, D, dtype=torch.bfloat16)
        k, v = (torch.randn(2, 4, S, D, dtype=torch.bfloat16) for _ in range(2))
        keep = torch.ones(2, 1, L, S, dtype=torch.bool)
        keep[1, :, 0] = False
        bias = lambda x: torch.zeros_like(keep, dtype=torch.bfloat16).masked_fill(~keep, x)
        for name, mask in ("bool", keep), ("-inf", bias(float("-inf"))):
            clear_caches()
            out = _run_sdpa(device, q, k, v, attn_mask=mask.to(device)).cpu()
            assert out[1, :, 0].eq(0).all(), f"L {L} S {S} {name}: {out[1, :, 0].abs().max()}"
            cpu_out = _cpu_sdpa(q.float(), k.float(), v.float(), attn_mask=mask if name == "bool" else mask.float())
            assert_close(f"masked row (L:{L}, S:{S}, {name})", out.float(), cpu_out)


def test_parts_of_zero_scale(device):
    """A query and keys joined of two parts keep a scale of 0."""
    def fn(q1, q2, k1, k2, v):
        return F.scaled_dot_product_attention(torch.cat([q1, q2], -1), torch.cat([k1, k2], -1), v, scale=0.0)
    torch.manual_seed(0)
    parts = [torch.randn(1, 4, 256, D, dtype=torch.bfloat16) for D in (64, 64, 64, 64, 128)]
    clear_caches()
    out = torch.compile(dynamic=False)(fn)(*[x.to(device) for x in parts])
    assert_close("SDPA in parts, scale 0", out.float(), fn(*[x.float() for x in parts]))


if __name__ == "__main__":
    with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.FLASH_ATTENTION]):
        test_sdpa(device)
    test_qwen3_attention(device)
    test_qwen3_attention(device, decode=True)
    test_masked_row(device)
    test_parts_of_zero_scale(device)
    #test_gqa(device)

    # Example: quick single-config run
    # test_gqa(device, batch_list=[1], gqa_ratios=[5], seq_len_list=[32], head_dim_list=[128])
