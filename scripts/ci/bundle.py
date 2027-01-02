"""Write the kernels PyTorchSim builds for the compiler's validation workloads (its tpu_v6e_*.csv rows):
    python scripts/ci/bundle.py OUT [SUITE...] [--jobs N] [--reuse PREV] [--keys KEYS] [--where COL=VALUE...]
OUT/bundle.json, and per workload OUT/<workload>/manifest.json and <NN>_<kernel>/ (spec, module, inputs). A workload
that fails to build leaves no directory and is named, with why, in OUT/failed.json; the rest are built and it exits 1."""

import argparse
import csv
import functools
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch  # noqa: E402  (first: its device autoload installs pytorchsim)

from pytorchsim import config, contract  # noqa: E402
from pytorchsim.backend import compiler_bridge, launcher  # noqa: E402
from pytorchsim.frontend.inductor.triton_kernels.ragged_paged_attention_decode import rpa_decode  # noqa: E402
from pytorchsim.frontend.inductor.triton_kernels.ragged_paged_attention_prefill import rpa_prefill  # noqa: E402
from pytorchsim.simulator import placement  # noqa: E402
from pytorchsim.simulator.functional import flat_input  # noqa: E402

#: The head dimension the compiler's attention measurements were taken at.
HEAD_DIM = 128

DTYPE = "bf16"


def randn(*shapes, scale=1.0):
    """The maker of a workload's inputs: from a generator, one bf16 normal tensor per shape, in order."""
    return lambda g: [(torch.randn(*s, generator=g) * scale).to(torch.bfloat16) for s in shapes]


def _unwritten(*shapes):
    """Bf16 weights on the npu that nothing writes: no kernel's code depends on them, and a launch that reads one is not
    run."""
    weights = [torch.empty(shape, dtype=torch.bfloat16, device="npu:0") for shape in shapes]
    UNWRITTEN.update(w.untyped_storage().data_ptr() for w in weights)
    return weights


def _attention(kind, Hq, Hkv, S):
    """SDPA as a model calls it: prefill is causal over S queries, decode is one query over S keys."""
    def sdpa(q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=kind == "prefill", enable_gqa=True)
    L = S if kind == "prefill" else 1
    return sdpa, randn((1, Hq, L, HEAD_DIM), (1, Hkv, S, HEAD_DIM), (1, Hkv, S, HEAD_DIM))


def _rpa3(kind, Hq, Hkv, S):
    """One decode step of ragged paged attention v3 (kind rpa3_<KV type>_<n>seq): the new K and V already in the
    cache's type, n sequences of S tokens over a shuffled table of 16-token pages, as the measurement drew them."""
    _, kv, seqs = kind.split("_")
    B, page, dtype = int(seqs.removesuffix("seq")), 16, {"bf16": torch.bfloat16, "e4m3": torch.float8_e4m3fn}[kv]
    scale = None if kv == "bf16" else 1.0

    def step(q, k, v, cache, lens, table):
        return rpa_decode(q, k, v, cache, lens, table, HEAD_DIM ** -0.5, scale, scale)

    def make(g):
        pages = B * S // page
        q, k, v, cache = randn((B, Hq, HEAD_DIM), (B, Hkv, HEAD_DIM), (B, Hkv, HEAD_DIM),
                               (pages, page, 2 * Hkv, HEAD_DIM))(g)
        return [q, k.to(dtype), v.to(dtype), cache.to(dtype), torch.full((B,), S, dtype=torch.int32),
                torch.randperm(pages, generator=g).to(torch.int32)]
    return step, make


def _rpa3_prefill(kind, Hq, Hkv, S):
    """Ragged paged attention v3 over one prompt of S tokens from an empty bf16 cache, its q and kv as v3's
    prepare_inputs lays them out, the pages in a shuffled table of 16-token ones."""
    page = 16

    def step(q, kv, cache, lens, table):
        return rpa_prefill(q, kv, cache, lens, table, HEAD_DIM ** -0.5)

    def make(g):
        return randn((Hkv, S, Hq // Hkv, HEAD_DIM), (S, 2 * Hkv, HEAD_DIM), (S // page, page, 2 * Hkv, HEAD_DIM))(g) + [
            torch.tensor([S], dtype=torch.int32), torch.randperm(S // page, generator=g).to(torch.int32)]
    return step, make


#: The vector programs, as the compiler's measurements name them.
PROGRAMS = {
    "softmax": lambda x: torch.softmax(x, dim=-1),
    "max": lambda x: torch.max(x).float(),
    "sum": lambda x: x.float().sum(),
    "add1": lambda x: x + 1,
    "slice": lambda x: x[:1, :1].float() + 1,
}

#: Qwen3-30B-A3B's decoder layer as validation/layer measured it (tpu-perf-archive
#: harness/qwen_moe_layer_v1.py): its config, and each piece written as that harness writes it.
HID, HQ, HKV, E, TOPK, FF = 2048, 32, 4, 128, 8, 768
EPS, THETA = 1e-6, 1e6


def rmsnorm(x, w, eps=EPS):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def rope(x, cos, sin):
    """x [T, H, 128], cos / sin [T, 128] (each half repeated): x * cos + rotate_half(x) * sin."""
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
    return (x.float() * cos[:, None, :] + rot.float() * sin[:, None, :]).to(x.dtype)


def rope_tables(t, start=0):
    inv = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    ang = torch.outer(torch.arange(start, start + t, dtype=torch.float32), inv)
    ang = torch.cat([ang, ang], dim=-1)
    return [ang.cos(), ang.sin()]


def router_post(logits):
    p = torch.softmax(logits.float(), dim=-1)
    w, ids = torch.topk(p, TOPK, dim=-1)
    return (w / w.sum(-1, keepdim=True)).to(logits.dtype), ids


def uniform_ids(t):
    """[T, 8] expert ids: token i takes experts (8i .. 8i+7) mod 128, so every expert gets T*8/128 rows."""
    i = torch.arange(t, dtype=torch.int64)[:, None] * TOPK + torch.arange(TOPK, dtype=torch.int64)[None, :]
    return i % E


def group_sizes(t):
    return torch.bincount(uniform_ids(t).reshape(-1), minlength=E).to(torch.int32)


def dispatch(x, ids):
    """(x's rows in expert order [T*8, 2048], the order, rows per expert)."""
    flat = ids.reshape(-1)
    order = torch.argsort(flat, stable=True)
    sizes = (flat[:, None] == torch.arange(E, device=flat.device)[None, :]).sum(0).to(torch.int32)
    return x.index_select(0, order // TOPK), order, sizes


def inverse(ids):
    """Where each (token, expert) pair sits in expert order, counted as the harness's `positions` unsort
    (the csv's unsort column): its expert's offset plus the pairs of that expert before it."""
    flat = ids.reshape(-1)
    oh = (flat[:, None] == torch.arange(E, device=flat.device)[None, :]).to(torch.int32)
    within = (torch.cumsum(oh, 0) * oh).sum(1) - 1
    sizes = oh.sum(0)
    start = torch.cumsum(sizes, 0) - sizes
    return start.index_select(0, flat) + within


def combine(y, ids, w):
    """y [T*8, 2048] in expert order back to token order, weighted, summed over the 8."""
    t = w.shape[0]
    return (y.index_select(0, inverse(ids)).view(t, TOPK, -1).float() * w.float()[..., None]).sum(1).to(y.dtype)


def silu_mul(gu):
    f = gu.shape[-1] // 2
    g, u = gu[:, :f], gu[:, f:]
    return (torch.nn.functional.silu(g.float()) * u.float()).to(gu.dtype)


def gmm(x, w, sizes):
    """torch_xla's gmm (rows of x grouped by `sizes`, group e times w[e]) as PyTorch states it."""
    return torch.nn.functional.grouped_mm(x, w, offs=torch.cumsum(sizes, 0, dtype=torch.int32))


#: The layer's weights in the order the harness draws them, each (shape, scale, offset).
WEIGHTS = {"ln1": ((HID,), 0.1, 1), "ln2": ((HID,), 0.1, 1), "qn": ((HEAD_DIM,), 0.1, 1),
           "kn": ((HEAD_DIM,), 0.1, 1), "wq": ((HID, HQ * HEAD_DIM), HID ** -0.5, 0),
           "wk": ((HID, HKV * HEAD_DIM), HID ** -0.5, 0), "wv": ((HID, HKV * HEAD_DIM), HID ** -0.5, 0),
           "wo": ((HQ * HEAD_DIM, HID), (HQ * HEAD_DIM) ** -0.5, 0), "wr": ((HID, E), HID ** -0.5, 0),
           "wgu": ((E, HID, 2 * FF), HID ** -0.5, 0), "wd": ((E, FF, HID), FF ** -0.5, 0)}


def _weights(g):
    return [randn(s, scale=k)(g)[0] + b for s, k, b in WEIGHTS.values()]


def _layer(name, T, S):
    """The decoder layer, inputs (x, cos, sin, uniform ids, weights..., decode's K and V cache). Decode is one
    token over a cache of S, its own K/V not written; the cache is [1, 4, S, 128] each, the layout the
    decode kernel reads as ragged paged attention reads its pages."""
    def run(x, cos, sin, ids, *rest):
        W = dict(zip(WEIGHTS, rest))
        t = x.shape[0]
        h = rmsnorm(x, W["ln1"])
        q = (h @ W["wq"]).view(t, HQ, HEAD_DIM)
        k = (h @ W["wk"]).view(t, HKV, HEAD_DIM)
        v = (h @ W["wv"]).view(t, HKV, HEAD_DIM)
        q = rope(rmsnorm(q, W["qn"]), cos, sin)
        k = rope(rmsnorm(k, W["kn"]), cos, sin)
        if name == "prefill":
            k, v = k.transpose(0, 1)[None], v.transpose(0, 1)[None]
        else:
            k, v = rest[len(WEIGHTS):]
        a = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1)[None], k, v, is_causal=name == "prefill", enable_gqa=True)
        a = a[0].transpose(0, 1).reshape(t, HQ * HEAD_DIM)
        x2 = x + a @ W["wo"]
        h2 = rmsnorm(x2, W["ln2"])
        w, _ = router_post(h2 @ W["wr"])
        xs, order, sizes = dispatch(h2, ids)
        y = gmm(silu_mul(gmm(xs, W["wgu"], sizes)), W["wd"], sizes)
        return x2 + combine(y, ids, w)

    def make(g):
        W = _weights(g)
        cos_sin = rope_tables(T, start=S - T)
        cache = randn((1, HKV, S, HEAD_DIM), (1, HKV, S, HEAD_DIM))(g) if name == "decode" else []
        return randn((T, HID))(g) + cos_sin + [uniform_ids(T)] + W + cache
    return run, make


def _op(name, T):
    """One piece of the layer alone at the layer's shapes for T tokens, with the harness's operands."""
    m = T * TOPK
    norm = lambda g: randn((HEAD_DIM,), scale=0.1)(g)[0] + 1
    return {
        "rmsnorm": (rmsnorm, lambda g: randn((T, HID))(g) + [randn((HID,), scale=0.1)(g)[0] + 1]),
        "q_norm": (rmsnorm, lambda g: randn((T, HQ, HEAD_DIM))(g) + [norm(g)]),
        "k_norm": (rmsnorm, lambda g: randn((T, HKV, HEAD_DIM))(g) + [norm(g)]),
        "rope_q": (rope, lambda g: randn((T, HQ, HEAD_DIM))(g) + rope_tables(T)),
        "rope_k": (rope, lambda g: randn((T, HKV, HEAD_DIM))(g) + rope_tables(T)),
        "residual": (lambda a, b: a + b, randn((T, HID), (T, HID))),
        "router_post": (lambda lg: router_post(lg)[0], randn((T, E))),
        "dispatch": (lambda x, ids: dispatch(x, ids)[0], lambda g: randn((T, HID))(g) + [uniform_ids(T)]),
        "gmm_gate_up": (gmm, lambda g: randn((m, HID))(g) + randn((E, HID, 2 * FF), scale=HID ** -0.5)(g)
                        + [group_sizes(T)]),
        "silu_mul": (silu_mul, randn((m, 2 * FF))),
        "gmm_down": (gmm, lambda g: randn((m, FF))(g) + randn((E, FF, HID), scale=FF ** -0.5)(g)
                     + [group_sizes(T)]),
        "combine": (combine, lambda g: randn((m, HID))(g) + [uniform_ids(T), randn((T, TOPK), scale=0.1)(g)[0].abs()]),
    }[name]


def _qwen_layer(section, name, T, S):
    return _layer(name, T, S) if section == "layer" else _op(name, T)


#: Qwen3-8B's decoder layer as validation/qwen3_8b measured it (tpu-perf-archive harness/qwen3_8b_layer_v1.py):
#: its config, and each piece written as that harness writes it; rmsnorm, rope and silu_mul are the 30B's.
D8_HID, D8_HQ, D8_HKV, D8_FF = 4096, 32, 8, 12288
D8_GEMMS = {"q_proj": (D8_HID, D8_HQ * HEAD_DIM), "k_proj": (D8_HID, D8_HKV * HEAD_DIM),
            "v_proj": (D8_HID, D8_HKV * HEAD_DIM), "o_proj": (D8_HQ * HEAD_DIM, D8_HID),
            "gate_up": (D8_HID, 2 * D8_FF), "down": (D8_FF, D8_HID)}
D8_WEIGHTS = {"ln1": ((D8_HID,), 0.1, 1), "ln2": ((D8_HID,), 0.1, 1), "qn": ((HEAD_DIM,), 0.1, 1),
              "kn": ((HEAD_DIM,), 0.1, 1), "wq": ((D8_HID, D8_HQ * HEAD_DIM), D8_HID ** -0.5, 0),
              "wk": ((D8_HID, D8_HKV * HEAD_DIM), D8_HID ** -0.5, 0),
              "wv": ((D8_HID, D8_HKV * HEAD_DIM), D8_HID ** -0.5, 0),
              "wo": ((D8_HQ * HEAD_DIM, D8_HID), (D8_HQ * HEAD_DIM) ** -0.5, 0),
              "wgu": ((D8_HID, 2 * D8_FF), D8_HID ** -0.5, 0), "wd": ((D8_FF, D8_HID), D8_FF ** -0.5, 0)}


def _dense_layer(name, T, S):
    """Qwen3-8B's decoder layer, inputs (x, cos, sin, weights..., decode's K and V cache): the 30B's attention
    half, cache layout and decode as _layer has them, then one dense MLP."""
    def run(x, cos, sin, *rest):
        W = dict(zip(D8_WEIGHTS, rest))
        t = x.shape[0]
        h = rmsnorm(x, W["ln1"])
        q = (h @ W["wq"]).view(t, D8_HQ, HEAD_DIM)
        k = (h @ W["wk"]).view(t, D8_HKV, HEAD_DIM)
        v = (h @ W["wv"]).view(t, D8_HKV, HEAD_DIM)
        q = rope(rmsnorm(q, W["qn"]), cos, sin)
        k = rope(rmsnorm(k, W["kn"]), cos, sin)
        if name == "prefill":
            k, v = k.transpose(0, 1)[None], v.transpose(0, 1)[None]
        else:
            k, v = rest[len(D8_WEIGHTS):]
        a = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1)[None], k, v, is_causal=name == "prefill", enable_gqa=True)
        a = a[0].transpose(0, 1).reshape(t, D8_HQ * HEAD_DIM)
        x2 = x + a @ W["wo"]
        return x2 + silu_mul(rmsnorm(x2, W["ln2"]) @ W["wgu"]) @ W["wd"]

    def make(g):
        W = [randn(s, scale=k)(g)[0] + b for s, k, b in D8_WEIGHTS.values()]
        cache = randn((1, D8_HKV, S, HEAD_DIM), (1, D8_HKV, S, HEAD_DIM))(g) if name == "decode" else []
        return randn((T, D8_HID))(g) + rope_tables(T, start=S - T) + W + cache
    return run, make


def _dense_op(name, T, S):
    """One piece of Qwen3-8B's layer alone for T tokens (an attention op over S), with the harness's operands."""
    if name in D8_GEMMS:
        k, n = D8_GEMMS[name]
        return torch.matmul, lambda g: randn((T, k))(g) + randn((k, n), scale=k ** -0.5)(g)
    if name in ("attn_prefill", "attn_decode"):
        return _attention(name[len("attn_"):], D8_HQ, D8_HKV, S)
    norm = lambda g: randn((HEAD_DIM,), scale=0.1)(g)[0] + 1
    return {
        "rmsnorm": (rmsnorm, lambda g: randn((T, D8_HID))(g) + [randn((D8_HID,), scale=0.1)(g)[0] + 1]),
        "q_norm": (rmsnorm, lambda g: randn((T, D8_HQ, HEAD_DIM))(g) + [norm(g)]),
        "k_norm": (rmsnorm, lambda g: randn((T, D8_HKV, HEAD_DIM))(g) + [norm(g)]),
        "rope_q": (rope, lambda g: randn((T, D8_HQ, HEAD_DIM))(g) + rope_tables(T)),
        "rope_k": (rope, lambda g: randn((T, D8_HKV, HEAD_DIM))(g) + rope_tables(T)),
        "residual": (lambda a, b: a + b, randn((T, D8_HID), (T, D8_HID))),
        "silu_mul": (silu_mul, randn((T, 2 * D8_FF))),
    }[name]


def _dense_qwen_layer(section, name, T, S):
    return _dense_layer(name, T, S) if section == "layer" else _dense_op(name, T, S)


#: Llama-3.1-70B's decoder layer as validation/llama31_70b measured it (tpu-perf-archive harness/llama70b_vllm, after
#: tpu-inference's models/jax/llama3.py): its config, the tokens of a KV cache page, and its matmuls' weights.
L70_HID, L70_HQ, L70_HKV, L70_FF, L70_PAGE = 8192, 64, 8, 28672, 16
L70_WEIGHTS = {"q_proj": (L70_HID, L70_HQ * HEAD_DIM), "k_proj": (L70_HID, L70_HKV * HEAD_DIM),
               "v_proj": (L70_HID, L70_HKV * HEAD_DIM), "o_proj": (L70_HQ * HEAD_DIM, L70_HID),
               "gate_proj": (L70_HID, L70_FF), "up_proj": (L70_HID, L70_FF), "down_proj": (L70_FF, L70_HID)}


def _llama_weights(*names):
    """The weights of the matmuls `names`: the layer's take 1.7 GB."""
    return _unwritten(*(L70_WEIGHTS[n] for n in names))


def _llama_timescale():
    """Llama 3.1's inverse frequencies: Llama 3's, those of waves over 8192 tokens 8 times lower."""
    f = 1.0 / (5e5 ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    smooth = ((8192 * f / (2 * math.pi) - 1) / 3).clamp(0, 1)
    return (1 - smooth) * f / 8 + smooth * f


def _llama_rope(x, pos, timescale):
    """x [T, H, 128] rotated to its positions, whose sines and cosines the graph computes."""
    a = pos.float()[:, None, None] * timescale
    s, c = a.sin(), a.cos()
    x1, x2 = x[..., :HEAD_DIM // 2].float(), x[..., HEAD_DIM // 2:].float()
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1).to(x.dtype)


def _llama_attention(q, k, v, cache, lens, table):
    """Attention over a prompt of T tokens: q [T, 64, 128], k and v [T, 8, 128] brought to the kernel's layout, and its
    result, [8, T, 8, 128], seen as [T, 8, 8, 128]."""
    T = q.shape[0]
    q = q.view(T, L70_HKV, L70_HQ // L70_HKV, HEAD_DIM).permute(1, 0, 2, 3).contiguous()
    kv = torch.cat([k, v], -1).view(T, 2 * L70_HKV, HEAD_DIM)
    return rpa_prefill(q, kv, cache, lens, table, HEAD_DIM ** -0.5).permute(1, 0, 2, 3)


def _llama_layer(name, T, S):
    """Llama-3.1-70B's decoder layer as vLLM TPU writes it: a prompt of S tokens from an empty cache, or (decode) a step
    of T whose first token is live, over S. In prefill_weight_copies q, k and v's weights are [in, heads, 128] and each
    is copied to another layout ahead of its matmul, as in the measured step; in prefill they are matrices."""
    def matmul(x, w):
        return x @ (w if w.dim() == 2 else w.permute(1, 2, 0).contiguous().view(-1, L70_HID).t())

    def decode(q, k, v, cache, lens, table):
        a = rpa_decode(q[:1], k[:1], v[:1], cache, lens, table, HEAD_DIM ** -0.5, None, None)
        return torch.slice_scatter(q, a, 0, 0, 1)

    def run(x, pos, cache, lens, table, timescale, ln1, ln2, *rest):
        W = dict(zip(L70_WEIGHTS, rest))
        h = rmsnorm(x, ln1, 1e-5)
        q = _llama_rope(matmul(h, W["q_proj"]).view(T, L70_HQ, HEAD_DIM), pos, timescale)
        k = _llama_rope(matmul(h, W["k_proj"]).view(T, L70_HKV, HEAD_DIM), pos, timescale)
        v = matmul(h, W["v_proj"]).view(T, L70_HKV, HEAD_DIM)
        a = (decode if name == "decode" else _llama_attention)(q, k, v, cache, lens, table)
        x = a.reshape(T, L70_HQ * HEAD_DIM) @ W["o_proj"] + x
        h = rmsnorm(x, ln2, 1e-5)
        return x + (torch.nn.functional.silu(h @ W["gate_proj"]) * (h @ W["up_proj"])) @ W["down_proj"]

    def make(g):
        live, pages = 1 if name == "decode" else T, S // L70_PAGE
        pos = torch.zeros(T, dtype=torch.int32)
        pos[:live] = torch.arange(S - live, S, dtype=torch.int32)
        x, cache = randn((T, L70_HID), (pages, L70_PAGE, 2 * L70_HKV, HEAD_DIM))(g)
        norms = [w + 1 for w in randn((L70_HID,), (L70_HID,), scale=0.1)(g)]
        W = _llama_weights(*L70_WEIGHTS)
        if name == "prefill_weight_copies":
            W[:3] = [w.view(L70_HID, -1, HEAD_DIM) for w in W[:3]]
        return [x, pos, cache, torch.tensor([S], dtype=torch.int32),
                torch.randperm(pages, generator=g).to(torch.int32), _llama_timescale()] + norms + W
    return run, make


def _llama_op(name, T):
    """One piece of the layer alone for a prompt of T tokens: attention from q, k and v; o_proj as the layer has it,
    from the attention kernel's result to the residual; any other projection of a matrix."""
    if name == "attn_prefill":
        return (lambda *xs: _llama_attention(*xs).reshape(T, L70_HQ, HEAD_DIM), lambda g: randn(
            (T, L70_HQ, HEAD_DIM), (T, L70_HKV, HEAD_DIM), (T, L70_HKV, HEAD_DIM),
            (T // L70_PAGE, L70_PAGE, 2 * L70_HKV, HEAD_DIM))(g) + [
                torch.tensor([T], dtype=torch.int32), torch.randperm(T // L70_PAGE, generator=g).to(torch.int32)])
    if name == "o_proj":
        return (lambda a, x, w: a.permute(1, 0, 2, 3).reshape(T, L70_HQ * HEAD_DIM) @ w + x, lambda g: randn(
            (L70_HKV, T, L70_HQ // L70_HKV, HEAD_DIM), (T, L70_HID))(g) + _llama_weights(name))
    return torch.matmul, lambda g: randn((T, L70_WEIGHTS[name][0]))(g) + _llama_weights(name)


def _llama(section, name, T, S):
    return _llama_layer(name, T, S) if section == "layer" else _llama_op(name, T)


#: Llama 4 Maverick's decoder layers as validation/llama4_maverick measured them (tpu-perf-archive, after tpu-inference's
#: models/jax/llama4.py): what one of 8 tensor-parallel chips computes, 5 query heads, 1 KV head, 16 whole experts of 128.
MAV_HID, MAV_HQ, MAV_HKV, MAV_E, MAV_FF = 5120, 5, 1, 16, 8192
#: layer: (features of its dense MLP, or of the expert every token takes, experts held, rotary embedding).
MAV_LAYERS = {"dense": (2048, 0, True), "moe": (1024, MAV_E, True), "nope": (1024, MAV_E, False)}


def _maverick_weights(layer):
    """{name: shape} of the weights of `layer`'s matmuls: attention's, the experts', the MLP's."""
    F, held, _ = MAV_LAYERS[layer]
    W = {"q_proj": (MAV_HID, MAV_HQ * HEAD_DIM), "k_proj": (MAV_HID, MAV_HKV * HEAD_DIM),
         "v_proj": (MAV_HID, MAV_HKV * HEAD_DIM), "o_proj": (MAV_HQ * HEAD_DIM, MAV_HID)}
    if held:
        W |= {"router": (MAV_HID, E), "gate": (held, MAV_HID, MAV_FF), "up": (held, MAV_HID, MAV_FF),
              "down": (held, MAV_FF, MAV_HID)}
    return W | {"gate_proj": (MAV_HID, F), "up_proj": (MAV_HID, F), "down_proj": (F, MAV_HID)}


def _maverick_norm(x, scale):
    var = x.float().square().mean(-1, keepdim=True).to(x.dtype)
    return x * torch.rsqrt(var + 1e-5) * scale


def _maverick_rope(x, pos, freq):
    """x [T, H, 128] rotated to its positions, each pair of neighbours a complex number."""
    a = (pos.float()[:, None] * freq)[:, None]
    s, c = a.sin(), a.cos()
    y = x.view(*x.shape[:-1], -1, 2)
    return torch.stack([y[..., 0] * c - y[..., 1] * s, y[..., 1] * c + y[..., 0] * s], -1).view(x.shape).to(x.dtype)


def _maverick_experts(x, router, gate, up, down):
    """Every expert over every token, as vLLM TPU's dense backend: a token enters its one expert times its score, the
    others times zero."""
    w, i = torch.topk(x @ router, 1, dim=-1)
    hot = (i.int()[..., None] == torch.arange(E, dtype=torch.int32, device=x.device)).to(x.dtype)
    s = (hot * torch.sigmoid(w)[..., None]).sum(1)[:, :gate.shape[0]]
    y = x[:, None].repeat(1, gate.shape[0], 1) * s[..., None]
    act = torch.nn.functional.silu(torch.einsum("ted,edf->tef", y, gate))
    return torch.einsum("tef,efd->ted", act * torch.einsum("ted,edf->tef", y, up), down).sum(1)


def _maverick(section, name, T, S):
    """Llama 4 Maverick's layer `name`, <layer>_<step>: a prompt of S tokens from an empty cache (prefill), or a step of T
    whose first token is live, over S (decode)."""
    layer, step = name.split("_")
    shapes, rotary = _maverick_weights(layer), MAV_LAYERS[layer][2]

    def attention(q, k, v, cache, lens, table):
        if step == "decode":
            out = rpa_decode(q[:1], k[:1], v[:1], cache, lens, table, HEAD_DIM ** -0.5, None, None)
            return torch.slice_scatter(q, out, 0, 0, 1)
        q = q.view(T, MAV_HKV, MAV_HQ // MAV_HKV, HEAD_DIM).permute(1, 0, 2, 3).contiguous()
        kv = torch.cat([k, v], -1).view(T, 2 * MAV_HKV, HEAD_DIM)
        return rpa_prefill(q, kv, cache, lens, table, HEAD_DIM ** -0.5).permute(1, 0, 2, 3)

    def run(x, pos, cache, lens, table, freq, ln1, ln2, *rest):
        W = dict(zip(shapes, rest))
        h = _maverick_norm(x, ln1)
        q = (h @ W["q_proj"]).view(T, MAV_HQ, HEAD_DIM)
        k = (h @ W["k_proj"]).view(T, MAV_HKV, HEAD_DIM)
        v = (h @ W["v_proj"]).view(T, MAV_HKV, HEAD_DIM)
        if rotary:
            q, k = _maverick_rope(q, pos, freq), _maverick_rope(k, pos, freq)
        else:
            q = q * (torch.log(torch.floor((pos.to(x.dtype) + 1.0) / 8192) + 1.0) * 0.1 + 1.0)[:, None, None]
        x = attention(q, k, v, cache, lens, table).reshape(T, MAV_HQ * HEAD_DIM) @ W["o_proj"] + x
        h = _maverick_norm(x, ln2)
        y = (torch.nn.functional.silu(h @ W["gate_proj"]) * (h @ W["up_proj"])) @ W["down_proj"]
        return (_maverick_experts(h, *(W[n] for n in ("router", "gate", "up", "down"))) + y if "gate" in W else y) + x

    def make(g):
        live, pages = 1 if step == "decode" else T, S // L70_PAGE
        pos = torch.zeros(T, dtype=torch.int32)
        pos[:live] = torch.arange(S - live, S, dtype=torch.int32)
        x, cache = randn((T, MAV_HID), (pages, L70_PAGE, 2 * MAV_HKV, HEAD_DIM))(g)
        freq = 1.0 / 5e5 ** (2 * torch.arange(0, HEAD_DIM // 2, dtype=torch.float32) / HEAD_DIM)
        return [x, pos, cache, torch.tensor([S], dtype=torch.int32), torch.randperm(pages, generator=g).to(torch.int32),
                freq] + [w + 1 for w in randn((MAV_HID,), (MAV_HID,), scale=0.1)(g)] + _unwritten(*shapes.values())
    return run, make


@functools.cache
def _resnet50_model():
    """torchvision's ResNet-50 for inference in bf16, its weights drawn."""
    from torchvision.models import resnet50
    return resnet50().eval().requires_grad_(False).to(torch.bfloat16)


def _resnet50(images):
    """The whole model over `images` 224 x 224 images, channels last."""
    return _resnet50_model(), lambda g: [x.to(memory_format=torch.channels_last)
                                         for x in randn((images, 3, 224, 224))(g)]


def _scale(x, dim):
    """torchao's symmetric int8 scale of x over `dim`, in x's dtype."""
    low, high = x.amin(dim, keepdim=True).clamp(max=0), x.amax(dim, keepdim=True).clamp(min=0)
    return (torch.maximum(-low, high) / 127.5).float().clamp(min=torch.finfo(torch.float32).eps)


def _quantized(x, scale):
    return torch.round(x * scale.reciprocal()).clamp(-128, 127).to(torch.int8)


def _w8a8(program, M, K, N):
    """torchao's W8A8 Linear with a bias as torch.compile sees it: the bf16 input int8 at a scale per row (dynamic)
    or at one given scale (static), the int8 matmul summed in int32, then the product scaled back to bf16. The int8
    weight [N, K] has a scale per output channel (dynamic) or one (static)."""
    static = program == "w8a8_static"

    def run(x, w, w_scale, bias, scale=None):
        s = scale if static else _scale(x, 1).to(x.dtype).float()
        acc = torch.mm(_quantized(x, s).to(torch.int32), w.t().to(torch.int32))
        return ((acc * s).to(x.dtype) * w_scale + bias).to(x.dtype)

    def make(g):
        x, w, bias = randn((M, K))(g) + randn((N, K), scale=K ** -0.5)(g) + randn((N,))(g)
        w_scale = _scale(w, (0, 1) if static else 1)
        return [x, _quantized(w, w_scale), w_scale.reshape(-1), bias] + ([_scale(x, (0, 1))] if static else [])
    return run, make


#: (suite, the csv under validation/<suite>/, the columns that name a workload, the program a row
#: without a `program` column runs, the function and the maker of its inputs from a generator). The
#: suite is the compiler's.
SUITES = [
    ("gemm", "tpu_v6e_torchxla.csv", ("M", "K", "N"), None,
     lambda d: (torch.matmul, randn((d["M"], d["K"]), (d["K"], d["N"])))),
    ("gemm", "tpu_v6e_qwen3moe_torchxla.csv", ("M", "K", "N"), None,
     lambda d: (torch.matmul, randn((d["M"], d["K"]), (d["K"], d["N"])))),
    ("vector", "tpu_v6e_softmax_torchxla.csv", ("program", "R", "C"), "softmax",
     lambda d: (PROGRAMS[d["program"]], randn((d["R"], d["C"])))),
    ("vector", "tpu_v6e_load_torchxla.csv", ("program", "R", "C"), None,
     lambda d: (PROGRAMS[d["program"]], randn((d["R"], d["C"])))),
    ("attention", "tpu_v6e_attention_torchxla.csv", ("kind", "Hq", "Hkv", "S"), None,
     lambda d: _attention(**d)),
    ("attention", "tpu_v6e_rpa3_kv.csv", ("kind", "Hq", "Hkv", "S"), None,
     lambda d: _rpa3(**d)),
    ("attention", "tpu_v6e_rpa3_decode.csv", ("kind", "Hq", "Hkv", "S"), None,
     lambda d: _rpa3(**d)),
    ("attention", "tpu_v6e_rpa3_prefill.csv", ("kind", "Hq", "Hkv", "S"), None,
     lambda d: _rpa3_prefill(**d)),
    ("layer", "tpu_v6e_qwen3moe_layer_torchxla.csv", ("section", "name", "T", "S"), None,
     lambda d: _qwen_layer(**d)),
    ("qwen3_8b", "tpu_v6e_qwen3_8b_layer_torchxla.csv", ("section", "name", "T", "S"), None,
     lambda d: _dense_qwen_layer(**d)),
    ("llama31_70b", "tpu_v6e_llama31_70b_layer_jax.csv", ("section", "name", "T", "S"), None,
     lambda d: _llama(**d)),
    ("llama4_maverick", "tpu_v6e_llama4_maverick_layer_jax.csv", ("section", "name", "T", "S"), None,
     lambda d: _maverick(**d)),
    ("resnet50", "tpu_v6e_resnet50_jax.csv", ("images",), None,
     lambda d: _resnet50(**d)),
    ("quant", "tpu_v6e_w8a8_jax.csv", ("program", "M", "K", "N"), None,
     lambda d: _w8a8(**d)),
]

#: Columns that name a program, a kind or a piece of a model rather than a size.
TEXT_COLUMNS = {"program", "kind", "section", "name"}


def compiler_suite(suite):
    """The compiler's validation/<suite>/simulate_shapes.py, which defines its CI cap and rank."""
    path = os.path.join(compiler_bridge.compiler_dir(), "validation", suite, "simulate_shapes.py")
    spec = importlib.util.spec_from_file_location(f"{suite}_simulate_shapes", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


#: The suites the bundle holds only under the compiler's CI cap, by the compiler's own definition.
CAPPED = ("layer", "qwen3_8b")


def workloads(suites=None):
    """(name, suite, dims, fn, inputs maker, csv) per measured row of `suites` (default all); a CAPPED
    suite's rows over the compiler's CI cap are left out."""
    for suite, csv_name, keys, program, call in SUITES:
        if suites and suite not in suites:
            continue
        under_cap = compiler_suite(suite).under_cap if suite in CAPPED else None
        with open(os.path.join(compiler_bridge.compiler_dir(), "validation", suite, csv_name)) as f:
            for row in csv.DictReader(f):
                if row["dtype_in"] != DTYPE:
                    continue
                row = dict(row, program=program) if program else row
                dims = {k: row[k] if k in TEXT_COLUMNS else int(row[k]) for k in keys}
                if under_cap and not under_cap(dims):
                    continue
                fn, make = call(dims)
                name = "_".join([suite, *(dims[k] for k in keys if k in TEXT_COLUMNS),
                                 "x".join(str(dims[k]) for k in keys if k not in TEXT_COLUMNS), DTYPE])
                yield name, suite, dims, fn, make, csv_name



LAUNCHED = []
RUNNING = []
UNWRITTEN = set()


def remember_autotuners():
    """Keep the Triton kernel Inductor is running (its triton_meta and its @triton.jit function, which the
    launch does not carry) in RUNNING while its run() launches it."""
    from torch._inductor.runtime import triton_heuristics
    run = triton_heuristics.CachingAutotuner.run

    def record(self, *args, **kwargs):
        RUNNING.append(self)
        try:
            return run(self, *args, **kwargs)
        finally:
            RUNNING.pop()
    triton_heuristics.CachingAutotuner.run = record


def launch_values(manifest, meta, args):
    """({runtime attribute source: its launch tensor}, {scalar the manifest gives no value: its launch value})
    of a launch, which a kernel file run on its own needs."""
    sources = {s for a in manifest.get("runtime_attributes", {}).get("attributes", ()) for s in a["sources"]}
    tensors = {m["name"]: flat_input(m, t) for m, t in placement.tensor_args(meta, args) if m["name"] in sources}
    unset = {x["name"] for x in manifest.get("scalars", ()) if x["default"] is None}
    return tensors, {n: a for n, a in zip(meta["call_params"], args) if n in unset}


def record_launches():
    """Put a recorder between PTB's driver and the launcher: each launch that is not an Inductor benchmark is appended
    to LAUNCHED with its manifest, workdir and launch values, then runs as it would and leaves no tensors, but for one
    that reads UNWRITTEN weights."""
    run = launcher.run_launch

    def record(binary, kernel_object, grid, args, artifacts=None):
        if getattr(launcher._MEASURED, "cycles", None) is not None:
            return run(binary, kernel_object, grid, args, artifacts=artifacts)
        manifest = json.loads(kernel_object)
        args_by_value = launcher._by_value(args)
        meta = launcher._get_meta(manifest, grid, args_by_value)
        LAUNCHED.append({"manifest": manifest, "grid": tuple(grid),
                         "workdir": launcher._get_workdir(binary, kernel_object, manifest, artifacts),
                         "values": launch_values(manifest, meta, args_by_value),
                         "tuner": RUNNING[-1]})
        if any(torch.is_tensor(a) and a.untyped_storage().data_ptr() in UNWRITTEN for a in args):
            return None
        result = run(binary, kernel_object, grid, args, artifacts=artifacts)
        contract.remove_launch_dir(LAUNCHED[-1]["workdir"])
        return result
    launcher.run_launch = record
    from triton.backends.pytorchsim.driver import set_launcher
    set_launcher(record)


remember_autotuners()
record_launches()

SPEC_TEMPLATE = '''\
"""Generated by scripts/ci/bundle.py -- do not edit.

Inductor kernel {name!r}: the compiler takes its @triton.jit function, with the block
sizes pinned as constexprs, so the launch shape is static.
"""
import importlib.util
import os

from {spec_module} import KernelSpec, Arg

#: The kernel's module, beside this file: a real file, as triton's @jit reads the function back with
#: inspect.getsourcefile.
TRITON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           {triton_module!r})


def kernel():
    """The kernel, loaded as torch/_inductor/runtime/compile_tasks.py loads it."""
    from torch._inductor.runtime.triton_helpers import skip_gpu_driver_setup
    spec = importlib.util.spec_from_file_location(
        {name!r} + "_triton", TRITON_PATH)
    mod = importlib.util.module_from_spec(spec)
    with skip_gpu_driver_setup():
        spec.loader.exec_module(mod)
    return getattr(mod, {name!r}).fn


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = {{}}
{make_inputs_body}
    return out


def reference(inputs):
    """None per kernel: the test that ran torch.compile checks the graph, so the pipeline stops at
    stage 6 (spike), before the compiler's stage 7."""
    return {{}}


SPEC = KernelSpec(
    name={name!r},
    kernel=kernel,
    signature={signature!r},
    constexprs={constexprs!r},
    args=[
{args_body}
    ],
    grid={grid!r},
    parallel_axes={parallel_axes!r},
    grid_rule={grid_rule!r},
    reference=reference,
    make_inputs=make_inputs,
    extra={{"scalar_args": {scalar_decls!r},
           "scalar_values": {scalar_values!r}}},
)
'''

def recorded_file(kernel_name):
    """The file beside a kernel file holding the launch values of the args it does not draw."""
    return f"{kernel_name}_inputs.pt"


def copy_kernel(launch, dest):
    """The launch's kernel files into `dest`: its module, and a spec file written from the kernel object the
    compiler left (args, scalars, constexprs, grid, axes) and the spec Inductor passed it (grid rule), the launch
    values of its runtime attribute sources and unset scalars beside them."""
    manifest = launch["manifest"]
    name = manifest["name"]
    tuner = launch["tuner"]
    spec = json.loads(tuner.triton_meta["backend_options"]["pytorchsim_spec"])
    tensors, scalars = launch["values"]
    triton_module = f"{name}_triton.py"
    shutil.copyfile(tuner.fn.file_name, os.path.join(dest, triton_module))
    constexprs = dict(manifest.get("constexprs", {}))
    signature = {k: "constexpr" if k in constexprs else v for k, v in tuner.triton_meta["signature"].items()}
    args = manifest["args"]
    load = [f"    recorded = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "
            f"{recorded_file(name)!r}), weights_only=True)"] if tensors else []
    make_inputs_body = "\n".join(load + [
        f"    out[{a['name']!r}] = recorded[{a['name']!r}]" if a["name"] in tensors else
        f"    out[{a['name']!r}] = torch.randn({math.prod(a['shape'])}, generator=g).to(torch.{a['dtype']})"
        for a in args if a["role"] in ("in", "inout")]) or "    pass"
    declared = manifest.get("scalars", [])
    text = SPEC_TEMPLATE.format(
        name=name, spec_module=f"{compiler_bridge.COMPILER_PKG}.contract.kernel_spec", triton_module=triton_module,
        signature=signature, constexprs=constexprs, make_inputs_body=make_inputs_body,
        args_body="\n".join(f"        Arg({a['name']!r}, {a['role']!r}, {a['dtype']!r}, {tuple(a['shape'])!r}, "
                            f"{a['memory']!r}, {tuple(a['sizes'])!r}, {tuple(a['strides'])!r}),"
                            for a in args),
        grid=tuple(manifest["grid"]), parallel_axes=tuple(manifest["abi"]["parallel_axes"]),
        grid_rule=bool(spec.get("grid_rule", True)),
        scalar_decls=[(s["name"], s["ctype"]) for s in declared],
        scalar_values={s["name"]: s["default"] if s["default"] is not None else scalars[s["name"]]
                       for s in declared if s["default"] is not None or s["name"] in scalars})
    if tensors:
        torch.save(tensors, os.path.join(dest, recorded_file(name)))
    with open(os.path.join(dest, f"{name}_spec.py"), "w") as f:
        f.write(text)


def same_values(a, b):
    """Whether two launches' recorded (tensors, scalars) are the same values."""
    (ta, sa), (tb, sb) = a, b
    return ta.keys() == tb.keys() and all(torch.equal(ta[k], tb[k]) for k in ta) and sa == sb


def capture(name, fn, make, out):
    """Run `fn` once on make's inputs and copy each kernel it launches into out/<name>, a directory per set of
    values its kernel file takes from the launch (launched again on others, another); its launches in order, each
    naming its directory."""
    LAUNCHED.clear()
    UNWRITTEN.clear()
    torch._dynamo.reset()
    xs = [x.to("npu:0") for x in make(torch.Generator().manual_seed(0))]
    if isinstance(fn, torch.nn.Module):
        fn = fn.to("npu:0", memory_format=torch.channels_last)
    torch.compile(fn, dynamic=False)(*xs)
    kept, launches, made = {}, [], 0
    for launch in LAUNCHED:
        kernel = launch["manifest"]["name"]
        variants = kept.setdefault(launch["workdir"], [])
        d = next((d for values, d in variants if same_values(values, launch["values"])), None)
        if d is None:
            d = f"{made:02d}_{kernel}"
            made += 1
            os.makedirs(os.path.join(out, name, d))
            copy_kernel(launch, os.path.join(out, name, d))
            variants.append((launch["values"], d))
        launches.append({"kernel": kernel, "dir": d})
    return launches


def pts_commit():
    return os.environ.get("PTS_COMMIT") or subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
        cwd=config.CONFIG_TORCHSIM_DIR).stdout.strip()


PIN_FILE = os.path.join(config.CONFIG_TORCHSIM_DIR, "third_party", "pytorchsim-triton-backend.json")


def identity():
    """What the kernels were built with: the compiler this tree pins, the machine and TOGSim's API version."""
    with open(PIN_FILE) as f:
        pin = json.load(f)["pytorchsim_triton_backend"]["ref"]
    ko = compiler_bridge.compiler_contract("kernel_object")
    return {"compiler": pin, "machine": compiler_bridge.target().as_dict(),
            "tog_abi": {"api": [".".join(map(str, ko.TOGSIM_VERSION)), ko.TOGSIM_VERSION_NUMBER]}}


KEYED_ENV = ("TORCHSIM_", "TORCHINDUCTOR_", "TRITON_")
PER_RUN_ENV = {"TORCHSIM_DUMP_PATH", "TORCHSIM_LOG_PATH", "TORCHSIM_RUNTIME_DIR", "TORCHINDUCTOR_CACHE_DIR",
               "TRITON_CACHE_DIR"}


def keyed_env():
    """The environment PyTorchSim, Inductor and Triton read, less the cache and output paths each run
    picks for itself (Inductor sets TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR while compiling)."""
    return {k: v for k, v in os.environ.items() if k.startswith(KEYED_ENV) and k not in PER_RUN_ENV}


def key_inputs(suite, name, dims, csv_name):
    """What decides workload `name`'s kernels, as ids and values; None without env PTS_INPUTS."""
    pts = os.environ.get("PTS_INPUTS", "").split()
    if not pts:
        return None
    return {"pts": pts, "base_image": os.environ.get("BASE_IMAGE", ""), "torch": torch.__version__,
            "env": keyed_env(), "identity": identity(), "target": config.CONFIG_TORCHSIM_TARGET,
            "run": {s: getattr(config, s) for s in config.RUN_SETTINGS},
            "workload": {"suite": suite, "csv": csv_name, "name": name, "dims": dims, "dtype": DTYPE}}


def workload_key(inputs):
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def write_key(keys, name, inputs):
    os.makedirs(keys, exist_ok=True)
    with open(os.path.join(keys, f"{name}.json"), "w") as f:
        json.dump({"key": workload_key(inputs), "inputs": inputs}, f, indent=1, sort_keys=True)


def build(out, suite, name, keys=None):
    """Build `suite`'s workload `name` into out/<name>, and its key into keys/<name>.json: (name, kernels
    launched)."""
    dims, fn, make, csv_name = next(w[2:] for w in workloads({suite}) if w[0] == name)
    shutil.rmtree(os.path.join(out, name), ignore_errors=True)
    if keys:
        _remove(os.path.join(keys, f"{name}.json"))
    launches = capture(name, fn, make, out)
    with open(os.path.join(out, name, "manifest.json"), "w") as f:
        json.dump({"workload": name, "suite": suite, **dims, "dtype": DTYPE, "launches": launches,
                   "externs": []}, f, indent=1)
    inputs = key_inputs(suite, name, dims, csv_name)
    if keys and inputs is not None:
        write_key(keys, name, inputs)
    return name, [la["kernel"] for la in launches]


def _remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def reuse(prev, out, keys, suite, name, dims, csv_name):
    """Copy prev/out/<name> into out/<name> when prev/keys/<name>.json holds today's key: (name, kernels),
    else None."""
    inputs = key_inputs(suite, name, dims, csv_name)
    try:
        with open(os.path.join(prev, "keys", f"{name}.json")) as f:
            old = json.load(f)
        with open(os.path.join(prev, "out", name, "manifest.json")) as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        return None
    if inputs is None or old.get("key") != workload_key(inputs):
        return None
    shutil.rmtree(os.path.join(out, name), ignore_errors=True)
    shutil.copytree(os.path.join(prev, "out", name), os.path.join(out, name))
    write_key(keys, name, inputs)
    return name, [la["kernel"] for la in manifest["launches"]]


def largest_first(suites, conditions=None):
    """(suite, workload name) of `suites`, each suite's ordered by the compiler's rank where it has one; with
    `conditions` (COL=VALUE) only the workloads the compiler's --where keeps."""
    names = []
    for suite in dict.fromkeys(s[0] for s in SUITES if not suites or s[0] in suites):
        keys = next(s[2] for s in SUITES if s[0] == suite)
        keep = compiler_suite("gemm").where(conditions, keys)
        mine = [(w[0], w[2]) for w in workloads({suite}) if keep is None or keep(w[2])]
        rank = _rank(suite)
        names += [(suite, n) for n, d in (sorted(mine, key=lambda w: -rank(w[1])) if rank else mine)]
    return names


def _rank(suite):
    """The compiler's cost of a workload of `suite`: token_pairs for a capped suite, else its pool's `cost`."""
    mod = compiler_suite(suite)
    if suite in CAPPED:
        return getattr(mod, "token_pairs", None)
    keys = next(s[2] for s in SUITES if s[0] == suite)
    return (lambda d: mod.cost(d, keys)) if hasattr(mod, "cost") else None


def main(out, suites=None, jobs=1, keys=None, prev=None, conditions=None):
    """Write `suites`' workloads (default all, or those `conditions` keep) into `out`, replacing each one's
    directory there, in `jobs` processes; each one whose key `prev` holds is copied from it instead of built.
    {workload: why} of those that failed, which OUT/failed.json holds as well."""
    os.makedirs(out, exist_ok=True)
    keys = keys or os.path.join(os.path.dirname(out), "keys")
    names, reused = largest_first(suites, conditions), []
    if prev:
        rows = {(w[1], w[0]): (w[2], w[5]) for w in workloads(suites)}
        reused = [r for r in (reuse(prev, out, keys, s, n, *rows[s, n]) for s, n in names) if r]
        names = [n for n in names if n[1] not in {r[0] for r in reused}]
    if jobs > 1:
        pool = multiprocessing.get_context("spawn").Pool(jobs)
        built = pool.imap_unordered(_build, [(out, *n, keys) for n in names])
    else:
        pool, built = None, (_build((out, *n, keys)) for n in names)
    for name, kernels in reused:
        print(f"[bundle] {name}: reused {kernels}", flush=True)
    failed = {}
    for name, kernels, why in built:
        print(f"[bundle] {name}: {kernels if why is None else 'FAILED, ' + why}", flush=True)
        if why is not None:
            failed[name] = why
    print(f"[bundle] {len(reused)} reused, {len(names) - len(failed)} built, {len(failed)} failed", flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    with open(os.path.join(out, "bundle.json"), "w") as f:
        json.dump({"pytorchsim": pts_commit(), "torch": torch.__version__, **identity()}, f, indent=1,
                  sort_keys=True)
    with open(os.path.join(out, "failed.json"), "w") as f:
        json.dump(failed, f, indent=1, sort_keys=True)
    return failed


def _build(args):
    """build's (name, kernels) and None, or (name, None, why it failed)."""
    out, _, name, _ = args
    try:
        return (*build(*args), None)
    except Exception as e:
        shutil.rmtree(os.path.join(out, name), ignore_errors=True)
        return name, None, f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("suites", nargs="*", help="suites to build (default: all)")
    ap.add_argument("--jobs", type=int, default=1, help="processes building workloads at once")
    ap.add_argument("--keys", help="where the workloads' keys are written (default: OUT/../keys)")
    ap.add_argument("--reuse", metavar="PREV", help="a previous bundle (PREV/out, PREV/keys) to copy matches from")
    ap.add_argument("--where", nargs="+", metavar="COL=VALUE",
                    help="only the workloads the compiler's simulate_shapes.py --where keeps")
    a = ap.parse_args()
    sys.exit(bool(main(os.path.abspath(a.out), set(a.suites), a.jobs, a.keys and os.path.abspath(a.keys),
                       a.reuse and os.path.abspath(a.reuse), a.where)))
