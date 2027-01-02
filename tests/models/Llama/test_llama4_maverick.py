"""One Llama 4 Maverick decoder layer as vLLM TPU runs it (tpu-inference's models/jax/llama4.py), on the npu in bf16
against the CPU in float32: what one of 8 tensor-parallel chips computes, with 5 query heads, 1 KV head and, to keep the
test short, 2 of the chip's 16 experts. Cases: layer 0 (dense), layer 1 (moe) and layer 3 (nope: no rotary embedding),
each on a prompt of 128 tokens and on a decode step over 1,024; [case ...], default all."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result, f32_reference
from pytorchsim.frontend.inductor.triton_kernels.ragged_paged_attention_decode import rpa_decode
from pytorchsim.frontend.inductor.triton_kernels.ragged_paged_attention_prefill import rpa_prefill

HIDDEN, HEADS, D, EXPERTS, PAGE = 5120, 5, 128, 128, 16
LAYERS = {"dense": (0, True), "moe": (2, True), "nope": (2, False)}
STEPS = {"decode": (16, 1, 1024), "prefill": (128, 128, 128)}
CASES = [f"{layer}_{step}" for layer in LAYERS for step in STEPS]


class Layer(torch.nn.Module):
    """Attention, then a dense MLP, or `held` whole experts and the chip's features of the shared one."""

    def __init__(self, held, rotary, g):
        super().__init__()
        self.held, self.rotary, F = held, rotary, 1024 if held else 2048
        shapes = {"norm1": (HIDDEN,), "q_proj": (HIDDEN, HEADS * D), "k_proj": (HIDDEN, D), "v_proj": (HIDDEN, D),
                  "o_proj": (HEADS * D, HIDDEN), "norm2": (HIDDEN,), "gate_proj": (HIDDEN, F), "up_proj": (HIDDEN, F),
                  "down_proj": (F, HIDDEN)}
        if held:
            shapes |= {"router": (HIDDEN, EXPERTS), "gate": (held, HIDDEN, 8192), "up": (held, HIDDEN, 8192),
                       "down": (held, 8192, HIDDEN)}
        for name, shape in shapes.items():
            self.register_buffer(name, (torch.randn(shape, generator=g) * 0.02 + (len(shape) == 1)).bfloat16())
        self.register_buffer("freq", 1.0 / 5e5 ** (torch.arange(0, D, 2, dtype=torch.float32) / D))

    def norm(self, x, weight):
        return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True).to(x.dtype) + 1e-5) * weight

    def rotate(self, x, pos):
        """x [T, H, D] turned to its positions, each pair of neighbours a complex number."""
        angle = (pos.float()[:, None] * self.freq)[:, None]
        sin, cos = angle.sin(), angle.cos()
        a, b = x.view(*x.shape[:-1], -1, 2).unbind(-1)
        return torch.stack([a * cos - b * sin, b * cos + a * sin], -1).view(x.shape).to(x.dtype)

    def attend(self, q, k, v, cache, lens, table):
        """Attention v3 on a prompt, or on a decode step's first token, its only live one; the others keep their q."""
        k, v = k.to(cache.dtype), v.to(cache.dtype)
        if q.shape[0] == table.shape[0] * PAGE:
            q = q.view(-1, 1, HEADS, D).permute(1, 0, 2, 3).contiguous()
            return rpa_prefill(q, torch.cat([k, v], -1).view(-1, 2, D), cache, lens, table, D ** -0.5).transpose(0, 1)
        out = rpa_decode(q[:1], k[:1], v[:1], cache, lens, table, D ** -0.5, None, None)
        return torch.slice_scatter(q, out, 0, 0, 1)

    def experts(self, x):
        """Every expert over every token: a token enters its own one times its score, and the others times zero."""
        w, i = torch.topk(x @ self.router, 1, dim=-1)
        hot = (i.int()[..., None] == torch.arange(EXPERTS, dtype=torch.int32, device=x.device)).to(x.dtype)
        score = (hot * torch.sigmoid(w)[..., None]).sum(1)[:, :self.held, None]
        x = x[:, None].repeat(1, self.held, 1) * score
        act = torch.nn.functional.silu(torch.einsum("ted,edf->tef", x, self.gate))
        return torch.einsum("tef,efd->ted", act * torch.einsum("ted,edf->tef", x, self.up), self.down).sum(1)

    def forward(self, x, pos, cache, lens, table):
        h = self.norm(x, self.norm1)
        q, k = (h @ self.q_proj).view(-1, HEADS, D), (h @ self.k_proj).view(-1, 1, D)
        if self.rotary:
            q, k = self.rotate(q, pos), self.rotate(k, pos)
        else:
            q = q * (torch.log(torch.floor((pos.to(x.dtype) + 1) / 8192) + 1) * 0.1 + 1)[:, None, None]
        out = self.attend(q, k, (h @ self.v_proj).view(-1, 1, D), cache, lens, table)
        x = out.reshape(-1, HEADS * D) @ self.o_proj + x
        h = self.norm(x, self.norm2)
        y = (torch.nn.functional.silu(h @ self.gate_proj) * (h @ self.up_proj)) @ self.down_proj
        return (self.experts(h) + y if self.held else y) + x


def _inputs(layer, step, g):
    """Tokens, each with a part along the router's column of one expert so that bf16 and float32 choose the same one,
    half of them an expert held; their positions, a cache, the sequence's length and its page table, shuffled."""
    T, live, S = STEPS[step]
    x, pos = torch.randn(T, HIDDEN, generator=g), torch.zeros(T, dtype=torch.int32)
    if layer.held:
        column = torch.nn.functional.normalize(layer.router.float(), dim=0) * HIDDEN ** 0.5
        x += 0.15 * column[:, torch.arange(T) % (2 * layer.held)].T
    pos[:live] = torch.arange(S - live, S)
    cache = torch.randn(S // PAGE, PAGE, 2, D, generator=g).bfloat16()
    return x.bfloat16(), pos, cache, torch.tensor([S], dtype=torch.int32), torch.randperm(S // PAGE, generator=g).int()


def run_case(name):
    kind, step = name.split("_")
    g = torch.Generator().manual_seed(0)
    layer = Layer(*LAYERS[kind], g)
    x, pos, cache, lens, table = _inputs(layer, step, g)
    with torch.no_grad(), torch.npu.TOGSimulator():
        want = f32_reference(layer)(x.float(), pos, cache.clone(), lens, table)
        args = [t.to("npu:0") for t in (x, pos, cache, lens, table)]
        got = torch.compile(layer.to("npu:0"), dynamic=False)(*args).cpu().float()
    print(f"{name}: relative error {float((got - want).norm() / want.norm()):.4f}")
    check_result(f"Maverick {name}", got, want, rtol=0, atol=0.02 * float(want.abs().max()))


if __name__ == "__main__":
    for case in sys.argv[1:] or CASES:
        run_case(case)
