"""Qwen 2.5 / 3 and the two MoE lines, on the Triton codegen route.

Built from the published configs (written out in ``_PRESETS``, one per
checkpoint) with random weights, so it needs no network and no checkpoint.  One
file covers every Qwen version because the versions are shapes and small deltas
on one block, not separate models -- and a Qwen model is that block repeated,
so a preset runs one layer at the real width, vocab and expert count.  What
depth would add is the block-to-block seam, which the Llama and GPT-2 tests
already cross.

WHAT EACH VERSION ADDS, and why it needs its own preset:

  * 2.5-7b   QKV bias.  Every q/k/v projection in the Qwen2 module carries a
             bias term (``bias=True`` is hardcoded in ``Qwen2Attention``), which
             no Llama, GPT-2-style-fused or BERT path in this suite emits: it is
             an addmm epilogue on the three projections that feed attention.
             And n_rep = 7 at 3584 hidden, head_dim 128, SwiGLU 18944: seven is
             the first ODD PRIME repeat in the suite (Llama 3.2-3B contributed 3).
  * 2-moe    Qwen1.5-MoE-A2.7B's block: MHA, routed experts PLUS a shared expert
             whose contribution is scaled by a sigmoid gate, which DeepSeek-V3's
             MoE (shared experts, no gate on them) and Mixtral (no shared
             expert) both miss.  ``norm_topk_prob`` is False here, so the
             routing weights are NOT renormalised after top-k.
  * 3-8b     q_norm / k_norm: an RMSNorm applied per head over head_dim, after
             the projection and before rope.  A reduction of length head_dim
             sitting inside attention, which nothing else in the suite has.
             Bias is gone again (attention_bias=False).
  * 3-0.6b   head_dim DECOUPLED from hidden_size: 16 heads x 128 = 2048 against
             1024 hidden, so q_proj is not square and the o_proj shrinks.  Every
             other attention in this suite has heads * head_dim == hidden.
  * 3-moe    Qwen3's MoE: routed experts only, no shared expert, and
             ``norm_topk_prob`` True.  The counterpart to 2-moe -- the pair is
             what makes the shared-expert path a tested difference rather than
             an assumed one.
  * 3-moe-235b  Qwen3-235B-A22B: 3-moe's block at twice its widths, each KV
             head repeated 16 times.  Its layer alone is 5 GB in bfloat16: run
             it with ``--part layer``.

WHAT IS ABSENT, and what was measured about each rather than assumed:

  * Qwen 1 (``QWenLMHeadModel``, 2023) ships only as remote code on the Hub.
    Remote code IS supported here -- the DeepSeek-V3 test drives that path,
    import shim and all -- so the cost is the network fetch in CI plus einops
    and transformers_stream_generator, which nothing else needs.  It is also
    NOT free of new lowering, which an earlier version of this note claimed:
    against the Qwen2 block it brings aten::_safe_softmax, split, unbind and
    tril.  It does not reach the backend at all today.  Its rotary cache is
    built inside the remote modeling file and is not a registered buffer, so
    ``.to(device)`` leaves it on the host and dynamo stops at "failed to run
    FX node with fake tensors: mul(npu:0 (1,8,8,32), cpu (1,8,1,32))".
  * Qwen2-VL and Qwen2.5-VL are ``test_qwen_vl.py``'s.
  * Qwen2-Audio stops in tnpu's p13_bank_vectorize, on the check that counts
    audio tokens against audio features: one operand is ONE_LANE and the other
    is banked across 128 lanes.
  * Qwen2.5-Coder / Math, QwQ and Qwen3-Embedding are the Qwen2 and Qwen3
    classes at other shapes, so a preset here already describes them.

``_assert_character`` cashes each claim above against the built model.  Without
it a preset can pass while proving nothing -- "qwen3 runs" is worth nothing if
q_norm silently did not exist.

Weights and inputs are bfloat16 by default (``--dtype float32`` for the old
run).  ``--part layer`` runs the preset's first decoder layer alone
(tests/one_layer.py), on ``--seq S`` or on one ``--decode S`` step after a KV
cache.

    source /workspace/torchsim-env.sh
    python tests/models/Qwen/test_qwen.py --preset 3-8b
    python tests/models/Qwen/test_qwen.py --preset 3-8b --part layer --decode 1024

WHAT THIS FOUND: one defect, in this repo rather than in Qwen.  Qwen3's q_norm
fuses with rope into a PERSISTENT reduction over head_dim, and 27 live
scratchpad tiles put it 1625120 bytes/lane over a 131072 budget.  The scratchpad
retry in `pytorchsim/backend/codecache.py` answered that by halving R0_BLOCK, which
a persistent reduction writes into its own body and never reads from the launch
-- so 128, 8 and 1 all measured the identical overflow and the kernel was
refused.  `_shrink_tile` now moves only a block the kernel actually takes as an
argument, and falls back to XBLOCK when a reduction takes none; 3-moe compiles
on the first retry.  Nothing about Qwen was wrong.
"""

import argparse
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_routed_rows, f32_reference
import one_layer


#: One published config per preset, in transformers' field names; `_build_config` cuts the depth to one
#: layer and adds only the runtime knobs. Every Qwen here is SwiGLU (silu) with use_sliding_window False.
_PRESETS = {
    # Qwen/Qwen2.5-7B: n_rep = 7, head_dim 128, SwiGLU 18944.
    "2.5-7b": dict(family="qwen2", vocab_size=152064, hidden_size=3584, intermediate_size=18944,
                   num_attention_heads=28, num_key_value_heads=4, max_position_embeddings=131072,
                   rope_theta=1000000.0, rms_norm_eps=1e-6, tie_word_embeddings=False),

    # Qwen/Qwen1.5-MoE-A2.7B: shared expert + sigmoid gate, norm_topk_prob False.
    "2-moe": dict(family="qwen2_moe", vocab_size=151936, hidden_size=2048, intermediate_size=5632,
                  num_attention_heads=16, num_key_value_heads=16, max_position_embeddings=8192,
                  rope_theta=1000000.0, rms_norm_eps=1e-6, tie_word_embeddings=False,
                  moe_intermediate_size=1408, shared_expert_intermediate_size=5632, num_experts=60,
                  num_experts_per_tok=4, norm_topk_prob=False, decoder_sparse_step=1, mlp_only_layers=[]),

    # Qwen/Qwen3-0.6B: head_dim 128 against 1024 hidden -- decoupled -- and tied.
    "3-0.6b": dict(family="qwen3", vocab_size=151936, hidden_size=1024, intermediate_size=3072,
                   num_attention_heads=16, num_key_value_heads=8, head_dim=128, max_position_embeddings=40960,
                   rope_theta=1000000.0, rms_norm_eps=1e-6, tie_word_embeddings=True),

    # Qwen/Qwen3-8B: 4096 hidden, head_dim 128, SwiGLU 12288.
    "3-8b": dict(family="qwen3", vocab_size=151936, hidden_size=4096, intermediate_size=12288,
                 num_attention_heads=32, num_key_value_heads=8, head_dim=128, max_position_embeddings=40960,
                 rope_theta=1000000.0, rms_norm_eps=1e-6, tie_word_embeddings=False),

    # Qwen/Qwen3-30B-A3B: routed experts only, norm_topk_prob True, 32 x 128 = 4096 against 2048 hidden.
    "3-moe": dict(family="qwen3_moe", vocab_size=151936, hidden_size=2048, intermediate_size=6144,
                  num_attention_heads=32, num_key_value_heads=4, head_dim=128, max_position_embeddings=40960,
                  rope_theta=1000000.0, rms_norm_eps=1e-6, tie_word_embeddings=False,
                  moe_intermediate_size=768, num_experts=128, num_experts_per_tok=8, norm_topk_prob=True,
                  decoder_sparse_step=1, mlp_only_layers=[]),

    # Qwen/Qwen3-235B-A22B: 64 x 128 = 8192 against 4096 hidden, n_rep = 16.
    "3-moe-235b": dict(family="qwen3_moe", vocab_size=151936, hidden_size=4096, intermediate_size=12288,
                       num_attention_heads=64, num_key_value_heads=4, head_dim=128, max_position_embeddings=40960,
                       rope_theta=1000000.0, rms_norm_eps=1e-6, tie_word_embeddings=False,
                       moe_intermediate_size=1536, num_experts=128, num_experts_per_tok=8, norm_topk_prob=True,
                       decoder_sparse_step=1, mlp_only_layers=[]),
}

# (rtol, atol) per dtype; the bf16 atol is 3x the worst bf16 eager-vs-Inductor CPU diff at S = 128.
_TOL = {"bfloat16": (5e-2, 0.5), "float32": (1e-2, 1e-2)}
# Share of token rows a bf16 router near-tie may send to other experts (check_routed_rows); fp32 none.
_ROUTED = {"bfloat16": 0.05, "float32": 0.0}

_FAMILIES = {
    "qwen2": ("transformers.models.qwen2.configuration_qwen2", "Qwen2Config",
              "transformers.models.qwen2.modeling_qwen2", "Qwen2Model", "Qwen2ForCausalLM"),
    "qwen2_moe": ("transformers.models.qwen2_moe.configuration_qwen2_moe", "Qwen2MoeConfig",
                  "transformers.models.qwen2_moe.modeling_qwen2_moe", "Qwen2MoeModel", "Qwen2MoeForCausalLM"),
    "qwen3": ("transformers.models.qwen3.configuration_qwen3", "Qwen3Config",
              "transformers.models.qwen3.modeling_qwen3", "Qwen3Model", "Qwen3ForCausalLM"),
    "qwen3_moe": ("transformers.models.qwen3_moe.configuration_qwen3_moe", "Qwen3MoeConfig",
                  "transformers.models.qwen3_moe.modeling_qwen3_moe", "Qwen3MoeModel", "Qwen3MoeForCausalLM"),
}


def _dtype_from_str(name):
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(name, torch.float32)


def _import(module, name):
    import importlib

    return getattr(importlib.import_module(module), name)


def _build_config(preset, seq_len):
    """The preset's published config at one layer; a sequence past its positions is refused.

    Sliding window is off on every config here, and `sliding_window` is cleared as well as the switch.
    Attention is sdpa, the fused kernel the TPU rows are measured on.
    """
    p = dict(_PRESETS[preset])
    cfg_mod, cfg_name, _, _, _ = _FAMILIES[p.pop("family")]
    Config = _import(cfg_mod, cfg_name)
    if seq_len > p["max_position_embeddings"]:
        raise ValueError(f"seq {seq_len} exceeds {preset}'s {p['max_position_embeddings']} positions")
    return Config(
        **p,
        num_hidden_layers=1,
        hidden_act="silu",
        use_cache=False,
        use_sliding_window=False,
        sliding_window=None,
        attn_implementation="sdpa",
    )


def _layer0(model):
    body = model.model if hasattr(model, "model") else model
    return body.layers[0]



def _routing_of(block):
    """(top_k, norm_topk_prob), wherever this transformers keeps them.

    Up to 4.x the sparse block holds both itself. From 5.x the routing is a
    module of its own -- `Qwen2MoeTopKRouter`, `Qwen3MoeTopKRouter` -- and the
    block delegates: `block.gate.top_k`. The QUESTION is the same either way
    and it is the one the preset makes a claim about, so it is asked in one
    place rather than reached for through whichever attribute this version
    happens to have.
    """
    for owner in (block, getattr(block, "gate", None)):
        if owner is not None and hasattr(owner, "top_k"):
            return owner.top_k, getattr(owner, "norm_topk_prob", None)
    return None, None


def _expert_count(block):
    """How many experts this MoE block has, in either spelling.

    A ModuleList of per-expert MLPs up to transformers 4.x; ONE fused module
    from 5.x, holding `gate_up_proj` and `down_proj` as [experts, ...] tensors
    with no `__len__`. The count is the same claim either way, and it is the
    claim the preset makes -- but the SHAPE OF THE GRAPH IS NOT: eight experts
    lower to eight MLPs in the first spelling and to one batched matmul in the
    second, which is why the kernel counts in the docstring are stated against
    the version they were measured on.
    """
    experts = block.experts
    if hasattr(experts, "__len__"):
        return len(experts)
    return getattr(experts, "num_experts", None)


def _assert_character(preset, cfg, model):
    """Fail if the model did not actually get the feature the preset claims.

    A preset is a claim about shape and about which Qwen the block is; this is
    where the claim is cashed.  Every check guards against a run that passes
    without exercising anything the other presets do not already cover.
    """
    p = _PRESETS[preset]
    layer = _layer0(model)
    attn = layer.self_attn
    n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads

    if p["family"] in ("qwen2", "qwen2_moe"):
        # The QKV bias is what makes a Qwen2-family block not a Llama block.
        for name in ("q_proj", "k_proj", "v_proj"):
            assert getattr(attn, name).bias is not None, \
                f"Qwen2-family {name} must carry a bias; this preset is a Llama block otherwise"
        assert attn.o_proj.bias is None, "Qwen2's o_proj is unbiased"
        assert not hasattr(attn, "q_norm"), "q_norm belongs to Qwen3, not to a Qwen2-family block"
    else:
        assert hasattr(attn, "q_norm") and hasattr(attn, "k_norm"), \
            "Qwen3 must apply q_norm/k_norm; without them this is a Qwen2 block with no bias"
        assert attn.q_norm.weight.numel() == head_dim, \
            f"q_norm normalises over head_dim ({head_dim}), got {attn.q_norm.weight.numel()}"
        assert attn.q_proj.bias is None, "Qwen3 drops the QKV bias (attention_bias=False)"

    if preset == "2-moe":
        assert n_rep == 1, f"Qwen1.5-MoE is MHA; got n_rep={n_rep}"
    if preset == "2.5-7b":
        assert cfg.hidden_size == 3584 and cfg.intermediate_size == 18944, \
            "2.5-7b preset must run at the real 7B width"
        assert n_rep == 7, f"2.5-7b must exercise the odd-prime GQA repeat, got n_rep={n_rep}"
        assert head_dim == 128, f"2.5-7b must run at the real head_dim, got {head_dim}"
    if preset == "3-8b":
        assert cfg.hidden_size == 4096 and head_dim == 128 and cfg.intermediate_size == 12288, \
            "3-8b preset must run at the real Qwen3-8B width"

    if preset in ("3-0.6b", "3-moe", "3-moe-235b"):
        assert cfg.num_attention_heads * head_dim != cfg.hidden_size, \
            ("this preset exists to decouple head_dim from hidden_size; "
             f"heads*head_dim == hidden ({cfg.hidden_size}) means it proves nothing new")

    if p["family"] == "qwen2_moe":
        block = layer.mlp
        assert hasattr(block, "shared_expert") and hasattr(block, "shared_expert_gate"), \
            "the 2-moe preset exists for the gated shared expert; this block has none"
        top_k, norm = _routing_of(block)
        assert _expert_count(block) == p["num_experts"] and top_k == p["num_experts_per_tok"]
        assert norm is False, "Qwen1.5-MoE does not renormalise the top-k weights"
    if p["family"] == "qwen3_moe":
        block = layer.mlp
        assert not hasattr(block, "shared_expert"), \
            "Qwen3-MoE has no shared expert; if this block has one it is a Qwen2-MoE block"
        top_k, norm = _routing_of(block)
        assert _expert_count(block) == p["num_experts"] and top_k == p["num_experts_per_tok"]
        assert norm is True, "Qwen3-MoE renormalises the top-k weights"

    if p["tie_word_embeddings"]:
        body = model.model if hasattr(model, "model") else model
        head = getattr(model, "lm_head", None)
        assert head is not None, "tie check needs the LM head; run this preset with --part lm"
        assert head.weight.data_ptr() == body.embed_tokens.weight.data_ptr(), \
            "tie_word_embeddings was requested but lm_head does not share the embedding storage"


def _out(output):
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (list, tuple)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported output type for comparison: {type(output)}")


@torch.no_grad()
def run_qwen(
    device,
    preset="3-8b",
    part="lm",
    batch=1,
    seq_len=128,
    dtype="bfloat16",
    compile_model=True,
    rtol=None,
    atol=None,
    decode=False,
):
    """The preset's `part` on a prefill of `seq_len` tokens, or with `decode` (--part layer) one step at
    position seq_len - 1 after a KV cache; CPU against `device`, at `dtype`'s `_TOL` unless given.
    lm and body take test_llama3x.py's explicit 4D causal mask, layer the masks the model builds."""
    p = _PRESETS[preset]
    _, _, mod_mod, body_name, lm_name = _FAMILIES[p["family"]]
    cls = _import(mod_mod, body_name if part == "body" else lm_name)

    torch_dtype = _dtype_from_str(dtype)
    tol = _TOL.get(dtype, _TOL["float32"])
    rtol, atol = tol[0] if rtol is None else rtol, tol[1] if atol is None else atol
    cfg = _build_config(preset, seq_len)

    # Seed before construction: config-random weights otherwise differ per run,
    # so the worst element wanders across the threshold and the test is flaky.
    torch.manual_seed(0)
    model_cpu = cls(cfg).to(dtype=torch_dtype).eval()

    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
    print(f"preset={preset} family={p['family']} part={part} layers={cfg.num_hidden_layers} "
          f"hidden={cfg.hidden_size} heads={cfg.num_attention_heads}/{cfg.num_key_value_heads} "
          f"head_dim={head_dim} n_rep={n_rep} interm={cfg.intermediate_size} "
          f"vocab={cfg.vocab_size} seq={seq_len} dtype={dtype}")
    if p["family"].endswith("moe"):
        print(f"  moe: experts={cfg.num_experts} top_k={cfg.num_experts_per_tok} "
              f"moe_interm={cfg.moe_intermediate_size} norm_topk={cfg.norm_topk_prob} "
              f"shared={getattr(cfg, 'shared_expert_intermediate_size', None)}")
    print("model params:", sum(x.numel() for x in model_cpu.parameters()))

    _assert_character(preset, cfg, model_cpu)

    g = torch.Generator().manual_seed(0)
    input_ids = torch.randint(0, cfg.vocab_size, (batch, seq_len), generator=g, dtype=torch.int64)

    if part == "layer":
        cpu_out, npu_out = one_layer.run(model_cpu.model, _layer0(model_cpu), cfg, input_ids, device,
                                         decode=decode, compile_model=compile_model)
    else:
        min_dtype = torch.finfo(torch_dtype).min
        causal_mask = torch.full((seq_len, seq_len), fill_value=min_dtype, dtype=torch_dtype)
        if seq_len > 1:
            causal_mask = torch.triu(causal_mask, diagonal=1)
        attn_mask = causal_mask[None, None, :, :].expand(batch, 1, -1, -1)

        cpu_out = _out(f32_reference(model_cpu)(input_ids=input_ids, attention_mask=attn_mask.float()))

        model_npu = copy.deepcopy(model_cpu).to(device).eval()
        if compile_model:
            model_npu = torch.compile(model_npu, dynamic=False)
        with torch.npu.TOGSimulator():
            npu_out = _out(model_npu(input_ids=input_ids.to(device),
                                     attention_mask=attn_mask.to(device)))

    row_share = _ROUTED.get(dtype, 0.0) if p.get("num_experts") else 0.0
    check_routed_rows(f"Qwen {part} ({preset})", npu_out, cpu_out, rtol, atol, row_share)
    print("Max diff > ", torch.max(torch.abs(npu_out.cpu() - cpu_out)))
    print("Qwen Simulation Done")


# THE GATE: what the sweep runs when it runs this file with no arguments.
#
# TWO PRESETS, NOT ONE, because one Qwen preset cannot carry the file's claim.
# Every other model here has a single architecture and gates a width; this file
# gates a family whose members differ from each other, so the gate has to
# straddle the difference:
#
#   3-8b    Qwen3 at its real 8B width -- q_norm/k_norm, head_dim 128, no bias.
#   2-moe   the Qwen2-family QKV BIAS (Qwen2MoeAttention hardcodes it, exactly
#           as Qwen2Attention does) AND the routed + shared-expert MoE block.
#
# Between them: both attention variants, both bias conventions, the real Qwen3
# width, and the MoE routing.
#
# What the gate therefore does NOT hold, and a command holds instead:
#   --preset 2.5-7b   n_rep=7 at the real 7B width
#   --preset 3-moe    Qwen3-MoE's no-shared-expert block
#   --preset 3-moe-235b --part layer    the same block at the 235B's widths
#   --preset 3-0.6b   head_dim decoupled from hidden_size
# Adding them would lengthen the entry for coverage that moves with the same
# block the gate already runs.
_GATE = ("3-8b", "2-moe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qwen 1.5-MoE/2.5/3 end to end on the Triton route")
    parser.add_argument("--preset", type=str, default=None, choices=sorted(_PRESETS),
                        help=f"one preset; the default runs the gate ({', '.join(_GATE)})")
    parser.add_argument("--part", type=str, default="lm", choices=["lm", "body", "layer"],
                        help="lm = ...ForCausalLM (adds the vocab projection); body = ...Model; "
                             "layer = the first decoder layer alone")
    parser.add_argument("--batch", type=int, default=1)
    one_layer.add_grid_args(parser)
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--no-compile", dest="compile", action="store_false", default=True)
    parser.add_argument("--rtol", type=float, default=None, help="default: _TOL of --dtype")
    parser.add_argument("--atol", type=float, default=None, help="default: _TOL of --dtype")
    args = parser.parse_args()
    if args.decode is not None and args.part != "layer":
        parser.error("--decode runs with --part layer")

    sys.path.append(os.environ.get("TORCHSIM_DIR", "/workspace/PyTorchSim"))

    for preset in ([args.preset] if args.preset else _GATE):
        run_qwen(
            torch.device("npu:0"),
            preset=preset,
            part=args.part,
            batch=args.batch,
            seq_len=args.decode or args.seq,
            decode=args.decode is not None,
            dtype=args.dtype,
            compile_model=args.compile,
            rtol=args.rtol,
            atol=args.atol,
        )
