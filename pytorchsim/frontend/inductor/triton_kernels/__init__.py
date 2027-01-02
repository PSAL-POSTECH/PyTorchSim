"""The ops npu lowers itself, one module an op family, each an NpuLowering (inductor/lowering.py): a Triton
kernel of its own, launched with the one config its plan picks, or aten ops it computes on the device; and the
scratchpad budget kernels fit."""

from torch._inductor.runtime.hints import TRITON_MAX_TENSOR_NUMEL

from pytorchsim import config
from pytorchsim.backend.compiler_bridge import compiler_contract


def install():
    """Put every op npu lowers itself in user_lowerings; TORCHSIM_KVCACHE_LAYOUT picks the attention
    variant."""
    from pytorchsim.frontend.inductor import lowering

    from . import (attention, attention_tokenwise, depthwise_conv, gmm_v2, grouped_mm, ragged_paged_attention_decode,
                   ragged_paged_attention_prefill, sort, topk)

    tokenwise = config.CONFIG_KVCACHE_LAYOUT == "tokenwise"
    lowering.install([attention_tokenwise.TOKENWISE_SDPA if tokenwise else attention.FUSED_SDPA,
                      grouped_mm.GROUPED_MM, gmm_v2.GMM_V2, sort.SORT, topk.TOPK, depthwise_conv.DEPTHWISE,
                      ragged_paged_attention_decode.RPA_DECODE, ragged_paged_attention_prefill.RPA_PREFILL])


def fits_scratchpad(tiles, alone=False):
    """Whether the [rows, cols, bytes] `tiles`, no buffer reused, fit one lane's scratchpad budget (a whole lane for
    the program of a launch `alone`) by PTB's scratchpad.tile_lane_bytes, and each is a tensor Triton builds."""
    machine, tile_lane_bytes = config.CONFIG_MACHINE, compiler_contract("scratchpad").tile_lane_bytes
    lanes, budget = int(machine.vector_lanes), (machine.for_one_program() if alone else machine).spad_budget
    return (all(r * c <= TRITON_MAX_TENSOR_NUMEL for r, c, _ in tiles)
            and sum(tile_lane_bytes((r, c), b, lanes) for r, c, b in tiles) <= int(budget))
