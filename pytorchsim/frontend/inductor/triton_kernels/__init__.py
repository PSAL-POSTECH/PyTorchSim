"""The ops npu lowers itself, one module an op family, each an NpuLowering (inductor/lowering.py): a Triton
kernel of its own, launched with the one config its plan picks, or aten ops it computes on the device; and the
scratchpad budget kernels fit."""

from triton._utils import TRITON_MAX_TENSOR_NUMEL

from pytorchsim import config
from pytorchsim.backend.compiler_bridge import compiler_contract


def install():
    """Put every op npu lowers itself in user_lowerings; TORCHSIM_KVCACHE_LAYOUT picks the attention
    variant."""
    from pytorchsim.frontend.inductor import lowering

    from . import (attention, attention_tokenwise, depthwise_conv, filled_rows, grouped_mm,
                   ragged_paged_attention_decode, ragged_paged_attention_prefill, sort, topk)

    tokenwise = config.CONFIG_KVCACHE_LAYOUT == "tokenwise"
    lowering.install([attention_tokenwise.TOKENWISE_SDPA if tokenwise else attention.FUSED_SDPA,
                      attention.SDPA_IN_PARTS,
                      grouped_mm.GROUPED_MM, sort.SORT, topk.TOPK, depthwise_conv.DEPTHWISE,
                      filled_rows.FILLED_ROWS,
                      ragged_paged_attention_decode.RPA_DECODE, ragged_paged_attention_prefill.RPA_PREFILL])


def fits_scratchpad(tiles):
    """Whether the [rows, cols, bytes] `tiles`, no buffer reused, fit one lane's scratchpad budget (PTB's
    scratchpad.tile_lane_bytes per tile), and each is a tensor Triton builds."""
    lanes, tile_lane_bytes = int(config.CONFIG_MACHINE.vector_lanes), compiler_contract("scratchpad").tile_lane_bytes
    return (all(r * c <= TRITON_MAX_TENSOR_NUMEL for r, c, _ in tiles)
            and sum(tile_lane_bytes((r, c), b, lanes) for r, c, b in tiles) <= int(config.CONFIG_MACHINE.spad_budget))
