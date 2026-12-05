"""The ops npu lowers itself, one module an op family, each an NpuLowering (inductor/lowering.py): a
Triton kernel of its own or aten ops it computes on the device; and the scratchpad budget kernels fit."""

from pytorchsim import config

_AUTOTUNED = {}


def install():
    """Put every op npu lowers itself in user_lowerings; TORCHSIM_KVCACHE_LAYOUT picks the attention
    variant."""
    from pytorchsim.frontend.inductor import lowering

    from . import attention, attention_tokenwise, depthwise_conv, gemm, grouped_mm, histc, sort, topk

    tokenwise = config.CONFIG_KVCACHE_LAYOUT == "tokenwise"
    lowering.install([attention_tokenwise.TOKENWISE_SDPA if tokenwise else attention.FUSED_SDPA,
                      grouped_mm.GROUPED_MM, sort.SORT, topk.TOPK, depthwise_conv.DEPTHWISE, histc.HISTC,
                      gemm.GEMM])


def autotuned(kernel, configs):
    """`kernel` offered to Inductor with a config per dict of constexprs in `configs`, largest first:
    Triton's own autotune, whose configs the compile drops one by one when they overflow the scratchpad."""
    import triton
    key = (kernel, tuple(tuple(sorted(c.items())) for c in configs))
    if key not in _AUTOTUNED:
        _AUTOTUNED[key] = triton.autotune(configs=[triton.Config(dict(c), num_warps=1, num_stages=1)
                                                   for c in configs], key=[])(kernel)
    return _AUTOTUNED[key]


def lane_bytes(tiles):
    """The most bytes per lane the [rows, cols, bytes] tiles take: no buffer reuse, each
    banked along its shorter axis, at most the lane count."""
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    return sum(rows * cols * nbytes // min(rows, cols, lanes) for rows, cols, nbytes in tiles)


def fits_scratchpad(tiles):
    """Whether `tiles` fit one lane's scratchpad budget, and each is a tensor Triton builds."""
    from pytorchsim.frontend import tiling
    big = tiling.triton_max_numel()
    return (all(r * c <= big for r, c, _ in tiles)
            and lane_bytes(tiles) <= int(config.CONFIG_MACHINE.spad_budget))
