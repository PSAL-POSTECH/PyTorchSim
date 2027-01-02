"""torchsim.strips_conv2d by a template: a tap of the kernel is a dot, whose rows are a pixel of each strip of an image
side by side in a lane. A tap past a strip's own columns reads the next strip's first ones."""

import torch
from torch._inductor import ir
from torch._inductor.lowering import user_lowerings
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate, autotune_select_algorithm
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.backend import compiler_bridge
from pytorchsim.frontend.decomposition import convolution  # noqa: F401
from pytorchsim.frontend.inductor.templates.common import offered, with_spec
from pytorchsim.frontend.inductor.templates.conv_channels_last import tap_tiles

SOURCE = r"""
from triton.experimental.gluon.language import BlockedLayout
from triton.language.extra.pytorchsim import layout_constraint
{{def_kernel(*(["X", "EDGE", "W"] if REACH else ["X", "W"]))}}
    OUT_H = {{size(None, 0)}}
    OUT_W = {{size(None, 2)}}
    OUT_C = {{size(None, 3)}}
    IN_H = {{size("X", 1)}}
    n = tl.program_id(0).to(INDEX_DTYPE)
    oc = tl.program_id(1).to(INDEX_DTYPE) * BLOCK_N + tl.arange(0, BLOCK_N)
    s, q, at = tl.arange(0, BLOCK_S), tl.arange(0, SUBLANES), tl.arange(0, SLOT)
    idx_w, idx_n, idx_c = s[:, None, None, None], (n * SUBLANES + q)[None, None, :, None], oc[None, None, None, :]
    idx_q, idx_k = q[None, None, :, None], at[None, None, None, :]
    {{epilogue_inputs("idx_c")}}
    for rest in tl.static_range({{2 if TILES_H > 1 else 1}}):
        for tile in range(rest, {{TILES_H}} if rest else 1):
            idx_h = (tile * BLOCK_H + tl.arange(0, BLOCK_H))[None, :, None, None]
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
{% for i in range(KERNEL_H) %}
            ih = idx_h * STRIDE_H + {{i - PADDING_H}}
            inside = (ih >= 0) & (ih < IN_H) & (idx_h < OUT_H) & (idx_w < OUT_W) & (idx_k < IN_CHANNELS)
{% for j in range(KERNEL_W) %}
            iw = idx_w * STRIDE_W + {{j}}
            x = tl.load(
                X + idx_k * {{stride("X", 0)}} + ih * {{stride("X", 1)}} + n * {{stride("X", 2)}}
                + idx_q * {{stride("X", 3)}} + iw * {{stride("X", 4)}},
                mask=inside{% if j >= STRIDE_W %} & (iw < PLACES){% endif %}, other=0.0)
{% if j >= STRIDE_W %}
            edge = tl.load(
                EDGE + idx_k * {{stride("EDGE", 0)}} + ih * {{stride("EDGE", 1)}} + n * {{stride("EDGE", 2)}}
                + idx_q * {{stride("EDGE", 3)}} + (iw - PLACES) * {{stride("EDGE", 4)}},
                mask=inside & (iw >= PLACES) & (idx_q < SUBLANES - 1), other=0.0)
            x = tl.where(iw < PLACES, x, edge)
{% endif %}
            w = tl.load(
                W + at[:, None] * {{stride("W", 1)}} + oc[None, :] * {{stride("W", 0)}}
                + {{i}} * {{stride("W", 2)}} + {{j}} * {{stride("W", 3)}},
                mask=(at < IN_CHANNELS)[:, None] & (oc < OUT_C)[None, :], other=0.0)
            acc = tl.dot(x.reshape(BLOCK_M, SLOT), w, acc, allow_tf32=ALLOW_TF32)
{% endfor %}
{% endfor %}
            acc = layout_constraint(acc.reshape(BLOCK_S, BLOCK_H, SUBLANES, BLOCK_N),
                                    BlockedLayout([1, 1, 1, 1], [1, 1, 1, {{LANES}}], [1, 1, 1, 1], [2, 1, 0, 3]))
            mask = (idx_h < OUT_H) & (idx_w < OUT_W) & (idx_c < OUT_C)
            {{store_output(("idx_h", "idx_n", "idx_w", "idx_c"), "acc", "mask", indent_width=12,
                           val_shape=("BLOCK_S", "BLOCK_H", "SUBLANES", "BLOCK_N"))}}
"""


@SymbolicGridFn
def grid(h, n, w, c, meta, *, cdiv):
    """A program per image, by tiles of output channels."""
    return n // meta["SUBLANES"], cdiv(c, meta["BLOCK_N"]), 1


template = TritonTemplate(name="strips_conv2d", grid=grid, source=SOURCE)


def takes(channels, out, kernel, size):
    """Whether a tile of the template fits for a convolution of these channels of elements of `size` bytes, its result
    `out`, [rows, strips, columns, channels], and its kernel: of one image, and of more channels than half a tile's
    rows, as the strips lie over the lanes, not the channels, of fewer."""
    sublanes = compiler_bridge.compiler_contract("scratchpad").SUBLANES
    return out[1] == sublanes and min(channels, out[3]) > sublanes // 2 and bool(_tiles(channels, out, kernel, size))


def _tiles(channels, out, kernel, size):
    rows, _, columns, made = out
    return tap_tiles(channels, (rows, columns, made), *kernel, size)


def _lower(strips, edge, weight, stride, padding):
    inputs = [x for x in (strips, edge, weight) if x is not None]
    for x in inputs:
        x.realize()
    size = [int(n) for n in V.current_node.meta["val"].shape]
    layout = ir.FixedLayout(strips.get_device_or_error(), strips.get_dtype(), size,
                            ir.FlexibleLayout.contiguous_strides(size))
    (channels, _, _, count, places), kernel = ([int(n) for n in x.get_size()] for x in (strips, weight))
    choices = []
    for tile in _tiles(channels, size, kernel[2:], strips.get_dtype().itemsize)[:offered()]:
        with_spec(template, template.maybe_append_choice)(
            choices, input_nodes=[x.data for x in inputs], layout=layout, num_stages=1, num_warps=4, SUBLANES=count,
            REACH=edge is not None, PLACES=places, IN_CHANNELS=channels, KERNEL_H=kernel[2], KERNEL_W=kernel[3],
            STRIDE_H=stride[0], STRIDE_W=stride[1], PADDING_H=padding, ALLOW_TF32=False,
            LANES=int(config.CONFIG_MACHINE.vector_lanes), **tile)
    made, _ = autotune_select_algorithm("strips_conv2d", choices, [x.data for x in inputs], layout)
    made.data.data.origin_node = V.current_node
    return made


def install():
    user_lowerings[torch.ops.torchsim.strips_conv2d.default] = _lower
