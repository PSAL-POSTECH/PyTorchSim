"""The npu's max_pool2d template: a program is BLOCK_H whole output rows of BLOCK_C channels, a tap one block load, the
taps' maximum a balanced tree. Offered in place of Inductor's loops, whose flattened output index crosses the rows of an
image, so that every element's address is computed and gathered."""

import torch
from torch._inductor import ir
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate, autotune_select_algorithm

from pytorchsim import config
from pytorchsim.frontend.inductor.memory_space_assignment import IN_DRAM
from pytorchsim.frontend.inductor.templates.common import (
    TRITON_MAX_TENSOR_NUMEL, fits_scratchpad, next_power_of_2, of_one_channel, offered)
from pytorchsim.frontend.inductor.templates.conv_channels_last import INDEX_VECTORS, MAX_LOADS, is_channels_last

logger = config.setup_logger()

SOURCE = r"""
{%- macro most(names) -%}
{%- if names|length == 1 -%}{{names[0]}}
{%- else -%}tl.maximum({{most(names[:names|length // 2])}}, {{most(names[names|length // 2:])}}, tl.PropagateNan.ALL)
{%- endif -%}
{%- endmacro -%}
{%- set at_h, at_w, at_c = (1, 2, 3) if CHANNELS_LAST else (2, 3, 1) -%}
from triton.experimental.gluon.language import BlockedLayout
from triton.language.extra.pytorchsim import layout_constraint
{{def_kernel("X")}}
    OUT_H = {{size(None, at_h)}}
    OUT_W = {{size(None, at_w)}}
    OUT_C = {{size(None, at_c)}}
    IN_H = {{size("X", 2)}}
    IN_W = {{size("X", 3)}}

    tiles_h = tl.cdiv(OUT_H, BLOCK_H)
    tile = tl.program_id(0).to(INDEX_DTYPE)
    idx_n = tile // tiles_h
    oh = (tile % tiles_h) * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = tl.arange(0, BLOCK_W)
    oc = tl.program_id(1).to(INDEX_DTYPE) * BLOCK_C + tl.arange(0, BLOCK_C)
    x_base = X + idx_n * {{stride("X", 0)}}
{% set taps = [] %}
{% for i in range(KERNEL_H) %}
{% for j in range(KERNEL_W) %}
{% set _ = taps.append("x_%d_%d" % (i, j)) %}
    ih = oh * STRIDE_H + {{i * DILATION_H - PADDING_H}}
    iw = ow * STRIDE_W + {{j * DILATION_W - PADDING_W}}
    x_{{i}}_{{j}} = tl.load(
        x_base + ih[:, None, None] * {{stride("X", 2)}} + iw[None, :, None] * {{stride("X", 3)}}
        + oc[None, None, :] * {{stride("X", 1)}},
        mask=((ih >= 0) & (ih < IN_H))[:, None, None] & ((iw >= 0) & (iw < IN_W))[None, :, None]
        & (oc < OUT_C)[None, None, :],
        other=float("-inf"))
{% endfor %}
{% endfor %}
    acc = layout_constraint({{most(taps)}}, BlockedLayout([1, 1, 1], {{LANES}}, [1, 1, 1], [1, 0, 2]))
    idx_h = oh[:, None, None]
    idx_w = ow[None, :, None]
    idx_c = oc[None, None, :]
    mask = (idx_h < OUT_H) & (idx_w < OUT_W) & (idx_c < OUT_C)
    {{store_output(("idx_n", "idx_h", "idx_w", "idx_c") if CHANNELS_LAST else ("idx_n", "idx_c", "idx_h", "idx_w"),
                   "acc", "mask", val_shape=("BLOCK_H", "BLOCK_W", "BLOCK_C"))}}
"""


@SymbolicGridFn
def grid(n, a, b, c, meta, *, cdiv):
    """A program per BLOCK_H whole output rows of each batch, by tiles of channels; the output is [N, H, W, C] or
    [N, C, H, W]."""
    h, channels = (a, c) if meta["CHANNELS_LAST"] else (b, a)
    return n * cdiv(h, meta["BLOCK_H"]), cdiv(channels, meta["BLOCK_C"]), 1


max_pool_template = TritonTemplate(name="max_pool2d", grid=grid, source=SOURCE)


def lower(append, x, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False):
    """The pooled [N, C, H, W] values of a max pool's lowering, whose arguments these are, as this template's node, its
    choices added by `append`; None, logged, for a pool left to Inductor's loops."""
    from torch._inductor.lowering import aten, lowerings as L
    why, pool = _pool(x, kernel_size, stride, padding, dilation, ceil_mode)
    if why is None:
        x = ir.ExternKernel.require_stride_order(x, _stride_order(x))
        why, layout, tiles = plan(x, pool)
    if why is not None:
        logger.info("[max_pool] Inductor's loops: %s", why)
        return None
    choices = []
    for tile in tiles[:offered()]:
        append(choices, input_nodes=[x], layout=layout, num_stages=1, num_warps=1,
               **{k: v for k, v in pool.items() if k != "OUT"}, **tile)
    out, _ = autotune_select_algorithm("max_pool2d", choices, [x], layout)
    if not tiles[0]["CHANNELS_LAST"]:
        return out
    out.get_defining_op().annotations[IN_DRAM] = of_one_channel((x, x.get_size()[1]), (out, x.get_size()[1]))
    return L[aten.permute](out, [0, 3, 1, 2])


def _pool(x, kernel_size, stride, padding, dilation, ceil_mode):
    """(why the template takes no such pool, or None; its window as template kwargs and OUT, the output's [H, W])."""
    from torch._inductor.lowering import max_pool_checks, pooling_size
    from torch._inductor.virtualized import V
    if len(x.get_size()) != 4 or len(kernel_size) > 2 or not x.get_dtype().is_floating_point:
        return f"{len(kernel_size)} axes of {len(x.get_size())} pooled, {x.get_dtype()}", None
    if any(user.args[1] != 0 for user in V.graph.current_node.users):
        return "its indices are read", None
    kernel, stride, padding, dilation, _ = max_pool_checks(x, kernel_size, stride, padding, dilation, n_dim=2)
    try:
        _ints(x.get_size())
        out = _ints(pooling_size(x.get_size()[2 + i], i, kernel, stride, padding, ceil_mode, dilation=dilation)[0]
                    for i in range(2))
    except TypeError as e:
        return f"a size that is not static ({e})", None
    return None, dict(OUT=out, KERNEL_H=kernel[0], KERNEL_W=kernel[1], STRIDE_H=stride[0], STRIDE_W=stride[1],
                      PADDING_H=padding[0], PADDING_W=padding[1], DILATION_H=dilation[0], DILATION_W=dilation[1])


def _stride_order(x):
    """Channels last where Inductor lays the pool out so, or the graph's input of it is; else contiguous."""
    from torch._inductor.virtualized import V
    node = V.graph.current_node
    value = node.args[0].meta["val"]
    last = value.is_contiguous(memory_format=torch.channels_last) and not value.is_contiguous()
    return ir.NHWC_STRIDE_ORDER if last or node in V.graph.nodes_prefer_channels_last else [3, 2, 1, 0]


def plan(x, pool):
    """(why this template does not take the pool of `x`, or None; its output's layout; its tiles as template kwargs)."""
    n, c, _, w = _ints(x.get_size())
    last = is_channels_last(c, w, _ints(x.get_stride()))
    oh, ow = pool["OUT"]
    size = [n, oh, ow, c] if last else [n, c, oh, ow]
    layout = ir.FixedLayout(x.get_device(), x.get_dtype(), size, ir.FlexibleLayout.contiguous_strides(size))
    taps = pool["KERNEL_H"] * pool["KERNEL_W"]
    if taps > MAX_LOADS or 0 in size:
        return f"{taps} taps to an output of {size}", None, None
    tiles = _tiles(c, oh, ow, taps, x.get_dtype().itemsize)
    if not tiles:
        return "no tile of its rows fits the scratchpad budget", None, None
    return None, layout, [dict(t, CHANNELS_LAST=last) for t in tiles]


def _tiles(c, oh, ow, taps, size):
    """The tiles of whole output rows that fit, none worse than another in both the output it pads and its programs,
    least padded first."""
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    bw, top = next_power_of_2(ow), next_power_of_2(c)
    by_width = top < lanes // 2 and bw > top
    priced = []
    for bh in (1 << i for i in range(next_power_of_2(oh).bit_length())):
        for bc in (min(lanes, top) << i for i in range((top // min(lanes, top)).bit_length())):
            m = bh * bw
            tiles = [(m, bc, size)] * (taps + 2) + [(m, bc, 4)] + [(m, 1, 4)] * INDEX_VECTORS
            if m * bc > TRITON_MAX_TENSOR_NUMEL or not fits_scratchpad(tiles):
                continue
            programs = -(-oh // bh) * -(-c // bc)
            priced.append(((programs * m * bc, programs), dict(
                BLOCK_H=bh, BLOCK_W=bw, BLOCK_C=bc, LANES=[1, lanes, 1] if by_width else [1, 1, lanes])))
    best = []
    for (_, programs), tile in sorted(priced, key=lambda p: p[0]):
        if not best or programs < best[-1][0]:
            best.append((programs, tile))
    return [tile for _, tile in best]


def _ints(values):
    """`values` as ints; a TypeError for one that is symbolic."""
    return [int(v) for v in values]
