"""The npu's channels-last conv2d template. Where no tap of a pixel is padding, a kernel row's taps are one run of
KERNEL_W * C values in memory, read by one load a kernel row; the border columns, whose runs the padding cuts, are
a small tile of their own. Offered in place of Inductor's conv2d template, which gathers a tap a pixel at a time."""

from torch._inductor import ir
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate

from pytorchsim import config
from pytorchsim.frontend.inductor.templates.common import (
    TRITON_MAX_TENSOR_NUMEL, fits_scratchpad, next_power_of_2, offered, tog_takes_masked_rows)

logger = config.setup_logger()

MAX_LOADS = 56
MIN_ROWS = 2
INDEX_VECTORS = 4
NORM_VECTORS = 4

SOURCE = r"""
{%- macro joined(names) -%}
{%- if names|length == 1 -%}{{names[0]}}
{%- else -%}tl.join({{joined(names[:names|length // 2])}}, {{joined(names[names|length // 2:])}}){%- endif -%}
{%- endmacro -%}
{%- macro tiled(names, down, across, rows) -%}
{%- set split, end = across.bit_length(), (down * across).bit_length() -%}
{%- set order = range(end, split, -1)|list + [0] + range(split, 1, -1)|list + [1] -%}
{%- if names|length == 1 -%}{{names[0]}}
{%- else -%}{{joined(names)}}.permute({{order|join(", ")}}).reshape({{down}} * {{rows}}, {{across}} * SLOT){%- endif -%}
{%- endmacro -%}
{%- set run = KERNEL_W * IN_CHANNELS -%}
{%- set by_rows = "BlockedLayout([1, 1, 1], [1, 1, %d], [1, 1, 1], [1, 0, 2])" % LANES -%}
from triton.experimental.gluon.language import BlockedLayout
from triton.language.extra.pytorchsim import layout_constraint
{{def_kernel("X", "W")}}
    OUT_H = {{size(None, 1)}}
    OUT_W = {{size(None, 2)}}
    OUT_C = {{size(None, 3)}}
    IN_H = {{size("X", 2)}}
    stride_xn = {{stride("X", 0)}}
    stride_xh = {{stride("X", 2)}}
    stride_xw = {{stride("X", 3)}}
    stride_wc_out = {{stride("W", 0)}}
    stride_wh = {{stride("W", 2)}}

    tiles_h = tl.cdiv(OUT_H, BLOCK_H)
    tile = tl.program_id(0).to(INDEX_DTYPE)
    idx_n = tile // tiles_h
    oh = (tile % tiles_h) * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = tl.arange(0, BLOCK_W)
    oc = tl.program_id(1).to(INDEX_DTYPE) * BLOCK_N + tl.arange(0, BLOCK_N)
    at = tl.arange(0, SLOT)
    ih = oh * STRIDE_H - PADDING_H
    iw = ow * STRIDE_W - PADDING_W
    x_base = X + idx_n * stride_xn
{% if TAPS %}
{% for i in range(KERNEL_H) %}
{% for j in range(KERNEL_W) %}
    x_{{i * KERNEL_W + j}} = tl.load(
        x_base + (ih + {{i}})[:, None, None] * stride_xh + (iw + {{j}})[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + {{i}} >= 0) & (ih + {{i}} < IN_H))[:, None, None]
        & ((iw + {{j}} >= 0) & (iw + {{j}} < {{IN_WIDTH}}))[None, :, None],
        other=0.0).reshape(BLOCK_M, SLOT)
{% endfor %}
{% endfor %}
    aw = tl.arange(0, TAPS * SLOT)
{% for i in range(0, KERNEL_H, ROWS) %}
    w_{{i}} = tl.load(W + (aw + {{i * run}})[:, None] + oc[None, :] * stride_wc_out,
                      mask=(aw < {{ROWS * run}})[:, None] & (oc < OUT_C)[None, :], other=0.0)
{% endfor %}
{% else %}
{% for i in range(KERNEL_H) %}
    x_{{i}} = tl.load(
        x_base + (ih + {{i}})[:, None, None] * stride_xh + iw[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + {{i}} >= 0) & (ih + {{i}} < IN_H))[:, None, None]
        & ((ow >= INNER_FROM) & (ow < INNER_TO))[None, :, None] & (at < {{run}})[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)
{% endfor %}
{% for i in range(0, KERNEL_H, ROWS) %}
{% set rows = ROWS if i + ROWS <= KERNEL_H else LAST_ROWS %}
    kh = tl.arange(0, {{rows}}) + {{i}}
    w_{{i}} = tl.load(
        W + kh[:, None, None] * stride_wh + at[None, :, None] + oc[None, None, :] * stride_wc_out,
        mask=(kh < KERNEL_H)[:, None, None] & (at < {{run}})[None, :, None] & (oc < OUT_C)[None, None, :],
        other=0.0).reshape({{rows}} * SLOT, BLOCK_N)
{% endfor %}
{% endif %}
{% for q in range(BORDER) %}
{% set first = (q if q < INNER_FROM else q - INNER_FROM + INNER_TO) * STRIDE_W - PADDING_W %}
{% set low = [0, -first * IN_CHANNELS]|max %}
{% set high = [run, (IN_WIDTH - first) * IN_CHANNELS]|min %}
{% for i in range(KERNEL_H) %}
    b_{{i}}_{{q}} = tl.load(
        x_base + (ih + {{i}})[:, None] * stride_xh + (at + {{first * IN_CHANNELS}})[None, :],
        mask=((ih + {{i}} >= 0) & (ih + {{i}} < IN_H))[:, None]
        & ((at >= {{low}}) & (at < {{high}}))[None, :],
        other=0.0)
{% endfor %}
{% endfor %}

    mask_c = (oc < OUT_C)[None, None, :]
    idx_c = oc[None, None, :]
    {{epilogue_inputs("idx_c")}}
    for part in tl.static_range({{2 if BORDER else 1}}):
        if part == 0:
            idx_h = oh[:, None, None]
            idx_w = ow[None, :, None]
            mask = (idx_h < OUT_H) & ((idx_w >= INNER_FROM) & (idx_w < INNER_TO)) & mask_c
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            none = tl.zeros((BLOCK_M, SLOT), dtype=x_0.dtype)
{% for i in range(0, KERNEL_H if TAPS else 0, ROWS) %}
{% set names = [] %}
{% for r in range(TAPS) %}
{% set _ = names.append("x_%d" % (i * KERNEL_W + r) if r < ROWS * KERNEL_W else "none") %}
{% endfor %}
            acc = tl.dot({{tiled(names, 1, TAPS, "BLOCK_M")}}, w_{{i}}, acc, allow_tf32=ALLOW_TF32)
{% endfor %}
{% for i in range(0, 0 if TAPS else KERNEL_H, ROWS) %}
{% set rows = ROWS if i + ROWS <= KERNEL_H else LAST_ROWS %}
{% set names = [] %}
{% for r in range(i, i + rows) %}
{% set _ = names.append("x_%d" % r if r < KERNEL_H else "none") %}
{% endfor %}
            acc = tl.dot({{tiled(names, 1, rows, "BLOCK_M")}}, w_{{i}}, acc, allow_tf32=ALLOW_TF32)
{% endfor %}
            acc = layout_constraint(acc.reshape(BLOCK_H, BLOCK_W, BLOCK_N),
                                    {{by_rows}})
{% if BORDER %}
        else:
            side = tl.arange(0, BORDER_BLOCK)
            side = tl.where(side < INNER_FROM, side, side - INNER_FROM + INNER_TO)
            idx_h = oh[None, :, None]
            idx_w = side[:, None, None]
            mask = (idx_h < OUT_H) & (idx_w < OUT_W) & mask_c
            acc = tl.zeros((BORDER_BLOCK * BLOCK_H, BLOCK_N), dtype=tl.float32)
            none = tl.zeros((BLOCK_H, SLOT), dtype=x_0.dtype)
{% for i in range(0, KERNEL_H, ROWS) %}
{% set rows = ROWS if i + ROWS <= KERNEL_H else LAST_ROWS %}
{% set names = [] %}
{% for q in range(BORDER_BLOCK) %}
{% for r in range(i, i + rows) %}
{% set _ = names.append("b_%d_%d" % (r, q) if q < BORDER and r < KERNEL_H else "none") %}
{% endfor %}
{% endfor %}
            acc = tl.dot({{tiled(names, BORDER_BLOCK, rows, "BLOCK_H")}}, w_{{i}}, acc, allow_tf32=ALLOW_TF32)
{% endfor %}
            acc = layout_constraint(acc.reshape(BORDER_BLOCK, BLOCK_H, BLOCK_N),
                                    {{by_rows}})
{% endif %}
        {{store_output(("idx_n", "idx_h", "idx_w", "idx_c"), "acc", "mask", indent_width=8,
                       val_shape=("acc.shape[0]", "acc.shape[1]", "BLOCK_N"))}}
"""


@SymbolicGridFn
def grid(n, h, w, c, meta, *, cdiv):
    """A program per BLOCK_H whole output rows of each batch, by tiles of output channels."""
    return n * cdiv(h, meta["BLOCK_H"]), cdiv(c, meta["BLOCK_N"]), 1


conv_channels_last_template = TritonTemplate(name="convolution2d_channels_last", grid=grid, source=SOURCE)


class ChannelsLastLayout(ir.FixedLayout):
    """A conv2d's output as the contiguous [N, H, W, C] tensor this template writes: an epilogue's loops run in the
    order of memory, and Inductor fuses the two only where they agree."""


def output_layout(x, weight, layout, stride, padding, dilation, transposed, output_padding, groups):
    """ChannelsLastLayout for a conv2d this template takes, else `layout`, Inductor's; the arguments are conv_layout's
    but the bias. It takes none of a graph Inductor keeps contiguous, whose inputs are laid out again in the output's
    order."""
    from torch._inductor.virtualized import V
    kernel = _ints(weight.get_size()[2:])
    if (not V.graph.layout_opt or len(kernel) != 2 or transposed or any(d != 1 for d in dilation)
            or all(v == 1 for v in (*kernel, *stride))):
        return layout
    conv = dict(KERNEL_H=kernel[0], KERNEL_W=kernel[1], STRIDE_H=stride[0], STRIDE_W=stride[1], PADDING_H=padding[0],
                PADDING_W=padding[1], GROUPS=groups)
    n, c, h, w = layout.size
    size = [n, h, w, c]
    taken = ChannelsLastLayout(layout.device, layout.dtype, size, ir.FlexibleLayout.contiguous_strides(size))
    why, _ = plan((x, weight), taken, conv)
    if why is not None:
        logger.info("[conv_channels_last] Inductor's conv2d template: %s", why)
    return layout if why is not None else taken


def append_choices(choices, append, *, input_nodes, layout, **conv):
    """Append this template's choices for the conv2d `conv` (Inductor's conv2d template's kwargs) once a lowering, by
    `append`; False where output_layout left the output to Inductor's template."""
    if not isinstance(layout, ChannelsLastLayout):
        return False
    if any(c.name.startswith(conv_channels_last_template.name) for c in choices):
        return True
    _, tiles = plan(input_nodes, layout, conv)
    shared = {k: v for k, v in conv.items() if not k.startswith("BLOCK_") and k not in ("GROUPS", "UNROLL")}
    for tile in tiles[:offered()]:
        append(choices, input_nodes=input_nodes, layout=layout, **shared, **tile)
    return True


def is_channels_last(channels, width, stride):
    """Whether a [_, C, H, W] tensor of `stride` has a pixel's channels together and a row's pixels one after another;
    an axis of one element has no order."""
    return (channels == 1 or stride[1] == 1) and (width == 1 or stride[3] == channels)


def plan(input_nodes, layout, conv):
    """(why this template does not take the conv, or None; its tiles as template kwargs, best first)."""
    x, w = input_nodes
    if conv["GROUPS"] != 1:
        return f"{conv['GROUPS']} groups", None
    try:
        (_, c, h, width), out = (_ints(x.get_size()), _ints(layout.size))
        x_stride, w_stride = _ints(x.get_stride()), _ints(w.get_stride())
    except TypeError as e:
        return f"a size that is not static ({e})", None
    kh, kw = conv["KERNEL_H"], conv["KERNEL_W"]
    if not (is_channels_last(c, width, x_stride) and is_channels_last(c, kw, w_stride)):
        return "an input or weights not channels last", None
    stride, pad = conv["STRIDE_W"], conv["PADDING_W"]
    inner = -(-pad // stride), min(out[2], (width - kw + pad) // stride + 1)
    if inner[0] >= inner[1]:
        return "no output column clear of the padding", None
    size = x.get_dtype().itemsize
    by_tap = _tap_tiles(c, out, kh, kw, size) if kh == 1 or w_stride[2] == kw * c else []
    tiles = by_tap[:2] + _tiles(c, out, kh, kw, inner, size)
    if not tiles:
        return "no tile of its rows fits the scratchpad budget or the loads of a work-item", None
    if kh > 1 and not tog_takes_masked_rows():
        tiles = [t for t in tiles if t["BLOCK_H"] >= out[1]]
        if not tiles:
            return "no tile of the whole image, the one the compiler builds a tile graph of", None
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    return None, [dict(t, IN_CHANNELS=c, IN_WIDTH=width, LANES=lanes) for t in tiles]


def _tap_tiles(c, out, kh, kw, size):
    """The tiles of the form that loads a tap at a time, border columns with the rest, and joins the taps of the whole
    kernel or of a kernel row along a dot's K, that fit as _tiles' do, least read and fewest dots first; none for
    channels that are no power of two of whole lane tiles, or more taps than a work-item may load."""
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    _, oh, ow, oc = out
    if c % lanes or c != next_power_of_2(c) or kh * kw + 1 > MAX_LOADS:
        return []
    bw, priced = next_power_of_2(ow), []
    for rows in dict.fromkeys((kh, 1)):
        taps, dots = next_power_of_2(rows * kw), kh // rows
        for bh in (1 << i for i in range(next_power_of_2(oh).bit_length())):
            m = bh * bw
            for bn in _channel_blocks(oc, lanes):
                tiles = [*[(taps * c, bn, size), (m, taps * c, size)] * dots, (m, bn, 4), (m, bn, size),
                         *[(m, 1, 4)] * INDEX_VECTORS, *[(m, bn, 4)] * NORM_VECTORS, (m, bn, size)]
                if (m < max(MIN_ROWS, min(lanes, next_power_of_2(oh) * bw)) or not fits_scratchpad(tiles)
                        or taps * c * max(m, bn) > TRITON_MAX_TENSOR_NUMEL):
                    continue
                down, across = _cdiv(oh, bh), _cdiv(oc, bn)
                priced.append((((across * m * down + down * bn * across) * kh * kw * c, dots), dict(
                    BLOCK_H=bh, BLOCK_W=bw, BLOCK_M=m, BLOCK_N=bn, SLOT=c, ROWS=rows, LAST_ROWS=rows, TAPS=taps,
                    INNER_FROM=0, INNER_TO=ow, BORDER=0, BORDER_BLOCK=0)))
    return [tile for _, tile in sorted(priced, key=lambda p: p[0])]


def _tiles(c, out, kh, kw, inner, size):
    """The tiles that fit with a batch norm and a residual fused, none worse than another in both what it reads and
    the output it pads, least read first: whole output rows, and a kernel row a dot, or as many as four lane tiles
    of K (two an array) take."""
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    _, oh, ow, oc = out
    run, bw = kw * c, next_power_of_2(ow)
    slot = max(next_power_of_2(run), lanes)
    rows = min(max(1, 4 * lanes // slot), next_power_of_2(kh))
    last = next_power_of_2(kh % rows) if kh % rows else rows
    border = inner[0] + ow - inner[1]
    if kh + _cdiv(kh, rows) + border * kh > MAX_LOADS:
        return []
    priced = []
    for bh in (1 << i for i in range(next_power_of_2(oh).bit_length())):
        side = max(next_power_of_2(border), MIN_ROWS // bh) if border else 0
        for bn in _channel_blocks(oc, lanes):
            tiles = [(rows * slot, bn, size)] * _cdiv(kh, rows)
            for m, loads in ((bh * bw, [(bh * bw, slot, size)] * kh), (side * bh, [(bh, slot, size)] * border * kh)):
                tiles += [*loads, *[(m, rows * slot, size)] * (_cdiv(kh, rows) if m != bh * bw or rows > 1 else 0),
                          (m, slot, size), (m, bn, 4), (m, bn, size), *[(m, 1, 4)] * INDEX_VECTORS,
                          *[(m, bn, 4)] * NORM_VECTORS, (m, bn, size)] if m else []
            if bh * bw < max(MIN_ROWS, min(lanes, next_power_of_2(oh) * bw)) or not fits_scratchpad(tiles):
                continue
            down, across = _cdiv(oh, bh), _cdiv(oc, bn)
            priced.append(((across * kh * run * oh * ow + down * kh * run * oc, down * bh * bw * across * bn), dict(
                BLOCK_H=bh, BLOCK_W=bw, BLOCK_M=bh * bw, BLOCK_N=bn, SLOT=slot, ROWS=rows, LAST_ROWS=last,
                TAPS=0, INNER_FROM=inner[0], INNER_TO=inner[1], BORDER=border, BORDER_BLOCK=side)))
    best = []
    for (_, padded), tile in sorted(priced, key=lambda p: p[0]):
        if not best or padded < best[-1][0]:
            best.append((padded, tile))
    return [tile for _, tile in best]


def _channel_blocks(channels, lanes):
    """The powers of two a tile of `channels` output channels may take, a lane tile (or all of fewer) and up."""
    top = next_power_of_2(channels)
    low = min(lanes, top)
    return [low << i for i in range((top // low).bit_length())]


def _ints(values):
    """`values` as ints; a TypeError for one that is symbolic."""
    return [int(v) for v in values]


def _cdiv(a, b):
    return -(-a // b)
