"""The npu's channels-last conv2d template. A tap of the kernel is a dot, of an input folded as XLA folds it (FOLD):
columns far apart lie together, so that the next tap is the same rows at another offset. Where a kernel row's taps fit
one lane tile they are one run in memory, read by one load, and each border column, whose runs the padding cuts, is a
dot of its own put into the rest's. Offered in place of Inductor's conv2d template."""

from torch._inductor import ir
from torch._inductor.runtime.runtime_utils import ceildiv
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate

from pytorchsim import config
from pytorchsim.backend import compiler_bridge
from pytorchsim.frontend.inductor.templates.common import (
    TRITON_MAX_TENSOR_NUMEL, fits_scratchpad, next_power_of_2, offered, tog_takes_masked_rows, with_spec)

logger = config.setup_logger()

MAX_LOADS = 56
MIN_ROWS = 2
INDEX_VECTORS = 4
NORM_VECTORS = 4

FOLD = r"""
{{def_kernel("X")}}
    IN_H = {{size("X", 2)}}
    n = tl.program_id(0).to(INDEX_DTYPE)
    h = tl.program_id(1).to(INDEX_DTYPE) * BLOCK_H + tl.arange(0, BLOCK_H)
    q, c = tl.arange(0, SUBLANES), tl.arange(0, SLOT)
    ih = h - PADDING_H
    idx_h, idx_q, idx_c = h[:, None, None], q[None, :, None], c[None, None, :]
    for idx_strip in tl.static_range({{size(None, 1)}}):
        first = (PADDING_W - idx_strip + APART - 1) // APART if idx_strip < PADDING_W else 0
        end = ({{size("X", 3)}} + PADDING_W - idx_strip + APART - 1) // APART
        x = tl.load(
            X + n * {{stride("X", 0)}} + ih[:, None, None] * {{stride("X", 2)}}
            + (q * APART + idx_strip - PADDING_W)[None, :, None] * {{stride("X", 3)}} + c[None, None, :],
            mask=((ih >= 0) & (ih < IN_H))[:, None, None] & ((q >= first) & (q < end))[None, :, None]
            & (c < {{size("X", 1)}})[None, None, :],
            other=0.0)
        mask = (idx_h < {{size(None, 2)}}) & (idx_c < {{size(None, 4)}})
        {{store_output(("n", "idx_strip", "idx_h", "idx_q", "idx_c"), "x", "mask", indent_width=8,
                       val_shape=("BLOCK_H", "SUBLANES", "SLOT"))}}
"""

SOURCE = r"""
{%- macro joined(names) -%}
{%- if names|length == 1 -%}{{names[0]}}
{%- else -%}tl.join({{joined(names[:names|length // 2])}}, {{joined(names[names|length // 2:])}}){%- endif -%}
{%- endmacro -%}
{%- macro tiled(names, across, rows) -%}
{%- set order = [0] + range(across.bit_length(), 1, -1)|list + [1] -%}
{%- if names|length == 1 -%}{{names[0]}}
{%- else -%}{{joined(names)}}.permute({{order|join(", ")}}).reshape({{rows}}, {{across}} * SLOT){%- endif -%}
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

{% if STRIPS %}
    stride_xs = {{stride("X", 1)}}
    x_base = X + tl.program_id(0).to(INDEX_DTYPE) * stride_xn
    idx_n = tl.program_id(0).to(INDEX_DTYPE)
    s, q = tl.arange(0, BLOCK_S), tl.arange(0, SUBLANES)
    oc = tl.program_id(1).to(INDEX_DTYPE) * BLOCK_N + tl.arange(0, BLOCK_N)
    at = tl.arange(0, SLOT)
    idx_c = oc[None, None, None, :]
    idx_w = q[None, None, :, None] * STRIPS + s[:, None, None, None]
    {{epilogue_inputs("idx_c")}}
    for rest in tl.static_range({{2 if TILES_H > 1 else 1}}):
        for tile in range(rest, {{TILES_H}} if rest else 1):
            oh = tile * BLOCK_H + tl.arange(0, BLOCK_H)
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
{% for i in range(KERNEL_H) %}
{% for j in range(KERNEL_W) %}
            x = tl.load(
                x_base + (s * STRIDE_W + {{j}})[:, None, None, None] * stride_xs
                + (oh * STRIDE_H + {{i}})[None, :, None, None] * stride_xh
                + q[None, None, :, None] * stride_xw + at[None, None, None, :],
                mask=(s < STRIPS)[:, None, None, None] & (oh < OUT_H)[None, :, None, None]
                & (at < {{size("X", 4)}})[None, None, None, :],
                other=0.0).reshape(BLOCK_M, SLOT)
            w = tl.load(W + (at + {{(i * KERNEL_W + j) * IN_CHANNELS}})[:, None] + oc[None, :] * stride_wc_out,
                        mask=(at < {{IN_CHANNELS}})[:, None] & (oc < OUT_C)[None, :], other=0.0)
            acc = tl.dot(x, w, acc, allow_tf32=ALLOW_TF32)
{% endfor %}
{% endfor %}
            acc = layout_constraint(acc.reshape(BLOCK_S, BLOCK_H, SUBLANES, BLOCK_N),
                                    BlockedLayout([1, 1, 1, 1], [1, 1, 1, {{LANES}}], [1, 1, 1, 1], [2, 1, 0, 3]))
            idx_h = oh[None, :, None, None]
            mask = (s < STRIPS)[:, None, None, None] & (idx_h < OUT_H) & (idx_w < OUT_W) & (idx_c < OUT_C)
            {{store_output(("idx_n", "idx_h", "idx_w", "idx_c"), "acc", "mask", indent_width=12,
                           val_shape=("BLOCK_S", "BLOCK_H", "SUBLANES", "BLOCK_N"))}}
{% else %}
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
{% if BORDER %}
    none = tl.zeros((BLOCK_H, SLOT), dtype=x_0.dtype)
{% endif %}
{% for q in range(BORDER) %}
    border_{{q}} = tl.zeros((BLOCK_H, BLOCK_N), dtype=tl.float32)
{% for i in range(0, KERNEL_H, ROWS) %}
{% set names = [] %}
{% for r in range(i, i + (ROWS if i + ROWS <= KERNEL_H else LAST_ROWS)) %}
{% set _ = names.append("b_%d_%d" % (r, q) if r < KERNEL_H else "none") %}
{% endfor %}
    border_{{q}} = tl.dot({{tiled(names, names|length, "BLOCK_H")}}, w_{{i}}, border_{{q}}, allow_tf32=ALLOW_TF32)
{% endfor %}
{% endfor %}
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    none = tl.zeros((BLOCK_M, SLOT), dtype=x_0.dtype)
{% for i in range(0, KERNEL_H, ROWS) %}
{% set rows = ROWS if i + ROWS <= KERNEL_H else LAST_ROWS %}
{% set names = [] %}
{% for r in range(i, i + rows) %}
{% set _ = names.append("x_%d" % r if r < KERNEL_H else "none") %}
{% endfor %}
    acc = tl.dot({{tiled(names, rows, "BLOCK_M")}}, w_{{i}}, acc, allow_tf32=ALLOW_TF32)
{% endfor %}
    acc = acc.reshape(BLOCK_H, BLOCK_W, BLOCK_N)
{% for q in range(BORDER) %}
    acc = tl.where(ow[None, :, None] == {{q if q < INNER_FROM else q - INNER_FROM + INNER_TO}},
                   border_{{q}}.reshape(BLOCK_H, 1, BLOCK_N), acc)
{% endfor %}
    acc = layout_constraint(acc, {{by_rows}})
    idx_h = oh[:, None, None]
    idx_w = ow[None, :, None]
    mask = (idx_h < OUT_H) & (idx_w < OUT_W) & mask_c
    {{store_output(("idx_n", "idx_h", "idx_w", "idx_c"), "acc", "mask", indent_width=4,
                   val_shape=("BLOCK_H", "BLOCK_W", "BLOCK_N"))}}
{% endif %}
"""


@SymbolicGridFn
def grid(n, h, w, c, meta, *, cdiv):
    """A program per BLOCK_H whole output rows of each batch, or per batch where a program goes over its rows a tap a
    dot, by tiles of output channels."""
    return n * (1 if meta["STRIPS"] else cdiv(h, meta["BLOCK_H"])), cdiv(c, meta["BLOCK_N"]), 1


conv_channels_last_template = TritonTemplate(name="convolution2d_channels_last", grid=grid, source=SOURCE)


@SymbolicGridFn
def fold_grid(n, strips, h, sublanes, c, meta, *, cdiv):
    return n, cdiv(h, meta["BLOCK_H"]), 1


fold_template = TritonTemplate(name="fold_columns", grid=fold_grid, source=FOLD)


def _sublanes():
    """The rows of a lane that lie together in every tensor of the scratchpad."""
    return compiler_bridge.compiler_contract("scratchpad").SUBLANES


def folded(x, tile, conv):
    """A buffer of `x`, [N, C, H, W] channels last, as [N, a tile's strips at every tap, H and its padding, _sublanes(),
    C in whole lane tiles]: column q * STRIDE_W * STRIPS + s - PADDING_W at (s, q), zeros past the image; its template
    marked `moves`, as it does none of the convolution's operations (memory_space_assignment._compute_seconds), and
    `reads_runs` where its tile runs past a pixel of `x` as no view of a slot does (memory_space_assignment.is_view)."""
    lanes, sublanes = int(config.CONFIG_MACHINE.vector_lanes), _sublanes()
    n, c, h, _ = _ints(x.get_size())
    strips = conv["STRIDE_W"] * (tile["STRIPS"] - 1) + conv["KERNEL_W"]
    size = [n, strips, h + 2 * conv["PADDING_H"], sublanes, ceildiv(c, lanes) * lanes]
    slot = next_power_of_2(size[4])
    block = min(next_power_of_2(size[2]), TRITON_MAX_TENSOR_NUMEL // (sublanes * slot))
    layout = ir.FixedLayout(x.get_device(), x.get_dtype(), size, ir.FlexibleLayout.contiguous_strides(size))
    choices = []
    with_spec(fold_template, fold_template.maybe_append_choice)(
        choices, input_nodes=(x,), layout=layout, num_stages=1, num_warps=4, PADDING_H=conv["PADDING_H"],
        PADDING_W=conv["PADDING_W"], APART=conv["STRIDE_W"] * tile["STRIPS"], SUBLANES=sublanes, BLOCK_H=block,
        SLOT=slot)
    choices[0].make_kernel_render.moves = True
    choices[0].make_kernel_render.reads_runs = c % lanes != 0 and next_power_of_2(c) != c
    return choices[0].output_node().data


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
    `append`, one that reads several pixels as one run marked `reads_runs`
    (memory_space_assignment._walks); False where output_layout left the output to Inductor's template."""
    if not isinstance(layout, ChannelsLastLayout):
        return False
    if any(c.name.startswith(conv_channels_last_template.name) for c in choices):
        return True
    _, tiles = plan(input_nodes, layout, conv)
    shared = {k: v for k, v in conv.items() if not k.startswith("BLOCK_") and k not in ("GROUPS", "UNROLL")}
    x, w = input_nodes
    fold = folded(x, tiles[0], conv) if tiles[0]["STRIPS"] else x
    for tile in tiles[:offered()]:
        offers = len(choices)
        append(choices, input_nodes=(fold, w), layout=layout, SUBLANES=_sublanes(), **shared, **tile)
        for choice in choices[offers:]:
            choice.make_kernel_render.reads_runs = not tile["STRIPS"] and conv["KERNEL_W"] > 1
    return True


def is_channels_last(channels, width, stride):
    """Whether a [_, C, H, W] tensor of `stride` has a pixel's channels together and a row's pixels one after another;
    an axis of one element has no order."""
    return (channels == 1 or stride[1] == 1) and (width == 1 or stride[3] == channels)


def plan(input_nodes, layout, conv):
    """(why this template does not take the conv, or None; its tiles as template kwargs, best first): those of a tap a
    dot, or of a kernel row a load where its taps fit one lane tile of K."""
    x, w = input_nodes
    if conv["GROUPS"] != 1:
        return f"{conv['GROUPS']} groups", None
    try:
        (_, c, _, width), out = (_ints(x.get_size()), _ints(layout.size))
        x_stride, w_stride = _ints(x.get_stride()), _ints(w.get_stride())
    except TypeError as e:
        return f"a size that is not static ({e})", None
    kh, kw = conv["KERNEL_H"], conv["KERNEL_W"]
    if not (is_channels_last(c, width, x_stride) and is_channels_last(c, kw, w_stride)):
        return "an input or weights not channels last", None
    stride, pad = conv["STRIDE_W"], conv["PADDING_W"]
    inner = -(-pad // stride), min(out[2], (width - kw + pad) // stride + 1)
    size = x.get_dtype().itemsize
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    tiles = _tiles(c, out, kh, kw, inner, size) if kw > 1 and kw * c <= lanes and inner[0] < inner[1] else []
    if not tiles and (kh == 1 or w_stride[2] == kw * c):
        tiles = tap_tiles(c, (out[1], ceildiv(out[2], _sublanes()), out[3]), kh, kw, size)
    if not tiles:
        return "no tile of its rows fits the scratchpad budget or the loads of a work-item", None
    if kh > 1 and not tog_takes_masked_rows():
        tiles = [t for t in tiles if t["BLOCK_H"] >= out[1]]
        if not tiles:
            return "no tile of the whole image, the one the compiler builds a tile graph of", None
    return None, [dict(t, IN_CHANNELS=c, IN_WIDTH=width, LANES=lanes) for t in tiles]


def tap_tiles(c, out, kh, kw, size):
    """The tiles that fit of the folded form, `out` its rows, columns of a strip and channels, fewest rows through the
    matrix units first, the image's once and the weights' again in every tile (a tile's rows past the image are not
    pushed): a dot a tap, whose input is in the scratchpad and costs no read and which holds two taps at once."""
    lanes, sublanes = int(config.CONFIG_MACHINE.vector_lanes), _sublanes()
    oh, strips, oc = out
    if kh * kw + 1 > MAX_LOADS:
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
    if kh + ceildiv(kh, rows) + border * kh > MAX_LOADS:
        return []
    priced = []
    for bh in (1 << i for i in range(next_power_of_2(oh).bit_length())):
        for bn in _channel_blocks(oc, lanes):
            m, dots = bh * bw, ceildiv(kh, rows)
            tiles = [*[(rows * slot, bn, size)] * dots, *[(m, slot, size)] * (kh + 1),
                     *[(m, rows * slot, size)] * (dots if rows > 1 else 0), (m, bn, 4), (m, bn, size),
                     *[(m, 1, 4)] * INDEX_VECTORS, *[(m, bn, 4)] * NORM_VECTORS, (m, bn, size),
                     *[*[(bh, slot, size)] * kh, *[(bh, rows * slot, size)] * dots, (bh, bn, 4)] * border]
            if (m < max(MIN_ROWS, min(lanes, next_power_of_2(oh) * bw)) or border and bh < MIN_ROWS
                    or not fits_scratchpad(tiles)):
                continue
            down, across = ceildiv(oh, bh), ceildiv(oc, bn)
            priced.append(((across * kh * run * oh * ow + down * kh * run * oc, down * bh * bw * across * bn), dict(
                BLOCK_H=bh, BLOCK_W=bw, BLOCK_M=bh * bw, BLOCK_N=bn, SLOT=slot, ROWS=rows, LAST_ROWS=last,
                STRIPS=0, INNER_FROM=inner[0], INNER_TO=inner[1], BORDER=border)))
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
