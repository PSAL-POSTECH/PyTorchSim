"""The npu's template for a conv2d of few channels: a row of its dot gives COLUMNS neighbouring output columns, whose
taps are one run in memory, so every load starts on a lane tile of its own and the matrix unit's outputs are full. Its
weights, a copy of the kernel for each column a stride further along the run, are laid out once (weight_layout)."""

import torch
from torch._inductor import ir
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate, autotune_select_algorithm

from pytorchsim import config
from pytorchsim.frontend.inductor.templates.common import fits_scratchpad, next_pow2, offered, tog_takes_masked_rows
from pytorchsim.frontend.inductor.templates.conv_channels_last import INDEX_VECTORS, MIN_ROWS, NORM_VECTORS

_lib = torch.library.Library("torchsim", "FRAGMENT")
_lib.define("conv_columns(Tensor x, Tensor weight, int[] kernel, int[] stride, int[] padding, int columns) -> Tensor")

SOURCE = r"""
{%- macro joined(names) -%}
{%- if names|length == 1 -%}{{names[0]}}
{%- else -%}tl.join({{joined(names[:names|length // 2])}}, {{joined(names[names|length // 2:])}}){%- endif -%}
{%- endmacro -%}
{%- set taps = KERNEL_TAPS.bit_length() - 1 -%}
from triton.experimental.gluon.language import BlockedLayout
from triton.language.extra.pytorchsim import layout_constraint
{{def_kernel("X", "W")}}
    OUT_H = {{size(None, 1)}}
    IN_H = {{size("X", 2)}}
    tiles_h = tl.cdiv(OUT_H, BLOCK_H)
    tile = tl.program_id(0).to(INDEX_DTYPE)
    idx_n = tile // tiles_h
    oh = (tile % tiles_h) * BLOCK_H + tl.arange(0, BLOCK_H)
    og = tl.arange(0, BLOCK_G)
    at = tl.arange(0, SLOT)
    outs = tl.arange(0, COLUMNS * OUT_C)
    ih = oh * STRIDE_H - PADDING_H
    x_base = X + idx_n * {{stride("X", 0)}}
{% set names = [] %}
{% for i in range(KERNEL_TAPS) %}
{% if i < KERNEL_H %}
{% set _ = names.append("x_%d" % i) %}
    x_{{i}} = tl.load(
        x_base + (ih + {{i}})[:, None, None] * {{stride("X", 2)}} + (og * STEP)[None, :, None] + at[None, None, :],
        mask=((ih + {{i}} >= 0) & (ih + {{i}} < IN_H))[:, None, None] & (og < GROUPS_W)[None, :, None]
        & (at < SPAN)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)
{% else %}
{% set _ = names.append("none") %}
{% endif %}
{% endfor %}
{% if KERNEL_H < KERNEL_TAPS %}
    none = tl.zeros((BLOCK_M, SLOT), dtype=x_0.dtype)
{% endif %}
    w = tl.load(W + tl.arange(0, KERNEL_TAPS * SLOT)[:, None] * (COLUMNS * OUT_C) + outs[None, :])
    idx_c = tl.arange(0, OUT_C)
    {{epilogue_inputs("idx_c", spread="tl.broadcast_to(%s[None, :], (COLUMNS, OUT_C)).reshape(1, 1, COLUMNS * OUT_C)")}}
    a = {{joined(names)}}.permute({{([0] + range(1 + taps, 0, -1)|list)|join(", ")}}).reshape(BLOCK_M, KERNEL_TAPS * SLOT)
    acc = tl.dot(a, w, allow_tf32=ALLOW_TF32).reshape(BLOCK_H, BLOCK_G, COLUMNS * OUT_C)
    acc = layout_constraint(acc, BlockedLayout([1, 1, 1], [1, 1, {{LANES}}], [1, 1, 1], [1, 0, 2]))
    idx_h = oh[:, None, None]
    idx_w = (og * COLUMNS)[None, :, None]
    idx_c = outs[None, None, :]
    mask = (idx_h < OUT_H) & (og < GROUPS_W)[None, :, None]
    {{store_output(("idx_n", "idx_h", "idx_w", "idx_c"), "acc", "mask",
                   val_shape=("BLOCK_H", "BLOCK_G", "COLUMNS * OUT_C"))}}
"""


@SymbolicGridFn
def grid(n, h, w, c, meta, *, cdiv):
    """A program per BLOCK_H whole output rows of each batch."""
    return n * cdiv(h, meta["BLOCK_H"]), 1, 1


conv_columns_template = TritonTemplate(name="convolution2d_columns", grid=grid, source=SOURCE)


@torch.library.impl("torchsim::conv_columns", "CompositeExplicitAutograd", lib=_lib)
def _reference(x, weight, kernel, stride, padding, columns):
    """The convolution by aten, of the kernel the first column's outputs hold in the laid-out `weight`."""
    out, (kh, kw), c = weight.shape[1] // columns, kernel, x.shape[1]
    first = weight.reshape(-1, _lanes(), columns, out)[:kh, :kw * c, 0]
    return torch.conv2d(x, first.reshape(kh, kw, c, out).permute(3, 2, 0, 1).contiguous(), None, stride, padding)


@torch.library.register_fake("torchsim::conv_columns", lib=_lib)
def _fake(x, weight, kernel, stride, padding, columns):
    """An empty output channels last, as the template writes it."""
    h, w = ((x.shape[2 + i] + 2 * padding[i] - kernel[i]) // stride[i] + 1 for i in range(2))
    return x.new_empty((x.shape[0], weight.shape[1] // columns, h, w)).contiguous(memory_format=torch.channels_last)


def columns_of(x, weight, bias, stride, padding, dilation, transposed, output_padding, groups):
    """How many output columns a row of the dot gives for the conv2d whose arguments these are, tensors for `x` and
    `weight`: as many, a power of two, as the matrix unit has outputs for; 0 for a conv this template does not take."""
    if (x.dim() != 4 or bias is not None or transposed or groups != 1 or padding[1] or any(d != 1 for d in dilation)
            or weight.dtype != torch.bfloat16 or not tog_takes_masked_rows()):
        return 0
    (out, c, kh, kw), lanes = weight.shape, _lanes()
    width = (x.shape[3] - kw) // stride[1] + 1
    columns = 2 * lanes // out
    fits = out == next_pow2(out) and columns > 1 and width % columns == 0
    return columns if fits and ((columns - 1) * stride[1] + kw) * c <= lanes and next_pow2(kh) * lanes <= 1024 else 0


def laid_out(weight, stride_w, columns):
    """[O, C, H, W] weights as the dot's [taps, COLUMNS * O]: a lane tile a kernel row, a column's kernel STRIDE_W * C
    values further along it than the column's before, zeros elsewhere."""
    out, c, kh, kw = weight.shape
    rows = weight.permute(2, 3, 1, 0).reshape(kh, kw * c, out)
    shifted = [torch.nn.functional.pad(rows, (0, 0, g * stride_w * c, _lanes() - (g * stride_w + kw) * c,
                                              0, next_pow2(kh) - kh)) for g in range(columns)]
    return torch.stack(shifted, 2).reshape(next_pow2(kh) * _lanes(), columns * out).contiguous()


def lower(append, x, weight, kernel, stride, padding, columns):
    """The conv's [N, C, H, W] values as this template's node, its choices added by `append`."""
    from torch._inductor.lowering import aten, lowerings as L
    x, weight = ir.ExternKernel.require_channels_last(x), ir.ExternKernel.require_contiguous(weight)
    n, c, h, w = (int(v) for v in x.get_size())
    out = int(weight.get_size()[1]) // columns
    size = [n, (h + 2 * padding[0] - kernel[0]) // stride[0] + 1, (w - kernel[1]) // stride[1] + 1, out]
    layout = ir.FixedLayout(x.get_device(), x.get_dtype(), size, ir.FlexibleLayout.contiguous_strides(size))
    fixed = dict(KERNEL_H=kernel[0], KERNEL_TAPS=next_pow2(kernel[0]), STRIDE_H=stride[0], PADDING_H=padding[0],
                 STEP=columns * stride[1] * c, SPAN=((columns - 1) * stride[1] + kernel[1]) * c, SLOT=_lanes(),
                 GROUPS_W=size[2] // columns, COLUMNS=columns, OUT_C=out, LANES=_lanes(), ALLOW_TF32=False)
    choices = []
    for tile in _tiles(size, fixed, x.get_dtype().itemsize):
        append(choices, input_nodes=[x, weight], layout=layout, num_stages=1, num_warps=1, **fixed, **tile)
    node, _ = autotune_select_algorithm("conv_columns", choices, [x, weight], layout)
    return L[aten.permute](node, [0, 3, 1, 2])


def _tiles(size, fixed, itemsize):
    """The tiles of whole output rows that fit with a batch norm fused, fewest programs first."""
    groups, outs, tiles = next_pow2(fixed["GROUPS_W"]), fixed["COLUMNS"] * fixed["OUT_C"], []
    for bh in (1 << i for i in reversed(range(next_pow2(size[1]).bit_length()))):
        m, k = bh * groups, fixed["KERNEL_TAPS"] * fixed["SLOT"]
        held = [(m, k, itemsize), (k, outs, itemsize), (m, outs, 4), (m, outs, itemsize),
                *[(m, 1, 4)] * INDEX_VECTORS, *[(1, outs, 4)] * NORM_VECTORS]
        if m >= MIN_ROWS and fits_scratchpad(held):
            tiles.append(dict(BLOCK_H=bh, BLOCK_G=groups, BLOCK_M=m))
    return tiles[:offered()]


def _lanes():
    return int(config.CONFIG_MACHINE.vector_lanes)
