"""The npu's templates of a strided convolution of few channels, with its eval batch norm and ReLU, and of the max pool
behind it, over the image folded (fold.py): a product a plane of output columns computes a group of neighbouring output
lines, each a lane tile of N, so that the image lines two of them share are read once."""

import torch
from torch._inductor import ir
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate, autotune_select_algorithm

from pytorchsim.frontend.inductor.memory_space_assignment import AWAITED, IN_DRAM, SCRATCH
from pytorchsim.frontend.inductor.templates.common import next_power_of_2, with_spec

CONV = r"""
{{def_kernel("T", "W", "GAMMA", "BETA", "MEAN", "VAR")}}
    m = tl.arange(0, BLOCK_M)
    k = tl.arange(0, LANES)
    line = tl.arange(0, LINES)
    col = tl.arange(0, LINES * LANES)
    known = k < CHANNELS
{% for f in range(PLANES) %}
{% for first in FIRST_ROWS[f] %}
    t_{{loop.index0}} = tl.load(T + ({{first}} + m[:, None]) * LANES + k[None, :], mask=(m < ROWS)[:, None], other=0.0)
    w_{{loop.index0}} = tl.load(W + ({{loop.index0}} * LANES + k[:, None]) * (LINES * LANES) + col[None, :])
{% endfor %}
    acc = tl.zeros((BLOCK_M, LINES * LANES), dtype=tl.float32)
{% for _ in FIRST_ROWS[f] %}
    acc = tl.dot(t_{{loop.index0}}, w_{{loop.index0}}, acc)
{% endfor %}
    scale = tl.load(GAMMA + k, mask=known, other=0.0).to(tl.float32) * tl.math.rsqrt(
        tl.load(VAR + k, mask=known, other=0.0).to(tl.float32) + EPS)
    shift = tl.load(BETA + k, mask=known, other=0.0).to(tl.float32) - tl.load(
        MEAN + k, mask=known, other=0.0).to(tl.float32) * scale
    y = tl.maximum(acc.reshape(BLOCK_M, LINES, LANES) * scale[None, None, :] + shift[None, None, :], 0.0,
                   tl.PropagateNan.ALL)
    idx_f = {{f}}
    idx_m = LEAD + m[:, None, None]
    idx_c = line[None, :, None] * LANES + k[None, None, :]
    mask = (m < ROWS)[:, None, None]
    {{store_output(("idx_f", "idx_m", "idx_c"), "y", "mask", val_shape=("BLOCK_M", "LINES", "LANES"))}}
{% if LEAD %}
    idx_m = tl.arange(0, BLOCK_LEAD)[:, None]
    idx_c = col[None, :]
    mask = idx_m < LEAD
    y = tl.zeros((BLOCK_LEAD, LINES * LANES), dtype=tl.float32)
    {{store_output(("idx_f", "idx_m", "idx_c"), "y", "mask", val_shape=("BLOCK_LEAD", "LINES * LANES"))}}
{% endif %}
{% endfor %}
"""

POOL = r"""
{%- macro most(names) -%}
{%- if names|length == 1 -%}{{names[0]}}
{%- else -%}tl.maximum({{most(names[:-1])}}, {{names[-1]}}, tl.PropagateNan.ALL)
{%- endif -%}
{%- endmacro -%}
{%- macro lines(f, count) %}
{% for i in range(STRIDE_H * (WINDOWS - 1) + KERNEL_H) %}
{% set j = i - PADDING_H %}
    x_{{f}}_{{i}} = tl.load(
        Y + (((g + {{j // LINES}}) * IMAGES + n) * PLACES + p + {{LEAD + f * PLANE}}) * (LINES * LANES)
        + {{j % LINES * LANES}} + c,
        mask=(g < GROUPS) & (p < {{count}}) & of
        {%- if (GROUPS - 1) * LINES + j >= IN_H %} & (g * LINES + {{j}} < IN_H){% endif %}, other=0.0).to(tl.float32)
{% endfor %}
{%- endmacro -%}
{%- macro column(f, r) -%}
{%- set taps = [] -%}
{%- for i in range(KERNEL_H) -%}{%- set _ = taps.append("x_%d_%d" % (f, STRIDE_H * r + i)) -%}{%- endfor -%}
{{most(taps)}}
{%- endmacro -%}
{{def_kernel("Y", "M")}}
    g = tl.arange(0, BLOCK_G)[:, None, None, None]
    n = tl.arange(0, BLOCK_N)[None, :, None, None]
    p = tl.arange(0, BLOCK_P)[None, None, :, None]
    c = tl.arange(0, BLOCK_C)[None, None, None, :]
    of = (n < IMAGES) & (c < CHANNELS)
{% for f, at, count, blanks in KEPT %}
{{lines(f, count)}}
{% for r in range(WINDOWS) %}
    idx_h = g * WINDOWS + {{r}}
    m_{{f}}_{{r}} = M + (({{at}} * OUT_H + idx_h) * IMAGES + n) * (WIDTH * CHANNELS) + c
    tl.store(m_{{f}}_{{r}} + (LEFT + p) * CHANNELS, {{column(f, r)}}, mask=(idx_h < OUT_H) & (p < {{count}}) & of)
{% for first, size, block in blanks %}
    e = tl.arange(0, {{block}})[None, None, :, None]
    tl.store(m_{{f}}_{{r}} + ({{first}} + e) * CHANNELS,
             tl.zeros((BLOCK_G, BLOCK_N, {{block}}, BLOCK_C), dtype=tl.float32),
             mask=(idx_h < OUT_H) & (e < {{size}}) & of)
{% endfor %}
{% endfor %}
{% endfor %}
{% for f, places, kept in READS %}
{% if kept %}
{% set i = loop.index0 %}
{% for r in range(WINDOWS) %}
    y_{{i}}_{{r}} = tl.load(m_{{f}}_{{r}} + (LEFT + {{places}} + p) * CHANNELS,
                      mask=(g * WINDOWS + {{r}} < OUT_H) & (p < OUT_W) & of, other=0.0)
{% endfor %}
{% else %}
{{lines(f, "OUT_W")}}
{% endif %}
{% endfor %}
{% for r in range(WINDOWS) %}
{% set columns = [] %}
{% for f, places, kept in READS %}
{% set _ = columns.append("y_%d_%d" % (loop.index0, r) if kept else column(f, r)) %}
{% endfor %}
    best = {{most(columns)}}
    idx_h = g * WINDOWS + {{r}}
    mask = (idx_h < OUT_H) & (p < OUT_W) & of
    {{store_output(("n", "idx_h", "p", "c"), "best", "mask",
                   val_shape=("BLOCK_G", "BLOCK_N", "BLOCK_P", "BLOCK_C"))}}
{% endfor %}
"""


@SymbolicGridFn
def grid(*_, cdiv):
    """One program: the images' products are one."""
    return 1, 1, 1


conv_template = TritonTemplate(name="folded_conv", grid=grid, source=CONV)
pool_template = TritonTemplate(name="folded_max_pool", grid=grid, source=POOL)


def folded_conv(image, weight, gamma, beta, mean, var, eps, fold):
    """The graph's node of the convolution, the batch norm of those vectors and the ReLU, over the copies fold.py makes:
    [plane, `lead` zeros and the product's rows, the lanes of a group's output lines]. Fake where its inputs are."""
    if isinstance(image, torch.Tensor):
        return image.new_empty(_conv_size(fold))
    inputs, channels = [image, weight, gamma, beta, mean, var], int(gamma.get_size()[0])
    node = _launch(
        conv_template, inputs, _conv_size(fold), LANES=fold.lanes, LINES=fold.lines, PLANES=fold.planes, ROWS=fold.rows,
        LEAD=fold.lead, CHANNELS=channels, EPS=eps, BLOCK_M=next_power_of_2(fold.rows),
        BLOCK_LEAD=next_power_of_2(fold.lead),
        FIRST_ROWS=[[fold.tap(f, i) for i in range(fold.taps)] for f in range(fold.planes)])
    node.get_defining_op().annotations[AWAITED] = tuple(x.get_name() for x in inputs)
    return node


def folded_max_pool(y, channels, fold, pool):
    """The graph's node of the max pool of folded_conv's output `y`, channels last: a window's padding is zero, no more
    than a ReLU's output. Fake where `y` is."""
    from torch._inductor.lowering import aten, empty, lowerings as L
    n = fold.image[0]
    if isinstance(y, torch.Tensor):
        return torch.empty([n, channels, *pool.output], dtype=y.dtype, device=y.device,
                           memory_format=torch.channels_last)
    planes, (out_h, out_w), windows = _planes(fold, pool), pool.output, fold.lines // pool.stride[0]
    groups = -(-out_h // windows)
    scratch = empty(_scratch_size(fold, pool, channels), dtype=torch.float32, device=y.get_device())
    node = _launch(
        pool_template, [y, scratch], [n, out_h, out_w, channels], [scratch], LANES=fold.lanes, LINES=fold.lines,
        LEAD=fold.lead, PLANE=fold.lead + fold.rows, PLACES=fold.places, IMAGES=n, CHANNELS=channels,
        KERNEL_H=pool.kernel[0], STRIDE_H=pool.stride[0], PADDING_H=pool.padding[0], IN_H=fold.output[0], OUT_H=out_h,
        OUT_W=out_w, WINDOWS=windows, GROUPS=groups, BLOCK_G=next_power_of_2(groups), BLOCK_N=next_power_of_2(n),
        BLOCK_C=next_power_of_2(channels),
        BLOCK_P=next_power_of_2(max(out_w, *(count for _, _, count, _ in planes["KEPT"]), 1)), **planes)
    node.get_defining_op().annotations.update({IN_DRAM: (), SCRATCH: (scratch.get_name(),)})
    return L[aten.permute](node, [0, 3, 1, 2])


folded_conv._inductor_lowering_function = folded_max_pool._inductor_lowering_function = True
folded_conv._inductor_lowering_output_metadata_fn = folded_conv
folded_max_pool._inductor_lowering_output_metadata_fn = folded_max_pool


def fits(fold, pool, channels):
    """A ValueError where the convolution's output and the pool's scratch do not fit the scratchpad together."""
    from pytorchsim.backend import compiler_bridge
    scratchpad, target = compiler_bridge.compiler_contract("scratchpad"), compiler_bridge.target()
    held = sum(scratchpad.argument_lane_bytes(target, size, ir.FlexibleLayout.contiguous_strides(size), dtype.itemsize)
               for size, dtype in ((_conv_size(fold), torch.bfloat16),
                                   (_scratch_size(fold, pool, channels), torch.float32)))
    if held > scratchpad.resident_budget(target):
        raise ValueError(f"{held} bytes a lane between the convolution and the pool")


def _launch(template, inputs, size, scratch=(), **kwargs):
    """The node of `template` over `inputs`, those of `scratch` written, its output of `size`."""
    for x in inputs:
        x.realize()
    layout, choices = ir.FixedLayout(inputs[0].get_device(), torch.bfloat16, size), []
    with_spec(template, template.maybe_append_choice)(
        choices, input_nodes=inputs, layout=layout, num_stages=1, num_warps=1, mutated_inputs=list(scratch), **kwargs)
    node, _ = autotune_select_algorithm(template.name, choices, inputs, layout)
    return node


def _conv_size(fold):
    return [fold.planes, fold.lead + fold.rows, fold.lines * fold.lanes]


def _scratch_size(fold, pool, channels):
    planes = _planes(fold, pool)
    return [max(len(planes["KEPT"]), 1), pool.output[0], fold.image[0], max(planes["WIDTH"], 1), channels]


def _planes(fold, pool):
    """The pool template's READS, a window's columns as (plane, places from its own, whether kept), and KEPT, the planes
    whose maxima over the lines are kept among zeros, read at another place or past their last: (plane, index, columns,
    the zeros' (first column, columns, block)), `WIDTH` columns a line, the output's first behind `LEFT`."""
    reads = [divmod(i - pool.padding[1], fold.planes)[::-1] for i in range(pool.kernel[1])]
    places = {f: [at for g, at in reads if g == f] for f, _ in reads}
    left, out_w = max(0, -min(at for _, at in reads)), pool.output[1]
    width, kept = left + out_w + max(0, max(at for _, at in reads)), []
    for f, at in sorted(places.items()):
        columns = -(-(fold.output[1] - f) // fold.planes)
        if at != [0] or columns < out_w:
            columns = min(columns, out_w + max(at))
            blanks = [(first, size, next_power_of_2(size)) for first, size in (
                (0, left), (left + columns, width - left - columns)) if size]
            kept.append((f, len(kept), columns, blanks))
    names = {f for f, *_ in kept}
    return dict(READS=[(f, at, f in names) for f, at in reads], KEPT=kept, LEFT=left, WIDTH=width)
