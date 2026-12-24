"""The read-ahead mm, as v6e XLA runs a GEMM larger than one tile: the next tile is read while this one is multiplied.
One operand is held, K whole, and the other streamed by output tiles, or both are streamed by K tiles. It takes the
mm template's place for an mm or addmm of static sizes whose tiles that template would not read ahead."""

import dataclasses
from itertools import product

import sympy
from torch._dynamo.utils import counters
from torch._inductor.heuristics.template.registry import register_template_heuristic
from torch._inductor.heuristics.template.triton import GemmConfig
from torch._inductor.heuristics.template.triton_addmm import AddMMConfigMixin
from torch._inductor.kernel.mm import mm_template
from torch._inductor.runtime.hints import TRITON_MAX_TENSOR_NUMEL
from torch._inductor.runtime.runtime_utils import ceildiv
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate

from pytorchsim import config
from pytorchsim.backend.compiler_bridge import compiler_contract
from pytorchsim.frontend.inductor.gemm_tiles import gemm_tiles, output_bytes, per_lane, tile_sides
from pytorchsim.frontend.inductor.templates.mm import NPUMMTemplateConfigHeuristic, offered

M, N, K = range(3)

SOURCE = """
{%- set EVEN = {"M": EVEN_M, "N": EVEN_N, "K": EVEN_K} -%}
{%- macro span(axis, start="0") -%}
{{start}} + tl.arange(0, BLOCK_{{axis}}).to(INDEX_DTYPE)
{%- endmacro -%}
{%- macro load(operand, row, row_axis, col, col_axis) -%}
{%- set inside = [] -%}
{%- if not EVEN[row_axis] %}{% set _ = inside.append("(%s[:, None] < %s)" % (row, row_axis)) %}{% endif -%}
{%- if not EVEN[col_axis] %}{% set _ = inside.append("(%s[None, :] < %s)" % (col, col_axis)) %}{% endif -%}
{%- set at = "%s + %s[:, None] * stride_%s%s + %s[None, :] * stride_%s%s" % (
    operand, row, operand | lower, row_axis | lower, col, operand | lower, col_axis | lower) -%}
tl.load({{at}}{% if inside %}, mask={{inside | join(" & ")}}, other=0.0{% endif %})
{%- endmacro -%}
{%- macro read(buffer, tile, pad) %}
{%- set line = "\\n" + " " * pad -%}
{%- set axis = "MNK"[STREAM_AXIS] -%}
{{line}}r{{buffer}} = {{span(axis, "(" + tile + ") * BLOCK_" + axis)}}
{%- if axis != "N" %}{{line}}a{{buffer}} = {{load("A", "rm", "M", "r" ~ buffer, "K") if axis == "K"
    else load("A", "r" ~ buffer, "M", "rk", "K")}}{% endif -%}
{%- if axis != "M" %}{{line}}b{{buffer}} = {{load("B", "r" ~ buffer, "K", "rn", "N") if axis == "K"
    else load("B", "rk", "K", "r" ~ buffer, "N")}}{% endif -%}
{%- endmacro -%}
{%- macro store(pad) %}
{%- set line = "\\n" + " " * pad -%}
{{line}}idx_m = rm[:, None]
{{line}}idx_n = rn[None, :]
{{line}}mask = (idx_m < M) & (idx_n < N)
{{line}}{{store_output(("idx_m", "idx_n"), "acc", "mask", indent_width=pad, val_shape=("BLOCK_M", "BLOCK_N"))}}
{%- endmacro -%}
{%- macro multiply(buffer, tile, pad) %}
{%- set line = "\\n" + " " * pad -%}
{%- set axis = "MNK"[STREAM_AXIS] -%}
{%- set a, b = "a" ~ (buffer if axis != "N" else ""), "b" ~ (buffer if axis != "M" else "") -%}
{{line}}acc {{"+=" if axis == "K" else "="}} tl.dot({{a}}, {{b}}, allow_tf32=ALLOW_TF32, out_dtype=ACC_TYPE)
{%- if axis != "K" %}
{{line}}r{{axis | lower}} = {{span(axis, "(" + tile + ") * BLOCK_" + axis)}}
{{store(pad)}}
{%- endif -%}
{%- endmacro -%}
{{def_kernel("A", "B")}}
    M = {{size("A", 0)}}
    N = {{size("B", 1)}}
    K = {{size("A", 1)}}
    stride_am = {{stride("A", 0)}}
    stride_ak = {{stride("A", 1)}}
    stride_bk = {{stride("B", 0)}}
    stride_bn = {{stride("B", 1)}}
    pid = tl.program_id(0).to(INDEX_DTYPE)
    {% if STREAM_AXIS == 2 %}
    rm = {{span("M", "pid // tl.cdiv(N, BLOCK_N) * BLOCK_M")}}
    rn = {{span("N", "pid % tl.cdiv(N, BLOCK_N) * BLOCK_N")}}
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
    {% elif STREAM_AXIS == 1 %}
    rk = {{span("K")}}
    rm = {{span("M", "pid * BLOCK_M")}}
    a = {{load("A", "rm", "M", "rk", "K")}}
    {% else %}
    rk = {{span("K")}}
    rn = {{span("N", "pid * BLOCK_N")}}
    b = {{load("B", "rk", "K", "rn", "N")}}
    {% endif %}
    {{read(0, "0", 4)}}
    {% if TILES > 2 %}
    for t in range(0, (TILES - 1) // 2):
        {{read(1, "2 * t + 1", 8)}}
        {{multiply(0, "2 * t", 8)}}
        {{read(0, "2 * t + 2", 8)}}
        {{multiply(1, "2 * t + 1", 8)}}
    {% endif %}
    {% if TILES % 2 == 0 %}
    {{read(1, "TILES - 1", 4)}}
    {{multiply(0, "TILES - 2", 4)}}
    {{multiply(1, "TILES - 1", 4)}}
    {% else %}
    {{multiply(0, "TILES - 1", 4)}}
    {% endif %}
    {% if STREAM_AXIS == 2 %}
    {{store(4)}}
    {% endif %}
"""


@SymbolicGridFn
def grid(m, n, meta, *, cdiv):
    """A program per block of the operand held, or per output tile when none is."""
    rows = 1 if meta["STREAM_AXIS"] == M else cdiv(m, meta["BLOCK_M"])
    cols = 1 if meta["STREAM_AXIS"] == N else cdiv(n, meta["BLOCK_N"])
    return (rows * cols, 1, 1)


mm_read_ahead_template = TritonTemplate(name="mm_read_ahead", grid=grid, source=SOURCE)


@dataclasses.dataclass
class ReadAheadConfig(GemmConfig):
    """A tile, and the axis its tiles are streamed along: M holds B, N holds A, K holds neither."""

    stream_axis: int = dataclasses.field(kw_only=True)


def read_ahead_tiles(m, n, k, dtype_size, bias=False):
    """The ReadAheadConfigs of [m, k] @ [k, n], cheapest first: K streamed over the one or two programs the scratchpad
    holds at once, then the fewest elements read, those before a program's first multiply counted twice. Of each form,
    the largest tile streamed in three or more (two buffers in turn) and no larger than the operand held."""
    size, c_bytes, mnk = int(dtype_size), output_bytes(dtype_size, bias), (int(m), int(n), int(k))
    m, n, k = mnk
    budget = int(config.CONFIG_MACHINE.spad_budget)
    best = {}
    for axis, *tile in product((M, N, K), tile_sides(m), mxu_sides(n), mxu_sides(max(k, 8))):
        tm, tn, tk = tile
        if tm * tn > TRITON_MAX_TENSOR_NUMEL or ceildiv(mnk[axis], tile[axis]) < 3 or (axis != K and tk < k):
            continue
        a, b, c = per_lane(tm, tk) * size, per_lane(tk, tn) * size, per_lane(tm, tn) * c_bytes
        if {M: 3 * a + b + 2 * c, N: a + 3 * b + 2 * c, K: 3 * (a + b) + c}[axis] > budget:
            continue
        held, streamed = {M: (tk * tn, tm * tk), N: (tm * tk, tk * tn), K: (0, tk * (tm + tn))}[axis]
        if axis != K and streamed > held:
            continue
        rows, cols = ceildiv(m, tm), ceildiv(n, tn)
        read = m * k * (1 if axis == N else cols) + k * n * (1 if axis == M else rows)
        programs = rows * cols if axis == K else rows if axis == N else cols
        few = min(programs, 3) if axis == K else 3
        form = (axis, *(t for i, t in enumerate(tile) if i != axis))
        if tile[axis] > best.get(form, (0, 0))[0]:
            best[form] = (tile[axis], (few, read + programs * (held + streamed)),
                          ReadAheadConfig(tm, tn, tk, 1, 4, stream_axis=axis))
    return [c for _, _, c in sorted(best.values(), key=lambda b: b[1])]


def mxu_sides(dim):
    """tile_sides, none narrower than a matrix unit's array where `dim` is wider: part of the array would idle."""
    machine = config.CONFIG_MACHINE
    width = int(machine.vector_lanes) * int(machine.cp.get(compiler_contract("target").MXU_REGISTERS_KEY, 1))
    sides = tile_sides(dim)
    return [s for s in sides if s >= min(width, sides[-1])]


class NPUReadAheadConfigHeuristic(NPUMMTemplateConfigHeuristic):
    """The read-ahead mm: read_ahead_tiles, each with its count of streamed tiles."""

    def _tiles(self, m, n, k, dtype_size):
        return read_ahead_tiles(m, n, k, dtype_size, bias=self.bias)[:offered()]

    def _programs(self, m, n, tile):
        return grid(m, n, {"BLOCK_M": tile.block_m, "BLOCK_N": tile.block_n, "STREAM_AXIS": tile.stream_axis})[0]

    def _get_extra_config_key_and_kwargs(self, conf):
        return (conf.stream_axis,), {"STREAM_AXIS": conf.stream_axis}

    def _convert_config_to_template_kwargs(self, triton_config, m, n, k, out_dtype):
        """Upstream's, with the count of streamed tiles and whether the blocks divide M and N."""
        kwargs = super()._convert_config_to_template_kwargs(triton_config, m, n, k, out_dtype)
        block = [kwargs[f"BLOCK_{axis}"] for axis in "MNK"]
        axis = kwargs["STREAM_AXIS"]
        return {**kwargs, "TILES": int(ceildiv((m, n, k)[axis], block[axis])),
                "EVEN_M": m % block[M] == 0, "EVEN_N": n % block[N] == 0}


class NPUReadAheadAddmmConfigHeuristic(AddMMConfigMixin, NPUReadAheadConfigHeuristic):
    """addmm: the same with the bias tile counted."""

    bias = True


def templates_for(kernel_inputs, templates, op_name):
    """`templates`, the read-ahead mm in mm_template's place for an npu mm or addmm of static sizes, where it has a
    tile and the mm template does not read ahead by itself."""
    if op_name not in ("mm", "addmm") or kernel_inputs.device_type != "npu" or mm_template not in templates:
        return templates
    mnk = kernel_inputs.mnk_symbolic()
    if not all(isinstance(s, (int, sympy.Integer)) for s in mnk):
        return templates
    sizes = (*map(int, mnk), kernel_inputs.dtype().itemsize, op_name == "addmm")
    if any(reads_ahead(*sizes[:3], t) for t in gemm_tiles(*sizes)[:1]) or not read_ahead_tiles(*sizes):
        return templates
    counters["inductor"]["npu_mm_read_ahead"] += 1
    return [mm_read_ahead_template if t is mm_template else t for t in templates]


def reads_ahead(m, n, k, tile):
    """Whether the mm template reads every tile of its `tile` ahead: K in one, in at most two programs."""
    return tile.block_k >= k and ceildiv(m, tile.block_m) * ceildiv(n, tile.block_n) <= 2


def install():
    """Register the heuristics for npu, under mm and addmm."""
    register_template_heuristic(mm_read_ahead_template.uid, "npu", op_name="mm")(NPUReadAheadConfigHeuristic)
    register_template_heuristic(mm_read_ahead_template.uid, "npu", op_name="addmm")(NPUReadAheadAddmmConfigHeuristic)
