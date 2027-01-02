"""The config mm, bmm, addmm and baddbmm templates are offered on npu: this machine's first of gemm_tiles, none when no
tile is a legal block. Registered with Inductor's template heuristics; `fit` settles the tile at codegen."""

import itertools
import logging
import math

import sympy
from torch._inductor import ir
from torch._inductor.heuristics.template.registry import register_template_heuristic
from torch._inductor.heuristics.template.triton import BaseConfigHeuristic, MMTemplateConfigMixin
from torch._inductor.heuristics.template.triton_addmm import AddMMConfigMixin
from torch._inductor.kernel.bmm import bmm_template
from torch._inductor.kernel.mm import mm_template
from torch._inductor.kernel_inputs import MMKernelInputs
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate
from torch._inductor.utils import sympy_dot
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.decomposition.matmul import folded
from pytorchsim.frontend.decomposition.softmax import reads_rows
from pytorchsim.frontend.inductor import memory_space_assignment
from pytorchsim.frontend.inductor.gemm_tiles import batches_a_tile, fitting_tiles, gemm_tiles
from pytorchsim.frontend.inductor.matmul_window import Load, Matmul, Side
from pytorchsim.frontend.postgrad.assign_layouts import ORDERS, VIEWS
from pytorchsim.frontend.postgrad.compute_dot_operands import DOT_OPERANDS
from torch._inductor.runtime.runtime_utils import ceildiv
from pytorchsim.frontend.inductor.backend_options import options, tensor_arg

log = logging.getLogger(__name__)

BATCHED_BMM = r"""
{{def_kernel("A", "B")}}
    {% set each = "None, " if BLOCK_Q > 1 else "" %}
    {% set block_q = ("BLOCK_Q",) if BLOCK_Q > 1 else () %}
    M = {{size("A", -2)}}
    N = {{size("B", -1)}}
    K = {{size("A", -1)}}
    BATCH = {{size("A", 0)}}

    grid_n = (N + BLOCK_N - 1) // BLOCK_N
    pid = tl.program_id(0).to(INDEX_DTYPE)
    rm = pid // grid_n * BLOCK_M + tl.arange(0, BLOCK_M).to(INDEX_DTYPE)
    rn = pid % grid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
    matrix = {{"(tl.program_id(1).to(INDEX_DTYPE) * BLOCK_Q + tl.arange(0, BLOCK_Q).to(INDEX_DTYPE))[:, None, None]" if BLOCK_Q > 1 else "tl.program_id(1).to(INDEX_DTYPE)"}}
    rk = tl.arange(0, BLOCK_K).to(INDEX_DTYPE)

    m_mask, n_mask = (rm < M)[{{each}}:, None], (rn < N)[{{each}}None, :]
    {% if BLOCK_Q > 1 %}
    m_mask, n_mask = m_mask & (matrix < BATCH), n_mask & (matrix < BATCH)
    {% endif %}

    acc = tl.zeros(({{"BLOCK_Q, " if BLOCK_Q > 1}}BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
    for k_idx in range(0, tl.cdiv(K, BLOCK_K)):
        k_mask = rk < (K - k_idx * BLOCK_K)
        a_mask, b_mask = m_mask & k_mask[{{each}}None, :], k_mask[{{each}}:, None] & n_mask
        idx_q = matrix
        idx_m = rm[{{each}}:, None]
        idx_n = rk[{{each}}None, :] + k_idx * BLOCK_K
        {{load_input("A", "a", ("idx_q", "idx_m", "idx_n"), mask="a_mask",
                     indent_width=8, index_shape=block_q + ("BLOCK_M", "BLOCK_K"))}}
        idx_m = rk[{{each}}:, None] + k_idx * BLOCK_K
        idx_n = rn[{{each}}None, :]
        {{load_input("B", "b", ("idx_q", "idx_m", "idx_n"), mask="b_mask",
                     indent_width=8, index_shape=block_q + ("BLOCK_K", "BLOCK_N"))}}
        acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)

    idx_q, idx_m, idx_n = matrix, rm[{{each}}:, None], rn[{{each}}None, :]
    mask = m_mask & n_mask
    {{store_output(("idx_q", "idx_m", "idx_n"), "acc", "mask", val_shape=block_q + ("BLOCK_M", "BLOCK_N"))}}
"""

# A product whose rows have two dimensions, PART_M rows a part, all with the B of their matrix: a tile has a dimension
# for each, so that an address steps evenly along every one where the output lies in another order of them.
ROWS_MM = r"""
{{def_kernel("A", "B")}}
    {% set batched = BLOCK_Q is defined %}
    {% set several = batched and BLOCK_Q > 1 %}
    {% set each = "None, " if several else "" %}
    {% set at_q, block_q = ("idx_q",) if batched else (), ("BLOCK_Q",) if several else () %}
    {% set rows = block_q + ("BLOCK_M // BLOCK_R", "BLOCK_R") %}
    N = {{size("B", -1)}}
    K = {{size("A", -1)}}

    grid_n, grid_r = tl.cdiv(N, WINDOW_N), tl.cdiv(PART_M, WINDOW_R)
    pid = tl.program_id(0).to(INDEX_DTYPE)
    window_m = pid // grid_n
    im, ir = tl.arange(0, BLOCK_M // BLOCK_R)[{{each}}:, None, None], tl.arange(0, BLOCK_R)[{{each}}None, :, None]
    part = window_m // grid_r * WINDOW_M + im.to(INDEX_DTYPE)
    row = window_m % grid_r * WINDOW_R + ir.to(INDEX_DTYPE)
    jn, rk = tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_K).to(INDEX_DTYPE)
    rn = pid % grid_n * WINDOW_N + jn.to(INDEX_DTYPE)
    m_mask = (im < WINDOW_M) & (part < M // PART_M) & (ir < WINDOW_R) & (row < PART_M)
    n_mask = (jn < WINDOW_N) & (rn < N)
    {% if batched %}
    matrix = tl.program_id(1).to(INDEX_DTYPE) * WINDOW_Q
    {% endif %}
    {% if several %}
    BATCH = {{size("A", 0)}}
    iq = tl.arange(0, BLOCK_Q)
    matrix = matrix + iq.to(INDEX_DTYPE)
    q_mask = (iq < WINDOW_Q) & (matrix < BATCH)
    m_mask = m_mask & q_mask[:, None, None, None]
    {% endif %}

    acc = tl.zeros(({{(block_q + ("BLOCK_M", "BLOCK_N")) | join(", ")}}), dtype=ACC_TYPE)
    for k_idx in range(0, tl.cdiv(K, WINDOW_K)):
        k_mask = (rk < WINDOW_K) & (rk < K - k_idx * WINDOW_K)
        a_mask = m_mask & k_mask[{{each}}None, None, :]
        b_mask = k_mask[{{each}}:, None] & n_mask[{{each}}None, :]{{" & q_mask[:, None, None]" if several}}
        {% if batched %}
        idx_q = matrix{{"[:, None, None, None]" if several}}
        {% endif %}
        idx_n = rk[{{each}}None, None, :] + k_idx * WINDOW_K
        {{load_input("A", "a", at_q + ("part", "row", "idx_n"), mask="a_mask", indent_width=8,
                     index_shape=rows + ("BLOCK_K",))}}
        {% if batched %}
        idx_q = matrix{{"[:, None, None]" if several}}
        {% endif %}
        idx_m = rk[{{each}}:, None] + k_idx * WINDOW_K
        idx_n = rn[{{each}}None, :]
        {{load_input("B", "b", at_q + ("idx_m", "idx_n"), mask="b_mask", indent_width=8,
                     index_shape=block_q + ("BLOCK_K", "BLOCK_N"))}}
        acc += tl.dot(tl.reshape(a, ({{(block_q + ("BLOCK_M", "BLOCK_K")) | join(", ")}})), b, allow_tf32=ALLOW_TF32)

    acc = tl.reshape(acc, ({{(rows + ("BLOCK_N",)) | join(", ")}}))
    {% if batched %}
    idx_q = matrix{{"[:, None, None, None]" if several}}
    {% endif %}
    column = rn[{{each}}None, None, :]
    mask = m_mask & n_mask[{{each}}None, None, :]
    {{store_output(at_q + ("part", "row", "column"), "acc", "mask", val_shape=rows + ("BLOCK_N",))}}
"""

# A bmm that a reduction folds over its batch: a program makes its tile of one matrix after another.
WITHIN = r"""
    {% set part = PADDED + CUT %}
    {% macro within(side, window, matrix) %}
    {{- ([window] * (side in PADDED) + [matrix] * (side in CUT or side not in PADDED)) | join(" & ")}}
    {%- endmacro %}"""


FOLDED_BMM = r"""
{{def_kernel("A", "B")}}""" + WITHIN + r"""
    {% set several = BLOCK_Q > 1 %}
    {% set each = "None, " if several else "" %}
    {% set block_q = ("BLOCK_Q",) if several else () %}
    M = {{size("A", -2)}}
    N = {{size("B", -1)}}
    K = {{size("A", -1)}}
    BATCH = {{size("A", 0)}}

    grid_n = tl.cdiv(N, WINDOW_N)
    pid = tl.program_id(0).to(INDEX_DTYPE)
    im, jn, ik = tl.arange(0, BLOCK_M), tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_K)
    rm = pid // grid_n * WINDOW_M + im.to(INDEX_DTYPE)
    rn = pid % grid_n * WINDOW_N + jn.to(INDEX_DTYPE)
    rk = ik.to(INDEX_DTYPE)
    row, column = rm[{{each}}:, None], rn[{{each}}None, :]
    row_mask = {{within("m", "(im < WINDOW_M)[" + each + ":, None]", "(row < M)")}}
    column_mask = {{within("n", "(jn < WINDOW_N)[" + each + "None, :]", "(column < N)")}}
    {% if several %}
    iq = tl.arange(0, BLOCK_Q)
    {% endif %}
    {{totals_start()}}
    for q_idx in range(0, tl.cdiv(BATCH, WINDOW_Q)):
        {% if several %}
        idx_q = (q_idx * WINDOW_Q + iq.to(INDEX_DTYPE))[:, None, None]
        matrix_mask = {{within("q", "(iq < WINDOW_Q)[:, None, None]", "(idx_q < BATCH)")}}
        {% else %}
        idx_q = q_idx
        {% endif %}
        acc = tl.zeros(({{"BLOCK_Q, " if several}}BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
        for k_idx in range(0, tl.cdiv(K, WINDOW_K)):
            {% if not EVEN_K %}
            k_mask = {{within("k", "(ik < WINDOW_K)", "(rk < K - k_idx * WINDOW_K)")}}
            {% endif %}
            {% set q_mask = ["matrix_mask"] * (several and "q" in part) %}
            {% set a_mask = ["k_mask[" + each + "None, :]"] * (not EVEN_K) + ["row_mask"] * ("m" in part) + q_mask %}
            {% set b_mask = ["k_mask[" + each + ":, None]"] * (not EVEN_K) + ["column_mask"] * ("n" in part) + q_mask %}
            idx_m = row
            idx_n = rk[{{each}}None, :] + k_idx * WINDOW_K
            {{load_input("A", "a", ("idx_q", "idx_m", "idx_n"), mask=a_mask | join(" & ") or None, indent_width=12,
                         index_shape=block_q + ("BLOCK_M", "BLOCK_K"))}}
            idx_m = rk[{{each}}:, None] + k_idx * WINDOW_K
            idx_n = column
            {{load_input("B", "b", ("idx_q", "idx_m", "idx_n"), mask=b_mask | join(" & ") or None, indent_width=12,
                         index_shape=block_q + ("BLOCK_K", "BLOCK_N"))}}
            acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)

        mask = row_mask & column_mask{{" & matrix_mask" if several}}
        {{store_output(("idx_q", "row", "column"), "acc", "mask", indent_width=8,
                       val_shape=block_q + ("BLOCK_M", "BLOCK_N"))}}
    {{totals_end()}}
"""


WINDOWED_MM = r"""
{{def_kernel("A", "B")}}""" + WITHIN + r"""
    {% set batched = BLOCK_Q is defined %}
    {% set several = batched and BLOCK_Q > 1 %}
    {% set each = "None, " if several else "" %}
    {% set at_q, block_q = ("idx_q",) if batched else (), ("BLOCK_Q",) if several else () %}
    {% set looped = ROWS_IN_LOOP is defined %}
    {% set tab, more = ("    ", 4) if looped else ("", 0) %}
    M = {{size("A", -2)}}
    N = {{size("B", -1)}}
    K = {{size("A", -1)}}

    im, jn, ik = tl.arange(0, BLOCK_M), tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_K)
    {% if looped %}
    for m_idx in range(0, tl.cdiv(M, WINDOW_M)):
    {% endif %}
{{tab}}    rm = {{"m_idx" if looped else "tl.program_id(0).to(INDEX_DTYPE)"}} * WINDOW_M + im.to(INDEX_DTYPE)
{{tab}}    rk = ik.to(INDEX_DTYPE)
{{tab}}    row = rm[{{each}}:, None]
    {% if looped %}
        {{epilogue_inputs("row", indent=2, rounded=True)}}
    {% endif %}
{{tab}}    row_mask = {{within("m", "(im < WINDOW_M)[" + each + ":, None]", "(row < M)")}}
    {% if several %}
{{tab}}    BATCH = {{size("A", 0)}}
{{tab}}    iq = tl.arange(0, BLOCK_Q)
{{tab}}    idx_q = (tl.program_id(1).to(INDEX_DTYPE) * WINDOW_Q + iq.to(INDEX_DTYPE))[:, None, None]
{{tab}}    matrix_mask = {{within("q", "(iq < WINDOW_Q)[:, None, None]", "(idx_q < BATCH)")}}
    {% elif batched %}
{{tab}}    idx_q = tl.program_id(1).to(INDEX_DTYPE)
    {% endif %}
{{tab}}    {{totals_start()}}
{{tab}}    for n_idx in range(0, tl.cdiv(N, WINDOW_N)):
{{tab}}        rn = n_idx * WINDOW_N + jn.to(INDEX_DTYPE)
{{tab}}        column = rn[{{each}}None, :]
{{tab}}        column_mask = {{within("n", "(jn < WINDOW_N)[" + each + "None, :]", "(column < N)")}}
{{tab}}        acc = tl.zeros(({{"BLOCK_Q, " if several}}BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
{{tab}}        for k_idx in range(0, tl.cdiv(K, WINDOW_K)):
            {% if not EVEN_K %}
{{tab}}            k_mask = {{within("k", "(ik < WINDOW_K)", "(rk < K - k_idx * WINDOW_K)")}}
            {% endif %}
            {% set q_mask = ["matrix_mask"] * ("q" in part) %}
            {% set a_mask = ["k_mask[" + each + "None, :]"] * (not EVEN_K) + ["row_mask"] * ("m" in part) + q_mask %}
            {% set b_mask = ["k_mask[" + each + ":, None]"] * (not EVEN_K) + ["column_mask"] * ("n" in part) + q_mask %}
{{tab}}            idx_m = row
{{tab}}            idx_n = rk[{{each}}None, :] + k_idx * WINDOW_K
{{tab}}            {{load_input("A", "a", at_q + ("idx_m", "idx_n"), mask=a_mask | join(" & ") or None,
                         indent_width=12 + more, index_shape=block_q + ("BLOCK_M", "BLOCK_K"))}}
{{tab}}            idx_m = rk[{{each}}:, None] + k_idx * WINDOW_K
{{tab}}            idx_n = column
{{tab}}            {{load_input("B", "b", at_q + ("idx_m", "idx_n"), mask=b_mask | join(" & ") or None,
                         indent_width=12 + more, index_shape=block_q + ("BLOCK_K", "BLOCK_N"))}}
{{tab}}            acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)

{{tab}}        mask = row_mask & column_mask{{" & matrix_mask" if several}}
{{tab}}        {{store_output(at_q + ("row", "column"), "acc", "mask", indent_width=8 + more,
                       val_shape=block_q + ("BLOCK_M", "BLOCK_N"))}}
{{tab}}    {{totals_end()}}
"""

# An mm whose program holds a window of B for every window of rows of A. xindex is load_input's own name: a loop keeps a
# name's shape, which is the store's here.
HELD_MM = r"""
{{def_kernel("A", "B")}}
    M = {{size("A", 0)}}
    N = {{size("B", -1)}}
    K = {{size("A", -1)}}

    im, jn = tl.arange(0, BLOCK_M).to(INDEX_DTYPE), tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
    rk = tl.arange(0, BLOCK_K).to(INDEX_DTYPE)
    rn = tl.program_id(0).to(INDEX_DTYPE) * WINDOW_N + jn
    n_mask, k_mask = (jn < WINDOW_N) & (rn < N), rk < K
    b_mask = k_mask[:, None] & n_mask[None, :]
    b_row, b_column = rk[:, None], rn[None, :]
    {{load_input("B", "b", ("b_row", "b_column"), mask="b_mask", indent_width=4, index_shape=("BLOCK_K", "BLOCK_N"))}}
    xindex = im[:, None] + jn[None, :]

    for m_idx in range(0, tl.cdiv(M, WINDOW_M)):
        rm = m_idx * WINDOW_M + im
        m_mask = (im < WINDOW_M) & (rm < M)
        a_mask = m_mask[:, None] & k_mask[None, :]
        a_row, a_column = rm[:, None], rk[None, :]
        {{load_input("A", "a", ("a_row", "a_column"), mask="a_mask", indent_width=8,
                     index_shape=("BLOCK_M", "BLOCK_K"))}}

        acc = tl.dot(a, b, allow_tf32=ALLOW_TF32, out_dtype=ACC_TYPE)

        idx_m = rm[:, None]
        idx_n = rn[None, :]
        mask = m_mask[:, None] & n_mask[None, :]
        {{store_output(("idx_m", "idx_n"), "acc", "mask", indent_width=8, val_shape=("BLOCK_M", "BLOCK_N"))}}
"""


PARTED_MM = r"""
{{def_kernel("A", "B")}}""" + WITHIN + r"""
    {% set by_rows = PART_M is defined %}
    {% set rows = ("BLOCK_M // BLOCK_R", "BLOCK_R") if by_rows else ("BLOCK_M",) %}
    {% set columns = ("BLOCK_N",) if by_rows else ("BLOCK_H", "BLOCK_N // BLOCK_H") %}
    M = {{size("A", 0)}}
    N = {{size("B", -1)}}
    K = {{size("A", -1)}}

    pid, ik = tl.program_id(0).to(INDEX_DTYPE), tl.arange(0, BLOCK_K).to(INDEX_DTYPE)
    {% if by_rows %}
    grid_r = tl.cdiv(PART_M, WINDOW_R)
    im, ir = tl.arange(0, BLOCK_M // BLOCK_R)[:, None], tl.arange(0, BLOCK_R)[None, :]
    part, of_part = pid // grid_r * WINDOW_M + im.to(INDEX_DTYPE), pid % grid_r * WINDOW_R + ir.to(INDEX_DTYPE)
    a_row = (part * PART_M + of_part)[:, :, None]
    rows_inside = {{within("m", "(im < WINDOW_M)", "(part < M // PART_M)")}}
    rows_inside = (rows_inside & {{within("r", "(ir < WINDOW_R)", "(of_part < PART_M)")}})[:, :, None]
    row, row_mask = a_row, rows_inside
    {% else %}
    im = tl.arange(0, BLOCK_M)
    a_row = (pid * WINDOW_M + im.to(INDEX_DTYPE))[:, None]
    rows_inside = {{within("m", "(im < WINDOW_M)[:, None]", "(a_row < M)")}}
    row, row_mask = a_row[:, :, None], rows_inside[:, :, None]
    {% endif %}
    {% if by_rows %}
    for n_idx in range(0, tl.cdiv(N, WINDOW_N)):
        jn = tl.arange(0, BLOCK_N)
        b_column = (n_idx * WINDOW_N + jn.to(INDEX_DTYPE))[None, :]
        columns_inside = {{within("n", "(jn < WINDOW_N)[None, :]", "(b_column < N)")}}
        column, column_mask = b_column[None, :, :], columns_inside[None, :, :]
    {% else %}
    for n_idx in range(0, tl.cdiv(PART_N, WINDOW_N)):
        for h_idx in range(0, tl.cdiv(N // PART_N, WINDOW_H)):
            ih, jn = tl.arange(0, BLOCK_H)[:, None], tl.arange(0, BLOCK_N // BLOCK_H)[None, :]
            part, of_part = h_idx * WINDOW_H + ih.to(INDEX_DTYPE), n_idx * WINDOW_N + jn.to(INDEX_DTYPE)
            b_column = (part * PART_N + of_part)[None, :, :]
            columns_inside = {{within("h", "(ih < WINDOW_H)", "(part < N // PART_N)")}}
            columns_inside = (columns_inside & {{within("n", "(jn < WINDOW_N)", "(of_part < PART_N)")}})[None, :, :]
            column, column_mask = b_column, columns_inside
    {% endif %}
    {% set tab, indent = ("    ", 8) if by_rows else ("        ", 12) %}
    {% set a_each, b_each = "None, " * (rows | length), ", None" * (columns | length) %}
    {% set a_mask = ["(idx_n < K)"] * (not EVEN_K) + ["rows_inside"] * ("m" in part or "r" in part) %}
    {% set b_mask = ["(idx_m < K)"] * (not EVEN_K) + ["columns_inside"] * ("h" in part or "n" in part) %}
{{tab}}    idx_m = a_row
{{tab}}    idx_n = ik[{{a_each}}:]
{{tab}}    {{load_input("A", "a", ("idx_m", "idx_n"), mask=a_mask | join(" & ") or None, indent_width=indent,
                 index_shape=rows + ("BLOCK_K",))}}
{{tab}}    idx_m = ik[:{{b_each}}]
{{tab}}    idx_n = b_column
{{tab}}    {{load_input("B", "b", ("idx_m", "idx_n"), mask=b_mask | join(" & ") or None, indent_width=indent,
                 index_shape=("BLOCK_K",) + columns)}}
{{tab}}    acc = tl.dot(tl.reshape(a, (BLOCK_M, BLOCK_K)), tl.reshape(b, (BLOCK_K, BLOCK_N)), allow_tf32=ALLOW_TF32,
{{tab}}                 out_dtype=ACC_TYPE)
{{tab}}    acc = tl.reshape(acc, ({{(rows + columns) | join(", ")}}))
{{tab}}    mask = row_mask & column_mask
{{tab}}    {{store_output(("row", "column"), "acc", "mask", indent_width=indent, val_shape=rows + columns)}}
"""
"""A window of all of K that cuts both the parts of the output's columns, or of its rows, and the PART_N or PART_M elements of
one: a tile has a dimension for each, so that an address steps evenly along every one."""


@SymbolicGridFn
def windowed_mm_grid(m, n, meta, *, cdiv):
    if part := meta.get("PART_M"):
        return cdiv(m // part, meta["WINDOW_M"]) * cdiv(part, meta["WINDOW_R"]), 1, 1
    return 1 if "ROWS_IN_LOOP" in meta else cdiv(m, meta["WINDOW_M"]), 1, 1


@SymbolicGridFn
def held_mm_grid(m, n, meta, *, cdiv):
    return cdiv(n, meta["WINDOW_N"]), 1, 1


@SymbolicGridFn
def windowed_bmm_grid(b, m, n, meta, *, cdiv):
    return cdiv(m, meta["WINDOW_M"]), cdiv(b, meta["WINDOW_Q"]), 1


@SymbolicGridFn
def batched_bmm_grid(b, m, n, meta, *, cdiv):
    return cdiv(m, meta["BLOCK_M"]) * cdiv(n, meta["BLOCK_N"]), cdiv(b, meta["BLOCK_Q"]), 1


@SymbolicGridFn
def rows_mm_grid(*args, cdiv):
    *batch, parts, part, n, meta = args
    rows = cdiv(parts, meta["WINDOW_M"]) * cdiv(part, meta["WINDOW_R"])
    return rows * cdiv(n, meta["WINDOW_N"]), cdiv(batch[0], meta["WINDOW_Q"]) if batch else 1, 1


batched_bmm_template = TritonTemplate(name="batched_bmm", grid=batched_bmm_grid, source=BATCHED_BMM,
                                      cache_codegen_enabled_for_template=True, prologue_loads_all_inputs=True)


rows_mm_template = TritonTemplate(name="rows_mm", grid=rows_mm_grid, source=ROWS_MM,
                                  cache_codegen_enabled_for_template=True, prologue_loads_all_inputs=True)


windowed_mm_template = TritonTemplate(name="windowed_mm", grid=windowed_mm_grid, source=WINDOWED_MM,
                                          cache_codegen_enabled_for_template=True, prologue_loads_all_inputs=True)

held_mm_template = TritonTemplate(name="held_mm", grid=held_mm_grid, source=HELD_MM,
                                  cache_codegen_enabled_for_template=True, prologue_loads_all_inputs=True)


@SymbolicGridFn
def folded_bmm_grid(b, m, n, meta, *, cdiv):
    return cdiv(m, meta["WINDOW_M"]) * cdiv(n, meta["WINDOW_N"]), 1, 1


folded_bmm_template = TritonTemplate(name="folded_bmm", grid=folded_bmm_grid, source=FOLDED_BMM,
                                    cache_codegen_enabled_for_template=True, prologue_loads_all_inputs=True)

parted_mm_template = TritonTemplate(name="parted_mm", grid=windowed_mm_grid, source=PARTED_MM,
                                    cache_codegen_enabled_for_template=True, prologue_loads_all_inputs=True)


class NPUMMTemplateConfigHeuristic(MMTemplateConfigMixin, BaseConfigHeuristic):
    """mm and bmm: the tile of this machine for operands where the scratchpad will have them."""

    bias = False
    def _get_template_configs_impl(self, kernel_inputs, op_name, **kwargs):
        """Upstream's, for the tiles of a GEMM whose A is where memory_space_assignment will have it: one another kernel
        makes, of no more bytes than the scratchpad gives a graph, is on chip; an input of the graph is read from DRAM."""
        a = kernel_inputs.nodes()[kernel_inputs._mat1_idx]
        held = memory_space_assignment._machine(config.CONFIG_MACHINE).budget
        size = V.graph.sizevars.optimization_hint(a.get_layout().storage_size()) * a.get_dtype().itemsize
        self.a_on_chip = a.get_name() not in V.graph.graph_inputs and size <= held
        yield from super()._get_template_configs_impl(kernel_inputs, op_name, **kwargs)

    def _tiles(self, m, n, k, dtype_size):
        """The tile offered for an m x n x k GEMM, the cheapest, or none."""
        return gemm_tiles(m, n, k, dtype_size, self.bias, self._matmul(m, n, k, dtype_size))[:1]

    def _matmul(self, m, n, k, dtype_size):
        """The Matmul of `batch` such GEMMs before what is fused is known."""
        pack = max(4 // int(dtype_size), 1)
        return Matmul(m, n, k, a=Side((Load(pack, self.a_on_chip),)), b=Side((Load(pack, False),)),
                      outputs=((pack, False),), batch=self.batch)

    def _get_config_generator(self):
        def configs(m, n, k, **kwargs):
            mnk = [int(V.graph.sizevars.optimization_hint(s)) for s in (m, n, k)]
            tiles = self._tiles(*mnk, kwargs.get("dtype_size", 4))
            if not tiles:
                log.warning("no mapped tile for %sx%sx%s is a legal Triton block", *mnk)
            yield from self._finalize_mm_configs(tiles)

        return configs

    def get_extra_kwargs(self, kernel_inputs, op_name):
        """Upstream's, and with several tiles the options a choice is compiled and timed with before its final
        kernel exists: the inputs' and output's spans, and the largest grid of the tiles (the final kernel's own
        options replace them)."""
        kwargs = super().get_extra_kwargs(kernel_inputs, op_name)
        hint = V.graph.sizevars.optimization_hint
        m, n, k = [int(hint(s)) for s in kernel_inputs.mnk_symbolic()]
        tiles = self._tiles(m, n, k, kernel_inputs.dtype().itemsize)
        if len(tiles) < 2:
            return kwargs
        out = kernel_inputs.output_layout()
        args = [tensor_arg("in", node.get_layout()) for node in kernel_inputs.nodes()] + [tensor_arg("out", out)]
        batch = int(hint(out.size[0])) if len(out.size) == 3 else 1
        grid = [max(ceildiv(m, t.block_m) * ceildiv(n, t.block_n) for t in tiles), batch, 1]
        return {**kwargs, "triton_meta": {"backend_options": options(args, grid, ["z", "y", "x"], True)}}


class NPUAddmmTemplateConfigHeuristic(AddMMConfigMixin, NPUMMTemplateConfigHeuristic):
    """addmm and baddbmm: the same tiles with the bias tile counted."""

    bias = True


class NPURowsMMTemplateConfigHeuristic(NPUMMTemplateConfigHeuristic):
    """torchsim.rows_mm: the tiles of the product with its rows as one dimension, as `_in_parts` has them."""

    def _get_template_configs_impl(self, kernel_inputs, op_name, **kwargs):
        sizes = [[int(V.graph.sizevars.optimization_hint(n)) for n in x.get_size()] for x in kernel_inputs.nodes()]
        self.batch, *gemm = gemm_of(*sizes)
        for choice in super()._get_template_configs_impl(kernel_inputs, op_name, **kwargs):
            tile, size = (choice["BLOCK_M"], choice["BLOCK_N"], choice["BLOCK_K"]), kernel_inputs.dtype().itemsize
            matrices = batches_a_tile(self._matmul(*gemm, size), tile, gemm, size) if self.batch > 1 else None
            yield {**choice, **_in_parts((*tile, matrices), sizes[0][-3:-1])}


class RowsMMKernelInputs(MMKernelInputs):
    """A rows_mm's, M all the rows of a matrix."""

    def mnk_symbolic(self):
        _, m, n, k = gemm_of(*(x.get_size() for x in self.nodes()))
        return m, n, k


def gemm_of(a, b):
    """(matrices, M, N, K) of the product of tensors of sizes `a`, whose rows may have several dimensions, and `b`."""
    return math.prod(b[:-2]), math.prod(a[len(b) - 2:-1]), b[-1], a[-1]


def _in_parts(window, rows, some=None):
    """The constants of ROWS_MM for a `window` (M, N, K, matrices or None) of a product with (parts, rows of each)
    `rows`: `some` (parts, rows of each); or whole parts, or rows of one part where the window has fewer."""
    (m, n, k, matrices), (parts, part) = window, rows
    taken, each = some or (min(max(m // part, 1), parts), min(m, part))
    steps = dict(WINDOW_M=taken, WINDOW_R=each, WINDOW_N=n, WINDOW_K=k)
    blocks = {name.replace("WINDOW", "BLOCK"): next_power_of_2(step) for name, step in steps.items()}
    blocks["BLOCK_M"] *= blocks["BLOCK_R"]
    if matrices:
        steps, blocks = {**steps, "WINDOW_Q": matrices}, {**blocks, "BLOCK_Q": next_power_of_2(matrices)}
    return {**steps, **blocks, "M": parts * part, "PART_M": part}


def reduces(nodes):
    """Whether scheduler nodes `nodes`, a template's kernel, reduce its output."""
    return any(not n.is_template() and n.is_reduction() for n in nodes)


def _has_row_maxima(nodes):
    """Whether scheduler nodes `nodes`, a template's kernel, compute the maxima of the rows of its output."""
    return any(map(reads_rows, nodes[next(i for i, n in enumerate(nodes) if n.is_template()):]))


def reduced_parts(nodes):
    """The elements of a row each reduction of scheduler nodes `nodes` folds into one."""
    return {int(node.group[1][1]) for node in nodes if node.is_reduction()}


def holds_operand_rows(node, made):
    """Whether node `made` computes the first factor of the matmul of kernel `node`, whose tile has whole rows of it,
    which `fit` leaves whole."""
    render = next((n.node.make_kernel_render(n.node)[1] for n in node.get_nodes() if n.is_template() and isinstance(
        n.node, ir.TritonTemplateBuffer) and n.node.make_kernel_render), None)
    if render is None or render.args[0] not in (batched_bmm_template.template, rows_mm_template.template):
        return False
    a = next(n.node for n in node.get_nodes() if n.is_template()).inputs[-2]
    return a.get_name() in made.get_buffer_names() and render.args[1]["BLOCK_K"] >= V.graph.sizevars.optimization_hint(
        a.get_size()[-1])


def folded_axis(nodes, node):
    """The axis of the output of the template among scheduler nodes `nodes` that the reduction `node` folds: -1 each
    row or each of its equal parts, -2 the whole columns of each matrix, -3 each whole matrix, 0 the batch; else None."""
    template = next(n.node for n in nodes if n.is_template())
    size = template.get_layout().size
    if len(template.inputs) < 2:
        return None
    body = node._body.merge_loops()
    if len([n for n in size if n != 1]) < 2 or not all(
            isinstance(n, (int, sympy.Integer)) for n in (*size, *itertools.chain(*body.sizes))):
        return None
    (kept, folded), (kept_vars, folded_vars) = body.sizes, body.vars
    count, made = math.prod(folded), output_names(nodes)
    strides = {name: V.graph.get_buffer(name).get_layout().stride for name in made}
    reads = [(index, strides[name][-2] if len(strides[name]) > 1 else size[-1])
             for name in made for index in body.get_all_read_expr(name)]
    if not reads or math.prod(kept) * count != math.prod(size):
        return None
    dense = lambda ranges, variables: sympy_dot(ir.FlexibleLayout.contiguous_strides(ranges), variables)

    def walks(rows, columns):
        """Whether every read steps through the (lengths, variables) `rows`, outermost first, by the buffer's row, which
        Inductor may pad, and through `columns` one element after another."""
        row, column = dense(*rows), dense(*columns)
        return all(sympy.expand(index - row * stride - column) == 0 for index, stride in reads)

    if count == size[-1] and walks((kept, kept_vars), (folded, folded_vars)):
        return -1
    if (count == size[-1] or count == next_power_of_2(int(count)) and size[-1] % count == 0) and walks(
            ((), ()), ([*kept, *folded], [*kept_vars, *folded_vars])):
        return -1
    b = nodes[next(i for i, n in enumerate(nodes) if n.is_template())].node.inputs[-1]
    if len(size) == len(b.get_size()) == 3 and count == size[0] and all(sympy.expand(
            index - dense([*folded, *kept], [*folded_vars, *kept_vars])) == 0 for index, _ in reads):
        return 0
    if count == size[-2] and len(folded) == 1 and kept[-1] == size[-1] and walks(
            ([*kept[:-1], *folded], [*kept_vars[:-1], *folded_vars]), (kept[-1:], kept_vars[-1:])):
        return -2
    if count == size[-1] * size[-2] and all(stride == size[-1] and sympy.expand(
            index - dense([*kept, *folded], [*kept_vars, *folded_vars])) == 0 for index, stride in reads):
        return -3
    return None


def output_names(nodes):
    """The buffers in which the kernel of scheduler nodes `nodes` has its template's output or what a loop makes of it."""
    at = next(i for i, n in enumerate(nodes) if n.is_template())
    return {name for n in nodes[at:] if n.is_template() or not n.is_reduction() for name in n.get_buffer_names()}


def _folds(nodes, axis):
    """Whether a reduction of scheduler nodes `nodes`, a template's kernel, folds `axis` of its output (folded_axis)."""
    return any(not n.is_template() and n.is_reduction() and folded_axis(nodes[:i], n) == axis
               for i, n in enumerate(nodes))


def folds_batch(nodes):
    """Whether scheduler nodes `nodes`, a template's kernel, reduce its output over the batch."""
    return _folds(nodes, 0)


def reduces_columns(nodes):
    """Whether a reduction of scheduler nodes `nodes`, a template's kernel, folds whole columns of its output."""
    return _folds(nodes, -2)


def reduces_matrices(nodes):
    """Whether a reduction of scheduler nodes `nodes`, a template's kernel, folds each whole matrix of its output."""
    return _folds(nodes, -3)


def holds_folded(nodes):
    """Whether the kernel of scheduler nodes `nodes`, in order, is an mm's or a bmm's, batched or not, that `fit`
    finds a tile for (_tiles_it_takes) beside a tile of each tensor the others read or write."""
    at = next(i for i, n in enumerate(nodes) if n.is_template())
    node = nodes[at].node
    if not isinstance(node, ir.TritonTemplateBuffer) or node.make_kernel_render is None:
        return False
    _, render = node.make_kernel_render(node)
    batch = folds_batch(nodes)
    if render.args[0] not in MM_TEMPLATES:
        return False
    *bias, a, b = node.inputs
    if batch and bias:
        return False
    sides = {**{x.get_name(): "mn" for x in (*bias, node)}, a.get_name(): "mk", b.get_name(): "kn"}
    for n in reversed(nodes[:at]):
        of = next(sides.pop(name) for name in n.get_buffer_names() if name in sides)
        sides = {**{dep.name: of for dep in n.read_writes.reads}, **sides}
    for n in nodes[at + 1:]:
        sides = {**{dep.name: "mn" for dep in (*n.read_writes.reads, *n.read_writes.writes)}, **sides}
    held = [(V.graph.get_dtype(name).itemsize, *of, False) for name, of in sides.items()]
    _, m, n, k = (int(V.graph.sizevars.optimization_hint(s)) for s in gemm_of(a.get_size(), b.get_size()))
    takes = _tiles_it_takes(nodes, render.args[0], m, n)
    n = _held_columns(nodes, n)
    return any(takes(tile) for tile in fitting_tiles(m, n, k, a.get_dtype().itemsize, bool(bias), held))


def _held_columns(nodes, n):
    """The columns, of the `n` of its output, that the kernel of scheduler nodes `nodes` holds in a tile of all: where
    it folds rows or takes their maxima the whole power of two, as the reduction reads those past `n` too, which the
    compiler else cuts."""
    rows = _has_row_maxima(nodes) or reduces(nodes) and not folds_batch(nodes) and not reduces_columns(nodes)
    return next_power_of_2(n) if rows else n


def _tiles_it_takes(nodes, template, m, n):
    """Whether the kernel of scheduler nodes `nodes` can take a tile of its m x n output: any, where it folds no row or
    column or can step through the columns of the rows, the parts of a row or the matrices it folds, these in whole
    columns; else one of whole rows, as where it takes their maxima, of whole columns or of whole matrices."""
    if _has_row_maxima(nodes):
        return lambda tile: tile[1] >= n
    if not reduces(nodes) or folds_batch(nodes):
        return lambda tile: True
    if reduces_columns(nodes):
        return lambda tile: tile[0] >= m
    steps = template not in (bmm_template.template, rows_mm_template.template)
    if reduces_matrices(nodes):
        return lambda tile: tile[0] >= m and (tile[1] >= n or steps)
    parts = reduced_parts(nodes) - {n}
    return lambda tile: tile[1] >= n or steps and all(tile[1] % part == 0 for part in parts)


MM_TEMPLATES = mm_template.template, bmm_template.template, batched_bmm_template.template, rows_mm_template.template


def install():
    """Register both for npu, under mm and bmm's templates and their addmm forms."""
    register_template_heuristic(mm_template.uid, "npu")(NPUMMTemplateConfigHeuristic)
    register_template_heuristic(bmm_template.uid, "npu")(NPUMMTemplateConfigHeuristic)
    register_template_heuristic(mm_template.uid, "npu", op_name="addmm")(NPUAddmmTemplateConfigHeuristic)
    register_template_heuristic(bmm_template.uid, "npu", op_name="baddbmm")(NPUAddmmTemplateConfigHeuristic)
