"""The config mm, bmm, addmm and baddbmm templates are offered on npu: this machine's first of gemm_tiles, none when no
tile is a legal block. Registered with Inductor's template heuristics; `fit` settles the tile at codegen."""

import functools
import itertools
import logging
import math

import sympy
import torch
from torch._inductor import ir
from torch._inductor.dependencies import MemoryDep, extract_read_writes
from torch._inductor.heuristics.template.registry import register_template_heuristic
from torch._inductor.heuristics.template.triton import BaseConfigHeuristic, MMTemplateConfigMixin
from torch._inductor.heuristics.template.triton_addmm import AddMMConfigMixin
from torch._inductor.kernel.bmm import bmm_template
from torch._inductor.kernel.mm import mm_template
from torch._inductor.kernel.mm_common import mm_args, use_native_matmul
from torch._inductor.kernel_inputs import MMKernelInputs
from torch._inductor.lowering import user_lowerings
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate, autotune_select_algorithm
from torch._inductor.utils import ModularIndexing, sympy_dot
from torch._inductor.virtualized import V
from torch.utils._sympy.functions import FloorDiv

from pytorchsim import config
from pytorchsim.frontend.decomposition.matmul import folded
from pytorchsim.frontend.decomposition.softmax import reads_rows
from pytorchsim.frontend.inductor import gather_window, memory_space_assignment
from pytorchsim.frontend.inductor.gemm_tiles import batches_a_tile, fits, fitting_tiles, gemm_tiles
from pytorchsim.frontend.inductor.kernel import NpuTemplateKernel
from pytorchsim.frontend.inductor.matmul_window import Load, Matmul, Side, matmul_of, window_bytes
from pytorchsim.frontend.postgrad.assign_layouts import ORDERS, VIEWS, stored_order
from pytorchsim.frontend.postgrad.compute_dot_operands import DOT_OPERANDS

log = logging.getLogger(__name__)
logger = config.setup_logger()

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
    a_on_chip = False
    batch = 1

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


class NPUAddmmTemplateConfigHeuristic(AddMMConfigMixin, NPUMMTemplateConfigHeuristic):
    """addmm and baddbmm: the same tiles with the bias tile counted."""

    bias = True


class NPUBatchedBMMTemplateConfigHeuristic(NPUMMTemplateConfigHeuristic):
    """bmm of several matrices: the tiles of XLA's window over the batch too, BLOCK_Q matrices of it."""

    def _get_template_configs_impl(self, kernel_inputs, op_name, **kwargs):
        hint = V.graph.sizevars.optimization_hint
        self.batch, *gemm = (int(hint(s)) for s in (kernel_inputs.output_layout().size[0], *kernel_inputs.mnk_symbolic()))
        for choice in super()._get_template_configs_impl(kernel_inputs, op_name, **kwargs):
            tile, size = (choice["BLOCK_M"], choice["BLOCK_N"], choice["BLOCK_K"]), kernel_inputs.dtype().itemsize
            if self.batch > 1:
                yield {**choice, "BLOCK_Q": batches_a_tile(self._matmul(*gemm, size), tile, gemm, size, self.bias)}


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


class NPUBatchedBaddbmmTemplateConfigHeuristic(AddMMConfigMixin, NPUBatchedBMMTemplateConfigHeuristic):
    """baddbmm of several matrices."""

    bias = True


def _freeze_buffers_read(x):
    """Fix, in their dimensions' own order, the layouts still open of the buffers that `x`, a view of a whole computed
    matrix, is computed from, where the view has strides in them in that order and none in the one Inductor would
    choose."""
    view = x.data if isinstance(x, ir.TensorBox) else x
    made = view.unwrap_view().data if isinstance(view, ir.ReinterpretView) else None
    if not isinstance(made, ir.ComputedBuffer) or not isinstance(made.data, ir.Pointwise) or \
            made.get_numel() != view.get_numel():
        return
    size, load = view.get_size(), made.data.make_loader()
    reindex = ir.View.dynamic_reshape_indexer(made.get_size(), size)

    def has_strides(buffer, layout):
        """Whether the view's index into `buffer` laid out as `layout` is a sum of strides."""
        flexible, allowed = buffer.layout, ir.FlexibleLayout.allow_indexing
        buffer.layout, ir.FlexibleLayout.allow_indexing = layout, True
        try:
            reads = extract_read_writes(lambda at: load(reindex(at)), size).reads
        finally:
            buffer.layout, ir.FlexibleLayout.allow_indexing = flexible, allowed
        return not any(dep.simplify_with_ranges().index.has(FloorDiv, ModularIndexing) for dep in reads
                       if dep.name == buffer.get_name() and isinstance(dep, MemoryDep))

    for buffer in map(V.graph.get_buffer, made.get_read_names()):
        order = buffer.get_fill_order() if isinstance(buffer.get_layout(), ir.FlexibleLayout) else None
        if order and not has_strides(buffer, buffer.layout.as_fill_order(order)) and has_strides(
                buffer, buffer.layout.get_fixed_layout_without_freezing()):
            buffer.freeze_layout()


def _batched_bmm(name, mat1, mat2, *bias, scalars=None, out_dtype=None, layout=None):
    """bmm or baddbmm of several matrices by batched_bmm_template on npu, which computes its operands too; None, for
    Inductor's own, of one."""
    if ir.get_device_type(mat1) != "npu" or use_native_matmul(mat1, mat2):
        return None
    order = stored_order(V.current_node) if layout is None else None
    _, _, _, layout, mat1, mat2, *bias = mm_args(mat1, mat2, *bias, layout=layout, out_dtype=out_dtype)
    if order:
        layout = ir.FixedLayout(layout.device, layout.dtype, layout.size,
                                ir.FlexibleLayout.stride_ordered(layout.size, order[::-1]))
    for x in (mat1, mat2):
        _freeze_buffers_read(x)
    kernel_inputs = MMKernelInputs([*bias, mat1, mat2], scalars=scalars, out_dtype=out_dtype)
    if order:
        kernel_inputs.output_layout = lambda flexible=True: layout
    choices = V.choices.get_template_configs(kernel_inputs, [batched_bmm_template], name)
    return autotune_select_algorithm(name, choices, kernel_inputs.nodes(), layout)[0] if choices else None


def _lower_bmm(mat1, mat2, out_dtype=None, *, layout=None):
    return _batched_bmm("bmm", mat1, mat2, out_dtype=out_dtype, layout=layout)


def _lower_rows_mm(mat1, mat2):
    """torchsim.rows_mm by rows_mm_template on npu, whose tensors have a dimension of matrices, if several, and two of
    rows, stored in the order stored_order gives; for any other by the bmm of its matrices, in their own order, or the
    mm of its one, whose kernel computes its operands."""
    from torch._inductor.lowering import lowerings

    view = lambda x, size: lowerings[torch.ops.aten.view.default](x, list(size))
    (*_, k), (*batch, _, n) = mat1.get_size(), mat2.get_size()
    shape, batch = [*mat1.get_size()[:-1], n], [d for d in batch if d != 1]
    rows, choices = [d for d in mat1.get_size()[len(mat2.get_size()) - 2:-1] if d != 1], None
    if len(rows) == 2 and len(batch) < 2 and ir.get_device_type(mat1) == "npu":
        a, b, size = view(mat1, [*batch, *rows, k]), view(mat2, [*batch, k, n]), [*batch, *rows, n]
        held = [d for d in stored_order(V.current_node) or range(len(shape)) if shape[d] != 1]
        strides = ir.FlexibleLayout.fill_ordered(size, [sorted(held).index(d) for d in reversed(held)])
        layout = ir.FixedLayout(mat1.get_device_or_error(), mat1.get_dtype(), size, strides)
        _, _, _, layout, a, b = mm_args(a, b, layout=layout)
        for x in (a, b):
            _freeze_buffers_read(x)
        inputs = RowsMMKernelInputs([a, b])
        inputs.output_layout = lambda flexible=True: layout
        choices = V.choices.get_template_configs(inputs, [rows_mm_template], "rows_mm")
    if choices:
        made, _ = autotune_select_algorithm("rows_mm", choices, inputs.nodes(), layout)
    else:
        sizes = folded(mat1.get_size(), mat2.get_size())
        one = sizes[0][0] == 1
        a, b = (view(x, size[1:] if one else size) for x, size in zip((mat1, mat2), sizes))
        plain = ir.FlexibleLayout(mat1.get_device_or_error(), mat1.get_dtype(), [*a.get_size()[:-1], n])
        made = (lowerings[torch.ops.aten.mm.default](a, b, layout=plain) if one else
                _lower_bmm(a, b, layout=plain) or lowerings[torch.ops.aten.bmm.default](a, b))
    made.data.data.origin_node = V.current_node
    return view(made, shape)


def _lower_baddbmm(inp, mat1, mat2, *, beta=1, alpha=1, layout=None):
    return _batched_bmm("baddbmm", mat1, mat2, inp, scalars=dict(alpha=alpha, beta=beta), layout=layout)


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


def _window_of(matmul, size, bias, held, takes, whole, loops=False):
    """The WINDOW_M, _N, _K and _Q (matrices) that XLA's window of `matmul` steps by, its last ones masked: a block where
    it is all of the dimension; for some columns of some heads WINDOW_H heads of PART_N columns, for some rows of some parts of
    them WINDOW_M parts of PART_M rows, WINDOW_R of each, with all of K, but for a template that `loops` over it, and not of
    a kernel that reduces or loops over rows (`whole`). None where none fits by `held` and `takes` takes it."""
    flat, lanes = matmul.flat, int(config.CONFIG_MACHINE.vector_lanes)
    if (window := matmul.window(window_bytes())) is None:
        return None
    parts, gemm = {}, (flat.m, flat.n, flat.k)
    (m, n, k, count), (*window, matrices) = window, matmul.flat_window(window)
    if matmul.shared == "a" and n < matmul.n and (count > 1 or matmul.n % n):
        parts = dict(WINDOW_N=n, WINDOW_H=count, PART_N=matmul.n)
    elif matmul.shared == "b":
        some, rows, part = (m, count, matmul.batch) if matmul.beside else (count, m, matmul.m)
        if rows < part and (some > 1 or part % rows):
            parts = dict(WINDOW_M=some, WINDOW_R=rows, PART_M=part)
            window[0] = next_power_of_2(some) * next_power_of_2(rows)
    steps = tuple(next_power_of_2(max(d, 8)) if w >= d else max(w, lanes) for w, d in zip(window, gemm))
    steps += (next_power_of_2(flat.batch) if 1 < flat.batch <= matrices else matrices,)
    if not fits(steps, gemm, size, bias, held) or not takes(steps) or parts and (whole or k < matmul.k and not loops):
        return None
    return {**dict(zip(("WINDOW_M", "WINDOW_N", "WINDOW_K", "WINDOW_Q"), steps)), **parts}


MM_TEMPLATES = mm_template.template, bmm_template.template, batched_bmm_template.template, rows_mm_template.template


def restate(kernel, blocks):
    """Give template kernel `kernel` the constants `blocks`, new ones or in place of its own."""
    for name, value in blocks.items():
        line = f"{name} : tl.constexpr = {value}\n"
        if name in kernel.meta:
            kernel.defines = kernel.defines.replace(f"{name} : tl.constexpr = {kernel.meta[name]}\n", line)
        else:
            kernel.defines += line
    kernel.meta = {**kernel.meta, **blocks}


def fit(kernel, render, node):
    """`render` of the template kernel of scheduler node `node`, now that it is fused and placed: an mm's at XLA's
    window (_window_of), stepped through in one program (windowed_mm_template) where it must be or where XLA runs it in a
    gather's loop (gather_window), one of some columns of several heads, or some rows of several parts, through both (parted_mm_template). One that reduces
    nothing and whose window has all of K and a part of the rows holds B's for every window of rows as the v6e's does
    (held_mm_template). A bmm's that folds its batch steps through the matrices (folded_bmm_template); any other batched
    bmm through the matrices of its window."""
    template, meta = render.args
    if template not in MM_TEMPLATES:
        return render
    *bias, a, b = kernel.input_nodes
    hint, in_parts = lambda size: int(V.graph.sizevars.optimization_hint(size)), template == rows_mm_template.template
    matrices, m, n, k = (hint(s) for s in gemm_of(a.get_size(), b.get_size()))
    rows = gather_window.rows_in_loop(node) if template == mm_template.template else 0
    gemm, size = (rows or m, n, k), a.get_dtype().itemsize
    tile = meta["BLOCK_M"], meta["BLOCK_N"], meta["BLOCK_K"]
    batched = template == batched_bmm_template.template or in_parts and matrices > 1
    held = memory_space_assignment.template_tiles(node, casts=batched or in_parts)
    batch = kernel.folds_batch = folds_batch(node.get_nodes())
    whole = _has_row_maxima(node.get_nodes()) or reduces(node.get_nodes()) and not batch
    if held is None and not whole and not batch:
        return render
    counted = (gemm[0], _held_columns(node.get_nodes(), n), k)
    folds_columns = whole and reduces_columns(node.get_nodes())
    takes = _tiles_it_takes(node.get_nodes(), template, m, n)
    fitting = [t for t in fitting_tiles(*counted, size, bool(bias), held) if takes(t)]
    if whole and not fitting:
        raise RuntimeError(f"{node.get_name()} reduces an output of {m} by {n}, and no tile of it whole fits beside {held}")
    if not batch and not fitting:
        return render
    matmul = matmul_of(node, m, n, k, matrices, rows) or Matmul(m, n, k, batch=matrices)
    steps = (batch or template != bmm_template.template) and not folds_columns and _window_of(
        matmul, size, bool(bias), held, takes, not in_parts and (whole or rows), in_parts)
    if not steps:
        best = gemm_tiles(*gemm, size, bool(bias), matmul, held, fitting.__contains__, 1 if batch else None)[0]
        steps = dict(WINDOW_M=best.block_m, WINDOW_N=best.block_n, WINDOW_K=best.block_k)
        if batch:
            steps["WINDOW_Q"] = 1
        elif batched:
            steps["WINDOW_Q"] = batches_a_tile(matmul, tuple(steps.values()), counted, size, bool(bias), held)
    if in_parts:
        sizes = [hint(size) for size in a.get_size()[-3:-1]]
        window = *(steps[f"WINDOW_{d}"] for d in "MNK"), steps["WINDOW_Q"] if batched else None
        steps = _in_parts(window, sizes, (steps["WINDOW_M"], steps["WINDOW_R"]) if "PART_M" in steps else None)
        logger.info("[mm tile] %s: %s, not %s, beside %s", node.get_name(), steps, tile, held)
        restate(kernel, steps)
        return functools.partial(kernel.render, template, kernel.meta)
    sides = "MNKQ" if batched or batch else "MNK"
    blocks = {f"BLOCK_{d}": next_power_of_2(steps[f"WINDOW_{d}"]) for d in sides}
    for d, side in ("H", "N"), ("R", "M"):
        if f"WINDOW_{d}" in steps:
            steps[f"BLOCK_{d}"] = next_power_of_2(steps[f"WINDOW_{d}"])
            blocks[f"BLOCK_{side}"] *= steps[f"BLOCK_{d}"]
    blocks["EVEN_K"] = blocks["BLOCK_K"] == steps["WINDOW_K"] and k % steps["WINDOW_K"] == 0
    parted = "PART_M" in steps or "PART_N" in steps
    stepped = parted or any(steps[f"WINDOW_{d}"] != blocks[f"BLOCK_{d}"] for d in sides)
    windowed = not batch and (rows or stepped or template != bmm_template.template and blocks.get("BLOCK_N", n) < n
                              and not folds_columns and (whole or not batched and n % blocks["BLOCK_N"] != 0))
    holds = template == mm_template.template and not (whole or rows or parted) and (
        steps["WINDOW_K"] >= k and steps["WINDOW_M"] < m)
    if not windowed and not holds and not batch and all(meta.get(name) == value for name, value in blocks.items()):
        return render
    if holds:
        template, kernel.grid_fn = held_mm_template.template, held_mm_grid
    elif windowed or batch:
        template = (folded_bmm_template if batch else parted_mm_template if parted else windowed_mm_template).template
        kernel.grid_fn = folded_bmm_grid if batch else windowed_bmm_grid if batched else windowed_mm_grid
        part_m, part_n = steps.get("PART_M", 1), steps.get("PART_N", n)
        sizes = dict(M=m // part_m, R=part_m, N=part_n, H=n // part_n, K=k, Q=matrices)
        block = {**blocks, "BLOCK_N": blocks["BLOCK_N"] // steps.get("BLOCK_H", 1),
                 "BLOCK_M": blocks["BLOCK_M"] // steps.get("BLOCK_R", 1), **steps}
        meta = {**meta, "PADDED": [d.lower() for d in sizes if steps.get(f"WINDOW_{d}", 1) != block.get(f"BLOCK_{d}", 1)],
                "CUT": [d.lower() for d, size in sizes.items() if size % steps.get(f"WINDOW_{d}", 1)]}
        if rows:
            meta = {**meta, "ROWS_IN_LOOP": True}
    if holds or windowed or batch:
        blocks.update(steps)
    logger.info("[mm tile] %s: %s, not %s, beside %s", node.get_name(), blocks, tile, held)
    kernel.meta = meta
    restate(kernel, blocks)
    return functools.partial(kernel.render, template, kernel.meta)


def _lower_addmm(bias, mat1, mat2, *, beta=1, alpha=1, layout=None):
    """The matmul in f32 and a loop that adds the bias and rounds, as XLA has them, so either may be fused elsewhere;
    the bias it broadcasts widened to f32 in a buffer of its own: XLA fuses nothing into a broadcast. None, for
    upstream's lowering, where the bias is f32 or no broadcast."""
    from torch._inductor.lowering import lowerings, to_dtype

    size = [mat1.get_size()[0], mat2.get_size()[1]]
    if ir.get_device_type(bias) != "npu" or bias.get_dtype().itemsize >= 4 or list(bias.get_size()) == size or (
            use_native_matmul(mat1, mat2)):
        return None
    _, _, _, wide_layout, mat1, mat2 = mm_args(mat1, mat2, out_dtype=torch.float32)
    kernel_inputs = MMKernelInputs([mat1, mat2], out_dtype=torch.float32)
    choices = V.choices.get_template_configs(kernel_inputs, [mm_template], "mm")
    if not choices:
        return None
    product, _ = autotune_select_algorithm("mm", choices, kernel_inputs.nodes(), wide_layout)
    wide = to_dtype(bias, torch.float32)
    wide.realize()
    aten, dtype = torch.ops.aten, mat1.get_dtype()
    scaled = lambda x, by: x if by == 1 else lowerings[aten.mul](x, by)
    out = to_dtype(lowerings[aten.add](scaled(product, alpha), scaled(wide, beta)), dtype)
    out.realize()
    return out


def _first_of(before, lowering):
    """`lowering`, asked only where `before`, the one registered first (a gather loop's, scheduling), gives None."""
    if before is None:
        return lowering

    def lower(*args, **kwargs):
        out = before(*args, **kwargs)
        return lowering(*args, **kwargs) if out is None else out
    return lower


def _lower_mm_dtype(mat1, mat2, out_dtype=None, *, layout=None):
    """mm with its sums in `out_dtype` by mm_template on npu, which Inductor's own lowering refuses; else None."""
    if ir.get_device_type(mat1) != "npu":
        return None
    _, _, _, layout, mat1, mat2 = mm_args(mat1, mat2, layout=layout, out_dtype=out_dtype)
    kernel_inputs = MMKernelInputs([mat1, mat2], out_dtype=out_dtype)
    choices = V.choices.get_template_configs(kernel_inputs, [mm_template], "mm")
    return autotune_select_algorithm("mm", choices, kernel_inputs.nodes(), layout)[0]


def install():
    """Register both for npu, under mm and bmm's templates and their addmm forms, whose kernels are NpuTemplateKernels,
    and the batched bmm's, whose lowerings Inductor asks before its own."""
    for template in (mm_template, bmm_template, batched_bmm_template, rows_mm_template):
        template.kernel_type = NpuTemplateKernel
    register_template_heuristic(batched_bmm_template.uid, "npu")(NPUBatchedBMMTemplateConfigHeuristic)
    register_template_heuristic(rows_mm_template.uid, "npu")(NPURowsMMTemplateConfigHeuristic)
    register_template_heuristic(batched_bmm_template.uid, "npu", op_name="baddbmm")(
        NPUBatchedBaddbmmTemplateConfigHeuristic)
    addmm = torch.ops.aten.addmm.default
    user_lowerings[addmm] = _first_of(user_lowerings.get(addmm), _lower_addmm)
    user_lowerings[torch.ops.aten.mm.dtype] = _lower_mm_dtype
    user_lowerings[torch.ops.aten.bmm.default] = user_lowerings[torch.ops.aten.bmm.dtype] = _lower_bmm
    user_lowerings[torch.ops.aten.baddbmm.default] = _lower_baddbmm
    user_lowerings[torch.ops.torchsim.rows_mm.default] = _lower_rows_mm
    register_template_heuristic(mm_template.uid, "npu")(NPUMMTemplateConfigHeuristic)
    register_template_heuristic(bmm_template.uid, "npu")(NPUMMTemplateConfigHeuristic)
    register_template_heuristic(mm_template.uid, "npu", op_name="addmm")(NPUAddmmTemplateConfigHeuristic)
    register_template_heuristic(bmm_template.uid, "npu", op_name="baddbmm")(NPUAddmmTemplateConfigHeuristic)
