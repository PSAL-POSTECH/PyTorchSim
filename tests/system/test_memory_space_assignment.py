"""Memory space assignment (pytorchsim/frontend/inductor/memory_space_assignment.py): the plan `assign` makes of a
schedule, which accesses see a tensor's slot as it is, and compiled graphs, values unchanged: an mm -> mm chain keeps its
result on chip, a turned one a fused prologue would gather is in DRAM, and so is one of several rows whose halves a
rotary embedding swaps. Breaks when the plan or its statement drifts."""
import functools
import json
import math
import os
import sys
from unittest import mock

sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))

import torch  # noqa: E402
from torch._inductor import config as inductor_config  # noqa: E402
from torch._inductor.virtualized import V  # noqa: E402
from torch.utils._pytree import tree_map  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb  # noqa: E402

from pytorchsim.frontend.inductor import backend_options, kernel, memory_space_assignment  # noqa: E402
from pytorchsim.frontend.inductor.memory_space_assignment import (  # noqa: E402
    Kernel, Machine, Prefetch, Value, Walk, _linear_over, _merged, assign, is_view, sees_slot)
from pytorchsim_triton_compiler.contract.scratchpad import scratchpad_layout  # noqa: E402

MIB = 1 << 20
MACHINE = Machine(capacity=128 * MIB, scoped=32 * MIB, dram=1e12, flops=1e15, transcendentals=1e12, clock=1e9)


def value(name, mib, **kwargs):
    return Value(name, mib * MIB, mib * MIB, rows=1024, **kwargs)


def test_a_result_stays_on_chip_and_a_returned_one_is_in_dram():
    ks = [Kernel("a", 0, {"x": MIB}, {"t": MIB, "u": MIB}), Kernel("b", 0, {"t": MIB, "u": MIB}, {"o": MIB})]
    vs = [value("x", 1, is_input=True), value("t", 1), value("u", 1, is_output=True), value("o", 1, is_output=True)]
    plan = assign(ks, vs, MACHINE)
    assert plan.reads == {1: {"t"}} and plan.writes == {0: {"t"}}, plan
    assert [a.space for a in plan.placed.allocations["u"]] == ["dram"], plan


def test_a_kernel_that_moves_dram_keeps_a_buffer_off_chip():
    ks = [Kernel("a", 0, {}, {"t": MIB}), Kernel("extern", 0, {"t": MIB}, {"o": MIB}, frozenset("to"))]
    plan = assign(ks, [value("t", 1), value("o", 1, is_output=True)], MACHINE)
    assert not plan.reads and not plan.writes, plan


def test_an_input_is_copied_in_only_where_the_time_before_its_use_covers_the_copy():
    ks = [Kernel("a", 20e-6, {"early": 8 * MIB}, {"t": MIB}),
          Kernel("b", 20e-6, {"t": MIB, "late": 8 * MIB}, {"o": MIB})]
    vs = [value("early", 8, is_input=True), value("late", 8, is_input=True), value("t", 1),
          value("o", 1, is_output=True)]
    plan = assign(ks, vs, MACHINE, 8 * MIB)
    assert [(a.kind, a.after, a.before) for a in plan.placed.allocations["late"][1:]] == [("copy", -1, 1)], plan
    assert plan.placed.why[("early", 0)] == "too short", plan
    assert plan.prefetches == [Prefetch("late", 0, 1, 0, 8 * MIB)] and plan.reads == {1: {"t", "late"}}, plan


def test_a_large_input_comes_in_pieces_and_one_a_kernel_writes_does_not():
    ks = [Kernel(str(t), 20e-6, {}, {f"t{t}": MIB}) for t in range(8)]
    ks += [Kernel("reader", 20e-6, {"w": 16 * MIB, "cache": 8 * MIB}, {"cache": MIB})]
    vs = [value("w", 16, is_input=True), value("cache", 8, is_input=True), *(value(f"t{t}", 1) for t in range(8))]
    plan = assign(ks, vs, MACHINE, 16 * MIB)
    assert plan.placed.why[("cache", 8)] == "copy not made" and plan.reads == {8: {"w"}}, plan
    assert [(c.name, c.used) for c in plan.prefetches] == [("w", 8)] * 4, plan
    assert sum(c.bytes for c in plan.prefetches) == 16 * MIB
    assert sorted(c.start for c in plan.prefetches) == [n * 4 * MIB for n in range(4)], plan


def test_the_largest_weight_is_resident_and_its_reader_finds_it_on_chip():
    ks = [Kernel("a", 0, {"x": MIB, "w": 8 * MIB}, {"o": MIB})]
    vs = [value("x", 1, is_input=True), value("w", 8, is_input=True, is_weight=True), value("o", 1, is_output=True)]
    plan = assign(ks, vs, MACHINE)
    assert plan.cross_program_prefetch == "w" and plan.reads == {0: {"w"}} and not plan.writes, plan


def test_a_view_of_a_slot_walks_the_last_dimension_from_lane_0():
    rows, row = scratchpad_layout((28, 1024), (1024, 1), 128), scratchpad_layout((1, 3584), (3584, 1), 128)
    assert is_view([(28, 1024), (1024, 1)], 0, rows) and is_view([(28672, 1)], 0, rows)
    assert is_view([(7, 1024), (512, 1)], 7168 + 512, rows)
    assert is_view([(28, 128), (128, 1)], 0, row) and is_view([(3584, 1)], 0, row)
    assert not is_view([(28, 128), (128, 1)], 64, row), "it starts in lane 64"
    assert not is_view([(28, 1024)], 0, rows), "a column is in one lane"
    assert not is_view([(7168, 1)], 0, scratchpad_layout((2, 3584), (3584, 1), 128)), "row 1 starts inside a tile"


def test_a_masked_load_off_lane_0_sees_the_slot_and_a_store_there_does_not():
    row, halves = scratchpad_layout((1, 3584), (3584, 1), 128), [(28, 128), (128, 1)]
    assert sees_slot(Walk(halves, 64, live=(0, 64)), row) and sees_slot(Walk(halves, -64, live=(64, 128)), row)
    assert not sees_slot(Walk(halves, 64, live=(0, 64)), row, whole=True), "an input is prefetched for views alone"
    assert not sees_slot(Walk(halves, -64, live=(0, 128)), row), "it starts before the tensor"
    assert not sees_slot(Walk(halves, 64), row), "a store is not converted"
    assert not sees_slot(Walk(halves, 32, live=(64, 128)), row), "neither side starts at lane 0"


def test_a_masked_load_off_lane_0_that_repeats_sees_only_rows_shorter_than_the_lanes():
    wide, narrow = scratchpad_layout((16, 128), (128, 1), 128), scratchpad_layout((16, 64), (64, 1), 128)
    heads = Walk([(16, 128), (8, 0), (64, 1)], 64, live=(0, 64), masked=True)
    assert not sees_slot(heads, wide), "the compiler moves no tile that repeats"
    assert sees_slot(heads._replace(masked=False), wide), "outside a mask the tile does not repeat"
    assert sees_slot(heads._replace(axes=[(16, 128), (1, 0), (64, 1)]), wide), "one head repeats nothing"
    assert sees_slot(Walk([(16, 64), (8, 0), (128, 1)], -64, live=(64, 128), masked=True), narrow), "its rows fill 64"


def test_a_result_walked_across_its_last_dimensions_is_laid_out_by_them_together():
    shapes = [scratchpad_layout(*shape, 128) for shape in _merged([1, 4, 7, 1, 1], [28, 7, 1, 28, 28])]
    assert [(at.rows, at.columns) for at in shapes] == [(4, 7), (1, 28)], shapes
    walk = Walk([(28, 1)])
    assert [sees_slot(walk, at) for at in shapes] == [False, True], shapes


def test_a_multirow_slot_needs_whole_lane_rounds_beyond_one_round():
    for columns, fits in [(64, True), (128, True), (192, False), (256, True), (8400, False)]:
        layout = scratchpad_layout((4, columns), (columns, 1), 128)
        for axes in ([(4, columns), (columns, 1), (16, 0)], [(16, 0), (4, columns), (columns, 1)]):
            assert is_view(axes, 0, layout) == fits, axes


def test_a_repeated_column_group_is_not_a_lane_view():
    slot = scratchpad_layout((128, 1024), (1024, 1), 128)
    assert is_view([(4, 256), (1, 0), (128, 1024), (256, 1)], 0, slot)
    assert not is_view([(4, 256), (2, 0), (128, 1024), (256, 1)], 0, slot)


def test_a_prologue_only_needs_to_be_linear_within_the_template_axis():
    assert _linear_over([(8, 1024), (4, 128), (128, 1)], 512)
    assert _linear_over([(8, 128), (4, 1024), (128, 1)], 128)
    assert not _linear_over([(8, 128), (4, 1024), (128, 1)], 512)


def _compile(fn, *inputs):
    """The compiled result of `fn` on the npu and the specs of its final schedule's kernels."""
    specs = []
    real = backend_options.backend_options

    def record(*args, **kwargs):
        options = real(*args, **kwargs)
        if V.graph.scheduler is not None:
            specs.append(json.loads(options["pytorchsim_spec"]))
        return options

    torch._dynamo.reset()
    with mock.patch.object(kernel, "backend_options", record), \
            mock.patch.object(backend_options, "backend_options", record), \
            inductor_config.patch(force_disable_caches=True):
        got = torch.compile(fn, dynamic=False)(*[t.to("npu:0") for t in inputs])
    return tree_map(torch.Tensor.cpu, got), specs


def test_a_compiled_chain_states_its_memories():
    g = torch.Generator().manual_seed(0)
    x, w1, w2 = (torch.randn(128, 128, generator=g, dtype=torch.bfloat16) for _ in range(3))
    got, specs = _compile(lambda x, w1, w2: torch.relu(x @ w1) @ w2, x, w1, w2)
    want = (torch.relu(x.float() @ w1.float()).bfloat16().float() @ w2.float()).bfloat16()
    torch.testing.assert_close(got, want, rtol=5e-2, atol=5e-2)
    kept = [{a["role"] for a in s["args"] if a["memory"] == "scratchpad"} for s in specs]
    assert "out" in kept[0] and kept[-1] == {"in"}, kept


def test_a_value_made_inside_a_kernel_is_no_input_of_the_plan():
    others, real = [], memory_space_assignment.assign

    def record(kernels, values, *args):
        others.append({v.name for v in values if v.is_input} - V.graph.graph_inputs.keys())
        return real(kernels, values, *args)

    g = torch.Generator().manual_seed(0)
    x, y, w = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in [(8, 128, 32), (128, 128), (256, 128)])
    with mock.patch.object(memory_space_assignment, "assign", record):
        _compile(lambda x, y, w: x.transpose(0, 1).reshape(128, -1) @ w + y, x, y, w)
    assert others == [set()], others


def test_a_transpose_flattened_into_an_mm_prologue_uses_dram():
    def fn(x, y, w):
        return torch.bmm(x, y).transpose(0, 1).reshape(128, -1) @ w.T

    g = torch.Generator().manual_seed(0)
    # The first product of these small integers is exactly representable in bf16.
    x, y, w = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in
               [(8, 128, 64), (8, 64, 256), (2304, 2048)])
    got, specs = _compile(fn, x, y, w)
    torch.testing.assert_close(got, fn(x.float(), y.float(), w.float()).bfloat16(), rtol=0, atol=0)
    uses = {(arg["role"], arg["memory"]) for s in specs for arg in s["args"] if arg["sizes"] == [8, 128, 256]}
    assert uses == {("out", "dram"), ("in", "dram")}, specs


def test_rows_a_tile_passes_use_dram():
    def fn(x, w1, w2):
        return torch.relu(x @ w1) @ w2

    g = torch.Generator().manual_seed(0)
    for rows, memory in [(100, "dram"), (64, "scratchpad")]:
        x, w1, w2 = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in
                     [(rows, 128), (128, 64), (64, 128)])
        got, specs = _compile(fn, x, w1, w2)
        torch.testing.assert_close(got, fn(x.float(), w1.float(), w2.float()).bfloat16(), rtol=0, atol=0)
        uses = {(a["role"], a["memory"]) for s in specs for a in s["args"] if a["sizes"] == [rows, 64]}
        assert uses == {("out", memory), ("in", memory)}, (rows, specs)


def test_halves_of_rows_swapped_as_a_rotary_embedding_does():
    def fn(x, w, cos, sin):
        q = (x @ w).view(1, -1, 8, 128).transpose(1, 2)
        return apply_rotary_pos_emb(q, q, cos, sin)[0] + 1

    g = torch.Generator().manual_seed(0)
    for rows, memory in [(1, "scratchpad"), (28, "dram"), (32, "dram")]:
        x, w = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in [(1, rows, 256), (256, 1024)])
        cos, sin = (torch.randint(-1, 2, (1, rows, 128), generator=g).bfloat16() for _ in range(2))
        got, specs = _compile(fn, x, w, cos, sin)
        torch.testing.assert_close(got, fn(x, w, cos, sin), rtol=0, atol=0)
        assert specs[0]["args"][-1]["memory"] == memory, (rows, specs)


def test_a_part_of_the_axis_masked_to_one_row_is_walked_by_whole_blocks():
    def fn(x, table):
        cos, sin = (table * 2).unsqueeze(1), (table + 1).unsqueeze(1)
        a, b = x.chunk(2, -1)
        return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)

    g = torch.Generator().manual_seed(0)
    x, table = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in [(32, 8, 128), (32, 64)])
    got, specs = _compile(fn, x, table)
    torch.testing.assert_close(got, fn(x, table), rtol=0, atol=0)
    assert [a["memory"] for a in specs[-1]["args"] if a["sizes"] == [32, 64]] == ["scratchpad"] * 2, specs[-1]


def test_a_table_of_cosines_then_sines_repeated_over_the_heads():
    def joined(a, b, cos, sin):
        return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)

    def stacked(a, b, cos, sin):
        return torch.stack([a * sin, b * sin], 1)

    def apart(a, b, cos, sin):
        return a * cos - b * sin, a * sin + b * cos

    def rotate(half, x, table):
        return half(*x.chunk(2, -1), *(table + 1)[:, None].chunk(2, -1))

    g = torch.Generator().manual_seed(0)
    x, table = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in [(16, 8, 128), (16, 128)])
    for half, memory in (joined, "dram"), (stacked, "dram"), (apart, "scratchpad"):
        got, specs = _compile(functools.partial(rotate, half), x, table)
        torch.testing.assert_close(got, rotate(half, x, table), rtol=0, atol=0)
        assert {a["memory"] for a in specs[-1]["args"] if a["sizes"] == [16, 128]} == {memory}, (half, specs[-1])


def test_rows_no_block_ends_with_are_in_dram():
    def fn(x, w):
        heads = (x @ w).view(16, 4, 128).float()
        return heads.pow(2).sum(-1, keepdim=True).sqrt() + heads

    g = torch.Generator().manual_seed(0)
    x, w = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in [(16, 128), (128, 512)])
    got, specs = _compile(fn, x, w)
    torch.testing.assert_close(got, fn(x.float(), w.float()), rtol=1e-6, atol=0)
    memory = {n: {a["memory"] for s in specs for a in s["args"] if math.prod(a["sizes"]) == n} for n in (64, 8192)}
    assert memory == {64: {"scratchpad"}, 8192: {"dram"}}, specs


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
