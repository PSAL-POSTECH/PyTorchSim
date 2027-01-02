"""Memory space assignment (pytorchsim/frontend/inductor/memory_space_assignment.py): the plan `assign` makes of a
schedule, which accesses see a tensor's slot as it is, and compiled graphs, values unchanged: an mm -> mm chain keeps its
result on chip, a turned one a fused prologue would gather is in DRAM, and so is one of several rows whose halves a
rotary embedding swaps. Breaks when the plan or its statement drifts."""
import json
import os
import sys
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))

import sympy  # noqa: E402
import torch  # noqa: E402
from torch._inductor import config as inductor_config
from torch._inductor.virtualized import V  # noqa: E402
from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: E402
from torch.fx.experimental.proxy_tensor import make_fx  # noqa: E402

from pytorchsim.frontend.inductor import backend_options, kernel, memory_space_assignment
from pytorchsim.frontend.inductor.matmul_window import matmul_of  # noqa: E402
from pytorchsim.frontend.inductor.memory_space_assignment import (
    Kernel, Machine, Value, Walk, _leaves_a_run, _mask_bounds, _merged, _slot_shapes, assign, is_view, sees_slot)
from pytorchsim.frontend.inductor.memory_space_assignment import Prefetch, _linear_over
from pytorchsim_triton_compiler.contract.scratchpad import scratchpad_layout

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
def test_a_view_stays_behind_a_scale_of_what_it_cannot_sink_into():
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]

    def scaled(x, total):
        return (x.view(64, 6) / total * 1.5).view(-1)

    for total, shape in ((lambda x: x.view(64, 6).sum(-1, True), (64, 6)), (lambda x: 3.0, (384,))):
        with FakeTensorMode():
            graph = make_fx(lambda x: scaled(x, total(x)))(torch.empty(384)).graph
        layouts._sink_views(graph)
        scale, = (n for n in graph.nodes if n.target is torch.ops.aten.mul.Tensor)
        assert tuple(scale.meta["val"].shape) == shape, graph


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


def test_a_result_walked_across_its_last_dimensions_is_laid_out_by_them_together():
    shapes = [scratchpad_layout(*shape, 128) for shape in _merged([1, 4, 7, 1, 1], [28, 7, 1, 28, 28])]
    assert [(at.rows, at.columns) for at in shapes] == [(4, 7), (1, 28)], shapes
    walk = Walk([(28, 1)])
    assert [sees_slot(walk, at) for at in shapes] == [False, True], shapes


def test_a_lane_holds_the_longest_dimension_beside_it_in_a_run():
    layouts = lambda sizes, strides: [
        (at.rows, at.columns) for at in (scratchpad_layout(*shape, 128) for shape in _slot_shapes(sizes, strides))]
    assert layouts([1, 28, 1024, 128], [3670016, 128, 3584, 1])[0] == (1024, 3584), "tokens, then heads"
    assert layouts([1, 28, 1024, 128], [3670016, 131072, 128, 1])[0] == (28672, 128), "heads, then tokens"
    assert layouts([1024, 2048], [2048, 1]) == [(1024, 2048)], "the whole tensor as one run has nothing beside it"
    assert layouts([1024, 16, 80], [1280, 80, 1]) == [], "no head but the first would start in lane 0"


def test_an_axis_that_leaves_a_run_inside_its_tile_sees_no_slot():
    leaves = lambda heads, features: _leaves_a_run(
        [128, heads * features], [(128, features), (heads, 128 * features), (features, 1)])
    assert not leaves(8, 256), "each head starts a tile of its own or lies in one from lane 0"
    assert not leaves(28, 128), "a lane tile a head"
    assert not _leaves_a_run([128, 2048], [(128, 2048), (8, 256), (256, 1)]), "one run"
    assert leaves(8, 96), "a head ends inside a tile of 1024, which 96 does not divide"
    assert not _leaves_a_run([32, 768], [(32, 768), (8, 96), (96, 1)]), "one run of 768"
    keys = [40960, 128], [(8, 131072), (5, 0), (1024, 128), (128, 1)]
    assert _leaves_a_run(*keys) and not _leaves_a_run(*keys, template=False), "a reduction has the 5 as a loop of its own"


def test_a_part_of_a_padded_concatenation_of_another_is_read_in_its_slot():
    """A load of [4096, 448] in a kernel of 4128 by 512 ends with the masks of both, and sees rows that lie as lanes."""
    row, column = sympy.symbols("p0 p1")

    def block(make):
        graph = torch.fx.Graph()
        graph.output(make(graph, graph.placeholder("ops")))
        return SimpleNamespace(graph=graph)

def test_a_repeated_column_group_is_not_a_lane_view():
    slot = scratchpad_layout((128, 1024), (1024, 1), 128)
    assert is_view([(4, 256), (1, 0), (128, 1024), (256, 1)], 0, slot)
    assert not is_view([(4, 256), (2, 0), (128, 1024), (256, 1)], 0, slot)

    body = SimpleNamespace(
        root_block=masked("masked_subblock1", "index0", 4096), subblocks={
            "masked_subblock1": masked("masked_subblock2", "index1", 448),
            "masked_subblock2": block(lambda graph, ops: graph.call_method(
                "load", (ops, "buf", graph.call_module("get_index", ("index2",)))))},
        indexing_exprs={"index0": row, "index1": column, "index2": 448 * row + column})
    bounds = _mask_bounds(body, "buf", "index2")

def test_a_prologue_only_needs_to_be_linear_within_the_template_axis():
    assert _linear_over([(8, 1024), (4, 128), (128, 1)], 512)
    assert _linear_over([(8, 128), (4, 1024), (128, 1)], 128)
    assert not _linear_over([(8, 128), (4, 1024), (128, 1)], 512)

def test_an_operand_without_all_rows_leaves_the_dots_output_its_lanes():
    """The output of a dot has its 4608 rows over the lanes, also where an operand before it holds 512 of them."""
    slots = {"rows": ([512, 3072], [3072, 1], False), "out": ([3072, 4608], [1, 3072], True),
             "weights": ([3072, 4608], [4608, 1], False)}
    sides = {"mk": ([("rows", True, True, True, False, False)], []), "mn": ([], []),
             "kn": ([("weights", False, True, True, True, False)], [])}
    graph = SimpleNamespace(
        get_dtype=lambda name: torch.bfloat16, get_numel=lambda name: 3072 * 4608,
        sizevars=SimpleNamespace(optimization_hint=lambda n: n), scheduler=SimpleNamespace(mutation_real_name={}))
    made = SimpleNamespace(
        read_writes=SimpleNamespace(writes=[]), is_template=lambda: False, is_reduction=lambda: False)
    walks = [("rows", Walk([(512, 3072), (3072, 1)])), ("out", Walk([(4608, 3072), (3072, 1)]))]
    with V.set_graph_handler(graph), mock.patch.multiple(
            memory_space_assignment, template_sides=lambda *_: (sides, [("out", True)]),
            _kernel_walks=lambda *_: iter(walks), shape_in=lambda name, on_chip: slots[name]):
        assert matmul_of(None, 4608, 3072, 3072, nodes=[made]).lanes == "kkm"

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
    return got.cpu(), specs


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


def test_a_product_of_one_matrix_computes_its_operand():
    """In one kernel, as the last step of a decode's softmax and its product with the values."""
    def fn(x, w):
        return torch.ops.torchsim.rows_mm(x.exp(), w)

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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
