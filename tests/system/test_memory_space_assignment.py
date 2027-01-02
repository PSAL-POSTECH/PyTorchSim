"""Memory space assignment (pytorchsim/frontend/inductor/memory_space_assignment.py): the plan `assign` makes of a
schedule, which accesses see a tensor's slot as it is, and a compiled mm -> mm chain whose first kernel leaves its output
on chip for the second, the values unchanged. Breaks when the plan or its statement drifts."""
import functools
import json
import math
import operator
import os
import sys
from collections import Counter
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))

import sympy  # noqa: E402
import torch  # noqa: E402
from torch._inductor import config as inductor_config, ir  # noqa: E402
from torch._inductor.compile_fx import compile_fx_inner  # noqa: E402
from torch._inductor.dependencies import MemoryDep  # noqa: E402
from torch._inductor.scheduler import Scheduler  # noqa: E402
from torch._inductor.virtualized import V  # noqa: E402
from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: E402
from torch.utils._pytree import tree_map  # noqa: E402
from torch.fx.experimental.proxy_tensor import make_fx  # noqa: E402

from pytorchsim.backend import compiler_bridge  # noqa: E402
from pytorchsim.frontend.decomposition import softmax as softmax_lowering  # noqa: E402
from pytorchsim.frontend.inductor import (  # noqa: E402
    backend_options, fusion_order, gather_window, kernel, kernel_order, memory_space_assignment, reduction_window)
from pytorchsim.frontend.inductor.kernel_order import (  # noqa: E402
    CONVERSIONS, Step, _depth_first_order, _numbered, _peak, _with_results, keeps_rows, least_bytes, sink_fills,
    tiled_bytes, with_copies, with_loops, with_numbers, with_parts, with_scalars, with_shapes, with_views, xla_order)
from pytorchsim.frontend.inductor.matmul_window import matmul_of  # noqa: E402
from pytorchsim.frontend.inductor.memory_space_assignment import (  # noqa: E402
    SPAD, Assignment, Copy, Kernel, Machine, Options, Value, Walk, _keep_to_the_end, _leaves_a_run, _mask_bounds,
    _merged, _slot_shapes, _steps, _strip_mine, assign, assigned_slot, is_view, loops_over_lanes, sees_slot,
    window_trips)
from pytorchsim.frontend.inductor.operand_order import OperandOrder  # noqa: E402
from pytorchsim.frontend.inductor.scheduling import block_plans, whole_plans  # noqa: E402
from pytorchsim.frontend.inductor.triton_kernels.online_softmax import _scores_units  # noqa: E402
from pytorchsim_triton_compiler.contract.scratchpad import scratchpad_layout  # noqa: E402

MIB = 1 << 20
MACHINE = Machine(capacity=128 * MIB, scoped=32 * MIB, dram=1e12, flops=1e15, transcendentals=1e12, clock=1e9)


def value(name, mib, **kwargs):
    return Value(name, mib * MIB, mib * MIB, **kwargs)


def test_a_result_stays_on_chip_and_a_returned_one_is_copied_out():
    ks = [Kernel("a", 0, {"x": MIB}, {"t": MIB, "u": MIB}), Kernel("b", 0, {"t": MIB, "u": MIB}, {"o": MIB})]
    vs = [value("x", 1, is_input=True), value("t", 1), value("u", 1, is_output=True), value("o", 1, is_output=True)]
    plan = assign(ks, vs, MACHINE)
    assert plan.reads == {1: {"t", "u"}} and plan.writes == {0: {"t", "u"}}, plan
    assert plan.copies == [Copy("u", 1, 2, 0, MIB, True)], plan


def test_a_result_is_on_chip_for_its_readers_before_one_that_takes_it_in_dram():
    ks = [Kernel("a", 0, {}, {"t": MIB}), Kernel("b", 0, {"t": MIB}, {"u": MIB}),
          Kernel("extern", 0, {"t": MIB, "u": MIB}, {"o": MIB}, frozenset("tuo")), Kernel("c", 0, {"t": MIB}, {"o": MIB})]
    plan = assign(ks, [value("t", 1), value("u", 1), value("o", 1, is_output=True)], MACHINE)
    assert plan.reads == {1: {"t"}} and plan.writes == {0: {"t"}}, plan
    assert plan.copies == [Copy("t", 1, 2, 0, MIB, True)], plan


def test_a_result_is_copied_back_in_for_a_reader_far_behind_its_eviction():
    ks = [Kernel("a", 0, {}, {"t": 8 * MIB}), Kernel("b", 0, {"t": 8 * MIB}, {"o": MIB})]
    ks += [Kernel(str(n), 300e-6, {}, {"o": MIB}) for n in range(4)] + [Kernel("c", 0, {"t": 8 * MIB}, {"o": MIB})]
    plan = assign(ks, [value("t", 8), value("o", 1, is_output=True)], MACHINE, 8 * MIB)
    assert [a.kind for a in plan.placed.allocations["t"]][:2] == ["home", "evicted"] and "t" in plan.reads[6], plan


def test_a_slice_read_late_and_turned_is_read_from_dram():
    """Half of a result read at once, and the other where the value could be written before: on chip where it is read in
    the value's order, from DRAM in another."""
    def read(turned):
        ks = [Kernel("a", 0, {}, {"t": 8 * MIB}), Kernel("b", 0, {"t": 4 * MIB}, {"o": MIB}, slices={"t": [(0, 9, True)]}),
              Kernel("wait", 40e-6, {}, {"o": MIB}), Kernel("b", 0, {"t": 4 * MIB}, {"o": MIB}, slices={"t": [(0, 9, True)]}),
              Kernel("c", 0, {"t": 4 * MIB}, {"o": MIB}, slices={"t": [(9, 9, turned)]})]
        plan = assign(ks, [value("t", 8), value("o", 1, is_output=True)], MACHINE, 8 * MIB)
        return [t for t, names in sorted(plan.reads.items()) if "t" in names]
    assert (read(True), read(False)) == ([1, 3], [1, 3, 4])


def test_a_result_as_large_as_the_scratchpad_the_kernels_leave_is_on_chip_and_a_larger_one_in_dram():
    def on_chip(mib, scoped=0):
        ks = [Kernel("a", 0, {}, {"t": mib * MIB}, scoped=scoped), Kernel("b", 0, {"t": mib * MIB}, {"o": MIB})]
        return "t" in assign(ks, [value("t", mib), value("o", 1, is_output=True)], MACHINE).reads.get(1, ())
    assert (on_chip(96), on_chip(97), on_chip(64, 64 * MIB), on_chip(65, 64 * MIB)) == (True, False, True, False)


def test_a_result_stays_over_a_kernel_as_long_as_the_budget_takes_eight_times_to_copy():
    """The budget is the whole scratchpad where a hand-written kernel states its own share, 1.07 ms here, else 0.81."""
    def stays(seconds, scoped):
        ks = [Kernel("a", 0, {}, {"t": MIB}, scoped=scoped), Kernel("w", seconds, {}, {"o": MIB}),
              Kernel("b", 0, {"t": MIB}, {"o": MIB})]
        plan = assign(ks, [value("t", 1), value("o", 1, is_output=True)], MACHINE)
        return [a.kind for a in plan.placed.allocations["t"] if a.space == "spad"] == ["home"]
    assert (stays(8e-4, 0), stays(9e-4, 0), stays(9e-4, 32 * MIB), stays(11e-4, 32 * MIB)) == (True, False, True, False)


def test_the_scratchpad_is_packed_again_for_a_result_no_free_region_holds():
    """x and y placed end to end leave t two regions too small beside z, once x is read; y moves down for it."""
    ks = [Kernel("a", 0, {}, {"x": 56 * MIB}), Kernel("b", 0, {"x": 56 * MIB}, {"y": 32 * MIB}),
          Kernel("c", 0, {}, {"z": 48 * MIB, "t": 16 * MIB}),
          Kernel("d", 0, {"y": 32 * MIB, "z": 48 * MIB, "t": 16 * MIB}, {"o": MIB})]
    plan = assign(ks, [value("t", 16), value("x", 56), value("y", 32), value("z", 48), value("o", 1, is_output=True)], MACHINE)
    assert plan.reads[3] == {"y", "z", "t"} and plan.placed.repacks == 1, plan


def test_a_graph_with_a_loop_is_not_packed_again():
    """The packing of the test before, where the last kernel is a loop: t has no place beside z and is in DRAM."""
    ks = [Kernel("a", 0, {}, {"x": 56 * MIB}), Kernel("b", 0, {"x": 56 * MIB}, {"y": 32 * MIB}),
          Kernel("c", 0, {}, {"z": 48 * MIB, "t": 16 * MIB}),
          Kernel("d", 0, {"y": 32 * MIB, "z": 48 * MIB, "t": 16 * MIB}, {"o": MIB}, loop=1)]
    plan = assign(ks, [value("t", 16), value("x", 56), value("y", 32), value("z", 48), value("o", 1, is_output=True)], MACHINE)
    assert plan.placed.repacks == 0 and "t" not in plan.reads[3], plan


def test_what_a_loop_holds_for_a_trip_is_placed_before_the_results():
    def on_chip(mib, loop):
        ks = [Kernel("a", 0, {}, {"t": mib * MIB}), Kernel("b", 0, {"t": mib * MIB}, {"o": MIB}, loop=loop * MIB)]
        return "t" in assign(ks, [value("t", mib), value("o", 1, is_output=True)], MACHINE).reads.get(1, ())
    assert (on_chip(96, 0), on_chip(88, 8), on_chip(89, 8)) == (True, True, False)


def test_the_rows_a_loop_gathers_are_placed_by_size_among_the_copies_made_for_it():
    """A copy as large as the rows comes before them, a smaller one behind them, and every other value after both."""
    def places(mib):
        ks = [Kernel("a", 0, {}, {"t": 16 * MIB}), Kernel("b", 0, {}, {"c": mib * MIB}),
              Kernel("l", 0, {"c": mib * MIB, "t": 16 * MIB}, {"o": MIB}, loop=4 * MIB, gathered=4 * MIB,
                     held=frozenset("c"))]
        values = [value("t", 16), value("c", mib), value("o", 1, is_output=True)]
        stays = assign(ks, values, MACHINE).placed.allocations
        return [stays[name][0].offset // MIB - MACHINE.scoped // MIB for name in "ct"]
    assert (places(4), places(2)) == ([4, 12], [8, 10])


def test_a_copy_to_dram_that_ends_in_a_loop_is_done_ahead_of_it():
    """The result leaves its place before the loop its copy's time ends in, and behind a kernel that is none."""
    def leaves(loop):
        ks = [Kernel("a", 0, {}, {"t": 8 * MIB}), Kernel("b", 0, {"t": 8 * MIB}, {"o": MIB})]
        ks += [Kernel("w", 300e-6, {}, {"o": MIB}, loop=loop)]
        ks += [Kernel(str(n), 300e-6, {}, {"o": MIB}) for n in range(3)] + [Kernel("c", 0, {"t": 8 * MIB}, {"o": MIB})]
        stays = assign(ks, [value("t", 8), value("o", 1, is_output=True)], MACHINE, 8 * MIB).placed.allocations["t"]
        assert [a.kind for a in stays][:2] == ["home", "evicted"], stays
        return stays[0].end
    assert (leaves(0), leaves(MIB)) == (3, 1)


def test_steps_run_in_the_list_order_or_the_depth_first_one_of_a_lower_peak():
    """Of the ready steps the one that frees the most runs, the last ready of two alike; where that keeps the results of
    every branch, a branch after another, the last of two alike first."""
    a, b, c = (Step((), {name: size}, frozenset()) for name, size in (("x", 4), ("y", 2), ("z", 2)))
    end = Step((0, 1, 2), {"o": 1}, frozenset("xyz"))
    assert xla_order([a, b, c, end], ["o"]) == [2, 1, 0, 3]
    ends = [Step((n,), {f"r{n}": 1}, frozenset({name})) for n, name in enumerate("xyz")]
    assert xla_order([a, b, c, *ends], ["r0", "r1", "r2"]) == [0, 3, 2, 5, 1, 4]


def test_steps_that_get_ready_together_run_the_last_reader_first():
    """XLA computes what several kernels read in each, the last first, and the last of a value's readers takes the place
    of the one computed away; a step that is no kernel of the graph has the place of its reader."""
    aten, shared = torch.ops.aten, lambda x, y: (x + y, (s := x.exp().neg()) * y, s - y, s / y)
    graph = make_fx(shared)(torch.empty(64), torch.empty(64)).graph
    x = next(iter(graph.nodes))
    held = [n for n in graph.nodes if n.target in (aten.add.Tensor, aten.mul.Tensor, aten.sub.Tensor, aten.div.Tensor)]
    assert [held.index(n) for n in fusion_order.readers(graph, dict(zip(held, range(4))), {})[x]] == [0, 1, 3, 2]
    steps = [Step((), {"x": 4}, frozenset()), *(Step((0,), {name: 1}, frozenset("x")) for name in "abc")]
    assert xla_order(steps, [*"abc"]) == [0, 3, 2, 1]
    assert xla_order(steps, [*"abc"], readers={"x": [1, 3, 2]}) == [0, 2, 3, 1]
    steps = [steps[0], steps[1], steps[2], Step((4,), {"c": 1}, frozenset("v")), Step((0,), {"v": 1}, frozenset("x"))]
    assert xla_order(steps, [*"abc"], readers={"x": [1, 3, 2]}) == [0, 2, 4, 1, 3]


def test_a_kernel_computed_again_goes_last_and_siblings_leave_the_list():
    """A kernel goes into a reader that does not load it after all else, and that reader then reads what it reads. Of a
    kernel's results the last takes the others, and the last of the list their places; two kernels have a place each."""
    graph = make_fx(lambda x, y: (s := x.exp(), s + y, s * y))(torch.empty(64), torch.empty(64)).graph
    x, y, s, total, product = [*graph.nodes][:5]
    loads = {s: {x}, total: {s, y}, product: {x, y}}
    assert fusion_order.readers(graph, {s: 0, total: 1, product: 2}, loads)[x] == [s, product]
    assert fusion_order.readers(graph, {s: 0, total: 1, product: 2}, {})[x] == [s]
    graph = make_fx(lambda x: (x.exp(), x.neg(), x.abs(), x.sin()))(torch.empty(64)).graph
    x, a, b, c, d = [*graph.nodes][:5]
    assert fusion_order.readers(graph, {a: 0, b: 1, c: 2, d: 0}, {})[x] == [d, b, c]
    assert fusion_order.readers(graph, {a: 0, b: 1, c: 2, d: 3}, {})[x] == [a, b, c, d]


def test_each_of_several_results_has_a_place_in_the_order():
    """XLA's get-tuple-element: an index past the steps, between the kernel that makes the two and what reads each."""
    steps = [Step((), {"p": 1, "q": 1}, frozenset()), Step((0,), {"a": 1}, frozenset("p")),
             Step((0,), {"b": 1}, frozenset("q"))]
    order = xla_order(steps, ["a", "b"])
    assert sorted(order) == [0, 1, 2, 3, 4] and order[0] == 0 and order[1] > 2, order
    assert all(any(i > 2 for i in order[:order.index(reader)]) for reader in (1, 2)), order


def test_steps_run_in_the_graph_s_post_order_where_its_peak_is_the_lowest():
    """The list order takes q for its few bytes and the depth-first one for its user to spare, before p that is large
    on its way; the graph has p's branch first."""
    steps = [Step((), {"b": 60}, frozenset()), Step((0,), {"p": 10}, frozenset({"b"})),
             Step((), {"q": 20}, frozenset()), Step((2,), {"s": 1}, frozenset({"q"})),
             Step((1, 2), {"o": 1}, frozenset({"p", "q"}))]
    assert xla_order(steps, ["o", "s"]) == [0, 1, 2, 4, 3]


def test_a_loop_takes_copies_and_what_a_step_between_two_reads_waits_for_the_first():
    """What makes w, first read by the step between the loops of g and o, waits for g from its first step a on; g's loop
    copies b, o's holds d, a copy made by a step of its own."""
    steps = [Step((), {"a": 4}, frozenset()), Step((0,), {"w": 4}, frozenset({"a"})), Step((), {"b": 2}, frozenset()),
             Step((2,), {"g": 1}, frozenset({"b"})), Step((1, 3), {"d": 1}, frozenset("wg")),
             Step((4,), {"o": 1}, frozenset("d"))]
    out = with_loops(steps, {3: ([(2, "b", 2)], []), 5: ([], [4])})
    assert [step.before for step in out] == [(3,), (0,), (), (2, 6), (8,), (7,), (2,), (4,), (1, 3)]
    assert out[3].used == {"b", ("loop", 3, "b")} and out[5].used == {("loop", 5, "d")}
    assert out[4].used == {("held", 4)} and out[8].used == {"w", "g"} and out[8].made == {("held", 4): 1}


def test_what_reads_a_step_that_waits_for_a_loop_waits_for_nothing_else():
    """x waits for the loop g, and y, which reads x, not for f too, which its own reader h also reads; nor does e, the
    place y writes to."""
    steps = [Step((), {"b": 2}, frozenset()), Step((0,), {"g": 1}, frozenset("b")), Step((), {"x": 4}, frozenset()),
             Step((1, 2), {"f": 1}, frozenset("gx")), Step((), {"e": 0}, frozenset()),
             Step((2, 4), {"y": 4}, frozenset("xe")), Step((3, 5), {"h": 1}, frozenset("fy")),
             Step((6,), {"o": 1}, frozenset("h"))]
    out = with_loops(steps, {1: ([], []), 7: ([], [])})
    assert [step.before for step in out] == [(), (0,), (1,), (1, 2), (), (2, 4), (3, 5), (6,)]


def test_the_first_elements_of_a_tensor_are_a_step_beside_it():
    steps = [Step((), {"s": 4}, frozenset()), Step((), {"z": 1}, frozenset()), Step((0, 1), {"d": 4}, frozenset("sz"))]
    out = with_parts(steps, {2: [(0, "s")]})
    assert [step.before for step in out] == [(), (), (0, 3, 1), (0,)] and out[3].used == {"s"} and not out[3].made


def test_the_halves_of_the_rows_of_a_vector_are_not_its_first_elements():
    """A vector of 128 read at each element and the one before it is sliced; one of 1,024 read by halves of 128 is not."""
    first_elements = sys.modules["pytorchsim.frontend.inductor.scheduling"]._first_elements
    i, j = sympy.symbols("i j", integer=True)
    reads = [MemoryDep("v", i, (i,), (128,)), MemoryDep("v", i - 1, (i,), (128,)),
             MemoryDep("h", 128 * i + j, (i, j), (8, 64)), MemoryDep("h", 128 * i + j + 64, (i, j), (8, 64))]
    size = {"v": 128, "h": 1024}
    graph = mock.Mock(get_numel=size.get, get_dtype=lambda name: torch.int32, get_buffer=lambda name: mock.Mock(
        get_size=lambda: [size[name]]), sizevars=SimpleNamespace(optimization_hint=lambda n: n))
    with V.set_graph_handler(graph):
        assert first_elements(SimpleNamespace(read_writes=SimpleNamespace(reads=reads))) == ["v"]


def test_a_reader_of_an_input_written_in_place_reads_its_copy():
    steps = [Step((), {}, frozenset()), Step((0,), {"c": 4}, frozenset()), Step((0,), {"r": 1}, frozenset()),
             Step((1,), {"w": 4}, frozenset("c"))]
    out = with_copies(steps, {0: (1, "c")})
    assert [step.before for step in out] == [(), (0,), (1,), (1,)] and out[2].used == {"c"}


def test_what_adds_to_a_64_bit_number_reads_its_carry_too():
    """The carry has the two readers of the high half h to spare for, and is a step of its own between them."""
    steps = [Step((), {}, frozenset()), Step((0,), {"l": 4}, frozenset(), True), Step((0,), {"h": 4}, frozenset(), True),
             Step((1, 2), {"i": 9}, frozenset("lh")), Step((2, 1), {"j": 9}, frozenset("lh"))]
    out = with_numbers(steps, {(1, 2): {3: {"sum", "itself"}, 4: {"sum", "itself"}}})
    assert [step.before for step in out] == [(), (0,), (0,), (1, 2, 5), (2, 5, 1), (2,)]
    assert out[5].made == {("carry", "h"): 4} and out[5].scalar and out[3].used == {"l", "h", ("carry", "h")}


def test_what_converts_a_64_bit_number_reads_the_last_step_of_its_conversion():
    """The step i only converts the number, and reads neither half; j compares it as a vector of one element too."""
    steps = [Step((), {}, frozenset()), Step((0,), {"l": 4}, frozenset(), True), Step((0,), {"h": 4}, frozenset(), True),
             Step((1, 2), {"i": 9}, frozenset("lh")), Step((1, 2), {"j": 9}, frozenset("lh"))]
    for use, expansion in CONVERSIONS.items():
        out = with_numbers(steps, {(1, 2): {3: {use}, 4: {use, "itself", "reshaped"}}})
        last = len(steps) + len(expansion) - 1
        made, named = ((len(steps), last), {("low sum", "h"), (use, "h")}) if use == "moved" else ((last,), {(use, "h")})
        assert out[3].before == made and out[3].used == named and len(out) == last + 3
        assert out[4].before == (*made, last + 2, last + 1) and out[4].used == {"l", "h"} | named
        assert [out[last + i].before for i in (1, 2)] == [(2,), (1,)]
        assert all(step.scalar and max(step.before) < i for i, step in enumerate(out[:last + 1]) if i >= len(steps))
    both = with_numbers(steps, {(1, 2): {3: {"float"}, 4: {"moved"}}})
    assert len(both) == len(steps) + len(CONVERSIONS["float"].keys() | CONVERSIONS["moved"].keys())


def test_each_result_of_a_step_that_makes_several_is_a_step():
    steps = [Step((), {"p": 1, "q": 1}, frozenset()), Step((0,), {"x": 1}, frozenset("pq")),
             Step((), {"y": 9}, frozenset()), Step((1, 2), {"o": 1}, frozenset("xy"))]
    out, makers = _with_results(steps, {"p": 0, "q": 0, "x": 1, "y": 2, "o": 3}, ["o"])
    assert [step.before for step in out] == [(), (4, 5), (), (1, 2), (0,), (0,)] and makers["q"] == 5
    assert sorted(xla_order(steps, ["o"])) == [0, 1, 2, 3, 4, 5]


def test_what_reads_one_of_several_results_runs_in_their_order():
    """Four pieces of a split, each copied to a smaller buffer and then written into one tensor: a copy has its place by
    what it frees when its piece is taken out, which all the steps that take one out still use."""
    steps = [Step((), {n: 256 for n in "abcd"}, frozenset())]
    steps += [Step((0,), {n + "2": 48}, frozenset(n)) for n in "abcd"]
    steps += [Step((1,), {"t1": 1}, frozenset(["a2"]))]
    steps += [Step((i, i + 3), {f"t{i}": 1}, frozenset([f"t{i - 1}", "abcd"[i - 1] + "2"])) for i in (2, 3, 4)]
    steps = [steps[0], *steps[1:6], *(s._replace(before=(s.before[0], 3 + i)) for i, s in enumerate(steps[6:], 2))]
    kernels = [i for i in xla_order(steps, ["t4"]) if i < len(steps)]
    assert kernels == [0, 1, 5, 2, 6, 3, 7, 4, 8]


def test_the_result_first_read_last_has_the_first_number():
    steps = [Step((), {"p": 1, "q": 1}, frozenset()), Step((0,), {"x": 1}, frozenset("p")),
             Step((1, 0), {"o": 1}, frozenset("xq"))]
    assert [*_numbered(steps, {"p": 0, "q": 0, "x": 1, "o": 2}, ["o"])[0].made] == ["q", "p"]
    steps, makers = [*steps[:2], Step((0,), {"y": 1}, frozenset("q"))], {"p": 0, "q": 0, "x": 1, "y": 2}
    assert [*_numbered(steps, makers, ["x", "y"])[0].made] == ["q", "p"]
    assert [*_numbered(steps, makers, ["y", "x"])[0].made] == ["p", "q"]


def test_results_computed_from_the_results_of_a_kernel_are_numbered_ahead():
    """a, b and c each read another slice of s, d reads s alone; they are first read in the order a, b, c, d."""
    steps = [Step((), {"s": 9}, frozenset()), Step((0,), {"p": 3, "q": 3, "r": 3}, frozenset("s")),
             Step((0, 1), {"a": 1, "b": 1, "c": 1, "d": 1}, frozenset("spqr"), reads={
                 "a": frozenset("sp"), "b": frozenset("sq"), "c": frozenset("sr"), "d": frozenset("s")}),
             Step((2,), {"w": 1}, frozenset("a")), Step((2, 3), {"x": 1}, frozenset("bw")),
             Step((2, 4), {"y": 1}, frozenset("cx")), Step((2, 5), {"z": 1}, frozenset("dy"))]
    makers = {name: i for i, step in enumerate(steps) for name in step.made}
    assert [*_numbered(steps, makers, ["z"])[2].made] == ["c", "a", "b", "d"]


def test_copies_of_a_view_read_it_through_one_step():
    steps = [Step((), {"a": 4}, frozenset()), *(Step((0,), {n: 4}, frozenset("a")) for n in "xyz")]
    out = with_views(steps, {(1, "a"): (0, (2, 2)), (2, "a"): (0, (2, 2))})
    assert [step.before for step in out] == [(), (4,), (4,), (0,), (0,)] and out[4].used == {"a"} and not out[4].made


def test_what_is_read_in_several_shapes_has_a_step_or_a_result_for_each():
    steps = [Step((), {"a": 4}, frozenset()), *(Step((0,), {n: 4}, frozenset("a")) for n in "xy")]
    reads = {(1, "a"): (0, [(2, 2)]), (2, "a"): (0, [None, (2, 2)])}
    out = with_shapes(steps, reads, set())
    assert [step.before for step in out] == [(), (3,), (0, 3), (0,)] and out[1].used == {"a"} and not out[3].made, out
    out = with_shapes(steps, reads, {"a"})
    assert [step.before for step in out] == [(), (0,), (0,)] and out[0].made == {"a": 4, ("a", (2, 2)): 4}, out
    assert [step.used for step in out[1:]] == [{("a", (2, 2))}, {"a", ("a", (2, 2))}], out


def test_a_copy_that_joins_whole_lanes_is_read_through_a_step():
    steps = [Step((), {"a": 4}, frozenset()), Step((0,), {"b": 4}, frozenset("a")),
             Step((1,), {"c": 4}, frozenset("b"))]
    out = with_views(steps, {(1, "a"): (0, (8, 128))}, [1])
    assert [step.before for step in out] == [(), (3,), (4,), (0,), (1,)], out


def test_a_step_that_makes_nothing_stands_right_before_its_first_reader():
    """XLA's bitcast of a, ready before the large b is made, runs behind it in a program with SparseCores."""
    steps = [Step((), {"a": 4}, frozenset()), Step((0,), {}, frozenset("a")), Step((), {"b": 100}, frozenset()),
             Step((1, 2), {"o": 1}, frozenset("ab"))]
    assert (xla_order(steps, ["o"]), xla_order(steps, ["o"], free=())) == ([0, 1, 2, 3], [0, 2, 1, 3])


def test_a_repeat_stands_right_before_its_first_reader_in_a_program_with_sparse_cores():
    steps = [Step((), {"a": 4}, frozenset()), Step((0,), {"r": 1}, frozenset("a")), Step((), {"b": 100}, frozenset()),
             Step((1, 2), {"o": 1}, frozenset("rb"))]
    assert (xla_order(steps, ["o"]), xla_order(steps, ["o"], free={1})) == ([0, 1, 2, 3], [0, 2, 1, 3])


def test_kernels_read_the_last_step_on_single_elements_in_place_of_what_it_starts_from():
    steps = [Step((), {"s": 512}, frozenset()), Step((0,), {"a": 1}, frozenset({"s"})),
             Step((0,), {"b": 1}, frozenset({"s"}))]
    ops = {"mean": ([(0, "s")], 512), "rsqrt": (["mean"], 512)}
    out = with_scalars(steps, ops, {1: (["rsqrt"], [(0, "s")]), 2: (["rsqrt"], [])})
    assert out[3:] == [Step((0,), {"mean": 512}, frozenset({"s"}), True),
                       Step((3,), {"rsqrt": 512}, frozenset({"mean"}), True)], out
    assert (out[1].before, out[1].used) == ((4,), {"rsqrt"}), out
    assert (out[2].before, out[2].used) == ((0, 4), {"s", "rsqrt"}), out


def test_the_negations_of_an_all_are_no_steps():
    """PyTorch computes it as not any not, the v6e's program as one reduction by and."""
    def fn(x, y):
        return torch.where((x == y).all(), x * 2, y)

    args, found, real = (torch.rand(64, 1024), torch.rand(64, 1024)), [], kernel_order.with_scalars
    with mock.patch.object(kernel_order, "with_scalars", lambda *a: found.append(a[1]) or real(*a)):
        _, got = _specs_of(fn, *args)
    torch.testing.assert_close(got, fn(*args))
    assert found and not [n for ops in found for n, _ in ops if n.target is torch.ops.aten.logical_not.default], found


def test_a_step_without_data_moves_no_copy_off_a_kernel():
    ks = [Kernel("a", 0, {}, {"t": 8 * MIB}), Kernel("b", 0, {"t": 8 * MIB}, {"o": MIB})]
    ks += [Kernel(str(n), 300e-6, {}, {"o": MIB}) for n in range(4)] + [Kernel("c", 0, {"t": 8 * MIB}, {"o": MIB})]
    empty = Kernel("", 0.0, {}, {}, step=True)
    spread = [k for kernel in ks for k in (empty, empty, kernel)]
    values = [value("t", 8), value("o", 1, is_output=True)]
    alone, among = (assign(kernels, values, MACHINE, 8 * MIB) for kernels in (ks, spread))
    at = lambda t: sum(not k.step for k in spread[:t])
    assert [c._replace(launched=at(c.launched), needed=at(c.needed)) for c in among.copies] == alone.copies
    assert {at(t): names for t, names in among.reads.items()} == alone.reads, among
    assert among.index == {name: 3 * j + 2 for name, j in alone.index.items()}, among


def test_a_fill_runs_right_before_its_first_reader():
    steps = [Step((), {"f": 8}, frozenset()), Step((), {"a": 1}, frozenset()), Step((1,), {"b": 1}, frozenset("a")),
             Step((0, 2), {"o": 8}, frozenset("fb"))]
    assert sink_fills(steps, [0, 1, 2, 3], {0}) == [1, 2, 0, 3]
    assert sink_fills(steps, [0, 1, 2, 3], set()) == [0, 1, 2, 3]
    steps = [Step((), {"f": 8}, frozenset()), Step((), {"a": 1}, frozenset()), Step((1,), {"o": 1}, frozenset("a"))]
    assert sink_fills(steps, [0, 1, 2], {0}) == [0, 1, 2]


def test_a_fill_of_one_element_is_a_fill():
    def joined(x):
        start, total = torch.ops.torchsim.made_once.default(x.new_zeros(1)), x.sum(1)
        return torch.cat([start, total]), total * start

    args, found, real = (torch.rand(64, 1024),), [], kernel_order.sink_fills
    with mock.patch.object(kernel_order, "sink_fills", lambda *a: found.append((a, real(*a))) or found[-1][1]):
        _, got = _specs_of(joined, *args)
    torch.testing.assert_close(got, joined(*args))
    assert [len(fills) for (_, _, fills), _ in found] == [1], found


def test_only_places_counted_from_zero_are_an_iota():
    def sorted_places(x, start):
        places = torch.arange(start, start + 4096, dtype=torch.int32, device=x.device)
        places = torch.ops.torchsim.made_once.default(places)
        return x * places, x + places

    scheduling = sys.modules["pytorchsim.frontend.inductor.scheduling"]
    for start in (0, 7):
        args, found, real = (torch.rand(4096),), [], scheduling._is_fill
        with mock.patch.object(scheduling, "_is_fill", lambda n: found.append(scheduling._is_iota(n)) or real(n)):
            _, got = _specs_of(lambda x: sorted_places(x, start), *args)
        torch.testing.assert_close(got, sorted_places(*args, start))
        assert sum(found) == (start == 0), (start, found)


def test_a_scatter_of_a_constant_runs_behind_the_fill_it_writes_to():
    """Ones at pairs of a row and a column of zeros, which is no list of places: only the kernel of the zeros is a fill."""
    def mask(x, row, at):
        zeros, one = (torch.full(n, v, dtype=x.dtype, device=x.device) for n, v in (((64, 1025), 0.0), ((), 1.0)))
        return zeros.index_put((row, at), one)[:, :1024] * x

    args = torch.rand(64, 1024), torch.randint(0, 64, (512,)), torch.randint(0, 1024, (512,))
    found, real = [], kernel_order.sink_fills
    with mock.patch.object(kernel_order, "sink_fills", lambda *a: found.append((a, real(*a))) or found[-1][1]):
        _, got = _specs_of(mask, *args)
    torch.testing.assert_close(got, mask(*args))
    ((steps, _, fills), order), = found
    order = [i for i in order if i < len(steps)]
    assert len(fills) == 1 and all(order.index(i) < order.index(j) for j in order for i in steps[j].before), order


def test_only_a_repeated_input_is_a_fill():
    """A column repeated over the rows runs right before its reader where it is an input, not where it is computed."""
    for computed in (False, True):
        def joined(x, column):
            rows = torch.cat([x, (column.exp() if computed else column).expand(64, 1024)], 1)
            return rows.exp(), rows.sum(1)

        args, found, real = (torch.rand(64, 1024), torch.rand(64, 1)), [], kernel_order.sink_fills
        with mock.patch.object(kernel_order, "sink_fills", lambda *a: found.append((a, real(*a))) or found[-1][1]):
            _, got = _specs_of(joined, *args)
        torch.testing.assert_close(got, joined(*args))
        assert all(bool(fills) != computed for (_, _, fills), _ in found), (computed, found)


def test_a_repeated_input_behind_a_reshape_is_no_fill():
    """XLA fuses the repeat with the reshape, which stays where it is."""
    def joined(x, column):
        rows = torch.cat([x, column.expand(8, 1024).reshape(8, 8, 128)], 2)
        return rows.exp(), rows.sum(1)

    args, found, real = (torch.rand(8, 8, 128), torch.rand(8, 1)), [], kernel_order.sink_fills
    with mock.patch.object(kernel_order, "sink_fills", lambda *a: found.append((a, real(*a))) or found[-1][1]):
        _, got = _specs_of(joined, *args)
    torch.testing.assert_close(got, joined(*args))
    assert found and not any(fills for (_, _, fills), _ in found), found


def test_a_step_that_waits_for_another_is_not_visited_first_for_it():
    """The copy w waits for g, whose users to spare count for the mask m that reads it and not for w: m is first."""
    steps = [Step((), {"g": 1}, frozenset()), Step((0,), {"w": 9}, frozenset(), waits=frozenset({0})),
             Step((0,), {"m": 1}, frozenset("g")), Step((0,), {"n": 1}, frozenset("g")),
             Step((1, 2), {"o": 1}, frozenset("wm"))]
    users = [[1, 2, 3], [4], [4], [], []]
    assert _depth_first_order(steps, users) == [0, 3, 2, 1, 4]
    assert _depth_first_order([s._replace(waits=frozenset()) for s in steps], users) == [0, 3, 1, 2, 4]


def test_the_users_to_spare_are_held_to_the_instructions_of_xla_s_graph():
    """Of two chains, each step of which reads the two before it, the long one has more users to spare and the short one
    more bytes: the bytes decide where both have more users to spare than the graph has instructions."""
    chain = lambda start, n, size: [Step(tuple(range(max(start, i - 2), i)), {i: size}, frozenset(
        range(max(start, i - 2), i))) for i in range(start, start + n)]
    steps = [*chain(0, 9, 9), *chain(9, 10, 0)]
    steps.append(Step((8, 18), {19: 1}, frozenset((8, 18))))
    users = [[j for j, step in enumerate(steps) if i in step.before] for i in range(len(steps))]
    assert _depth_first_order(steps, users)[0] == 0
    assert _depth_first_order(steps, users, 100)[0] == 9


def test_a_result_in_the_place_of_its_operand_lowers_the_peak():
    """Of two orders the one whose largest step writes over what it reads."""
    a = Step((), {"a": 8}, frozenset())
    grown = Step((0,), {"b": 8}, frozenset({"a"}), False, frozenset({"a"}))
    assert _peak([a, grown], [0, 1], {"b"}) == 8
    assert _peak([a, grown._replace(replaces=frozenset())], [0, 1], {"b"}) == 16


def test_a_result_takes_no_place_of_one_of_several_results():
    """A kernel that reads one of two results, or a view of the only one, makes its own beside it."""
    for between in ({"a": 8, "c": 0}, {"a": 8}):
        steps = [Step((), between, frozenset()), Step((0,), {}, frozenset({"a"})),
                 Step((1,), {"b": 8}, frozenset({"a"}), False, frozenset({"a"}))]
        assert _peak(steps, [0, 1, 2], {"b"}) == 16


def test_a_tensor_is_counted_in_whole_tiles_of_its_last_dimensions():
    sizes = [((1024, 8192), (8192, 1), 2), ((1024, 8191), (8191, 1), 2), ((9, 5), (5, 1), 4), ((1500,), (1,), 4),
             ((5,), (1,), 4)]
    assert [tiled_bytes(*each) for each in sizes] == [1 << 24, 1 << 24, 16 * 128 * 4, 2048 * 4, 128 * 4]
    assert [least_bytes(s) for s in [(4096, 64, 256, 2), (1, 1024, 8191), (5,), (1, 1)]] == [1 << 27, 1 << 23, 128, 128]
    assert [least_bytes(s, 2) for s in [(1024, 32), (1, 1, 24), (1, 1, 1536)]] == [1 << 15, 256, 2048]


def test_the_pieces_of_nested_concatenations_are_told_in_any_order():
    """The first part of the outer one reads the inner one, whichever the walk over the set of them corrects first."""
    part = lambda *reads: mock.Mock(read_writes=SimpleNamespace(reads=[SimpleNamespace(name=n) for n in reads]))
    p, q, r, s = parts = part(), part(), part("p"), part()
    graphs = [torch.fx.Graph() for _ in range(16)]
    for graph in graphs:
        a, b, c = (graph.placeholder(name) for name in "abc")
        inner = graph.call_function(torch.ops.aten.cat.default, ([a, b],))
        outer = graph.call_function(torch.ops.aten.cat.default, ([inner, c],))
        order = OperandOrder.__new__(OperandOrder)
        order.parts, order.makers, order.fused = parts, {"p": p}, {inner: [a, b], outer: [inner, c]}
        order.computes = {p: inner, q: inner, r: outer, s: outer}
        order._tell_pieces()
        assert [order.computes[x] for x in parts] == [a, b, outer, c]


def test_a_kernel_reads_one_of_several_results_where_it_names_it():
    graph = torch.fx.Graph()
    x, places = graph.placeholder("x"), graph.placeholder("places")
    made = graph.call_function(torch.ops.aten.topk.default, (x, 4))
    at = graph.call_function(operator.getitem, (made, 1))
    lower = graph.call_function(torch.ops.aten.ge.Tensor, (at, places))
    order = OperandOrder.__new__(OperandOrder)
    order.fused, order.place = {lower: [at, places], at: [made]}, {n: i for i, n in enumerate(graph.nodes)}
    assert order._left(lower, {made: ["buf1"], places: ["buf0"]}) == [made, places]


def test_an_input_lies_row_by_row_unless_another_order_fills_its_tiles_better():
    assert all(map(keeps_rows, [(1, 8, 1024, 128), (1, 1, 1024, 512), (1536, 7168), (1, 1, 7168), (3, 1, 1, 128)]))
    assert not any(map(keeps_rows, [(1, 1, 1024, 64), (1280, 3420), (1024, 48, 80)]))


def test_a_repack_leaves_the_kernels_their_own_share_at_0():
    """The packing of the test before, with a share each kernel states and a weight on chip for longer: MSA moves the
    share behind the weight, the plan has it at 0."""
    own, ks = 32 * MIB, [Kernel("a", 0, {"w": 16 * MIB}, {"x": 56 * MIB}), Kernel("b", 0, {"x": 56 * MIB}, {"y": 32 * MIB}),
                         Kernel("c", 0, {}, {"z": 48 * MIB, "t": 16 * MIB}),
                         Kernel("d", 0, {"y": 32 * MIB, "z": 48 * MIB, "t": 16 * MIB, "w": 16 * MIB}, {"o": MIB})]
    vs = [value("t", 16), value("x", 56), value("y", 32), value("z", 48), value("o", 1, is_output=True),
          value("w", 16, is_input=True, is_weight=True)]
    placed = assign([k._replace(scoped=own) for k in ks], vs, MACHINE).placed
    chunks = [(start, end, at, at + size) for start, end, at, size in placed.chunks]
    assert chunks[:4] == [(t, t, 0, own) for t in range(4)]
    chunks = chunks[4:]
    assert placed.repacks and all(at >= own for _, _, at, _ in chunks), chunks
    assert not [(p, q) for p in chunks for q in chunks if p < q and p[0] <= q[1] and q[0] <= p[1]
                and p[2] < q[3] and q[2] < p[3]], chunks


def test_the_resident_of_two_weights_as_large_is_the_one_whose_uses_make_more():
    def resident(first, second):
        ks = [Kernel("a", 0, {"v": 8 * MIB}, {"t": MIB}), Kernel("b", 0, {"w": 8 * MIB, "t": MIB}, {"o": MIB})]
        vs = [value("v", 8, is_input=True, is_weight=True, used=first), value("t", 1),
              value("w", 8, is_input=True, is_weight=True, used=second), value("o", 1, is_output=True)]
        return assign(ks, vs, MACHINE).cross_program_prefetch
    assert (resident(2, 2), resident(2, 3)) == ("v", "w")


def test_a_resident_freed_after_its_last_use_is_copied_in_again_for_the_next_run():
    ks = [Kernel("a", 0, {"w": 8 * MIB}, {"t": MIB})]
    ks += [Kernel(str(n), 1e-4, {"x": 64 * MIB, "y": 64 * MIB}, {"t": MIB}) for n in range(4)]
    vs = [value("w", 8, is_input=True, is_weight=True), value("x", 64, is_input=True), value("y", 64, is_input=True),
          value("t", 1, is_output=True)]
    assert Copy("w", 4, 5, 0, 8 * MIB) in assign(ks, vs, MACHINE).copies
    ks += [Kernel("long", 1e-2, {"x": MIB}, {"t": MIB}), Kernel("end", 0, {}, {"t": MIB})]
    plan = assign(ks, vs, MACHINE)
    assert Copy("w", 5, 7, 0, 8 * MIB) in plan.copies, plan.copies
    assert (5, 7) in {(a, b) for a, b, _, size in plan.placed.chunks if size == 8 * MIB}, plan.placed.chunks


def test_a_whole_input_is_copied_ahead_of_the_slices_of_another():
    """Both start before the first kernel: the slices at the last time there is, the whole input where it is defined."""
    ks = [Kernel("first", 1e-5, {}, {"t": 0}), Kernel("second", 2.5e-5, {"x": 8 * MIB}, {"t": 0}),
          Kernel("third", 0, {"y": 12 * MIB, "t": 0}, {"o": MIB})]
    vs = [value("x", 8, is_input=True), value("y", 12, is_input=True), value("t", 1), value("o", 1, is_output=True)]
    part = 4 * MIB
    assert sorted(assign(ks, vs, MACHINE).copies) == [
        Copy("x", 0, 1, 0, 8 * MIB), Copy("y", 0, 2, 0, part), Copy("y", 1, 2, part, part), Copy("y", 1, 2, 2 * part, part)]


def test_the_gains_of_a_value_are_summed_from_its_last_use_on():
    """Three uses, 1, 2 ** -24 and 2 ** -24 of a second of reads at 1 byte a second: in single precision the small ones
    count only if they are added first."""
    machine = Machine(128 * MIB, 32 * MIB, 1.0, 1e15, 1e15, 1e9)
    one = 1 << 24
    kernels = [Kernel("made", 0, {}, {"v": 0}), *(Kernel(f"use{i}", 0, {"v": n}, {}) for i, n in enumerate((one, 1, 1)))]
    placed = Assignment(kernels, [Value("v", 1, 1)], machine, options=Options(spad_over_dram=math.inf))
    assert -placed.priority(placed.values[0])[2] == one + 2


def test_the_pieces_of_a_copy_start_from_the_middle_out_where_both_its_ends_are_taken():
    """The first and the fifth of five places free only once the fourth and the fifth piece start."""
    placed, own, part = Assignment([Kernel(str(n), 0, {}, {}) for n in range(9)], [], MACHINE), 32 * MIB, 4 * MIB
    placed.chunks += [(0, 3, own, part), (0, 4, own + 4 * part, part)]
    assert placed._fit_slices([part] * 5, [0, 1, 2, 3, 4], 8) == (own, [3, 1, 0, 2, 4])


def test_the_last_piece_of_a_copy_keeps_its_start_in_a_repack_where_it_is_smaller():
    """Pieces that start later the lower they lie, placed anew: those as large as the first rise from the lowest on."""
    placed, sizes = Assignment([Kernel(str(n), 0, {}, {}) for n in range(5)], [], MACHINE), [4 * MIB] * 3 + [2 * MIB]
    pieces = [(3, 0, 4 * MIB), (2, 4 * MIB, 4 * MIB), (1, 8 * MIB, 4 * MIB), (1, 12 * MIB, 2 * MIB)]
    assert placed._fit_slices(sizes, [0, 0, 1, 2], 4, pieces) == (32 * MIB, [0, 1, 2, 0])


def test_a_copy_beside_the_sparse_cores_gets_four_fifths_of_a_kernel_s_time():
    """As in libtpu's log of Qwen3-30B's decode: pieces, at 1.8 times their cost, no longer fit where the whole does."""
    machine = Machine(64 * MIB, 0, 1e12, 1e15, 1e15, 1e9)
    seconds = 1.05 * 1.8 * 16 * MIB / machine.dram
    for beside, kind in ((False, "slices"), (True, "copy")):
        ks = [Kernel(str(n), seconds / 8, {}, {"o": MIB}, beside=beside) for n in range(8)]
        ks += [Kernel("use", 0, {"w": 16 * MIB}, {"o": MIB})]
        stays = assign(ks, [value("w", 16, is_input=True), value("o", 1, is_output=True)], machine).placed
        assert [a.kind for a in stays.allocations["w"] if a.space == SPAD] == [kind]


def test_a_program_of_the_sparse_cores_runs_from_the_one_before_or_the_last_loop_to_its_result():
    """`.` a kernel, `L` a loop, `S` one that makes what the SparseCores compute."""
    msa = "pytorchsim.frontend.inductor.memory_space_assignment."
    for graph, beside in (("..S..", "##..."), ("..L..S.", "..###.."), (".S..S.", "####.."), ("S.LL..S..S.", "...######.."),
                          ("..L..", ".....")):
        nodes = [SimpleNamespace(get_nodes=lambda kind=kind: [kind]) for kind in graph]
        kernels = [Kernel(str(n), 0, {}, {}, loop=int(kind == "L")) for n, kind in enumerate(graph)]
        with mock.patch(msa + "_is_offloaded", lambda kind: kind == "S"):
            found = memory_space_assignment._beside_sparse_cores(nodes, kernels)
        assert "".join(".#"[n in found] for n in range(len(graph))) == beside, (graph, found)


def test_a_loop_whose_position_is_halved_is_the_two_inductor_cuts_it_into():
    import sympy
    from torch.utils._sympy.functions import FloorDiv

    p, q = sympy.symbols("p q", integer=True, nonnegative=True)
    index, loops = _strip_mine(128 * FloorDiv(p, 2) + q, {p: 32, q: 128})
    assert [(n, int(sympy.expand(index).coeff(v))) for v, n in loops.items()] == [(16, 128), (2, 0), (128, 1)], index


def test_blocks_start_at_lane_0_of_a_slot_with_its_rows_over_the_lanes():
    """512 rows of 8, over the lanes in four lane rounds: blocks of 16 rows start at lane 16."""
    msa = "pytorchsim.frontend.inductor.memory_space_assignment."
    walk, at = Walk([(512, 8), (8, 1), (8, 0)]), scratchpad_layout((512, 8), (8, 1), 128)
    node = SimpleNamespace(get_name=lambda: "op", get_nodes=lambda: [None])
    graph = SimpleNamespace(scheduler=SimpleNamespace(mutation_real_name={}))
    plan = SimpleNamespace(index={"op": 0}, reads={}, writes={0: {"t"}})
    with (mock.patch(msa + "_get_plan", lambda: plan), mock.patch(msa + "slot_layout", lambda name: at),
          mock.patch(msa + "_walks", lambda sub, merged=False: [("t", walk)] if merged else []),
          V.set_graph_handler(graph)):
        taken = [y for y in (512, 256, 128, 16) if loops_over_lanes(
            node, {"y": y, "x": 8, "r0": 8}, {"y": 512, "x": 8, "r0": 8}, 128)]
    assert taken == [512, 256, 128], taken


def test_an_axis_that_holds_rows_and_lanes_takes_equal_parts_of_a_lane_round():
    """512 rows of 8, the rows over the lanes, read by one axis of 4096 elements: a block of 512 has 64 rows, half a lane
    round; one of 192 has 24, and a slot that is written takes none that start off lane 0."""
    msa = "pytorchsim.frontend.inductor.memory_space_assignment."
    walk, at = Walk([(4096, 1)]), scratchpad_layout((512, 8), (8, 1), 128)
    node = SimpleNamespace(get_name=lambda: "op", get_nodes=lambda: [None])
    graph = SimpleNamespace(scheduler=SimpleNamespace(mutation_real_name={}))
    for reads, writes, blocks in (({"t"}, set(), [4096, 1024, 512]), (set(), {"t"}, [4096, 1024])):
        plan = SimpleNamespace(index={"op": 0}, reads={0: reads}, writes={0: writes})
        with (mock.patch(msa + "_get_plan", lambda: plan), mock.patch(msa + "slot_layout", lambda name: at),
              mock.patch(msa + "_walks", lambda sub, merged=False: [("t", walk)] if merged else []),
              V.set_graph_handler(graph)):
            taken = [y for y in (4096, 1024, 512, 192) if loops_over_lanes(node, {"y": y}, {"y": 4096}, 128)]
        assert taken == blocks, (reads, writes, taken)


def test_what_a_kernel_repeats_or_a_single_row_it_reduces_into_starts_at_any_lane():
    """SDXL's 320 means, over the lanes: blocks of 64, as XLA's, start at lane 64. So do two rows of 320
    it repeats, but not two it reduces into, or one that is stored element by element."""
    msa = "pytorchsim.frontend.inductor.memory_space_assignment."
    node = SimpleNamespace(get_name=lambda: "op", get_nodes=lambda: [None])
    graph = SimpleNamespace(scheduler=SimpleNamespace(mutation_real_name={}))
    row, reduced = ((320,), (1,)), [(320, 1), (16384, 0)]
    for slot, axes, reads, writes, taken in (
            (row, reduced, {"t"}, set(), True), (row, reduced, set(), {"t"}, True),
            (row, [(320, 1)], set(), {"t"}, False),
            (((320, 2), (2, 1)), [(320, 2), (2, 1), (16384, 0)], {"t"}, set(), True),
            (((320, 2), (2, 1)), [(320, 2), (2, 1), (16384, 0)], set(), {"t"}, False)):
        at, plan = scratchpad_layout(*slot, 128), SimpleNamespace(index={"op": 0}, reads={0: reads}, writes={0: writes})
        lengths = {name: n for name, (n, _) in zip("yxr", axes)}
        with (mock.patch(msa + "_get_plan", lambda: plan), mock.patch(msa + "slot_layout", lambda name: at),
              mock.patch(msa + "_walks", lambda sub, merged=False: [("t", Walk(axes))] if merged else []),
              V.set_graph_handler(graph)):
            assert loops_over_lanes(node, {**lengths, "y": 64}, lengths, 128) == taken, (slot, axes, writes)


def test_the_pointwise_axes_are_a_block_each_where_no_smaller_starts_at_lane_0():
    """2048 rows of 20, 64 chunks over the lanes by 32 heads: 1024 rows a block, the most a lane of 8192
    elements holds with the others whole, start at lane 32."""
    lengths = {"y": 2048, "x": 20, "r0_": 20}
    assert all(plan["y"] < 2048 for plan in block_plans(lengths, 8192, 128))
    plans = whole_plans(lengths, 8192, 128)
    assert plans[0] == {"y": 2048, "x": 32, "r0_": 16}, plans


def test_a_reduce_too_large_for_the_scratchpad_is_charged_what_it_writes_a_trip():
    """DeepSeek-V4's weighted sum of four bf16[4096, 4096]: the window and estimated_cycles of the v6e's HLO."""
    reads = [reduction_window.Read(1, 1, True, False, (0, 1), {}),
             reduction_window.Read(2, 2, False, False, (0, 1, 2), {})]
    with mock.patch.object(reduction_window, "_scoped_bytes", lambda: 32 * MIB):
        fusion = reduction_window.Fusion([4096, 4, 4096], [False, True, False], reads, [(1, None), (2, None)], [], (1,))
        window = fusion.windows(1 << 20)[0]
        assert (window, fusion.cost(window)[0]) == ((16, 1, 32), 2270268)


def test_a_reduce_over_rows_and_lanes_takes_no_transposition():
    """SDXL's mean over bf16[320, 128, 128] in the DRAM: the window and estimated_cycles of the v6e's HLO."""
    fusion = reduction_window.Fusion([320, 128, 128], [False, True, True], [
        reduction_window.Read(2, 1, False, False, (0, 1, 2), {})], [(2, None)], [], (1,))
    window = fusion.windows(1 << 20)[0]
    assert (window, fusion.cost(window)[0]) == ((64, 16, 1), 44953)


def test_a_small_softmax_takes_the_window_of_xlas_reduce_window():
    """Softmaxes on chip compiled for the v6e: (sizes as they lie, the normalized axis, chunks in one of the tensor's,
    whether a bias is added, the window in the HLO). The maximum is over the rows, then over the lanes."""
    for sizes, axis, short, bias, window in (
            ((4, 4, 4096), 1, 2, True, (4, 1, 32)), ((8, 8, 4096), 1, 1, False, (1, 1, 1)),
            ((8, 4, 4096), 1, 2, False, (8, 1, 32)), ((16, 77, 1024), 1, 1, False, (8, 10, 1)),
            ((32, 512, 128), 2, 1, False, (1, 64, 1)), ((64, 64, 1024), 2, 1, False, (1, 8, 8))):
        reads = [reduction_window.Read(1, short, True, False, (0, 1, 2), {})]
        if bias:
            reads.append(reduction_window.Read(1, 1, True, False, (0, 1), {}))
        fusion = reduction_window.Fusion(sizes, [a == axis for a in range(3)], reads, [(1, None), (2, None), (2, None)],
                                         [(1, short, True)], (1,), whole={axis})
        assert fusion.windows(1032192)[0] == window, (sizes, fusion.windows(1032192)[0])


def test_a_copy_a_loop_holds_takes_the_window_of_xlas_fusion_of_one():
    """The v6e's *_vmem_stage fusions of the MoE layers of DeepSeek V4, Kimi K2 and Qwen3-Next: (sizes as they lie,
    whether what they read is on chip, chunks a step, the cycles XLA writes beside it)."""
    for sizes, on_chip, window, cycles in (
            ((4096, 2048), True, (64, 16), 53800), ((1024, 7168), True, (128, 8), 47203),
            ((512, 7168), True, (64, 56), 21383), ((4096, 2048), False, (64, 16), 71976)):
        read = reduction_window.Read(2, 1, on_chip, False, (0, 1), {})
        fusion = reduction_window.Fusion([*sizes], [False] * 2, [read], [(2, None)], [(2, 1, True)], (), staged=True)
        found = fusion.windows(1032192)[0]
        assert (found, fusion.cost(found)[0]) == (window, cycles), (sizes, found, fusion.cost(found))


def test_a_sum_that_copies_what_it_folds_into_another_order_takes_xlas_window():
    """Sums over the R rows of s * g + c * d, s [H, R, 128] in DRAM and in order, folded in [R, H, 128], compiled for the
    v6e: (R, H, elements a word, window, the cycles XLA writes beside it)."""
    for rows, heads, pack, window, cycles in (
            (512, 16, 2, (256, 2, 1), 19100), (256, 32, 2, (128, 4, 1), 18862), (512, 48, 2, (128, 6, 1), 43722),
            (256, 64, 2, (64, 8, 1), 31964), (256, 128, 1, (128, 8, 1), 55136)):
        reads = [reduction_window.Read(pack, 1, False, False, (1, 0, 2), {}),
                 reduction_window.Read(pack, 8 // pack, False, False, (1,), {}),
                 reduction_window.Read(pack, 1, True, False, (0, 1), {}),
                 reduction_window.Read(pack, 1, False, False, (1, 2), {})]
        fusion = reduction_window.Fusion([rows, heads, 128], [True, False, False], reads,
                                         [(1, None)] * 4 + [(2, None)] * 2, [(pack, 1, False)], (1,))
        found = fusion.windows(1032192)[0]
        assert (found, fusion.cost(found)[0]) == (window, cycles), (rows, heads, found, fusion.cost(found))


def _made(shape, strides, slot):
    """A graph with one bf16 buffer "t" in DRAM of `shape` and `strides`, made for a node that was assigned `slot`."""
    buffer = ir.InputBuffer(name="t", layout=ir.FixedLayout(torch.device("cpu"), torch.bfloat16, shape, strides))
    buffer.made_for = SimpleNamespace(meta={"val": torch.empty(shape, device="meta"), "npu_slot": slot}), None
    return SimpleNamespace(
        get_buffer=lambda name: buffer, get_dtype=lambda name: torch.bfloat16,
        get_numel=lambda name: buffer.get_numel(), sizevars=SimpleNamespace(optimization_hint=int),
        scheduler=SimpleNamespace(mutation_real_name={}))


def test_the_sines_of_a_rotary_embedding_take_the_window_of_xlas_fusion():
    """The v6e's fusions of cos and sin of places by frequencies in DeepSeek V4's prefill: (places, sets of frequencies,
    window, the cycles XLA writes beside it)."""
    cos, sin = reduction_window.ALU["cos"], reduction_window.ALU["sin"]
    for places, sets, window, cycles in (
            (256, 1, (4, 2), 2711), (1024, 1, (4, 8), 4400), (2048, 1, (2, 16), 6648), (4096, 1, (4, 16), 10924),
            (128, 2, (4, 1), 2724), (512, 2, (4, 4), 4358), (1024, 2, (2, 8), 6726)):
        reads = [reduction_window.Read(1, 1, on_chip, False, (axis,), {}) for axis, on_chip in [(1, True)] + [
            (0, False)] * sets]
        fusion = reduction_window.Fusion([32, places], [False] * 2, reads, [(1, None), (cos, None), (sin, None)] * sets,
                                         [(2, 1, (places, sets) != (1024, 2) or i == 0) for i in range(2 * sets)], ())
        found = fusion.windows(1032192)[0]
        assert (found, fusion.cost(found)[0]) == (window, cycles), (places, sets, found, fusion.cost(found))


def test_a_unit_dimension_is_no_row_of_a_tile():
    """DeepSeek V4's stack of [64, 2048, 32, 1] lies as [64, 32, 2048], with 32 rows, and its copy takes the v6e's
    window; the sink its softmax joins to the scores has one row, T(1,128)."""
    with V.set_graph_handler(_made([64, 2048, 32, 1], [65536, 32, 1, 1], ((64, 0, 1), (32, 2, 1), (2048, 1, 1)))):
        short = reduction_window._short("t", False)
    read = reduction_window.Read(2, short, True, False, (1, 0, 2), {})
    copy = reduction_window.Fusion([64, 32, 2048], [False] * 3, [read], [(2, None)], [(2, short, True)], (), alone=True)
    found = copy.windows(1032192)[0]
    assert (found, copy.cost(found)[0]) == ((2, 4, 16), 85728), (short, found, copy.cost(found))
    sink = reduction_window._with_units(reduction_window.Read(1, 1, True, False, (0, 2), {1: (1, 0, 2064)}), [0, 1, 2])
    assert (sink.axes, sink.short) == ((0, 1, 2), 8), sink


def test_a_padded_tensor_is_walked_in_the_order_and_by_the_lengths_of_its_slot():
    """DeepSeek V4's scores [64, 2048, 2064], 2112 from a row to the next, lie as [64, 2064, 2048]; with both the
    softmax over them and a sink takes the v6e's window."""
    graph = _made([1, 64, 2048, 2064], [276824064, 4325376, 2112, 1], ((64, 1, 1), (2064, 3, 1), (2048, 2, 1)))
    with V.set_graph_handler(graph):
        order = reduction_window._in_slot("t", {0: 4325376, 2: 2112, 1: 1}, False)
        lengths = reduction_window._padded("t")
    assert (order, lengths) == ((0, 1, 2), {4325376: 64, 2112: 2048, 1: 2064}), (order, lengths)
    with V.set_graph_handler(_made([64, 2048, 2064], [4227072, 2064, 1], ((64, 0, 1), (2064, 2, 1), (2048, 1, 1)))):
        assert not reduction_window._padded("t")
    reads = [reduction_window.Read(2, 1, False, False, order, {1: (lengths[1], 0, 0)}),
             reduction_window.Read(1, 8, True, False, (0, 1, 2), {1: (1, 0, 2064)}),
             reduction_window.Read(1, 1, True, False, (0, 2), {})]
    softmax = reduction_window.Fusion([64, 2065, 2048], [False, True, False], reads, [(8, None), (2, None)], [], (1,))
    found = softmax.windows(1032192)[0]
    assert (found, softmax.cost(found)[0]) == ((16, 4, 16), 2305172), (found, softmax.cost(found))


def test_one_axis_over_the_lanes_and_the_dimension_beside_them_picks_no_element():
    """[4096, 32, 512] with the last over the lanes: a load by rows of 512 at one place of the 32 picks it; one axis of
    16384 walks all 32 of them."""
    at, slot = scratchpad_layout((4096, 32, 512), (16384, 512, 1), 128), ((4096, 32, 512), (16384, 512, 1), False)
    msa = reduction_window.memory_space_assignment
    with mock.patch.object(msa, "slot_layout", lambda name: at), mock.patch.object(msa, "slot_shape", lambda name: slot):
        picked = [reduction_window._picked("t", steps, 512 * 3) for steps in (
            {16384: 4096, 1: 512}, {16384: 4096, 1: 16384})]
    assert picked == [(32, 3), None], picked


def test_only_a_vector_argument_is_converted_in_the_copy_its_reshape_is():
    """Read by fp32 ops alone, as FLUX's scales bf16[128] and the matrices DeepSeek V4 normalizes are in the v6e's
    programs."""
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]
    real, g = layouts._carry_out_reshapes, torch.Generator().manual_seed(0)

    def normalized(x, w):
        x = x.reshape(1, 512, 2048).float()
        return (x * (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()).bfloat16() @ w

    for fn, shapes, dtype in ((lambda w, x: w.view(64, 2).float() * x + 1, ((128,), (4096, 64, 2)), torch.float32),
                              (normalized, ((1, 512, 4, 512), (2048, 24)), torch.bfloat16)):
        made = []

        def record(graph):
            carried = real(graph)
            made.extend(n.meta["val"].dtype for n in graph.nodes if n.op != "placeholder" and n.meta.get(
                "inductor_realize_to_strides"))
            return carried

        args = [torch.randn(shape, generator=g).bfloat16() for shape in shapes]
        with mock.patch.object(layouts, "_carry_out_reshapes", record):
            _, got = _specs_of(fn, *args)
        torch.testing.assert_close(got, fn(*args), rtol=5e-2, atol=5e-2)
        assert made and set(made) == {dtype}, (shapes, made)


def test_a_dot_reads_its_first_factor_once_for_each_window_of_n():
    """The windows in the VLOG of libtpu 0.0.54 for FLUX's and SDXL's products (M, N, K)."""
    machine = MACHINE._replace(scoped=32 * MIB)
    sizes = [(512, 3072, 3072), (1024, 3072, 3072), (1024, 12288, 3072), (1024, 1280, 5120), (1024, 10240, 1280),
             (640, 4096, 640)]
    assert [window_trips(*size, machine)[0] for size in sizes] == [1, 3, 12, 1, 4, 1]


def test_a_dot_s_windows_follow_what_its_slots_have_over_the_lanes():
    """Those of Llama 70B's k, q, o and down_proj at 4096 tokens, then of Qwen VL's and 30B's o_proj, whose factors XLA
    exchanges, and of FLUX's to_q with its scale and shift, in the same VLOG (M, N, K, the dimension over the lanes of
    each side, the tensors along K the first and the second are computed from)."""
    machine = MACHINE._replace(scoped=32 * MIB)
    dots = [(4096, 1024, 8192, "kkm", (1, 0)), (4096, 8192, 8192, "kkm", (1, 0)), (4096, 8192, 8192, "mkn", (1, 0)),
            (4096, 8192, 28672, "kkn", (2, 0)), (3584, 4096, 3584, "knn", (0, 1)), (2048, 4096, 4096, "knn", (0, 1)),
            (4096, 3072, 3072, "kkm", (3, 0))]
    assert [window_trips(*dot[:3], machine, *dot[3:])[0] for dot in dots] == [4, 32, 64, 64, 7, 8, 4]
    assert window_trips(4096, 3072, 3072, machine, "kkm", (3, 0))[1] == 4 * 112 / 384
    parts = [(1024, 1024, 8192), (1024, 1536, 7168), (1024, 576, 7168), (1024, 1280, 1280)]
    assert [window_trips(*dot, machine)[3:] for dot in parts] == [(5, 14), (8, 7), (3, 23), (1, 10)]


def test_a_dot_that_holds_its_second_factor_whole_has_windows_of_rows():
    """Those of Llama 4's shared expert, Qwen Next's first two, SDXL's and Qwen VL's at 1024 and 4096 tokens in the same VLOG
    (M, N, K, over the lanes, behind), by the 8 rows of a chunk in a window; then the two first factors V4's compressor
    reads in the log of its assignment, the second of 4096 rows in parts of 4 that lie across its chunks."""
    machine = MACHINE._replace(scoped=32 * MIB)
    dots = [((1024, 128, 5120, "kkn", (1, 0)), 48), ((1024, 128, 5120, "kkm", (1, 0)), 48),
            ((1024, 512, 2048, "kkn", (1, 0)), 96), ((1024, 512, 2048, "kkm", (1, 0)), 96),
            ((4096, 640, 2560, "kkm", (1, 0)), 48),
            ((1024, 512, 3584, "kkm", (1, 0)), 32), ((4096, 512, 3584, "kkm", (1, 0)), 32),
            ((4096, 64, 4096, "kkm", (2, 0)), 80), ((4096, 256, 4096, "kkn", (8, 0), 1, 4), 48)]
    for (m, n, k, lanes, behind, *parts), window in dots:
        rows = m // (parts or [1, 1])[1] // 8
        held = math.ceil(rows / window) * window / rows
        assert window_trips(m, n, k, machine, lanes, behind, *parts)[:3] == (held, 1, held), (m, n, k)


def test_a_batch_of_dots_has_windows_of_whole_products():
    """Qwen Next's state loop at 1024 tokens and a sweep of batched products compiled for the v6e: windows of 270 to 272
    and of 202 or 203 products in the VLOG; where all of a batch fits, as 32 chunks of a state or R1's attention in parts
    of 4, every product counts once."""
    machine = MACHINE._replace(scoped=32 * MIB)
    dots = [((64, 128, 64, "knn", (1, 0)), 512, (270, 272)), ((64, 128, 64, "knn", (1, 0)), 2039, (270, 272)),
            ((128, 128, 64, "mnn", (1, 0)), 2039, (202, 203))]
    for dot, batch, (least, most) in dots:
        trips = window_trips(*dot[:3], machine, *dot[3:], batch=batch)[0] * batch
        window = trips / math.ceil(batch / most)
        assert least <= window <= most, (dot, batch, window)
    assert window_trips(64, 128, 64, machine, "knn", (1, 0), batch=32)[0] == 1
    assert window_trips(1024, 1024, 192, machine, "mnn", (1, 0), batch=128)[0] == 1


def test_a_dot_has_the_parts_of_its_own_rows_alone():
    """Those a view cuts its output into, and none of an attention's 8 query heads of 256 rows for the projection of
    what it makes, as in the v6e's o_proj at 256 tokens."""
    matmul_window = sys.modules["pytorchsim.frontend.inductor.matmul_window"]
    real, g = matmul_window.parts_of, torch.Generator().manual_seed(0)

    def projected(q, k, v, w):
        made = torch.nn.functional.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        return made.transpose(1, 2).reshape(256, 1024) @ w.T

    for fn, shapes, n, parts in (
            (projected, ((1, 32, 256, 32), (1, 4, 256, 32), (1, 4, 256, 32), (512, 1024)), 512, (1, 256)),
            (lambda x, w, y: (x @ w).view(1024, 4, 128) * y, ((4096, 256), (256, 128), (4, 128)), 128, (1024, 4))):
        found = set()

        def record(node, m):
            made = next(sub.node for sub in node.get_nodes() if sub.is_template())
            found.add((int(made.get_layout().size[-1]), real(node, m)))
            return real(node, m)

        with mock.patch.object(matmul_window, "parts_of", record):
            _specs_of(fn, *(torch.randn(shape, generator=g).bfloat16() for shape in shapes))
        assert {cut for size, cut in found if size == n} == {parts}, found


def test_the_scores_of_an_online_softmax_take_the_time_xla_counts():
    """That of the fusion of R1's scores (128 heads of 1024 rows and keys, a query in three parts, a key in two) and of
    K2's 64 heads, in the same VLOG."""
    machine = MACHINE._replace(scoped=32 * MIB)
    for heads, us in ((128, 256.29), (64, 128.15)):
        scores = SimpleNamespace(get_layout=lambda: SimpleNamespace(size=[1, heads, 1024, 1024]))
        args = dict(s_ptr=scores, L=1024, S=1024, DA=128, DB=64, SCALE=0.07, CAUSAL=True, qx_ptr=1, qy_ptr=1, kx_ptr=1)
        units = _scores_units(args, machine)
        assert abs(sum(units) / 2 / 1024 / 1750 - us) < 0.01, units


def test_an_input_is_copied_in_only_where_the_time_before_its_use_covers_the_copy():
    ks = [Kernel("a", 20e-6, {"early": 8 * MIB}, {"t": MIB}),
          Kernel("b", 20e-6, {"t": MIB, "late": 8 * MIB}, {"o": MIB})]
    vs = [value("early", 8, is_input=True), value("late", 8, is_input=True), value("t", 1),
          value("o", 1, is_output=True)]
    plan = assign(ks, vs, MACHINE, 8 * MIB)
    assert [(a.kind, a.after, a.before) for a in plan.placed.allocations["late"][1:]] == [("copy", -1, 1)], plan
    assert plan.placed.why[("early", 0)] == "too short", plan
    assert plan.copies == [Copy("late", 0, 1, 0, 8 * MIB)] and plan.reads == {1: {"t", "late"}}, plan


def test_a_large_input_comes_in_pieces_and_one_a_kernel_writes_does_not():
    ks = [Kernel(str(t), 20e-6, {}, {f"t{t}": MIB}) for t in range(8)]
    ks += [Kernel("reader", 20e-6, {"w": 16 * MIB, "cache": 8 * MIB}, {"cache": MIB})]
    vs = [value("w", 16, is_input=True), value("cache", 8, is_input=True), *(value(f"t{t}", 1) for t in range(8))]
    plan = assign(ks, vs, MACHINE, 16 * MIB)
    assert plan.placed.why[("cache", 8)] == "copy not made" and plan.reads == {8: {"w"}}, plan
    assert [(c.name, c.needed) for c in plan.copies] == [("w", 8)] * 4, plan
    assert sum(c.bytes for c in plan.copies) == 16 * MIB
    assert sorted(c.start for c in plan.copies) == [n * 4 * MIB for n in range(4)], plan


def test_the_largest_weight_is_resident_and_its_reader_finds_it_on_chip():
    ks = [Kernel("a", 0, {"x": MIB, "w": 8 * MIB}, {"o": MIB})]
    vs = [value("x", 1, is_input=True), value("w", 8, is_input=True, is_weight=True), value("o", 1, is_output=True)]
    plan = assign(ks, vs, MACHINE)
    assert plan.cross_program_prefetch == "w" and plan.reads == {0: {"w"}} and not plan.writes, plan
    ks += [Kernel("gather", 0, {"o": MIB}, {"g": 40 * MIB}, loop=True)]
    vs += [value("g", 40, is_output=True)]
    assert assign(ks, vs, MACHINE).cross_program_prefetch is None


def test_an_input_copied_in_again_outlives_the_first_kernel_its_last_reader():
    nodes = [SimpleNamespace(last_usage={"w", "x"}), SimpleNamespace(last_usage=set()), SimpleNamespace(last_usage={"o"})]
    scheduler = SimpleNamespace(nodes=nodes, buffer_names_to_free={"w", "x"})
    _keep_to_the_end("w", scheduler)
    assert scheduler.buffer_names_to_free == {"x"}
    assert [node.last_usage for node in nodes] == [{"x"}, set(), {"o", "w"}]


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
    assert not is_view([(512, 768), (768, 1)], 0, scratchpad_layout((12, 32768), (32768, 1), 128)), "768 cross a row's end"


def test_an_assigned_slot_has_the_steps_of_a_buffer_with_a_unit_dimension_more():
    node = SimpleNamespace(meta={"val": torch.empty(1, 64, 4096, 32, device="meta"),
                                 "npu_slot": ((64, 1, 1), (32, 3, 1), (4096, 2, 1))})
    graph = SimpleNamespace(sizevars=SimpleNamespace(optimization_hint=int))
    for unit in ([], [1]):
        layout = ir.FixedLayout(torch.device("cpu"), torch.bfloat16, [1, 64, 4096, 32, *unit],
                                [8388608, 32, 2048, 1, *unit])
        buffer = ir.InputBuffer(name="made", layout=layout)
        buffer.made_for = node, None
        with V.set_graph_handler(graph):
            assert assigned_slot(buffer) == ([64, 32, 4096], [32, 1, 2048], True), unit


def test_the_assigned_slot_of_an_input_has_the_steps_the_input_has_in_memory():
    source = SimpleNamespace(meta={"val": torch.empty(1, 256, 64, device="meta"), "npu_slot": ((64, 2, 1), (256, 1, 1))})
    graph = SimpleNamespace(sizevars=SimpleNamespace(optimization_hint=int))
    for strides, steps in (([16384, 64, 1], [1, 64]), ([16384, 1, 256], [256, 1])):
        layout = ir.FixedLayout(torch.device("cpu"), torch.bfloat16, [1, 256, 64], strides)
        buffer = ir.TensorBox.create(ir.InputBuffer(name="given", layout=layout))
        with V.set_graph_handler(graph):
            assert assigned_slot(buffer, source) == ([64, 256], steps, True)


def test_a_tensor_short_in_its_last_dimension_is_seen_with_its_longest_over_the_lanes():
    at = scratchpad_layout((8192, 4), (4, 1), 128)
    assert sees_slot(Walk([(8192, 4), (4, 1)]), at) and sees_slot(Walk([(8192, 4), (1, 1)], 3), at)
    assert sees_slot(Walk([(8192, 4), (5, 1)], 0, 0, (0, 4)), at), "the masked element is another tensor's"
    assert sees_slot(Walk([(32768, 1)]), at), "walked flat: four rows of a lane, then the lanes"
    assert not sees_slot(Walk([(8192, 4), (5, 1)]), at) and not sees_slot(
        Walk([(40960, 1)]), scratchpad_layout((8192, 5), (5, 1), 128)), "no tile's axis has five rows"
    assert not sees_slot(Walk([(4096, 4), (4, 1)], 4), at), "it starts in lane 1"
    short = scratchpad_layout((8, 32), (32, 1), 128)
    assert sees_slot(Walk([(8, 32), (32, 1)]), short)
    assert not sees_slot(Walk([(256, 1)]), short), "a tile of 128 lanes, a row of 32"


def test_a_masked_load_off_lane_0_sees_the_slot_and_a_store_there_does_not():
    row, halves = scratchpad_layout((1, 3584), (3584, 1), 128), [(28, 128), (128, 1)]
    assert sees_slot(Walk(halves, 64, live=(0, 64)), row) and sees_slot(Walk(halves, -64, live=(64, 128)), row)
    assert not sees_slot(Walk(halves, 64, live=(0, 64)), row, whole=True), "no slot as it lies"
    assert not sees_slot(Walk(halves, -64, live=(0, 128)), row), "it starts before the tensor"
    assert not sees_slot(Walk(halves, 64), row), "a store is not converted"
    assert not sees_slot(Walk(halves, 32, live=(64, 128)), row), "neither side starts at lane 0"


def test_a_load_of_one_run_sees_a_slot_of_rows_that_end_before_the_lanes():
    """XLA's reshape of GroupNorm's f32[32,40] to a tensor of every channel."""
    at, walk = scratchpad_layout((32, 40), (40, 1), 128), Walk([(1280, 1)], turns=True)
    assert sees_slot(walk, at) and not sees_slot(walk, at, whole=True)
    assert not sees_slot(walk._replace(turns=False), at), "a store"
    assert not sees_slot(walk._replace(offset=40), at), "it starts in a later row"
    more, flat = scratchpad_layout((256, 40), (40, 1), 128), Walk([(10240, 1)], turns=True)
    assert sees_slot(flat, more), "more rows than lanes: out of the whole tensor in memory order"
    assert not sees_slot(flat, more, whole=True) and not sees_slot(flat._replace(turns=False), more)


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

    def masked(inside, index, end):
        def make(graph, ops):
            limit = graph.call_method("constant", (ops, end, torch.int64))
            less = graph.call_method("lt", (ops, graph.call_module("get_index", (index,)), limit))
            return graph.call_module(inside, (less, 0.0))
        return block(make)

    body = SimpleNamespace(
        root_block=masked("masked_subblock1", "index0", 4096), subblocks={
            "masked_subblock1": masked("masked_subblock2", "index1", 448),
            "masked_subblock2": block(lambda graph, ops: graph.call_method(
                "load", (ops, "buf", graph.call_module("get_index", ("index2",)))))},
        indexing_exprs={"index0": row, "index1": column, "index2": 448 * row + column})
    bounds = _mask_bounds(body, "buf", "index2")
    assert bounds == {row: (-math.inf, 4096), column: (-math.inf, 448)}, bounds
    walk = _steps(body, body.indexing_exprs["index2"], {row: 4128, column: 512}, bounds)
    assert walk == Walk([(4096, 448), (512, 1)], 0, 0, (0, 448)), walk
    slot = scratchpad_layout([448, 4096], [1, 448], 128, True)
    assert sees_slot(walk, slot) and not sees_slot(walk._replace(axes=[(4128, 448), (512, 1)]), slot)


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


def test_an_operand_read_from_dram_has_the_lanes_of_its_assigned_order():
    """A dot's A, stored with its 2048 rows over the lanes, is counted so; in no assigned order, with its columns so."""
    slots = {"out": ([1536, 2048], [1, 1536], True)}
    sides = {"mk": ([("rows", False, True, True, False, False)], []), "mn": ([], []),
             "kn": ([("weights", True, True, True, True, False)], [])}
    graph = SimpleNamespace(
        get_dtype=lambda name: torch.bfloat16, get_numel=lambda name: 2048 * 12288,
        sizevars=SimpleNamespace(optimization_hint=lambda n: n), scheduler=SimpleNamespace(mutation_real_name={}))
    made = SimpleNamespace(
        read_writes=SimpleNamespace(writes=[]), is_template=lambda: False, is_reduction=lambda: False)
    walks = [("rows", Walk([(2048, 1536), (1536, 1)]))]
    for assigned, lanes in ((True, "mk"), (False, "kk")):
        slots["rows"] = [1536, 2048], [1, 1536], assigned
        slots["weights"] = [1536, 12288], [12288, 1], False
        with V.set_graph_handler(graph), mock.patch.multiple(
                memory_space_assignment, template_sides=lambda *_: (sides, [("out", True)]),
                _kernel_walks=lambda *_: iter(walks), shape_in=lambda name, on_chip: slots[name]):
            assert matmul_of(None, 2048, 12288, 1536, nodes=[made]).lanes[:2] == lanes


def test_a_slice_or_pad_alone_takes_the_window_of_an_unfused_instruction():
    """XLA leaves it unfused, at 128 chunks a trip whichever side is padded. A reshape of the part it makes fuses with it,
    at a fusion's 1,024, where it only adds dimensions of size 1, not where it splits or merges them, as in SDXL's
    resnet_320, whose padded channels are cut into groups."""
    pad, found = torch.nn.functional.pad, []
    real = reduction_window._fusion

    def record(nodes, axes):
        out = real(nodes, axes)
        parts = {torch.ops.aten.constant_pad_nd.default, torch.ops.aten.slice.Tensor}
        if out and parts & {fx.target for n in nodes for fx in n.node.get_origins()}:  # not a layout copy of the input
            found.append(out[0].most)
        return out

    x = torch.randn(4, 1032, 2048, generator=torch.Generator().manual_seed(0), dtype=torch.bfloat16)
    y = torch.randn(320, 128, 1, 128, generator=torch.Generator().manual_seed(0), dtype=torch.bfloat16)
    for fn, arg, most in [
            (lambda a: a[:, :1024].contiguous(), x, 128), (lambda a: pad(a, (0, 0, 8, 0)), x, 128),
            (lambda a: pad(a, (0, 0, 0, 8)), x, 128), (lambda a: a[:, :1024].contiguous().view(4, 1024, 1, 2048), x, 1024),
            (lambda a: pad(a, (0, 0, 8, 0)).view(1, 4, 1040, 2048), x, 1024),
            (lambda a: a[:, :1024].contiguous().view(4, 2048, 1024), x, 128),
            (lambda a: pad(a, (0, 0, 8, 0)).view(4, 8, 130, 2048), x, 128),
            (lambda a: pad(a, (1, 7)).view(320, 128, 1, 8, 17), y, 128)]:
        found.clear()
        with mock.patch.object(reduction_window, "_fusion", record):
            _, got = _specs_of(fn, arg)
        assert found and found[0] == most, (most, found)
        torch.testing.assert_close(got, fn(arg), rtol=0, atol=0)


def test_a_gather_steps_by_the_rows_of_xlas_trip():
    """XLA's rows a trip are no power of two for 1,920 of them: 384, 5 trips."""
    from pytorchsim.frontend.inductor import gather_window

    features = SimpleNamespace(scheduler_nodes=lambda: [None])
    with mock.patch.object(gather_window, "_picked", lambda *a: [("table", 4096, ["x"])]), \
            mock.patch.object(gather_window, "loops", lambda node: [SimpleNamespace(rows=384, outer=1920)]):
        assert gather_window.plans(features, {"x": 1920, "y": 4096})[0] == {"x": 384, "y": 4096}


def test_a_sum_over_the_rows_of_a_square_product_keeps_its_columns():
    """Both dimensions have 1,024 elements, so their count does not say which is left."""
    from pytorchsim.frontend.inductor import matmul_window

    g = torch.Generator().manual_seed(0)
    x, w = (torch.randn(1024, 1024, generator=g, dtype=torch.bfloat16) for _ in range(2))
    for dim, left in ((0, "n"), (1, "m")):
        seen, real = [], matmul_window.Matmul.window

        def record(self, *args, **kwargs):
            seen.extend(d for d, _ in self.reduced)
            return real(self, *args, **kwargs)

        with mock.patch.object(matmul_window.Matmul, "window", record):
            _, got = _specs_of(lambda x, w: (x @ w).sum(dim), x, w)
        assert seen and set(seen) == {left}, (dim, seen)
        torch.testing.assert_close(got.float(), (x.float() @ w.float()).sum(dim), rtol=5e-2, atol=16)


def _specs_of(fn, *args):
    """The spec of each kernel of `fn` compiled for npu:0, and its result."""
    specs, real = [], backend_options.backend_options

    def record(*args, **kwargs):
        options = real(*args, **kwargs)
        if V.graph.scheduler is not None:
            specs.append(json.loads(options["pytorchsim_spec"]))
        return options

    torch._dynamo.reset()
    with mock.patch.object(kernel, "backend_options", record), \
            mock.patch.object(backend_options, "backend_options", record), \
            inductor_config.patch(force_disable_caches=True):
        return specs, tree_map(torch.Tensor.cpu, torch.compile(fn, dynamic=False)(*[t.to("npu:0") for t in args]))


def test_a_part_joined_and_padded_keeps_its_rows_over_the_lanes():
    """Its readers join it with the rest: all rows with 32 more, and the last 127, which start off lane 0."""
    def fn(x, w, y, more):
        q = (x @ w).view(1, 512, 1, 512)
        q = q * q.float().pow(2).mean(-1, keepdim=True).rsqrt().to(q.dtype)
        rest = q[..., 448:].float().mul(y).to(q.dtype)
        joined = torch.cat((q[..., :448].transpose(1, 2), rest.transpose(1, 2)), -1)
        padded = torch.cat((joined, more), 2).unsqueeze(2) * 2
        return torch.cat((padded.flatten(), joined[:, :, -127:].flatten()))

    g = torch.Generator().manual_seed(0)
    tensors = [torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in (
        (512, 256), (256, 512), (1, 512, 1, 64), (1, 1, 32, 512))]
    specs, got = _specs_of(fn, *tensors)
    torch.testing.assert_close(got, fn(*tensors), rtol=5e-2, atol=5e-2)
    part = [(a["sizes"], a["strides"]) for s in specs for a in s["args"]
            if a["memory"] == "scratchpad" and a["shape"] == [512 * 448]]
    assert part and all(slot == ([448, 512], [1, 448]) for slot in part), part


def test_a_slice_that_fills_the_tiles_of_its_source_is_no_kernel():
    """The first 448 of 512 columns, both 4 tiles of 128, are read where they lie; the first 384 are copied."""
    def fn(x, w, y, columns):
        q = (x @ w).view(1, 64, 1, 512)
        q = q * q.float().pow(2).mean(-1, keepdim=True).rsqrt().to(q.dtype)
        return torch.cat((q[..., :columns], q[..., columns:].float().mul(y[..., columns:]).to(q.dtype)), -1)

    g = torch.Generator().manual_seed(0)
    tensors = [torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((64, 256), (256, 512), (1, 64, 1, 512))]
    for columns, copied in ((448, False), (384, True)):
        specs, got = _specs_of(functools.partial(fn, columns=columns), *tensors)
        torch.testing.assert_close(got, fn(*tensors, columns), rtol=5e-2, atol=5e-2)
        written = [a["shape"] for s in specs for a in s["args"] if a["role"] == "out"]
        assert ([64 * columns] in written) == copied, (columns, written)


def test_the_last_row_of_each_head_is_copied_only_where_its_tiles_differ():
    """A row of 128 elements a head lies as one tile of the heads does; one of 512 is four chunks, and is turned."""
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]
    for columns, copied in ((128, 0), (512, 1)):
        with FakeTensorMode():
            graph = make_fx(lambda x, w: torch.bmm(x, w).transpose(0, 1)[-1:].reshape(1, 4, -1)[..., :columns])(
                torch.empty(4, 1024, 64), torch.empty(4, 64, 2 * columns)).graph
        layouts.assign_layouts(graph)
        made = [n for n in graph.nodes if n.target is torch.ops.aten.clone.default and n.meta["val"].numel() == 4 * columns]
        assert len(made) == copied, (columns, list(graph.nodes))


def test_what_is_returned_twice_is_made_once_and_copied():
    """As the states of V4's two caches at the same places: one gather, and a copy of what it writes."""
    def fn(x, rows):
        x = x * 2
        return x[:, rows], x[:, rows], x.sum(-1)

    g = torch.Generator().manual_seed(0)
    args = [torch.randn(1, 128, 512, generator=g, dtype=torch.bfloat16), torch.arange(1, 128)]
    specs, got = _specs_of(fn, *args)
    torch.testing.assert_close(got, fn(*args), rtol=5e-2, atol=5e-2)
    makers = {json.dumps([(a["role"], a["shape"]) for a in s["args"]]) for s in specs
              if [127 * 512] in [a["shape"] for a in s["args"] if a["role"] == "out"]}
    assert len(makers) == 2 and any(m.count("[65024]") == 2 for m in makers), makers


def test_a_join_that_is_a_result_is_written_once():
    """It is joined again behind a unit dimension, for a join: both read its operands, each made in one buffer."""
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]
    real, marked = layouts._carry_out_reshapes, []

    def record(graph):
        carried = real(graph)
        marked.extend(["inductor_realize_to_strides" in x.meta for x in n.args[0]]
                      for n in graph.nodes if n.target is torch.ops.aten.cat.default)
        return carried

    def fn(x, y, z):
        joined = torch.cat((x * 2, y.exp()), 0)
        return joined, torch.cat((joined.unsqueeze(0), z), 1)

    g = torch.Generator().manual_seed(0)
    args = [torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((1024, 512), (32, 512), (1, 8, 512))]
    with mock.patch.object(layouts, "_carry_out_reshapes", record):
        specs, got = _specs_of(fn, *args)
    torch.testing.assert_close(got, fn(*args), rtol=5e-2, atol=5e-2)
    assert [True, True] in marked, marked
    written = [[a["shape"] for a in s["args"] if a["role"] == "out"] for s in specs]
    assert written and all(len(shapes) == 1 for shapes in written), written


def test_a_compiled_chain_states_its_memories():
    g = torch.Generator().manual_seed(0)
    x, w1, w2 = (torch.randn(128, 128, generator=g, dtype=torch.bfloat16) for _ in range(3))
    specs, got = _specs_of(lambda x, w1, w2: torch.relu(x @ w1).t() @ w2, x, w1, w2)
    want = (torch.relu(x.float() @ w1.float()).bfloat16().float().t() @ w2.float()).bfloat16()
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
        _specs_of(lambda x, y, w: x.transpose(0, 1).reshape(128, -1) @ w + y, x, y, w)
    assert others == [set()], others


def test_the_table_of_a_gather_xla_loops_over_is_copied_to_the_scratchpad_first():
    def fn(table, at, mask):
        return torch.where(mask[:, None], table[at], 0)

    g = torch.Generator().manual_seed(0)
    table = torch.randn(1024, 1024, generator=g, dtype=torch.bfloat16)
    at, mask = torch.randint(1024, (1 << 14,), generator=g), torch.rand(1 << 14, generator=g) < 0.5
    specs, got = _specs_of(fn, table, at, mask)
    assert torch.equal(got, fn(table, at, mask))
    uses = [{a["role"]: a["memory"] for a in s["args"] if a["shape"] == [1 << 20]} for s in specs]
    assert {"in": "dram", "out": "scratchpad"} in uses and {"in": "scratchpad"} in uses, uses


def test_what_is_copied_for_a_loop_over_a_gather_is_made_in_dram():
    """Also where the copy alone reads it."""
    def fn(x, at, mask):
        return torch.where(mask[:, None], (x.sum(0) * 2)[at], 0)

    g = torch.Generator().manual_seed(0)
    x = torch.randint(-8, 8, (2, 1024, 1024), generator=g).to(torch.bfloat16)
    at, mask = torch.randint(1024, (1 << 14,), generator=g), torch.rand(1 << 14, generator=g) < 0.5
    specs, got = _specs_of(fn, x, at, mask)
    assert torch.equal(got, fn(x, at, mask))
    uses = [{a["role"]: a["memory"] for a in s["args"] if a["shape"] in ([1 << 20], [1024, 1024])} for s in specs]
    assert any(u.get("out") == "dram" for u in uses) and {"in": "scratchpad"} in uses, uses


def test_the_mask_of_a_gather_xla_loops_over_is_copied_from_the_kernel_that_makes_it():
    """Its sum reads the mask too, so a kernel of its own, not the loop, makes it."""
    def fn(table, at, score):
        mask = score >= 0
        return torch.where(mask[:, None], table[at], 0) + mask.sum()

    g = torch.Generator().manual_seed(0)
    table = torch.randn(1024, 1024, generator=g, dtype=torch.bfloat16)
    at, score = torch.randint(1024, (1 << 14,), generator=g), torch.randn(1 << 14, generator=g)
    specs, got = _specs_of(fn, table, at, score)
    assert torch.equal(got, fn(table, at, score))
    uses = [{(a["role"], a["dtype"]) for a in s["args"]
             if a["shape"] == [1 << 14] and a["dtype"] in ("bool", "float32")} for s in specs]
    copied = {("in", "bool"), ("out", "bool")} in uses  # made in DRAM, so the copy has a place of its own
    assert copied and all(("out", "bool") in u for u in uses if ("in", "float32") in u), uses


def test_a_loop_over_a_gather_ends_before_what_repeats_its_result():
    """The scales are read behind the loop, so no kernel copies them for it."""
    def fn(table, at, mask, scales):
        return torch.where(mask[:, None], table[at], 0)[:, None] * scales[:, None]

    g = torch.Generator().manual_seed(0)
    table = torch.randn(1024, 1024, generator=g, dtype=torch.bfloat16)
    at, mask = torch.randint(1024, (1 << 14,), generator=g), torch.rand(1 << 14, generator=g) < 0.5
    scales = torch.tensor([0.5, 2.0], dtype=torch.bfloat16)
    specs, got = _specs_of(fn, table, at, mask, scales)
    assert torch.equal(got, fn(table, at, mask, scales))
    shapes = [[a["shape"] for a in s["args"]] for s in specs]
    assert any([2] in s for s in shapes) and not any(all(x == [2] for x in s) for s in shapes), shapes


def test_a_loop_over_a_gather_copies_what_it_makes_to_the_layout_its_reader_wants():
    """The sum and what a dot lays out column by column are added in the loop's kernel, which writes its result's rows."""
    def fn(table, at, x, w):
        y = x @ w
        return y * y.float().pow(2).mean(-1, keepdim=True).rsqrt().to(y.dtype), y + table[at].view(4096, 8, 2048).sum(1)

    g = torch.Generator().manual_seed(0)
    table, x, w = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((4096, 2048), (4096, 512), (512, 2048)))
    at = torch.randint(4096, (4096 * 8,), generator=g)
    specs, got = _specs_of(fn, table, at, x, w)
    for a, b in zip(got, fn(table, at, x, w)):
        torch.testing.assert_close(a, b, rtol=5e-2, atol=1)
    reads = [[a["shape"] for a in s["args"] if a["role"] != "out"] for s in specs]
    looped = [shapes for shapes in reads if [4096 * 8] in shapes]
    assert any([4096 * 2048] in shapes and len(shapes) >= 3 for shapes in looped), reads


def test_an_output_takes_no_input_s_place_in_a_slot_laid_out_otherwise():
    def fn(x, w, v):
        q = (x @ w).view(128, 4, 128)
        return torch.bmm(q * q.float().pow(2).mean(-1, keepdim=True).rsqrt().to(q.dtype), v)

    g = torch.Generator().manual_seed(0)
    x, w, v = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((128, 256), (256, 512), (128, 128, 128)))
    specs, got = _specs_of(fn, x, w, v)
    torch.testing.assert_close(got, fn(x, w, v), rtol=5e-2, atol=5e-1)
    read = [a["memory"] for s in specs for a in s["args"] if a["shape"] == [128 * 512] and a["role"] == "in"]
    assert read and set(read) == {"scratchpad"}, read


def test_an_output_read_by_its_columns_takes_no_input_s_place_in_a_slot_laid_out_otherwise():
    def fn(x, w):
        q = (x @ w).view(64, 512)
        q = (q * q.float().pow(2).mean(-1, keepdim=True).rsqrt().to(q.dtype)).view(64, 256, 2)
        a, b = q[:, :32, 0], q[:, :32, 1]
        return torch.stack((-b, a), -1).flatten(-2) @ torch.eye(64, dtype=q.dtype, device=q.device)

    g = torch.Generator().manual_seed(0)
    x, w = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((1, 64), (64, 1 << 15)))
    specs, got = _specs_of(fn, x, w)
    torch.testing.assert_close(got, fn(x, w), rtol=5e-2, atol=1e-1)
    held = [(a["role"], (a["memory"], a["sizes"], a["strides"])) for s in specs for a in s["args"]
            if a["shape"] == [1 << 15]]
    written = [slot for role, slot in held if role == "out"]
    assert all(slot in written for role, slot in held if role == "inout"), f"in place of another slot: {held}"
    assert held and {memory for _, (memory, *_) in held} == {"scratchpad"}, held


def test_rows_written_at_an_index_stay_on_chip():
    def fn(x, w, at, v):
        k = (x @ w).view(1, 128, 4, 128).transpose(1, 2)
        k = torch.zeros(1, 4, 128, 128, dtype=x.dtype, device=x.device).index_copy(2, at, k)
        return torch.bmm(k.view(4, 128, 128), v)

    g = torch.Generator().manual_seed(0)
    x, w, v = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((128, 256), (256, 512), (4, 128, 128)))
    at = torch.randperm(128, generator=g)
    specs, got = _specs_of(fn, x, w, at, v)
    torch.testing.assert_close(got, fn(x, w, at, v), rtol=5e-2, atol=5e-1)
    between = [[a["memory"] for a in s["args"] if a["shape"] == [128 * 512]] for s in specs[1:]]
    assert all(memory == "scratchpad" for memories in between[:-1] for memory in memories) and any(between), between
    rows = [a["sizes"] for s in specs for a in s["args"] if a["role"] == "inout" and a["shape"] == [128 * 512]]
    assert rows and all(sizes[0] == 128 for sizes in rows), f"the indexed dimension outermost: {rows}"


def test_an_input_copied_to_be_written_in_place_is_copied_first():
    """A run of the cache is written, so its copy keeps the layout and comes first; with several heads it changes it."""
    def fn(x, w, at, cache, v):
        k = (torch.relu(x @ w) @ v).view(1, 1, cache.shape[1], cache.shape[3]).transpose(1, 2)
        return cache.index_copy(2, at, k).sum(-1)

    g = torch.Generator().manual_seed(0)
    x, w, v = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((1, 256), (256, 512), (512, 512)))
    for heads in (1, 4):
        cache = torch.randn(1, heads, 256, 512 // heads, generator=g, dtype=torch.bfloat16)
        args = (x, w, torch.tensor([7]), cache, v)
        specs, got = _specs_of(fn, *args)
        torch.testing.assert_close(got, fn(*args), rtol=5e-2, atol=5e-1)
        first = [a["role"] for a in specs[0]["args"] if a["shape"] == [256 * 512]]
        assert (first == ["out", "in"] or first == ["in", "out"]) == (heads == 1), (heads, first)


def test_the_products_an_attention_reads_lie_row_by_row():
    def fn(x, wq, wk, at, scale):
        q, k = ((x @ w).view(1, 256, 4, 128) for w in (wq, wk))
        q = q * q.float().pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt().to(q.dtype) * scale
        k = torch.zeros(1, 4, 256, 128, dtype=x.dtype, device=x.device).index_copy(2, at, k.transpose(1, 2))
        return torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k, k, is_causal=True)

    g = torch.Generator().manual_seed(0)
    x, wq, wk, scale = (torch.randn(*n, generator=g, dtype=torch.bfloat16) / 8 for n in (
        (256, 128), (128, 512), (128, 512), (128,)))
    at = torch.arange(256)
    specs, got = _specs_of(fn, x, wq, wk, at, scale)
    torch.testing.assert_close(got, fn(x, wq, wk, at, scale), rtol=5e-2, atol=5e-2)
    products = [a for s in specs for a in s["args"] if a["role"] == "out" and a["shape"] == [256 * 512]
                and len(a["sizes"]) == 2]
    assert products and all(a["sizes"] == [256, 512] for a in products), products


def test_an_attention_over_all_tokens_has_its_operands_written_in_its_order():
    def scaled(x, w, scale, k):
        q = ((x @ w).view(1, 256, 4, 128) * scale).transpose(1, 2)
        return torch.nn.functional.scaled_dot_product_attention(q, k, k)

    def joined(x, w, scale, k):
        v = torch.cat([(part @ w).view(1, 128, 4, 128) for part in x.split(128)], 1).transpose(1, 2)
        return torch.nn.functional.scaled_dot_product_attention(k, k, v)

    g = torch.Generator().manual_seed(0)
    args = [torch.randn(*n, generator=g, dtype=torch.bfloat16) / 8 for n in (
        (256, 128), (128, 512), (128,), (1, 4, 256, 128))]
    for fn in (scaled, joined):
        specs, got = _specs_of(fn, *args)
        torch.testing.assert_close(got, fn(*args), rtol=5e-2, atol=5e-2)
        made = [(a["sizes"], a["strides"]) for s in specs for a in s["args"] if a["role"] == "out"]
        assert ([4, 256, 128], [256 * 128, 128, 1]) in made, f"{fn.__name__}: the tokens of a head apart: {made}"


def test_the_query_of_an_attention_lies_a_head_s_tokens_in_a_run():
    def fn(x, w, k, cos, sin):
        q = (x @ w).view(1, 256, 4, 128).transpose(1, 2)
        q = q * cos + torch.cat((-q[..., 64:], q[..., :64]), -1) * sin
        return torch.nn.functional.scaled_dot_product_attention(q, k, k, is_causal=True)

    g = torch.Generator().manual_seed(0)
    args = [torch.randn(*n, generator=g, dtype=torch.bfloat16) / 8 for n in (
        (256, 128), (128, 512), (1, 4, 256, 128), (256, 128), (256, 128))]
    specs, got = _specs_of(fn, *args)
    torch.testing.assert_close(got, fn(*args), rtol=5e-2, atol=5e-2)
    slots = [a["strides"] for s in specs for a in s["args"] if a["memory"] == "scratchpad" and a["shape"] == [256 * 512]]
    assert slots and all(strides[1:] != [128, 512, 1] for strides in slots), f"the heads beside the lanes: {slots}"


def _product_of_a_norm(specs, norms, size):
    """The argument the first kernel that reads `norms` elements writes its `size` elements to."""
    return next(a for s in specs if any(a["role"] == "in" and a["shape"] == [norms] for a in s["args"])
                for a in s["args"] if a["role"] in ("out", "inout") and a["shape"] == [size])


def test_a_product_of_a_norm_lies_a_head_apart():
    def fn(x, w, v):
        q = (x @ w).view(1, 128, 4, 128)
        q = (q * q.float().pow(2).mean(-1, keepdim=True).rsqrt().to(q.dtype)).transpose(1, 2)
        q = q + torch.cat((-q[..., 64:], q[..., :64]), -1)
        return torch.bmm(q.reshape(4, 128, 128), v)

    g = torch.Generator().manual_seed(0)
    x, w, v = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((128, 256), (256, 512), (4, 128, 128)))
    specs, got = _specs_of(fn, x, w, v)
    torch.testing.assert_close(got, fn(x, w, v), rtol=5e-2, atol=5e-1)
    product = _product_of_a_norm(specs, 128 * 4, 128 * 512)
    assert product["sizes"] == [4, 128, 128] and product["memory"] == "scratchpad", product


def test_a_product_of_a_norm_sliced_behind_a_transpose_lies_a_head_apart():
    def fn(x, w, v):
        q = (x @ w).view(1, 128, 4, 128)
        q = (q * q.float().pow(2).mean(-1, keepdim=True).rsqrt().to(q.dtype)).transpose(1, 2)
        return torch.bmm(torch.cat((-q[..., 64:], q[..., :64]), -1).view(4, 128, 128), v)

    g = torch.Generator().manual_seed(0)
    x, w, v = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((128, 256), (256, 512), (4, 128, 128)))
    specs, got = _specs_of(fn, x, w, v)
    torch.testing.assert_close(got, fn(x, w, v), rtol=5e-2, atol=5e-1)
    product = _product_of_a_norm(specs, 128 * 4, 128 * 512)
    assert product["sizes"] == [4, 128, 128] and product["memory"] == "scratchpad", product


def test_parts_split_behind_a_transpose_are_laid_out_apart():
    """The keys and the values are read where the dot wrote them, in the one kernel that makes both dots, as XLA does.
    It has the rows of the queries, an input, over the lanes too: bf16[4,256,64]{1,2,0} in the compiled program."""
    def fn(x, w, q):
        k, v = (x.view(256, 256) @ w).view(256, 4, 192).transpose(0, 1).split([64, 128], -1)
        return torch.bmm(torch.bmm(q, k.transpose(1, 2)), v)

    g = torch.Generator().manual_seed(0)
    x, w, q = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((1, 256, 256), (256, 768), (4, 256, 64)))
    specs, got = _specs_of(fn, x, w, q)
    want = fn(x.float(), w.float(), q.float())
    torch.testing.assert_close(got.float(), want, rtol=0, atol=1e-2 * want.abs().max().item())
    read = [[a["sizes"] for a in s["args"] if a["role"] == "in"] for s in specs]
    assert [[4, 64, 256], [4, 192, 256]] in read, f"both parts read where the dot wrote them: {read}"


def test_rows_read_at_an_index_are_read_on_chip():
    g = torch.Generator().manual_seed(0)
    x, w = (torch.randint(-1, 2, n, generator=g).bfloat16() for n in ((256, 128), (128, 512)))
    for fn, at in ((lambda x, w, at: (x @ w)[at], torch.randint(0, 256, (640,), generator=g)),
                   (lambda x, w, at: (x @ w)[at].sum(1), torch.randint(0, 256, (128, 5), generator=g))):
        specs, got = _specs_of(fn, x, w, at)
        torch.testing.assert_close(got, fn(x.float(), w.float(), at).bfloat16(), rtol=0, atol=0)
        rows = [a for s in specs for a in s["args"] if a["shape"] == [256 * 512]]
        assert {a["role"] for a in rows} == {"in", "out"} and all(a["memory"] == "scratchpad" for a in rows), specs


def test_elements_read_at_an_index_are_read_on_chip():
    g = torch.Generator().manual_seed(0)
    for n, picked in ((6, 6), (8, 8), (10, 10), (10, 16), (128, 128), (128, 8), (256, 200)):
        x, w = (torch.randint(-4, 5, shape, generator=g).bfloat16() for shape in ((1, 64), (64, n)))
        at = torch.randint(-n, n, (picked,), generator=g)
        for fn in (lambda x, w, at: (x @ w).view(-1)[at], lambda x, w, at: (x @ w).view(-1)[at].sum(0, keepdim=True)):
            specs, got = _specs_of(fn, x, w, at)
            torch.testing.assert_close(got, fn(x.float(), w.float(), at).bfloat16(), rtol=1e-2, atol=0)
            read = {a["memory"] for s in specs for a in s["args"] if a["dtype"] == "bfloat16" and a["shape"] == [n]
                    and a["role"] == "in"}
            assert read == {"scratchpad"}, (n, picked, specs)


def test_the_places_of_a_row_wise_gather_lie_as_its_index_does():
    """The rows' numbers and the pairs of row and column have the layout of the index, a sort's or a topk's."""
    n, m = 2048, 256
    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(n, 64, generator=g), torch.randn(64, m, generator=g)
    for k, pick in ((8, lambda y: y.argsort(-1, descending=True)[:, :8]), (6, lambda y: y.topk(6)[1])):
        def fn(x, w):
            y = (x @ w).sigmoid()
            return y.gather(1, pick(y)).sum(-1)

        specs, got = _specs_of(fn, x, w)
        torch.testing.assert_close(got, fn(x, w), rtol=5e-2, atol=5e-2)
        pairs = [s["args"] for s in specs if [2 * n * k] in [a["shape"] for a in s["args"] if a["role"] == "out"]]
        held = [{(*a["sizes"][-2:], *a["strides"][-2:]) for a in args} for args in pairs]
        assert pairs and all(len(layouts) == 1 for layouts in held), held


def test_a_gather_of_single_elements_the_sparse_cores_make_is_in_dram():
    """By more than 1024 indices, and fewer than twice the elements picked from; no rows, and no kernel of an index."""
    from pytorchsim.frontend.decomposition.gather_rows import PICK
    from pytorchsim.frontend.inductor.memory_space_assignment import _is_offloaded_gather as is_offloaded

    def gathers(size, picked, target=torch.ops.aten.index.Tensor, loads=(1,)):
        graph = torch.fx.Graph()
        x, at = graph.placeholder("x"), graph.placeholder("at")
        args = {torch.ops.aten.index.Tensor: (x, [at]), torch.ops.aten.gather.default: (x, 1, at), PICK: (x, at)}
        n = graph.call_function(target, args[target])
        for node, shape in ((x, size), (at, picked), (n, (*picked, *size[1:]) if len(picked) < 2 else picked)):
            node.meta["val"] = torch.empty(shape, device="meta")
        return is_offloaded(SimpleNamespace(node=SimpleNamespace(get_origins=lambda: [n]),
                                            _body=SimpleNamespace(indirect_vars=loads)))

    for size, picked, offloaded in ((8192, 1024, False), (8192, 1025, True), (4096, 8191, True), (4096, 8192, False)):
        assert gathers((size,), (picked,)) == offloaded, (size, picked)
    assert gathers((1024, 384), (1024, 8), torch.ops.aten.gather.default)
    assert gathers((1024, 384), (1024, 8), PICK) and not gathers((1024, 384), (1024, 1), PICK)
    assert not gathers((8192, 2), (8192,)) and not gathers((8192,), (8192,), loads=())


def test_a_result_read_and_written_by_its_columns_stays_on_chip():
    def solve(x, w):
        m = (x @ w).view(8, 16, 64).float()
        for i in range(1, 4):
            row = m[:, i, :i].clone()
            m[:, i, :i] = row + (row.unsqueeze(-1) * m[:, :i, :i].clone()).sum(-2)
        return m * 2

    g = torch.Generator().manual_seed(0)
    x, w = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in ((128, 8), (8, 64)))
    for fn in (solve, lambda x, w: (x @ w).slice_scatter((x @ w)[:, :1] * 2, 1, 0, 1) + 1,
               lambda x, w: (lambda m: m.float() + (m[:, 0].float() * m[:, -1]).view(-1, 1).exp().log())(x @ w)):
        specs, got = _specs_of(fn, x, w)
        torch.testing.assert_close(got.float(), fn(x, w).float(), rtol=1e-4, atol=1e-4)
        read = [a["memory"] for s in specs for a in s["args"] if a["role"] != "out" and a["shape"] == [128 * 64]]
        assert read and set(read) == {"scratchpad"}, specs


def test_a_part_written_loops_past_its_end_and_writes_nothing_there():
    """XLA's loop over a part of a dimension has one chunk more, for a start inside a chunk; one element has none."""
    def fn(x, w, start, n):
        m = (x @ w).view(8, 16, 1, 64).float()
        row = m[:, :, :1].clone()
        part = row[..., start:start + n]
        row[..., start:start + n] = part + (row.transpose(-1, -2) * part).sum(-2, keepdim=True)
        return row * 2

    plans, real = [], reduction_window.plan

    def record(*args):
        plans.append(real(*args))
        return plans[-1]

    g = torch.Generator().manual_seed(0)
    x, w = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in ((128, 8), (8, 64)))
    for start, n in ((0, 7), (9, 7), (0, 31), (57, 7), (0, 1), (5, 1)):
        plans.clear()
        with mock.patch.object(reduction_window, "plan", record):
            _, got = _specs_of(lambda x, w: fn(x, w, start, n), x, w)
        torch.testing.assert_close(got, fn(x, w, start, n), rtol=1e-4, atol=1e-4)
        past = [tuple(plan[2].values()) for plan in plans if plan and plan[2]]
        assert past == ([((128, 128),)] if n > 1 else []), (start, n, plans)


def test_a_sum_of_two_dots_is_written_into_a_part_in_the_kernel_that_scales_an_operand():
    """XLA fuses the sum and the dynamic-update-slice into one of the dots; the first write fills the rest too."""
    def fn(q, g, s, m, v):
        out = torch.zeros(4, 3, 64, 128, device=q.device)
        for i in range(3):
            out[:, i] = (q[:, i] * g[:, i, :, None]) @ s + m[:, i] @ v[:, i]
        return out

    gen = torch.Generator().manual_seed(0)
    args = [torch.randint(-2, 3, shape, generator=gen).float() for shape in (
        (4, 3, 64, 128), (4, 3, 64), (4, 128, 128), (4, 3, 64, 64), (4, 3, 64, 128))]
    specs, got = _specs_of(fn, *args)
    torch.testing.assert_close(got, fn(*args), rtol=1e-4, atol=1e-4)
    roles = [[a["role"] for a in s["args"]] for s in specs]
    assert sum("inout" in r for r in roles) == 2 and all(len(r) == 5 for r in roles if "inout" in r), roles


def test_a_result_read_one_element_later_is_read_on_chip():
    fn = lambda x, w: torch.nn.functional.pad((x @ w).view(-1), (1, 0))[:-1]
    g = torch.Generator().manual_seed(0)
    for n in (8, 128, 512):
        x, w = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in ((1, 64), (64, n)))
        specs, got = _specs_of(fn, x, w)
        torch.testing.assert_close(got, fn(x.float(), w.float()).bfloat16(), rtol=0, atol=0)
        read = [a["memory"] for s in specs for a in s["args"] if a["role"] == "in" and a["shape"] == [n]]
        assert read and set(read) == {"scratchpad"}, (n, specs)


def test_a_result_read_by_what_a_dot_computes_its_operand_of_keeps_its_rows():
    fn = lambda x, w1, w2, w3: (torch.nn.functional.silu(x @ w1) * (x @ w2)) @ w3
    g = torch.Generator().manual_seed(0)
    x, w1, w2, w3 = (torch.randn(*n, generator=g, dtype=torch.bfloat16) / 8 for n in (
        (256, 128), (128, 384), (128, 384), (384, 128)))
    specs, got = _specs_of(fn, x, w1, w2, w3)
    torch.testing.assert_close(got, fn(x, w1, w2, w3), rtol=5e-2, atol=5e-1)
    slots = [a["sizes"] for s in specs for a in s["args"] if a["shape"] == [256 * 384] and a["memory"] == "scratchpad"]
    assert slots and all(sizes[-1] == 384 for sizes in slots), slots


def test_a_transpose_flattened_into_an_mm_prologue_keeps_its_values():
    fn = lambda x, y, w: torch.bmm(x, y).transpose(0, 1).reshape(128, -1) @ w.T
    g = torch.Generator().manual_seed(0)
    x, y, w = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in
               [(8, 128, 128), (8, 128, 256), (2304, 2048)])
    _, got = _specs_of(fn, x, y, w)
    torch.testing.assert_close(got, fn(x.float(), y.float(), w.float()).bfloat16(), rtol=0, atol=0)


def test_parts_joined_along_a_new_dimension_are_copied_into_its_tiles_first():
    """The halves of a rotation, made in one kernel, each lie by a unit dimension in the tiles of their join."""
    def fn(x, w, turned):
        q = (x @ w).view(1, 32, 8, 64)
        q = q * q.float().pow(2).mean(-1, keepdim=True).rsqrt().to(q.dtype)
        q = q.transpose(1, 2) if turned else q
        return torch.stack((-q[..., 1::2], q[..., 0::2]), -1).flatten(-2) * 2

    told = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]._Told
    g = torch.Generator().manual_seed(0)
    x, w = (torch.randn(*shape, generator=g, dtype=torch.bfloat16) for shape in ((32, 64), (64, 512)))
    for turned in (False, True):
        specs, got = _specs_of(lambda x, w: fn(x, w, turned), x, w)
        torch.testing.assert_close(got, fn(x, w, turned), rtol=5e-2, atol=5e-2)
        with mock.patch.object(told, "tiled_apart", lambda *_: None):
            kept, got = _specs_of(lambda x, w: fn(x, w, turned), x, w)
        torch.testing.assert_close(got, fn(x, w, turned), rtol=5e-2, atol=5e-2)
        assert len(specs) > len(kept), (turned, len(specs), len(kept))


def test_what_is_written_into_a_part_is_told_as_it_is_computed():
    """As the blocks a solve writes one by one, whose layout is that of the dots that make them."""
    def fn(x, w):
        made = x.new_zeros(4, 4, 64, 128)
        for i in range(4):
            made[:, i] = (x[:, i] @ w).float() + 1
        return made.view(4, 256, 128) * 2

    told, seen = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]._Told, []
    real = told.__init__

    def record(self, graph):
        real(self, graph)
        seen.append(self)

    g = torch.Generator().manual_seed(0)
    tensors = [torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((4, 4, 64, 64), (4, 64, 128))]
    with mock.patch.object(told, "__init__", record):
        got = _specs_of(fn, *tensors)[1]
    torch.testing.assert_close(got, fn(*tensors), rtol=5e-2, atol=5e-2)
    (graph,) = seen
    written = [op.args[1] for op in graph.ops if op.part == "slice" and len(op.args) == 2]
    written += [op.args[0] for op in graph.ops if op.part == "pad"]
    for _ in range(4):
        written = [op.args[0] if op.kind in (graph.rules.RESHAPE, graph.rules.SAME) else op for op in written]
    assert [op.kind for op in written] == [graph.rules.DOT] * 4, written


def test_a_tensor_two_ops_repeat_alike_is_repeated_once():
    """As the cosines of a rotary embedding, which the queries and what an attention makes are both turned by."""
    def fn(x, y, c, w):
        c = c.float().cos()
        return ((x * c).bfloat16() @ w) + (((y * c).bfloat16() @ w) * c).bfloat16()

    told, seen = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]._Told, []
    real = told.__init__

    def record(self, graph):
        real(self, graph)
        seen.append(self)

    g = torch.Generator().manual_seed(0)
    tensors = [torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in (
        (8, 256, 64), (8, 256, 64), (256, 64), (64, 64))]
    with mock.patch.object(told, "__init__", record):
        got = _specs_of(fn, *tensors)[1]
    torch.testing.assert_close(got, fn(*tensors), rtol=5e-2, atol=5e-2)
    repeated = [[op for op in x.ops if op.kind == x.rules.BROADCAST and op.args] for x in seen]
    assert [len(ops) for ops in repeated] == [1] and len(repeated[0][0].users) == 3, repeated


def test_rows_a_tile_passes_keep_their_values():
    fn = lambda x, w1, w2: torch.relu(x @ w1) @ w2
    g = torch.Generator().manual_seed(0)
    for rows in (1, 24, 64, 100):
        x, w1, w2 = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in
                     [(rows, 128), (128, 64), (64, 128)])
        _, got = _specs_of(fn, x, w1, w2)
        torch.testing.assert_close(got, fn(x.float(), w1.float(), w2.float()).bfloat16(), rtol=0, atol=0,
                                   msg=lambda m: f"{rows} rows: {m}")


def test_a_graph_that_returns_a_none_beside_a_64_bit_tensor_compiles():
    """As a backward graph does for an input that takes no gradient."""
    x = torch.arange(256)
    on_npu = x.to("npu:0")
    with FakeTensorMode() as mode:
        fake = mode.from_tensor(on_npu)
        graph = make_fx(lambda x: (x * 3 + 1, None))(fake)
        with inductor_config.patch(force_disable_caches=True), torch.no_grad():
            compiled = compile_fx_inner(graph, [fake])
    got, none = compiled([on_npu])
    assert none is None and torch.equal(got.cpu(), x * 3 + 1), (got, none)


def test_a_ragged_dot_reads_its_weight_and_its_mask_before_its_rows():
    """As XLA's fusion, which has the rows, the ends and the zero of the groups behind what its dot reads itself."""
    x, w = torch.rand(128, 256, dtype=torch.bfloat16), torch.rand(8, 256, 128, dtype=torch.bfloat16) / 256
    found, real = [], kernel_order.xla_order
    with mock.patch.object(kernel_order, "xla_order", lambda steps, *a: found.append(steps) or real(steps, *a)):
        _specs_of(lambda *a: torch.nn.functional.grouped_mm(a[0], a[1], offs=a[2]), x, w, torch.arange(16, 129, 16).int())
    (read,), = ([step.before for step in steps if {0, 1} <= {*step.before}] for steps in found)
    assert (read[0], read[2]) == (1, 0), read


def test_an_online_softmax_reads_its_scores_before_its_values():
    """As the custom call of each v6e program that has one, also where the values are made, or given, ahead of them."""
    found, real = [], kernel_order.xla_order
    q, k = (torch.rand(1, 8, rows, 192, dtype=torch.bfloat16) for rows in (512, 1024))
    with mock.patch.object(kernel_order, "xla_order", lambda steps, *a: found.append(steps) or real(steps, *a)):
        _specs_of(lambda v, q, k: torch.nn.functional.scaled_dot_product_attention(q, k, v), k, q, k)
    scores, = (i for i, step in enumerate(found[0]) if {0, 1} <= {*step.before})
    read, = (step.before for step in found[0] if scores in step.before)
    assert read[0] == scores and len(read) > 1, found


def test_a_factor_converted_in_a_buffer_of_its_own_is_read_where_the_product_reads_it():
    """The bf16 scale of an fp32 norm, which Inductor converts apart from the product: between its other operands."""
    def norm(x, scale):
        x = x.float()
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * scale).bfloat16()

    found, real = [], kernel_order.xla_order
    with mock.patch.object(kernel_order, "xla_order", lambda steps, *a: found.append(steps) or real(steps, *a)):
        _specs_of(norm, torch.rand(24, 512, 128, dtype=torch.bfloat16), torch.rand(128, dtype=torch.bfloat16))
    (read,), = ([step.before for step in steps if len(step.before) == 3] for steps in found)
    assert read[0] == 0 and found[0][read[1]].before == (1,), read


def test_what_a_dot_computes_reads_in_the_order_it_is_fused():
    """An fp32 norm computed in each of two dots: the weight, x, the scale and then the root, which goes in later."""
    def dots(x, scale, a, b):
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + scale.float())
        y = y.bfloat16()
        return (y @ a).sum(-1) + (y @ b).sum(-1)

    def rand(*shape):
        return torch.rand(*shape, dtype=torch.bfloat16)

    found, real = [], kernel_order.xla_order
    with mock.patch.object(kernel_order, "xla_order", lambda steps, *a: found.append(steps) or real(steps, *a)):
        _specs_of(dots, rand(512, 2048), rand(2048), rand(2048, 1024), rand(2048, 1024))
    (reads,), = ([[step.before for step in steps if len(step.before) == 4]] for steps in found)
    assert sorted(read[:2] for read in reads) == [(2, 0), (3, 0)], reads
    assert all(found[0][read[2]].before == (1,) for read in reads), reads


def test_a_concatenation_a_dot_alone_reads_comes_behind_its_operands():
    """As XLA, which fuses it into the dot: the keys and the weights, then the parts of the query, the last first. The
    weights, which the loop before the reduction reads, are first where that loop goes into the reduction before the
    dot, as with 64 rows a head but not with 4."""
    def fn(a, b, k, w):
        return (torch.bmm(torch.cat((a, b), 0).transpose(0, 1), k).float().relu() * w).sum(1)

    for rows, first in ((64, "arg3_1"), (4, "arg2_1")):
        found, real = [], OperandOrder.of
        args = [torch.rand(*n, dtype=torch.bfloat16) for n in (
            (rows // 2, 64, 128), (rows // 2, 64, 128), (64, 128, 256))]
        with mock.patch.object(OperandOrder, "of", lambda *a: found.append(real(*a)) or found[-1]):
            args.append(torch.rand(64, rows, 1))
            _, got = _specs_of(fn, *args)
        torch.testing.assert_close(got, fn(*args), rtol=5e-2, atol=1e-1)
        read, = [names for names in found if len(names) == 4]
        assert (read[0], read[2:]) == (first, ["buf1", "buf0"]), found


def test_a_concatenation_as_large_as_what_it_meets_is_read_before_it():
    """XLA fuses it into the dot before the keys, a reshape, where it fills as many tiles, and before the reduction that
    reads the dot where it fills as many as the result: of 64 heads of 128 with 64, 128 and 256 keys."""
    def fn(a, b, k, w):
        heads = torch.cat((a[:, None], b[:, None]), -1).transpose(0, 1)
        return (torch.bmm(heads, k.transpose(1, 2)).float().relu() * w).sum(1)

    a, b, w = torch.rand(64, 64, dtype=torch.bfloat16), torch.rand(64, 64, dtype=torch.bfloat16), torch.rand(64, 1)
    for keys, expected in ((64, ["b", "a", "k", "w"]), (128, ["k", "b", "a", "w"]), (256, ["k", "w", "b", "a"])):
        found, real = [], OperandOrder.of
        args = (a, b, torch.rand(1, keys, 128, dtype=torch.bfloat16), w)
        with mock.patch.object(OperandOrder, "of", lambda *a: found.append(real(*a)) or found[-1]):
            _, got = _specs_of(fn, *args)
        torch.testing.assert_close(got, fn(*args), rtol=5e-2, atol=1e-1)
        read, = [names for names in found if len(names) == 4]
        names = {"arg0_1": "a", "arg1_1": "b", "buf0": "a", "buf1": "b", "arg2_1": "k", "arg3_1": "w"}
        assert [names[name] for name in read] == expected, (keys, found)


def test_a_kernel_reads_the_upper_half_of_64_bit_integers_first():
    """As each of the 160 in v6e's programs that read both."""
    found, real = [], OperandOrder.of

    def of(self, node):
        found.append([getattr(self.makers[name].node, "is_upper", None) for name in real(self, node) if name in self.makers])
        return real(self, node)

    at = torch.arange(2048) * 1000003
    with mock.patch.object(OperandOrder, "of", of):
        _, got = _specs_of(lambda at: at.float(), at)
    torch.testing.assert_close(got, at.float())
    assert [True, False] in found, found


def test_the_uses_of_a_64_bit_position_are_found():
    """Converted for the cosines, compared after one or each place is added, and the row an update writes, checked."""
    def angles(f, x, position):
        return (f * position.float()).cos().sum() + torch.where(x > position + 1, x, 0).sum()

    def ahead(x, position):
        return torch.where(position + torch.arange(4096, device=x.device)[None] > 9, x, 0).sum()

    def update(cache, position, row):
        return cache.index_copy(2, position + torch.arange(1, device=position.device), row)

    for fn, args, expected in (
            (angles, (torch.rand(1, 4096), torch.arange(4096)[None], torch.tensor([[7]])), {"float", "moved"}),
            (ahead, (torch.rand(1, 4096), torch.tensor([[7]])), {"sum", "itself"}),
            (update, (torch.rand(1, 8, 1024, 128), torch.tensor(7), torch.rand(1, 8, 1, 128)),
             {"index", "itself", "reshaped"})):
        found, real = [], kernel_order.with_numbers
        with mock.patch.object(kernel_order, "with_numbers", lambda *a: found.append(a[1]) or real(*a)):
            _, got = _specs_of(fn, *args)
        torch.testing.assert_close(got, fn(*args), rtol=1e-3, atol=1e-3)
        (readers,), = (numbers.values() for numbers in found if numbers)
        assert set().union(*readers.values()) == expected, readers


def _kernels_of(fn, *args):
    """Each loop kernel of `fn` compiled for npu:0, sorted: how many results it has, the elements of its arguments it
    reads from, and the ranks of its results. Checks the values."""
    found, real = [], Scheduler.codegen

    def codegen(self):
        for node in self.nodes:
            reads, writes = node.read_writes.reads, node.read_writes.writes
            if reads and all(isinstance(x, MemoryDep) for x in reads):
                starts = {int(x.index.subs({s: 0 for s in x.index.free_symbols})) for x in reads}
                ranks = {len(V.graph.get_buffer(x.name).get_layout().size) for x in writes}
                found.append((len(writes), tuple(sorted(starts)), tuple(sorted(ranks))))
        return real(self)

    torch._dynamo.reset()
    with mock.patch.object(Scheduler, "codegen", codegen), inductor_config.patch(force_disable_caches=True):
        got = torch.compile(fn, dynamic=False)(*[t.to("npu:0") for t in args])
    torch.testing.assert_close([x.cpu() for x in got], list(fn(*args)), rtol=5e-2, atol=5e-2)
    return sorted(found)


def test_siblings_fill_one_kernel_after_another_from_the_last_instruction():
    """24 slices of one tensor, each read by a difference and by an exponential, 19 reads a kernel:
    the last exponential takes the others first to last, the next those left and then the differences, last first."""
    def fn(t):
        parts = [t[:, i:i + 1].view(64) for i in range(24)]
        return (*(1 - x for x in parts), *(x.exp() for x in parts))

    t = torch.rand(64, 24, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(0))
    got = [(results, starts) for results, starts, _ in _kernels_of(fn, t)]
    assert got == sorted([(19, (*range(18), 23)), (19, tuple(range(10, 24))), (10, tuple(range(10)))]), got


def test_loops_and_reductions_of_different_types_are_no_siblings():
    """As the bins of a histogram and which elements lie in its range, the place a scatter writes and whether it is one.
    A truth value converted to an integer is one of truth, and a division goes with what has its type."""
    def loops(x, y):
        return x // 255, x > y, (x < 3).to(torch.int32), x + y

    def reductions(x, y):
        a = torch.stack((x * 2, y + 1), -1)
        return (a * 3).sum(-1, dtype=torch.int32), (a > 5).any(-1), (a + 7).sum(-1, dtype=torch.int32)

    long, short = ([torch.arange(4096, dtype=dtype).view(64, 64) % k for k in (7, 5)] for dtype in (
        torch.int64, torch.int32))
    for fn, args, apart in (loops, long, {"bool", "int64"}), (reductions, short, {"bool", "int32"}):
        specs, got = _specs_of(fn, *args)
        assert all(map(torch.equal, got, fn(*args)))
        made = [sorted(a["dtype"] for a in s["args"] if a["role"] == "out") for s in specs]
        assert not any(apart <= {*types} for types in made), made
        assert fn is reductions or ["bool", "int32"] in made and ["int64", "int64"] in made, made


def test_readers_of_one_kernels_results_are_siblings_once():
    """As the norms of two parts of one tensor: one kernel makes the parts and one both sums, as XLA's multi-output
    fusion runs twice; the roots of the sums are two kernels."""
    def fn(x):
        parts = [torch.ops.torchsim.made_once(x[i:i + 2048] + 0) for i in (0, 2048)]
        sums = [(a.view(16, 128) * a.view(16, 128)).sum(-1) for a in parts]
        return (*parts, *((a + 1).rsqrt() for a in sums))

    x = torch.rand(4096, generator=torch.Generator().manual_seed(0))
    specs, got = _specs_of(fn, x)
    for a, b in zip(got, fn(x)):
        torch.testing.assert_close(a, b)
    made = {tuple(math.prod(a["shape"]) for a in s["args"] if a["role"] == "out") for s in specs}
    assert made == {(16,), (16, 16), (2048, 2048)}, made


def test_a_stack_is_computed_in_each_reader():
    """One that two reductions read, along dimensions that no kernel makes both of: neither reads it from memory."""
    def fn(x, y):
        a = torch.stack((x * 2, y + 1), -1)
        return (a * 3).sum(-1), (a + 7).sum(0)

    args = [torch.arange(8192, dtype=torch.float32).view(128, 64) % k for k in (7, 5)]
    specs, got = _specs_of(fn, *args)
    assert all(map(torch.equal, got, fn(*args)))
    assert not any(a["shape"] == [16384] for s in specs for a in s["args"]), [s["args"] for s in specs]


def test_the_end_of_a_joined_window_is_copied_to_its_rows():
    """A matmul's window joined with the one before and cut, as V4's keys: made with its rows over the lanes, as its parts
    are, and copied to the layout it is returned in by a kernel of its own."""
    def fn(x, w, before):
        rows = (x @ w).view(1, 1, 512, 512)
        whole = torch.cat((before * rows[..., :448], rows[..., 448:]), -1)
        return whole[:, :, -127:, :]

    args = [torch.randn(n, dtype=torch.bfloat16) for n in ((512, 1024), (1024, 512), (1, 1, 512, 448))]
    specs, _ = _specs_of(fn, *args)
    assert any([a["shape"] for a in s["args"]] == [[127 * 512]] * 2 for s in specs), [s["args"] for s in specs]


def test_siblings_pair_within_one_slice_of_a_tensors_readers_first():
    """XLA pairs the readers of one 128, here 16, of a tensor's list alone: of 16 slices, each read by a difference and
    by an exponential, no kernel holds both, though one may read 19."""
    def fn(t):
        parts = [t[:, i:i + 1].view(64) for i in range(16)]
        return (*(1 - x for x in parts), *(x.exp() for x in parts))

    t = torch.rand(64, 16, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(0))
    with mock.patch.object(fusion_order, "READER_SLICE", 16):
        got = [(results, starts) for results, starts, _ in _kernels_of(fn, t)]
    assert got == [(16, tuple(range(16)))] * 2, got


def test_rows_put_at_one_index_are_chosen_in_one_kernel():
    """Each choice between a row and what the cache has there is computed in the cache's dimensions, whatever those of
    what the row is a view of."""
    def fn(keys, values, at, k, v):
        return keys.index_copy(2, at, k.view(1, 1, 1, 128)), values.index_copy(2, at, v.view(1, 1, 1, 128))

    g = torch.Generator().manual_seed(0)
    k, v = (torch.randn(size, dtype=torch.bfloat16, generator=g) for size in ((1, 1, 1, 64, 2), (1, 128)))
    got = _kernels_of(fn, *(torch.zeros(1, 1, 1024, 128, dtype=torch.bfloat16) for _ in range(2)), torch.tensor([7]), k, v)
    assert [ranks for results, _, ranks in got if results == 2 and ranks != (0,)] == [(4,)], got


def test_a_softmax_over_rows_stores_their_maximum_with_the_sum():
    """Of several matrices: the matmul is alone, what is added to it computed by each reader, and the kernel of the sum
    has the maximum of each column too; of one matrix the maximum is a reduce. Of two of 128 rows XLA fuses the matmul
    into the sum with the bias first, and stores the exponential."""
    def fn(x, w, b, v=None):
        made = x @ w
        weights = torch.softmax(made.float() + b, 1).to(made.dtype)
        return ((made * weights).sum(1), weights) if v is None else (v * weights).sum(1)

    g = torch.Generator().manual_seed(0)
    x, w, b = (torch.randn(size, dtype=dtype, generator=g) for size, dtype in (
        ((4, 128, 256), torch.bfloat16), ((256, 512), torch.bfloat16), ((128, 512), torch.float32)))
    row_max = torch.ops.torchsim.row_max.default
    with FakeTensorMode():
        for n in (1, 4):
            graph = make_fx(lambda x: softmax_lowering.softmax(x, 1, False))(torch.empty(n, 128, 512)).graph
            assert len(graph.find_nodes(op="call_function", target=row_max)) == (n > 1), graph
    got = _kernels_of(fn, x / 16, w, b)
    assert (2, (2, 3)) in [(results, ranks) for results, _, ranks in got], got
    found, real = [], fusion_order.stays
    with mock.patch.object(fusion_order, "stays", lambda graph: found.append(real(graph)) or found[-1]):
        for n in (2, 4):
            _kernels_of(lambda x, w, b, v: (fn(x, w, b, v),), *(torch.rand(size, dtype=a.dtype, generator=g) / 64
                        for size, a in (((n, 128, 4096), x), ((4096, 512), w), ((128, 512), b), ((n, 128, 512), x))))
    kept = [{node.target for node, stays in made.items() if stays} for made, _ in found]
    assert [torch.ops.aten.exp.default in nodes for nodes in kept] == [True, False], kept


def test_raw_slices_stay_apart_from_the_exponentials_behind_a_shared_reshape():
    """XLA compares the slice's [1,64,1,1] with the exponential's [64], made behind a reshape a product reads too."""
    def fn(t, y):
        parts = [t[..., i:i + 1] for i in range(8)]
        flat = [x.view(64) for x in parts]
        return (*(x.clone() for x in parts), *(x.exp() for x in flat), *(x * y for x in flat))

    g = torch.Generator().manual_seed(0)
    t, y = (torch.rand(*n, dtype=torch.bfloat16, generator=g) for n in ((1, 64, 1, 8), (64,)))
    got = _kernels_of(fn, t, y)
    assert got == [(8, tuple(range(8)), (4,)), (16, tuple(range(8)), (1,))], got


def test_a_slice_stays_apart_from_what_computes_on_another_part():
    """A part is made in one kernel with another negated, or added to a number, as in FLUX's modulation, and in two where
    more is computed on the other."""
    g = torch.Generator().manual_seed(0)
    t, y = (torch.rand(*n, dtype=torch.bfloat16, generator=g) for n in ((64, 128), (64, 64)))
    got = _kernels_of(lambda t: (t[:, :64].clone(), -t[:, 64:]), t)
    assert got == [(2, (0, 64), (2,))], got
    got = _kernels_of(lambda t: (t[:, :64].clone(), 1 + t[:, 64:]), t)
    assert got == [(2, (0, 64), (2,))], got
    got = _kernels_of(lambda t, y: (t[:, :64].clone(), t[:, 64:] * y + y), t, y)
    assert got == [(1, (0,), (2,)), (1, (0, 64), (2,))], got


def test_a_reshape_stays_before_an_exponential_where_an_op_of_two_tensors_reads_it_too():
    """The exponential computes on [1,64,1,1] with the product; without the product it moves before the reshape,
    and computes on [64]."""
    g = torch.Generator().manual_seed(0)
    x, y = (torch.rand(*n, dtype=torch.bfloat16, generator=g) for n in ((64,), (1, 64, 1, 1)))
    got = _kernels_of(lambda x, y: (x.view(1, 64, 1, 1).exp(), x.view(1, 64, 1, 1) * y, x * 2), x, y)
    assert got == [(1, (0,), (1,)), (2, (0,), (4,))], got
    got = _kernels_of(lambda x: (x.view(1, 64, 1, 1).exp(), x * 2), x)
    assert got == [(2, (0,), (1,))], got


def test_the_places_of_a_topk_are_split_for_a_reshape_apart_from_what_a_gather_reads():
    """The two halves a sort reads reshaped, and a gather's places of one more dimension, each made of the topk's own."""
    def fn(x):
        at = x.topk(6, dim=-1).indices
        return at.reshape(-1).sort(stable=True).values, x.gather(1, at)

    got = _kernels_of(fn, torch.rand(512, 256, generator=torch.Generator().manual_seed(0)))
    assert (2, (0,), (2,)) in got and (1, (0,), (3,)) in got, got


def test_a_reshape_only_an_untold_op_reads_is_told():
    """As a gather of one dimension, told as a source that names no operands."""
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]
    with FakeTensorMode():
        x, i = torch.empty(4, 8), torch.zeros(32, dtype=torch.int64)
        told = layouts._Told(make_fx(lambda x, i: torch.gather((x * 2).view(32), 0, i))(x, i).graph)
    assert (told.rules.RESHAPE, (32,)) in [(op.kind, op.shape) for op in told.ops], told.ops


def test_a_tensor_copied_as_it_is_is_read_where_the_copy_was():
    """XLA has no such op; a copy the graph returns stays one."""
    copy, empty = torch.ops.aten.copy.default, torch.empty_like
    with FakeTensorMode():
        graph = make_fx(lambda x: (copy(empty(x), x * 2) + 1, copy(empty(x), x)))(torch.empty(64, device="npu:0")).graph
    sys.modules["pytorchsim.frontend.postgrad.separate_scatters"].separate_scatters(graph)
    assert len(graph.find_nodes(op="call_function", target=copy)) == 1, graph
    add, = graph.find_nodes(op="call_function", target=torch.ops.aten.add.Tensor)
    assert add.args[0].target is torch.ops.aten.mul.Tensor, graph


def test_a_tensor_is_cut_before_it_is_permuted():
    """A view that cuts a permuted tensor is one of the tensor in memory, and a permute of it is one with it."""
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]
    with FakeTensorMode():
        graph = make_fx(lambda x: x.permute(1, 0).reshape(4, 8, 64).permute(1, 0, 2))(torch.empty(64, 32)).graph
    layouts._sink_views(graph)
    permute, = graph.find_nodes(op="call_function", target=torch.ops.aten.permute.default)
    assert permute.args[0].target in layouts.VIEWS and permute.args[0].args[0].op == "placeholder", graph


def test_a_part_of_every_other_element_that_has_its_shape_is_not_reshaped():
    layouts, aten = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"], torch.ops.aten
    with FakeTensorMode():
        graph = make_fx(lambda x: aten.slice.Tensor((x * 2).view(8, 6), 1, 1, 6, 2))(torch.empty(48)).graph
    n, = graph.find_nodes(op="call_function", target=aten.slice.Tensor)
    layouts._slice_groups(graph, {}, n, *n.args)
    output, = graph.find_nodes(op="output")
    assert output.all_input_nodes[0].target is aten.slice.Tensor, graph


def test_what_reads_a_permute_computes_in_the_order_of_memory():
    """An op of one tensor and a number and a reduction move before it; so does the transpose that alone reads a result
    in _computed_dimensions, where one that moves dimensions of one element before the op is a reshape, and a join reads
    what is computed and turned for it as its own."""
    layouts, aten = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"], torch.ops.aten
    with FakeTensorMode():
        graph = make_fx(lambda x: (x.permute(1, 0) * 2, x.permute(1, 0).sum(-1)))(torch.empty(4, 8)).graph
        turned = make_fx(lambda x: (x * 2).permute(1, 0))(torch.empty(4, 8)).graph
        moved = make_fx(lambda x: x.view(4, 1, 8).permute(1, 0, 2).neg())(torch.empty(4, 8)).graph
        joined = make_fx(lambda x, y: torch.cat((x.exp().permute(1, 0), y)))(
            torch.empty(4, 8, device="npu:0"), torch.empty(8, 4, device="npu:0")).graph
    layouts._sink_views(graph)
    for op in (aten.mul.Tensor, aten.sum.dim_IntList):
        n, = graph.find_nodes(op="call_function", target=op)
        assert n.args[0].op == "placeholder", graph
    for made_in, target, size, expected in ((turned, aten.mul.Tensor, (4, 8), (2, 8, 4)),
                                            (moved, aten.neg.default, (1, 4, 8), (2, 4, 8))):
        n, = made_in.find_nodes(op="call_function", target=target)
        made = SimpleNamespace(get_layout=lambda: SimpleNamespace(size=size), get_origin_node=lambda: n)
        assert sys.modules["pytorchsim.frontend.inductor.scheduling"]._computed_dimensions(made) == expected, made_in
    assert sys.modules["pytorchsim.frontend.postgrad.compute_dot_operands"]._own_joined(joined) == 1, joined


def test_an_expand_that_repeats_nothing_is_no_op():
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]
    with FakeTensorMode():
        graph = make_fx(lambda x: x.view(64).expand(64).view(8, 8))(torch.empty(4, 16)).graph
    layouts._sink_views(graph)
    assert not graph.find_nodes(op="call_function", target=torch.ops.aten.expand.default), graph


def test_a_mean_is_told_as_a_sum_times_a_number():
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]
    with FakeTensorMode():
        told = layouts._Told(make_fx(lambda x: x.mean(-1))(torch.empty(8, 16, 32)).graph)
    result, = told.results
    assert (result.kind, [x.kind for x in result.args]) == (
        told.rules.SAME, [told.rules.REDUCE, told.rules.BROADCAST]), told.ops


def test_a_silu_of_a_view_stays_behind_it():
    """The division reads the view and a sum that is none yet, so the negation keeps the view, and all stay."""
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]

    def silu(x):
        x = x.view(16, 256)
        return x / (1 + torch.exp(-x))

    with FakeTensorMode():
        graph = make_fx(silu)(torch.empty(4096)).graph
    assert not (moved := layouts._computed_before_views(graph)), moved


def test_what_has_no_elements_reads_nothing():
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]
    with FakeTensorMode():
        graph = make_fx(lambda x: x[:, 8:])(torch.empty(4, 8)).graph
    layouts._make_empty(graph)
    output, = graph.find_nodes(op="output")
    assert output.all_input_nodes[0].target is torch.ops.aten.full.default, graph


def test_a_slice_that_is_a_result_is_named_as_one():
    """Beside the reshape that leaves its unit dimensions out."""
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]
    with FakeTensorMode():
        told = layouts._Told(make_fx(lambda y: y.view(2, 4, 32)[:1])(torch.empty(256)).graph)
    assert [(op.kind, op.part) for op in told.results] == [
        (told.rules.RESHAPE, ""), (told.rules.SAME, "slice")], told.results


def test_a_dot_keeps_the_rows_of_its_left_operand_and_reads_the_weight_as_it_lies():
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]
    with FakeTensorMode():
        graph = make_fx(lambda x, w: torch.mm(x.view(32, 16), w.permute(1, 0)).view(4, 8, 12) * 2)(
            torch.empty(4, 8, 16), torch.empty(12, 16)).graph
    told = layouts._Told(graph)
    dot, = [op for op in told.ops if op.kind == told.rules.DOT]
    assert dot.shape == (4, 8, 12) and (dot.args[1].kind, dot.args[1].shape) == (told.rules.INPUT, (12, 16)), told.ops


def test_a_bf16_sum_is_told_in_fp32_between_two_converts():
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]
    with FakeTensorMode():
        graph = make_fx(lambda x: x.sum(-1) * 2)(torch.empty(8, 16, dtype=torch.bfloat16)).graph
        getattr(layouts, "_sum_in_fp32", lambda _: None)(graph)
        told = layouts._Told(graph)
    total, = [op for op in told.ops if op.kind == told.rules.REDUCE]
    assert (total.bits, total.args[0].kind, total.args[0].bits) == (32, told.rules.SAME, 32), told.ops
    assert any((op.kind, op.bits, op.args) == (told.rules.SAME, 16, (total,)) for op in told.ops), told.ops


def test_an_operand_type_promotion_widens_is_told_as_converted_once():
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]
    with FakeTensorMode():
        x, y = torch.empty(8, 16, dtype=torch.bfloat16), torch.empty(8, 16)
        told = layouts._Told(make_fx(lambda x, y: (x * y, x + y))(x, y).graph)
    product, total = told.results
    wide = product.args[0]
    assert total.args[0] is wide and (wide.kind, wide.bits, wide.args[0].bits) == (told.rules.SAME, 32, 16), told.ops


def test_selects_and_long_divisions_are_told():
    """A 64-bit quotient by a tensor is one op that counts as its 64 rounds; one by a constant is the half of it that
    split_int64 made, which counts as the steps that half takes."""
    layouts = sys.modules["pytorchsim.frontend.postgrad.assign_layouts"]

    def picked(x, a):
        return torch.where(a > 0, x, 0), torch.div(a, a, rounding_mode="floor")

    with FakeTensorMode():
        x, a = torch.empty(8, 16), torch.empty(8, 16, dtype=torch.int64)
        told = layouts._Told(make_fx(picked)(x, a).graph)
    selected, quotient = told.results
    assert selected.selects and not quotient.selects, told.ops
    assert quotient.steps == layouts.LONG_DIVISION and selected.steps == (1, 0), told.ops
    with FakeTensorMode():
        graph = make_fx(lambda low: torch.ops.torchsim.long_division.default(low, None, 3, 0) + 1)(
            torch.empty(8, 16, dtype=torch.uint32)).graph
        told = layouts._Told(graph)
    half, = [op for op in told.ops if op.steps != (1, 0)]
    made, = graph.find_nodes(op="call_function", target=torch.ops.torchsim.long_division.default)
    assert half.steps == layouts.long_division.count(made) != layouts.LONG_DIVISION, told.ops


def test_a_small_reshape_is_not_laid_out_before_all_else():
    """A last element f32[32,1] read as f32[32] takes the layout of what makes it."""
    rules = compiler_bridge.compiler_contract("layout_assignment")
    x = rules.Op(rules.CALL, (32, 1))
    r = rules.Op(rules.RESHAPE, (32,), args=(x,))
    _, reads, _ = rules.assign_layouts([x, r], [r], 128)
    assert (r, 0) not in reads, reads


def test_a_unit_dimension_turned_is_no_copy_around_a_join():
    """The join of two [2,32,1] keeps its layout of least room where its reader alone turns it."""
    rules = compiler_bridge.compiler_contract("layout_assignment")
    a, b = (rules.Op(rules.CALL, (2, 32, 1)) for _ in range(2))
    joined = rules.Op(rules.SAME, (4, 32, 1), args=(a, b), part="concatenate", axis=0)
    read = rules.Op(rules.CALL, (4, 32, 1), args=(joined,), dims=(1,))
    layouts, _, _ = rules.assign_layouts([a, b, joined, read], [read], 128)
    assert layouts[joined] == (1, 2, 0), layouts


def test_what_reads_a_convolution_follows_it_where_its_channels_fill_the_lanes():
    """XLA keeps what computes on [32,8,17,1280] in the convolution's layout, and [128,8,17,320] in that of the reshape
    behind it, which fills the lanes with the batch."""
    rules = compiler_bridge.compiler_contract("layout_assignment")
    for batch, channels, expected in ((32, 1280, (3, 2, 1, 0)), (128, 320, (0, 3, 2, 1))):
        x = rules.Op(rules.INPUT, (batch, 8, 19, channels))
        made = rules.Op(rules.CONVOLUTION, (batch, 8, 17, channels), args=(x,), dims=(3,))
        after = rules.Op(rules.SAME, made.shape, args=(made,))
        whole = rules.Op(rules.RESHAPE, (batch, 136, channels), args=(after,))
        turned = rules.Op(rules.TRANSPOSE, (batch, channels, 136), args=(whole,), dims=(0, 2, 1))
        layouts, _, _ = rules.assign_layouts([x, made, after, whole, turned], [turned], 128)
        assert layouts[after] == expected, layouts


def test_a_wasteful_group_is_propagated_first():
    """Before the layout of the call it reads, which would lay the group out as it was."""
    rules = compiler_bridge.compiler_contract("layout_assignment")
    ops = [rules.Op(rules.CALL, (256, 2))]
    for _ in range(4):
        ops.append(rules.Op(rules.SAME, (256, 2), args=(ops[-1],)))
    layouts, _, _ = rules.assign_layouts(ops, [ops[-1]], 128)
    assert layouts[ops[1]] == (0, 1), layouts


def test_a_join_is_propagated_before_a_gather_of_its_slice():
    """The slice is copied for the gather; else the whole join is read in the gather's layout."""
    rules = compiler_bridge.compiler_contract("layout_assignment")
    a, b = (rules.Op(rules.CALL, (256, 2)) for _ in range(2))
    joined = rules.Op(rules.SAME, (512, 2), args=(a, b), part="concatenate", axis=0)
    part = rules.Op(rules.SAME, (256, 2), args=(joined,), part="slice")
    taken = rules.Op(rules.CALL, (256, 2), args=(part,), dims=(0,))
    _, reads, _ = rules.assign_layouts([a, b, joined, part, taken], [taken], 128)
    assert (part, 0) not in reads and (taken, 0) in reads, reads


def test_a_group_laid_out_anew_ends_at_a_select():
    """A tensor the select reads counts once around the group, its results selects read too (`steps`)."""
    rules = compiler_bridge.compiler_contract("layout_assignment")
    for steps, layout in (((1, 0), (1, 0)), ((6, 0), (0, 1)), ((6, 6), (1, 0))):
        ops = [rules.Op(rules.CALL, (256, 2))]
        ops.append(rules.Op(rules.SAME, (256, 2), args=(ops[-1],), steps=steps))
        for selects in (True, False, False):
            ops.append(rules.Op(rules.SAME, (256, 2), args=(ops[-1],), selects=selects))
        layouts, _, _ = rules.assign_layouts(ops, [ops[-1]], 128)
        assert layouts[ops[1]] == layout, (steps, layouts)
    ops = [rules.Op(rules.CALL, (256, 2))]
    for _ in range(3):
        ops.append(rules.Op(rules.SAME, (256, 2), args=(ops[-1],)))
    picks = [rules.Op(rules.SAME, (256, 2), args=(ops[-1],), selects=True) for _ in range(2)]
    layouts, _, _ = rules.assign_layouts([*ops, *picks], picks, 128)
    assert layouts[ops[1]] == (0, 1), layouts


def test_a_reshape_asks_no_layout_of_a_row_it_reads():
    """Else the whole a part [256,1] is cut from is copied for the order of the reshape's reader."""
    rules = compiler_bridge.compiler_contract("layout_assignment")
    whole = rules.Op(rules.CALL, (256, 2), dims=(0,))
    part = rules.Op(rules.SAME, (256, 1), args=(whole,), part="slice")
    row = rules.Op(rules.RESHAPE, (256, 1), args=(part,))
    read = rules.Op(rules.CALL, (256, 1), args=(row,))
    _, reads, _ = rules.assign_layouts([whole, part, row, read], [read], 128)
    assert (part, 0) not in reads, reads


def test_the_places_of_a_gather_are_padded_to_whole_chunks():
    """XLA pads a list of places to a multiple of 1024: 1536 to 2048, and 2048 not at all."""
    for count, made in ((6, 1024), (1536, 2048), (2048, 2048)):
        found, real = set(), Scheduler.codegen

        def codegen(self):
            found.update(int(b.get_numel()) for b in V.graph.buffers if b.get_dtype() == torch.int32)
            return real(self)

        g = torch.Generator().manual_seed(0)
        x, at = torch.randn(3000, generator=g), torch.randint(0, 3000, (count,), generator=g)
        torch._dynamo.reset()
        with mock.patch.object(Scheduler, "codegen", codegen), inductor_config.patch(force_disable_caches=True):
            got = torch.compile(lambda x, at: x[at] + 1, dynamic=False)(x.to("npu:0"), at.to("npu:0"))
        torch.testing.assert_close(got.cpu(), x[at] + 1)
        assert max(found) == made, (count, found)


def _planned_kernels(fn, *args):
    """The Kernels memory_space_assignment.assign is given for `fn` compiled for npu:0, with their {buffer: bytes}."""
    found, real = [], memory_space_assignment.assign
    with mock.patch.object(memory_space_assignment, "assign", lambda ks, *a: found.extend(ks) or real(ks, *a)):
        _specs_of(fn, *args)
    return found


def _counted_sizes(fn, *args):
    """{MiB: how many values of it the one copy size is the median of} for each graph of `fn` compiled for npu:0."""
    counted, median = [], memory_space_assignment.statistics.median_high
    with mock.patch.object(memory_space_assignment.statistics, "median_high", lambda v: counted.append(v) or median(v)):
        _planned_kernels(fn, *args)
    return [Counter(size // MIB for size in sizes) for sizes in counted]


def test_a_hand_written_kernel_reads_a_transpose_through_a_step():
    """An input with a weight of each group, as it lies and turned."""
    def ahead(turned):
        def fn(x, w, ends):
            return torch._grouped_mm(x, w.transpose(1, 2) if turned else w, offs=ends)

        kernels = _planned_kernels(fn, x, w.transpose(1, 2).contiguous() if turned else w, ends)
        at = next(n for n, kernel in enumerate(kernels) if len(kernel.reads) > 2)
        return kernels[at - 1].step

    g = torch.Generator().manual_seed(0)
    x, w = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((1024, 512), (4, 512, 256)))
    ends = torch.tensor([200, 500, 900, 1024], dtype=torch.int32)
    assert (ahead(False), ahead(True)) == (False, True)


def test_the_group_ends_of_a_grouped_matmul_are_read_through_steps():
    """One before the kernel that sums the sizes, one behind it for the starts and the matmul, two for the mask: the ends
    and the first of the starts."""
    def fn(x, w, ends):
        return torch._grouped_mm(x, w * 2, offs=ends)

    g = torch.Generator().manual_seed(0)
    x, w = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((1024, 512), (4, 512, 256)))
    kernels = _planned_kernels(fn, x, w, torch.tensor([200, 500, 900, 1024], dtype=torch.int32))
    assert sum(kernel.step for kernel in kernels) == 4, [(kernel.name, kernel.step) for kernel in kernels]


def test_what_the_sparse_cores_compute_runs_right_before_its_first_reader():
    def counted(x, y):
        return torch.histc(x, 96, 0, 95) * 2, torch.ops.torchsim.made_once.default(y.exp()).sum(1)

    found, real = [], kernel_order.xla_order
    with mock.patch.object(kernel_order, "xla_order", lambda *a: found.append((a, real(*a))) or found[-1][1]):
        _specs_of(counted, torch.arange(96.0), torch.rand(64, 1024))
    (steps, _, _, free, _), order = found[0]
    late = [i for i in order if i in free and any(i in step.before for step in steps)]
    assert late and all(i in steps[order[order.index(i) + 1]].before for i in late), (free, order)


def test_what_the_sparse_cores_compute_is_there_a_step_after_its_start():
    """XLA's async-update ahead of the async-done that makes the result of a histc, which the next kernel reads."""
    kernels = _planned_kernels(lambda x: torch.histc(x, 96, 0, 95) * 2, torch.arange(96.0))
    made = next(n for n, kernel in enumerate(kernels) if kernel.dram & kernel.writes.keys())
    assert kernels[made - 1].step and kernels[made + 1].reads.keys() & kernels[made].writes.keys(), kernels


def test_what_the_first_kernel_reads_has_no_time_to_be_copied():
    """Nor does it lack room, for which all would be placed again."""
    kernels = [Kernel("first", 1e-6, {"x": 1024}, {"y": 1024}), Kernel("second", 1e-6, {"y": 1024}, {})]
    placed = Assignment(kernels, [Value("x", 1024, 1024, is_input=True), Value("y", 1024, 1024)], MACHINE).run()
    assert (placed.repacks, placed.why["x", 0]) == (0, memory_space_assignment.TOO_SHORT)


def test_the_copies_made_for_a_loop_over_a_gather_take_no_step():
    """The two steps are those ahead of the loop's own kernels, none for what it copies."""
    def fn(x, w, at, y):
        return y + (x @ w)[at].view(2048, 8, 4096).sum(1)

    g = torch.Generator().manual_seed(0)
    x, w, y = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((16384, 64), (64, 4096), (2048, 4096)))
    kernels = _planned_kernels(fn, x, w, torch.randperm(16384, generator=g), y)
    assert sum(kernel.step for kernel in kernels) == 2, [(kernel.name, kernel.step) for kernel in kernels]


def test_the_values_of_a_loop_over_a_gather_are_of_a_trip():
    """Of 2048 x 8 gathered rows of 4096 halves summed and added to others: a trip's alone, and the sum is one value."""
    def fn(x, w, at, y):
        return y + (x @ w)[at].view(2048, 8, 4096).sum(1)

    g = torch.Generator().manual_seed(0)
    x, w, y = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((16384, 64), (64, 4096), (2048, 4096)))
    found = _counted_sizes(fn, x, w, torch.randperm(16384, generator=g), y)
    assert found and all(n[128] <= 4 and n[32] == 0 for n in found), found


def test_a_loop_visits_its_indices_and_its_table_last():
    """What is added to the rows first, though it is made before both."""
    def fn(x, w, at, y):
        return y.exp() + (x @ w)[at].view(2048, 8, 4096).sum(1)

    g = torch.Generator().manual_seed(0)
    x, w, y = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((16384, 64), (64, 4096), (2048, 4096)))
    found, real = [], gather_window.visited

    def visited(node, place):
        names = real(node, place)
        found.append([math.prod(V.graph.get_buffer(name).get_layout().size) for name in names])
        return names
    with mock.patch.object(gather_window, "visited", visited):
        _specs_of(fn, x, w, torch.randperm(16384, generator=g), y)
    assert found and all(sizes[-2:] == [16384, 16384 * 4096] for sizes in found), found


def test_a_result_stored_in_another_order_is_copied():
    """bf16[2048,4096], 16 MiB, whose loop writes it with its dimensions in turned order."""
    g = torch.Generator().manual_seed(0)
    args = [torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((2048, 64), (64, 4096), (2048, 4096))]
    plain, = _counted_sizes(lambda x, w, b: (x @ w) * b + b, *args)
    turned, = _counted_sizes(lambda x, w, b: ((x @ w) * b + b).mT.contiguous(), *args)
    assert turned[16] > plain[16], (turned, plain)


def test_a_vector_read_as_it_is_is_converted_for_a_matmul_in_a_kernel_of_its_own():
    """The router of a mixture of experts takes the norm in fp32, the rows of the experts are it in bf16."""
    def fn(x, y, scale, router, chosen):
        x = x + y
        norm = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        row = (scale * norm.to(x.dtype)).view(-1, 1024)
        return row.float() @ router.float(), torch.where(chosen > 0, row, 0), x

    g = torch.Generator().manual_seed(0)
    sizes = (1, 1, 1024), (1, 1, 1024), (1024,), (1024, 384), (8, 1)
    kernels = _planned_kernels(fn, *(torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in sizes))
    makers = {name: kernel for kernel in kernels for name in kernel.writes}
    router = next(kernel for kernel in kernels if "arg3_1" in kernel.reads)
    maker = next(makers[name] for name in router.reads if name in makers)
    assert len(maker.writes) == 1 and len(maker.reads) == 1 and makers.keys() >= maker.reads.keys(), [
        (kernel.name, kernel.reads, kernel.writes) for kernel in kernels]


def test_the_products_of_a_matmul_of_one_row_are_rounded():
    """bf16[1,4096] by [4096,8192], a loop: both factors made fp32, the product, its rounding and its conversion, 128
    MiB each, and with the sum 6 operations an element."""
    g, found, real = torch.Generator().manual_seed(0), [], memory_space_assignment._compute_seconds
    args = [torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((1, 4096), (4096, 8192))]
    with mock.patch.object(memory_space_assignment, "_compute_seconds",
                           lambda node, machine: found.append((real(node, machine), machine.flops)) or found[-1][0]):
        sizes, = _counted_sizes(lambda x, w: x @ w, *args)
    assert sizes[128] == 5, sizes
    (seconds, rate), = found
    assert abs(seconds * rate / (6 * 4096 * 8192) - 1) < 1e-3, found
    found.clear()
    _counted_sizes(lambda x, w, v: (x @ w, x @ v), *args, args[1].flip(0))
    if len(found) == 1:     # one kernel of both, where the row is made fp32 once
        assert abs(found[0][0] * rate / (11 * 4096 * 8192) - 1) < 1e-3, found


def test_a_weight_read_in_other_sizes_counts_once_more():
    """bf16[2048,512] read as [4,512,512], a bitcast of it in XLA: more used than one as large whose product is larger."""
    g, used, real = torch.Generator().manual_seed(0), {}, memory_space_assignment.assign
    args = [torch.randn(*n, generator=g, dtype=torch.bfloat16)
            for n in ((512, 2048), (2048, 512), (4, 64, 512), (2048, 512))]
    with mock.patch.object(memory_space_assignment, "assign",
                           lambda ks, vs, *a: used.update({v.name: v.used for v in vs}) or real(ks, vs, *a)):
        _specs_of(lambda x, v, y, w: (x @ v, torch.bmm(y, w.view(4, 512, 512).mT)), *args)
    assert (used["arg1_1"], used["arg2_1"]) == (512 * 512, 4 * 64 * 512 + 2048 * 512), used


def test_a_vector_is_counted_without_a_second_row():
    """bf16[1,4096], written by one kernel and read by two: 4096 elements in two rows of 1024 lanes' tiles."""
    def fn(x, w, a, b):
        v = x @ w
        return torch.cat((v @ a, v @ b), -1)

    g = torch.Generator().manual_seed(0)
    kernels = _planned_kernels(fn, *(torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in (
        (1, 64), (64, 4096), (4096, 128), (4096, 2048))))
    assert [k.writes["buf1"] for k in kernels if "buf1" in k.writes] == [8192], kernels
    assert [k.reads["buf1"] for k in kernels if "buf1" in k.reads] == [8192, 8192], kernels


def test_a_vector_a_kernel_of_its_own_reshapes_keeps_its_dimensions():
    """bf16[1,2048] copied for a concatenation: 2048 elements read as a vector, written in two rows of 1024 lanes."""
    def fn(x, w, a, b):
        v = x @ w
        return torch.cat((v @ a, v @ b), -1)

    g = torch.Generator().manual_seed(0)
    kernels = _planned_kernels(fn, *(torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in (
        (1, 64), (64, 4096), (4096, 128), (4096, 2048))))
    assert [sum(k.writes.values()) for k in kernels if list(k.reads.values()) == [4096]] == [8192], kernels


def test_an_input_vector_copied_for_a_join_keeps_its_dimensions():
    """A kernel of its own copies an input f32[64] as the last column of 64 rows: 64 rows x 128 lanes x 4 bytes."""
    def fn(x, line):
        rows = torch.cat([(x * 0.5).view(1, 64, 1, 160).float(), line.view(1, 64, 1, 1)], -1)
        return rows.softmax(-1)[..., :-1].bfloat16()

    kernels = _planned_kernels(fn, torch.randn(64, 160, dtype=torch.bfloat16), torch.randn(64))
    copies = [k for k in kernels if len(k.reads) == 1 and {*k.reads.values()} == {512} and "arg1_1" in k.reads]
    assert copies and all({*k.writes.values()} == {64 * 128 * 4} for k in copies), kernels


def test_a_scatter_of_pairs_and_one_into_a_fill_count_as_one_result():
    """Of the two halves a kernel scatters 64-bit elements into, the first; of the rows a fill takes, no operand."""
    g = torch.Generator().manual_seed(0)
    at, values = torch.randperm(8192, generator=g)[:512], torch.arange(512) << 33
    put = lambda v, at: torch.zeros(8192, dtype=v.dtype, device=v.device).index_put((at,), v)
    kernels = _planned_kernels(put, values, at)
    assert [sorted(k.writes.values()) for k in kernels if len(k.reads) > 2] == [[0, 2097152]], kernels

    def fill(x, w, at):
        v = x @ w
        return torch.zeros(1024, 128, dtype=v.dtype, device=v.device).index_put((at,), v)

    x, w = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((256, 64), (64, 128)))
    kernels = _planned_kernels(fill, x, w, torch.randperm(1024, generator=g)[:256])
    read = [sorted(k.reads.values()) for k in kernels if list(k.writes.values()) == [1024 * 128 * 2]]
    assert read == [[0, 0]], kernels


def test_the_tensor_scattered_into_counts_nothing_as_read():
    """Of the copy of an input that single elements are scattered into."""
    g = torch.Generator().manual_seed(0)
    x, at = torch.randn(8192, generator=g), torch.randperm(8192, generator=g)[:512]
    kernels = _planned_kernels(lambda x, at, v: x.index_put((at,), v), x, at, torch.randn(512, generator=g))
    assert [k.reads[name] for k in kernels for name in k.writes if name in k.reads] == [0], kernels


def test_a_slice_of_one_element_of_each_pair_keeps_the_picked_dimension():
    """Of bf16 pairs [256,32,2], 256 over the lanes: 256 lanes x 2 rows (the picked one, padded) x 32 x 2 bytes."""
    def fn(x, w, a, b):
        half = (x @ w).view(256, 32, 2)[..., 0]
        return torch.cat((half @ a, half @ b), -1)

    g = torch.Generator().manual_seed(0)
    kernels = _planned_kernels(fn, *(torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in (
        (256, 64), (64, 64), (32, 128), (32, 128))))
    assert [k.reads["buf1"] for k in kernels if "buf1" in k.reads] == [32768, 32768], kernels


def test_a_slice_of_a_concatenation_counts_all_of_what_is_joined():
    """Of bf16 [1,64,512] and [1,64,256], joined and cut to the last 384 columns, or cut to 128 each and then joined."""
    def fn(x, y, u, v, cut):
        x, y = (x @ u).view(1, 64, 512), (y @ v).view(1, 64, 256)
        y = y if cut else (y.float() * 3).to(y.dtype)
        last = torch.cat((x[..., -128:], y[..., -128:]), -1) if cut else torch.cat((x, y), -1)[..., -384:]
        return x.exp(), y.exp(), last.float() * 2

    g = torch.Generator().manual_seed(0)
    tensors = [torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((64, 32), (64, 32), (32, 512), (32, 256))]
    for cut, sizes in ((False, [64 * 256 * 2, 64 * 512 * 2]), (True, [64 * 128 * 2, 64 * 128 * 2])):
        kernels = _planned_kernels(lambda *args: fn(*args, cut), *tensors)
        read = [sorted(k.reads.values()) for k in kernels if len(k.reads) == 2 and not any("arg" in x for x in k.reads)]
        assert read and all(x == sizes for x in read), (cut, kernels)


def test_a_row_taken_out_of_a_cache_written_with_a_concatenation_counts_as_a_slice():
    """Two joined halves written in place at a row, which the next kernel takes out again."""
    def fn(cache, x, y, w, at):
        cache = cache.index_copy(1, at, torch.cat(((x @ w).float() * 2, (y @ w).float() * 3), -1).to(w.dtype)[:, None])
        return cache, cache[:, 5:6].float() * 2

    g = torch.Generator().manual_seed(0)
    cache, x, y, w = (torch.randn(*n, generator=g, dtype=torch.bfloat16)
                      for n in ((8, 1024, 128), (8, 64), (8, 64), (64, 64)))
    joined, real = [], memory_space_assignment._is_joined
    with mock.patch.object(memory_space_assignment, "_is_joined", lambda *a: joined.append(real(*a)) or joined[-1]):
        _planned_kernels(fn, cache, x, y, w, torch.tensor([5]))
    assert joined and not any(joined), joined


def test_a_tensor_both_factors_of_a_dot_are_made_of_counts_twice():
    """Of bf16[16,64,128] by itself turned, one of the two scaled: XLA has each factor in a fusion of its own."""
    def fn(x, w, scale):
        v = (x @ w).view(16, 64, 128)
        return (v * scale) @ v.transpose(1, 2)

    g = torch.Generator().manual_seed(0)
    kernels = _planned_kernels(fn, *(torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in (
        (1024, 64), (64, 128), (16, 64, 1))))
    made = 16 * 64 * 128 * 2
    assert max(kernels[-1].reads.values()) == 2 * made, kernels


def test_no_bytes_of_a_split_of_a_complex_input():
    """The kernels that take one half of each element of a complex input are XLA's custom calls of unknown bytes."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1024, 64, 2, generator=g)
    f = torch.randn(1024, 64, dtype=torch.complex64, generator=g)
    kernels = _planned_kernels(lambda x, f: torch.view_as_real(torch.view_as_complex(x) * f), x, f)
    split = [(k.reads, k.writes) for k in kernels if list(k.reads) == ["arg1_1"]]
    assert len(split) == 2 and not any(n for read, written in split for n in (*read.values(), *written.values())), split


def test_no_bytes_of_a_split_of_an_int64_input():
    """Its low and its high half alike, here of positions [1,4096] that two ops use."""
    x = torch.randn(1, 4096, generator=torch.Generator().manual_seed(0))
    kernels = _planned_kernels(lambda x, p: (x * p.float()).sum() + torch.where(p > 5, x, 0).sum(),
                          x, torch.arange(4096)[None])
    split = [(k.reads, k.writes) for k in kernels if list(k.reads) == ["arg0_1"]]
    assert len(split) == 2 and not any(n for read, written in split for n in (*read.values(), *written.values())), split


def test_a_fill_takes_its_constant():
    """The kernel that only fills a tensor reads the constant it fills it with."""
    kernels = _planned_kernels(lambda x: torch.full((4096,), 3.0, device=x.device), torch.zeros(1))
    assert [k.constants for k in kernels] == [kernel_order.tiled_bytes([1], [1], 4)], kernels


def test_a_scan_takes_the_constant_it_starts_at():
    """And counts no bytes for what it writes."""
    x = torch.randn(64, 1024, generator=torch.Generator().manual_seed(0))
    kernels = _planned_kernels(lambda x: x.cumsum(-1), x)
    constant = kernel_order.tiled_bytes([1], [1], 4)
    assert [(k.constants, sum(k.writes.values())) for k in kernels] == [(constant, 0)], kernels


def test_a_sum_of_matrices_walks_the_axes_of_its_tile():
    """Its loops name the folded axis last, the dot's tile first: [4,512,640] summed over the 4."""
    walk = Walk([(512, 640), (640, 1), (4, 512 * 640)])
    assert memory_space_assignment._tile_order([4, 512, 640], [("dot", walk)]) == [2, 0, 1]
    assert memory_space_assignment._tile_order([4, 512, 640], [("one", Walk([(512, 1), (640, 0), (1, 0)]))]) is None


def test_the_halves_of_a_tensor_a_dot_reads_are_two_loads():
    """XLA has a slice of its own for each of the gate and the up of Maverick's experts, and a window holds both."""
    found, real = [], memory_space_assignment.template_sides

    def record(*args):
        if (sides := real(*args)) is not None:
            found.append([len(loads) for loads, _ in (sides[0]["mk"], sides[0]["kn"])])
        return sides

    def fn(x, w):
        gate, up = x.chunk(2, dim=-1)
        return torch.bmm(torch.nn.functional.silu(gate) * up, w)

    g = torch.Generator().manual_seed(0)
    with mock.patch.object(memory_space_assignment, "template_sides", record):
        _specs_of(fn, *(torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((4, 256, 512), (4, 256, 1280))))
    assert found and {*map(tuple, found)} == {(2, 1)}, found


def test_a_product_of_one_matrix_computes_its_operand():
    """In one kernel, as the last step of a decode's softmax and its product with the values."""
    def fn(x, w):
        return torch.ops.torchsim.rows_mm(x.exp(), w)

    g = torch.Generator().manual_seed(0)
    kernels = _planned_kernels(fn, *(torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in (
        (1, 1, 8, 512), (1, 512, 256))))
    assert len(kernels) == 1, kernels


def test_a_part_of_the_axis_masked_to_one_row_is_walked_by_whole_blocks():
    def fn(x, table):
        cos, sin = (table * 2).unsqueeze(1), (table + 1).unsqueeze(1)
        a, b = x.chunk(2, -1)
        return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)

    g = torch.Generator().manual_seed(0)
    x, table = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in [(32, 8, 128), (32, 64)])
    specs, got = _specs_of(fn, x, table)
    torch.testing.assert_close(got, fn(x, table), rtol=0, atol=0)
    turned = [s["args"] for s in specs if any(a["role"] == "in" and a["sizes"] == [32, 8, 128] for a in s["args"])]
    tables = [[a["memory"] for a in args if a["sizes"] == [32, 64]] for args in turned]
    assert tables and all(memories == ["scratchpad"] * 2 for memories in tables), turned


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
