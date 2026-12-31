"""Memory space assignment (pytorchsim/frontend/inductor/memory_space_assignment.py): the plan `assign` makes of a
schedule, which accesses see a tensor's slot as it is, and a compiled mm -> mm chain whose first kernel leaves its output
on chip for the second, the values unchanged. Breaks when the plan or its statement drifts."""
import json
import math
import os
import sys
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))

import torch  # noqa: E402
from torch._inductor import config as inductor_config  # noqa: E402
from torch._inductor.virtualized import V  # noqa: E402

from pytorchsim.frontend.inductor import backend_options, kernel  # noqa: E402
from pytorchsim.frontend.inductor.memory_space_assignment import (  # noqa: E402
    Copy, Kernel, Machine, Value, Walk, _leaves_a_run, _merged, _slot_shapes, _strip_mine, assign, is_view, loops_over_lanes,
    sees_slot)
from pytorchsim.frontend.inductor.scheduling import block_plans, whole_plans  # noqa: E402
from pytorchsim_triton_compiler.contract.scratchpad import scratchpad_layout  # noqa: E402

MIB = 1 << 20
MACHINE = Machine(capacity=128 * MIB, scoped=32 * MIB, dram=1e12, flops=1e15, transcendentals=1e12, clock=1e9)


def value(name, mib, **kwargs):
    return Value(name, mib * MIB, mib * MIB, rows=1024, **kwargs)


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


def test_a_loop_whose_position_is_halved_is_the_two_inductor_cuts_it_into():
    import sympy
    from torch.utils._sympy.functions import FloorDiv

    p, q = sympy.symbols("p q", integer=True, nonnegative=True)
    index, loops = _strip_mine(128 * FloorDiv(p, 2) + q, {p: 32, q: 128})
    assert [(n, int(sympy.expand(index).coeff(v))) for v, n in loops.items()] == [(2, 0), (16, 128), (128, 1)], index


def test_blocks_start_at_lane_0_of_a_slot_with_its_rows_over_the_lanes():
    """512 rows of 8 the kernel walks flat, of a tensor [32, 16, 8] whose 32 are over the lanes: half of them starts at
    lane 16."""
    msa = "pytorchsim.frontend.inductor.memory_space_assignment."
    walk, at = Walk([(512, 8), (8, 1), (8, 0)]), scratchpad_layout((1, 32, 16, 8), (4096, 128, 8, 1), 128)
    node = SimpleNamespace(get_name=lambda: "op", get_nodes=lambda: [None])
    graph = SimpleNamespace(scheduler=SimpleNamespace(mutation_real_name={}))
    plan = SimpleNamespace(index={"op": 0}, reads={}, writes={0: {"t"}})
    with (mock.patch(msa + "_get_plan", lambda: plan), mock.patch(msa + "slot_layout", lambda name: at),
          mock.patch(msa + "_walks", lambda sub, merged=False: [("t", walk)] if merged else []),
          V.set_graph_handler(graph)):
        taken = [y for y in (512, 256, 128, 16) if loops_over_lanes(
            node, {"y": y, "x": 8, "r0": 8}, {"y": 512, "x": 8, "r0": 8}, 128)]
    assert taken == [512], taken


def test_the_pointwise_axes_are_a_block_each_where_no_smaller_starts_at_lane_0():
    """2048 rows of 20, 64 chunks over the lanes by 32 heads: 1024 rows a block, the most a lane of 8192
    elements holds with the others whole, start at lane 32."""
    lengths = {"y": 2048, "x": 20, "r0_": 20}
    assert all(plan["y"] < 2048 for plan in block_plans(lengths, 8192, 128))
    plans = whole_plans(lengths, 8192, 128)
    assert plans[0] == {"y": 2048, "x": 32, "r0_": 16}, plans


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
    ks += [Kernel("gather", 0, {"o": MIB}, {"g": 40 * MIB}, gathered=40 * MIB)]
    vs += [value("g", 40, is_output=True)]
    assert assign(ks, vs, MACHINE).cross_program_prefetch is None


def test_a_view_of_a_slot_walks_the_last_dimension_from_lane_0():
    rows, row = scratchpad_layout((28, 1024), (1024, 1), 128), scratchpad_layout((1, 3584), (3584, 1), 128)
    assert is_view([(28, 1024), (1024, 1)], 0, rows) and is_view([(28672, 1)], 0, rows)
    assert is_view([(7, 1024), (512, 1)], 7168 + 512, rows)
    assert is_view([(28, 128), (128, 1)], 0, row) and is_view([(3584, 1)], 0, row)
    assert not is_view([(28, 128), (128, 1)], 64, row), "it starts in lane 64"
    assert not is_view([(28, 1024)], 0, rows), "a column is in one lane"
    assert not is_view([(7168, 1)], 0, scratchpad_layout((2, 3584), (3584, 1), 128)), "row 1 starts inside a tile"


def test_a_tensor_short_in_its_last_dimension_is_seen_with_its_longest_over_the_lanes():
    at = scratchpad_layout((8192, 4), (4, 1), 128)
    assert sees_slot(Walk([(8192, 4), (4, 1)]), at) and sees_slot(Walk([(8192, 4), (1, 1)], 3), at)
    assert sees_slot(Walk([(8192, 4), (5, 1)], 0, 0, (0, 4)), at), "the masked element is another tensor's"
    assert sees_slot(Walk([(32768, 1)]), at), "walked flat: four rows of a lane, then the lanes"
    assert not sees_slot(Walk([(8192, 4), (5, 1)]), at) and not sees_slot(
        Walk([(40960, 1)]), scratchpad_layout((8192, 5), (5, 1), 128)), "no tile's axis has five rows"
    assert not sees_slot(Walk([(4096, 4), (4, 1)], 4), at), "it starts in lane 1"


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


def test_an_axis_that_leaves_a_run_longer_than_the_lanes_sees_no_slot():
    leaves = lambda heads, features: _leaves_a_run(
        [128, heads * features], [(128, features), (heads, 128 * features), (features, 1)], 128)
    assert leaves(8, 256), "the lane tiles of a head lie one distance apart, those of the next head another"
    assert not leaves(28, 128), "a lane tile a head"
    assert not _leaves_a_run([128, 2048], [(128, 2048), (8, 256), (256, 1)], 128), "one run"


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
        return specs, torch.compile(fn, dynamic=False)(*[t.to("npu:0") for t in args]).cpu()


def test_a_compiled_chain_states_its_memories():
    g = torch.Generator().manual_seed(0)
    x, w1, w2 = (torch.randn(128, 128, generator=g, dtype=torch.bfloat16) for _ in range(3))
    specs, got = _specs_of(lambda x, w1, w2: torch.relu(x @ w1) @ w2, x, w1, w2)
    want = (torch.relu(x.float() @ w1.float()).bfloat16().float() @ w2.float()).bfloat16()
    torch.testing.assert_close(got, want, rtol=5e-2, atol=5e-2)
    kept = [{a["role"] for a in s["args"] if a["memory"] == "scratchpad"} for s in specs]
    assert "out" in kept[0] and kept[-1] == {"in"}, kept


def test_an_output_takes_no_input_s_place_in_a_slot_laid_out_otherwise():
    def fn(x, w, v):
        q = (x @ w).view(128, 4, 128)
        return torch.bmm(q * q.float().pow(2).mean(-1, keepdim=True).rsqrt().to(q.dtype), v)

    g = torch.Generator().manual_seed(0)
    x, w, v = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((128, 256), (256, 512), (128, 128, 128)))
    specs, got = _specs_of(fn, x, w, v)
    torch.testing.assert_close(got, fn(x, w, v), rtol=5e-2, atol=5e-1)
    between = [[a["memory"] for a in s["args"] if a["shape"] == [128 * 512]] for s in specs[1:]]
    assert all(memory == "scratchpad" for memories in between[:-1] for memory in memories), between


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


def test_a_tensor_an_attention_reads_through_elementwise_ops_states_its_lanes():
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
    products = [a for s in specs if any(b["shape"] == [128 * 512] for b in s["args"]) for a in s["args"]
                if a["role"] == "out" and a["shape"] == [256 * 512]]
    lanes = [[r["lanes"] for r in a["readers"] if "lanes" in r] for a in products]
    assert sorted(lanes) == [[], [1]], f"q's features, and nothing of k, which is stored at an index: {products}"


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


def test_a_result_lies_in_the_order_of_the_slot_it_is_computed_from():
    def fn(x, w, v):
        q = (x @ w).view(1, 128, 4, 128)
        q = (q * q.float().pow(2).mean(-1, keepdim=True).rsqrt().to(q.dtype)).transpose(1, 2)
        q = q + torch.cat((-q[..., 64:], q[..., :64]), -1)
        return torch.bmm(q.reshape(4, 128, 128), v)

    g = torch.Generator().manual_seed(0)
    x, w, v = (torch.randn(*n, generator=g, dtype=torch.bfloat16) for n in ((128, 256), (256, 512), (4, 128, 128)))
    specs, got = _specs_of(fn, x, w, v)
    torch.testing.assert_close(got, fn(x, w, v), rtol=5e-2, atol=5e-1)
    slots = [a["sizes"] for s in specs[1:] for a in s["args"]
             if a["shape"] == [128 * 512] and a["memory"] == "scratchpad" and 128 * 128 not in a["strides"]]
    assert slots and all(sizes[-1] == 512 for sizes in slots), slots


def test_rows_read_at_an_index_are_read_on_chip():
    g = torch.Generator().manual_seed(0)
    x, w = (torch.randint(-1, 2, n, generator=g).bfloat16() for n in ((256, 128), (128, 512)))
    for fn, at in ((lambda x, w, at: (x @ w)[at], torch.randint(0, 256, (640,), generator=g)),
                   (lambda x, w, at: (x @ w)[at].sum(1), torch.randint(0, 256, (128, 5), generator=g))):
        specs, got = _specs_of(fn, x, w, at)
        torch.testing.assert_close(got, fn(x.float(), w.float(), at).bfloat16(), rtol=0, atol=0)
        rows = [a for s in specs for a in s["args"] if a["shape"] == [256 * 512]]
        assert {a["role"] for a in rows} == {"in", "out"} and all(a["memory"] == "scratchpad" for a in rows), specs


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


def test_rows_a_tile_passes_keep_their_values():
    fn = lambda x, w1, w2: torch.relu(x @ w1) @ w2
    g = torch.Generator().manual_seed(0)
    for rows in (1, 24, 64, 100):
        x, w1, w2 = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in
                     [(rows, 128), (128, 64), (64, 128)])
        _, got = _specs_of(fn, x, w1, w2)
        torch.testing.assert_close(got, fn(x.float(), w1.float(), w2.float()).bfloat16(), rtol=0, atol=0,
                                   msg=lambda m: f"{rows} rows: {m}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
