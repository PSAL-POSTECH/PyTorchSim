"""What is written between two kernels because a reader wants another order: a reshape before a permute is a kernel of
its own, but one that a copy of the permute does as well, and a copy to another layout that only fp32 ops broadcast
writes fp32, once for all of them."""
import functools
import itertools
import os
import sys
import torch
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.utils import run_and_get_code
from torch._subclasses import FakeTensorMode
from pytorchsim.frontend.inductor import fusion_order, gather_window
from pytorchsim.frontend.postgrad.assign_layouts import (
    CONVERT, IN_CALL, SLOT, VIEWS, _carry_out_reshapes, _copy_sum, _is_stored_as_read, _keeps_tiles, _merge_views,
    _sink_views, _store_repeated, _Told, _widen_in_copies, assign_layouts, stored_order)
from pytorchsim.frontend.postgrad.compute_dot_operands import (
    _is_reordered, _own_parts, _own_vectors, _stays_out, compute_dot_operands)
from pytorchsim.frontend.postgrad.move_conversions import move_conversions
from pytorchsim.frontend.postgrad.separate_scatters import separate_scatters
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

aten = torch.ops.aten


def _graph(device, **shapes):
    """A graph with a bf16 npu placeholder of each of `shapes`, and a function that calls an op in it."""
    graph, mode = torch.fx.Graph(), FakeTensorMode()
    with mode:
        inputs = {name: torch.empty(shape, dtype=torch.bfloat16, device=device) for name, shape in shapes.items()}
    nodes = []
    for name, val in inputs.items():
        nodes.append(graph.placeholder(name))
        nodes[-1].meta["val"] = val

    def call(target, *args, **meta):
        node = graph.call_function(target, args)
        with mode:
            node.meta.update(meta, val=target(*torch.fx.map_arg(args, lambda a: a.meta["val"])))
        return node
    return graph, nodes, call


def test_reshape_before_a_permute(device):
    def turn(x, w, t):
        y = x @ w
        parts = y.view(1024, 16, 256, 2).transpose(0, 1) * t
        return parts.sum(-1), y.view(1024, 16, 512).transpose(0, 1).float().square().mean(-1)
    args = torch.randn(1024, 64).bfloat16(), torch.randn(64, 8192).bfloat16(), torch.randn(256, 2).bfloat16()
    made, upstream = set(), AsyncCompile.triton
    AsyncCompile.triton = lambda self, name, *rest, **kwargs: (
        made.add(name), upstream(self, name, *rest, **kwargs))[1]
    try:
        out = torch.compile(dynamic=False)(turn)(*(a.to(device=device) for a in args))
    finally:
        AsyncCompile.triton = upstream
    for got, expected in zip(out, turn(*args)):
        check_result("permute of a reshaped matrix", got, expected, rtol=5e-2, atol=2e-1)
    assert any(name.startswith("triton_unk_fused_view_") for name in made), made


def test_copy_reshapes(device):
    """XLA's copy reads 4,096 rows of 32,768 as 64 parts of 512, but not pairs in the rows as one dimension of 128."""
    _, (whole, pairs), call = _graph(device, whole=(4096, 32768), pairs=(1024, 5, 64, 2))
    whole.meta["npu_slot"] = ((4096, 0, 1), (32768, 1, 1))
    pairs.meta["npu_slot"] = ((5, 1, 1), (64, 2, 1), (2, 3, 1), (1024, 0, 1))
    assert _keeps_tiles(whole, call(aten.reshape.default, whole, [4096, 64, 512]))
    assert not _keeps_tiles(whole, call(aten.reshape.default, whole, [4096, 64, 256, 2]))
    assert not _keeps_tiles(pairs, call(aten.reshape.default, pairs, [1024, 5, 128]))


def test_reshape_of_whole_tiles(device):
    """Two reshapes of a matrix that differ in unit dimensions are one copy where tiles move whole, as 8 heads of 128
    have them, and two where they do not, as 4 heads have them."""
    for heads in (8, 4):
        graph, (x,), call = _graph(device, x=(256, heads * 128))
        x.meta["npu_slot"] = ((256, 0, 1), (heads * 128, 1, 1))
        views = [call(aten.reshape.default, x, shape) for shape in ([1, 256, heads, 128], [256, heads, 128, 1])]
        for view, first in zip(views, (1, 0)):
            view.meta["npu_slot"] = tuple((size, first + d, 1) for d, size in enumerate((256, heads, 128)))
        graph.output(tuple(call(aten.neg.default, view) for view in views))
        _carry_out_reshapes(graph)
        assert len(graph.find_nodes(op="call_function", target=aten.clone.default)) == (1 if heads == 8 else 2), graph


def test_what_a_loop_over_a_gather_makes(device):
    """The sum and what is added to it, whose copies it makes too; but not what a dot behind a product is added to."""
    for dotted in (False, True):
        graph, (table, at, x, w, scale), call = _graph(
            device, table=(4096, 2048), at=(40960,), x=(4096, 512), w=(512, 2048), scale=(4096, 1))
        rows = graph.call_function(aten.index.Tensor, (table, [call(CONVERT, at, torch.int32)]))
        rows.meta["val"] = table.meta["val"].new_empty(40960, 2048)
        total = call(aten.sum.dim_IntList, call(aten.reshape.default, rows, [4096, 10, 2048]), [1])
        made = call(aten.mul.Tensor, scale, call(aten.mm.default, x, w)) if dotted else scale
        last = call(aten.add.Tensor, total, made)
        graph.output(last)
        looped = gather_window.made_in_loops(graph)
        assert total in looped and (last in looped) != dotted, looped


def test_what_a_copy_reads_is_made_once(device):
    """A product two dots read is computed in each; one that a copy to another layout reads too, once for all."""
    for copied in (False, True):
        _, (x, scale, w), call = _graph(device, x=(4096, 2048), scale=(4096, 1), w=(2048, 512))
        norm = call(aten.mul.Tensor, x, scale)
        for _ in range(2):
            call(aten.mm.default, norm, w)
        if copied:
            call(aten.clone.default, norm, inductor_realize_to_strides=True)
        assert _stays_out(norm, functools.cache(_stays_out)) == copied


def test_widen_in_a_copy(device):
    for alone in (True, False):
        graph, (turn, x, y), call = _graph(device, turn=(1024, 64), x=(16, 1024, 64), y=(16, 1024, 64))
        copy = call(aten.clone.default, turn, inductor_realize_to_strides=True)
        wide = [call(CONVERT, n, torch.float32) for n in (x, y)]
        products = [call(aten.mul.Tensor, n, copy) for n in wide]
        graph.output((*products, *([] if alone else [call(aten.neg.default, copy)])))
        assert _widen_in_copies(graph) == alone
        read = {n.args[1] for n in products}
        assert len(read) == 1 and (read.pop().target is CONVERT) == alone


def test_rows_of_a_dot_cut_before_it(device):
    """A view that cuts a dot's rows for elementwise ops cuts those of its left operand, but not for a slice."""
    for is_sliced in (False, True):
        graph, (x, w), call = _graph(device, x=(4096, 256), w=(256, 128))
        view = call(aten.view.default, call(aten.mm.default, x, w), [1024, 4, 128])
        read = call(aten.slice.Tensor, view, 1, 0, 2) if is_sliced else view
        graph.output(call(aten.neg.default, read))
        _sink_views(graph)
        cut = [n for n in graph.nodes if n.target is torch.ops.torchsim.rows_mm.default]
        assert len(cut) == (not is_sliced) and all([*n.meta["val"].shape] == [1024, 4, 128] for n in cut), graph


def test_slice_before_a_view(device):
    """The first chunks of a view are a view of the first rows, and any part of a dimension the view leaves whole one of
    that part; not chunks in the middle."""
    for dim, start, end, want in ((0, 0, 512, (0, 0, 2048)), (2, 64, 128, (1, 64, 128)), (0, 256, 512, None)):
        graph, (x,), call = _graph(device, x=(4096, 128))
        part = call(aten.slice.Tensor, call(aten.view.default, x, [1024, 4, 128]), dim, start, end)
        graph.output(call(aten.neg.default, part))
        _sink_views(graph)
        cut = next(n for n in graph.nodes if n.target is aten.slice.Tensor)
        assert (cut.args[0] is x) == (want is not None) and (want is None or cut.args[1:] == want), graph


def test_slice_of_a_slice_others_read(device):
    """It has a slice of its own, as XLA makes one of the two."""
    graph, (x,), call = _graph(device, x=(4096, 128))
    first = call(aten.slice.Tensor, x, 1, 0, 64)
    second = call(aten.slice.Tensor, first, 0, 0, 1024)
    graph.output((call(aten.neg.default, first), call(aten.neg.default, second)))
    _sink_views(graph)
    assert sum(n.target is aten.slice.Tensor and n.args[0] is x for n in graph.nodes) == 2, graph


def test_units_of_a_sum(device):
    """A copy of a reduction's result, rounded or not, has no unit dimension, one of another tensor has."""
    graph, (x, y), call = _graph(device, x=(1, 1024, 64), y=(1, 1024, 64))
    total = call(aten.sum.dim_IntList, call(CONVERT, x, torch.float32), [-1], True)
    rounded = call(CONVERT, total, torch.bfloat16)
    readers = [call(aten.neg.default, n) for n in (total, rounded, y)]
    graph.output(tuple(readers))
    told = _Told(graph)
    assert [told.units(user, user.args[0]) for user in readers[:2]] == [0, 0]
    assert told.units(readers[2], y) == 1


def test_repeated_reshape_apart(device):
    """Ops that repeat a reshaped tensor read another reshape than those that do not."""
    graph, (x, y, z), call = _graph(device, x=(64, 32768), y=(8, 64, 64, 512), z=(1, 64, 64, 512))
    view = call(aten.view.default, x, [1, 64, 64, 512])
    product, total = call(aten.mul.Tensor, view, y), call(aten.add.Tensor, view, z)
    graph.output((product, total))
    _carry_out_reshapes(graph)
    made = lambda n: n if n.target in VIEWS else made(n.args[0])
    assert made(product.args[0]) is not made(total.args[0]), graph


def test_repeated_joined_and_repeated_again(device):
    """What is repeated, joined with the repeats and repeated again is made by a kernel of its own, for that alone."""
    graph, (w, x, y), call = _graph(device, w=(1, 128), x=(1024, 4096), y=(1, 4096))
    joined = call(aten.reshape.default, call(aten.expand.default, w, [32, 128]), [1, 4096])
    graph.output((call(aten.mul.Tensor, x, joined), call(aten.mul.Tensor, y, joined)))
    assert _store_repeated(graph) == 1, graph
    repeated, once = (n.args[1] for n in graph.find_nodes(op="call_function", target=aten.mul.Tensor))
    assert repeated.target is aten.clone.default and "npu_own_kernel" in repeated.meta and once is joined, graph


def _compiled(device, name, program, *args):
    """The names of the kernels `program` runs on the npu, and its code; its results are checked."""
    torch._dynamo.reset()
    out, (code, *_) = run_and_get_code(torch.compile(program, dynamic=False), *(a.to(device) for a in args))
    for got, expected in zip(out, program(*args)):
        check_result(name, got.float(), expected.float(), rtol=5e-2, atol=3e-1)
    return [line.split(".run(")[0].strip() for line in code.splitlines() if ".run(" in line], code


def test_dot_in_parts(device):
    """A dot whose rows are read cut is one of parts."""
    args = [torch.randn(*size).bfloat16() for size in ((4096, 256), (256, 128), (1024, 4, 128))]
    _, code = _compiled(device, "dot in parts", lambda x, w, z: ((x @ w).view(1024, 4, 128) * z,), *args)
    assert "WINDOW_R" in code


def test_rounded_sum_read_by_dots(device):
    """Dots round no sum they read."""
    def dots(a, b, w, v):
        total = (a * b).sum(0).bfloat16()
        return total @ w, total @ v
    args = torch.randn(4, 1024, 256), torch.randn(4, 1024, 256), *(torch.randn(256, n).bfloat16() for n in (512, 384))
    runs, _ = _compiled(device, "rounded sum", dots, *args)
    assert all(name.startswith("triton_tem_fused_mm_") for name in runs if "_tem_" in name), runs


def test_repeat_beside_a_kernel(device):
    """A kernel that repeats a tensor is merged with no other that reads it."""
    args = torch.randn(256, 64), torch.randn(16, 256, 64)
    runs, _ = _compiled(device, "repeat", lambda x, y: (x[None].expand(16, 256, 64).clone(), x * y), *args)
    assert len(runs) == 2, runs


def test_places_widened_apart(device):
    """64-bit places made fp32 are a kernel of their own where they are repeated, but one place alone."""
    for count in (1024, 1):
        graph, (x, y), call = _graph(device, x=(count,), y=(count, 64))
        wide = call(CONVERT, call(CONVERT, x, torch.int64), torch.float32)
        graph.output(call(aten.mul.Tensor, call(aten.expand.default, call(
            aten.unsqueeze.default, wide, 1), [count, 64]), y))
        separate_scatters(graph)
        assert bool(wide.meta.get("npu_own_kernel")) == (count > 1)


def test_scale_repeated_in_heads(device):
    """A scale of a head's features, repeated for all heads of rows that are one dimension, in a kernel of its own."""
    def program(x, w):
        return x * w.expand(32, 128).reshape(4096),
    names, code = _compiled(device, "scale_repeated_in_heads", program, torch.randn(256, 4096, dtype=torch.bfloat16),
                            torch.randn(128, dtype=torch.bfloat16))
    assert len(names) == 2, code


def test_what_is_read_from_memory_is_in_no_dot(device):
    """A product that a kernel reads in memory is computed in no dot that reads it, even where one alone does."""
    for kept in (True, False):
        _, (x, scale, w), call = _graph(device, x=(4096, 2048), scale=(4096, 1), w=(2048, 512))
        norm = call(aten.mul.Tensor, x, scale, **({"npu_read_from_memory": True} if kept else {}))
        call(aten.mm.default, norm, w)
        assert _stays_out(norm, functools.cache(_stays_out)) == kept


def test_join_a_sum_reads(device):
    """A join that only a reduction reads is made of its parts with no reshape between, one in it on its own."""
    for summed in (True, False):
        graph, (x, y, z), call = _graph(device, x=(3, 512), y=(4, 512), z=(8, 512))
        z = call(aten.slice.Tensor, z, 0, 0, 1)
        join = call(aten.cat.default, [call(aten.cat.default, [x, y], 0), z], 0)
        graph.output(call(aten.sum.dim_IntList, join, [0]) if summed else call(aten.neg.default, join))
        told = _Told(graph)
        assert any(op.kind == told.rules.RESHAPE for op in told.ops) != summed


def test_slice_that_alone_reads_a_copy(device):
    """It is cut before the copy, also where it takes as much room; of two, those that together take less; none of a copy
    that another op reads too."""
    for ends, others, want in (((1023,), 0, 1), ((1023, 1022), 0, 0), ((256, 128), 0, 2), ((256,), 1, 0)):
        graph, (x,), call = _graph(device, x=(1024, 512))
        parts = [call(aten.slice.Tensor, x, 0, 0, end) for end in ends]
        whole = [call(aten.neg.default, x) for _ in range(others)]
        graph.output((*whole, *(call(aten.neg.default, part) for part in parts)))
        told = _Told(graph)
        assert len(told.slices_first({(told.tensors[n][0], 0): (0, 1) for n in (*parts, *whole)})) == want, ends


def test_equal_views_are_one(device):
    graph, (x,), call = _graph(device, x=(4096, 128))
    ends = [call(aten.view.default, call(aten.slice.Tensor, x, 0, 0, end), [end // 4, 4, 128])
            for end in (1024, 1024, 512)]
    readers = [call(aten.neg.default, n) for n in ends]
    graph.output(tuple(readers))
    _merge_views(graph)
    assert readers[0].args[0] is readers[1].args[0] is not readers[2].args[0], graph


def test_copy_of_a_mean(device):
    """A mean whose result is copied is a sum, its copy and a product; a sum is copied for all that read it."""
    for target in (aten.mean.dim, aten.sum.dim_IntList):
        graph, (x,), call = _graph(device, x=(4096, 64, 32))
        total = call(target, x, [-1])
        readers = [call(aten.neg.default, total) for _ in range(2)]
        graph.output(tuple(readers))
        _copy_sum(graph, total, ((64, 1, 1), (4096, 0, 1)))
        graph.lint()
        read, = {n.args[0] for n in readers}
        if target is aten.mean.dim:
            assert read.target is aten.mul.Tensor and read.args[1] == 1 / 32, graph
            read = read.args[0]
        assert read.target is aten.clone.default and read.args[0].target is aten.sum.dim_IntList, graph


def test_part_read_in_another_layout(device):
    """What computes on a part that is read in another layout reads one made as it lies."""
    for apart in (True, False):
        graph, (x,), call = _graph(device, x=(4096, 128))
        part = call(aten.slice.Tensor, x, 1, 0, 64, **({"inductor_realize_to_strides": True} if apart else {}))
        reader = call(aten.neg.default, part)
        graph.output(reader)
        _own_parts(graph)
        assert (reader.args[0].target is torch.ops.torchsim.made_once.default) == apart, graph


def test_half_copied_beside_one_computed(device):
    """The half of a tensor that a copy to another layout reads through a view is made as it lies where the other half is
    computed on as it lies, also with a dimension of one more or a part of a part, and as the view has it where a view
    of other dimensions reads that too."""
    rows = ((1024, 0, 1), (64, 1, 1), (64, 2, 1))
    for turned, pairs in itertools.product((True, False), repeat=2):
        graph, (x,), call = _graph(device, x=(1024, 64, 128, 2) if pairs else (1024, 64, 128))
        wholes = [call(aten.select.int, x, 3, i) for i in (0, 1)] if pairs else [x, x]
        halves = [call(aten.slice.Tensor, whole, 2, start, start + 64, npu_slot=rows)
                  for whole, start in zip(wholes, (64, 64) if pairs else (0, 64))]
        views = [call(aten.permute.default, half, [1, 0, 2], npu_slot=rows) for half in halves]
        copy = call(aten.clone.default, views[0], npu_slot=rows[::-1], inductor_realize_to_strides=True)
        graph.output((copy, call(
            aten.neg.default, views[1] if turned else call(aten.reshape.default, halves[1], [1024, 64, 64, 1]))))
        _own_parts(graph)
        made, = [n for n in graph.nodes if n.target is torch.ops.torchsim.made_once.default and (
            n.args[0] in (halves[0], views[0]))]
        assert made.args[0] is (views if turned else halves)[0], graph


def test_part_copied_to_other_lanes(device):
    """A part that a copy to another layout reads through a view is made as it lies where the view is not in the rows the
    part has over the lanes: XLA's slice has the layout of its operand."""
    for lanes, order in ((2, [1, 2, 0]), (2, [1, 0, 2]), (0, [1, 2, 0])):
        graph, (x,), call = _graph(device, x=(1025, 4, 4096))
        rows = tuple((n, d, 1) for d, n in enumerate((1024, 4, 4096)) if d != lanes) + (((1024, 4, 4096)[lanes], lanes, 1),)
        part = call(aten.slice.Tensor, x, 0, 0, 1024, npu_slot=rows)
        view = call(aten.permute.default, part, order, npu_slot=rows)
        graph.output(call(aten.clone.default, view, npu_slot=rows[::-1], inductor_realize_to_strides=True))
        _own_parts(graph)
        made, = [n for n in graph.nodes if n.target is torch.ops.torchsim.made_once.default]
        assert made.args[0] is (view if order[-1] == lanes else part), graph


def test_part_copied_beside_one_viewed(device):
    """A part that a copy to another layout reads through a view is made as the view has it where the other part is made
    in the same dimensions for a reader that is no copy: one kernel makes both."""
    rows = ((128, 2, 1), (128, 3, 1), (1024, 1, 1))
    graph, (x,), call = _graph(device, x=(1, 1024, 128, 256))
    parts = [call(aten.slice.Tensor, x, 3, start, start + 128, npu_slot=rows) for start in (0, 128)]
    views = [call(aten.permute.default, part, [0, 2, 1, 3], npu_slot=rows) for part in parts]
    copy = call(aten.clone.default, views[1], npu_slot=rows[::-1], inductor_realize_to_strides=True)
    graph.output((call(aten.cat.default, [views[0], views[0]], 1), copy))
    _own_parts(graph)
    made = [n.args[0] for n in graph.nodes if n.target is torch.ops.torchsim.made_once.default]
    assert sorted(made) == sorted(views), graph


def test_operand_that_lies_as_it_is_read(device):
    """A permute reorders what a dot reads only where the axes do not lie in memory as it puts them: XLA's bitcast."""
    for outer, reordered in ((None, True), (1, True), (2, False)):
        graph, (x,), call = _graph(device, x=(1, 64, 256, 128))
        slot = {} if outer is None else {"npu_slot": tuple((x.meta["val"].shape[d], d, 1) for d in (outer, 3 - outer, 3))}
        made = call(aten.neg.default, x, **slot)
        view = call(aten.permute.default, call(aten.reshape.default, made, [64, 256, 128, 1]), [3, 1, 0, 2])
        assert _is_reordered(call(aten.reshape.default, view, [256, 64, 128])) == reordered, (outer, graph)


def test_maximum_of_joined_rows(device):
    """The maximum of each row of a concatenation is the larger of its parts' own, taken by reduces; of columns joined,
    or of no concatenation, it stays a row_max."""
    row_max, amax = torch.ops.torchsim.row_max.default, aten.amax.default
    for dim, folds in ((-1, 2), (2, 0), (None, 0)):
        graph, (x, y), call = _graph(device, x=(1, 64, 256, 320), y=(1, 64, 256, 320 if dim == 2 else 1))
        rows = x if dim is None else call(aten.cat.default, [x, y], dim)
        graph.output(call(aten.sub.Tensor, rows, call(row_max, rows)))
        move_conversions(graph)
        separate_scatters(graph)
        targets = [n.target for n in graph.nodes]
        assert (targets.count(amax), targets.count(row_max)) == (folds, not folds), graph


def test_gathered_from_what_forks_is_computed_again(device):
    """What a gather and a sum read is computed for each where an op reads the value a chain forks at and what is made
    from it, as in a softplus; a chain without such an op, a sigmoid, is there once."""
    for forks in (True, False):
        graph, (x,), call = _graph(device, x=(1, 256))
        wide = call(CONVERT, x, torch.float32)
        made = call(aten.log1p.default, call(aten.exp.default, wide)) if forks else call(aten.sigmoid.default, wide)
        made = call(aten.where.self, call(aten.gt.Scalar, wide, 20), wide, made) if forks else made
        best = call(aten.argmax.default, x, -1, True)
        graph.output((call(aten.sum.dim_IntList, made, [-1]), call(aten.gather.default, made, 1, best)))
        move_conversions(graph)
        last = aten.where.self if forks else aten.sigmoid.default
        assert len(graph.find_nodes(op="call_function", target=last)) == 1 + forks, graph
        own = [n for n in graph.nodes if n.meta.get("npu_own_kernel")]
        assert [n.target for n in own] == [CONVERT] * forks, graph


def test_repeat_joined_for_a_sum_and_a_dot(device):
    """What is repeated for a join is made for the sum of its rows, and once more for the dots: without the batch of one
    there, also where the dots read a part of the join; where the batch has more, once."""
    made_once = torch.ops.torchsim.made_once.default
    for batch, k, times in ((1, 321, 2), (1, 320, 2), (2, 321, 1)):
        graph, (x, sink, v, w), call = _graph(
            device, x=(batch, 64, 256, 320), sink=(batch, 64, 1, 1), v=(batch * 64, k, 128), w=(batch * 64, k, 64))
        raised = call(aten.exp.default, call(
            aten.cat.default, [x, call(aten.expand.default, sink, [batch, 64, 256, 1])], -1))
        part = raised if k == 321 else call(aten.neg.default, call(aten.slice.Tensor, raised, 3, 0, k))
        operand = call(aten.reshape.default, part, [batch * 64, 256, k])
        graph.output((call(aten.sum.dim_IntList, raised, [-1]), *(call(aten.bmm.default, operand, y) for y in (v, w))))
        graph = torch.fx.GraphModule({}, graph).graph
        compute_dot_operands(graph)
        graph.eliminate_dead_code()
        assert [n.target for n in graph.nodes].count(made_once) == times, graph


def test_part_copied_for_a_result(device):
    """A part the graph returns in another layout is made before the copy; what a copy for other readers reads is not."""
    made_once = torch.ops.torchsim.made_once.default
    for returned in (True, False):
        graph, (x,), call = _graph(device, x=(256, 512))
        part = call(aten.slice.Tensor, x, 0, 129, 256)
        copy = call(aten.clone.default, part, inductor_realize_to_strides=True, npu_own_kernel=True)
        graph.output(copy if returned else call(aten.neg.default, copy))
        _own_parts(graph)
        assert (copy.args[0].target is made_once) == returned, graph


def test_operand_of_merged_heads_apart(device):
    """An operand computed on heads a view merges into K is stored for its dot, but where a dot of as many rows as features
    or more, summed over these, takes it with what it repeats; what computes on all of such a view stays with the rest."""
    for rows, apart in ((1024, True), (4096, False)):
        graph, (x, scale, gate, w), call = _graph(
            device, x=(rows, 32, 128), scale=(rows, 32, 1), gate=(rows, 16, 256), w=(4096, 2048))
        scaled = call(aten.reshape.default, call(aten.mul.Tensor, x, scale), [rows, 4096])
        opened = call(aten.reshape.default, gate, [rows, 4096])
        product = call(aten.mul.Tensor, scaled, call(aten.div.Tensor, opened, call(aten.exp.default, opened)))
        graph.output(call(aten.sum.dim_IntList, call(aten.mm.default, product, w), [1]))
        torch.fx.GraphModule({}, graph)
        compute_dot_operands(graph)
        stored = {n.target for n in graph.nodes if "npu_own_kernel" in n.meta}
        assert stored == ({aten.mul.Tensor} if apart else set()), graph


def test_part_of_one_column(device):
    """What makes one column for a tensor laid out by rows, which alone reads it, has it in one lane: a part written to
    the tensor and one joined to others; not where another reads it too."""
    for joined, shared in ((False, False), (True, False), (False, True)):
        graph, (x,), call = _graph(device, x=(32, 64, 64))
        made = call(aten.exp.default, call(aten.slice.Tensor, x, 2, 1, 2))
        whole = call(aten.cat.default, [call(aten.slice.Tensor, x, 2, 0, 63), made], 2) if joined else call(
            aten.slice_scatter.default, x, made, 2, 0, 1)
        graph.output((call(aten.neg.default, whole), call(aten.neg.default, made)) if shared else call(
            aten.neg.default, whole))
        torch.fx.GraphModule({}, graph)
        assign_layouts(graph)
        made = next(iter(graph.find_nodes(op="call_function", target=aten.exp.default)))
        assert (made.meta[SLOT][-1] == (1, None, 1)) != shared, (joined, made.meta[SLOT])


def test_columns_in_one_lane(device):
    """A column computed for a tensor laid out by rows, then the tensor with it at its start and at its end."""
    def program(x):
        y = (x[..., 1:2] + x[..., :1] * x[..., 1:2]).exp()
        first = torch.slice_scatter(x, y, 2, 0, 1).sin()
        return first, torch.cat([first[..., :63], first[..., 5:6].exp()], 2).cos()
    _compiled(device, "columns in one lane", program, torch.randn(32, 64, 64))


def test_slices_in_one_lane(device):
    """The two halves of turned pairs, slices of one element each, copied to the lanes of a dot over the heads."""
    def program(x, cos, sin, key):
        pairs = x.sum(0).view(64, 96, 2)
        real, imaginary = pairs[..., 0][:, 64:], pairs[..., 1][:, 64:]
        turned = torch.stack([real * cos - imaginary * sin, imaginary * cos + real * sin], -1)
        return turned.view(64, 1, 64) @ key,
    _, code = _compiled(device, "slices in one lane", program, torch.randn(4, 64 * 192), torch.randn(32),
                        torch.randn(32), torch.randn(64, 64, 256))
    assert '"sizes": [64, 32, 1]' in code, "no slice has its unit dimension over the lanes"


def test_op_behind_a_dot(device):
    """What one tensor as large and a smaller one make of a dot's result, each dot that reads it computes: a tensor of
    one value is none as large; of two as large it is computed once."""
    def program(x, y, gate, other, left, right):
        state = torch.full((32, 128, 128), 2.0, device=x.device) * gate[:, None, None] + x @ y
        both = other + x @ y
        return state @ right, left @ state, both @ right, left @ both
    runs, _ = _compiled(device, "op behind a dot", program, torch.randn(32, 128, 64), torch.randn(32, 64, 128),
                        torch.randn(32), torch.randn(32, 128, 128),
                        torch.randn(32, 64, 128) / 16, torch.randn(32, 128, 64) / 16)
    assert len(runs) == 5 and sum("bmm_full" in run for run in runs) == 2, runs


def test_op_behind_a_dot_reduced(device):
    """What a reduction reads too, of a dot's result and a row, the dot's kernel makes with the reduction, once."""
    def program(x, y, row, right):
        scores = x @ y + row
        return scores.sum(-1), scores @ right
    runs, _ = _compiled(device, "op behind a dot, reduced", program, torch.randn(5, 64), torch.randn(64, 2048) / 64,
                        torch.randn(2048) / 64, torch.randn(2048, 64) / 64)
    assert len(runs) == 2 and "add" in runs[0] and "add" not in runs[1], runs


def test_scatter_of_all_of_a_result(device):
    """It is its update before anything is moved, so that an op of its result computes on the update; one that leaves
    something of what it writes into stays."""
    for places in (1, 2):
        graph, (x, update), call = _graph(device, x=(8, places, 64), update=(8, 64))
        graph.output(call(aten.neg.default, call(aten.select_scatter.default, x, update, 1, 0)))
        move_conversions(graph)
        made, = graph.find_nodes(op="call_function", target=aten.neg.default)
        assert (made.args[0] is update) == (places == 1), graph


def test_op_before_two_views(device):
    """An op goes before every view of what it computes on, one after the other, and a transpose that moves only a
    dimension of one element is one of them: none is left between it and the tensor."""
    for shape, turn in (((64, 32), False), ((1, 64, 32), True)):
        graph, (x,), call = _graph(device, x=shape)
        seen = call(aten.permute.default, x, [1, 0, 2]) if turn else call(
            aten.unsqueeze.default, call(aten.reshape.default, x, [64, 16, 2]), 0)
        graph.output(call(aten.neg.default, seen))
        move_conversions(graph)
        made, = graph.find_nodes(op="call_function", target=aten.neg.default)
        assert made.args[0] is x, graph


def test_widened_before_a_transpose(device):
    """What one op reads widened behind a transpose and a copy is widened before both, in the kernel that makes it; what
    another reads too is not."""
    def program(x, w, key, both):
        gate = torch.sigmoid((x @ w).view(1, 1024, 16, 4)[..., :2].reshape(1, 1024, 32)).transpose(1, 2).contiguous()
        wide = gate.float().unsqueeze(-1) * key
        return (wide, gate + 1) if both else (wide,)
    args = [torch.randn(1024, 256).bfloat16(), torch.randn(256, 64).bfloat16() / 16, torch.randn(1, 32, 1024, 64)]
    for both in (False, True):
        runs, _ = _compiled(device, "widened before a transpose", lambda *x: program(*x, both), *args)
        made = next(run for run in runs if "sigmoid" in run)
        assert ("to_copy" in made) is not both, runs


def test_parts_in_two_types(device):
    """One kernel makes two parts of an argument, also where one of them is converted."""
    for wide in (False, True):
        _, code = _compiled(device, "parts in two types", lambda x: (
            x[:, :64].float() if wide else x[:, :64].clone(), x[:, 64:].clone()), torch.randn(1024, 128).bfloat16())
        reads = [line for line in code.splitlines() if ".run(arg" in line]
        assert len(reads) == 1, code


def test_grouped_dot_read_by_another(device):
    """What a reshape copies of a dot of matrices, for the dot that alone reads it, the first stores so itself: not where
    another reads it too, nor where the copy has another slot."""
    for shared, turned in ((False, False), (True, False), (False, True)):
        graph, (x, y, w), call = _graph(device, x=(8, 256, 512), y=(8, 512, 128), w=(1024, 64))
        slot = ((128, 2, 1), (8, 0, 1), (256, 1, 1))
        made = call(aten.bmm.default, x, y, npu_slot=slot)
        seen = call(aten.permute.default, made, [1, 0, 2])
        kept = ((128, 2, 1), (8, 1, 1), (256, 0, 1))
        copy = call(aten.clone.default, seen, npu_slot=kept[::-1] if turned else kept)
        dot = call(aten.mm.default, call(aten.reshape.default, copy, [256, 1024]), w)
        graph.output((dot, call(aten.neg.default, made)) if shared else dot)
        assert _is_stored_as_read(copy) == (not shared and not turned), graph
        if not shared and not turned:
            copy.replace_all_uses_with(seen)
            graph.erase_node(copy)
            assert stored_order(made) == (1, 0, 2), graph


def test_values_of_a_grouped_dot(device):
    """A dot of 8 groups, its groups joined for the dot behind it, as DeepSeek-V4's output projection: two kernels."""
    def projected(x, w, v):
        return torch.bmm(x.transpose(0, 1), w).transpose(0, 1).reshape(len(x), -1) @ v,

    args = torch.randn(256, 8, 512), torch.randn(8, 512, 128) / 16, torch.randn(1024, 64) / 32
    runs, _ = _compiled(device, "grouped dot", projected, *(x.bfloat16() for x in args))
    assert len(runs) == 2, runs


def test_operands_of_a_softmax_of_joined_parts(device):
    """A kernel that reads two joins has their parts first, then what is computed, as v6e's of V4's compressor; whatever
    is computed before it."""
    graph, (a, b, v, w, other), call = _graph(
        device, a=(1, 63, 8, 64), b=(1, 1, 8, 64), v=(1, 63, 8, 64), w=(1, 1, 8, 64), other=(8,))
    for _ in range(32):
        other = call(aten.exp.default, other)
    for x in (a, b):
        x.meta["val"] = x.meta["val"].float()
    largest = call(aten.amax.default, call(aten.cat.default, [b, a], 1), [2], True)
    powers = call(aten.exp.default, call(aten.sub.Tensor, call(aten.cat.default, [b, a], 1), largest))
    scale = call(aten.reciprocal.default, call(aten.sum.dim_IntList, powers, [2], True))
    weights = call(CONVERT, call(aten.mul.Tensor, powers, scale), torch.bfloat16)
    out = call(aten.sum.dim_IntList, call(aten.mul.Tensor, call(aten.cat.default, [w, v], 1), weights), [2])
    graph.output((other, out))
    found = fusion_order.operands(graph, fusion_order.run(graph))[out]
    assert [*found] == [a, b, v, w, scale, largest], found


def test_operands_of_what_reads_slices(device):
    """A slice goes into a product before the broadcasts beside it, whose tensors come behind: v6e's gates of a split
    [x, bias, scale]."""
    graph, (x, bias, scale), call = _graph(device, x=(2048, 24), bias=(4,), scale=(1,))
    part = call(aten.slice.Tensor, x, 1, 4, 8)
    gate = call(aten.add.Tensor, call(aten.mul.Tensor, part, scale), bias)
    graph.output((gate,))
    found = fusion_order.operands(graph, fusion_order.run(graph))[gate]
    assert found == [x, bias, scale], found


def test_operands_of_a_join_a_dot_computes(device):
    """The last part first, as v6e's gates read the turned half of a head before the other."""
    graph, (a, b), call = _graph(device, a=(64, 64), b=(64, 64))
    graph.output(call(aten.cat.default, [a, b], 1))
    assert fusion_order._inputs(graph) == [b, a], fusion_order._inputs(graph)


def test_vector_beside_a_reshaped_matrix(device):
    """What a vector makes is computed with what a matrix seen as a vector makes, as XLA's reshape has the form of its
    reader; a matrix of one row is a tensor, for which the vector is made once."""
    for shape, times in (((4, 8), 0), ((1, 32), 1)):
        graph, (x, y), call = _graph(device, x=(32,), y=shape)
        other = call(aten.neg.default, call(aten.reshape.default, y, [32]))
        graph.output(call(aten.mul.Tensor, call(aten.exp.default, x), other))
        _own_vectors(graph)
        assert [n.target for n in graph.nodes].count(torch.ops.torchsim.made_once.default) == times, graph


def test_widened_part_seen_in_other_dimensions(device):
    """A part that only views of other dimensions read widened is made wide, once; what computes on it as it lies
    computes it."""
    made_once = torch.ops.torchsim.made_once.default
    for viewed in (True, False):
        graph, (x,), call = _graph(device, x=(64, 128))
        wide = call(CONVERT, call(aten.slice.Tensor, x, 1, 0, 64), torch.float32)
        graph.output(call(aten.neg.default, call(aten.reshape.default, wide, [64, 4, 16]) if viewed else wide))
        _own_parts(graph)
        made = graph.find_nodes(op="call_function", target=made_once)
        assert [n.args[0].target for n in made] == ([CONVERT] if viewed else []), graph


def test_slice_of_a_reshaped_slice(device):
    """It reads the other from memory, as each of the 170 in v6e's programs."""
    graph, (x,), call = _graph(device, x=(2048, 256))
    half = call(aten.slice.Tensor, x, 1, 128, 256)
    later = call(aten.slice.Tensor, call(aten.reshape.default, half, [1, 512, 4, 128]), 1, 1, 512)
    graph.output((call(aten.neg.default, later),))
    _own_parts(graph)
    assert later.args[0].args[0].target is torch.ops.torchsim.made_once.default, graph


def test_operands_of_slices_of_a_join(device):
    """What reads slices of a join reads the slices, each to XLA a join of slices of the parts, and not the join."""
    graph, (a, b, scale), call = _graph(device, a=(512, 64), b=(4096, 64), scale=(4608, 32))
    joined = call(aten.cat.default, [a, b])
    left, right = (call(aten.slice.Tensor, joined, 1, at, at + 32) for at in (0, 32))
    turned = call(aten.sub.Tensor, call(aten.mul.Tensor, left, scale), right)
    graph.output((turned,))
    found = fusion_order.operands(graph, fusion_order.run(graph))[turned]
    assert {left, right, scale} == {*found}, found


def _gated_norm(device):
    """A graph of a permuted tensor times what its mean makes, a weight and a gate, each of 128, reshaped to rows of 4096."""
    graph, (x, w, gate), call = _graph(device, x=(1, 32, 64, 128), w=(128,), gate=(64, 16, 256))
    x = call(aten.clone.default, call(aten.permute.default, x, [0, 2, 1, 3]))
    rows = call(aten.reshape.default, x, [2048, 128])
    norm = call(aten.rsqrt.default, call(aten.mean.dim, rows, [-1], True))
    made = call(aten.mul.Tensor, call(aten.mul.Tensor, rows, norm), w)
    made = call(aten.mul.Tensor, made, call(aten.view.default, gate, [2048, 128]))
    graph.output(call(aten.exp.default, call(aten.view.default, call(
        aten.view.default, made, [1, 64, 32, 128]), [64, 4096])))
    return graph


def test_products_in_the_last_shape(device):
    """What a reshape reads is computed in its shape, of several views and repeated tensors, and stays there."""
    graph = _gated_norm(device)
    move_conversions(graph)
    for sinks in (False, True):
        if sinks:
            _sink_views(graph)
        shapes = [tuple(n.meta["val"].shape) for n in graph.nodes if n.target is aten.mul.Tensor]
        assert shapes == [(64, 4096)] * 3, graph
        assert any(n.target is aten.mean.dim and n.args[0].meta["val"].shape[-1] == 128 for n in graph.nodes), graph


def test_part_of_one_place(device):
    """A part keeps the unit dimension it is cut to where a part of it, what computes on it and an update read it."""
    graph, (x,), call = _graph(device, x=(32, 16, 64, 64))
    row = call(aten.select.int, x, 2, 1)
    one = call(aten.clone.default, call(aten.slice.Tensor, row, 2, 0, 1))
    other = call(aten.clone.default, call(aten.slice.Tensor, call(aten.slice.Tensor, x, 2, 0, 1), 3, 0, 1))
    summed = call(aten.sum.dim_IntList, call(aten.mul.Tensor, call(aten.unsqueeze.default, one, -1), other), [-2])
    row = call(aten.slice_scatter.default, row, call(aten.add.Tensor, one, summed), 2, 0, 1)
    graph.output(call(aten.select_scatter.default, x, row, 2, 1))
    told = _Told(graph)
    assert not any(op.kind in (told.rules.RESHAPE, told.rules.REDUCE) for op in told.ops), told.ops


def test_clone_of_a_put_into_order(device):
    """The contiguous clone of what is put into a transposed tensor is no kernel of its own."""
    args = torch.randn(256, 64).bfloat16().t(), torch.arange(0, 64, 2), torch.randn(32, 256).bfloat16()
    runs, _ = _compiled(device, "put in order", lambda x, at, v: (x.index_put((at,), v).contiguous(),), *args)
    assert not any("_clone_" in name for name in runs), runs


def test_put_into_a_copy_of_a_transposed_tensor(device):
    """The copy that is written into lies in dense order, not as the transposed input does."""
    args = torch.randn(256, 64).bfloat16().t(), torch.arange(0, 64, 2), torch.randn(32, 256).bfloat16()
    _, code = _compiled(device, "put into a copy", lambda x, at, v: (x.index_put((at,), v),), *args)
    assert "empty_strided((64, 256), (256, 1), device='npu', dtype=torch.bfloat16)" in code, code
def test_heads_of_an_opened_attention(device):
    """A view that cuts the heads of a query is done before the transpose of the heads, but the one an attention is
    lowered to, after it."""
    for meta in {}, {IN_CALL: True}:
        graph, (x,), call = _graph(device, x=(1, 256, 40, 128))
        turned = call(aten.permute.default, x, [0, 2, 1, 3])
        cut = call(aten.reshape.default, turned, [1, 8, 5, 256, 128], **meta)
        graph.output(call(aten.add.Tensor, cut, cut))
        _sink_views(graph)
        order = [n.target for n in graph.nodes if n.target in (aten.permute.default, aten.reshape.default)]
        assert order.index(aten.permute.default) == (0 if meta else 1), (meta, order)


def test_line_joined_to_rows(device):
    """The copy of an argument of one dimension that gives each row of a softmax one more column has it in one lane."""
    def program(x, line):
        rows = torch.cat([(x * 0.5).view(1, 64, 1, 160).float(), line.view(1, 64, 1, 1)], -1)
        return rows.softmax(-1)[..., :-1].bfloat16(),
    _, code = _compiled(device, "line joined to rows", program, torch.randn(64, 160).bfloat16(), torch.randn(64))
    assert '"sizes": [64, 1]' in code, "the column lies over the lanes"


def test_vector_reshaped_before_a_slice(device):
    """A row of 129 cut from a computed vector is reshaped first, its tiles other than the vector's; one of 65 not."""
    def program(x):
        return torch.cat([(x * 0.5).sum(0).view(1, 1, 1, -1)[..., :-1], x[:1].view(1, 1, 1, -1)[..., :1]], -1),
    runs = [len(_compiled(device, f"vector of {n}", program, torch.randn(64, n).bfloat16())[0]) for n in (65, 129)]
    assert runs[1] == runs[0] + 1, runs


def test_vector_read_twice_keeps_its_row(device):
    """Of a sum over the rows that keeps one, what an op of two readers' results makes is that row already; what one
    op after the other makes is a vector, which is reshaped for the gather."""
    def program(f):
        return lambda x, at: (f((x * 0.5).sum(0, keepdim=True)).gather(1, at),)
    x, at = torch.randn(64, 256), torch.tensor([[3, 200, 130, 7, 9, 255]])
    runs = [len(_compiled(device, name, program(f), x, at)[0]) for name, f in (
        ("a row read twice", lambda s: (s * s.tanh()).bfloat16()), ("a row read once", lambda s: s.tanh().bfloat16()))]
    assert runs[1] == runs[0] + 1, runs


if __name__ == "__main__":
    device = torch.device("npu:0")
    test_reshape_before_a_permute(device)
    test_copy_reshapes(device)
    test_reshape_of_whole_tiles(device)
    test_what_a_loop_over_a_gather_makes(device)
    test_what_a_copy_reads_is_made_once(device)
    test_widen_in_a_copy(device)
    test_rows_of_a_dot_cut_before_it(device)
    test_slice_before_a_view(device)
    test_slice_of_a_slice_others_read(device)
    test_units_of_a_sum(device)
    test_repeated_reshape_apart(device)
    test_repeated_joined_and_repeated_again(device)
    test_dot_in_parts(device)
    test_rounded_sum_read_by_dots(device)
    test_repeat_beside_a_kernel(device)
    test_places_widened_apart(device)
    test_scale_repeated_in_heads(device)
    test_what_is_read_from_memory_is_in_no_dot(device)
    test_join_a_sum_reads(device)
    test_slice_that_alone_reads_a_copy(device)
    test_equal_views_are_one(device)
    test_copy_of_a_mean(device)
    test_part_read_in_another_layout(device)
    test_half_copied_beside_one_computed(device)
    test_part_copied_to_other_lanes(device)
    test_part_copied_beside_one_viewed(device)
    test_operand_that_lies_as_it_is_read(device)
    test_maximum_of_joined_rows(device)
    test_gathered_from_what_forks_is_computed_again(device)
    test_repeat_joined_for_a_sum_and_a_dot(device)
    test_part_copied_for_a_result(device)
    test_operand_of_merged_heads_apart(device)
    test_part_of_one_column(device)
    test_columns_in_one_lane(device)
    test_slices_in_one_lane(device)
    test_op_behind_a_dot(device)
    test_op_behind_a_dot_reduced(device)
    test_scatter_of_all_of_a_result(device)
    test_op_before_two_views(device)
    test_widened_before_a_transpose(device)
    test_parts_in_two_types(device)
    test_grouped_dot_read_by_another(device)
    test_values_of_a_grouped_dot(device)
    test_operands_of_a_softmax_of_joined_parts(device)
    test_operands_of_what_reads_slices(device)
    test_operands_of_slices_of_a_join(device)
    test_operands_of_a_join_a_dot_computes(device)
    test_vector_beside_a_reshaped_matrix(device)
    test_widened_part_seen_in_other_dimensions(device)
    test_slice_of_a_reshaped_slice(device)
    test_products_in_the_last_shape(device)
    test_part_of_one_place(device)
    test_clone_of_a_put_into_order(device)
    test_put_into_a_copy_of_a_transposed_tensor(device)
    test_heads_of_an_opened_attention(device)
    test_line_joined_to_rows(device)
    test_vector_reshaped_before_a_slice(device)
    test_vector_read_twice_keeps_its_row(device)
