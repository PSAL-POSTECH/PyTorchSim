"""The post-grad pass move_conversions: what XLA's movers move. A narrowing conversion of tensors a cat joins, through
views of all of it, narrows each of them before the cat (ConvertMover); a repeat, an expand with the reshape that merges
its axis, comes after what computes on each of its copies alone (ReshapeMover and AlgebraicSimplifier). Two reshapes
around elementwise ops are one (_merge_reshapes). The maximum of a widened tensor is taken before the widening
(_narrow_maximum), and that of concatenated rows by a reduce (_reduce_joined). What several read of a concatenation each
joins for itself (_join_in_readers). What a gather and others read is computed twice (_compute_again). A scatter that
leaves nothing of what it writes into is its update (_pass_updates). What a transpose reads is widened before it
(_widen_before_turns)."""

import math
import operator
from typing import NamedTuple

import torch
from torch._inductor.fx_passes.fusion_regions import is_view_node
from torch._inductor.fx_utils import get_fake

from pytorchsim.frontend.decomposition.softmax import ROW_MAX, folded
from pytorchsim.frontend.postgrad.compute_dot_operands import _is_elementwise, is_padded

aten = torch.ops.aten
CONVERT = torch.ops.prims.convert_element_type.default
VIEWS = (aten.view.default, aten._unsafe_view.default, aten.reshape.default)
SCATTERS = (aten.slice_scatter.default, aten.select_scatter.default)


class Repeat(NamedTuple):
    """`x`, whose axis `unit` of length one is repeated `times` times and merged with a neighbor to axis `axis`."""

    x: torch.fx.Node
    unit: int
    times: int
    axis: int
    copy: torch.fx.Node


def move_conversions(graph):
    """Rewrite each such conversion and maximum, and what reads each such repeat, on npu; how many."""
    maxima = sum(_narrow_maximum(graph, node) for target in (ROW_MAX, aten.amax.default)
                 for node in graph.find_nodes(op="call_function", target=target))
    maxima += sum(_reduce_joined(graph, node) for node in graph.find_nodes(op="call_function", target=ROW_MAX))
    return maxima + _pass_updates(graph) + _widen_before_turns(graph) + _narrow_before_cats(graph) + _repeat_after(
        graph) + _units_after(graph) + _merge_reshapes(graph) + _reshape_before(graph) + _join_in_readers(
        graph) + _compute_again(graph)


def _compute_again(graph):
    """Compute what a gather takes of a vector apart from what others read, where an op of the elementwise chain that
    makes it reads both the value the chain forks at and what is computed from that: XLA's reshape moves ahead of the
    chain, which is then there twice, and its CSE makes only chains without such an op one again. The reshape of a bf16
    row moves elements, that of an fp32 one none: the value is widened in a kernel of its own. How many."""
    changed = 0
    for n in graph.find_nodes(op="call_function", target=aten.gather.default):
        value, chain = n.args[0], []
        if not get_fake(n, None).is_npu or len(value.users) < 2 or value.meta["val"].squeeze().dim() != 1:
            continue
        stack = [value]
        while stack:
            x = stack.pop()
            if x not in chain and _is_elementwise(x) and x.meta["val"].dim() == value.meta["val"].dim():
                chain.append(x)
                stack += x.all_input_nodes
        starts = {x for y in chain for x in y.all_input_nodes if x not in chain}
        if len(starts) != 1:
            continue
        start = starts.pop()
        while len(after := [x for x in start.users if x in chain]) == 1 and len(after[0].all_input_nodes) == 1:
            start, = after
            chain.remove(start)
        if not any(start in y.all_input_nodes and len(y.all_input_nodes) > 1 for y in chain):
            continue
        if start.target is CONVERT:
            chain.append(start)
        made = {}
        for x in sorted(chain):
            with graph.inserting_before(n):
                made[x] = graph.node_copy(x, lambda y: made.get(y, y))
        if start in made:
            made[start].meta.update(inductor_realize_to_strides=True, npu_own_kernel=True)
        n.replace_input_with(value, made[value])
        changed += 1
    return changed


def _pass_updates(graph):
    """Give what reads a view scatter that writes every element of its result, on npu, the tensor it writes. How many."""
    changed = 0
    for node in [n for target in SCATTERS for n in graph.find_nodes(op="call_function", target=target)]:
        value, update, (dim, _, length) = node.meta["val"], node.args[1], span_of(node)
        if not value.is_npu or length != value.shape[dim] or update.meta["val"].dtype != value.dtype:
            continue
        if node.target is aten.select_scatter.default:
            with graph.inserting_before(node):
                update = _call(graph, aten.unsqueeze.default, update, dim)
        node.replace_all_uses_with(update)
        graph.erase_node(node)
        changed += 1
    return changed


def _widen_before_turns(graph):
    """Widen what a transpose that keeps an axis of length one is of, and not its result, where nothing else reads that
    and one view alone reads the widened tensor: XLA's ReshapeMover has a transpose and a reshape after an elementwise
    op that reshapes alone read. A copy of the transpose is none to XLA. How many."""
    changed = 0
    for node in graph.find_nodes(op="call_function", target=CONVERT):
        views, x = [], node.args[0]
        while len(x.users) == 1 and (x.target is aten.clone.default or is_view_node(x)) and (
                x.meta["val"].numel() == x.args[0].meta["val"].numel()):
            views.append(x)
            x = x.args[0]
        turn = next((view for view in views if view.target is not aten.clone.default), None)
        if turn is None or turn.target is not aten.permute.default or not get_fake(node, None).is_npu or (
                not _widens(node) or len(node.users) != 1 or not _adds_units(next(iter(node.users)))):
            continue
        shape = turn.args[0].meta["val"].shape
        axes = [d % len(shape) for d in turn.args[1] if shape[d] != 1]
        if 1 not in shape or axes == sorted(axes):
            continue
        with graph.inserting_before(node):
            made = _call(graph, CONVERT, x, node.args[1])
            made.meta = {**node.meta, "val": made.meta["val"]}
            for view in reversed(views):
                if view.target is not aten.clone.default:
                    made = _call(graph, view.target, made, *view.args[1:], **view.kwargs)
        node.replace_all_uses_with(made)
        for old in (node, *views):
            graph.erase_node(old)
        changed += 1
    return changed


def _widens(node):
    """Whether `node` converts a floating tensor to a wider floating type."""
    new, old = node.meta["val"].dtype, node.args[0].meta["val"].dtype
    return new.is_floating_point and old.is_floating_point and new.itemsize > old.itemsize


def _narrow_before_cats(graph):
    """Rewrite each such conversion; how many."""
    changed = 0
    for node in graph.find_nodes(op="call_function", target=CONVERT):
        views, n = [], node.args[0]
        while is_view_node(n) and len(n.users) == 1 and n.meta["val"].numel() == n.args[0].meta["val"].numel():
            views.append(n)
            n = n.args[0]
        value = get_fake(node, None)
        if n.target is not aten.cat.default or len(n.users) != 1 or not value.is_npu or (
                value.dtype.itemsize >= get_fake(n, None).dtype.itemsize):
            continue
        with graph.inserting_before(n):
            parts = [_call(graph, CONVERT, part, node.args[1]) for part in n.args[0]]
            made = _call(graph, n.target, parts, *n.args[1:])
        with graph.inserting_before(node):
            for view in reversed(views):
                made = _call(graph, view.target, made, *view.args[1:], **view.kwargs)
        node.replace_all_uses_with(made)
        for old in (node, *views, n):
            graph.erase_node(old)
        changed += 1
    return changed


def _join_in_readers(graph):
    """Have slices and concatenations along the axis of a concatenation that several of them read join its parts
    themselves, and each of several concatenations, or slices the graph returns, compute one it reads: XLA's simplifier
    takes the one apart, a part it cuts of a padded operand with the pad (npu_cut_in_pad), and its fusion computes the
    other again in each reader. How many were."""
    changed = 0
    for cat in reversed(graph.find_nodes(op="call_function", target=aten.cat.default)):
        value, users = cat.meta["val"], [*cat.users]
        if not value.is_npu or len(users) < 2:
            continue
        axis = lambda n, dim=0: dim % value.dim()
        dim = axis(cat, *cat.args[1:])
        if all(user.target is aten.cat.default and axis(user, *user.args[1:]) == dim or (
                user.target is aten.slice.Tensor and (*user.args, 1)[4 if len(user.args) > 4 else -1] == 1 and axis(
                    user, *user.args[1:2]) == dim and user.meta["val"].numel()) for user in users):
            with graph.inserting_after(cat):
                joined = [_as_dtype(graph, x, value.dtype) for x in cat.args[0]]
            for user in users:
                with graph.inserting_before(user):
                    if user.target is aten.cat.default:
                        parts = [part for x in user.args[0] for part in (joined if x is cat else [x])]
                    else:
                        start = slice(*(*user.args, None, None)[2:4]).indices(value.shape[dim])[0]
                        parts = _parts(graph, joined, dim, start, start + user.meta["val"].shape[dim])
                    made = _call(graph, aten.cat.default, parts, dim) if len(parts) > 1 else parts[0]
                if is_padded(made):
                    for part in {*parts}.difference(joined, user.all_input_nodes):
                        part.meta["npu_cut_in_pad"] = True
                if not made.users:
                    made.meta = {**user.meta, "val": made.meta["val"]}
                user.replace_all_uses_with(made)
                graph.erase_node(user)
            for x in {*joined}.difference(cat.args[0]):
                if not x.users:
                    graph.erase_node(x)
        elif all(user.target is aten.cat.default or user.target is aten.slice.Tensor and all(
                reader.op == "output" for reader in user.users) for user in users):
            for user in users[1:]:
                with graph.inserting_before(user):
                    made = _call(graph, cat.target, *cat.args)
                made.meta = {**cat.meta}
                user.replace_input_with(cat, made)
        else:
            continue
        if not cat.users:
            graph.erase_node(cat)
        changed += 1
    return changed


def _as_dtype(graph, x, dtype):
    """`x`, converted where its dtype is not `dtype`: a cat promotes its parts, which a reader of one has to keep."""
    return x if x.meta["val"].dtype == dtype else _call(graph, CONVERT, x, dtype)


def _parts(graph, joined, dim, start, end):
    """What of the tensors `joined` along `dim` lies between `start` and `end` of their concatenation."""
    parts, at = [], 0
    for x in joined:
        size = x.meta["val"].shape[dim]
        low, high = max(start - at, 0), min(end - at, size)
        if low < high:
            parts.append(x if high - low == size else _call(graph, aten.slice.Tensor, x, dim, low, high))
        at += size
    return parts


def _units_after(graph):
    """Reshape after what computes on one tensor and single elements, and add and drop dimensions of one element once: a
    select is the slice that keeps its dimension, and a view of it (ReshapeMover). What others compute on the reshape
    with (_kept_view) computes on it too. What was moved before one view may go before the next. How many were moved."""
    changed, left = 0, [*reversed(graph.nodes)]
    while left:
        node = left.pop()
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor) or not value.is_npu or not value.dim():
            continue
        with graph.inserting_before(node):
            if (chosen := _chosen(node)) is not None:
                x, dim, at = chosen
                made = _call(graph, aten.slice.Tensor, x, dim, at, at + 1)
            elif _adds_units(node) and _adds_units(node.args[0]):
                made = node.args[0].args[0]
            elif (x := _elementwise_of_one(node)) is not None and (
                    node.all_input_nodes == [x] if _adds_units(x) else x.target in VIEWS and all(
                        _gives_way(user, x) for user in x.users)):
                kept = _kept_view(node, x)
                if kept is x:
                    continue
                made = _call(graph, node.target, *torch.fx.map_arg(
                    node.args, lambda n: (kept or x.args[0]) if n is x else n), **node.kwargs)
            else:
                continue
            if made.op == "call_function" and not made.users:
                made.meta = {**node.meta, "val": made.meta["val"]}
                left.append(made)
            if made.meta["val"].shape != value.shape:
                made = _call(graph, aten.reshape.default, made, list(value.shape))
                made.meta = {**node.meta, "val": made.meta["val"]}
        node.replace_all_uses_with(made)
        reads = node.all_input_nodes
        graph.erase_node(node)
        for x in reads:
            while not x._erased and not x.users and is_view_node(x):
                view, x = x, x.args[0]
                graph.erase_node(view)
        changed += 1
    return changed


def _kept_view(node, x):
    """The view that adds or drops dimensions of one element of what `x`, such a view too, does, where an elementwise op
    of several tensors before `node`, which reads `x`, or after it reads that view: XLA has one reshape for both, and
    `node`, unless it converts, computes on it. None elsewhere."""
    if node.target is CONVERT or not _adds_units(x):
        return None
    return next((view for view in x.args[0].users if _adds_units(view) and not node < view and any(
        torch.Tag.pointwise in getattr(user.target, "tags", ()) and len(
            [n for n in user.all_input_nodes if n.meta["val"].dim()]) > 1 for user in view.users)), None)


def _gives_way(node, view):
    """Whether `node` computes on `view` and single elements alone, and converts nothing but widens a part of a tensor or
    what transposes alone read: XLA has the reshape after it where that is so of all that reads that (ReshapeMover)."""
    return (node.target is not CONVERT or _widens_part(node, view) or _widens(node) and all(
        user.target is aten.permute.default for user in node.users)) and _elementwise_of_one(node) is view and all(
        n is view or not n.meta["val"].dim() for n in node.all_input_nodes)


def _widens_part(node, view):
    """Whether conversion `node` widens `view`, a view in other dimensions of a slice or a part of a split."""
    source = view.args[0]
    while source.target is aten.clone.default:
        source = source.args[0]
    is_part = source.target is aten.slice.Tensor or source.target is operator.getitem and (
        source.args[0].target is aten.split_with_sizes.default)
    return is_part and _sizes(view.meta["val"].shape) != _sizes(source.meta["val"].shape) and (
        node.meta["val"].dtype.itemsize > view.meta["val"].dtype.itemsize)


def _chosen(node):
    """(tensor, dimension, place) of what a select or an unbind takes, else None."""
    if node.target is aten.select.int:
        x, dim, at = node.args
    elif node.target is operator.getitem and node.args[0].target is aten.unbind.int:
        (x, dim), at = (*node.args[0].args, 0)[:2], node.args[1]
    else:
        return None
    shape = x.meta["val"].shape
    return (x, dim % len(shape), at % shape[dim]) if isinstance(at, int) else None


def _adds_units(node):
    """Whether `node` is a view of a tensor that differs in its dimensions of one element alone, or a transpose that
    moves only such, a reshape to XLA."""
    if node.target is aten.permute.default:
        shape = node.args[0].meta["val"].shape
        kept = [d % len(shape) for d in node.args[1] if shape[d] != 1]
        return kept == sorted(kept)
    return node.target in (*VIEWS, aten.unsqueeze.default, aten.squeeze.dim, aten.squeeze.dims) and (
        _sizes(node.meta["val"].shape) == _sizes(node.args[0].meta["val"].shape))


def _merge_reshapes(graph):
    """Make one of a reshape and the reshape before the elementwise ops it reads. The ops of one tensor that alone read
    the first come before it, the rest, products with broadcast tensors, after it in the last shape. How many."""
    changed = 0
    for last in [n for n in graph.nodes if n.target in VIEWS and n.meta["val"].is_npu]:
        ops, n, shape = [], last.args[0], list(last.meta["val"].shape)
        while (op := _elementwise_of_one(n)) is not None:
            ops.insert(0, (n, op))
            n = op
        source = n
        while source.target in VIEWS:
            source = source.args[0]
        old = list(n.meta["val"].shape)
        if not ops or _sizes(source.meta["val"].shape) == _sizes(old) or _sizes(old) == _sizes(shape):
            continue
        before = 0
        while before < len(ops) and len(ops[before][0].all_input_nodes) == 1 and len(n.users) == 1 and (
                len(ops[before][0].users) == 1):
            before += 1
        rest = ops[before:]
        others = {x for op, large in rest for x in op.all_input_nodes if x is not large and x.meta["val"].dim()}
        shapes = {x: _reshaped(list(x.meta["val"].shape), old, shape) for x in others}
        if None in shapes.values() or rest and all(len(op.all_input_nodes) == 1 for op, _ in rest):
            continue
        with graph.inserting_before(last):
            made = source
            for i, (op, large) in enumerate(ops):
                if i == before:
                    made = _call(graph, aten.reshape.default, made, shape)
                made = _call(graph, op.target, *torch.fx.map_arg(op.args, lambda x: made if x is large else (
                    _call(graph, aten.reshape.default, x, shapes[x]) if x in shapes else x)), **op.kwargs)
                made.meta = {**op.meta, "val": made.meta["val"]}
            if not rest:
                made = _call(graph, aten.reshape.default, made, shape)
        last.replace_all_uses_with(made)
        graph.erase_node(last)
        for op, _ in reversed(ops):
            if not op.users:
                graph.erase_node(op)
        changed += 1
    return changed


def _reshape_before(graph):
    """Compute in its last shape what a reshape reads, where elementwise ops of several views and a broadcast tensor
    make it: the views are one with the reshape, and what is read elsewhere too is computed twice, as XLA does before
    its movers (tpu-broadcast-rewriter). How many."""
    changed = 0
    for last in [n for n in graph.nodes if n.target in VIEWS and n.meta["val"].is_npu and any(
            user.target not in VIEWS for user in n.users)]:
        first = _unviewed(last)
        old, new = list(first.meta["val"].shape), list(last.meta["val"].shape)
        ops, leaves, small, stack = set(), set(), set(), [first]
        while stack:
            n = stack.pop()
            if n in ops or n in leaves:
                continue
            if not _is_elementwise(n):
                leaves.add(n)
                continue
            ops.add(n)
            for x in n.all_input_nodes:
                if list(x.meta["val"].shape) == old:
                    stack.append(x)
                elif x.meta["val"].dim():
                    small.add(x)
        if _sizes(old) == _sizes(new) or not small or len(leaves) < 2 or all(n.target not in VIEWS for n in leaves):
            continue
        parts = {x: _spread(list(x.meta["val"].shape), old, new) for x in small}
        if None in parts.values():
            continue
        made = {}
        with graph.inserting_before(last):
            for n in [n for n in graph.nodes if n in ops or n in leaves or n in small]:
                if n in leaves:
                    made[n] = _call(graph, aten.reshape.default, _unviewed(n), new)
                elif n in small:
                    made[n] = n
                    for target, shape in parts[n]:
                        made[n] = _call(graph, target, made[n], shape)
                else:
                    made[n] = _call(graph, n.target, *torch.fx.map_arg(n.args, lambda x: made.get(x, x)), **n.kwargs)
                    made[n].meta = {**n.meta, "val": made[n].meta["val"]}
        last.replace_all_uses_with(made[first])
        for n in reversed([n for n in graph.nodes if n in ops or n.target in VIEWS]):
            if not n.users:
                graph.erase_node(n)
        changed += 1
    return changed


def _unviewed(node):
    """What `node` is a view of, itself where it is none."""
    while node.target in VIEWS:
        node = node.args[0]
    return node


def _is_elementwise(node):
    """Whether `node` is a conversion or a pointwise op."""
    return node.target is CONVERT or torch.Tag.pointwise in getattr(node.target, "tags", ())


def _spread(shape, old, new):
    """The reshapes and the expand, as (op, shape), that make a tensor of `shape`, broadcast to `old`, one broadcast to
    `new`, `old` in another shape: it is repeated within a dimension of `new` alone. None where a dimension of one does
    not hold whole ones of the other."""
    ends = lambda sizes: {math.prod(sizes[:i + 1]) for i in range(len(sizes))}
    cuts = sorted(ends(old) | ends(new))
    if any(b % a for a, b in zip(cuts, cuts[1:])):
        return None
    shape, fine, narrow, wide = [1] * (len(old) - len(shape)) + shape, [], [], []
    for start, end in zip([1, *cuts], cuts):
        at = next(i for i in range(len(old)) if end <= math.prod(old[:i + 1]))
        fine.append(end // start)
        narrow.append(fine[-1] if shape[at] == old[at] else 1)
    made, at = [], 0
    for size in new:
        first, product = at, 1
        while product < size:
            product, at = product * fine[at], at + 1
        part = narrow[first:at]
        wide += fine[first:at] if math.prod(part) != 1 else part
        made.append(size if math.prod(part) != 1 else 1)
    if wide == narrow:
        return [(aten.reshape.default, made)]
    return [(aten.reshape.default, narrow), (aten.expand.default, wide), (aten.reshape.default, made)]


def _elementwise_of_one(node):
    """The tensor of its own shape an elementwise `node` computes on, where the others it reads are broadcast to it."""
    if node.target is not CONVERT and torch.Tag.pointwise not in getattr(node.target, "tags", ()):
        return None
    value = node.meta["val"]
    large = [n for n in node.all_input_nodes if n.meta["val"].numel() == value.numel()]
    return large[0] if len(large) == 1 and large[0].meta["val"].shape == value.shape else None


def _sizes(shape):
    """The dimensions of `shape` that are not one."""
    return [n for n in shape if n != 1]


def _reshaped(shape, old, new):
    """The shape of a tensor of `shape`, broadcast to `old`, once `old` is reshaped to `new`, else None."""
    shape, made, i, j = [1] * (len(old) - len(shape)) + shape, [], 0, 0
    while i < len(old) or j < len(new):
        rows, columns = old[i:i + 1], new[j:j + 1]
        while math.prod(rows) != math.prod(columns):
            if math.prod(rows) < math.prod(columns):
                rows = old[i:i + len(rows) + 1]
            else:
                columns = new[j:j + len(columns) + 1]
        part = shape[i:i + len(rows)]
        if part != rows and math.prod(part) != 1:
            return None
        made += columns if part == rows else [1] * len(columns)
        i, j = i + len(rows), j + len(columns)
    return made


def _narrow_maximum(graph, node):
    """Take the maximum `node` of a tensor widened to another floating type of the tensor itself, and widen it: XLA has
    no reduce-window then, as a conversion lies between the reduce and its broadcast. Whether it was one."""
    wide, value = node.args[0], get_fake(node, None)
    if not value.is_npu or wide.target is not CONVERT:
        return False
    source, dtype = wide.args[0], get_fake(wide.args[0], None).dtype
    if not dtype.is_floating_point or dtype.itemsize >= value.dtype.itemsize:
        return False
    with graph.inserting_before(node):
        rows = node.target is ROW_MAX
        made = _call(graph, aten.amax.default, source, *(([folded(node)], True) if rows else node.args[1:]))
        made = _call(graph, CONVERT, made, value.dtype)
        made = _call(graph, aten.expand.default, made, list(value.shape)) if rows else made
    node.replace_all_uses_with(made)
    graph.erase_node(node)
    return True


def _reduce_joined(graph, node):
    """Take the row_max `node` of a concatenation of the rows by a reduce: XLA reduces each of its parts (separate_scatters),
    so no reduce stands before the broadcast to be a reduce-window with it. So that over another dimension of what is
    computed on a tensor made of parts with a dimension of one, which XLA folds with it. Whether it was one."""
    joined, value = node.args[0], get_fake(node, None)
    if folded(node) != -1:
        parts = (aten.cat.default, aten.slice_scatter.default)
        while _is_elementwise(joined) and joined.target not in parts:
            joined = max(joined.all_input_nodes, key=lambda x: get_fake(x, None).numel())
        if not value.is_npu or joined.target not in parts or 1 not in value.shape:
            return False
        return _reduce(graph, node)
    dim = (joined.args[1] if len(joined.args) > 1 else 0) if joined.target is aten.cat.default else None
    if not value.is_npu or dim is None or dim % value.dim() != value.dim() - 1:
        return False
    return _reduce(graph, node)


def _reduce(graph, node):
    """Put a reduce and a broadcast for the row_max `node`."""
    value = get_fake(node, None)
    with graph.inserting_before(node):
        made = _call(graph, aten.amax.default, node.args[0], [folded(node)], True)
        made = _call(graph, aten.expand.default, made, list(value.shape))
    node.replace_all_uses_with(made)
    graph.erase_node(node)
    return True


def span_of(node):
    """(dimension, first element, how many) that scatter `node` writes."""
    value, dim = node.meta["val"], node.args[2] if len(node.args) > 2 else 0
    dim %= value.dim()
    if node.target is aten.select_scatter.default:
        return dim, node.args[3] % value.shape[dim], 1
    start = node.args[3] if len(node.args) > 3 and node.args[3] is not None else 0
    return dim, min(start % value.shape[dim] if start < 0 else start, value.shape[dim]), node.args[1].meta[
        "val"].shape[dim]


def _call(graph, target, *args, **kwargs):
    """A call of `target`, with its value for the passes after."""
    node = graph.call_function(target, args, kwargs)
    values = torch.fx.map_arg((args, kwargs), lambda x: x.meta["val"])
    node.meta["val"] = target(*values[0], **values[1])
    return node


def repeat(node):
    """The Repeat `node` is the reshape of, else None."""
    copy = node.args[0] if node.target in VIEWS else None
    wide = copy.args[0] if copy is not None and copy.target is aten.clone.default else copy
    if wide is None or wide.target is not aten.expand.default:
        return None
    x, small, large, merged = wide.args[0], *(list(n.meta["val"].shape) for n in (wide.args[0], wide, node))
    grown = [d for d, n in enumerate(large) if len(small) == len(large) and small[d] != n]
    if len(grown) != 1:
        return None
    unit = grown[0]
    for axis in (unit - 1, unit):
        if 0 <= axis < len(large) - 1 and merged == [*large[:axis], large[axis] * large[axis + 1], *large[axis + 2:]]:
            return Repeat(x, unit, large[unit], axis, copy)
    return None


def _repeat_after(graph):
    """Compute each npu op before the repeat of what it reads: an elementwise one of tensors repeated alike and single
    elements, and a reduction of other axes. How many."""
    changed = 0
    for node in list(graph.nodes):
        value, tags = node.meta.get("val"), getattr(node.target, "tags", ())
        is_elementwise = node.target is CONVERT or torch.Tag.pointwise in tags
        if not isinstance(value, torch.Tensor) or not value.is_npu or not (
                is_elementwise or torch.Tag.reduction in tags):
            continue
        large = [n for n in node.all_input_nodes if n.meta["val"].numel() != 1]
        repeats = [repeat(n) for n in large]
        if not repeats or None in repeats or len({r[1:4] for r in repeats}) != 1:
            continue
        _, unit, times, axis, _ = repeats[0]
        args = torch.fx.map_arg(node.args, lambda n: repeats[large.index(n)].x if n in large else n)
        if is_elementwise:
            if len({r.x.meta["val"].shape for r in repeats}) != 1 or any(
                    n.meta["val"].shape != value.shape for n in large):
                continue
        elif len(args) > 1 and isinstance(args[1], (list, tuple)) and args[1]:
            dims = [d % large[0].meta["val"].dim() for d in args[1]]
            if axis in dims:
                continue
            dims = [d + (d > axis) for d in dims]
            args = (args[0], dims, *args[2:])
            if len(args) < 3 or not args[2]:
                unit, axis = (d - sum(r < d for r in dims) for d in (unit, axis))
        else:
            continue
        with graph.inserting_before(node):
            made = _call(graph, node.target, *args, **node.kwargs)
            shape = list(made.meta["val"].shape)
            shape[unit] = times
            wide = _call(graph, aten.expand.default, made, shape)
            copy = _call(graph, aten.clone.default, wide, memory_format=torch.contiguous_format)
            after = _call(graph, aten.reshape.default, copy, list(value.shape))
        for new in (made, wide, copy, after):
            new.meta = {**node.meta, "val": new.meta["val"]}
        node.replace_all_uses_with(after)
        graph.erase_node(node)
        changed += 1
    return changed
