"""The post-grad pass separate_scatters: a view scatter that cuts a tile of memory is a kernel that reads its operands
from memory, as XLA fuses nothing into such a dynamic-update-slice, a slice a broadcast repeats is one too, a scatter
that writes half a dimension or more is a concatenation with the rest, one into a tensor of one value is its update
padded, rows gathered from one row are a repeat of it, a repeat whose reshape cuts tiles, across which XLA fuses
nothing, is a kernel of its own, a gather of several rows picks by one list of places, a reduction of what a cat joins
is one of each part, one of dimensions a reshape merges folds them as they were, and rows or elements written into a
tensor of one value are one kernel with it. Concatenations nested along one dimension are one, those along another
that a reduction reads are joined apart. 64-bit places made fp32 are a kernel before what repeats them."""

import functools
import itertools
import math

import torch
from torch._dynamo.utils import counters
from torch._inductor.fx_utils import get_fake

from pytorchsim import config
from pytorchsim.frontend.decomposition.gather_rows import PACK, PICK, row_bits
from pytorchsim.frontend.postgrad.move_conversions import CONVERT, SCATTERS, _as_dtype, repeat, span_of

aten = torch.ops.aten
PARTS = (aten.slice.Tensor, aten.select.int)
RESHAPES = (aten.unsqueeze.default, aten.squeeze.dim, aten.reshape.default, aten.view.default)
PUTS = (aten.index_put.default, aten.index_put_.default)
ROW_PUTS = (aten.scatter.value, aten.scatter.src)
SUBLANES = 8
COMBINE = {aten.amax.default: aten.maximum.default, aten.amin.default: aten.minimum.default,
           aten.sum.dim_IntList: aten.add.Tensor}


def separate_scatters(graph):
    """Rewrite each such scatter, slice and repeat on npu; how many."""
    changed = sum(_read_copied(graph, node) for node in graph.find_nodes(op="call_function", target=aten.copy.default)
                  if get_fake(node.args[1], None).is_npu and _same(node, node.args[1]))
    changed += sum(_join_once(graph, node) for node in graph.find_nodes(op="call_function", target=aten.cat.default)
                   if get_fake(node, None).is_npu)
    for node in list(graph.nodes):
        value = get_fake(node, None)
        if not isinstance(value, torch.Tensor) or not value.is_npu:
            continue
        if node.target is SCATTERS[0] and _writes_half(node):
            _join_rest(graph, node)
            changed += 1
        elif node.target in SCATTERS and _writes_into_fill(node):
            _pad_update(graph, node)
            changed += 1
        elif node.target in SCATTERS and _cuts_tile(node):
            _read_from_memory(graph, node)
            changed += 1
        elif node.target is aten.clone.default and node.args[0].target in PARTS and _is_repeated(node):
            _keep_slice(graph, node)
            changed += 1
        elif node.target is CONVERT and _widens_places(node) and _is_expanded(node):
            _own(node)
            changed += 1
        elif node.target is aten.index.Tensor and _gathers_one(node):
            _repeat_one(graph, node)
            changed += 1
        elif node.target in PUTS and (rows := _put_in_filled(node)):
            _fill_and_put(graph, node, *rows)
            changed += 1
        elif node.target in ROW_PUTS and _puts_places(node):
            _fill_and_put_places(graph, node)
            changed += 1
        elif node.target is aten.gather.default and _gathers_of_rows(node):
            _pick_from_list(graph, node)
            changed += 1
        elif (repeated := repeat(node)) and _cuts_tiles(node, repeated):
            _own(repeated.copy)
            changed += 1
    reduced = sum(_reduce_parts(graph, node) for op in COMBINE for node in
                  graph.find_nodes(op="call_function", target=op) if get_fake(node, None).is_npu)
    counters["inductor"]["npu_reduced_parts"] += reduced
    unmerged = sum(_fold_unmerged(graph, node) for op in (aten.mean.dim, *COMBINE) for node in
                   graph.find_nodes(op="call_function", target=op) if get_fake(node, None).is_npu)
    counters["inductor"]["npu_folded_unmerged"] += unmerged
    return changed + reduced + unmerged + _join_apart(graph)


def _put_in_filled(node):
    """(index, values, rows, fill) where `node` writes rows at an index into a matrix, but for dimensions of one, of one
    value, which nothing else reads if it is written in place; else None."""
    (made, places, values), rest = node.args[:3], node.args[3:]
    at = [(d, index) for d, index in enumerate(places) if index is not None]
    if made.target is not aten.full.default or isinstance(made.args[1], torch.fx.Node) or any(
            rest) or len(at) != 1 or (
            node.target is aten.index_put_.default and len(made.users) != 1):
        return None
    (dim, index), shape = at[0], get_fake(made, None).shape
    index_val = get_fake(index, None)
    if not all(isinstance(n, int) for n in (*shape, *index_val.shape)):
        return None
    large = [d for d, n in enumerate(shape) if n != 1]
    if large != [dim, len(shape) - 1] or index_val.dtype in (torch.bool, torch.uint8) or index_val.dim() != 1 or (
            index_val.numel() == 1 or get_fake(values, None).numel() != index_val.numel() * shape[-1]):
        return None
    return index, values, shape[dim], made.args[1]


def _fill_and_put(graph, node, index, values, rows, fill):
    """Replace `node` by torchsim.filled_rows, which XLA has as one fusion."""
    shape = list(get_fake(node, None).shape)
    with graph.inserting_before(node):
        taken = _call(graph, aten.reshape.default, values, [get_fake(index, None).numel(), shape[-1]])
        made = _call(graph, torch.ops.torchsim.filled_rows.default, _places(graph, index, node), taken, rows, fill)
        made = _call(graph, aten.reshape.default, made, shape)
    node.replace_all_uses_with(made)
    graph.erase_node(node)


def _places(graph, index, node):
    """`index` in 32 bits for scatter `node`, one outside them the nearest they have, which is outside every tensor too;
    converted once for all that write at it: XLA's conversion is one value."""
    if get_fake(index, None).dtype == torch.int32:
        return index
    bound = torch.iinfo(torch.int32)
    for kept in index.users:
        if kept.target is aten.clamp.default and kept.args[1:] == (bound.min, bound.max):
            made = next((x for x in kept.users if x.target is CONVERT and x.args[1] == torch.int32 and x < node), None)
            if made:
                return made
    return _call(graph, CONVERT, _call(graph, aten.clamp.default, index, bound.min, bound.max), torch.int32)


def _puts_places(node):
    """Whether scatter `node` writes at several places a row, or of one row, into a tensor of one value."""
    made, dim, index = node.args[:3]
    shape, places = get_fake(made, None).shape, get_fake(index, None).shape
    return (made.target is aten.full.default and not isinstance(made.args[1], torch.fx.Node) and not node.kwargs
            and all(isinstance(n, int) for n in (*shape, *places)) and 0 < len(shape) and math.prod(shape) < 1 << 31
            and math.prod(places) > 0 and places[dim] > 1)


def _fill_and_put_places(graph, node):
    """Replace scatter `node` by torchsim.filled_rows of rows of one element, the scattered dimension the major one, as
    XLA's scatter of one list of places, and what reads it by a view of that."""
    made, dim, index, written = node.args
    value = get_fake(node, None)
    shape, places, dim = [*value.shape], [*get_fake(index, None).shape], dim % value.dim()
    count, order = math.prod(places), [dim, *(d for d in range(len(shape)) if d != dim)]
    new = node.prev
    with graph.inserting_before(node):
        at = _call(graph, aten.reshape.default, _flat_places(graph, node, index, shape, dim, order), [count])
        if isinstance(written, torch.fx.Node):
            for d, n in enumerate(places):
                if get_fake(written, None).shape[d] != n:
                    written = _call(graph, aten.slice.Tensor, written, d, 0, n)
            written = _call(graph, aten.reshape.default, written, [count, 1])
        else:
            written = _filled(graph, [count, 1], written, value)
        row = _call(graph, torch.ops.torchsim.filled_rows.default, at, written, value.numel(), made.args[1], False)
        row = _call(graph, aten.reshape.default, row, [shape[d] for d in order])
        if order != sorted(order):
            row = _call(graph, aten.permute.default, row, [order.index(d) for d in range(len(order))])
    while (new := new.next) is not node:
        new.meta = {**node.meta, **new.meta}
    node.replace_all_uses_with(row)
    graph.erase_node(node)


def _flat_places(graph, node, index, shape, dim, order):
    """The place in the list of elements of `shape`, its dimensions in `order`, of each of `index` along `dim`, -1 where
    one is outside, by XLA's vector of a coordinate a dimension, each made by a kernel of its own; of one row, whose
    other coordinates are 0, its own. The size and the stride of each dimension are constants of the kernel that reads
    the vector, as XLA's."""
    places = [*get_fake(index, None).shape]
    number = lambda size, n: _filled(graph, size, n, get_fake(index, None).new_empty(0, dtype=torch.int32))
    coordinates, zeros = [], None
    for d, n in enumerate(shape):
        if d == dim:
            one = _places(graph, index, node)
        elif n == 1:
            one = zeros = zeros or _own(number(places, 0))
        else:
            one = _iota(graph, places[d], index)
            one = _call(graph, aten.reshape.default, one, [-1 if e == d else 1 for e in range(len(shape))])
            one = _own(_call(graph, aten.clone.default, _call(graph, aten.expand.default, one, places)))
        coordinates.append(_call(graph, aten.unsqueeze.default, one, len(shape)))
    if len(coordinates) == 1:
        return _places(graph, index, node)
    vector = _call(graph, aten.cat.default, coordinates, len(shape))
    if math.prod(shape) == shape[dim]:
        _own(vector)
        taken = [_call(graph, aten.select.int, vector, len(shape), d) for d in range(len(shape))]
        inside = [_call(graph, aten.eq.Scalar, one, 0) for d, one in enumerate(taken) if d != dim]
        inside, flat = functools.reduce(lambda x, y: _call(graph, aten.logical_and.default, x, y), inside), taken[dim]
        return _call(graph, aten.where.self, inside, flat, number(places, -1))
    axis = _call(graph, aten.expand.default, _iota(graph, len(shape), index), [*places, len(shape)])
    per_dim = lambda numbers: functools.reduce(lambda made, d: _call(
        graph, aten.where.self, _call(graph, aten.eq.Scalar, axis, d), number([1], numbers[d]), made),
        range(1, len(numbers)), number([1], numbers[0]))
    strides = [math.prod(shape[e] for e in order[order.index(d) + 1:]) for d in range(len(shape))]
    outside = _call(graph, aten.logical_or.default, _call(graph, aten.lt.Scalar, vector, 0),
                    _call(graph, aten.ge.Tensor, vector, per_dim(shape)))
    outside = _call(graph, aten.any.dim, outside, len(shape))
    flat = _call(graph, aten.mul.Tensor, vector, per_dim(strides))
    flat = graph.call_function(aten.sum.dim_IntList, (flat, [len(shape)]), {"dtype": torch.int32})
    flat.meta["val"] = get_fake(index, None).new_empty(places, dtype=torch.int32)
    return _call(graph, aten.where.self, outside, number(places, -1), flat)


def _iota(graph, length, index):
    """The first `length` numbers in 32 bits, on the device of `index`."""
    made = graph.call_function(torch.ops.prims.iota.default, (length,), {
        "start": 0, "step": 1, "dtype": torch.int32, "device": get_fake(index, None).device, "requires_grad": False})
    made.meta["val"] = get_fake(index, None).new_empty(length, dtype=torch.int32)
    return made


def _filled(graph, size, value, like):
    """A tensor of `size` of one `value`, of the type and device of the fake tensor `like`."""
    made = graph.call_function(aten.full.default, (size, value), {
        "dtype": like.dtype, "layout": torch.strided, "device": like.device, "pin_memory": False})
    made.meta["val"] = like.new_empty(size)
    return made


def _gathers_one(node):
    """Whether index `node` takes, by one tensor of places, from a leading dimension of one element."""
    source, indices = get_fake(node.args[0], None), node.args[1]
    return len(indices) == 1 and source.shape[0] == 1 and not (
        get_fake(indices[0], None).dtype in (torch.bool, torch.uint8))


def _gathers_of_rows(node):
    """Whether gather `node` takes elements of each of several rows, whose places, row and column, 31 bits hold."""
    source, index = (get_fake(x, None).shape for x in (node.args[0], node.args[2]))
    return (len(source) == 2 and node.args[1] % 2 == 1 and source[0] == index[0] > 1
            and row_bits(source[0]) + row_bits(source[1]) <= 31)


def _pick_from_list(graph, node):
    """Have gather `node` pick by one list of packed places, which XLA's tpu_scatter_gather_normalizer makes of those of
    every dimension, and have what reads it read a view of the list picked."""
    source, _, index = node.args[:3]
    shape = [*get_fake(index, None).shape]
    with graph.inserting_before(node):
        places = _call(graph, PACK, index, *get_fake(source, None).shape)
        line = _call(graph, aten.reshape.default, places, [math.prod(shape)])
        picked = _call(graph, PICK, source, line)
        made = _call(graph, aten.reshape.default, picked, shape)
    for new in (places, line, picked, made):
        new.meta = {**node.meta, **new.meta}
    node.replace_all_uses_with(made)
    graph.erase_node(node)


def _repeat_one(graph, node):
    """Have what reads index `node` read a repeat of the one row it gathers, which XLA makes of such a gather."""
    source, places = node.args[0], get_fake(node.args[1][0], None)
    row = get_fake(source, None).shape[1:]
    with graph.inserting_before(node):
        if places.dim() != 1:
            source = _call(graph, aten.reshape.default, source, [1] * max(places.dim(), 1) + [*row])
        made = _call(graph, aten.expand.default, source, [*places.shape, *row]) if places.dim() else _call(
            graph, aten.reshape.default, source, [*row])
    node.replace_all_uses_with(made)
    graph.erase_node(node)


def _writes_half(node):
    """Whether slice scatter `node` writes consecutive elements, half of its dimension or more."""
    return (*node.args, 1)[5 if len(node.args) > 5 else -1] == 1 and get_fake(node, None).shape[
        span_of(node)[0]] <= 2 * span_of(node)[2] and get_fake(node.args[1], None).dtype == get_fake(node, None).dtype


def _join_rest(graph, node):
    """Make slice scatter `node` a concatenation of its update and what it leaves beside it, as TorchTPU writes it."""
    into, update = node.args[:2]
    dim, start, length = span_of(node)
    size = get_fake(node, None).shape[dim]
    spans = [(low, high) for low, high in ((0, start), (start + length, size)) if low < high]
    with graph.inserting_before(node):
        parts = [_find(graph, into, dim, *span) for span in spans]
        if None in parts:
            into = _written_part(graph, into) if _cuts_tile(node) else _written_out(into)
            parts = [part or _own(_call(graph, aten.clone.default, _call(graph, aten.slice.Tensor, into, dim, *span)))
                     for part, span in zip(parts, spans)]
        parts.insert(start > 0, update)
        node.replace_all_uses_with(_call(graph, aten.cat.default, parts, dim))
    graph.erase_node(node)


def _written_out(x):
    """`x`, the concatenation it is a part or a shape of, if it is, marked as a buffer; one of a single part and fills
    is a pad, which XLA's slice of it computes itself."""
    source = x
    while source.target in (*PARTS, *RESHAPES):
        source = source.args[0]
    if source.target is aten.cat.default and sum(part.target is not aten.full.default for part in source.args[0]) > 1:
        source.meta["inductor_realize_to_strides"] = True
    return x


def _written_part(graph, into):
    """`into`, which a scatter that cuts a tile writes to, of a buffer where it is a part of a tensor."""
    part = into
    while part.target in RESHAPES:
        part = part.args[0]
    if part.target not in PARTS or get_fake(part, None).numel() == get_fake(part.args[0], None).numel():
        return into
    made, shape = _own(_call(graph, aten.clone.default, part)), list(get_fake(into, None).shape)
    return made if list(get_fake(made, None).shape) == shape else _call(graph, aten.reshape.default, made, shape)


def _find(graph, x, dim, start, end):
    """Elements `start` to `end` along `dim` of `x` where a fill or one part of a concatenation holds them, through
    slices, as XLA's simplifier finds them; else None."""
    shape = [*get_fake(x, None).shape]
    if x.target is aten.full.default:
        return _call_like(graph, x, [end - start if d == dim else n for d, n in enumerate(shape)])
    if x.target is aten.cat.default and (x.args[1] if len(x.args) > 1 else 0) % len(shape) == dim:
        at = 0
        for part in x.args[0]:
            size = get_fake(part, None).shape[dim]
            if at <= start and end <= at + size:
                return _find(graph, part, dim, start - at, end - at) or (part if end - start == size else _call(
                    graph, aten.slice.Tensor, part, dim, start - at, end - at))
            at += size
        return None
    if x.target is aten.slice.Tensor and (*x.args, 1)[4 if len(x.args) > 4 else -1] == 1:
        cut = (x.args[1] if len(x.args) > 1 else 0) % len(shape)
        first = slice(*(*x.args, None, None)[2:4]).indices(get_fake(x.args[0], None).shape[cut])[0]
        if cut == dim:
            return _find(graph, x.args[0], dim, start + first, end + first)
        made = _find(graph, x.args[0], dim, start, end)
        return made and _call(graph, aten.slice.Tensor, made, cut, first, first + shape[cut])
    return None


def _call_like(graph, fill, shape):
    """The fill `fill` in `shape`."""
    node = graph.call_function(fill.target, (shape, *fill.args[1:]), fill.kwargs)
    node.meta["val"] = get_fake(fill, None).new_empty(shape)
    return node


def _writes_into_fill(node):
    """Whether scatter `node` writes a run of a tensor of one value."""
    made, value = node.args[0], get_fake(node, None)
    return (made.target is aten.full.default and not isinstance(made.args[1], torch.fx.Node)
            and all(isinstance(n, int) for n in value.shape) and (len(node.args) < 6 or node.args[5] == 1)
            and get_fake(node.args[1], None).dtype == value.dtype)


def _pad_update(graph, node):
    """Make scatter `node` its update padded with the value around it, as XLA's simplifier does: a kernel of its own
    where another scatter writes into it."""
    value, (dim, start, length) = get_fake(node, None), span_of(node)
    update = node.args[1]
    with graph.inserting_before(node):
        if node.target is aten.select_scatter.default:
            update = _call(graph, aten.unsqueeze.default, update, dim)
        pads = [0, 0] * (value.dim() - 1 - dim) + [start, value.shape[dim] - start - length]
        made = _call(graph, aten.constant_pad_nd.default, update, pads, node.args[0].args[1])
    made.meta = {**node.meta, **made.meta}
    if any(user.target in SCATTERS and user.args[0] is node for user in node.users):
        _own(made)
    node.replace_all_uses_with(made)
    graph.erase_node(node)


def _cuts_tile(node):
    """Whether scatter `node` cuts a tile, of 8 elements of the dimension before the last and the lanes of the last."""
    value, (dim, start, length) = get_fake(node, None), span_of(node)
    tile = {value.dim() - 1: int(config.CONFIG_MACHINE.vector_lanes), value.dim() - 2: SUBLANES}.get(dim, 1)
    return length < value.shape[dim] and (start % tile != 0 or length % tile != 0)


def _read_from_memory(graph, node):
    """Make what scatter `node` writes a buffer, and the part of a tensor it writes to one too."""
    into, update = node.args[:2]
    if update.op == "call_function" and update.target not in (*SCATTERS, *PARTS):
        _own(update)
    with graph.inserting_before(node):
        node.update_arg(0, _written_part(graph, into))


def _read_copied(graph, node):
    """Have what reads `node`, a copy of a whole tensor as it is, read that, for XLA has no such op; a result of the graph
    stays a tensor of its own. Whether any did."""
    read = node.replace_all_uses_with(node.args[1], delete_user_cb=lambda user: user.op != "output")
    if not node.users:
        graph.erase_node(node)
    return bool(read)


def _same(node, other):
    """Whether two graph nodes hold tensors of one shape and dtype."""
    one, two = get_fake(node, None), get_fake(other, None)
    return one.shape == two.shape and one.dtype == two.dtype


def _reduce_parts(graph, node):
    """Make reduction `node` one of each part a cat joins along a dimension it folds, itself or reshaped, as XLA's
    simplifier does; whether it did. XLA sums narrow types in 32 bits, and that conversion is between the two."""
    value, made = (get_fake(n, None) for n in (node.args[0], node))
    folded = {d % value.dim() for d in (node.args[1] if len(node.args) > 1 else ()) or range(value.dim())}
    cat = node.args[0]
    while cat.target in RESHAPES:
        cat = cat.args[0]
    if cat.target is not aten.cat.default or made.dtype != value.dtype or (
            node.target is aten.sum.dim_IntList and value.dtype.itemsize < 4):
        return False
    whole = get_fake(cat, None).shape
    dim = (cat.args[1] if len(cat.args) > 1 else 0) % len(whole)
    at = [d for d in folded if value.shape[d] == whole[dim] and value.shape[:d].numel() == whole[:dim].numel()]
    if not at:
        return False
    with graph.inserting_before(node):
        parts = [_call(graph, aten.reshape.default, _as_dtype(graph, part, value.dtype), [
            *value.shape[:at[0]], get_fake(part, None).shape[dim], *value.shape[at[0] + 1:]]) for part in cat.args[0]]
        folds = [_call(graph, node.target, part, *node.args[1:]) for part in parts]
        node.replace_all_uses_with(functools.reduce(lambda a, b: _call(graph, COMBINE[node.target], a, b), folds))
    graph.erase_node(node)
    return True


def _fold_unmerged(graph, node):
    """Make reduction `node` one of what a reshape that merges dimensions it folds reads, computed from that by the same
    elementwise ops, as XLA's simplifier does; whether it did."""
    value, ops, merged = get_fake(node.args[0], None), [], node.args[0]
    while _is_elementwise(merged) and len(merged.all_input_nodes) == 1 and (
            get_fake(merged.args[0], None).shape == value.shape):
        ops.append(merged)
        merged = merged.args[0]
    if merged.target not in RESHAPES or any(op.kwargs for op in (node, *ops)):
        return False
    folded = {d % value.dim() for d in (node.args[1] if len(node.args) > 1 else ()) or range(value.dim())}
    source = merged.args[0]
    ends = lambda shape: [math.prod(shape[:d + 1]) for d in range(len(shape))]
    shape, sizes = [*get_fake(source, None).shape], [*value.shape]
    if not all(type(n) is int and n for n in (*shape, *sizes)):
        return False
    after, dims, split = ends(sizes), [], False
    for d, end in enumerate(ends(shape)):
        into = next((i for i, stop in enumerate(after) if stop >= end and sizes[i] != 1), None)
        if shape[d] == 1 or into is None:
            continue
        if shape[d] != sizes[into] and into not in folded:
            return False
        split |= shape[d] != sizes[into]
        if into in folded:
            dims.append(d)
    if not split or math.prod(shape[d] for d in dims) != math.prod(sizes[d] for d in folded):
        return False
    with graph.inserting_before(node):
        for op in reversed(ops):
            source = _call(graph, op.target, source, *op.args[1:])
        made = _call(graph, node.target, source, dims, False, *node.args[3:])
        made = _call(graph, aten.reshape.default, made, [*get_fake(node, None).shape])
    node.replace_all_uses_with(made)
    graph.erase_node(node)
    return True


def _join_once(graph, cat):
    """Have `cat` join the parts of each concatenation along its dimension that it joins, whatever else reads that:
    concat(x, concat(y, z)) is concat(x, y, z) to XLA (AlgebraicSimplifier::HandleConcatenate). Whether it did."""
    axis = lambda x: (x.args[1] if len(x.args) > 1 else 0) % get_fake(cat, None).dim()
    inner = [part for part in cat.args[0] if part.target is aten.cat.default and axis(part) == axis(cat)]
    cat.args = ([x for part in cat.args[0] for x in (part.args[0] if part in inner else [part])], *cat.args[1:])
    for part in dict.fromkeys(inner):
        if not part.users:
            graph.erase_node(part)
    return bool(inner)


def _join_apart(graph):
    """Have the elementwise ops that lead to a reduction read a concatenation with a unit dimension, one part of which
    is a concatenation along another, joined of that part as a kernel of its own, and of a kernel more of each other
    part that is one: XLA computes them without the unit dimension, and fuses nothing through that reshape. How many."""
    changed = 0
    for cat in graph.find_nodes(op="call_function", target=aten.cat.default):
        value, dim = get_fake(cat, None), cat.args[1] if len(cat.args) > 1 else 0
        inner = [part for part in cat.args[0] if part.target is aten.cat.default and (
            part.args[1] if len(part.args) > 1 else 0) % value.dim() != dim % value.dim()]
        users = [user for user in cat.users if _is_elementwise(user) and _leads_to_reduction(user)]
        if not value.is_npu or 1 not in value.shape or not inner or not users:
            continue
        with graph.inserting_before(min(users)):
            parts = [_own(_call(graph, aten.clone.default, part)) if part in inner else _own(
                _call(graph, part.target, *part.args)) if part.meta.get("npu_own_kernel") and len(
                users) < len(cat.users) else part for part in cat.args[0]]
            made = _call(graph, aten.cat.default, parts, dim)
        for user in users:
            user.replace_input_with(cat, made)
        for old in (cat, *inner):
            if not old.users:
                graph.erase_node(old)
        changed += 1
    return changed


def _leads_to_reduction(node):
    """Whether a reduction folds `node`, or what elementwise ops compute on all of it."""
    size = get_fake(node, None).numel()
    return any(torch.Tag.reduction in getattr(user.target, "tags", ()) or _is_elementwise(user) and get_fake(
        user, None).numel() == size and _leads_to_reduction(user) for user in node.users)


def _is_repeated(node):
    """Whether an op broadcasts `node`, itself or reshaped."""
    size = get_fake(node, None).numel()
    return any(_is_repeated(user) if user.target in RESHAPES else
               torch.Tag.pointwise in getattr(user.target, "tags", ()) and get_fake(user, None).numel() > size
               for user in node.users)


def _widens_places(node):
    """Whether `node` converts several 64-bit integers to floating point, some sixty ops of 32 bits to XLA."""
    made, read = get_fake(node, None), get_fake(node.args[0], None)
    return made.is_floating_point() and read.dtype == torch.int64 and made.numel() > 1


def _is_expanded(node):
    """Whether `node`, itself or viewed, is repeated along another dimension."""
    return any(get_fake(user, None).numel() > get_fake(node, None).numel() or _is_expanded(user)
               for user in node.users if user.target in (*RESHAPES, aten.expand.default))


def _keep_slice(graph, node):
    """Make the slice `node` copies a buffer; what reads it as it is cuts its own where it is less than half."""
    part = node.args[0]
    whole = get_fake(part.args[0], None).numel()
    if 2 * get_fake(node, None).numel() < whole:
        for user in [u for u in node.users if u.target not in RESHAPES]:
            with graph.inserting_before(user):
                user.replace_input_with(node, _call(graph, aten.clone.default, part))
    _own(node)


def _cuts_tiles(node, repeated):
    """Whether elementwise ops alone read `node`, the reshape of `repeated`, and it merges parts of tiles: a tile has
    the last two axes in the order that pads least, the one what reads `node` is written in where several do."""
    order, shape, reader = list(range(get_fake(node, None).dim())), get_fake(node, None).shape, node
    if not all(map(_is_elementwise, node.users)):
        return False
    while reader := next((n for n in reader.users if n.target is aten.permute.default or _is_elementwise(n)), None):
        if get_fake(reader, None).numel() != get_fake(node, None).numel():
            break
        if reader.target is aten.permute.default:
            order = [order[d] for d in reader.args[1]]
    lanes = int(config.CONFIG_MACHINE.vector_lanes)

    def padded(axes):
        sizes = [shape[d] for d in axes]
        return math.prod(sizes[:-2]) * math.prod(math.ceil(n / t) * t for n, t in zip(sizes[::-1], (lanes, SUBLANES)))

    axes = min(itertools.permutations(d for d in order if shape[d] != 1), key=padded)
    tile, inner = dict(zip(axes[::-1], (lanes, SUBLANES))), repeated.copy.meta["val"].shape[repeated.axis + 1]
    return inner % tile.get(repeated.axis, 1) != 0


def _is_elementwise(node):
    return node.target is CONVERT or torch.Tag.pointwise in getattr(node.target, "tags", ())


def _own(node):
    """`node`, marked as a buffer and a kernel of its own."""
    node.meta.update(inductor_realize_to_strides=True, npu_own_kernel=True)
    return node


def _call(graph, target, *args):
    """A call of `target`, with its value for the passes after."""
    node = graph.call_function(target, args)
    node.meta["val"] = target(*torch.fx.map_arg(args, lambda x: x.meta["val"]))
    return node
