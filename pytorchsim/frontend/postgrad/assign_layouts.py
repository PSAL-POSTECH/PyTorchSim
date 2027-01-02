"""The post-grad pass assign_layouts: the slot each tensor of an npu graph takes in the scratchpad, and a copy of its
own kernel wherever a reader wants another, as XLA assigns layouts before it fuses (the compiler's
contract.layout_assignment holds the rules; here a graph is told to it). A convolution's kernel lays its own result."""

import itertools
import math
import operator

import torch
from torch._dynamo.utils import counters
from torch._inductor.fx_utils import get_fake
from torch._inductor.pattern_matcher import stable_topological_sort
from torch.utils._pytree import tree_leaves

from pytorchsim.backend import compiler_bridge
from pytorchsim.frontend.decomposition import made_once  # noqa: F401
from pytorchsim.frontend.decomposition.gather_rows import PACK, PICK
from pytorchsim.frontend.inductor import fusion_order, gather_window, long_division
from pytorchsim.frontend.inductor.kernel_order import tiled_bytes
from pytorchsim.frontend.inductor.lowering import has_kernel, trace_node
from pytorchsim.frontend.inductor.triton_kernels import online_softmax
from pytorchsim.frontend.inductor.triton_kernels.attention import FUSED_SDPA
from pytorchsim.frontend.inductor.triton_kernels.topk import TOPK, TOPK_ROWS
from pytorchsim.frontend.postgrad.compute_dot_operands import CONVERT, DOT_OPERANDS, _has_tag, _is_part, is_padded
from pytorchsim.frontend.postgrad.compute_dot_operands import _is_elementwise as _computes_elementwise

aten = torch.ops.aten

# The meta of a convolution over the strips of its positions, its batch (narrow_convolution).
FOLDED = "npu_folded"
IN_CALL = "npu_in_call"
SLOT = "npu_slot"
"""The key of a node's meta that holds its slot, the major dimension first: (elements, the node's dimension, elements of
that dimension a step), a dimension cut where the slot orders its parts."""
CHOICE = "npu_choice"
"""The key of an index_put's meta that holds the order of dimensions, the major one first, in which XLA chooses between
the slice it writes and what is there; of one that chooses in the order of the tensor written, none."""
VIEWS = {aten.view.default, aten._unsafe_view.default, aten.reshape.default, aten.unsqueeze.default,
         aten.squeeze.default, aten.squeeze.dim, aten.squeeze.dims}
SPLITS = {aten.split.Tensor, aten.split_with_sizes.default}
ORDERS = {aten.permute.default, aten.transpose.int, aten.t.default}
KEPT = {aten.clone.default, torch.ops.torchsim.made_once.default}
ROWS = {"torchsim.row_max.default"}
"""The ops that make each element of a row from the whole of it, a reduce-window to XLA: laid out as what they read."""
DIVISIONS = {aten.div.Tensor_mode, aten.div.Scalar_mode, aten.fmod.Scalar, aten.fmod.Tensor, aten.remainder.Scalar,
             aten.remainder.Tensor, aten.floor_divide.default}
LONG_DIVISION = 1337, 704
"""The ops that compute TorchTPU has for a 64-bit division by a tensor, which split_int64 leaves whole, one bit a step,
and those that selects read."""
SORTS = {aten.sort.default, aten.sort.stable}
SCATTERS = {aten.index_put.default, aten._unsafe_index_put.default}
FILLED_ROWS = "torchsim.filled_rows.default"
WINDOWED = {aten.slice.Tensor, aten.select.int, aten.cat.default, *SORTS, aten.topk.default, TOPK_ROWS,
            aten.gather.default, aten.index.Tensor, *SPLITS}
"""The ops XLA does not fuse a reshape into."""
GATHERS = {aten.index.Tensor, aten._unsafe_index.Tensor}
UPDATES = {aten.slice_scatter.default, aten.select_scatter.default}
REDUCTIONS = {aten.sum.dim_IntList, aten.mean.dim, aten.amax.default, aten.amin.default}
SUBLANES = STRIPS = 8
PICKED = 512
"""The elements a row up to which XLA makes a strided slice of fewer than 16 rows a dot; of more it leaves a slice."""
CALLS = {aten._scaled_dot_product_fused_attention_overrideable.default}
IN_PARTS = "torchsim.sdpa_in_parts.default"


def _is_elementwise(n):
    """Whether `n` computes element by element to XLA's layout assignment, to which a concatenation is a join."""
    return n.target is not aten.cat.default and _computes_elementwise(n)

def assign_layouts(graph):
    """Give the tensors of `graph` their slots and copy those read in another layout. How many were copied."""
    if not all(
            isinstance(size, int) for n in graph.nodes if isinstance(val := get_fake(n, None), torch.Tensor)
            for size in val.shape):
        return 0
    _make_empty(graph)
    _read_scatters_as_laid(graph)
    _sink_views(graph)
    _merge_views(graph)
    _tell_reads_apart(graph)
    rules, told = compiler_bridge.compiler_contract("layout_assignment"), _Told(graph)
    layouts, reads, leaves = rules.assign_layouts(told.ops, told.results, compiler_bridge.target().vector_lanes)
    for n, (op, dims) in told.tensors.items():
        if op in layouts and (n.target is not aten.convolution.default or FOLDED in n.meta):
            n.meta[SLOT] = _slot(dims, layouts[op] if n not in told.images else told.image_layout(n))
    for n, op in told.choices.items():
        kept = [told._dims(n.args[2])[d] for d in reversed(layouts[op])]
        if kept != sorted(kept):
            n.meta[CHOICE] = [d for d in range(get_fake(n, None).dim()) if d not in kept] + kept
    output = next(n for n in graph.nodes if n.op == "output")
    results = [n for n in output.all_input_nodes if n in told.tensors and told.tensors[n][0] in leaves]
    copies, sums, asked = {}, {}, {*(told.places.get(place) for place in reads), *((output, n) for n in results)}
    sliced = told.slices_first(reads)
    for (op, i), layout in told.copied(reads, layouts).items():
        if op in told.sums and not i:
            n, made = told.sums[op]
            sums[n] = _slot(told.tensors[n][1], layouts[made])
            continue
        user, read = told.places.get((op, i), (None, None))
        if read is not None and len(op.args[i].shape) != len(told.tensors[read][0].shape):
            kept, whole = ([d for d, size in enumerate(x.shape) if size != 1] for x in (
                op.args[i], told.tensors[read][0]))
            layout = tuple(whole[kept.index(d)] for d in layout if d in kept)
            if len(kept) < 2:
                continue
        if read is not None and not (read.target in KEPT and layout == layouts.get(told.tensors[read][0])):
            if op in sliced:
                part, cut = told.turned(user, layouts[op.args[0]])
                user.meta[SLOT] = _slot(told.tensors[user][1], layouts[op.args[0]])
                part.meta[SLOT] = _slot(told.tensors[part][1], cut)
                for reader, seen in _reads_of(part):
                    if (reader, seen) not in asked:
                        copies.setdefault((told.tensors[part][0], layouts[told.tensors[part][0]],
                                           told.units(reader, seen)), []).append((reader, seen, part))
                continue
            for user, read in told.both(op, user, read):
                source, turned = told.unturned(read, layout)
                copies.setdefault((told.tensors[source][0], turned, told.units(user, read)), []).append(
                    (told.first.get(user, user), read, source))
    for n in told.images:
        op, _ = told.tensors[n]
        if op in layouts and [*layouts[op]] != told.image_layout(n):
            for user in told.readers(n):
                if (user, n) not in asked:
                    copies.setdefault((op, layouts[op], told.units(user, n)), []).append(
                        (told.first.get(user, user), n, n))
    for n in results:
        if told.tiled_apart(told.tensors[n][0], leaves[told.tensors[n][0]], layouts[told.tensors[n][0]]) is None:
            continue
        copies.setdefault((told.tensors[n][0], leaves[told.tensors[n][0]], told.units(output, n)), []).append(
            (output, n, n))
    _pad_copies(told, copies, reads, layouts)
    clones = graph.find_nodes(op="call_function", target=aten.clone.default)
    looped = gather_window.made_in_loops(graph)
    for (op, layout, _), readers in copies.items():
        if _is_copied_in_loop(told, op, readers, looped):
            for n, (made, dims) in told.tensors.items():
                if made is op:
                    n.meta[SLOT] = _slot(dims, layout)
        elif _is_fused(told, layout, readers):
            for *_, source in readers:
                _keep_in_memory(_made(source))
                _made(source).meta["npu_read_from_memory"] = True
        else:
            _copy(graph, told, readers, layout)
    for n, slot in sums.items():
        if n not in looped:
            _copy_sum(graph, n, slot)
    for n in clones:
        if not n.users:
            graph.erase_node(n)
    for n in clones:
        if not n._erased and _is_stored_as_read(n):
            n.replace_all_uses_with(n.args[0])
            graph.erase_node(n)
    for n in graph.find_nodes(op="call_function", target=aten.cat.default):
        _write_by_part(graph, n)
    _write_for_calls(graph)
    counters["inductor"]["npu_layout_copies"] += len(copies)
    copied = _clones_in_memory(graph)
    _keep_units(graph, told, {**layouts, **{op: layouts[op.args[0]] for op in sliced}}, reads)
    _follow_operands_of_topk(graph, told, layouts)
    carried = _carry_out_reshapes(graph) + _reshape_before_slices(graph) + _store_repeated(graph)
    joins = _turn_joined_lines(graph)
    return len(copies) + carried + len(joins) + _reshape_for_reductions(
        graph, _clones_in_memory(graph) - copied, joins) + _widen_in_copies(graph) + _pick_by_dots(graph)


def _read_scatters_as_laid(graph):
    """Drop the program's clones of a scatter's result into order: PyTorch gives that the strides of the input it is
    written into, but a scatter is laid out here as any other kernel, and a clone is no instruction of XLA's."""
    for n in graph.find_nodes(op="call_function", target=aten.clone.default):
        made = n.args[0]
        if made.target in SCATTERS and get_fake(n, None).is_contiguous():
            made.meta["val"] = get_fake(n, None)
            n.replace_all_uses_with(made)
            graph.erase_node(n)


def _pad_copies(told, copies, reads, layouts):
    """Have each pad that is read in one other layout alone made in it, of a copy of what it pads, the smaller, in place
    of the one of `copies` ({(op, layout, units): readers}) its readers ask for (XLA's tpu-copy-normalizer)."""
    for (op, layout, units), readers in [*copies.items()]:
        n, (_, read) = readers[0][2], told.places.get((op, 0), (None, None))
        if n.target is not aten.constant_pad_nd.default or told.tensors[n][0] is not op or read is None or op.args[
                0] not in layouts or any(reads.get((user, i)) != layout for user in op.users
                                         for i, x in enumerate(user.args) if x is op):
            continue
        n.meta[SLOT] = _slot(told.tensors[n][1], layout)
        del copies[op, layout, units]
        if layouts[op.args[0]] != layout:
            source, turned = told.unturned(read, layout)
            copies.setdefault((told.tensors[source][0], turned, told.units(n, read)), []).append((n, read, source))


def _keep_units(graph, told, layouts, reads):
    """Have what makes a tensor whose minor dimension is a unit one to XLA lay that over the lanes: a part of one element
    along the minor dimension of what it is written to, which alone reads it, and a slice of one that only copies to
    other lanes read. XLA has no view that drops such a dimension, and the reshape that does is done behind the copy."""
    def keep(made, op, layout):
        slot = _slot_of(made) or [(size, d, 1) for d, size in enumerate(get_fake(made, None).shape) if size != 1]
        if made.op != "placeholder" and layout and op.shape[layout[0]] == 1 and [size for size, *_ in slot] == [
                op.shape[d] for d in reversed(layout) if op.shape[d] != 1] != []:
            made.meta[SLOT] = *slot, (1, None, 1)

    for n in graph.nodes:
        if n not in told.tensors or n.op != "call_function":
            continue
        op, users = told.tensors[n][0], [user for user, _ in _reads_of(n)]
        part = op.args[0] if op.kind == told.rules.RESHAPE else op
        if part.part == "slice" and 1 in part.shape and _made(n) is n and users and all(
                user.target is aten.clone.default and SLOT in user.meta and SLOT in n.meta
                and user.meta[SLOT][-1] != n.meta[SLOT][-1] for user in users):
            keep(n, part, layouts.get(part))
        written = n.args[0] if n.target is aten.cat.default else n.args[1:2] if n.target in UPDATES else ()
        for part, (i, x) in zip(written, [*enumerate(op.args)][-len(written):] if len(written) <= len(op.args) else ()):
            if [reader for reader, _ in _reads_of(_made(part))] == [n]:
                keep(_made(part), x, reads.get((op, i)) or layouts.get(x))


def _follow_operands_of_topk(graph, told, layouts):
    """Have the results of a topk of one element lie in the order of the matrix it reads, as XLA's do: where that has
    the sorted dimension over the lanes, so do they, of one element. One `told` no op for reads rows in their order."""
    for n in graph.find_nodes(op="call_function", target=TOPK_ROWS):
        *rows, k = n.meta["val"][0].shape
        op = told.lists[n][0] if told.lists.get(n) else None
        if k == 1 != math.prod(rows) and (op is None or op.shape[layouts[op][0]] == 1):
            n.meta[SLOT] = *((size, d, 1) for d, size in enumerate(rows) if size != 1), (1, None, 1)


def _clones_in_memory(graph):
    """The clones of `graph` that are written to memory in their own order."""
    return {n for n in graph.find_nodes(op="call_function", target=aten.clone.default)
            if "inductor_realize_to_strides" in n.meta}


def _is_fused(told, layout, readers):
    """Whether XLA fuses the copy to `layout` that the (user, node read, node to copy) `readers` ask for into them:
    elementwise ones all, or dots that read it, permuted or not, in its own dimensions, of a tensor whose slot has the
    same dimension over the lanes. It fuses nothing before the copy: what makes that tensor is a kernel of its own."""
    def fuses(user, read, source):
        if _is_elementwise(user):
            return True
        dots = [*user.users] if user.target in ORDERS else [user]
        return bool(dots) and all(dot.target in DOT_OPERANDS for dot in dots) and not _cuts(
            get_fake(source, None).shape, get_fake(read, None).shape)

    return all(fuses(*reader) and SLOT in reader[2].meta and [*reader[2].meta[SLOT][-1:]] == [
        *_slot(told.tensors[reader[2]][1], layout)[-1:]] for reader in readers)


def _is_copied_in_loop(told, op, readers, looped):
    """Whether the one of `readers`, (user, node read, node to copy), reads all of what a loop over a gather makes as
    `op`, one of `looped`: XLA runs the copy in the loop too, which leaves the tensor as its reader wants it."""
    made = n = _whole(readers[0][2])
    while len(n.users) == 1 and (user := next(iter(n.users))).target in VIEWS:
        n = user
    return len(readers) == len(n.users) == 1 and made in looped and told.tensors.get(made, (None,))[0] is op


def _made(n):
    """What `n` is a view or a permute of."""
    while (n := _whole(n)).target in ORDERS:
        n = n.args[0]
    return n


def _is_stored_as_read(n):
    """Whether clone `n` only orders in memory, in the slot it has, what a dot of matrices makes for another: the first
    stores it so itself (stored_order), and XLA has no such copy."""
    made, source = _made(n.args[0]), n.args[0]
    if "inductor_realize_to_strides" in n.meta or made.target not in DOT_OPERANDS or _slot_of(n) != _slot_of(source):
        return False
    return get_fake(made, None).dim() == 3 and stored_order(made, past=n) is not None


def _is_fused_copy(n, made):
    """Whether `n` copies reshape `made` with the same dimension over the lanes for elementwise readers, whose kernel XLA
    then has read it as it is."""
    return n.target is aten.clone.default and SLOT in n.meta and SLOT in made.meta and (
        n.meta[SLOT][-1] == made.meta[SLOT][-1]) and all(_is_elementwise(user) for user in n.users)


def _is_vector(n):
    """Whether `n` is of one dimension to XLA, whatever unit ones it has here: a dot's or another sum along the others,
    and what is computed element by element from such, or from views of them, which XLA leaves the unit ones out of."""
    val = get_fake(n, None)
    if not isinstance(val, torch.Tensor) or sum(size != 1 for size in val.shape) != 1:
        return False
    if val.dim() == 1 or n.target in DOT_OPERANDS or _has_tag(n, torch.Tag.reduction):
        return True
    return n.op == "call_function" and _is_elementwise(n) and all(get_fake(x, None).numel() == 1 or _is_vector(
        _whole(x)) and not _keeps_units(x) for x in n.all_input_nodes)


def _keeps_units(x):
    """Whether vector `x` is read both by an op that reads another beside it and by other ops. XLA moves the reshape
    that gives it unit dimensions behind an op of one vector, or of several that it alone reads, and of all its readers
    or none."""
    return len(x.users) > 1 and any(_is_elementwise(user) and sum(
        get_fake(other, None).numel() != 1 for other in user.all_input_nodes) > 1 for user in x.users)


def _slot_of(n):
    """The slot of node `n`, of a permute without one what it reads has; None where that has none."""
    if SLOT in n.meta or n.target not in ORDERS:
        return n.meta.get(SLOT)
    order, slot = _dims_ordered(n), _slot_of(n.args[0])
    return slot and _turned_slot(slot, order)


def _turned_slot(slot, order):
    """`slot` of what has the dimensions `order` of the tensor it is of; a unit one that is none of the node's stays."""
    return tuple((size, d if d is None else order.index(d), step) for size, d, step in slot)


def _is_widened(n):
    """Whether `n` is 32-bit integers converted to 64 bits: XLA widens them in each kernel that reads them."""
    return n.target is CONVERT and n.args[1] == torch.int64 and get_fake(n.args[0], None).dtype == torch.int32


def _carry_out_reshapes(graph):
    """Have a reshape that moves elements in memory make a tensor in a kernel of its own, as XLA does; not for a reader
    it is fused into, one element by element where only unit dimensions change, nor for a reduction in a loop over the
    gather it folds, which has it in the loop. An argument of one dimension that fp32 ops alone read is converted there,
    a matrix by what reads it. A part that several read is made once, and integers are widened for the reshape
    alone (_is_widened). Those that repeat one along a unit dimension read one of their own, which XLA has without
    that; one that only moves whole tiles is a copy of them to XLA, one for all its readers. How many do."""
    def is_line(n):
        return sum(size != 1 for size in get_fake(n, None).shape) < 2

    def is_windowed(n):
        views = [user for user in n.users if user.target in VIEWS or user.target is aten.clone.default or (
            user.target is aten.permute.default and _moves_units(user))]
        return any(user.target in WINDOWED for user in n.users) or any(map(is_windowed, views))

    def is_passed(n):
        """Whether `n` is a permute of unit dimensions alone, or one of a tensor whose tiles are there in the dimensions
        it permutes, which copies to memory alone read: those read that tensor itself."""
        return n.target in ORDERS and (_moves_units(n) or _keeps_tiles(_whole(n.args[0]), n.args[0]) and all(
            user.target is aten.clone.default and "inductor_realize_to_strides" in user.meta for user in n.users))

    def at(n):
        if is_line(n) and not is_windowed(n):
            return fusion_order.placed(get_fake(n, None).reshape(-1))
        return fusion_order.placed(get_fake(n, None), _slot_of(n))

    def made_at(n):
        return fusion_order.placed(get_fake(n, None).reshape(-1)) if _is_vector(n) else at(n)

    def repeats(user, n):
        """Whether elementwise `user` repeats `n`, or all that read its view, copy or conversion do."""
        if user.target in {CONVERT, *KEPT, *VIEWS} and not _cuts(get_fake(user, None).shape, get_fake(n, None).shape):
            return bool(user.users) and all(repeats(reader, n) for reader in user.users)
        return _is_elementwise(user) and get_fake(user, None).numel() > get_fake(n, None).numel()

    for n in [n for n in graph.nodes if n.target in VIEWS and _cuts(
            get_fake(_whole(n), None).shape, get_fake(n, None).shape)]:
        repeated = [user for user in n.users if repeats(user, n)]
        if repeated and len(repeated) < len(n.users):
            with graph.inserting_after(n):
                own = graph.node_copy(n)
            for user in repeated:
                user.replace_input_with(n, own)
    carried, kept, tiles = 0, {}, {}
    for n in [*graph.nodes]:
        turns = n.target is aten.permute.default and _moves_units(n)
        if n.target not in VIEWS and not turns and not _is_vector(n):
            continue
        if not is_line(n) and _slot_of(n) is None or at(n) == made_at(source := _whole(n)):
            continue
        sizes = [[size for size in get_fake(x, None).shape if size != 1] for x in (n, source)]
        readers = [user for user in n.users if user.target not in VIEWS and not is_passed(user) and (
            sizes[0] != sizes[1] or user.target in WINDOWED)]
        made = next((user for user in readers if user.target is aten.clone.default and at(user) == at(n)), None)
        if not readers or all(map(gather_window.reshapes_in_loop, readers)):
            continue
        moved = (source, str(at(n))) if made is None and _moves_tiles(source, n) else None
        if moved in tiles:
            with graph.inserting_after(n):
                made = graph.call_function(aten.reshape.default, (tiles[moved], [*get_fake(n, None).shape]))
            made.meta.update(n.meta)
            for user in readers:
                user.replace_input_with(n, made)
            continue
        if made is None:
            copies = [user for user in readers if user.target is aten.clone.default]
            widened = source.op == "placeholder" and _is_vector(source) and all(
                _is_elementwise(user) and get_fake(user, None).dtype == torch.float32
                for x in (n, *copies) for user in x.users if user in readers or x in copies if user not in copies)
            args = (CONVERT, (n, torch.float32)) if widened else (
                aten.clone.default, (n,), {"memory_format": torch.contiguous_format})
            with graph.inserting_after(n):
                made = graph.call_function(*args)
            val = get_fake(n, None).clone(memory_format=torch.contiguous_format)
            for x in (made, *copies) if widened else (made,):
                x.meta.update(n.meta if x is made else {}, val=val.float() if widened else val)
            carried += 1
        if made.target is aten.clone.default:
            made.meta["npu_own_kernel"] = True
            if moved:
                tiles[moved] = made
        if source is not n and (_is_part(source) or _is_widened(source) and len(source.users) > 1):
            if source not in kept:
                with graph.inserting_after(source):
                    kept[source] = graph.node_copy(source) if _is_widened(source) else graph.call_function(
                        torch.ops.torchsim.made_once.default, (source,))
                kept[source].meta.update(source.meta, val=get_fake(source, None).clone())
            view = n
            while view.args[0] is not source:
                view = view.args[0]
            view.replace_input_with(source, kept[source])
            source = kept[source] if _is_widened(source) else source
        for x in (source, made):
            x.meta["inductor_realize_to_strides"] = True
        for user in readers:
            if user is not made and _is_fused_copy(user, made):
                user.replace_all_uses_with(made)
                graph.erase_node(user)
            elif user is not made:
                user.replace_input_with(n, made)
        if made.target is aten.clone.default and is_line(made):
            _widen_before_broadcast(graph, made)
    return carried


def _reshape_before_slices(graph):
    """Have a computed vector that a slice reads as a row of several dimensions reshaped in a kernel of its own where
    the tiles of the two differ in size: XLA's reshape then moves the elements, and a slice stored as it is takes no
    other op into its kernel. How many are."""
    def is_stored(n):
        """Whether what reads slice `n` has it as it is, a concatenation too, which copies it."""
        return bool(n.users) and all(user.target in KEPT or user.target is aten.cat.default or user.target is (
            aten.permute.default) and _moves_units(user) and is_stored(user) for user in n.users)

    made = 0
    for n in [n for n in graph.nodes if n.target in VIEWS]:
        source, val = _whole(n), get_fake(n, None)
        size, whole = val.element_size(), get_fake(source, None)
        cuts = [user for user in n.users if user.target is aten.slice.Tensor and is_stored(user)]
        line = whole.dim() == 1 or str(source.target) == FILLED_ROWS and whole.shape[-1] == 1
        if not cuts or source.op != "call_function" or not line or val.dim() < 2 or (
                sum(k != 1 for k in val.shape) != 1) or (
                tiled_bytes([val.numel()], [1], size) == tiled_bytes([1, val.numel()], [val.numel(), 1], size)):
            continue
        with graph.inserting_after(n):
            own = graph.call_function(aten.clone.default, (n,), {"memory_format": torch.contiguous_format})
        own.meta.update(n.meta, val=val.clone(memory_format=torch.contiguous_format), npu_own_kernel=True,
                        inductor_realize_to_strides=True)
        source.meta["inductor_realize_to_strides"] = True
        for user in cuts:
            user.replace_input_with(n, own)
        made += 1
    return made


def _store_repeated(graph):
    """Have a reshape that joins what an expand repeats with other dimensions make a tensor in a kernel of its own for the
    elementwise ops that repeat it again: XLA fuses no operand of a broadcast, and has only an expand of an expand as one.
    How many do."""
    stored = 0
    for n in [n for n in graph.nodes if n.target in VIEWS]:
        source, val = _whole(n), get_fake(n, None)
        while source.target in KEPT:
            source = _whole(source.args[0])
        readers = [user for user in n.users if _is_elementwise(user) and get_fake(user, None).numel() > val.numel()]
        if source.target is not aten.expand.default or not readers or not _cuts(source.meta["val"].shape, val.shape) or (
                get_fake(source.args[0], None).numel() in (1, val.numel())):
            continue
        with graph.inserting_after(n):
            made = graph.call_function(aten.clone.default, (n,), {"memory_format": torch.contiguous_format})
        made.meta.update(n.meta, val=val.clone(memory_format=torch.contiguous_format), npu_own_kernel=True,
                         inductor_realize_to_strides=True)
        for user in readers:
            user.replace_input_with(n, made)
        stored += 1
    return stored


def _keeps_tiles(source, view):
    """Whether the lanes and the rows of a tile of `source` are a part of one dimension of its `view` each, all of it
    where they fill no tile, so that XLA reads the view as it is in memory."""
    slot, shape = _slot_of(source), get_fake(view, None).shape
    if slot is None or len(slot) < 2:
        return False
    for (size, d, step), full in zip(reversed(slot), (fusion_order.LANES, fusion_order.SUBLANES)):
        first = math.prod(get_fake(source, None).shape[d + 1:]) * step
        inner = [math.prod(shape[e + 1:]) for e in range(len(shape))]
        part = next(at * n // first for at, n in zip(inner, shape) if at <= first < at * n)
        if part % full if size >= full else part != size or first not in inner:
            return False
    return True


def _moves_tiles(source, view):
    """Whether `view`, a reshape of `source`, has the elements of each tile of it in one, and both fill their tiles."""
    def fills(n):
        slot = _slot_of(n)
        return slot is not None and len(slot) > 1 and not any(size % full for (size, _, _), full in zip(
            reversed(slot), (fusion_order.LANES, fusion_order.SUBLANES)))

    return fills(source) and fills(view) and _keeps_tiles(source, view) and _keeps_tiles(view, source)


def _widen_before_broadcast(graph, made):
    """Have what computes fp32 on vector `made` of fewer bits, each element with several others, read it converted by a
    kernel of its own, as XLA fuses no conversion of a vector into the broadcast of it; and from a copy of its own where
    others read `made` in all its dimensions, whose reshape is another to XLA."""
    val, readers = get_fake(made, None), _widened_broadcasts(made)
    if not readers:
        return
    with graph.inserting_after(made):
        source = made if len(readers) == len(made.users) else graph.node_copy(made)
    with graph.inserting_after(source):
        wide = graph.call_function(CONVERT, (source, torch.float32))
    wide.meta.update(made.meta, val=val.float(), inductor_realize_to_strides=True)
    source.meta["npu_own_kernel"] = True
    for user in readers:
        user.replace_input_with(made, wide)


def _widened_broadcasts(n):
    """The elementwise ops that compute fp32 on tensor `n` of fewer bits, each element with several others."""
    val = get_fake(n, None)
    if not isinstance(val, torch.Tensor) or not val.is_npu or not val.dtype.is_floating_point or val.dtype.itemsize >= 4:
        return []
    return [user for user in n.users if _is_elementwise(user) and user.target is not CONVERT
            and get_fake(user, None).dtype == torch.float32 and get_fake(user, None).numel() > val.numel() > 1]


def _widen_in_copies(graph):
    """Have a copy to another layout that only ops computing fp32 broadcast write fp32 itself: each converts its operand
    before the broadcast, which XLA fuses no conversion into, and XLA makes one of a conversion and a copy. How many."""
    changed = 0
    for n in graph.find_nodes(op="call_function", target=aten.clone.default):
        if "inductor_realize_to_strides" not in n.meta or "npu_own_kernel" in n.meta or not n.users or len(
                _widened_broadcasts(n)) < len(n.users):
            continue
        with graph.inserting_after(n):
            wide = graph.call_function(CONVERT, (n.args[0], torch.float32))
        wide.meta.update(n.meta, val=get_fake(n, None).float())
        n.replace_all_uses_with(wide)
        graph.erase_node(n)
        changed += 1
    return changed


def _turn_joined_lines(graph):
    """Have a concatenation along the last dimension read an argument of one dimension that lies along another from a copy
    in a kernel of its own: XLA's reshape puts each of its elements in a row. Where the joined tensor has that dimension
    over the lanes, so has the copy, one element of it. The concatenations."""
    joins = set()
    for cat in graph.find_nodes(op="call_function", target=aten.cat.default):
        shape = get_fake(cat, None).shape
        if not get_fake(cat, None).is_npu or (cat.args[1] if len(cat.args) > 1 else 0) % len(shape) != len(shape) - 1:
            continue
        for x in cat.args[0]:
            val, source = get_fake(x, None), x
            while source.target in VIEWS or source.target is aten.expand.default and (
                    get_fake(source, None).numel() == get_fake(source.args[0], None).numel()):
                source = source.args[0]
            if source.op != "placeholder" or get_fake(source, None).dim() != 1 or val.numel() == 1 or val.shape[-1] != 1:
                continue
            with graph.inserting_before(cat):
                made = graph.call_function(aten.clone.default, (x,), {"memory_format": torch.contiguous_format})
            made.meta.update(x.meta, val=val.clone(memory_format=torch.contiguous_format),
                             inductor_realize_to_strides=True, npu_own_kernel=True)
            if (slot := _slot_of(cat)) and slot[-1][1] == len(shape) - 1:
                made.meta[SLOT] = *((size, d, 1) for d, size in enumerate(val.shape) if size != 1), (1, None, 1)
            cat.replace_input_with(x, made)
            joins.add(cat)
    return joins


def _reshape_for_reductions(graph, reshapes, joins):
    """Have what ends in reductions and dots alone read one of `reshapes` from a copy of its own where others read it too:
    XLA drops the unit dimensions of the former, but behind a transpose (_before_permute), whose reduction takes them as
    reduced, and a reshape to other dimensions is another one. What is computed on it,
    and the concatenations `joins` of it, are computed in each. How many do."""
    def reduces(n):
        return n.target in DOT_OPERANDS or _has_tag(n, torch.Tag.reduction) and "npu_turned" not in n.meta

    def is_reduced(n):
        """Whether all that reads `n` is a reduction or a dot, or is computed on all of it for such."""
        return bool(n.users) and all(reduces(user) or passes(user) and is_reduced(user) for user in n.users)

    def passes(n):
        return n.target in VIEWS or n in joins or _computes_elementwise(n) and n.target is not aten.cat.default and (
            "inductor_realize_to_strides" not in n.meta)

    def is_read_reduced(n):
        return reduces(n) or passes(n) and (is_reduced(n) or any(map(is_read_reduced, n.users)))

    def split(x, copy):
        """Have the readers of `x` that are reduced read `copy`, those that others read too computed twice."""
        for user in [*x.users]:
            if user is copy or not is_read_reduced(user):
                continue
            if not passes(user) or is_reduced(user):
                user.replace_input_with(x, copy)
                continue
            with graph.inserting_after(user):
                twin = graph.node_copy(user, lambda arg: copy if arg is x else arg)
            split(user, twin)

    made = 0
    for n in graph.find_nodes(op="call_function", target=aten.clone.default):
        if n not in reshapes or 1 not in get_fake(n, None).shape or is_reduced(n) or (
                not any(map(is_read_reduced, n.users))):
            continue
        with graph.inserting_after(n):
            copy = graph.node_copy(n)
        n.meta["npu_own_kernel"] = copy.meta["npu_own_kernel"] = True
        split(n, copy)
        made += 1
    return made


def _pick_by_dots(graph):
    """Make a slice of every n-th element over the lanes, of 8 rows or more in the sublanes, a dot with a matrix of ones
    and zeros, as XLA does: of 16 rows or more one of pieces of a chunk, of fewer one of up to PICKED elements a row. A
    copy of it in a kernel of its own is that dot, which goes into no reader. How many are made."""
    lanes, made = compiler_bridge.target().vector_lanes, 0
    for n in graph.find_nodes(op="call_function", target=aten.slice.Tensor):
        whole, dim, start, _, step = (*n.args, *(0, 0, None, 1)[len(n.args) - 1:])
        val, x, slot = get_fake(n, None), get_fake(whole, None), _slot_of(n) or ()
        dims, columns = [d for _, d, _ in slot], val.shape[-1]
        if step == 1 or val.dtype not in (torch.float32, torch.bfloat16) or dim % val.dim() != val.dim() - 1 or (
                len(dims) < 2 or dims[-1] != val.dim() - 1 or dims != sorted(set(dims))):
            continue
        rows, start = slot[-2][0], slice(start, None).indices(x.shape[-1])[0]
        pieces = rows >= 2 * SUBLANES and columns > lanes
        if rows < SUBLANES or columns != len(range(start, x.shape[-1], step)) or (
                x.shape[-1] % (lanes * step) != 0 if pieces else columns > PICKED and rows < 2 * SUBLANES):
            continue
        copy = next(iter(n.users)) if len(n.users) == 1 else None
        is_copied = copy is not None and copy.target is aten.clone.default and "npu_own_kernel" in copy.meta and (
            _slot_of(copy) in (None, _slot_of(n)))
        with graph.inserting_before(n):
            picked = graph.call_function(torch.ops.torchsim.pick_mm.default, (whole, start, step))
        picked.meta.update({key: value for key, value in n.meta.items() if key != "npu_convolution"})
        picked.meta["val"] = val.contiguous()
        if is_copied:
            picked.meta["npu_read_from_memory"] = True
            copy.replace_all_uses_with(picked)
            graph.erase_node(copy)
        n.replace_all_uses_with(picked)
        graph.erase_node(n)
        made += 1
    return made


def _write_by_part(graph, cat):
    """Make concatenation `cat` of more than four parts, each of whole tiles (of 8 elements by the lanes), a write in
    place of each, a kernel of its own, as XLA does."""
    parts, slot = cat.args[0], cat.meta.get(SLOT)
    value = get_fake(cat, None)
    dim = (cat.args[1] if len(cat.args) > 1 else 0) % value.dim()
    if not value.is_npu or len(parts) <= 4 or not slot:
        return
    tile = {d: size for (_, d, _), size in zip(slot[::-1], (compiler_bridge.target().vector_lanes, SUBLANES))}
    widths = [get_fake(x, None).shape[dim] for x in parts]
    if any(width % tile.get(dim, 1) for width in widths):
        return
    mark = {**cat.meta, "inductor_realize_to_strides": True, "npu_own_kernel": True}
    with graph.inserting_before(cat):
        pad = [0, 0] * (value.dim() - 1 - dim) + [0, value.shape[dim] - widths[0]]
        made = graph.call_function(aten.constant_pad_nd.default, (parts[0], pad))
        made.meta.update(mark, val=value.clone())
        for part, width, end in list(zip(parts, widths, itertools.accumulate(widths)))[1:]:
            made = graph.call_function(aten.slice_scatter.default, (made, part, dim, end - width, end))
            made.meta.update(mark, val=value.clone())
    cat.replace_all_uses_with(made)
    graph.erase_node(cat)


def _reads_of(n):
    """(what reads node `n` or a view of it, the view it reads), views themselves left out."""
    for user in n.users:
        if user.target in {*VIEWS, *ORDERS}:
            yield from _reads_of(user)
        else:
            yield user, n


def open_calls(graph):
    """Put the ops an attention with no kernel of its own is lowered to in its place: XLA lays out each of them. Their
    views are XLA's reshapes of what they read, not TorchTPU's views of the tensor in memory (_sink_view)."""
    if not all(isinstance(size, int) for n in graph.nodes if isinstance(val := get_fake(n, None), torch.Tensor)
               for size in val.shape):
        return
    for n in [n for n in graph.nodes if n.target in CALLS]:
        lowered, _ = trace_node(n)
        if has_kernel(lowered):
            continue
        reads = [x for x in tree_leaves((n.args, n.kwargs)) if isinstance(x, torch.fx.Node)]
        with graph.inserting_before(n):
            at = dict(zip(lowered.graph.find_nodes(op="placeholder"), reads))
            made = graph.graph_copy(lowered.graph, at)
        for old in lowered.graph.nodes:
            if old.target in VIEWS:
                at[old].meta[IN_CALL] = True
        for user in [*n.users]:
            user.replace_all_uses_with(made[user.args[1]])
            graph.erase_node(user)
        graph.erase_node(n)
        for old in lowered.graph.nodes:
            if old.op == "call_function":
                _scale_before_views(graph, at[old])


def sort_whole_rows(graph):
    """Have a topk make its places in 32 bits, which what reads them widens, and one that sorts whole rows make these,
    of which its readers take the first elements: XLA's is a sort and a slice of each result, or of its words. Returns
    how many."""
    changed = 0
    for n in graph.find_nodes(op="call_function", target=aten.topk.default):
        x = n.args[0]
        if not all(type(size) is int for size in get_fake(x, None).shape):
            continue
        val, k, dim, largest = TOPK.arguments(n.target, get_fake(x, None), *n.args[1:], **n.kwargs)
        plan = TOPK.plan(val, k, dim, largest)
        if not val.is_npu or not isinstance(plan, dict):
            continue
        made = val.shape[dim] if "whole" in plan and val.dtype != torch.bfloat16 else k
        with graph.inserting_before(n):
            rows = graph.call_function(TOPK_ROWS, (x, made, dim, largest))
            rows.meta.update(n.meta, val=TOPK_ROWS(val, made, dim, largest))
        for user in [*n.users]:
            i = user.args[1]
            with graph.inserting_before(user):
                part = graph.call_function(operator.getitem, (rows, i))
                part.meta.update(user.meta, val=rows.meta["val"][i])
                if made != k:
                    part = graph.call_function(aten.slice.Tensor, (part, dim, 0, k))
                    part.meta.update(user.meta, val=rows.meta["val"][i].narrow(dim, 0, k))
                if i == 1:
                    narrow = part
                    part = graph.call_function(CONVERT, (narrow, torch.int64))
                    part.meta.update(user.meta, val=narrow.meta["val"].to(torch.int64))
            user.replace_all_uses_with(part)
            graph.erase_node(user)
        graph.erase_node(n)
        changed += 1
    return changed


def _scale_before_views(graph, n):
    """Have `n`, which computes on one view and numbers alone and converts nothing, compute before the views and
    permutes that are made for it alone, as XLA's ReshapeMover and its simplifier do."""
    views = []
    while len(n.all_input_nodes) == 1 and (x := views[-1].args[0] if views else n.args[0]).target in {
            *VIEWS, aten.permute.default} and len(x.users) == 1:
        views.append(x)
    if not views or not _is_elementwise(n) or get_fake(n, None).dtype != get_fake(views[0], None).dtype:
        return
    with graph.inserting_before(n):
        made = graph.call_function(n.target, (views[-1].args[0], *n.args[1:]), n.kwargs)
        made.meta.update(n.meta, val=n.target(get_fake(made.args[0], None), *n.args[1:], **n.kwargs))
        for view in reversed(views):
            turned = graph.call_function(view.target, (made, *view.args[1:]), view.kwargs)
            turned.meta.update(view.meta, val=view.target(get_fake(made, None), *view.args[1:], **view.kwargs))
            made = turned
    n.replace_all_uses_with(made)
    for old in (n, *views):
        graph.erase_node(old)


def _merge_views(graph):
    """Have the slices and the views that are the same of one tensor be one node, which XLA's CSE leaves of them: each
    reader has one of its own where _sink_views moved them."""
    seen = {}
    for n in [*graph.nodes]:
        if n.target in VIEWS or n.target in (aten.slice.Tensor, aten.select.int):
            first = seen.setdefault(str((n.target, n.args, n.kwargs)), n)
            if first is not n:
                n.replace_all_uses_with(first)
                graph.erase_node(n)


def _tell_reads_apart(graph):
    """Have an attention or a dot that reads one tensor in two places read a view of it in the second, as each place may
    ask a layout of its own."""
    for n in [n for n in graph.nodes if str(n.target) == IN_PARTS or n.target in {*CALLS, *DOT_OPERANDS}]:
        seen = set()

        def apart(x):
            if x not in seen:
                seen.add(x)
                return x
            val = get_fake(x, None)
            with graph.inserting_before(n):
                new = graph.call_function(aten.view.default, (x, [*val.shape]))
            new.meta.update(x.meta, val=val.view(val.shape))
            return new

        n.args = torch.fx.map_arg(n.args, apart)


def _make_empty(graph):
    """Make what has no elements without reading anything, as XLA does first of all: a slice past the end of a tensor
    would else read it in a form of its own."""
    for n in [*graph.nodes]:
        val = get_fake(n, None)
        if n.op == "call_function" and n.all_input_nodes and isinstance(val, torch.Tensor) and val.numel() == 0:
            with graph.inserting_before(n):
                made = graph.call_function(aten.full.default, ([*val.shape], 0), {"dtype": val.dtype, "device": val.device})
            made.meta.update(n.meta)
            n.replace_all_uses_with(made)
            graph.erase_node(n)
    graph.eliminate_dead_code()


def _sink_views(graph):
    """Have a view that cuts or joins dimensions of what an elementwise op of views or a join makes read the operands
    instead, the op done again on the views, and a split of a view view the parts, as XLA merges two reshapes.
    A slice of a slice others read too has one of its own, as XLA merges the two. A permute reads a view with the unit
    dimensions last, as TorchTPU lowers it. An expand that repeats nothing is no op to XLA."""
    made = {}
    for n in graph.find_nodes(op="call_function", target=aten.expand.default):
        if get_fake(n, None).shape == get_fake(n.args[0], None).shape:
            n.replace_all_uses_with(n.args[0])
            graph.erase_node(n)
    for n in [*graph.nodes]:
        if n.target in REDUCTIONS and len(n.args) > 1 and n.args[1]:
            _reduce_before_view(graph, n, made)
    for n in [*graph.nodes]:
        if n.target is aten.sum.dim_IntList and len(n.args[1]) == 1:
            _sum_of_viewed(graph, n)
    for n, whole in _computed_before_views(graph).items():
        _compute_before_views(graph, n, whole, made)
    for n in [*graph.nodes]:
        if n.target in SPLITS and n.args[0].target is aten.permute.default:
            _split_before_permute(graph, n, *n.args[0].args)
    for n in [*graph.nodes]:
        if n.target in SPLITS and n.args[0].target in VIEWS:
            _split_before_view(graph, n, _whole(n.args[0]))
    _permute_last(graph)
    for n in [*graph.nodes]:
        if n.target is aten.slice.Tensor and n.args[0].target is aten.slice.Tensor and len(n.args[0].users) > 1:
            with graph.inserting_before(n):
                n.replace_input_with(n.args[0], graph.node_copy(n.args[0]))
    for n in [*graph.nodes]:
        if n.target is aten.slice.Tensor and n.args[0].target in VIEWS:
            _slice_one(graph, n, _whole(n.args[0]))
    for n in [*graph.nodes]:
        if n.target is aten.slice.Tensor and n.args[0].target in VIEWS:
            _slice_before_view(graph, n, _whole(n.args[0]))
    for n in [*graph.nodes]:
        if n.target in VIEWS:
            _cut_rows_before(graph, n, made)
    seen = set()
    while views := [n for n in graph.nodes if n not in seen and n.target in {*VIEWS, aten.permute.default}]:
        seen.update(views)
        for n in views:
            _sink_view(graph, n, made)
    _permute_last(graph)
    for n in [*graph.nodes]:
        if n.target is aten.slice.Tensor and len(n.args) > 4 and n.args[4] > 1:
            _slice_groups(graph, made, n, *n.args)
    stable_topological_sort(graph)
    graph.eliminate_dead_code()


def _cut_rows_before(graph, n, made):
    """Have the dot of two matrices that view `n` alone reads, and cuts the rows of for what computes element by element,
    cut those of its left operand, as XLA moves the reshape there. A slice XLA takes before the reshape, which stays.
    A reader of no elements is none."""
    dot, shape = _whole(n), [size for size in get_fake(n, None).shape if size != 1]
    if dot.target is not aten.mm.default or any(
            sum(get_fake(user, None).numel() > 0 for user in x.users) != 1 for x in _views(n)[1:]) or not any(
            map(_computes_elementwise, n.users)) or any(user.target in WINDOWED for user in n.users):
        return
    (left, right), (rows, columns) = dot.args, get_fake(dot, None).shape
    if len(shape) != 3 or shape[-1] != columns or math.prod(shape[:-1]) != rows:
        return
    with graph.inserting_before(dot):
        cut = graph.call_function(torch.ops.torchsim.rows_mm.default, (
            _viewed(graph, left, (*shape[:-1], get_fake(left, None).shape[-1]), made), right))
        cut.meta["val"] = get_fake(dot, None).new_empty(shape)
        view = graph.call_function(aten.reshape.default, (cut, [*get_fake(n, None).shape]))
        whole = graph.call_function(aten.reshape.default, (cut, [rows, columns]))
    view.meta["val"], whole.meta["val"] = get_fake(n, None), get_fake(dot, None)
    n.replace_all_uses_with(view)
    dot.replace_all_uses_with(whole)
    graph.erase_node(n)


def _sink_view(graph, n, made):
    """Have what reads view or permute `n` read what makes its elements, done again on views, where XLA has it so."""
    if n.target in VIEWS and _cuts(get_fake(source := _whole(n), None).shape, shape := get_fake(n, None).shape):
        if _sinks_through(source, shape):
            if made.get((source, tuple(shape))) is n:
                del made[source, tuple(shape)]
            with graph.inserting_before(n):
                n.replace_all_uses_with(_viewed(graph, source, tuple(shape), made))
            graph.erase_node(n)
        elif not n.meta.get(IN_CALL) and (cut := _cut_before_permute(source, shape)):
            _view_before_permute(graph, n, source, *cut)
    elif n.target in VIEWS and _is_joined_again(n):
        axis = _joined(source, shape := get_fake(n, None).shape)
        with graph.inserting_before(n):
            again = graph.call_function(aten.cat.default, ([_viewed(graph, x, (
                *shape[:axis], get_fake(x, None).shape[_axis(source, 1)], *shape[axis + 1:]), made, sinks=False)
                for x in source.args[0]], axis))
        again.meta["val"] = get_fake(n, None)
        for x in map(_whole, source.args[0]):
            if x.op == "call_function":
                x.meta["inductor_realize_to_strides"] = True
        n.target, n.args = torch.ops.torchsim.made_once.default, (again,)
    elif n.target is aten.permute.default and 1 in (shape := get_fake(n.args[0], None).shape):
        order = sorted(range(len(shape)), key=lambda d: shape[d] == 1)
        if _sinks_through(source := _whole(n.args[0]), view := tuple(shape[d] for d in order)):
            with graph.inserting_before(n):
                batch = get_fake(n, None).shape[:-2]
                viewed = _viewed(graph, source, view, made, unit=len(batch) > 0 and batch.numel() == 1)
                n.args = viewed, [order.index(d % len(shape)) for d in n.args[1]]


def _is_joined_again(n):
    """Whether XLA does a join once more for `n`, a view with other unit dimensions: it fuses the two where the view is
    read by what fuses nothing, a join, a slice or a result of the graph, and where the join or the view is a result.
    What computes on the join too would have both from one kernel, and a join not done by padding is a copy."""
    source = _whole(n)
    if source.target is not aten.cat.default or not is_padded(source) or _joined(
            source, get_fake(n, None).shape) is None:
        return False
    others = [x for x in source.users if x is not n]
    return (all(x.op == "output" or x.target in (aten.cat.default, aten.slice.Tensor) for x in n.users)
            and bool(others) and any(x.op == "output" for x in [*n.users, *others])
            and not any(map(_is_elementwise, others)))


def _view_before_permute(graph, n, permuted, shape, order):
    """View as `shape` what `permuted` permutes and permute that by `order` for `n`, a view of it, as TorchTPU makes a view
    from the tensor in memory; a permute of `n` is one with it."""
    with graph.inserting_before(n):
        view = graph.call_function(aten.reshape.default, (permuted.args[0], [*shape]))
        turned = graph.call_function(aten.permute.default, (view, order))
    with get_fake(n, None).fake_mode:
        view.meta["val"] = get_fake(permuted.args[0], None).new_empty(shape)
    turned.meta["val"] = get_fake(n, None)
    n.replace_all_uses_with(turned)
    graph.erase_node(n)
    for user in [x for x in turned.users if x.target is aten.permute.default]:
        user.args = view, [order[d] for d in user.args[1]]


def _split_of(n):
    """(the tensor, the axis, where it starts along that) of node `n` where it is a part of a split; None elsewhere."""
    if n.target is not operator.getitem or n.args[0].target is not aten.split_with_sizes.default:
        return None
    whole, sizes, axis = (*n.args[0].args, 0)[:3]
    return whole, axis % get_fake(whole, None).dim(), sum(sizes[:n.args[1]])


def _slice_of(n):
    """(the tensor, the axis, where it starts along that) of node `n` where it is a slice of step 1; None elsewhere."""
    if n.target is not aten.slice.Tensor:
        return None
    whole, axis, start, _, step = (*n.args, *(0, None, None, 1)[len(n.args) - 1:])
    shape = get_fake(whole, None).shape
    return None if step != 1 else (whole, axis % len(shape), slice(start, None).indices(shape[axis])[0])


def _slice_one(graph, n, source):
    """Have slice `n` of one element of a view that cuts or joins dimensions of `source` be a run of the dimension
    that one and the next make joined, as TorchTPU lowers a view of a view from its strides."""
    shape, (_, axis, start) = get_fake(n.args[0], None).shape, _slice_of(n) or (None, None, 0)
    if axis is None or axis + 1 == len(shape) or get_fake(n, None).shape[axis] != 1 or 1 in shape[axis:axis + 2] or (
            not _cuts(get_fake(source, None).shape, shape)):
        return
    size = shape[axis + 1]
    with graph.inserting_before(n), get_fake(n, None).fake_mode:
        new = source
        for op, *args in ((aten.reshape.default, [*shape[:axis], shape[axis] * size, *shape[axis + 2:]]),
                          (aten.slice.Tensor, axis, start * size, (start + 1) * size),
                          (aten.reshape.default, [*get_fake(n, None).shape])):
            made = graph.call_function(op, (new, *args))
            made.meta.update(n.meta, val=op(get_fake(new, None), *args))
            new = made
    n.replace_all_uses_with(new)
    graph.erase_node(n)


def _slice_before_view(graph, n, source):
    """Have slice `n` of a view that cuts dimensions of `source` be a view of a slice of that, as XLA's simplifier does:
    of a dimension the view leaves whole, or of the first elements of the major part of one it cuts. Not of the list of
    elements a scatter writes, which XLA makes only after that."""
    shape, size, (_, axis, start) = get_fake(n.args[0], None).shape, get_fake(source, None).shape, _slice_of(n) or (
        None, None, 0)
    if axis is None or not _cuts(size, shape) or get_fake(n, None).numel() == 0 or (
            str(source.target) == FILLED_ROWS and size[-1] == 1):
        return
    before, count = math.prod(shape[:axis]), get_fake(n, None).shape[axis]
    at = next((d for d in range(len(size)) if size[d] != 1 and math.prod(size[:d]) == before), None)
    if at is None or size[at] % shape[axis] or size[at] != shape[axis] and start:
        return
    minor = size[at] // shape[axis]
    with graph.inserting_before(n), get_fake(n, None).fake_mode:
        part = graph.call_function(aten.slice.Tensor, (source, at, start * minor, (start + count) * minor))
        part.meta.update(n.meta, val=aten.slice.Tensor(get_fake(source, None), *part.args[1:]))
        view = graph.call_function(aten.reshape.default, (part, [*get_fake(n, None).shape]))
        view.meta.update(n.meta)
    n.replace_all_uses_with(view)
    graph.erase_node(n)


def _slice_groups(graph, made, n, x, dim, start, _, step):
    """Have `n`, every `step`th element of `x` along `dim`, be a part of a view of the whole tensor, one of `made`,
    with groups of `step` as a dimension, as TorchTPU lowers a view of a view from its strides, through what cuts `x`
    from it, in the order `x` is stored in. A tensor cut once in its own dimensions is sliced by the step."""
    def sizes(x):
        return [*get_fake(x, None).shape]

    dim, viewed = dim % len(sizes(x)) - len(sizes(x)), False
    start = slice(start, None).indices(sizes(x)[dim])[0]
    while True:
        if x.target in VIEWS and sizes(x.args[0])[dim:] == sizes(x)[dim:]:
            x, viewed = x.args[0], True
        elif (split := _split_of(x)) and split[1] == dim + len(sizes(x)):
            x, start, viewed = split[0], start + split[2], True
        elif (cut := _slice_of(x)) and cut[1] == dim + len(sizes(x)):
            x, start, viewed = cut[0], start + cut[2], True
        else:
            break
    shape, dim = sizes(x), dim + len(sizes(x))
    if shape[dim] % step or x.op == "placeholder" or not (viewed or x.target in VIEWS):
        return
    def call(op, *args):
        new = graph.call_function(op, args)
        new.meta.update(n.meta, val=op(get_fake(args[0], None), *args[1:]))
        return new

    first = start // step
    with graph.inserting_before(n):
        groups = _viewed(graph, x, (*shape[:dim], shape[dim] // step, step, *shape[dim + 1:]), made,
                         stored=not get_fake(x, None).is_contiguous())
        part = call(aten.select.int, groups, dim + 1, start % step)
        part = call(aten.slice.Tensor, part, dim, first, first + sizes(n)[dim - len(shape)])
        n.replace_all_uses_with(part if sizes(part) == sizes(n) else call(aten.reshape.default, part, sizes(n)))


def _whole(n):
    """What `n` is a view of all of."""
    return _views(n)[-1]


def _is_attention(n):
    """Whether `n` is what an attention makes in a kernel of its own."""
    return str(n.target) == IN_PARTS or n.target is operator.getitem and n.args[0].target in CALLS


def _viewed(graph, n, shape, made, sinks=True, unit=False, stored=False):
    """Node `n` viewed as `shape`: the op that makes it on views of its operands, or a view of it. New nodes are `made`.
    One not to be done again does not `sinks`, nor does a view that only adds or drops unit dimensions through what
    others read too: XLA has one such op for all of them, but a conversion, which each of them does itself, and where
    the view is of matrices in a batch of one (`unit`), whose dimension a dot keeps."""
    alone = all(len(x.users) < 2 for x in _views(n))
    n = _whole(n)
    if (n, shape) not in made:
        sinks = sinks and (alone or unit or n.target is CONVERT or _cuts(get_fake(n, None).shape, shape))
        if shapes := sinks and _sinks_through(n, shape, stored):
            small = {x for x in shapes if _is_elementwise(n) and get_fake(x, None).numel() != get_fake(n, None).numel()}
            new = graph.node_copy(n, lambda x: _viewed(graph, x, shapes[x], made, x not in small, unit, stored))
            if n.target is aten.cat.default:
                new.args = new.args[0], _joined(n, shape)
        elif sinks and (cut := _cut_before_permute(n, shape)):
            new = graph.call_function(n.target, (_viewed(graph, n.args[0], cut[0], made), cut[1]))
        else:
            new = graph.call_function(aten.reshape.default, (n, list(shape)))
        val = get_fake(n, None)
        with val.fake_mode:
            new.meta["val"] = val.new_empty(shape)
        made[n, shape] = new
    return made[n, shape]


def _cut_before_permute(n, shape):
    """(the shape of a view of what `n` permutes, the order of its dimensions) for `n`, a permute, to make `shape` where
    that only cuts dimensions: a tensor is cut before it is transposed. None elsewhere."""
    if n.target is not aten.permute.default or not _turns(n):
        return None
    parts, left = [], [*shape]
    for size in get_fake(n, None).shape:
        part = [left.pop(0)] if left else [0]
        while math.prod(part) < size and left:
            part.append(left.pop(0))
        if math.prod(part) != size:
            return None
        parts.append(part)
    if left:
        return None
    order = [d % len(parts) for d in n.args[1]]
    read = sorted(range(len(parts)), key=order.__getitem__)
    at = {d: sum(len(parts[x]) for x in read[:i]) for i, d in enumerate(read)}
    return tuple(size for d in read for size in parts[d]), [
        at[d] + i for d, part in enumerate(parts) for i in range(len(part))]


def _sinks_through(n, shape, stored=False):
    """The shape of each operand of node `n` for `n` to make `shape`, a view; None where that is no view, or `n` is
    no elementwise op, of views where `shape` cuts, and no join along a dimension of several the view keeps."""
    whole = get_fake(n, None).shape
    joins = n.target is aten.cat.default
    if not (joins and _cuts(whole, shape) or _is_elementwise(n)) or tuple(whole) == tuple(shape) or _rounds_a_sum(
            n) or (not joins and _cuts(whole, shape) and not _computes_on_views(n, shape, stored)):
        return None
    shapes = {x: get_fake(x, None).shape for x in n.all_input_nodes}
    if joins:
        joined, axis = _axis(n, 1), _joined(n, shape)
        return None if axis is None else {
            x: (*shape[:axis], small[joined], *shape[axis + 1:]) for x, small in shapes.items()}
    shapes = {x: _broadcast_as(small, whole, shape) for x, small in shapes.items()}
    return shapes if None not in shapes.values() else None


def _computes_on_views(n, shape=None, stored=False):
    """Whether XLA merges a reshape of elementwise op `n` into what it reads: each tensor of its own size there is a view
    that cuts, but a dot's own columns, a join whose axis the reshape, if to `shape`, keeps, a sum, a repeat, or such an
    op on them, all of whose operands the reshape fits, or is viewed as `shape` by another reader too; or `n` only
    widens a dot, whose result it then is. What is computed from that result is no such op. A permute stops it, but for
    a reshape of the tensor as it is `stored`, which comes before that permute."""
    def widens_a_dot(x):
        return x.target is CONVERT and x.args[0].target in DOT_OPERANDS and (
            get_fake(x, None).itemsize > get_fake(x.args[0], None).itemsize)

    if widens_a_dot(n):
        return True

    def gives_way(x):
        made = _whole(x)
        if shape is not None and any(
                y.target in VIEWS and y.users and not _cuts(get_fake(y, None).shape, shape) for y in made.users):
            return True
        while made.target is aten.permute.default and not _turns(made):
            made = _whole(made.args[0])
        if stored and made.target is aten.permute.default:
            return _cuts(get_fake(_whole(made.args[0]), None).shape, get_fake(made.args[0], None).shape)
        if made.target in DOT_OPERANDS and _Told.cut(made):
            return False
        if made.target is aten.cat.default and shape is not None and _joined(made, shape) is None:
            return False
        return (_cuts(get_fake(made, None).shape, get_fake(x, None).shape)
                or made.target in (aten.sum.dim_IntList, aten.cat.default, aten.repeat.default)
                or _rounds_a_sum(made)
                or _is_elementwise(made) and not widens_a_dot(made) and (
                    _computes_on_views(made, stored=stored) if shape is None
                    else _sinks_through(made, shape, stored) is not None))

    whole = [x for x in n.all_input_nodes if get_fake(x, None).numel() == get_fake(n, None).numel()]
    return bool(whole) and all(map(gives_way, whole))


def _rounds_a_sum(n):
    """Whether `n` rounds a sum, a bias added to it or not: with it the result of one dot of a vector, or reduction."""
    source, value = n.args[0] if n.target is CONVERT else None, get_fake(n, None)
    if source is None or get_fake(source, None).dtype.itemsize <= value.dtype.itemsize:
        return False
    return any(x.target is aten.sum.dim_IntList and get_fake(x, None).numel() == value.numel() for x in (
        [source, *source.all_input_nodes] if source.target is aten.add.Tensor else [source]))


def _reduce_before_view(graph, n, made):
    """Have reduction `n` of what is computed on a view reduce the same computed on what is viewed, and view the result,
    where the view keeps the dimensions reduced. What only broadcasts make, as a one-hot, views nothing whole."""
    read, shape = n.args[0], get_fake(n.args[0], None).shape
    source = read
    while _is_elementwise(source) and source.target not in VIEWS:
        whole = [x for x in source.all_input_nodes if get_fake(x, None).numel() == get_fake(read, None).numel()]
        if not whole:
            return
        source = whole[0]
    whole = get_fake(_whole(source), None).shape
    dims = [_kept(shape, d % len(shape), whole) for d in n.args[1]]
    if _whole(source) is source or not _cuts(shape, whole) or None in dims:
        return
    with graph.inserting_before(n):
        sums = graph.call_function(n.target, (_viewed(graph, read, tuple(whole), made), dims, *n.args[2:]), n.kwargs)
        with get_fake(n, None).fake_mode:
            sums.meta["val"] = n.target(get_fake(sums.args[0], None), *sums.args[1:], **n.kwargs)
        view = graph.call_function(aten.reshape.default, (sums, [*get_fake(n, None).shape]))
    view.meta["val"] = get_fake(n, None)
    n.replace_all_uses_with(view)
    graph.erase_node(n)


def _sum_of_viewed(graph, n):
    """Have sum `n` of a broadcast times a view that cuts the dimensions kept, permuted, sum the product with the whole
    tensor, and view what that makes, rounded, as XLA moves the reshape of a grouped dot's weight after the dot."""
    product = n.args[0]
    if product.target is not aten.mul.Tensor or len(product.all_input_nodes) != 2:
        return
    for x, other in (product.args, product.args[::-1]):
        if (found := _permuted_view(x)) and _computed_from(other).target is aten.expand.default:
            break
    else:
        return
    if get_fake(x, None).shape != get_fake(other, None).shape:
        return
    source, ops, seen = found
    sizes, strides = [*seen.shape], [*seen.stride()]
    summed = n.args[1][0] % len(sizes)
    whole = [*get_fake(source, None).shape]
    by_stride = sorted((d for d, size in enumerate(sizes) if size != 1), key=lambda d: -strides[d])
    kept = [d for d in by_stride if d != summed]
    at = [d for d, size in enumerate(whole) if size == sizes[summed] and math.prod(whole[d + 1:]) == strides[summed]]
    if not at or kept != sorted(kept) or len(whole) != 2:
        return
    last = next(iter(n.users)) if len(n.users) == 1 else n
    last = last if _rounds_a_sum(last) else n

    def call(op, *args, **kwargs):
        new = graph.call_function(op, args, kwargs)
        fakes = [get_fake(x, None) if isinstance(x, torch.fx.Node) else x for x in args]
        with get_fake(n, None).fake_mode:
            new.meta["val"] = op(*fakes, **kwargs)
        return new

    with graph.inserting_before(n):
        units = [d for d, size in enumerate(sizes) if size == 1]
        turned = call(aten.reshape.default, call(aten.permute.default, other, [*units, *by_stride]), whole)
        for op in ops:
            source = call(op.target, source, *op.args[1:], **op.kwargs)
        order = [at[0], 1 - at[0]]
        factors = [call(aten.permute.default, y, order) for y in (turned, source)]
        new = call(n.target, call(aten.mul.Tensor, *factors), [0], False, **n.kwargs)
        if last is not n:
            new = call(last.target, new, *last.args[1:], **last.kwargs)
    with graph.inserting_before(last):
        view = call(aten.reshape.default, new, [*get_fake(last, None).shape])
    last.replace_all_uses_with(view)
    graph.erase_node(last)
    if last is not n:
        graph.erase_node(n)


def _computed_from(n):
    """What `n` computes element by element from, through the views that only add or drop unit dimensions."""
    while (_is_elementwise(n) and len(n.all_input_nodes) == 1
           or n.target in VIEWS and not _cuts(get_fake(n.args[0], None).shape, get_fake(n, None).shape)):
        n = n.args[0]
    return n


def _permuted_view(n):
    """(the tensor, the ops, how it lies) where `n` is a tensor of which a view cuts dimensions, permuted, after the ops
    of one operand on the way; None elsewhere. How it lies is a tensor without elements, with the strides of `n`."""
    path, permuted = [], False
    while _is_elementwise(n) and len(n.all_input_nodes) == 1 or n.target in {*VIEWS, *ORDERS}:
        path.append(n)
        permuted |= n.target is aten.permute.default and _turns(n)
        n = n.args[0]
        if path[-1].target in VIEWS and _cuts(get_fake(n, None).shape, get_fake(path[-1], None).shape):
            break
    else:
        return None
    seen = torch.empty(get_fake(n, None).shape, device="meta")
    for x in reversed(path):
        if x.target in VIEWS:
            seen = seen.reshape(get_fake(x, None).shape)
        elif x.target in ORDERS:
            seen = x.target(seen, *x.args[1:])
    return (n, [x for x in reversed(path) if x.target not in {*VIEWS, *ORDERS}], seen) if permuted else None


def _computed_before_views(graph):
    """The elementwise ops of several of `graph` whose operands are views of tensors of one shape, or one element, each
    with that shape, where no other op reads those views, as in XLA's reshape mover: to it what is computed alike twice
    is one tensor, and only a join or an attention's own kernel keeps unit dimensions. A repeated tensor has none of
    those the others keep, so a view of one is not moved. It goes in rounds: an op whose operands are not all views yet
    keeps the views it reads, and so what else reads them, where they are."""
    shapes, moved, values, alike = {}, {}, {}, {}

    def viewed(x):
        source = _whole(x)
        whole = get_fake(source, None).shape
        if not _cuts(whole, get_fake(x, None).shape):
            return moved.get(source)
        if source.target is aten.expand.default:
            return None
        made = source
        while made.target in ORDERS | KEPT:
            made = _whole(made.args[0])
        keeps_units = source.target is aten.cat.default or _is_attention(made)
        return tuple(size for size in whole if size != 1 or keeps_units)

    def is_kept(n):
        return n.target in KEPT or n.target is aten.permute.default and _moves_units(n) or (
            n.target in VIEWS and not _cuts(get_fake(n.args[0], None).shape, get_fake(n, None).shape))

    for n in graph.nodes:
        if n.op == "call_function" and is_kept(n):
            values[n] = values[n.args[0]]
        else:
            read = str(torch.fx.map_arg((n.args, n.kwargs), lambda x: f"%{values[x]}"))
            values[n] = alike.setdefault((n.target, read) if n.op == "call_function" else n, len(alike))
    readers = {value: [] for value in values.values()}
    for n in graph.nodes:
        for x in () if n.op == "call_function" and is_kept(n) else n.all_input_nodes:
            readers[values[x]].append(n)
    for n in graph.nodes:
        if n.op == "call_function" and _is_elementwise(n) and not is_kept(n):
            tensors = [x for x in n.all_input_nodes if get_fake(x, None).numel() != 1]
            if all(get_fake(x, None).shape == get_fake(n, None).shape for x in tensors):
                shapes[n] = tensors
    found = True
    while found:
        found = {n: wholes.pop() for n, tensors in shapes.items() if n not in moved and len(
            wholes := {viewed(x) for x in tensors}) == 1 and None not in wholes}
        while stays := [n for n in found if any(
                user not in moved and user not in found for x in shapes[n] for user in readers[values[x]])]:
            for n in stays:
                del found[n]
        moved.update(found)
    return {n: whole for n, whole in moved.items() if len(shapes[n]) > 1}


def _compute_before_views(graph, n, whole, made):
    """Have `n` compute on the tensors of shape `whole` its operands are views of, and view what it makes, as XLA's
    reshape mover does."""
    with graph.inserting_before(n):
        new = _viewed(graph, n, whole, made)
        view = graph.call_function(aten.reshape.default, (new, [*get_fake(n, None).shape]))
    view.meta["val"] = get_fake(n, None)
    n.replace_all_uses_with(view)
    graph.erase_node(n)


def _split_before_view(graph, split, source):
    """Split `source`, of which `split` splits a view, and view its parts, where the view keeps the dimension split."""
    whole, shape = get_fake(source, None).shape, get_fake(split.args[0], None).shape
    axis = _kept(shape, _axis(split, 2), whole)
    if axis is not None and _cuts(whole, shape):
        _split_before(graph, split, source, axis, lambda new, part: (
            aten.reshape.default, (new, [*get_fake(part, None).shape])))


def _split_before_permute(graph, split, source, order):
    """Split `source`, of which `split` splits what `order` permutes, and permute its parts, as a slice."""
    axis = order[_axis(split, 2)] % len(order)
    _split_before(graph, split, source, axis, lambda new, part: (aten.permute.default, (new, order)))


def _split_before(graph, split, source, axis, remade):
    """Split `source` along `axis` in place of `split`, each part `remade` from the new one: an op and its arguments."""
    with graph.inserting_before(split):
        parts = graph.call_function(split.target, (source, split.args[1], axis))
    with get_fake(source, None).fake_mode:
        parts.meta["val"] = split.target(*(get_fake(x, None) if x is source else x for x in parts.args))
    for part in [*split.users]:
        with graph.inserting_before(part):
            new = graph.call_function(operator.getitem, (parts, part.args[1]))
            made = graph.call_function(*remade(new, part))
        new.meta["val"], made.meta["val"] = parts.meta["val"][part.args[1]], part.meta["val"]
        part.replace_all_uses_with(made)
        graph.erase_node(part)


def _permute_last(graph):
    """Have a slice, a reduction and an elementwise op of one tensor and broadcasts work on what a permute reads, and
    permute what they make, as TorchTPU takes each view from the tensor in memory and XLA moves a transpose after them."""
    waiting = [*graph.find_nodes(op="call_function", target=aten.permute.default)]
    while waiting:
        permuted = waiting.pop()
        waiting += [turned for n in [*permuted.users] if (turned := _before_permute(graph, n, permuted))]
        if not permuted.users:
            graph.erase_node(permuted)


def _before_permute(graph, n, permuted):
    """Have `n` work on what `permuted` permutes and a permute of that in its place, which it returns; None where `n`
    stays after the permute. A permute of it is one with it."""
    source, order = permuted.args[0], [d % len(permuted.args[1]) for d in permuted.args[1]]
    shape, others = get_fake(permuted, None).shape, [x for x in n.all_input_nodes if x is not permuted]
    if n.target is aten.permute.default:
        n.args = source, [order[d] for d in n.args[1]]
        return n

    def call(op, *args):
        new = graph.call_function(op, args)
        with get_fake(n, None).fake_mode:
            new.meta["val"] = op(get_fake(args[0], None), *args[1:])
        return new

    def turned_back(x):
        small = get_fake(x, None).shape
        if x is permuted or small.numel() == 1:
            return source if x is permuted else x
        if len(small) < len(shape):
            x = call(aten.reshape.default, x, [1] * (len(shape) - len(small)) + [*small])
        return call(aten.permute.default, x, [order.index(d) for d in range(len(order))])

    args, after = None, order
    if n.target is aten.slice.Tensor:
        args = order[_axis(n, 1)], *n.args[2:]
    elif not _turns(permuted):
        return None
    elif n.target in REDUCTIONS and len(n.args) > 1 and n.args[1]:
        args = [order[d] for d in n.args[1]], *n.args[2:]
        if not (len(n.args) > 2 and n.args[2]):
            kept = [d for d in order if d not in args[0]]
            after = [sorted(kept).index(d) for d in kept]
    elif (not _is_elementwise(n) or n.target in {*VIEWS, *ORDERS, *KEPT} or str(n.target) in ROWS
          or get_fake(n, None).shape != shape or any(get_fake(x, None).numel() == shape.numel() for x in others)):
        return None
    with graph.inserting_before(n):
        new = graph.node_copy(n, turned_back)
        if args is not None:
            new.args = source, *args
            new.meta["npu_turned"] = True
        fakes = torch.fx.map_arg((new.args, new.kwargs), lambda x: get_fake(x, None))
        with get_fake(n, None).fake_mode:
            new.meta["val"] = n.target(*fakes[0], **fakes[1])
        turned = call(aten.permute.default, new, after)
    n.replace_all_uses_with(turned)
    graph.erase_node(n)
    return turned


def _turns(n):
    """Whether permute `n` changes the order of dimensions other than unit ones."""
    shape = get_fake(n.args[0], None).shape
    kept = [d % len(shape) for d in n.args[1] if shape[d] != 1]
    return kept != sorted(kept)


def _cuts(whole, shape):
    """Whether a view of `whole` as `shape` cuts or joins dimensions, more than adds or drops unit ones."""
    return [size for size in whole if size != 1] != [size for size in shape if size != 1]


def _axis(n, at):
    """The dimension of what it works on that node `n` splits or joins along, its argument `at`."""
    return (n.args[at] if len(n.args) > at else 0) % len(get_fake(n.all_input_nodes[0], None).shape)


def _joined(n, shape):
    """The dimension of `shape`, a view of what join `n` makes, along which that is joined; None where it is cut."""
    return _kept(get_fake(n, None).shape, _axis(n, 1), shape)


def _kept(whole, axis, shape):
    """The dimension of `shape`, a view of `whole`, that is dimension `axis` of that; None where it is cut or joined."""
    return next((d for d, size in enumerate(shape) if size == whole[axis] != 1 and math.prod(shape[d:]) == math.prod(
        whole[axis:])), None)


def _broadcast_as(small, whole, shape):
    """The shape that broadcasts to `shape`, a view of `whole`, as `small` does to `whole`; None where none does."""
    def spans(sizes):
        return [(math.prod(sizes[d + 1:]), math.prod(sizes[d:])) for d in range(len(sizes))]

    small, out = [1] * (len(whole) - len(small)) + list(small), []
    repeated = [span for span, size, whole_size in zip(spans(whole), small, whole) if size != whole_size]
    for size, (low, high) in zip(shape, spans(shape)):
        shared = [(min(high, h), max(low, l)) for l, h in repeated if max(low, l) < min(high, h)]
        out.append(1 if shared else size)
        if shared and math.prod(h for h, _ in shared) != size * math.prod(l for _, l in shared):
            return None
    return tuple(out)


def _slot(dims, layout):
    return tuple(dims[d] for d in reversed(layout) if dims[d][0] != 1)


def _copy(graph, told, readers, layout):
    """Have the (user, node read, the node to copy) `readers`, views of one value, read a copy of the first in `layout`
    of what it was `told` as, its elements in memory in the order they read; a part of a split by a split of its own.
    The copy and what it reads are buffers; a scatter and the result of a kernel of its own are one already. A copy of a
    clone copies what that clones, as XLA simplifies a copy of a copy, unless a reshape, a kernel of XLA's, is there.
    A reader whose views another reader shares reads the copy once that one does."""
    at = {n: i for i, n in enumerate(graph.nodes)}
    first, readers = min((source for *_, source in readers), key=at.get), sorted(readers, key=lambda reader: at[reader[0]])
    order = next(filter(None, (_order_read(*reader) for reader in readers if reader[2] is first)), None) or [
        *range(get_fake(first, None).dim())]
    copies, is_turned = {}, order != sorted(order)
    cloned = first.args[0] if first.target is aten.clone.default and not _is_cut(first.args[0]) else first
    with graph.inserting_after(first):
        source = _permuted(graph, cloned, order) if is_turned else cloned
    with graph.inserting_after(source):
        made = graph.call_function(aten.clone.default, (source,), {"memory_format": torch.contiguous_format})
    made.meta.update(first.meta, val=get_fake(source, None).clone(memory_format=torch.contiguous_format))
    made.meta[SLOT] = _turned_slot(_slot(told.tensors[first][1], layout), order)
    with graph.inserting_after(made):
        copies[first] = _permuted(graph, made, [order.index(d) for d in range(len(order))]) if is_turned else made
    for user, read, source in readers:
        if user.target is operator.getitem:
            with graph.inserting_before(user):
                whole, split = user.args[0], graph.node_copy(user.args[0])
            user.args = split, user.args[1]
            if not whole.users:
                graph.erase_node(whole)
            user = split
        while user is not made and not any(read in _views(x) for x in user.all_input_nodes):
            user = user.args[0]
        if user is made:
            continue
        seen = next(x for x in user.all_input_nodes if read in _views(x))
        if seen not in copies:
            with graph.inserting_before(user):
                copies[seen] = new = _seen_again(graph, seen, source, copies[first], source is first)
            new.meta.update(seen.meta, val=get_fake(seen, None).clone())
            if seen in told.tensors and told.tensors[seen][0] is told.tensors[first][0]:
                new.meta[SLOT] = _slot(told.tensors[seen][1], layout)
            elif new.target in ORDERS and new.meta.pop(SLOT, None) and (slot := _slot_of(new)):
                new.meta[SLOT] = slot
        user.replace_input_with(seen, copies[seen])
    source = _made(cloned)
    made.meta["inductor_realize_to_strides"] = True
    if all(user.op == "output" for user, *_ in readers):
        made.meta["npu_own_kernel"] = True
    if SLOT in first.meta and first.meta[SLOT] == _slot(told.tensors[first][1], layout):
        made.meta["npu_tiled"] = True
    if "npu_tiled" not in made.meta or source.target not in (aten.slice.Tensor, aten.select.int):
        _keep_in_memory(source)


def _copy_sum(graph, n, slot):
    """Have sum `n`, which no loop over a gather makes, lie as `slot` and all that reads it read a copy in the slot it
    had, as XLA copies what a reduction makes; a mean is a sum, its copy and a product to XLA."""
    total = n
    if n.target is aten.mean.dim:
        with graph.inserting_before(n):
            total = graph.call_function(aten.sum.dim_IntList, n.args, n.kwargs)
        val = total.target(*torch.fx.map_arg(n.args, lambda x: get_fake(x, None)), **n.kwargs)
        total.meta.update(n.meta, val=val)
    with graph.inserting_after(total):
        made = graph.call_function(aten.clone.default, (total,), {"memory_format": torch.contiguous_format})
    made.meta.update(n.meta, val=get_fake(total, None).clone(memory_format=torch.contiguous_format),
                     inductor_realize_to_strides=True)
    if total is n:
        n.replace_all_uses_with(made, lambda user: user is not made)
    else:
        count = get_fake(n.args[0], None).numel() // get_fake(n, None).numel()
        n.target, n.args, n.kwargs = aten.mul.Tensor, (made, 1 / count), {}
    total.meta[SLOT] = slot
    _keep_in_memory(total)


def _keep_in_memory(n):
    """Have `n` be a buffer; a scatter and the result of a kernel of its own are one already, and widened integers none."""
    if not (_is_widened(n) or n.target in SCATTERS or str(n.target) in (IN_PARTS, FILLED_ROWS) or (
            n.target is operator.getitem and n.args[0].target in {*CALLS, *SORTS, aten.topk.default, TOPK_ROWS})):
        n.meta["inductor_realize_to_strides"] = True


def _write_for_calls(graph):
    """Have what computes or copies an operand of an attention write it in the order the attention reads, its
    dimensions' own, as XLA constrains the operands of that call: no kernel of its own reorders it then."""
    for n in [n for n in graph.nodes if n.target in CALLS]:
        for x in dict.fromkeys(x for x in n.args[:3] if not get_fake(x, None).is_contiguous()):
            copy = x.args[0] if x.target in ORDERS else x
            is_copy = copy is not x and copy.target is aten.clone.default and len(copy.users) == 1
            if not is_copy and not (_computes_elementwise(copy) and len(copy.users) == len(x.users) == 1):
                continue
            with graph.inserting_before(n):
                source = _permuted(graph, copy.args[0], _dims_ordered(x)) if is_copy else x
                made = graph.call_function(aten.clone.default, (source,), {"memory_format": torch.contiguous_format})
            made.meta.update(copy.meta, val=get_fake(x, None).contiguous(), inductor_realize_to_strides=True)
            if copy is not x and SLOT in copy.meta:
                order = _dims_ordered(x)
                made.meta[SLOT] = _turned_slot(copy.meta[SLOT], order)
            x.replace_all_uses_with(made, delete_user_cb=lambda user: user is not made)
            if is_copy:
                graph.erase_node(x)
                graph.erase_node(copy)


def _is_cut(n):
    """Whether `n` sees a tensor through a view that cuts or joins dimensions, among permutes and views."""
    while n.target in {*VIEWS, *ORDERS}:
        if n.target in VIEWS and _cuts(get_fake(n.args[0], None).shape, get_fake(n, None).shape):
            return True
        n = n.args[0]
    return False


def _is_folded(n):
    """Whether XLA folds the columns of the image convolution `n` reads, into 8 strips: that of a batch under 8, two
    columns a strip or more with their padding, where a strip holds the kernel's reach."""
    image, weight = (get_fake(x, None).shape for x in n.args[:2])
    width = image[-1] + 2 * n.args[4][-1]
    return image[0] < STRIPS and width >= 2 * STRIPS and -(-width // STRIPS) >= weight[-1] - 1


def _order_read(user, read, source):
    """The dimensions of node `source` in the order of the permute of it through which `user` reads it as `read`, or
    that `user` is, with the channels last of an image a convolution reads; None where there is no such."""
    x = next((x for x in user.all_input_nodes if read in _views(x)), source)
    while x is not source and x.target in {*VIEWS, *ORDERS} and x.args[0] is not source:
        x = x.args[0]
    if x is source and user.target is aten.convolution.default and x is user.args[0]:
        return [0, *range(2, get_fake(x, None).dim()), 1]
    if x is source:
        x = user
    return _dims_ordered(x) if x.target in ORDERS else None


def stored_order(node, past=None):
    """The order of the dimensions of dot `node` in memory in which the matmul that alone reads it, through views and
    permutes, finds its rows in strides, where the dimensions' own has none; else None; as if clone `past` were not there.
    XLA's dot reads the result of another in any order, and no copy of it."""
    size, steps, user = get_fake(node, None).shape, [], node
    while len(user.users) == 1 and ((user := next(iter(user.users))) is past or user.target in {*VIEWS, *ORDERS}):
        steps += [user] if user is not past else []
    if user.target not in DOT_OPERANDS or not all(isinstance(n, int) for n in size):
        return None
    for order in itertools.permutations(range(len(size))):
        seen = torch.empty([size[d] for d in order], device="meta").permute(*(order.index(d) for d in range(len(size))))
        try:
            for step in steps:
                seen = seen.view(get_fake(step, None).shape) if step.target in VIEWS else step.target(seen, *step.args[1:])
        except (RuntimeError, ValueError):
            continue
        if [*order] == sorted(order):
            return None
        if seen.is_contiguous():
            return order
    return None


def _dims_ordered(n):
    """The dimensions of what node `n` of ORDERS permutes, in the order it has them."""
    if n.target is aten.permute.default:
        return [d % len(n.args[1]) for d in n.args[1]]
    order = [*range(get_fake(n, None).dim())]
    a, b = n.args[1:] if len(n.args) > 1 else (0, 1)
    order[a], order[b] = order[b], order[a]
    return order


def _permuted(graph, n, order):
    new = graph.call_function(aten.permute.default, (n, order))
    new.meta.update({k: v for k, v in n.meta.items() if k != SLOT}, val=get_fake(n, None).permute(order))
    return new


def _seen_again(graph, seen, source, copy, is_of_source):
    """`copy`, of `source` or of another view of the same, seen as node `seen` sees `source`: through the same permutes,
    if any."""
    path = [seen]
    while path[-1] is not source and path[-1].target in {*VIEWS, *ORDERS}:
        path.append(path[-1].args[0])
    if path[-1] is not source or not any(x.target in ORDERS for x in path[:-1]):
        return graph.call_function(aten.reshape.default, (copy, [*get_fake(seen, None).shape]))
    if not is_of_source:
        copy = graph.call_function(aten.reshape.default, (copy, [*get_fake(source, None).shape]))
        copy.meta["val"] = get_fake(source, None).clone()
    for x in reversed(path[:-1]):
        copy = graph.node_copy(x, lambda _: copy)
        copy.meta.pop(SLOT, None)
    return copy


def _views(n):
    """`n` and what it is a view of all of, view by view; a permute that moves only unit dimensions is one."""
    out = [n]
    while out[-1].target in VIEWS or out[-1].target is aten.permute.default and _moves_units(out[-1]):
        out.append(out[-1].args[0])
    return out


def _moves_units(n):
    """Whether permute `n` leaves the dimensions of more than one element in their order."""
    shape = get_fake(n.args[0], None).shape
    order = [d % len(shape) for d in n.args[1] if shape[d] != 1]
    return order == sorted(order)


class _Told:
    """An FX graph as the ops of contract.layout_assignment, unit dimensions and reshapes of reshapes left out: `ops` in
    order; of a node its op and the (elements, dimension, step) of each of that one's; of an op's operand the node that
    reads it and the one read; the `images`, ops of positions by channels, of what is computed on a convolution's alone;
    the ops of the graph's results; the `cuts`, parts that another is taken of, with what they are of it; the
    `first` node of such parts; the `sums`, (node, the reduction) of what rounds or scales one in its node, which XLA
    copies behind that, as it does a reduction's result; the `sharers`, (node, what it reads) of more that read the one
    op of a broadcast; and of a node its `twins`, which compute the same."""

    def __init__(self, graph):
        self.rules = compiler_bridge.compiler_contract("layout_assignment")
        self.ops, self.tensors, self.places, self.lists, self.numbers, self.images = [], {}, {}, {}, {}, {}
        self.cuts, self.first, self.choices, self.checks, self.sharers, self.sums = {}, {}, {}, {}, {}, {}
        self.twins, values = {}, {}
        for n in graph.nodes:
            if n.op != "output" and isinstance(get_fake(n, None), torch.Tensor):
                twin = n if self._is_cut_again(n) else self._twin(n, values)
                if twin in self.tensors and twin not in self.images:
                    self.tensors[n] = self.tensors[twin]
                    self.twins.setdefault(twin, []).append(n)
                else:
                    self._tell(n)
            elif n.target in CALLS:
                self.lists[n] = self._call(n),
            elif n.target in (aten.topk.default, TOPK_ROWS) and (ops := self._topk(n)):
                self.lists[n] = ops
            elif n.target in SORTS and len(self._dims(n)) == 1:
                sort = self._op(self.rules.CALL, [n.meta["val"][0].numel()], n, n.all_input_nodes)
                self.lists[n] = sort, self._op(self.rules.SAME, sort.shape, n, [sort])
            elif n.target in (*SPLITS, aten.unbind.int):
                self.lists[n] = None
        output = next(n for n in graph.nodes if n.op == "output")
        self.results = list(dict.fromkeys(
            op for n in output.all_input_nodes if n in self.tensors for op in self._result(n)))
        kept, read = [], {*self.results, *(
            self.tensors[x][0] for n in graph.nodes if n not in self.tensors or self.tensors[n][0].kind == self.rules.SOURCE
            for x in n.all_input_nodes if x in self.tensors)}
        for op in reversed(self.ops):
            if op.kind != self.rules.RESHAPE or op in read:
                kept.append(op)
                read.update(op.args)
        self.ops = kept[::-1]

    @staticmethod
    def _twin(n, values):
        """The node before `n` that computes the same on the same, which is one to XLA; itself where there is none."""
        if n.op != "call_function":
            return n
        args, kwargs = torch.fx.map_arg((n.args, n.kwargs), lambda x: values.get(x, x))
        return values.setdefault(n, values.setdefault(str((n.target, args, kwargs)), n))

    def both(self, op, user, read):
        """(`user`, what it reads), the further readers of broadcast `op`, and the same of the twins of each."""
        for user, read in [(user, read), *self.sharers.get(op, ())]:
            yield user, read
            for twin in self.twins.get(user, ()):
                yield twin, next((x for x in twin.all_input_nodes if x is read or x in self.twins.get(read, ())), read)

    def _op(self, kind, shape, node, reads=(), **what):
        """A new op of `node` over `reads`, ops or the nodes that make them."""
        nodes = reads
        if kind not in (self.rules.SAME, self.rules.RESHAPE):
            reads = [self._whole(x, [k for k in self._told(x).shape if k != 1], node) for x in reads]
        args = [self._told(x) for x in reads]
        op = self.rules.Op(kind, tuple(shape), torch.finfo(dtype).bits if (
            dtype := self._val(node).dtype).is_floating_point else 32, tuple(args), **what)
        for i, x in enumerate(nodes):
            if isinstance(x, torch.fx.Node):
                self.places[op, i] = node, x
        self.ops.append(op)
        return op

    def _result(self, n):
        """The ops of result `n` of the graph: of a slice the slice too, which is the result to XLA, not only the reshape
        that leaves its unit dimensions out."""
        op = self.tensors[n][0]
        return (op, op.args[0]) if n.target is aten.slice.Tensor and op.kind == self.rules.RESHAPE else (op,)

    def _told(self, x):
        return self.tensors[x][0] if isinstance(x, torch.fx.Node) else x

    def _whole(self, x, size, n):
        """`x` read by node `n` in the dimensions `size`, which its op may have with unit ones."""
        return x if self._told(x).shape == tuple(size) else self._op(self.rules.RESHAPE, size, n, [x])

    def _with_units(self, x, size):
        """The dimensions `size` of a tensor as the op of `x`, of as many longer than one, has them, unit ones too."""
        own, shape = iter(size), self._told(x).shape
        return [1 if k == 1 else next(own) for k in shape] if len(shape) - shape.count(1) == len(size) else size

    @staticmethod
    def _val(n):
        val = get_fake(n, None)
        return val if isinstance(val, torch.Tensor) else val[0]

    @staticmethod
    def _dims(n):
        """The dimensions of node `n` that are not unit ones."""
        return [d for d, size in enumerate(_Told._val(n).shape) if size != 1]

    def _made(self, n, op, dims=None):
        own = iter(self._dims(n))
        self.tensors[n] = op, dims or [(size, None if size == 1 else next(own), 1) for size in op.shape]

    def _call(self, n):
        """The op of a kernel of its own, which reads its tensors and makes its first row by row; of an attention made of
        the scores and their softmax, that of those."""
        size = [size for size in n.meta["val"][0].shape if size != 1]
        plan = FUSED_SDPA.plan(*FUSED_SDPA.arguments(n.target, *(
            get_fake(x, None) if isinstance(x, torch.fx.Node) else x for x in n.args), **n.kwargs))
        in_parts = plan["kernel"] is online_softmax.launch and self._attention_in_parts(
            n, size, [n.args[0]], [n.args[1]], n.args[2])
        return in_parts or self._op(self.rules.CALL, size, n, [
            x for x in n.args if isinstance(x, torch.fx.Node) and x in self.tensors])

    def _topk(self, n):
        """The ops of the values and the places topk `n` takes: a sort of whole rows, which reads and makes them a row a
        lane, what it sorts along the major dimension, but a prefix sort, which reads and makes them row by row,
        after its operand has its layout, as a scatter. None where no kernel takes them or one of bfloat16 words
        does, XLA's TopKBatchMajorSmallK, which reads them in their own order."""
        plan = TOPK.plan(*TOPK.arguments(n.target, *(
            get_fake(x, None) if isinstance(x, torch.fx.Node) else x for x in n.args), **n.kwargs))
        words = self._val(n.args[0]).dtype == torch.bfloat16
        if not isinstance(plan, dict) or "one" in plan or "whole" in plan and words:
            return None
        *rows, k = n.meta["val"][0].shape
        size = [*(row for row in rows if row != 1), k]
        sort = {"dims": (len(size) - 1,)} if "whole" in plan else {}
        lanes, whole = compiler_bridge.target().vector_lanes, get_fake(n.args[0], None).shape
        if sort and len(size) == 2 and min(size[0], whole[-1]) >= lanes:
            sort["part"] = "sort"
        taken = self._op(self.rules.CALL, size, n, [n.args[0]], **({"part": "scatter"} if "prefix" in plan else sort))
        return taken, self._op(self.rules.SAME, size, n, [taken], **(sort if "part" in sort else {}))

    def _attention_in_parts(self, n, size, query, key, value):
        """The op of attention `n` of several rows a head over its scores, a dot of the parts of `query` and `key`
        joined, and its `value`, as XLA has it; None of another, whose kernel joins the parts."""
        shapes = [[*self._val(x[0]).shape[1:3], sum(self._val(part).shape[3] for part in x)] for x in (query, key)]
        if len(size) != 3 or self._val(value).shape[0] != 1 or shapes[0][0] != shapes[1][0] or 1 in shapes[1]:
            return None
        joined = [x[0] if len(x) == 1 else self._op(self.rules.SAME, shape, n, [
            self._whole(part, [*shape[:2], self._val(part).shape[3]], n) for part in x], part="concatenate", axis=2)
                  for shape, x in zip(shapes, (query, key))]
        dot = self.rules.dot_dimensions(*shapes, (2,), (2,), 1, compiler_bridge.target().vector_lanes)
        scores = self._op(self.rules.DOT, [*shapes[0][:2], shapes[1][1]], n, joined, dot=dot)
        return self._op(self.rules.CALL, size, n, [scores, value])

    def _tell(self, n):
        shape, target = self._val(n).shape, n.target
        size = [shape[d] for d in self._dims(n)]
        source = n.args[0] if n.args and isinstance(n.args[0], torch.fx.Node) else None
        if n.op == "placeholder":
            return self._made(n, self._op(self.rules.INPUT, size, n))
        if source in self.lists and source.target in (aten.topk.default, TOPK_ROWS, *SORTS):
            return self._made(n, self.lists[source][n.args[1]])
        if source in self.lists and source.target not in CALLS:
            return self._tell_part(n, source.args[0], source.target is aten.unbind.int)
        if source in self.lists and n.args[1] == 0:
            return self._made(n, *self.lists[source])
        if target is aten.convolution.default:
            return self._tell_convolution(n, size)
        if target is torch.ops.torchsim.strips_conv2d.default:
            return self._tell_strips_of_images(n, size)
        if str(target) == IN_PARTS and (op := self._attention_in_parts(n, size, *n.args[:3])):
            return self._made(n, op)
        if target in (aten._grouped_mm.default, PICK):
            return self._made(n, self._op(self.rules.CALL, size, n, n.args[:2]))
        if str(target) == FILLED_ROWS:
            return self._made(n, self._op(self.rules.CALL, size, n, n.args[1:2], dims=(0,), part="scatter"))
        if target in DOT_OPERANDS and (op := self._dot(n)):
            return self._made(n, *op)
        if target in (aten.slice.Tensor, aten.select.int):
            return self._tell_part(n, source, target is aten.select.int)
        if target is aten.cat.default:
            return self._tell_join(n)
        if target is aten.constant_pad_nd.default and {*self._dims(source)} <= {*self._dims(n)}:
            part = self._whole(source, [self._val(source).shape[d] for d in self._dims(n)], n)
            return self._made(n, self._op(self.rules.SAME, size, n, [part], part="pad"))
        if target in SCATTERS and (op := self._scatter(n, size)):
            return self._made(n, op)
        if target in GATHERS and (op := self._gather(n, size)):
            return self._made(n, op)
        if target is aten.cumsum.default and len(size) > 1 and (axis := n.args[1] % len(shape)) in self._dims(n):
            return self._made(n, self._op(
                self.rules.SAME, size, n, [source], part="scan", axis=self._dims(n).index(axis)))
        if target is aten.gather.default and len(size) > 1:
            return self._tell_elements(n, size)
        if target in UPDATES:
            return self._made(n, self._update(n, size))
        if target is aten.copy.default and (copied := n.args[1]) in self.tensors:
            return self._made(n, self._op(self.rules.SAME, size, n, [self._whole(copied, size, n)]) if (
                self._val(copied).numel() == self._val(n).numel()) else self._broadcast(n, copied, shape))
        if target in VIEWS or target in KEPT or (
                target is aten.expand.default and self._val(source).numel() == self._val(n).numel()):
            return self._tell_view(n, source, size)
        if target in ORDERS:
            return self._tell_order(n, source, size)
        if target is aten.expand.default:
            return self._made(n, self._broadcast(n, source, shape))
        if _has_tag(n, torch.Tag.reduction) and source in self.tensors and any(
                isinstance(dims, (list, tuple)) for dims in n.args[1:2]):
            return self._tell_sum(n, source, size)
        if _rounds_a_sum(n) and source.target is aten.sum.dim_IntList and len(source.users) == 1:
            return self._made(n, self.tensors[source][0])
        if _is_elementwise(n) or target is PACK or str(target) in ROWS:
            return self._tell_elementwise(n, shape, size)
        return self._made(n, self._op(self.rules.SOURCE, size, n))

    def _tell_elements(self, n, size):
        """A gather of single elements, which XLA makes as one vector and reshapes."""
        flat = self._op(self.rules.SOURCE, [math.prod(size)], n)
        self._made(n, self._op(self.rules.RESHAPE, size, n, [flat]))

    def _tell_elementwise(self, n, shape, size):
        """An op element by element, on images where all it reads is one or a number a channel, as XLA turns them
        last."""
        whole = [x for x in n.all_input_nodes if x in self.tensors and self._val(x).numel() == self._val(n).numel()]
        parts = [x for x in n.all_input_nodes if x in self.tensors and x not in whole and self._val(x).numel() != 1]
        numbers = [x for x in n.args if isinstance(x, (int, float)) and n.target is not aten.pow.Tensor_Scalar]
        if whole and all(x in self.images for x in whole) and all(
                [d + len(shape) - self._val(x).dim() for d in self._dims(x)] == [1] for x in parts):
            size = [*self.images[whole[0]].shape]
            repeated = [self._op(self.rules.BROADCAST, size, n, [x], dims=(1,)) for x in parts]
            reads = [*(self.images[x] for x in whole), *repeated, *(self._repeated(n, x, size) for x in numbers)]
            return self._made_as_image(n, self._op(self.rules.SAME, size, n, reads))
        reads = [self._widened(n, x) if x in whole else self._broadcast(n, x, shape)
                 for x in n.all_input_nodes if x in {*whole, *parts}]
        reads += [self._repeated(n, x, size) for x in numbers if len(size) > 1]
        shapes = {self._told(x).shape for x in reads}
        if len(shapes) > 1:
            reads = [self._whole(x, size, n) for x in reads]
        steps = long_division.count(n) if n.target is long_division.LONG_DIVISION else LONG_DIVISION if (
            n.target in DIVISIONS and self._val(n).dtype is torch.int64) else (1, 0)
        self._made(n, self._op(self.rules.SAME, *(shapes if len(shapes) == 1 else [size]), n, reads,
                               part="window" if str(n.target) in ROWS else "",
                               selects=n.target is aten.where.self, steps=steps))

    def _tell_convolution(self, n, size):
        """A convolution, whose kernel makes its image with the channels over the lanes and reads its input so, in strips
        where XLA folds it (_in_strips); one computed on images has them there."""
        if FOLDED in n.meta:
            return self._tell_strips(n, size)
        channels, x = self._val(n).shape[1], n.args[0]
        dims = self._dims(x)
        reads = [x] if x in self.tensors and x not in self.images and 1 in dims and len(dims) > 1 else []
        rows = math.prod(size) // channels
        self._made_as_image(n, self._folded(n, rows, channels, reads) if _is_folded(n) else self._op(
            self.rules.CONVOLUTION, [rows, channels], n, reads, dims=tuple(dims.index(1) for _ in reads)))

    def _tell_strips(self, n, size):
        """A convolution over strips, which reads and makes a place of each strip in a lane's rows, the channels over the
        lanes, and its weight with the channels so."""
        x, weight = n.args[:2]
        read = self._val(x).shape
        reads = [self._op(self.rules.TRANSPOSE, [read[d] for d in (2, 0, 1)], n, [x], dims=(2, 0, 1)), weight]
        made = self._op(self.rules.CONVOLUTION, [size[d] for d in (2, 0, 1)], n, reads, dims=(2, 0))
        self._made(n, self._op(self.rules.TRANSPOSE, size, n, [made], dims=(1, 2, 0)))

    def _tell_strips_of_images(self, n, size):
        """A convolution over the strips of images, of each joined with the next one's first columns, as XLA has it: it
        reads and makes its tensors with the channels over the lanes and the strips in a lane's rows."""
        (strips, edge, weight), same = n.args[:3], self.rules.SAME
        whole = [*self._val(strips).shape]
        joined, axis = strips, sum(k != 1 for k in whole[:-1])
        if edge is not None:
            size_of = lambda *shape: [k for k in shape if k != 1]
            reach = self._val(edge).shape[-1]
            padded = self._op(same, size_of(*whole[:-1], reach), n, [
                self._whole(edge, size_of(*self._val(edge).shape), n)], part="pad")
            whole[-1] += reach
            joined = self._op(same, size_of(*whole), n, [strips, padded], part="concatenate", axis=axis)
        channels, rows, images, count, columns = whole
        read = [channels, rows, images * count, columns]
        if images != 1:
            joined = self._op(self.rules.RESHAPE, [k for k in read if k != 1], n, [joined])

        def layout(shape, order):
            kept = [d for d, k in enumerate(shape) if k != 1]
            return tuple(kept.index(d) for d in order if d in kept)

        self._made(n, self._op(self.rules.CONVOLUTION, size, n, [joined, weight], layouts=(
            layout(self._val(n).shape, (3, 1, 2, 0)), layout(read, (0, 2, 3, 1)),
            layout(self._val(weight).shape, (1, 0, 3, 2)))))

    def _in_strips(self, n, x):
        """What folded convolution `n` reads of `x` and the dimension of its channels: padded to whole strips, cut into
        them, and a place of each strip in a lane's rows, the channels last; of one place, or one channel, as it is."""
        dims = self._dims(x)
        size, at = [self._val(x).shape[d] for d in dims], dims.index(1)
        places = -(-size[-1] // STRIPS)
        if 1 in (places, size[at]):
            return x, at
        padded = self._op(self.rules.SAME, [*size[:-1], STRIPS * places], n, [x], part="pad")
        cut = [*size[:-1], STRIPS, places]
        order = [*(d for d in range(len(dims) - 1) if d != at), len(dims), len(dims) - 1, at]
        return self._op(self.rules.TRANSPOSE, [cut[d] for d in order], n, [
            self._op(self.rules.RESHAPE, cut, n, [padded])], dims=tuple(order)), len(dims)

    def _folded(self, n, rows, channels, reads):
        """The image of `rows` by `channels` of a convolution XLA folds: a place of each strip in a lane's rows, the
        channels over the lanes, and the strips joined again by a reshape, through which that layout does not go, but
        of one place, or one channel, by none."""
        width = self._val(n).shape[-1]
        places, lines = -(-width // STRIPS), [rows // width] * (rows != width)
        at, whole = len(lines), [*lines, STRIPS * places, channels]
        strips = [self._in_strips(n, x) for x in reads]
        reads, over = [x for x, _ in strips], tuple(d for _, d in strips)
        if 1 in (places, channels):
            image = self._op(self.rules.CONVOLUTION, whole, n, reads, dims=over)
        else:
            image = self._op(self.rules.CONVOLUTION, [*lines, places, STRIPS, channels], n, reads, dims=over)
            image = self._op(self.rules.TRANSPOSE, [*lines, STRIPS, places, channels], n, [image],
                             dims=(*range(at), at + 1, at, at + 2))
            image = self._op(self.rules.RESHAPE, whole, n, [image])
        if STRIPS * places != width:
            image = self._op(self.rules.SAME, [*lines, width, channels], n, [image], part="slice")
        return self._whole(image, [rows, channels], n)

    def _made_as_image(self, n, image):
        """`n` is `image`, cut into the node's dimensions and turned to their order for what is not computed on
        images."""
        dims, val = self._dims(n), self._val(n)
        order = sorted(range(len(dims)), key=lambda d: dims[d] == 1)
        cut = self._op(self.rules.RESHAPE, [val.shape[dims[d]] for d in order], n, [image])
        turn = self._op(self.rules.TRANSPOSE, [val.shape[d] for d in dims], n, [cut], dims=tuple(
            order.index(d) for d in range(len(dims))))
        self._made(n, turn)
        self.images[n] = image

    def image_layout(self, n):
        """The layout of `n` computed on images: the channels over the lanes."""
        dims = self._dims(n)
        return sorted(range(len(dims)), key=lambda d: (dims[d] != 1, -d))

    def copied(self, reads, layouts):
        """Of the {(op, operand): layout asked} `reads` those a copy is made for, where `layouts` has the operands': one
        for other tiles alone is made where tile_readers has it."""
        out = {}
        for (op, i), layout in reads.items():
            apart = op.args[i] in layouts and self.tiled_apart(op.args[i], layout, layouts[op.args[i]])
            if apart is False:
                out[op, i] = layout
            elif apart:
                out.update({(x, j): layout if x is op else layouts[x.args[j]] for x, j in self.tile_readers(op, i)
                            if x is op or (x, j) not in reads and x.args[j] in layouts})
        return out

    def tiled_apart(self, read, asked, made):
        """Whether `read`, laid out as `made`, differs from `asked` in its tiles alone: both order its
        dimensions longer than one alike, but a unit one is the rows or lanes of one's; None where they are the same. A
        vector, which XLA reshapes, is the same."""
        orders = {tuple(d for d in layout if read.shape[d] != 1) for layout in (asked, made)}
        if len(orders) > 1:
            return False
        val = torch.empty(read.shape, dtype=torch.int16 if read.bits == 16 else torch.int32, device="meta")
        places = [fusion_order.placed(val, [(read.shape[d], d, 1) for d in reversed(layout)], units=True)[0]
                  for layout in (asked, made)]
        return None if places[0] == places[1] or len(*orders) < 2 else True

    def tile_readers(self, op, i):
        """The (op, operand) that read in other tiles what `op` does as its operand `i`: XLA's reshapes and transposes
        keep the tiles of what they read, and it fuses the copy into what computes on several. The last of them that
        reads a node stands for an op that reads none."""
        if op.kind == self.rules.SAME and not op.part and len(op.args) > 1:
            return []
        if op.kind in (self.rules.RESHAPE, self.rules.TRANSPOSE):
            return list(dict.fromkeys(
                found if found in self.places else (op, i) for user in dict.fromkeys(op.users)
                for j, x in enumerate(user.args) if x is op for found in self.tile_readers(user, j)))
        return [(op, i)]

    def unturned(self, n, layout):
        """(what node `n`, a permute or a view of one, permutes; `layout` of `n` as one of that): XLA copies a tensor
        before it transposes it. `n` itself where it is no such."""
        x, op, found = n, self.tensors[n][0], (n, layout)
        while x not in self.images and x.target in {*VIEWS, *ORDERS}:
            turns, x = x.target in ORDERS, x.args[0]
            if x not in self.tensors:
                if turns:
                    break
                continue
            made = self.tensors[x][0]
            if made is not op:
                if op.kind != self.rules.TRANSPOSE or op.args[0] is not made:
                    break
                op, layout = made, tuple(op.dims[d] for d in layout)
            if turns:
                found = x, layout
        return found

    def slices_first(self, reads):
        """The slices of `reads` that XLA takes before the copy (tpu-copy-normalizer): the one that reads it, or those
        that together take less room in its layout than what is copied, which is no result of a sort; none of a tensor
        that is copied whole for another reader."""
        def room(op, layout):
            val = torch.empty(op.shape, dtype=dtypes[op], device="meta")
            return fusion_order.placed(val, [(op.shape[d], d, 1) for d in reversed(layout)])[1]

        parts, dtypes, copied = {}, {}, set()
        for (op, i), layout in reads.items():
            if op.part != "slice":
                copied.add((op.args[i], layout))
            n, read = self.places.get((op, i), (None, None))
            if op.part != "slice" or len(op.args) > 1 or n not in self.tensors or self.tensors[n][0] is not op:
                continue
            if read.target is not operator.getitem or read.args[0].target in SPLITS:
                parts.setdefault((op.args[0], layout), []).append(op)
                dtypes[op] = dtypes[op.args[0]] = self._val(n).dtype
        return {op for (whole, layout), ops in parts.items() for op in ops if (whole, layout) not in copied and (
                    len(ops) == 1 or sum(room(part, layout) for part in ops) < room(whole, layout))}

    def turned(self, n, layout):
        """(the permute that alone reads node `n`, `layout` of `n` as one of that), so that parts of one tensor are made
        in one order; `n` itself where there is no such."""
        user = next(iter(n.users)) if len(n.users) == 1 else None
        op = self.tensors[user][0] if user in self.tensors and user.target in ORDERS else None
        if op is None or op.kind != self.rules.TRANSPOSE or op.args[0] is not self.tensors[n][0]:
            return n, layout
        return user, tuple(op.dims.index(d) for d in layout)

    def units(self, user, read):
        """The unit dimensions of `read` in the tensor `user` has of it, which XLA copies for itself: a part, a repeated
        tensor, a reshape or what a dot reads, permuted or not, is of one without any, and so are a reduction's result
        and the strips a convolution is folded to."""
        reader = user
        while reader.target in ORDERS and len(reader.users) == 1:
            reader = next(iter(reader.users))
        made = read.args[0] if _rounds_a_sum(read) else read
        if reader.target in {*DOT_OPERANDS, torch.ops.torchsim.strips_conv2d.default} or _has_tag(
                made, torch.Tag.reduction) or user.meta.get("npu_convolution"):
            return 0
        op = self.tensors[user][0] if user in self.tensors else None
        moves = self.rules.BROADCAST, self.rules.DOT, self.rules.RESHAPE
        if op is not None and (op.part == "slice" or op.kind in moves):
            return 0
        seen, whole = ([*self._val(x).shape] for x in (next(
            (x for x in user.all_input_nodes if read in _views(x)), read), read))
        return seen.count(1) if [n for n in seen if n != 1] == [n for n in whole if n != 1] else 0

    def readers(self, n):
        """What reads image `n` turned."""
        return [user for user in n.users if user not in self.images and not self._sums_image(user)]

    def _sums_image(self, n):
        """Whether `n` sums each channel of an image."""
        return n.target is aten.sum.dim_IntList and n.args[0] in self.images and self._dims(n) == [1]

    def _tell_view(self, n, source, size):
        """A view of all of `source`: the same op where its dimensions are. One only viewed on is told there."""
        if n.target in VIEWS and all(user.target in VIEWS for user in n.users):
            return
        while source not in self.tensors:
            source = source.args[0]
        op = self.tensors[source][0]
        if [k for k in op.shape if k != 1] == size:
            return self._made_as_image(n, self.images[source]) if source in self.images else self._made(n, op)
        while op.kind == self.rules.RESHAPE and (op, 0) in self.places and self.places[op, 0][1] in _views(source):
            source = self.places[op, 0][1]
            op = self.tensors[source][0]
        if [k for k in op.shape if k != 1] == size:
            return self._made(n, op)
        self._made(n, self._op(self.rules.RESHAPE, size, n, [source]))

    def _tell_order(self, n, source, size):
        kept = self._dims(source)
        order = [kept.index(d) for d in _dims_ordered(n) if d in kept]
        op = self.tensors[source][0]
        if order != sorted(order):
            op = self._op(self.rules.TRANSPOSE, size, n, [source], dims=tuple(order))
        self._made(n, op)

    def _tell_sum(self, n, source, size):
        """A reduction; a mean is a sum times a number to XLA, which charges a layout for each op that has it. XLA sums
        bf16 in fp32, between two converts."""
        rank, kept = self._val(source).dim(), self._dims(source)
        summed = {d % rank for d in (n.args[1] or range(rank))}
        if self._sums_image(n):
            return self._made(n, self._op(self.rules.REDUCE, size, n, [self.images[source]], dims=(0,)))
        dims = tuple(at for at, d in enumerate(kept) if d in summed)
        if not dims and n.target is aten.sum.dim_IntList:
            return self._made(n, self.tensors[source][0])
        widens = n.target in (aten.sum.dim_IntList, aten.mean.dim) and self._val(n).dtype.is_floating_point and (
            self._val(n).dtype.itemsize < 4)
        read = source
        if widens:
            read = self._op(self.rules.SAME, [self._val(source).shape[d] for d in kept], n, [source])
            read.bits = 32
        op = made = self._op(self.rules.REDUCE, size, n, [read], dims=dims)
        if widens:
            op.bits = 32
            op = self._op(self.rules.SAME, size, n, [op])
            self.sums[op] = n, made
        if n.target is aten.mean.dim:
            count = self._val(source).numel() // max(self._val(n).numel(), 1)
            op = self._op(self.rules.SAME, size, n, [op, *([self._repeated(n, 1 / count, size)] if len(size) > 1 else [])])
            self.sums[op] = n, made
        self._made(n, op)

    def _repeated(self, n, number, size):
        """The one op that repeats `number` to `size` for all that compute with it, as XLA has, first for `n`."""
        key = number, self._val(n).dtype, tuple(size)
        if key not in self.numbers:
            self.numbers[key] = self._op(self.rules.BROADCAST, size, n)
        return self.numbers[key]

    def _widened(self, n, x):
        """What elementwise op `n` reads of tensor `x`: one of fewer bits than another it reads through the one convert
        XLA makes of it for all such, where torch has none."""
        size = max((self._val(y).dtype.itemsize for y in n.all_input_nodes
                    if self._val(y).dim() and self._val(y).is_floating_point()), default=0)
        if not self._val(x).is_floating_point() or self._val(x).dtype.itemsize >= size:
            return x
        key = self._told(x), size
        if key not in self.numbers:
            self.numbers[key] = self._op(self.rules.SAME, self._told(x).shape, n, [x])
            self.numbers[key].bits = 8 * key[1]
        else:
            self.sharers.setdefault(self.numbers[key], []).append((n, x))
        return self.numbers[key]

    def _broadcast(self, n, source, shape):
        """The one op that repeats `source` to `shape` for all that read it so, as XLA has, here in node `n`."""
        val, size = self._val(source), [d for d, k in enumerate(shape) if k != 1]
        dims = tuple(size.index(d + len(shape) - val.dim()) for d in self._dims(source))
        size = tuple(shape[d] for d in size)
        key = self._told(source), self._val(n).dtype, size, dims
        if key not in self.numbers:
            self.numbers[key] = self._op(self.rules.BROADCAST, size, n, [source], dims=dims)
        else:
            self.sharers.setdefault(self.numbers[key], []).append((n, source))
        return self.numbers[key]

    def _tell_part(self, n, source, is_one):
        """A part of `source` along a dimension, taken away where the part `is_one` place of it. A part that only a part
        of it reads is one with that, as XLA's simplifier makes them."""
        whole, sizes = self._val(source).shape, iter(self._val(n).shape)
        args = n.args[0].args if n.args[0] in self.lists else n.args
        one = (args[1] if len(args) > 1 else 0) % len(whole) if is_one else None
        first, source, part, own = self.cuts.pop(source, (n, source, list(whole), list(range(len(whole)))))
        for at, d in enumerate(own):
            part[d] = 1 if at == one else next(sizes)
        if self._is_cut_again(n):
            self.cuts[n] = first, source, part, [d for at, d in enumerate(own) if at != one]
            return
        source, part = self._part_of_viewed(source, part)
        kept, whole = self._dims(source), self._val(source).shape
        size, cut = (self._with_units(source, [sizes[d] for d in kept]) for sizes in (whole, part))
        op, size = self._op(self.rules.SAME, cut, n, [self._whole(source, size, n)], part="slice"), [
            size for size in self._val(n).shape if size != 1]
        self._made(n, op if [size for size in op.shape if size != 1] == size else self._op(
            self.rules.RESHAPE, size, n, [op]))
        self.first[n] = first

    @staticmethod
    def _is_cut_again(n):
        """Whether `n` is a part that only a part of it reads."""
        return _is_part(n) and len(n.users) == 1 and next(iter(n.users)).target in (aten.slice.Tensor, aten.select.int)

    def _part_of_viewed(self, source, part):
        """(the tensor `source` is a view of, the sizes of the part of that) where the `part` of `source` is one place
        of what a dimension is cut by: TorchTPU takes each view from the tensor viewed. Else both as they are."""
        whole, viewed = self._val(source).shape, _whole(source)
        cut = [d for d, size in enumerate(part) if size != whole[d]]
        if viewed not in self.tensors or viewed in self.images or len(cut) != 1 or part[cut[0]] != 1 or [
                *self._told(viewed).shape] != [size for size in self._val(viewed).shape if size != 1]:
            return source, part
        sizes, inner = [*self._val(viewed).shape], math.prod(whole[cut[0] + 1:])
        for d, size in enumerate(sizes):
            after = math.prod(sizes[d + 1:])
            if size * after == whole[cut[0]] * inner and inner % after == 0 and inner > after:
                return viewed, [*sizes[:d], inner // after, *sizes[d + 1:]]
        return source, part

    def _tell_join(self, n):
        """A concatenation. One that reductions alone read keeps its unit dimensions, so that no reshape is between it
        and its parts, and a concatenation among these is one of its own, which XLA makes with the padding of both."""
        is_reduced = bool(n.users) and all(_has_tag(user, torch.Tag.reduction) for user in n.users)
        self._made(n, self._join(n, is_reduced))

    def _join(self, n, is_reduced):
        shape = self._val(n).shape
        axis, kept, reads = (n.args[1] if len(n.args) > 1 else 0) % len(shape), self._dims(n), []
        for x in n.args[0]:
            size = [self._val(x).shape[d] for d in kept]
            if is_reduced and x.target is aten.cat.default and self._dims(x) == kept:
                reads.append(self._join(x, True))
            elif 1 in size and not (is_reduced and self._told(x).shape == tuple(size)):
                reads.append(self._op(self.rules.RESHAPE, size, n, [x]))
            else:
                reads.append(self._whole(x, size, n))
        return self._op(self.rules.SAME, [shape[d] for d in kept], n, reads, part="concatenate",
                        axis=kept.index(axis) if axis in kept else -1)

    def _scatter(self, n, size):
        """The op of scatter `n` along one dimension of several, which XLA lays out, and what it writes, with that the
        major one, be it a single row. The operand its lowering copies so (_put_in_rows). None for another."""
        indexed = [d for d, index in enumerate(n.args[1]) if index is not None]
        kept, written = self._dims(n), n.args[2]
        if len(indexed) != 1 or indexed[0] not in kept or len(size) < 2 or (
                self._val(written).dim() != self._val(n).dim() or self._dims(written) not in (
                    kept, [d for d in kept if d != indexed[0]])):
            return None
        part = [self._val(written).shape[d] for d in kept]
        if self._val(n.args[1][indexed[0]]).numel() == 1 and len(size) > 2:
            self.choices[n] = self._choice(n, written, [k for k in part if k != 1])
        row = self._whole(self.choices.get(n, written), part, n)
        op = self._op(self.rules.CALL, size, n, [row], dims=(kept.index(indexed[0]),), part="scatter")
        if n not in self.choices:
            self.places[op, 0] = n, written
        return op

    def _choice(self, n, written, size):
        """The op that chooses between `written`, the row index_put `n` writes, and what is there, by one tensor that
        says for all that write a row at that index whether it is inside."""
        at = tuple(n.args[1]), tuple(size)
        if at not in self.checks:
            self.checks[at] = self._op(self.rules.SOURCE, size, n)
        there, row = self._op(self.rules.SOURCE, size, n), self._told(written)
        while row.kind == self.rules.RESHAPE and [k for k in row.args[0].shape if k != 1] == size:
            row = row.args[0]
        op = self._op(self.rules.SAME, size, n, [self._whole(row, size, n), there, self.checks[at]])
        self.places[op, 0] = n, written
        return op

    def _gather(self, n, size):
        """The op of `n`, rows taken along one dimension of several by a vector of places, which XLA lays out as a
        scatter: what it reads and makes with that the major dimension. None for another."""
        indexed, source = [d for d, index in enumerate(n.args[1]) if index is not None], n.args[0]
        kept = self._dims(n)
        if len(indexed) != 1 or self._val(n.args[1][indexed[0]]).dim() != 1 or len(size) < 2 or (
                indexed[0] not in kept or self._dims(source) != kept):
            return None
        return self._op(self.rules.CALL, size, n, [source], dims=(kept.index(indexed[0]),))

    def _update(self, n, size):
        """The op of `n`, a tensor with a part of it written anew: that of a slice, with one layout for the three."""
        part, kept = list(self._val(n.args[1]).shape), self._dims(n)
        if n.target is aten.select_scatter.default:
            part.insert(n.args[2] % self._val(n).dim(), 1)
        size, part = (self._with_units(n.args[0], sizes) for sizes in (size, [part[d] for d in kept]))
        return self._op(self.rules.SAME, size, n, [self._whole(n.args[0], size, n), self._whole(n.args[1], part, n)],
                        part="slice")

    def _dot(self, n):
        """(op, its dimensions) of dot `n`: with its rows and columns cut where all that reads them does so, which XLA
        has its left and its right operand do, and reading the weight of a linear layer with cut rows as that lies; its
        sums fp32 where a bias is added to them. None for one with no rows or columns."""
        *_, left, right = (n.args[at] for at in DOT_OPERANDS[n.target])
        a, b = self._val(left).shape, self._val(right).shape
        batch, rows = ([size for size in sizes if size != 1] for sizes in (b[:-2], a[len(b) - 2:-1]))
        if 1 in (a[-1], b[-1]) or not rows:
            return None
        over, cut = self.cut(n) or ([a[-2]], [b[-1]])
        a, b = [*batch, *rows, a[-1]], [*batch, *b[-2:]]
        reads, summed = [left, right], len(batch)
        if len(over) > 1:
            a = [*over, a[-1]]
            reads[0] = self._op(self.rules.RESHAPE, a, n, [left])
            if len(cut) == 1 and right.target in ORDERS and len(b) == self._val(right).dim() == 2 and _turns(right):
                b, summed, reads[1] = b[::-1], 1, right.args[0]
        if len(cut) > 1:
            b = [*b[:-1], *cut]
            reads[1] = self._op(self.rules.RESHAPE, b, n, [right])
        dot = self.rules.dot_dimensions(a, b, (len(a) - 1,), (summed,), len(batch),
                                        compiler_bridge.target().vector_lanes)
        op = self._op(self.rules.DOT, [*a[:-1], *cut], n, reads, dot=dot)
        if n.target in (aten.addmm.default, aten.baddbmm.default):
            op.bits = 32
            op = self._op(self.rules.SAME, op.shape, n, [op])
        d = self._val(n).dim() - 1
        outer = [(size, at, 1) for at, size in enumerate(self._val(n).shape[:-2]) if size != 1]
        return op, outer + [(size, at, math.prod(sizes[k + 1:])) for at, sizes in ((d - 1, over), (d, cut))
                            for k, size in enumerate(sizes) if size != 1]

    @staticmethod
    def _is_viewed(n):
        """Whether `n` is a view, or permuted, cut or computed element by element from such alone: XLA moves the reshape
        of a dot's result into the dot only where one of an operand moves too."""
        if n.target in VIEWS:
            return _Told._val(n).shape != _Told._val(n.args[0]).shape or _Told._is_viewed(n.args[0])
        if n.target in {*ORDERS, *KEPT, aten.slice.Tensor}:
            return _Told._is_viewed(n.args[0])
        reads = [x for x in n.all_input_nodes if _Told._val(x).numel() == _Told._val(n).numel()]
        return _is_elementwise(n) and bool(reads) and all(map(_Told._is_viewed, reads))

    @staticmethod
    def cut(n):
        """What the one reshape that reads all of dot `n`, a matrix with no bias, cuts its rows and its columns into, or
        None; TorchTPU has one a form it is read in (_forms), and XLA has a dot do none of several."""
        operands = [n.args[at] for at in DOT_OPERANDS[n.target]]
        if len(n.args) > 2 or not any(map(_Told._is_viewed, operands)):
            return None
        rows, columns = _Told._val(n).shape[-2:]
        whole, views, cuts, forms = [_Told._val(n).shape[d] for d in _Told._dims(n)], [n], set(), set()
        for view in views:
            size = tuple(_Told._val(view).shape[d] for d in _Told._dims(view))
            if size != tuple(whole):
                cuts.add(size)
                forms |= _Told._forms(view, range(len(size)))
            elif all(user.target in VIEWS for user in view.users):
                views += view.users
            else:
                return None
        size = next(iter(cuts), ())
        at = next((k for k in range(1, len(size)) if math.prod(size[:k]) == rows), None)
        is_cut = len(cuts) == 1 and len(forms) < 2 and at and math.prod(size[at:]) == columns
        return ([*size[:at]], [*size[at:]]) if is_cut else None

    @staticmethod
    def _forms(n, order):
        """The forms view `n` is read in: in parts of its elements or, of those too, of every so many, which TorchTPU
        cuts it by, as the pairs of a rotary embedding, also of what is computed from it alone, which XLA moves the cut
        before; or whole with its dimensions in an `order`."""
        forms = set()
        for user in n.users:
            if user.target in (aten.slice.Tensor, aten.select.int, *SPLITS, aten.unbind.int):
                forms.add(("parts", user.args[4] if user.target is aten.slice.Tensor and len(user.args) > 4 else 1))
                for part in user.users if user.target in (*SPLITS, aten.unbind.int) else (user,):
                    forms |= {form for form in _Told._forms(part, order) if form[0] == "parts" and form[1] != 1}
            elif user.target is aten.permute.default:
                kept = _Told._dims(n)
                forms |= _Told._forms(user, [order[kept.index(d % len(user.args[1]))] for d in user.args[1] if d % len(
                    user.args[1]) in kept])
            else:
                computed = [x for x in user.all_input_nodes if _Told._val(x).numel() == _Told._val(n).numel()]
                read = _Told._forms(user, order) if _is_elementwise(user) and computed == [n] else set()
                forms |= read if any(form[0] == "parts" and form[1] != 1 for form in read) else {tuple(order)}
        return forms
