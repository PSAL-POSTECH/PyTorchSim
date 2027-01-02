"""The post-grad pass compute_dot_operands: an elementwise op a dot reads is computed in the dot's own kernel, once in
each dot that reads it, as XLA duplicates a producer into its consumers, under torch's invoke_quant, which Inductor
puts in the template that reads it. So is a concatenation of up to four computed for the dot alone, of parts in memory.
An op several read behind a dot is a buffer, for that dot's kernel to write, unless all of it goes to one more dot,
which then computes it and the bias and rounding of an addmm before it; and so are a product of two dots and the factor
computed for it where XLA has them in the kernel of one of the two (_taken_by_a_dot). A part of a tensor is one for a
reader that does not compute on it element by element (_own_parts, _parts_before_turns), and a repeat one for a join.
An fp32 result all of whose readers round it is made in bf16 where it is computed (_round_results)."""

import functools
import itertools
import math
import operator
from collections import Counter

import torch
from torch import fx
from torch._dynamo.utils import counters
from torch._higher_order_ops import InvokeQuant, invoke_quant
from torch._inductor.fx_passes.fusion_regions import is_view_node
from torch._inductor.fx_utils import get_fake
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils import _pytree as pytree

from pytorchsim import config
from pytorchsim.frontend.decomposition import matmul, softmax  # noqa: F401
from pytorchsim.frontend.inductor.matmul_fusion import takes_product

aten = torch.ops.aten

DOT_OPERANDS = {aten.mm.default: (0, 1), aten.mm.dtype: (0, 1), aten.bmm.default: (0, 1), aten.bmm.dtype: (0, 1),
                aten.addmm.default: (1, 2), aten.baddbmm.default: (1, 2),
                torch.ops.torchsim.rows_mm.default: (0, 1), torch.ops.torchsim.pick_mm.default: (0,)}
WIDE_SUMS = {aten.mm.default: aten.mm.dtype, aten.bmm.default: aten.bmm.dtype}
CONVERT, ROW_MAX = torch.ops.prims.convert_element_type.default, softmax.ROW_MAX
MATMULS = {aten.mm.default, aten.addmm.default}
COUNTED = {aten.silu.default: ("sigmoid", "mul"), aten.sigmoid.default: ("sigmoid",), aten.mul.Tensor: ("mul",),
           aten.add.Tensor: ("add",), aten.sub.Tensor: ("sub",), aten.div.Tensor: ("truediv",)}
CLAMPS = {CONVERT, aten.clamp.default, aten.clamp_min.default, aten.clamp_max.default}
PARTS = {aten.slice.Tensor, aten.select.int}
PUTS = {aten.index_put.default, aten._unsafe_index_put.default}
LISTS = {aten.split.Tensor, aten.split_with_sizes.default, aten.unbind.int}
RESHAPES = {aten.view.default, aten._unsafe_view.default, aten.reshape.default}
WRITES = {aten.copy.default, aten.select_scatter.default, aten.slice_scatter.default, aten.cat.default,
          aten.constant_pad_nd.default}
MOVES = {aten.clone.default, torch.ops.torchsim.made_once.default, *WRITES}
OWN = ("inductor_realize_to_strides", "npu_own_kernel", "npu_read_from_memory")
READ_AS_PARTS = {*DOT_OPERANDS, *PARTS, *LISTS, aten.convolution.default, aten._convolution.default}


def _post_order(graph):
    """The nodes of `graph` in the order XLA numbers a graph in: from the output, each behind what it reads."""
    seen, order, left = set(), [], [(graph.output_node(), False)]
    while left:
        n, is_done = left.pop()
        if is_done:
            order.append(n)
        elif n not in seen:
            seen.add(n)
            left += [(n, True), *((x, False) for x in reversed(n.all_input_nodes))]
    return order


def compute_dot_operands(graph):
    """Give each npu dot its own copy of the elementwise ops _stays_out leaves to it; those that stay out and are read
    by a copy become buffers, and those that follow a dot. XLA fuses the graph first and its dots after: a dot
    reads in memory what that leaves there (fusion_order). How many operands were copied and parts made."""
    from pytorchsim.frontend.inductor import fusion_order

    for i, n in enumerate(_post_order(graph)):
        n.meta["npu_place"] = i
    parts = _return_once(graph) + _own_parts(graph) + _own_joined(graph) + _parts_before_turns(graph) + _own_vectors(graph)
    taken = _dots_that_take_a_product(graph)
    for product in [n for n in graph.nodes if n not in taken]:
        _leave_as_summed(graph, product)
    stays, again = fusion_order.stays(graph)
    for n, stay in stays.items():
        n.meta["npu_stays"] = stay
    for n, readers in again.items():
        if n.target is not aten.clone.default and not n.meta.get("npu_read_from_memory") and not _is_of_a_reduction(n):
            n.meta["npu_goes_into"] = readers
    order, stays_out = {n: i for i, n in enumerate(graph.nodes)}, functools.cache(_stays_out)
    operands, behind = [], set()
    for n in graph.nodes:
        if n.target in DOT_OPERANDS or not behind.isdisjoint(n.all_input_nodes):
            behind.add(n)
        if n in behind and _is_elementwise(n) and get_fake(n, None).is_npu and stays_out(n, stays_out) and (
                _follows_a_dot(n, stays_out)):
            n.meta["inductor_realize_to_strides"] = True
    for dot in graph.nodes:
        if dot.target not in DOT_OPERANDS or not get_fake(dot, None).is_npu:
            continue
        for at in DOT_OPERANDS[dot.target]:
            made = _source(dot.args[at])
            if _is_elementwise(made) and not _is_reordered(dot.args[at]) and not stays_out(made, stays_out):
                if at == DOT_OPERANDS[dot.target][0] and (factor := _taken_by_a_dot(made, stays_out)):
                    factor.meta["inductor_realize_to_strides"] = True
                    continue
                ops = _computed_with(made, stays_out)
                if not _collapses(dot, at, ops) or _takes_broadcast(dot, at, ops):
                    operands.append((dot, at, made, sorted(ops, key=order.get)))
                    continue
                for end in filter(None, [made, *(_before_collapse(op, ops) for op in ops)]):
                    end.meta.update(inductor_realize_to_strides=True, npu_own_kernel=True)
    operands = _round_results(graph, operands)
    for dot, at, made, ops in operands:
        _copy_operand(graph, dot, at, made, ops)
    counters["inductor"]["npu_dot_operands"] += len(operands)
    return len(operands) + parts


def _round_results(graph, operands):
    """Have the kernel that makes an fp32 tensor write it in bf16 where all that reads it rounds it, as XLA does once it
    has fused (bfloat16-propagation), and its dots read bf16 on both sides. `operands`, those computed in their dots,
    with the roundings of these; what stays fp32 on both sides the compiler rounds."""
    rounds, small, operands = {}, {}, {(dot, at): (made, ops) for dot, at, made, ops in operands}
    for n in reversed(graph.nodes):
        rounds[n] = _is_fp32(n) and all(_is_rounded_by(user, rounds) for user in n.users)

    def convert(x):
        with graph.inserting_after(x):
            n = graph.call_function(CONVERT, (x, torch.bfloat16))
        n.meta.update({key: value for key, value in x.meta.items() if key not in OWN})
        n.meta["val"] = x.meta["val"].to(torch.bfloat16)
        return n

    def rounded(n):
        """The bf16 tensor in memory in place of `n`, else None; so too that behind an fp32 copy, or a view of one."""
        if _is_widened(n) and not rounds[n]:
            if _is_elementwise(n.args[0]) or n.args[0].target is aten.clone.default:
                n.args[0].meta["inductor_realize_to_strides"] = True
            return n.args[0]
        if n not in small and (rounds[n] or is_view_node(n)):
            if n.target in MOVES or is_view_node(n):
                read = {x: rounded(x) for x in n.all_input_nodes}
                if is_view_node(n) and None in read.values():
                    return None
                read = {x: made or convert(x) for x, made in read.items()}
                with graph.inserting_after(n):
                    small[n] = graph.node_copy(n, read.__getitem__)
                val = n.target(*fx.map_arg(small[n].args, lambda x: x.meta["val"])) if is_view_node(n) else (
                    n.meta["val"].to(torch.bfloat16))
                small[n].meta["val"] = val
            elif n.target in DOT_OPERANDS or n.op == "call_function" and not n.all_input_nodes or (
                    _is_elementwise(n) or _has_tag(n, torch.Tag.reduction)):
                small[n] = n.args[0] if _is_widened(n) else convert(n)
                if _is_elementwise(small[n]):
                    small[n].meta.update({key: n.meta.pop(key) for key in OWN if key in n.meta})
        return small.get(n)

    for dot in list(graph.nodes):
        if dot.target not in WIDE_SUMS or not _is_fp32(dot):
            continue
        sides = [None if (dot, at) in operands else rounded(dot.args[at]) for at in (0, 1)]
        if not any(sides) and not any(_is_widened(operands[dot, at][0]) for at in (0, 1) if (dot, at) in operands):
            continue
        for at, side in enumerate(sides):
            if side is None:
                made, ops = operands.pop((dot, at), (dot.args[at], []))
                if _is_widened(made):
                    side, ops = made.args[0], [op for op in ops if op is not made]
                else:
                    side = convert(made)
                    ops = [*ops, side]
                if ops:
                    operands[dot, at] = side, ops
                views, n = [], dot.args[at]
                while n is not made:
                    views.append(n)
                    n = n.args[0]
                with graph.inserting_before(dot):
                    for view in reversed(views):
                        source, side = side, graph.node_copy(view, lambda x: side)
                        side.meta["val"] = view.target(source.meta["val"], *view.args[1:], **view.kwargs)
            dot.update_arg(at, side)
        if rounds[dot]:
            dot.meta["val"], small[dot] = dot.meta["val"].to(torch.bfloat16), dot
        else:
            dot.target, dot.args = WIDE_SUMS[dot.target], (*dot.args, torch.float32)
    for n in list(graph.nodes):
        if n in rounds and n.target is CONVERT and rounds[n.args[0]]:
            source = n.args[0]
            while source not in small and is_view_node(source):
                source = source.args[0]
            if (source in small or source.target in MOVES) and (made := rounded(n.args[0])):
                n.update_arg(0, made)
    counters["inductor"]["npu_rounded_results"] += len(small)
    return [(dot, at, made, ops) for (dot, at), (made, ops) in operands.items()]


def _is_rounded_by(user, rounds):
    """Whether `user` rounds an fp32 tensor it reads to bf16: a product, a conversion, and what moves its elements
    alone into a tensor that is rounded (`rounds`)."""
    if user.target in WIDE_SUMS:
        return True
    if user.target is CONVERT:
        return user.args[1] == torch.bfloat16
    return rounds[user] and (user.target in MOVES or is_view_node(user)) and user.target is not aten.view.dtype


def _is_fp32(n):
    val = n.meta.get("val")
    return isinstance(val, torch.Tensor) and val.is_npu and val.dtype == torch.float32


def _is_widened(n):
    """Whether `n` is a bf16 tensor converted to fp32."""
    return n.target is CONVERT and _is_fp32(n) and get_fake(n.args[0], None).dtype == torch.bfloat16


def _own_parts(graph):
    """Have a broadcast, a copy, a join, a call and the graph's result read a part of an npu tensor made_once: XLA fuses
    a slice into what computes on it element by element alone. What is in READ_AS_PARTS, a reduction, and a copy that is
    a kernel of its own already, but for the graph's result, read it where it lies; a slice of a view in other
    dimensions does not, as XLA merges no slices across its reshape. What computes on a part in other
    dimensions reads one made, as nothing is fused across XLA's reshape, but one of unit dimensions; on one turned, that
    for others. One read in another layout (assign_layouts) is made as it lies for all. How many."""
    made = {}
    for n in list(graph.nodes):
        views = [n] if _is_part(n) and not n.meta.get("npu_cut_in_pad") else []
        if views and _is_half_of_pairs(n):
            with graph.inserting_after(n):
                made[n] = graph.call_function(torch.ops.torchsim.made_once.default, (n,))
            made[n].meta.update(n.meta, val=n.meta["val"].clone(), npu_read_from_memory=True)
            n.replace_all_uses_with(made[n], lambda user: user is not made[n])
            continue
        for view in views:
            views += [user for user in view.users if _is_whole_view(user)]
        views.sort()
        for view in views:
            cuts = [u for u in view.users if u.target is aten.slice.Tensor and _sizes(view) != _sizes(n)]
            readers = [u for u in view.users if u in cuts or not (
                _is_whole_view(u) or u.target in READ_AS_PARTS or u.meta.get("npu_own_kernel") and not _is_result(u)
                or _has_tag(u, torch.Tag.reduction))]
            computes = [] if "inductor_realize_to_strides" in n.meta else [
                u for u in readers if _is_elementwise(u) and not u.meta.get("npu_own_kernel")
                and _is_as_large(view, u) and not _is_turned(view, u)]
            turned = sorted(_sizes(view)) == sorted(_sizes(n))
            if len(readers) == len(n.users) == 1 and readers[0].target is CONVERT and (
                    readers[0].meta["val"].dtype.itemsize > n.meta["val"].dtype.itemsize) and (
                    not turned or all(_is_whole_view(u) and sorted(_sizes(u)) != sorted(_sizes(n))
                                      for u in readers[0].users)):
                made[readers[0]] = _widen_before(graph, n, readers[0])
                continue
            if turned and len(computes) == len(readers) or _sizes(view) == _sizes(n):
                readers = [u for u in readers if u not in computes]
            for user in readers:
                part = n if len(_sizes(n)) == 1 or user in cuts or "npu_tiled" in user.meta or _is_turned(
                    view, user) and (_is_beside_computed(n) or not (
                        _is_in_rows_of(view, n) or _is_beside_viewed(n, view))) else next(
                    v for v in views if _sizes(v) == _sizes(view))
                if part not in made:
                    with graph.inserting_after(part):
                        made[part] = graph.call_function(torch.ops.torchsim.made_once.default, (part,))
                    made[part].meta.update(part.meta, val=part.meta["val"].clone())
                if view is not part and view not in made:
                    made[view] = _viewed_again(graph, n, view, part, made[part])
                user.replace_input_with(view, made[view])
    return len(made)


def _return_once(graph):
    """Have one op make what the graph returns several times, and copies of it be the later results: XLA keeps one of equal
    instructions, and gives each result a buffer of its own. Upstream's fx_graph_cse keeps the results apart, which may
    alias. How many became copies."""
    made, copied, end = {}, 0, graph.output_node()
    for n in [x for x in pytree.tree_leaves(end.args) if isinstance(x, fx.Node)]:
        if n.op != "call_function" or is_view_node(n) or not get_fake(n, None).is_npu or not get_fake(
                n, None).numel():
            continue
        first = made.setdefault((n.target, str(n.args), str(n.kwargs)), n)
        if first is n or not isinstance(n.target, torch._ops.OpOverload) or n.target._schema.is_mutable or _has_tag(
                n, torch.Tag.nondeterministic_seeded):
            continue
        with graph.inserting_before(end):
            copy = graph.call_function(aten.clone.default, (first,))
        copy.meta.update(n.meta, val=n.meta["val"].clone(), inductor_realize_to_strides=True, npu_own_kernel=True)
        n.replace_all_uses_with(copy, lambda user: user is end)
        n.replace_all_uses_with(first)
        graph.erase_node(n)
        copied += 1
    return copied


def _is_result(n):
    """Whether the graph's output alone reads `n`."""
    return bool(n.users) and all(user.op == "output" for user in n.users)


def _widen_before(graph, part, widens):
    """Have the reader of conversion `widens` of a view of `part` read a view of `part` converted and made_once: XLA
    moves a conversion to a wider dtype before the reshape of a part. The part made."""
    with graph.inserting_after(part):
        wide = graph.call_function(CONVERT, (part, widens.args[1]))
    wide.meta.update(part.meta, val=part.meta["val"].to(widens.args[1]))
    with graph.inserting_after(wide):
        made = graph.call_function(torch.ops.torchsim.made_once.default, (wide,))
    made.meta.update(part.meta, val=wide.meta["val"].clone(), npu_read_from_memory=True)
    with graph.inserting_before(widens):
        view = graph.call_function(aten.reshape.default, (made, [*widens.meta["val"].shape]))
    view.meta.update(widens.meta, val=made.meta["val"].reshape(widens.meta["val"].shape))
    widens.replace_all_uses_with(view)
    graph.erase_node(widens)
    return made


def _viewed_again(graph, n, view, part, made):
    """`made`, which has the elements of `part`, `n` itself or a view of it in the sizes of its view `view`, seen as
    `view`: through the views `n` is seen by, reshapes to the same dimensions left out, or reshaped."""
    chain = [(aten.reshape.default, ([*get_fake(view, None).shape],), {})]
    if part is n:
        chain, at = [], view
        while at is not n:
            chain, at = [(at.target, at.args[1:], at.kwargs), *chain], at.args[0]
    for target, args, kwargs in chain:
        val, before = target(made.meta["val"], *args, **kwargs), made.meta["val"]
        if (val.shape, val.stride()) != (before.shape, before.stride()):
            with graph.inserting_after(made):
                new = graph.call_function(target, (made, *args), kwargs)
            new.meta.update(view.meta, val=val)
            made = new
    return made


def _own_vectors(graph):
    """Have an op read made_once what elementwise ops compute in another of _line's forms: XLA takes one to another by a
    reduction or a reshape, and fuses neither with what is on both sides of it. An argument it reduces to a vector is
    written by a kernel of its own. How many were made."""
    line, made = functools.cache(_line), {}
    for n in graph.find_nodes(op="call_function", target=torch.ops.torchsim.made_once.default):
        argument = _source(n.args[0])
        if argument.op == "placeholder" and line(argument, line) == "tensor" and _sizes(argument) == _sizes(n):
            n.target, n.kwargs = aten.clone.default, {"memory_format": torch.contiguous_format}
            n.meta.update(inductor_realize_to_strides=True, npu_own_kernel=True)
            made[n] = n
    for n in list(graph.nodes):
        if n.target in PUTS:
            form, reads = "tensor", [n.args[2]]
        elif _is_elementwise(n) and get_fake(n, None).is_npu:
            form, reads = line(n, line), n.all_input_nodes
        else:
            continue
        for x in reads:
            value = _source(x)
            while value.target is CONVERT:
                value = _source(value.args[0])
            if not _is_elementwise(value) or _sizes(value) != _sizes(x) or (
                    line(value, line), form) not in (("row", "vector"), ("vector", "tensor")):
                continue
            if x not in made:
                with graph.inserting_after(x):
                    made[x] = graph.call_function(torch.ops.torchsim.made_once.default, (x,))
                _source(x).meta["npu_read_from_memory"] = True
                made[x].meta.update(x.meta, val=x.meta["val"].clone(), npu_read_from_memory=True)
            n.replace_input_with(x, made[x])
    return len(made) + _own_conversions(graph, line)


def _own_conversions(graph, line):
    """Give a vector's conversion that a broadcast reads a kernel of its own where others read the vector as it is: XLA
    makes the vector by a reduction, which takes in no reader, and fuses nothing into a broadcast. How many."""
    found = set()
    for n in graph.find_nodes(op="call_function", target=aten.expand.default):
        x = _source(n.args[0])
        if x.target is not CONVERT or line(x, line) != "tensor" or _sizes(x) == _sizes(n):
            continue
        value = _source(x.args[0])
        if _is_elementwise(value) and value.target is not CONVERT and get_fake(value, None).is_npu and any(
                user is not x for user in _uses(value)):
            value.meta.update(inductor_realize_to_strides=True, npu_read_from_memory=True)
            x.meta.update(inductor_realize_to_strides=True, npu_own_kernel=True)
            found.add(x)
    return len(found)


def _uses(n):
    """The nodes that read `n`, through the views of all of it."""
    return {y for user in n.users for y in (_uses(user) if _is_whole_view(user) else {user})}


def _line(n, line):
    """The form XLA gives `n` of one dimension that is no 1: a "vector", which a reduction or a dot of one row makes, an
    argument of one dimension is, and what computes on one and on no "tensor" stays; a "row", part of a vector; a
    "tensor" otherwise; None of more dimensions, a single element, or what computes on views of more dimensions alone:
    XLA's reshape has the form of what reads it."""
    n = _source(n)
    while n.target is torch.ops.torchsim.made_once.default:
        n = _source(n.args[0])
    val = n.meta.get("val")
    if not isinstance(val, torch.Tensor) or len(_sizes(n)) != 1:
        return None
    if n.op == "placeholder":
        return "vector" if val.dim() == 1 else "tensor"
    if _has_tag(n, torch.Tag.reduction) or n.target in MATMULS:
        return "vector"
    if n.target in PARTS or n.target is operator.getitem and n.args[0].target in LISTS:
        whole = line(n.args[0] if n.target in PARTS else n.args[0].args[0], line)
        return "row" if whole == "vector" else "tensor"
    forms = {line(x, line) for x in n.all_input_nodes if _is_elementwise(n) and len(_sizes(x)) == 1}
    if forms == {None}:
        return None
    forms -= {None}
    return "tensor" if not forms or "tensor" in forms else forms.pop() if len(forms) == 1 else "vector"


def _is_half_of_pairs(n):
    """Whether part `n` takes one element of each pair (FUS-53), a dimension of two that is not the major one where the
    pairs lie, and more than one op computes on it: XLA makes it apart."""
    half = n
    while half.target in PARTS:
        whole, dim = half.args[0], half.args[1]
        shape = get_fake(whole, None).shape
        if shape[dim] == 2:
            break
        half = whole
    else:
        return False
    slot = whole.meta.get("npu_slot") or [(size, d, 1) for d, size in enumerate(shape)]
    if next(d for size, d, _ in slot if size != 1) == dim % len(shape):
        return False
    ops, reads = set(), [n]
    for x in reads:
        for user in x.users:
            if _is_whole_view(user) or user.target is CONVERT:
                reads.append(user)
            elif not _is_elementwise(user):
                return False
            else:
                ops.add(user)
    return len(ops) > 1


def _is_turned(x, n):
    """Whether `n` is a copy assign_layouts made, of `x` in another layout or other tiles, which reads it in memory."""
    return n.target is aten.clone.default and "npu_slot" in n.meta and (
        "npu_tiled" in n.meta or n.meta["npu_slot"] != x.meta.get("npu_slot"))


def _is_in_rows_of(view, n):
    """Whether the innermost dimension of `view`, a view of `n`, is the one the layout of `n` (assign_layouts) has over
    the lanes."""
    val = get_fake(view, None)
    step = next((step for size, step in zip(reversed(val.shape), reversed(val.stride())) if size != 1), 1)
    _, lanes, _ = (n.meta.get("npu_slot") or [(None, -1, None)])[-1]
    return step == get_fake(n, None).stride(lanes)


def _parts_beside(n):
    """The other parts, of as many elements, of the tensor `n` is cut from: XLA makes them in one kernel with `n`, which
    has one order of its loops."""
    whole = n.args[0]
    while whole.target in PARTS:
        whole = whole.args[0]
    parts = [whole]
    for x in parts:
        parts += filter(_is_part, x.users)
    return [x for x in parts[1:] if x is not n and _sizes(x) == _sizes(n)]


def _is_beside_computed(n):
    """Whether an elementwise op reads one of _parts_beside `n`, as it is or with other dimensions of one element, not
    another view of it."""
    def is_computed(x):
        return any(_is_elementwise(u) and u.target is not aten.clone.default
                   or _is_whole_view(u) and _sizes(u) == _sizes(n) and is_computed(u) for u in x.users)

    return any(map(is_computed, _parts_beside(n)))


def _is_beside_viewed(n, view):
    """Whether one of _parts_beside `n` is made in the dimensions of `view`, a view of `n`: what reads that view of it is
    no copy to other lanes."""
    return any(_is_whole_view(u) and _sizes(u) == _sizes(view) and not all(_is_turned(u, reader) for reader in u.users)
               for x in _parts_beside(n) for u in x.users)


def _sizes(n):
    """The sizes of `n` but those of 1."""
    return [size for size in get_fake(n, None).shape if size != 1]


def _own_joined(graph):
    """Have a join read made_once a tensor repeated along a dimension, as XLA fuses no broadcast of a tensor into what
    joins it, an attention that takes the parts of its query and key among them, and one computed for it and then
    turned, which XLA's fusion writes as the join reads it. How many were made."""
    made = 0
    in_parts = torch.ops.torchsim.sdpa_in_parts.default
    joins = [(n, n.args[0]) for n in graph.find_nodes(op="call_function", target=aten.cat.default)]
    joins += [(n, n.args[0] + n.args[1]) for n in graph.find_nodes(op="call_function", target=in_parts)]
    for join, joined in joins:
        for x in dict.fromkeys(joined):
            repeated = x
            while _is_whole_view(repeated):
                repeated = repeated.args[0]
            is_repeated = repeated.target is aten.expand.default and (
                1 < get_fake(repeated.args[0], None).numel() < get_fake(x, None).numel())
            if not get_fake(x, None).is_npu or not is_repeated and not _is_computed_and_turned(x):
                continue
            with graph.inserting_before(join):
                own = graph.call_function(torch.ops.torchsim.made_once.default, (x,))
            own.meta.update(x.meta, val=x.meta["val"].clone())
            join.replace_input_with(x, own)
            made += 1
    return made


def _is_computed_and_turned(n):
    """Whether views, of which a permute moves dimensions of several elements, show what is computed element by element
    for `n` alone."""
    turns = False
    while _is_whole_view(n):
        if n.target is aten.permute.default:
            sizes = get_fake(n, None).shape
            order = [d % len(sizes) for d, size in zip(n.args[1], sizes) if size != 1]
            turns |= order != sorted(order)
        n = n.args[0]
        if len(n.users) > 1:
            return False
    return turns and _is_elementwise(n)


def _parts_before_turns(graph):
    """Have dots that read a part of a tensor a permute turned read the part of the tensor itself, made_once and turned:
    XLA slices a tensor in the order it lies in, and as no slice is fused into a copy, the copy that turns the part for
    the dot is a kernel after it. How many parts were made."""
    made = 0
    for n in list(graph.nodes):
        if not _is_part(n) or not all(r.target in DOT_OPERANDS for r in _readers(n)):
            continue
        turned = n.args[0].args[0] if n.target is operator.getitem else n.args[0]
        while turned.target in RESHAPES:
            turned = turned.args[0]
        if turned.target is not aten.permute.default or (cut := _cut(n)) is None:
            continue
        (whole, dim, start, end), order = cut, turned.args[1]
        x, sizes = get_fake(whole, None).shape, get_fake(turned, None).shape
        at = next((d for d, size in enumerate(sizes)
                   if size == x[dim] and math.prod(sizes[d + 1:]) == math.prod(x[dim + 1:])), None)
        moved = [d % len(sizes) for d, size in zip(order, sizes) if size != 1]
        if at is None or moved == sorted(moved):
            continue
        with graph.inserting_before(n):
            part = turned.args[0]
            for op, *args in ((aten.slice.Tensor, order[at] % len(sizes), start, end),
                              (torch.ops.torchsim.made_once.default,), (aten.permute.default, order),
                              (aten.reshape.default, list(get_fake(n, None).shape))):
                source, part = part, graph.call_function(op, (part, *args))
                part.meta.update(n.meta, val=op(source.meta["val"], *args))
        n.replace_all_uses_with(part)
        graph.erase_node(n)
        made += 1
    return made


def _cut(n):
    """(tensor, dimension, start, end) of the part `n` of a tensor, None where it is no range of a dimension."""
    if n.target is aten.slice.Tensor:
        whole, dim, start, end, step = (*n.args, *(0, 0, None, 1)[len(n.args) - 1:])
        size = get_fake(whole, None).shape[dim]
        start, end, _ = slice(start, end).indices(size)
        return (whole, dim % get_fake(whole, None).dim(), start, end) if step == 1 else None
    if n.target is not operator.getitem or n.args[0].target is aten.unbind.int:
        return None
    whole, dim = n.args[0].args[0], n.args[0].args[2] if len(n.args[0].args) > 2 else 0
    ends = list(itertools.accumulate(part.shape[dim] for part in n.args[0].meta["val"]))
    return whole, dim % get_fake(whole, None).dim(), ends[n.args[1]] - get_fake(n, None).shape[dim], ends[n.args[1]]


def _is_part(n):
    """Whether `n` is some of the elements, not all, of another npu tensor, and no part of a complex value, whose
    kernels complex_to_real settles."""
    if "npu_convolution" in n.meta:
        return False
    if n.target is operator.getitem and n.args[0].target in LISTS:
        whole = n.args[0].args[0]
    elif n.target in PARTS:
        whole = n.args[0]
    else:
        return False
    return get_fake(n, None).is_npu and not _is_as_large(n, whole)


def _stays_out(n, stays_out):
    """Whether elementwise op `n` is computed in no dot: it is a copy (assign_layouts), or it rounds what a reduction
    makes, or fusion_order leaves it or a reader, as is such a copy or one fused into the dot, needs it in memory; or it
    has several readers, and joins tensors or reads more than one tensor as large as itself, none of one value; or a
    reduction reads it behind a dot, whose kernel then makes both. Of one large tensor each dot computes it again."""
    readers = _readers(n)
    if n.target is aten.clone.default or n.meta.get("npu_stays") or n.meta.get(
            "npu_read_from_memory") or _is_of_a_reduction(n) or not all(
            r.target in DOT_OPERANDS or _has_tag(r, torch.Tag.reduction)
            or _is_elementwise(r) and r.target is not aten.clone.default and _is_as_large(n, r) for r in readers):
        return True
    if len(readers) < 2:
        return False
    if is_padded(n):
        return "npu_stays" not in n.meta
    large = {x for x in _tensors_read(n, stays_out) if _is_as_large(x, n) and x.target is not aten.full.default}
    return len(large) > 1 or any(_has_tag(r, torch.Tag.reduction) for r in readers) and _follows_a_dot(n, stays_out)


def _is_of_a_reduction(n):
    """Whether `n` rounds the result of a reduction."""
    return n.target is CONVERT and _has_tag(n.args[0], torch.Tag.reduction) and (
        get_fake(n, None).itemsize < get_fake(n.args[0], None).itemsize)


def _dots_that_take_a_product(graph):
    """The matmuls of `graph` of whose results XLA has the product in the kernel of one of them (_taken_by_a_dot)."""
    stays_out = functools.cache(_stays_out)
    products = [_source(dot.args[DOT_OPERANDS[dot.target][0]]) for dot in graph.nodes
                if dot.target in DOT_OPERANDS and get_fake(dot, None).is_npu]
    return {x for n in products if _taken_by_a_dot(n, stays_out) for x in _tensors_read(n, stays_out)}


def _taken_by_a_dot(n, stays_out):
    """The factor of `n`, a product of two matmuls of bf16 matrices, that is computed from one of them, where XLA has `n`
    in the kernel of one of the two and not in that of the dot that reads it (matmul_fusion.takes_product); else None.
    The clamps of the other matmul's result go with the product."""
    factors = [_source(x) for x in n.all_input_nodes]
    if n.target is not aten.mul.Tensor or len(factors) != 2:
        return None
    made = {x: set() if x.target in MATMULS else _computed_with(x, stays_out) for x in factors}
    second, factor = sorted(factors, key=lambda x: any(op.target not in CLAMPS for op in made[x]))
    if factor.target in MATMULS or not all(x.target in MATMULS or _is_elementwise(x) for x in factors) or any(
            op.target not in CLAMPS for op in made[second]):
        return None
    ops = made[factor]
    dots = [x for side in (second, factor) for x in ([side] if side.target in MATMULS else _tensors_read(side, stays_out))]
    if len(dots) != 2 or dots[0].target not in MATMULS or dots[1].target is not dots[0].target or any(
            _readers(x) - ops - made[second] - {n} for x in dots):
        return None
    (a, b), (c, d) = ([get_fake(x.args[at], None) for at in DOT_OPERANDS[x.target]] for x in dots)
    m, h, i = *a.shape, b.shape[-1]
    if m == 1 or b.dtype != torch.bfloat16 or (a.shape, b.shape) != (c.shape, d.shape) or (
            get_fake(n, None).numel() != m * i):
        return None
    written = {op.meta.get("original_aten") or op.target for op in ops}     # before Inductor's decompositions
    before = Counter(name for target in written for name in COUNTED.get(target, ()))
    taker = takes_product(m, h, i, dots[0].target is aten.addmm.default, tuple(before.items()), (("mul", 1),))
    return None if taker == "reader" else factor


def _collapses(dot, at, ops):
    """Whether a view over or among `ops`, which make operand `at` of `dot`, makes one contracted axis of several: XLA's
    ConvolutionEmitter takes no such producer (ShouldFuseInputIntoConv, a major-scaling bitcast)."""
    axis = -1 if at == DOT_OPERANDS[dot.target][0] else -2
    operand, views = get_fake(dot.args[at], None), {x for op in ops for x in op.all_input_nodes}
    low = math.prod(operand.shape[axis:][1:])
    chain = set()
    for n in (dot.args[at], *views):
        while _is_whole_view(n):
            chain.add(n)
            n = n.args[0]
    return any(low < cut < low * operand.shape[axis] and cut not in _cuts(n)
               for n in chain if get_fake(n, None).numel() == operand.numel() and n.target is not aten.permute.default
               for cut in _cuts(n.args[0]))


def _takes_broadcast(dot, at, ops):
    """Whether `dot` computes operand `at` all the same: ShouldFuseInputIntoConv lets a collapsed broadcast of 2^n
    features into a convolution's second operand, where SwapOperands puts bf16 activations with rows over the lanes,
    every size whole tiles of 8 sublanes of two."""
    x, out = get_fake(dot.args[at], None), get_fake(dot, None)
    m, k, n = *x.shape[-2:], out.shape[-1]
    if at != DOT_OPERANDS[dot.target][0] or x.dtype != torch.bfloat16 or k.bit_count() != 1 or m % 16 or n % 16:
        return False
    repeated = any(1 < get_fake(x, None).numel() < get_fake(op, None).numel() for op in ops for x in op.all_input_nodes)
    return repeated and k % 16 == 0 and _has_rows_over_lanes(dot, m, n)


def _has_rows_over_lanes(dot, m, n):
    """Whether XLA lays the `m` rows, not the `n` features, of the result of `dot` over the lanes: the smaller tensor,
    or where neither is, no more features than rows and more reductions of the features than of the rows."""
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    rows, features = (math.ceil(a / lanes) * math.ceil(b / 8) for a, b in ((m, n), (n, m)))
    if rows != features or n > m:
        return rows < features
    votes, seen, readers = 0, set(), list(_readers(dot))
    while readers:
        user = readers.pop()
        if user in seen:
            continue
        seen.add(user)
        if _has_tag(user, torch.Tag.reduction) and len(user.args) > 1:
            shape = get_fake(user.args[0], None).shape
            votes += -1 if math.prod(shape[min(d % len(shape) for d in user.args[1]):]) == n else 1
        elif _is_elementwise(user) and _is_as_large(user, dot):
            readers += _readers(user)
    return votes < 0


def _before_collapse(n, ops):
    """The last of the ops from `n` on, each the one reader of the one before and of one tensor, where `n` alone reads a
    view that merges axes: XLA computes them before the view, through which nothing takes them in. None if all convert."""
    if len(n.all_input_nodes) != 1 or len(n.users) != 1 or not _is_whole_view(n.all_input_nodes[0]):
        return None
    view, computed = n.all_input_nodes[0], n.target is not CONVERT
    if len(view.users) != 1 or _cuts(view.args[0]) <= _cuts(view):
        return None
    while (user := next(iter(n.users))) in ops and len(user.all_input_nodes) == 1 and len(user.users) == 1:
        n, computed = user, computed or user.target is not CONVERT
    return n if computed else None


def _cuts(n):
    """The elements inside each axis of tensor `n`, its outermost included, of the axes longer than one."""
    sizes = [size for size in get_fake(n, None).shape if size != 1]
    return {math.prod(sizes[i:]) for i in range(len(sizes) + 1)}


def _follows_a_dot(n, stays_out):
    """Whether elementwise op `n` has several readers and reads the result, as large as its own, of a dot nothing else
    reads, and not all of it goes to one more dot. What reads its rows' maximum follows none, nor what that maximum
    is of: XLA computes both in each reader."""
    readers = _readers(n)
    if len(readers) < 2 or any(op.target is ROW_MAX for op in readers):
        return False
    ops = _computed_with(n, stays_out)
    return not any(op.target is ROW_MAX for op in ops) and any(
        x.target in DOT_OPERANDS and len(_readers(x)) == 1 and _is_as_large(x, n)
        for x in _read_by(ops)) and _one_dot_ahead(n) is None


def _one_dot_ahead(n):
    """The dot that takes `n`, through elementwise ops as large alone, as an operand, where nothing else reads them."""
    ahead, todo, seen = set(), [n], {n}
    while todo:
        x = todo.pop()
        for r in set(x.users) - seen:
            if not (_is_elementwise(r) or _is_whole_view(r)):
                ahead.add(r)
            elif not _is_as_large(r, n):
                return None
            else:
                todo.append(r)
                seen.add(r)
    dot = next(iter(ahead)) if len(ahead) == 1 else None
    return dot if dot and any(dot.args[at] in seen for at in DOT_OPERANDS.get(dot.target, ())) else None


def _leave_as_summed(graph, product):
    """Make a bf16 addmm whose result, computed on, goes to one more dot the fp32 mm, its bias and its rounding ops of
    their own, as TorchTPU expands it: XLA fuses what is between two dots into the second. An mm is a bf16 dot there."""
    if (product.target is not aten.addmm.default or product.kwargs
            or not get_fake(product, None).is_npu or get_fake(product, None).dtype != torch.bfloat16
            or not all(_is_elementwise(r) for r in _readers(product)) or _one_dot_ahead(product) is None):
        return
    bias, a, b = product.args
    with graph.inserting_before(product):
        def call(op, *args):
            n = graph.call_function(op, args)
            n.meta.update(product.meta)
            return n

        n = call(aten.mm.dtype, a, b, torch.float32)
        n.meta["val"] = product.meta["val"].to(torch.float32)
        wide = call(CONVERT, bias, torch.float32)
        wide.meta["val"] = bias.meta["val"].to(torch.float32)
        n = call(aten.add.Tensor, n, wide)
        n.meta["val"] = product.meta["val"].to(torch.float32)
        n = call(CONVERT, n, torch.bfloat16)
    counters["inductor"]["npu_products_as_summed"] += 1
    product.replace_all_uses_with(n)
    graph.erase_node(product)


def _readers(n):
    """The nodes that read `n`, through the views and the conversions of all of it."""
    found = set()
    for user in n.users:
        found |= _readers(user) if user.target is CONVERT or _is_whole_view(user) else {user}
    return found


def _computed_with(n, stays_out):
    """`n` and the ops computed with it: the elementwise ops and views it reads up to those that stay out and do not go
    into what reads them (fusion_order), those a broadcast repeats and those behind a view that reorders."""
    left = [(n, n)]
    found = set(left)
    while left:
        op, reader = left.pop()
        is_out = lambda x: stays_out(x, stays_out) and reader not in x.meta.get("npu_goes_into", ())
        for x in op.all_input_nodes:
            if _is_whole_view(x):
                source, step = _source(x), (x, reader)
                inside = _is_elementwise(source) and not _is_reordered(x) and not is_out(source)
            else:
                step, inside = (x, x), _is_elementwise(x) and _is_as_large(x, op) and not is_out(x)
            if inside and step not in found:
                found.add(step)
                left.append(step)
    return {op for op, _ in found}


def _tensors_read(n, stays_out):
    """The nodes whose values the ops computed with `n` read."""
    return _read_by(_computed_with(n, stays_out))


def _read_by(ops):
    """The nodes whose values `ops`, which are computed together, read."""
    return {_source(x) for op in ops for x in op.all_input_nodes if x not in ops}


def _source(n):
    """What `n` is a view of all of, through every such view."""
    while _is_whole_view(n):
        n = n.args[0]
    return n


def _is_reordered(n):
    """Whether a view between `n` and what it is a view of puts its axes in another order than they lie in memory, its
    slot (assign_layouts) or else the order of its dimensions: XLA fuses the copy that does so into the dot, and nothing
    the copy reads. A matrix turned, its last two axes, is no copy but a dot of the other dimension."""
    views, large = [], lambda x: [d for d, size in enumerate(get_fake(x, None).shape) if size != 1]
    while _is_whole_view(n):
        views, n = [n, *views], n.args[0]
    slot = n.meta.get("npu_slot") or [(None, d, None) for d in large(n)]
    lies = [large(n).index(d) for size, d, _ in slot if size != 1]
    in_order, turned = lambda axes: axes[:-2] + sorted(axes[-2:]) == sorted(axes), False
    for view in views:
        if view.target is aten.permute.default:
            axes = [large(view.args[0]).index(d % len(view.args[1])) for d in view.args[1]
                    if d % len(view.args[1]) in large(view.args[0])]
            turned = turned or not in_order(axes)
            lies = lies and [axes.index(at) for at in lies]
        elif _sizes(view) != _sizes(view.args[0]):
            lies = []
    return turned and not (lies and in_order(lies))


def _is_whole_view(n):
    """Whether `n` is a view of all of one tensor: a split is a list of views, and its parts are views of that list."""
    x, source = (get_fake(v, None) for v in (n, n.args[0])) if is_view_node(n) else (None, None)
    return isinstance(x, torch.Tensor) and isinstance(source, torch.Tensor) and \
        statically_known_true(x.numel() == source.numel())


def _is_as_large(x, n):
    """Whether tensor `x` has at least as many elements as `n`."""
    x, n = get_fake(x, None), get_fake(n, None)
    return isinstance(x, torch.Tensor) and statically_known_true(x.numel() >= n.numel())


def _is_elementwise(n):
    """Whether `n` computes each element from those at the same place; not a clone that lays out its tensor in another
    order, which is a copy to memory."""
    if n.target is aten.clone.default and _order(n) != _order(n.args[0]):
        return False
    return n.target is CONVERT or _has_tag(n, torch.Tag.pointwise) or is_padded(n) or (
        n.target is ROW_MAX and softmax.folded(n) == -1)


def is_padded(n):
    """Whether XLA computes concatenation `n` as the largest of its operands padded: two; or up to four, each at a whole
    number of sublanes, or of lanes along the last dimension, or together up to 1024 long. The rest it copies."""
    if n.target is not aten.cat.default or len(n.args[0]) > 4:
        return False
    shape = get_fake(n, None).shape
    dim = (n.args[1] if len(n.args) > 1 else n.kwargs.get("dim", 0)) % len(shape)
    unit = int(config.CONFIG_MACHINE.vector_lanes) if dim == len(shape) - 1 else 8
    starts = itertools.accumulate(get_fake(x, None).shape[dim] for x in n.args[0][:-1])
    return len(n.args[0]) == 2 or statically_known_true(shape[dim] <= 1024) or all(
        statically_known_true(start % unit == 0) for start in starts)


def _order(n):
    """The axes of tensor `n` longer than one, outermost in memory first."""
    x = get_fake(n, None)
    return sorted((d for d, size in enumerate(x.shape) if size != 1), key=lambda d: -x.stride(d))


def _has_tag(n, tag):
    return isinstance(n.target, torch._ops.OpOverload) and tag in n.target.tags


def _store(graph, n):
    """Have `n` written to memory in the order of its dimensions, as XLA's result of a fusion, so that the parts of one
    tensor that stay out of a dot are made in one kernel."""
    if get_fake(n, None).is_contiguous():
        n.meta["inductor_realize_to_strides"] = True
        return
    with graph.inserting_after(n):
        stored = graph.call_function(torch.ops.torchsim.made_once.default, (n,))
    stored.meta.update(n.meta, val=get_fake(n, None).clone(memory_format=torch.contiguous_format))
    n.replace_all_uses_with(stored, lambda user: user is not stored)


def _is_reduced_too(x):
    """Whether `x` is a repeated tensor with a batch of one, made for a join (_own_joined), that a reduction's kernel
    computes on: XLA drops the batch in the operand of a dot, and so repeats it once more there."""
    if x.target is not torch.ops.torchsim.made_once.default or x.args[0].target is not aten.expand.default or (
            get_fake(x, None).shape[0] != 1):
        return False
    seen, left = set(), [*x.users]
    while left:
        op = left.pop()
        if _has_tag(op, torch.Tag.reduction):
            return True
        if op not in seen and (_is_elementwise(op) or _is_whole_view(op) or op.target is aten.cat.default):
            left += op.users
        seen.add(op)
    return False


def _with_own_repeats(graph, x, made):
    """`x`, which a dot's operand is computed from, computed on repeated tensors of the dots' own where _is_reduced_too:
    what is between, as a slice of a softmax, is computed in the dot's kernel. `made`: {node: what it is for dots}."""
    if x in made:
        return made[x]
    made[x] = x
    if _is_reduced_too(x):
        made[x] = next((n for n in x.args[0].users if n.meta.get("npu_for_dots")), None)
        if made[x] is None:
            with graph.inserting_after(x):
                made[x] = graph.node_copy(x)
            made[x].meta.update(val=x.meta["val"].clone(), npu_for_dots=True)
    elif "inductor_realize_to_strides" not in x.meta and (
            _is_elementwise(x) or _is_whole_view(x) or _is_part(x) or x.target is aten.cat.default):
        reads = {y: _with_own_repeats(graph, y, made) for y in x.all_input_nodes}
        if any(y is not own for y, own in reads.items()):
            with graph.inserting_after(x):
                made[x] = graph.node_copy(x, reads.__getitem__)
    return made[x]


def _copy_operand(graph, dot, at, made, ops):
    """Make operand `at` of `dot` the same views of an invoke_quant of its own over `ops`, whose last is `made`, laid out
    in the order the dot walks it, views that turn it computed with them: Inductor lays it out as what it is computed
    from, and does not fuse a dot that turns it."""
    gm, body, copies = graph.owning_module, fx.Graph(), {}
    for source in dict.fromkeys(_source(x) for op in ops for x in op.all_input_nodes if x not in ops):
        if _is_elementwise(source):
            _store(graph, source)
    for x in dict.fromkeys(x for op in ops for x in op.all_input_nodes if x not in ops):
        copies[x] = body.placeholder(x.name)
        copies[x].meta["val"] = x.meta["val"]
    reads = [*copies]
    for op in ops:
        copies[op] = body.node_copy(op, copies.__getitem__)
    views, n = [], dot.args[at]
    while n is not made:
        views.append(n)
        n = n.args[0]
    result = copies[made]
    if any(view.target in (aten.permute.default, aten.transpose.int, aten.t.default) for view in views):
        for view in reversed(views):
            source, result = result, body.node_copy(view, lambda x: result if x is view.args[0] else x)
            result.meta["val"] = view.target(source.meta["val"], *view.args[1:], **view.kwargs)
        views = []
    val = result.meta["val"].clone(memory_format=torch.contiguous_format)
    result = body.call_function(aten.clone.default, (result,), {"memory_format": torch.contiguous_format})
    result.meta["val"] = val
    body.output(result)
    name = f"{dot.name}_operand_{at}"
    gm.add_module(name, fx.GraphModule(gm, body))
    own = {}
    reads = [_with_own_repeats(graph, x, own) for x in reads]
    with graph.inserting_before(dot):
        n = graph.call_function(invoke_quant, (graph.get_attr(name), *reads))
        n.meta.update(made.meta, val=val.clone(), inductor_realize_to_strides=True,
                      quant_options=InvokeQuant(codegen_low_precision=False))
        for view in reversed(views):
            source, n = n, graph.node_copy(view, lambda x: n if x is view.args[0] else x)
            n.meta["val"] = view.target(source.meta["val"], *view.args[1:], **view.kwargs)
    dot.update_arg(at, n)
