"""The post-grad pass compute_dot_operands: an elementwise op a dot reads is computed in the dot's own kernel, once in
each dot that reads it, as XLA duplicates a producer into its consumers, under torch's invoke_quant, which Inductor
puts in the template that reads it."""

import functools

import torch
from torch import fx
from torch._dynamo.utils import counters
from torch._higher_order_ops import InvokeQuant, invoke_quant
from torch._inductor.fx_passes.fusion_regions import is_view_node
from torch._inductor.fx_utils import get_fake
from torch.fx.experimental.symbolic_shapes import statically_known_true

aten = torch.ops.aten

DOT_OPERANDS = {aten.mm.default: (0, 1), aten.mm.dtype: (0, 1), aten.bmm.default: (0, 1), aten.addmm.default: (1, 2),
                aten.baddbmm.default: (1, 2)}
CONVERT = torch.ops.prims.convert_element_type.default


def compute_dot_operands(graph):
    """Give each npu dot its own copy of the elementwise ops _stays_out leaves to it; those that stay out and are read
    by a copy become buffers, and those that follow a dot. How many operands were copied."""
    for product in list(graph.nodes):
        _leave_as_summed(graph, product)
    order, stays_out = {n: i for i, n in enumerate(graph.nodes)}, functools.cache(_stays_out)
    operands = []
    for n in graph.nodes:
        if _is_elementwise(n) and get_fake(n, None).is_npu and _follows_a_dot(n, stays_out):
            n.meta["inductor_realize_to_strides"] = True
    for dot in graph.nodes:
        if dot.target not in DOT_OPERANDS or not get_fake(dot, None).is_npu:
            continue
        for at in DOT_OPERANDS[dot.target]:
            made = _source(dot.args[at])
            if _is_elementwise(made) and not stays_out(made, stays_out):
                operands.append((dot, at, made, sorted(_computed_with(made, stays_out), key=order.get)))
    for dot, at, made, ops in operands:
        _copy_operand(graph, dot, at, made, ops)
    counters["inductor"]["npu_dot_operands"] += len(operands)
    return len(operands)


def _stays_out(n, stays_out):
    """Whether elementwise op `n` is computed in no dot: a reader needs it in memory; or it has several readers, and
    reads more than one tensor as large as itself, or the result of a dot nothing else reads."""
    readers = _readers(n)
    if not all(r.target in DOT_OPERANDS or _has_tag(r, torch.Tag.reduction)
               or _is_elementwise(r) and _is_as_large(n, r) for r in readers):
        return True
    if len(readers) < 2:
        return False
    large = {x for x in _tensors_read(n, stays_out) if _is_as_large(x, n)}
    return len(large) > 1 or _follows_a_dot(n, stays_out)


def _follows_a_dot(n, stays_out):
    """Whether elementwise op `n` has several readers and reads the result, as large as its own, of a dot nothing else
    reads, and not all of it goes to one more dot."""
    return len(_readers(n)) > 1 and _one_dot_ahead(n) is None and any(x.target in DOT_OPERANDS and len(_readers(x)) == 1 and _is_as_large(x, n)
                                        for x in _tensors_read(n, stays_out))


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
    """Make a bf16 mm or addmm whose result, computed on, goes to one more dot the fp32 mm, its bias and its rounding
    ops of their own: XLA fuses what is between two dots into the second, so the first one's kernel ends in its
    sums."""
    if (product.target not in (aten.mm.default, aten.addmm.default) or product.kwargs
            or not get_fake(product, None).is_npu or get_fake(product, None).dtype != torch.bfloat16
            or not all(_is_elementwise(r) for r in _readers(product)) or _one_dot_ahead(product) is None):
        return
    *bias, a, b = product.args
    with graph.inserting_before(product):
        def call(op, *args):
            n = graph.call_function(op, args)
            n.meta.update(product.meta)
            return n

        n = call(aten.mm.dtype, a, b, torch.float32)
        n.meta["val"] = product.meta["val"].to(torch.float32)
        for x in bias:
            wide = call(CONVERT, x, torch.float32)
            wide.meta["val"] = x.meta["val"].to(torch.float32)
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
    """`n` and the ops computed with it: the elementwise ops and views it reads up to those that stay out and those a
    broadcast repeats."""
    ops = {n}
    for x in n.all_input_nodes:
        if _is_whole_view(x):
            source = _source(x)
            inside = _is_elementwise(source) and not stays_out(source, stays_out)
            ops |= _computed_with(x, stays_out) if inside else set()
        elif _is_elementwise(x) and _is_as_large(x, n) and not stays_out(x, stays_out):
            ops |= _computed_with(x, stays_out)
    return ops


def _tensors_read(n, stays_out):
    """The nodes whose values the ops computed with `n` read."""
    ops = _computed_with(n, stays_out)
    return {_source(x) for op in ops for x in op.all_input_nodes if x not in ops}


def _source(n):
    """What `n` is a view of all of, through every such view."""
    while _is_whole_view(n):
        n = n.args[0]
    return n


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
    return n.target is CONVERT or _has_tag(n, torch.Tag.pointwise)


def _has_tag(n, tag):
    return isinstance(n.target, torch._ops.OpOverload) and tag in n.target.tags


def _copy_operand(graph, dot, at, made, ops):
    """Make operand `at` of `dot` the same views of an invoke_quant of its own over `ops`, whose last is `made`."""
    gm, body, copies = graph.owning_module, fx.Graph(), {}
    reads = list(dict.fromkeys(x for op in ops for x in op.all_input_nodes if x not in ops))
    for x in reads:
        copies[x] = body.placeholder(x.name)
        copies[x].meta["val"] = x.meta["val"]
        if _is_elementwise(_source(x)):
            _source(x).meta["inductor_realize_to_strides"] = True
    for op in ops:
        copies[op] = body.node_copy(op, copies.__getitem__)
    body.output(copies[made])
    name = f"{dot.name}_operand_{at}"
    gm.add_module(name, fx.GraphModule(gm, body))
    views, n = [], dot.args[at]
    while n is not made:
        views.append(n)
        n = n.args[0]
    with graph.inserting_before(dot):
        n = graph.call_function(invoke_quant, (graph.get_attr(name), *reads))
        n.meta.update(made.meta, val=made.meta["val"].clone(), quant_options=InvokeQuant(codegen_low_precision=False))
        for view in reversed(views):
            source, n = n, graph.node_copy(view, lambda x: n if x is view.args[0] else x)
            n.meta["val"] = view.target(source.meta["val"], *view.args[1:], **view.kwargs)
    dot.update_arg(at, n)
