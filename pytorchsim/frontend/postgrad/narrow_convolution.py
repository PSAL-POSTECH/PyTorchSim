"""A slice of a convolution's result along an image dimension as the convolution of the part of the input the slice
reads, padded where that part leaves the input: XLA takes the slice into the convolution's window the same way. And a
depthwise convolution of one output position as its taps, elementwise ops: XLA fuses it with what stands around it. And
a convolution of an image, or a depthwise one of a line, over eight strips of its columns, as XLA's
space-to-batch-converter writes it."""

import itertools
import math
import operator

import torch
from torch._inductor.fx_utils import get_fake_args_kwargs
from torch._subclasses.fake_tensor import unset_fake_temporarily

from pytorchsim.frontend.inductor.templates import strips_conv2d
from pytorchsim.frontend.postgrad.assign_layouts import FOLDED, SLOT, STRIPS, _keep_in_memory, _made

aten = torch.ops.aten
CONVERT = torch.ops.prims.convert_element_type.default


def _call_before(node, target, args, like):
    """`target(*args)` put before `node`, its meta that of `like` with the value it has."""
    with node.graph.inserting_before(node):
        new = node.graph.call_function(target, args)
    new.meta = {k: v for k, v in like.meta.items() if k != "val"}
    valid, values, kwargs = get_fake_args_kwargs(new)
    assert valid, f"an operand of {new.format_node()} has no value"
    new.meta["val"] = target(*values, **kwargs)
    return new


def narrow_convolution(graph):
    """Rewrite each such slice, then each such convolution; how many."""
    return _fold_positions(graph) + _fold_columns(graph) + _narrow_slices(graph) + _write_taps(graph)


def _narrow_slices(graph):
    changed = 0
    for node in graph.find_nodes(op="call_function", target=aten.convolution.default):
        x, weight, bias, stride, padding, dilation, transposed, output_padding, groups = node.args
        dims, users = node.meta["val"].dim() - 2, list(node.users)
        if transposed or len(users) != 1 or users[0].target is not aten.slice.Tensor:
            continue
        cut = users[0]
        dim, start, end, step = (*cut.args[1:], *(0, None, None, 1)[len(cut.args) - 1:])
        size, taken = node.meta["val"].shape, cut.meta["val"].shape
        dim %= dims + 2
        if dim < 2 or step != 1 or taken[dim] in (0, size[dim]) or not all(isinstance(n, int) for n in (*size, *taken)):
            continue
        at = dim - 2
        s, p, d = (v[at] if len(v) > 1 else v[0] for v in (stride, padding, dilation))
        start = 0 if start is None else min(max(start + size[dim] if start < 0 else start, 0), size[dim])
        low = start * s - p
        high = low + (taken[dim] - 1) * s + d * (weight.meta["val"].shape[dim] - 1) + 1
        extent = x.meta["val"].shape[dim]
        if max(low, 0) >= min(high, extent):
            continue
        part = x
        if low > 0 or high < extent:
            part = _call_before(cut, aten.slice.Tensor, (x, dim, max(low, 0), min(high, extent)), x)
        if low < 0 or high > extent:
            pads = [0, 0] * (dims - 1 - at) + [max(-low, 0), max(high - extent, 0)]
            part = _call_before(cut, aten.constant_pad_nd.default, (part, pads), x)
        padding = [0 if k == at else (padding[k] if len(padding) > 1 else padding[0]) for k in range(dims)]
        new = _call_before(cut, aten.convolution.default, (
            part, weight, bias, stride, padding, dilation, transposed, output_padding, groups), node)
        assert new.meta["val"].shape == taken, (new.meta["val"].shape, taken)
        cut.replace_all_uses_with(new)
        graph.erase_node(cut)
        graph.erase_node(node)
        changed += 1
    return changed


def _write_taps(graph):
    """Each depthwise npu convolution of one output position as the sum of its taps, in fp32 for a narrower type, marked
    for the scheduler (npu_taps)."""
    changed = 0
    for node in graph.find_nodes(op="call_function", target=aten.convolution.default):
        x, weight, bias, _, padding, dilation, transposed, _, groups = node.args
        value, size, kernel = node.meta["val"], x.meta["val"].shape, weight.meta["val"].shape
        dims = range(2, value.dim())
        if transposed or not value.is_npu or not value.is_floating_point() or not (
                1 < groups == size[1] == kernel[0] == value.shape[1]) or any(value.shape[d] != 1 for d in dims):
            continue
        padding, dilation = (list(v) * len(dims) if len(v) == 1 else v for v in (padding, dilation))
        call = lambda target, *args: _call_before(node, target, args, node)
        wide = torch.promote_types(value.dtype, torch.float32)
        total = None
        for tap in itertools.product(*(range(kernel[d]) for d in dims)):
            at = [i * step - pad for i, step, pad in zip(tap, dilation, padding)]
            if not all(0 <= i < size[d] for d, i in zip(dims, at)):
                continue
            read, by = x, weight
            for d, i, k in zip(dims, at, tap):
                read, by = call(aten.slice.Tensor, read, d, i, i + 1), call(aten.slice.Tensor, by, d, k, k + 1)
            by = call(aten.reshape.default, by, [1, groups, *[1] * len(dims)])
            term = call(aten.mul.Tensor, call(CONVERT, read, wide), call(CONVERT, by, wide))
            total = term if total is None else call(aten.add.Tensor, total, term)
        if total is None:
            continue
        if bias is not None:
            bias = call(aten.reshape.default, bias, [1, groups, *[1] * len(dims)])
            total = call(aten.add.Tensor, total, call(CONVERT, bias, wide))
        total = call(CONVERT, total, value.dtype)
        total.meta["npu_taps"] = True
        node.replace_all_uses_with(total)
        graph.erase_node(node)
        changed += 1
    return changed


def strip_of(image, kernel, stride, padding):
    """The columns of each of the STRIPS XLA cuts an image of `image` sizes into for a convolution of these columns of
    its kernel, stride and padding, whole strides of them; 0 where it folds none: a batch of STRIPS or more, fewer than
    two columns a strip with the padding, or a strip shorter than what the kernel reads past it."""
    width = image[-1] + 2 * padding
    places = -(-width // STRIPS)
    if image[0] >= STRIPS or width < 2 * STRIPS or places < kernel - 1:
        return 0
    return -(-places // stride) * stride


def _fold_positions(graph):
    """Each depthwise npu convolution along one dimension that XLA folds, as one over STRIPS runs of its positions, the
    batch: the input padded to whole strips, each read with the first positions of the next, which a kernel of their own
    cuts out. The pads that join the two are the convolution's own kernel's (npu_convolution). A join that others read too
    is a buffer for all: XLA's pad, a kernel of its own, reads it from memory, and a join is fused into all or none."""
    changed = 0
    for node in graph.find_nodes(op="call_function", target=aten.convolution.default):
        x, weight, bias, stride, padding, dilation, transposed, _, groups = node.args
        value, image, kernel = node.meta["val"], x.meta["val"].shape, weight.meta["val"].shape
        if (transposed or not value.is_npu or not value.is_floating_point() or value.dim() != 3 or bias is not None
                or not all(isinstance(n, int) for n in (*image, *kernel)) or tuple(stride) != (1,)
                or tuple(dilation) != (1,) or not 1 < groups == image[1] == kernel[0] == value.shape[1]):
            continue
        places, (batch, channels, length), reach = strip_of(image, kernel[-1], 1, padding[0]), image, kernel[-1] - 1
        if not places:
            continue
        call = lambda target, *args: _call_before(node, target, args, node)
        strips = call(aten.permute.default, x, [0, 2, 1])
        if length != STRIPS * places:
            strips = call(aten.constant_pad_nd.default, strips, [
                0, 0, padding[0], STRIPS * places - length - padding[0]])
            strips.meta["inductor_realize_to_strides"] = True
            joined = _made(x)
            if joined.target is aten.cat.default and len(joined.users) > 1:
                _keep_in_memory(joined)
        strips = call(aten.reshape.default, strips, [batch, STRIPS, places, channels])
        if reach:
            edge = call(aten.slice.Tensor, call(aten.slice.Tensor, strips, 1, 1, STRIPS), 2, 0, reach)
            edge = call(aten.clone.default, edge)
            edge.meta.update(inductor_realize_to_strides=True, npu_own_kernel=True)
            inner = [call(aten.constant_pad_nd.default, edge, [0, 0, 0, 0, 0, 1]),
                     call(aten.constant_pad_nd.default, strips, [0, 0, 0, reach], -math.inf)]
            inner.append(call(aten.constant_pad_nd.default, inner[0], [0, 0, places, 0], -math.inf))
            strips = call(aten.maximum.default, *inner[1:])
            for n in (*inner, strips):
                n.meta["npu_convolution"] = True
        strips = call(aten.reshape.default, strips, [batch * STRIPS, places + reach, channels])
        made = call(aten.convolution.default, call(aten.permute.default, strips, [0, 2, 1]), weight, None, [1], [0], [1],
                    False, [0], groups)
        made.meta[FOLDED] = True
        _keep_folded(graph, node, call(aten.permute.default, made, [0, 2, 1]), "NCW")
        changed += 1
    return changed


def _fold_columns(graph):
    """Each npu convolution of images in one group that XLA folds, as one over STRIPS runs of their columns: the image
    padded to whole strips, a kernel of its own, and the columns each strip reads past its end, the first of the next,
    another. The bias is added to the result, as XLA has it."""
    changed = 0
    for node in graph.find_nodes(op="call_function", target=aten.convolution.default):
        x, weight, bias, stride, padding, dilation, transposed, _, groups = node.args
        value, image, kernel = node.meta["val"], x.meta["val"].shape, weight.meta["val"].shape
        if (transposed or groups != 1 or not value.is_npu or not value.is_floating_point() or value.dim() != 4
                or not all(isinstance(n, int) for n in (*image, *kernel)) or any(d != 1 for d in dilation)):
            continue
        stride, padding = ([*v] * 2 if len(v) == 1 else [*v] for v in (stride, padding))
        places, (images, channels, rows, width) = strip_of(image, kernel[-1], stride[1], padding[1]), image
        out = (value.shape[2], images * STRIPS, places and places // stride[1], kernel[0])
        if not places or not strips_conv2d.takes(channels, out, kernel[2:], value.element_size()):
            continue
        call = lambda target, *args: _call_before(node, target, args, node)
        strips, reach = call(aten.permute.default, x, [1, 2, 0, 3]), kernel[-1] - 1
        if width != STRIPS * places:
            strips = call(aten.constant_pad_nd.default, strips, [padding[1], STRIPS * places - width - padding[1]])
            strips.meta["inductor_realize_to_strides"] = True
        strips, edge = call(aten.reshape.default, strips, [channels, rows, images, STRIPS, places]), None
        if reach:
            edge = call(aten.slice.Tensor, call(aten.slice.Tensor, strips, 3, 1, STRIPS), 4, 0, reach)
            edge = call(aten.clone.default, edge)
            edge.meta.update(inductor_realize_to_strides=True, npu_own_kernel=True)
        made = call(torch.ops.torchsim.strips_conv2d.default, strips, edge, weight, stride, padding[0])
        made = _cut_to(node, made, value.shape[-1])
        if bias is not None:
            made = call(aten.add.Tensor, made, bias)
        _keep_folded(graph, node, made, "NCHW")
        changed += 1
    return changed


def _cut_to(reader, n, width, split=1):
    """`n`, [..., strips, columns, channels], the last `split` dimensions, with zeros in the columns past the `width` of
    an image, before `reader`."""
    strips, places = n.meta["val"].shape[-split - 2:-split]
    if width == STRIPS * places:
        return n
    val, graph = n.meta["val"], reader.graph
    name, module = f"npu_columns_{strips}_{places}_{width}", graph.owning_module
    if not hasattr(module, name):
        with unset_fake_temporarily():
            inside = (torch.arange(STRIPS * places) < width).reshape(STRIPS, places).repeat(strips // STRIPS, 1)
            module.register_buffer(name, inside.to(val.device))
    call = lambda target, *args: _call_before(reader, target, args, n)
    with graph.inserting_before(reader):
        inside, zero = graph.get_attr(name), graph.call_function(aten.full.default, ([1], 0.0), {
            "dtype": val.dtype, "device": val.device})
    for new, size, dtype in ((inside, [strips, places], torch.bool), (zero, [1], val.dtype)):
        new.meta = {**{k: v for k, v in n.meta.items() if k != "val"}, "val": val.new_empty(size, dtype=dtype)}
    return call(aten.where.self, call(aten.reshape.default, inside, [strips, places, *[1] * split]), n, zero)


def write_folded(graph):
    """Each convolution _fold_positions made as its taps, in the slot the layout assignment gave it; how many."""
    changed = 0
    for node in graph.find_nodes(op="call_function", target=aten.convolution.default):
        if not node.meta.pop(FOLDED, False):
            continue
        x, weight, value = *node.args[:2], node.meta["val"]
        slot = {SLOT: node.meta.pop(SLOT)}
        wide, total = torch.promote_types(value.dtype, torch.float32), None
        call = lambda target, *args: _call_before(node, target, args, node)
        for tap in range(weight.meta["val"].shape[-1]):
            read = call(aten.slice.Tensor, x, 2, tap, tap + value.shape[2])
            by = call(aten.reshape.default, call(aten.slice.Tensor, weight, 2, tap, tap + 1), [1, value.shape[1], 1])
            read.meta["npu_convolution"] = by.args[0].meta["npu_convolution"] = True
            by = call(aten.expand.default, by, [*value.shape])
            term = call(aten.mul.Tensor, call(CONVERT, read, wide), call(CONVERT, by, wide))
            total = term if total is None else call(aten.add.Tensor, total, term)
            term.meta["npu_convolution"] = total.meta["npu_convolution"] = True
        total = call(CONVERT, total, value.dtype)
        total.meta.update(slot, npu_taps=True)
        node.replace_all_uses_with(total)
        graph.erase_node(node)
        changed += 1
    return changed


def _keep_folded(graph, node, made, dims):
    """Have the readers of `node`, whose dimensions are `dims` (N the images, C the channels, H and W the rows and the
    columns), compute on `made`, [rows, images x strips, columns of a strip, channels], where they compute element by
    element on it and on numbers a channel, turn it, cut the channels into several dimensions while every column is
    there, leave columns at the end out, take a part of the channels, or sum an image: XLA's pass goes on through such
    ops. The others read its columns in a row again, cut to those `node` has, of a buffer of its own: XLA fuses nothing
    into such a slice. The dimensions of each reader are told as those of `node` are."""
    folded, flat, parts, names = {node: made}, {}, {}, {node: dims}

    def sizes(n):
        return [*n.meta["val"].shape]

    def channels(n, names):
        """The sizes of the dimensions `names` has as channels, of a tensor `n` with these dimensions or fewer."""
        size = sizes(n)
        size = [1] * (len(names) - len(size)) + size
        return [k for k, d in zip(size, names) if d == "C"], [k for k, d in zip(size, names) if d != "C"]

    def unfolded(n, reader):
        if n not in flat:
            call = lambda target, *args: _call_before(reader, target, args, n)
            size = dict(zip(names[n], sizes(n)))
            *rows, strips, places = sizes(folded[n])[:3 if "H" in names[n] else 2]
            split, _ = channels(n, names[n])
            row = call(aten.reshape.default, folded[n], [*rows, strips // STRIPS, STRIPS * places, *split])
            if size["W"] != STRIPS * places:
                _keep_in_memory(folded[n])
                row = call(aten.slice.Tensor, row, len(rows) + 1, 0, size["W"])
            now = [*"H" * len(rows), "N", "W", *"C" * len(split)]
            order, taken = [], iter(range(len(now) - len(split), len(now)))
            for d in names[n]:
                order.append(next(taken) if d == "C" else now.index(d))
            flat[n] = row if order == sorted(order) else call(aten.permute.default, row, order)
        return flat[n]

    for n in [*graph.nodes]:
        reads = [x for x in n.all_input_nodes if x in folded]
        if n.target is operator.getitem and n.args[0] in parts:
            folded[n] = _call_before(n, operator.getitem, (parts[n.args[0]], n.args[1]), n)
            names[n] = names[n.args[0]]
        if not reads:
            continue
        value, whole, own = n.meta.get("val"), sizes(reads[0]), names[reads[0]]
        call = lambda target, *args: _call_before(n, target, args, n)
        last = len(sizes(folded[reads[0]])) - own.count("C")
        if _is_elementwise(n) and [*value.shape] == whole and all(
                names[x] == own and sizes(x) == whole if x in folded else {*channels(x, own)[1]} <= {1}
                for x in n.all_input_nodes):
            numbers = {x: call(aten.reshape.default, x, [1] * last + channels(x, own)[0])
                       for x in n.all_input_nodes if x not in folded and x.meta["val"].dim()}
            args = torch.fx.map_arg(n.args, lambda x: folded.get(x, numbers.get(x, x)))
            with graph.inserting_before(n):
                new = graph.call_function(n.target, args, n.kwargs)
            new.meta = {**n.meta, "val": n.target(*torch.fx.map_arg(args, lambda x: x.meta["val"]), **n.kwargs)}
            folded[n], names[n] = new, own
        elif n.target is aten.permute.default:
            order = [d % len(own) for d in n.args[1]]
            turned = "".join(own[d] for d in order)
            if (at := [d for d in order if own[d] == "C"]) == sorted(at):
                folded[n], names[n] = folded[reads[0]], turned
        elif n.target in (aten.view.default, aten.reshape.default, aten._unsafe_view.default):
            before, size = own.index("C"), [*value.shape]
            behind, uncut = len(own) - before - own.count("C"), sizes(node)[dims.index("W")]
            if whole[own.index("W")] == uncut and own[before:len(own) - behind] == "C" * own.count("C") and len(
                    size) > before + behind and (size[:before], size[len(size) - behind:]) == (
                    whole[:before], whole[len(whole) - behind:]):
                split = size[before:len(size) - behind]
                folded[n] = call(aten.reshape.default, folded[reads[0]], [*sizes(folded[reads[0]])[:last], *split])
                names[n] = own[:before] + "C" * len(split) + own[len(own) - behind:]
        elif n.target is aten.slice.Tensor:
            dim, start, end, step = (*n.args[1:], *(0, None, None, 1)[len(n.args) - 1:])
            dim %= len(own)
            start, end, _ = slice(start, end).indices(whole[dim])
            if step == 1 and own[dim] == "W" and start == 0:
                folded[n], names[n] = folded[reads[0]], own
            elif step == 1 and own[dim] == "C" and own.count("C") == 1:
                folded[n], names[n] = call(aten.slice.Tensor, folded[reads[0]], last, start, end), own
        elif n.target is aten.split_with_sizes.default and own[(*n.args, 0)[2]] == "C" and own.count("C") == 1:
            parts[n], names[n] = call(n.target, folded[reads[0]], n.args[1], last), own
        elif n.target is aten.sum.dim_IntList and "".join(
                d for at, d in enumerate(own) if at not in {k % len(own) for k in n.args[1]}).strip("N").strip(
                "C") == "" and whole[own.index("N")] == 1:
            total = _cut_to(n, folded[reads[0]], whole[own.index("W")], own.count("C"))
            over = [*range(last), *(last + own[:k].count("C") for k in (k % len(own) for k in n.args[1])
                                    if own[k] == "C")]
            with graph.inserting_before(n):
                new = graph.call_function(n.target, (total, over), n.kwargs)
            new.meta = {**n.meta, "val": n.target(total.meta["val"], over, **n.kwargs)}
            n.replace_all_uses_with(call(aten.reshape.default, new, [*value.shape]))
            continue
        if n not in folded and n not in parts:
            for x in reads:
                n.replace_input_with(x, unfolded(x, n))
    graph.eliminate_dead_code()


def _is_elementwise(n):
    return n.target is CONVERT or torch.Tag.pointwise in getattr(n.target, "tags", ())
