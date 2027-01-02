"""The post-grad pass assign_layouts: the slot each tensor of an npu graph takes in the scratchpad, and a copy of its
own kernel wherever a reader wants another, as XLA assigns layouts before it fuses (the compiler's
contract.layout_assignment holds the rules; here a graph is told to it). A convolution's kernel lays its own result."""

import math
import operator

import torch
from torch._inductor.fx_utils import get_fake

from pytorchsim.backend import compiler_bridge
from pytorchsim.frontend.decomposition import made_once  # noqa: F401
from pytorchsim.frontend.decomposition.gather_rows import PACK, PICK
from pytorchsim.frontend.inductor import long_division
from pytorchsim.frontend.inductor.triton_kernels import online_softmax
from pytorchsim.frontend.inductor.triton_kernels.attention import FUSED_SDPA
from pytorchsim.frontend.inductor.triton_kernels.topk import TOPK, TOPK_ROWS
from pytorchsim.frontend.postgrad.compute_dot_operands import CONVERT, DOT_OPERANDS, _has_tag, _is_part
from pytorchsim.frontend.postgrad.compute_dot_operands import _is_elementwise as _computes_elementwise

aten = torch.ops.aten

# The meta of a convolution over the strips of its positions, its batch (narrow_convolution).
FOLDED = "npu_folded"
SLOT = "npu_slot"
VIEWS = {aten.view.default, aten._unsafe_view.default, aten.reshape.default, aten.unsqueeze.default,
         aten.squeeze.default, aten.squeeze.dim, aten.squeeze.dims}
SPLITS = {aten.split.Tensor, aten.split_with_sizes.default}
ORDERS = {aten.permute.default, aten.transpose.int, aten.t.default}
KEPT = {aten.clone.default, torch.ops.torchsim.made_once.default}
ROWS = {"torchsim.row_max.default"}
DIVISIONS = {aten.div.Tensor_mode, aten.div.Scalar_mode, aten.fmod.Scalar, aten.fmod.Tensor, aten.remainder.Scalar,
             aten.remainder.Tensor, aten.floor_divide.default}
LONG_DIVISION = 1337, 704
SORTS = {aten.sort.default, aten.sort.stable}
SCATTERS = {aten.index_put.default, aten._unsafe_index_put.default}
FILLED_ROWS = "torchsim.filled_rows.default"
GATHERS = {aten.index.Tensor, aten._unsafe_index.Tensor}
UPDATES = {aten.slice_scatter.default, aten.select_scatter.default}
SUBLANES = STRIPS = 8
CALLS = {aten._scaled_dot_product_fused_attention_overrideable.default}
IN_PARTS = "torchsim.sdpa_in_parts.default"


def _is_elementwise(n):
    """Whether `n` computes element by element to XLA's layout assignment, to which a concatenation is a join."""
    return n.target is not aten.cat.default and _computes_elementwise(n)

def _made(n):
    """What `n` is a view or a permute of."""
    while (n := _whole(n)).target in ORDERS:
        n = n.args[0]
    return n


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


def _whole(n):
    """What `n` is a view of all of."""
    return _views(n)[-1]


def _rounds_a_sum(n):
    """Whether `n` rounds a sum, a bias added to it or not: with it the result of one dot of a vector, or reduction."""
    source, value = n.args[0] if n.target is CONVERT else None, get_fake(n, None)
    if source is None or get_fake(source, None).dtype.itemsize <= value.dtype.itemsize:
        return False
    return any(x.target is aten.sum.dim_IntList and get_fake(x, None).numel() == value.numel() for x in (
        [source, *source.all_input_nodes] if source.target is aten.add.Tensor else [source]))


def _turns(n):
    """Whether permute `n` changes the order of dimensions other than unit ones."""
    shape = get_fake(n.args[0], None).shape
    kept = [d % len(shape) for d in n.args[1] if shape[d] != 1]
    return kept != sorted(kept)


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


def _is_folded(n):
    """Whether XLA folds the columns of the image convolution `n` reads, into 8 strips: that of a batch under 8, two
    columns a strip or more with their padding, where a strip holds the kernel's reach."""
    image, weight = (get_fake(x, None).shape for x in n.args[:2])
    width = image[-1] + 2 * n.args[4][-1]
    return image[0] < STRIPS and width >= 2 * STRIPS and -(-width // STRIPS) >= weight[-1] - 1


def _dims_ordered(n):
    """The dimensions of what node `n` of ORDERS permutes, in the order it has them."""
    if n.target is aten.permute.default:
        return [d % len(n.args[1]) for d in n.args[1]]
    order = [*range(get_fake(n, None).dim())]
    a, b = n.args[1:] if len(n.args) > 1 else (0, 1)
    order[a], order[b] = order[b], order[a]
    return order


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

    def turned(self, n, layout):
        """(the permute that alone reads node `n`, `layout` of `n` as one of that), so that parts of one tensor are made
        in one order; `n` itself where there is no such."""
        user = next(iter(n.users)) if len(n.users) == 1 else None
        op = self.tensors[user][0] if user in self.tensors and user.target in ORDERS else None
        if op is None or op.kind != self.rules.TRANSPOSE or op.args[0] is not self.tensors[n][0]:
            return n, layout
        return user, tuple(op.dims.index(d) for d in layout)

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
        if widens:
            source = self._op(self.rules.SAME, [self._val(source).shape[d] for d in kept], n, [source])
            source.bits = 32
        op = made = self._op(self.rules.REDUCE, size, n, [source], dims=dims)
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
