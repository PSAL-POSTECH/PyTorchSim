"""Which values read more than once are cheaper read again than computed again: XLA's priority fusion queue for a TPU
(tpu-reversing-notes, fusion-order.md 1 to 4), over the elementwise operations and reductions of a graph. A cost is in
slot-cycles of the vector units, 1 for a chunk of 8 rows by 128 lanes of a plain operation."""

import collections
import heapq
import itertools
import math
import operator
from fractions import Fraction

import torch
from torch import fx
from torch._higher_order_ops import invoke_quant
from torch._inductor.fx_utils import get_fake
from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2

from pytorchsim import config
from pytorchsim.frontend.decomposition.softmax import ROW_MAX, folded
from pytorchsim.frontend.inductor.halves import HALVES
from pytorchsim.frontend.inductor.long_division import LONG_DIVISION, needed, result
from pytorchsim.frontend.inductor.matmul_fusion import joins_a_sum_first
from pytorchsim.frontend.inductor.reduction_window import DRAM_BYTES_PER_SECOND, GRANULE_BYTES
from pytorchsim.frontend.postgrad.compute_dot_operands import CONVERT, DOT_OPERANDS, _has_tag, _is_elementwise
from pytorchsim.frontend.postgrad.compute_dot_operands import _source

aten = torch.ops.aten
ALU_SLOTS = 4
SUBLANES, LANES = 8, 128
READER_SLICE = 128          # kUserSliceSize of XLA's MultiOutputFusion
COSTS = {CONVERT: 0, aten.div.Tensor: 10, aten.reciprocal.default: 10, aten.erf.default: 42, aten.sigmoid.default: 4}
REDUCE_COST = BROADCAST_COST = 4
TRUTHS = {"eq", "ne", "lt", "ge", "gt", "not"}


def source(n):
    """What `n` is a view of all of, or a half of the 64-bit integers of; an input of the graph is two values to XLA."""
    n = _source(n)
    while n.target is operator.getitem and n.args[0].target is HALVES:
        whole = _source(n.args[0].args[0])
        if whole.op == "placeholder":
            break
        n = whole
    return n


def _tile_rows(rows, itemsize):
    """The rows of XLA's tile for a tensor of `rows`: a power of 2 up to 8, and no less than a lane packs."""
    return max(min(next_power_of_2(rows), SUBLANES), 4 // itemsize)


def placed(val, slot=None, units=False):
    """Where XLA's tiles put the elements of `val` in `slot`, (elements, dimension, elements of it a step) each, by
    default that of its shape: runs (step in the tensor, length, step in memory), joined where one goes on as the one
    before it, and the elements there is room for. With `units` a dimension of one may be a tile's rows or lanes."""
    itemsize, shape = val.dtype.itemsize, val.shape
    *outer, rows, columns = [(1, 1)] * 2 + [
        (size, 1 if d is None else math.prod(shape[d + 1:]) * step) for size, d, step in (
            [(size, d, 1) for d, size in enumerate(shape)] if slot is None else slot) if units or size != 1 or d is None]
    outer = [size for size in outer if size[0] != 1]
    if rows[0] == 1 and sum(size != 1 for size in shape) == len(shape):
        line = min(max(next_power_of_2(columns[0]), LANES * max(4 // itemsize, 1)), LANES * SUBLANES)
        return [(columns[1], columns[0], 1)], ceildiv(columns[0], line) * line
    tile, over = _tile_rows(rows[0], itemsize), ceildiv(columns[0], LANES)
    runs = [(columns[1], min(columns[0], LANES), 1),
            (columns[1] * LANES, max(Fraction(columns[0], LANES), 1), tile * LANES),
            (rows[1], min(rows[0], tile), LANES),
            (rows[1] * tile, max(Fraction(rows[0], tile), 1), tile * LANES * over)]
    memory = ceildiv(rows[0], tile) * tile * LANES * over
    for size, step in reversed(outer):
        runs.append((step, size, memory))
        memory *= size
    joined = []
    for step, n, at in sorted(run for run in runs if run[1] != 1):
        if joined and (step, at) == tuple(joined[-1][1] * joined[-1][i] for i in (0, 2)):
            joined[-1] = (joined[-1][0], joined[-1][1] * n, joined[-1][2])
        else:
            joined.append((step, n, at))
    return joined, memory


def _is_copy(n):
    """Whether `n` copies a tensor in a kernel of its own."""
    return n.target is aten.clone.default and "inductor_realize_to_strides" in n.meta


def _takes_a_matmul(n):
    """Whether node `n`, whose maximum over rows another reads, computes on the result of a matmul that XLA fuses into it
    before it computes `n` in each of its readers, and so stores `n`. The maximum then goes into what subtracts it; that
    with `n` computed in it is stored itself."""
    if not any(r.target is ROW_MAX and folded(r) != -1 for r in n.users):
        return False
    val, reads = get_fake(n, None), map(source, n.all_input_nodes)
    dots = [x for x in (source(x.args[0]) if x.target is CONVERT else x for x in reads) if x.target in DOT_OPERANDS]
    return any(len(dot.users) == 1 and get_fake(dot, None).numel() == val.numel() and joins_a_sum_first(
        val.numel() // val.shape[-1], get_fake(dot.args[DOT_OPERANDS[dot.target][0]], None).shape[-1], val.shape[-1],
        4 // val.dtype.itemsize) for dot in dots)


class Value:
    """An instruction of the queue: kind, what it reads, rank without dimensions of one, chunks of 8 rows by 128 lanes,
    all of which a tensor of one dimension fills, the granules it takes in memory in XLA's tiles and those a reader moves
    of it, its cost, what Queue._cost and _moved made of it since something went into it last, the operands nothing fuses
    through: read by a broadcast or XLA's reshape; and whether a reduce-window, a row_max, is computed in
    it."""

    def __init__(self, order, kind, args, val, cost=0):
        shape = [n for n in val.shape if n != 1]
        rows, columns = ([1, 1] + shape)[-2:]
        outer, bytes_ = math.prod(shape[:-2]), val.dtype.itemsize
        self.order, self.kind, self.args, self.rank = order, kind, args, len(shape)
        self.chunks = ceildiv(columns, SUBLANES * LANES) if val.dim() == 1 else (
            outer * ceildiv(rows, SUBLANES) * ceildiv(columns, LANES))
        self.cost = cost * self.chunks
        lines = rows if len(shape) > 1 else ceildiv(columns, LANES)
        tile = _tile_rows(lines, bytes_)
        over = ceildiv(columns, LANES) if len(shape) > 1 else 1
        self.granules = ceildiv(outer * ceildiv(lines, tile) * tile * over * LANES * bytes_, GRANULE_BYTES)
        self.size = 0 if kind == "broadcast" else self.granules
        self.again = self.moved = None
        self.unfused = set(args) if kind == "broadcast" else set()
        self.root, self.fused, self.windowed = kind, False, False
        self.bytes = val.numel() * bytes_


class Queue:
    """The values of a graph and the queue over them: the producer of the highest priority goes into all its readers.
    With `parts` so does a slice, which costs nothing and takes in nothing, but none of a concatenation, which to XLA is
    a concatenation of slices. A long division is the values of its steps, the last of them its node."""

    def __init__(self, graph, parts=False):
        self.values, self.readers, self.fused = {}, collections.defaultdict(dict), {}
        self.goes_into, self.inside = collections.defaultdict(set), collections.defaultdict(set)
        self.read_cost = ALU_SLOTS * config.CONFIG_MACHINE.core_freq_mhz * 1e6 / DRAM_BYTES_PER_SECOND * GRANULE_BYTES
        self.made, self.vectors, self.steps = 0, set(), {}
        for n in graph.nodes:
            val = get_fake(n, None) if n.op != "output" else torch.empty(())
            if n.op == "output" or not isinstance(val, torch.Tensor):
                self._add(n, "other", [source(x) for x in n.all_input_nodes], torch.empty(()))
            elif source(n) is not n:
                continue
            elif n.target is aten.cat.default and _is_elementwise(n):
                read = [source(x) for x in n.all_input_nodes]
                self._add(n, "elementwise", read, val, 2 * len(n.args[0]) - 1)
                self.values[n].unfused = set(read)
            elif _takes_a_matmul(n):
                self._add(n, "other", [source(x) for x in n.all_input_nodes], val)
            elif n.target is LONG_DIVISION:
                self._add_steps(n, val)
            elif (_is_elementwise(n) or n.target is ROW_MAX and _takes_a_matmul(source(n.args[0]))) and not _is_copy(n):
                self._add(n, "elementwise", [self._operand(x, n, val) for x in n.args if isinstance(
                    x, (fx.Node, int, float))], val, COSTS.get(n.target, 1))
                self.values[n].windowed = n.target is ROW_MAX
                self._pass_on(n, [source(x) for x in n.args if isinstance(x, fx.Node) and not self._is_scalar(x)])
            elif parts and (whole := self._cut(n)) is not None and source(whole).target is not aten.cat.default:
                self._add(n, "elementwise", [source(whole)], val)
                self.values[n].unfused = {source(whole)}
            elif n.target is aten.expand.default:
                self._add(n, "broadcast", [source(n.args[0])], val, self._broadcast_cost(n.args[0], val))
            elif _has_tag(n, torch.Tag.reduction) or n.target is ROW_MAX:
                self._add(n, "reduce", [source(n.args[0])], val)
                self.values[n].cost = REDUCE_COST * Value(0, "", [], get_fake(n.args[0], None)).chunks
                if self.values[n].rank == 1:
                    self.vectors.add(n)
            else:
                self._add(n, "other", [source(x) for x in n.all_input_nodes], val)

    def _pass_on(self, key, read):
        """Have elementwise value `key`, which reads `read`, be a vector of a reduction as they are, or fuse none in."""
        if read and self.vectors.issuperset(read):
            if self.values[key].rank == 1:
                self.vectors.add(key)
        else:
            self.values[key].unfused |= self.vectors.intersection(read)

    def _add_steps(self, n, val):
        """Add the steps of the long division node `n` computes a result of, with those of its other results."""
        if n in self.values:
            return
        parts = [x for x in n.args[0].users if x.target is LONG_DIVISION and x.args[:3] == n.args[:3]]
        truths, keys = torch.empty_like(val, dtype=torch.bool), {result(x): x for x in parts}
        read = {at: self._operand(x, n, val) for at, x in enumerate(n.args[:2]) if x is not None}
        whole = {read[at] for at in read if not self._is_scalar(n.args[at])}
        steps, takers = {}, collections.defaultdict(list)
        for x in parts:
            steps.update(needed(x))
            for at in needed(x):
                takers[at].append(x)
        for at, (op, *operands) in sorted(steps.items()):
            key, args = keys.get(at, (at, n)), []
            for x in operands:
                if not isinstance(x, int):
                    args.append(read[x.at])
                    continue
                args.append((x, type(x), tuple(val.shape)))
                if args[-1] not in self.values:
                    self._add(args[-1], "broadcast", [], val)
            self._add(key, "elementwise", args, truths if op in TRUTHS or type(operands[-1]) is bool else val, 1)
            self._pass_on(key, [x for x in args if x in whole])
            read[at], self.steps[key] = key, takers[at]
            if val.numel() != 1:
                whole.add(key)

    def nodes(self, keys):
        """The nodes of `keys`, for a step of a long division those it is a step of."""
        return {n for key in keys for n in self.steps.get(key, [key])}

    @staticmethod
    def _cut(n):
        """What node `n` is a slice of, or one of the slices of a split; None for another."""
        if n.target is aten.slice.Tensor:
            return n.args[0]
        made = n.args[0] if n.target is operator.getitem else None
        return made.args[0] if made is not None and made.target is aten.split_with_sizes.default else None

    @staticmethod
    def _is_scalar(x):
        """Whether node `x` is one element or a broadcast of one; so is what is no tensor."""
        val = get_fake(x, None)
        if isinstance(val, torch.Tensor) and val.numel() != 1 and source(x).target is aten.expand.default:
            val = get_fake(source(x).args[0], None)
        return not isinstance(val, torch.Tensor) or val.numel() == 1

    def _add(self, key, kind, args, val, cost=0):
        args = list(dict.fromkeys(args))
        self._put(key, Value(self.made, kind, args, val, cost))

    def _put(self, key, value):
        self.values[key] = value
        self.made += 1
        for x in value.args:
            self.readers[x][key] = None

    def _operand(self, x, n, val):
        """What an operation reads for its operand `x`: a broadcast of it, one for all of the same, where `x` is smaller."""
        whole = isinstance(x, fx.Node) and isinstance(get_fake(x, None), torch.Tensor)
        if whole and get_fake(x, None).numel() == val.numel():
            return self._half(x, n, val)
        key = x, tuple(get_fake(x, None).shape) if whole else (), tuple(val.shape)
        if key not in self.values:
            self._add(key, "broadcast", [source(x)] if whole else [], val, self._broadcast_cost(x, val) if whole else 0)
        return key

    def _half(self, x, n, val):
        """What `n` reads of node `x`: of 64-bit integers that no loop makes, two values to XLA, the half `x` is, or the
        low one for a conversion to fewer bits; of others all."""
        made, cut = source(x), _source(x)
        held = get_fake(made, None)
        if held.dtype != torch.int64 or _is_elementwise(made):
            return made
        if cut.target is operator.getitem and cut.args[0].target is HALVES:
            key = made, cut.args[1]
        elif n.target is CONVERT and val.dtype in (torch.int32, torch.uint32):
            key = made, 0
        else:
            return made
        if key not in self.values:
            self._add(key, "other", [made], torch.empty_like(held, dtype=torch.int32))
        return key

    @staticmethod
    def _broadcast_cost(x, val):
        """The cost of a chunk of a broadcast: some where one dimension is repeated over the lanes."""
        shape = [1] * (val.dim() - get_fake(x, None).dim()) + list(get_fake(x, None).shape)
        at, lanes = [i for i, n in enumerate(shape) if n != 1], max((i for i, n in enumerate(val.shape) if n != 1), default=0)
        return BROADCAST_COST if len(at) == 1 and at[0] != lanes else 0

    def _fusible(self, key, reader):
        """Whether XLA fuses value `key` into its reader: no reduction, and no operand of a broadcast."""
        value, by = self.values[key], self.values[reader]
        return (value.root in ("elementwise", "broadcast") and by.root in ("elementwise", "reduce")
                and key not in by.unfused)

    def _size(self, key):
        return self.values[key].size

    def _cost(self, value):
        """The cost of computing a value: a fusion of smaller tensors alone costs a chunk for each and one more."""
        if value.again is None:
            ranks = [self.values[x].rank for x in value.args] if value.fused else [value.rank]
            value.again = value.cost if max(ranks, default=-1) >= value.rank else (
                value.chunks * (1 + sum(rank != 0 for rank in ranks)))
        return value.again

    def _moved(self, value):
        """The time of moving what a value reads and itself."""
        if value.moved is None:
            value.moved = self.read_cost * (sum(map(self._size, value.args)) + value.granules)
        return value.moved

    def _priority(self, key):
        """(memory saved less what is computed again when `key` goes into each reader, the same less what no memory time
        hides, order), the first with what its operands save in turn where it is negative. A reduce-window goes into all
        its readers or none, and into no reduction."""
        value, readers = self.values[key], self.readers[key]
        into = [r for r in readers if self._fusible(key, r)]
        whole = len(into) == len(readers)
        if value.windowed and not (whole and all(self.values[r].root != "reduce" for r in readers)):
            return -1, -1, value.order
        if value.kind == "broadcast":
            again, saved = 0, value.granules
        else:
            again = len(into) - whole
            saved = (len(into) + whole) * value.granules - again * sum(map(self._size, value.args)) + sum(
                self._size(x) for r in into for x in self.values[r].args if x in value.args)
        cost, saved = self._cost(value), saved * self.read_cost
        extra = sum(max(0, cost - self._moved(self.values[r])) for r in into) - whole * max(0, cost - self._moved(value))
        score = saved - cost * again
        inner = [x for x in value.args if self.values[x].args and self._fusible(x, key)] if score < 0 else []
        if inner:
            beside = collections.Counter(x for r in readers for x in self.values[r].args if x != key)
            for x in inner:
                shared = self.read_cost * sum(beside[y] * self._size(y) for y in self.values[x].args)
                spent = self._cost(self.values[x]) * again
                if spent < shared:
                    score += shared - spent
        return score, int(saved - extra), value.order

    def _fuse(self, key, reader):
        """Put `key` into `reader`, the next value in order; what it reads goes behind, of a concatenation, in XLA the
        maximum of its padded parts, the last first."""
        value, by = self.values[key], self.values[reader]
        self.goes_into[key] |= self.nodes([reader]) | self.inside[reader]
        self.inside[reader] |= self.nodes([key]) | self.inside[key]
        is_joined = isinstance(key, fx.Node) and key.target is aten.cat.default
        cost = self._cost(value) + self._cost(by)
        by.args = [x for x in dict.fromkeys([*by.args, *value.args[::-1 if is_joined else 1]]) if x != key]
        by.cost, by.kind, by.fused, by.order, by.again, by.moved = cost, "fusion", True, self.made, None, None
        by.unfused, by.windowed = by.unfused | value.unfused, by.windowed or value.windowed
        self.made += 1
        del self.readers[key][reader]
        for x in value.args:
            self.readers[x][reader] = None
        if not self.readers[key]:
            for x in value.args:
                del self.readers[x][key]
            self.fused[key] = value.args
            del self.values[key]

    def number(self, last):
        """Order the values as XLA does its instructions, in post-order from the value `last`, but behind all others the
        concatenations, which a later pass makes anew, the maximum of padded parts; what the queue fuses comes later."""
        left, seen, order = [(last, False)], set(), itertools.count()
        while left:
            key, is_done = left.pop()
            if is_done:
                self.values[key].order = next(order)
            elif key not in seen and key in self.values:
                seen.add(key)
                left += [(key, True), *((x, False) for x in reversed(self.values[key].args))]
        for key in self.values:
            if isinstance(key, fx.Node) and key.target is aten.cat.default:
                self.values[key].order += len(self.values)
        self.made = 2 * len(self.values)

    def _takes_a_reshape(self, key):
        """Whether XLA has a reshape that only adds or drops dimensions of one to fuse into node `key`."""
        nodes = [x for x in key.args if isinstance(x, fx.Node)]
        shapes = [(get_fake(x, None).shape, get_fake(source(x), None).shape) for x in nodes]
        return any(a != b and [n for n in a if n != 1] == [n for n in b if n != 1] for a, b in shapes)

    def _goes_on(self, key, reader):
        """Whether XLA may fuse `key` into `reader` before the queue runs: a dot takes operands and goes into a sum."""
        is_dot = lambda x: isinstance(x, fx.Node) and x.target in DOT_OPERANDS
        kind, by = self.values[key].kind, self.values[reader].kind
        return self._fusible(key, reader) or is_dot(reader) and kind in ("elementwise", "broadcast") or (
            is_dot(key) and by == "elementwise")

    def _not_duplicated(self):
        """The elementwise values XLA computes once, in memory (InstructionFusion::ComputeGloballyUnfusible): of two
        operands of their rank or more, larger together than they are, and with a reader some way to which cannot be
        fused. One that something is fused into is another instruction, and free."""
        keys, kept = list(self.values), set()
        at = {key: i for i, key in enumerate(keys)}
        for i, key in reversed([*enumerate(keys)]):
            value, args = self.values[key], [self.values[x] for x in self.values[key].args if x in self.values]
            if value.kind != "elementwise" or sum(x.kind != "broadcast" and x.rank >= value.rank for x in args) < 2 or (
                    sum(x.bytes for x in args) <= value.bytes):
                continue
            reached, whole = {key}, {key}
            for reader in keys[i + 1:max(map(at.get, self.readers[key]), default=i) + 1]:
                through = reached.intersection(self.values[reader].args)
                if through:
                    reached.add(reader)
                    if all(x in whole and x not in kept and self._goes_on(x, reader) for x in through):
                        whole.add(reader)
            if not whole.issuperset(self.readers[key]):
                kept.add(key)
        return {key for key in kept if not isinstance(key, fx.Node) or (
            key.target is not aten.cat.default and not self._takes_a_reshape(key))}

    def kept(self):
        """Run the queue; the keys of the values it leaves in memory though a reader could compute them."""
        skipped, seen = set(), {key: len(self.readers[key]) for key in self.values}
        once = self._not_duplicated()
        able = lambda key: key not in once and self.values[key].root in ("elementwise", "broadcast") and any(
            self._fusible(key, r) for r in self.readers[key])
        queue = {key: self._priority(key) for key in self.values if able(key)}
        number = itertools.count()
        place = lambda key: (tuple(-x for x in queue[key]), next(number), key)
        heap = [place(key) for key in queue]
        heapq.heapify(heap)
        while heap:
            negated, _, key = heapq.heappop(heap)
            if key not in queue or negated != tuple(-x for x in queue[key]):
                continue
            score, hidden, _ = queue.pop(key)
            if score < 0 and hidden < 0:
                skipped.add(key)
                continue
            skipped.discard(key)
            broadcast, changed = self.values[key].kind == "broadcast", set()
            for reader in [r for r in self.readers[key] if self._fusible(key, r)][::-1]:
                self._fuse(key, reader)
                once.discard(reader)
                changed.add(reader)
                counts = {} if broadcast else {x: len(self.readers[x]) for x in self.values[reader].args
                                               if self.values[x].kind != "broadcast"}
                changed.update(x for x, n in counts.items() if n != seen[x])
                seen.update(counts)
            for x in changed & self.values.keys():
                queue.pop(x, None)
                if able(x):
                    queue[x] = self._priority(x)
                    heapq.heappush(heap, place(x))
        return skipped | once


def stays(graph):
    """Of the elementwise nodes of the post-grad `graph`, {node: whether XLA leaves it in memory} where it may fuse it into
    every reader, and of those a convolution's kernel computes, none of which it does, and {node: the nodes that compute
    it again} where it may fuse it into some; none where a length is unknown."""
    vals = [get_fake(n, None) for n in graph.nodes if n.op != "output"]
    if not all(type(n) is int for val in vals if isinstance(val, torch.Tensor) for n in val.shape):
        return {}, {}
    queue = Queue(graph)
    asked = [n for n in graph.nodes if n in queue.values and queue.values[n].kind == "elementwise"
             and all(queue._fusible(n, reader) for reader in queue.readers[n])]
    kept = queue.kept()
    into = {n: readers for n, readers in queue.goes_into.items() if isinstance(n, fx.Node)
            and n in queue.values and queue.values[n].root == "elementwise"}
    return {**{n: n in kept for n in asked},
            **{n: False for n in graph.nodes if n.meta.get("npu_convolution") and _is_elementwise(n)}}, into


def run(graph):
    """(the queue over the post-grad `graph` after it ran, slices in it too, its values numbered anew, and those it leaves
    in memory): what takers and operands read; None where a length is unknown."""
    vals = [get_fake(n, None) for n in graph.nodes if n.op != "output"]
    if not all(type(n) is int for val in vals if isinstance(val, torch.Tensor) for n in val.shape):
        return None
    queue = Queue(graph, parts=True)
    queue.number(graph.output_node())
    kept = queue.kept()
    queue.number(graph.output_node())
    return queue, kept


def takers(ran):
    """{node: what may take it in} of what `run` gives: of each elementwise node that XLA leaves in memory with several
    readers, the one its multi-output fusion joins it to, the last in post-order of those that read nothing else
    computed from it, and all that is computed in that one; none where a length is unknown."""
    if ran is None:
        return {}
    queue, kept = ran
    values, found = queue.values, {}
    for key in kept & values.keys():
        readers = [r for r in queue.readers[key] if r in values]
        if not isinstance(key, fx.Node) or values[key].root != "elementwise" or len(readers) < 2:
            continue
        made, left = set(), list(readers)
        while left:
            x = left.pop()
            if x not in made:
                made.add(x)
                left += queue.readers[x]
        free = [r for r in readers if values[r].root in ("elementwise", "reduce") and made.isdisjoint(values[r].args)]
        taker = max(free, key=lambda r: values[r].order, default=None)
        found[key] = queue.nodes([taker]) | queue.inside[taker] if free else set()
    return found


def operands(graph, ran):
    """{node: the nodes that what computes it reads once all is fused, in the order XLA's instruction has them} of the
    post-grad `graph` and what `run` gives for it; none where a length is unknown. What is computed in a dot reads in the
    order of its own graph."""
    if ran is None:
        return {}
    queue, _ = ran
    left = {**queue.fused, **{key: value.args for key, value in queue.values.items()}}
    node = lambda key: key if isinstance(key, fx.Node) else source(key[0]) if isinstance(key[0], fx.Node) else None

    def read(args):
        """The nodes `args` are, or what the steps of a long division among them read in turn."""
        todo, seen = [*args][::-1], set()
        while todo:
            key = todo.pop()
            if key in queue.steps and not isinstance(key, fx.Node):
                todo += [] if key in seen else left[key][::-1]
                seen.add(key)
            elif node(key):
                yield node(key)
    found = {key: [*dict.fromkeys(read(args))] for key, args in left.items() if isinstance(key, fx.Node)}
    for n in graph.find_nodes(op="call_function", target=invoke_quant):
        body = getattr(graph.owning_module, n.args[0].target).graph
        inputs = dict(zip(body.find_nodes(op="placeholder"), map(source, n.args[1:])))
        found[n] = [*dict.fromkeys([*(inputs[x] for x in _inputs(body) if x in inputs), *inputs.values()])]
    return found


def readers(graph, held, read):
    """{node: what reads it, in the order of its users in XLA once the post-grad `graph` is fused into the kernels
    that leave in memory the values `held`, {value: its kernel}}. A new user goes last, and the last takes the place
    of one that leaves. Inputs stay. What has one reader goes into it first, then what several read is computed in
    each, the last reader first; then a kernel into those readers alone that do not `read` it from memory, {value:
    what its kernel reads}, the kernel made last first. Siblings join then (_join). A dot's own copies of what it
    computes count as the nodes they were copied from (compute_dot_operands)."""
    reads, stands, at, place = {}, {}, {}, -1
    alive = {(n.meta.get("npu_place"), n.target): n for n in graph.nodes}

    def add(key, place, read):
        if key not in reads:
            reads[key], at[key] = [*dict.fromkeys(read)], place

    for n in graph.nodes:
        if n.op == "output" or source(n) is not n:
            continue
        place = n.meta.get("npu_place", place)
        if n.target is not invoke_quant:
            add(n, place, [stands.get(x, x) for x in map(source, n.all_input_nodes)])
            continue
        body = getattr(graph.owning_module, n.args[0].target).graph
        inner = dict(zip(body.find_nodes(op="placeholder"), (stands.get(x, x) for x in map(source, n.args[1:]))))
        for x in (x for x in body.nodes if x.op == "call_function"):
            mine = [inner[source(y)] for y in x.all_input_nodes]
            if "npu_place" not in x.meta or source(x) is not x:
                inner[x] = mine[0]
                continue
            mark = x.meta["npu_place"], x.target
            inner[x] = alive.get(mark, mark)
            add(inner[x], mark[0], mine)
        stands[n] = inner[source(body.output_node().args[0])]
    users, order = collections.defaultdict(list), sorted(reads, key=at.get)
    for key in order:
        for x in reads[key]:
            users[x].append(key)

    def leave(x, key):
        last = users[x].pop()
        if last != key:
            users[x][users[x].index(key)] = last

    def take(key, reader):
        made.setdefault(reader, len(order) + len(made))
        reads[reader].remove(key)
        for x in reads[key]:
            if x not in reads[reader]:
                reads[reader].append(x)
                users[x].append(reader)

    stay = {*held, *graph.find_nodes(op="placeholder")}
    made, left = {}, [key for key in reversed(order) if key not in stay and users[key]]
    while left:
        key = next((key for key in left if len(users[key]) == 1), left[0])
        left.remove(key)
        for reader in users[key][::-1]:
            take(key, reader)
        for x in reads[key]:
            leave(x, key)
        users[key] = []
    ids = {key: made.get(key, i) for i, key in enumerate(order)}
    for key in sorted(filter(held.__contains__, order), key=ids.get, reverse=True):
        for reader in [reader for reader in users[key][::-1] if reader in read and key not in read[reader]]:
            take(key, reader)
            leave(key, reader)
    _join(users, reads, {key: held[key] for key in order if key in held}, ids, leave)
    return users


def _join(users, reads, held, ids, leave):
    """Join the values of each kernel of `held`, in the graph's order, in the lists `users` as XLA's sibling fusion
    does: from the last of the graph on, each takes those of one READER_SLICE of a list with it, the last listed first;
    what is left of a kernel then goes into the one with the lowest of `ids`, of those that have taken others if any."""
    listed = {x: {key: i for i, key in enumerate(after)} for x, after in users.items() if len(after) > 1}
    parts = collections.defaultdict(list)
    for key, kernel in reversed(held.items()):
        parts[kernel].append(key)

    def beside(lead, key):
        """The place of `key` in a list that has it in one slice with `lead`, or None."""
        return next((listed[x][key] for x in reads[key] if x in listed and lead in listed[x]
                     and listed[x][lead] // READER_SLICE == listed[x][key] // READER_SLICE), None)

    def join(lead, key):
        for x in reads[key]:
            if x not in reads[lead]:
                reads[lead].append(x)
                users[x].append(lead)
            leave(x, key)

    leads, takers = collections.defaultdict(list), set()
    for lead, kernel in reversed(held.items()):
        if lead not in parts[kernel]:
            continue
        parts[kernel].remove(lead)
        leads[kernel].append(lead)
        places = {key: at for key in parts[kernel] if (at := beside(lead, key)) is not None}
        for key in sorted(places, key=places.get, reverse=True):
            parts[kernel].remove(key)
            takers.add(lead)
            join(lead, key)
    for left in leads.values():
        first, *others = sorted(left, key=lambda key: (key not in takers, ids[key]))
        for key in others:
            join(first, key)


def _inputs(graph):
    """The inputs of `graph` in the order its one result reads them once all of it is fused, what goes in last behind; of a
    concatenation, the maximum of its padded parts, the last first."""
    found, place = operands(graph, run(graph)), {n: i for i, n in enumerate(graph.nodes)}
    left = [source(graph.output_node().args[0])]
    while inner := [n for n in left if found.get(n)]:
        latest = max(inner, key=place.get)
        read = found[latest][::-1] if latest.target is aten.cat.default else found[latest]
        left = [*dict.fromkeys([*(n for n in left if n is not latest), *read])]
    return left
