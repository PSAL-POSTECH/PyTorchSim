"""The post-grad pass split_int64: what computes on 64-bit integers computes on their low and high 32 bits, in the
steps XLA writes for a TPU before it fuses (long_steps.py), so that fusion, layouts and placement see each step; the 64
rounds of a division are one node for each half of its result (long_division.py), which those count as its steps. What
only moves such integers, and nothing computes on, stays as it is: halves.py moves its halves."""

import operator

import torch
from torch._dynamo.utils import counters
from torch._inductor.fx_utils import get_fake
from torch.fx import map_arg

from pytorchsim.frontend.decomposition.gather_rows import PACK
from pytorchsim.frontend.inductor.long_division import LONG_DIVISION
from pytorchsim.frontend.inductor.long_steps import ONES, Step, Steps, halves, rounds

aten, CONVERT, IOTA = torch.ops.aten, torch.ops.prims.convert_element_type.default, torch.ops.prims.iota.default
HALF, LONG = torch.uint32, torch.int64

OPS = {"add": aten.add.Tensor, "sub": aten.sub.Tensor, "mul": aten.mul.Tensor, "shl": aten.bitwise_left_shift.Tensor,
       "shr": aten.bitwise_right_shift.Tensor, "or": aten.bitwise_or.Tensor, "and": aten.bitwise_and.Tensor,
       "xor": aten.bitwise_xor.Tensor, "eq": aten.eq.Tensor, "ne": aten.ne.Tensor, "lt": aten.lt.Tensor,
       "ge": aten.ge.Tensor, "gt": aten.gt.Tensor, "not": aten.logical_not.default, "select": aten.where.self}

SUMS = {aten.add.Tensor: Steps.add, aten.sub.Tensor: Steps.subtract, aten.mul.Tensor: Steps.multiply}
QUOTIENTS = (aten.div.Tensor_mode, aten.floor_divide.default)
REMAINDERS = {aten.remainder.Scalar: True, aten.remainder.Tensor: True,
              aten.fmod.Scalar: False, aten.fmod.Tensor: False}
COMPARISONS = {getattr(getattr(aten, name), kind): made for name, made in {
    "eq": lambda s, a, b: s.equal(a, b), "ne": lambda s, a, b: s.opposite(s.equal(a, b)),
    "lt": lambda s, a, b: s.less(a, b), "ge": lambda s, a, b: s.at_least(a, b),
    "gt": lambda s, a, b: s.less(b, a), "le": lambda s, a, b: s.at_least(b, a)}.items()
    for kind in ("Scalar", "Tensor")}
INT32 = torch.iinfo(torch.int32)
MOVES = (aten.view.default, aten._unsafe_view.default, aten.reshape.default, aten.unsqueeze.default, aten.squeeze.dim,
         aten.squeeze.dims, aten.expand.default, aten.permute.default, aten.transpose.int, aten.slice.Tensor,
         aten.select.int, aten.clone.default)


def split_int64(graph):
    """Rewrite each op of npu tensors that computes on 64-bit integers; how many."""
    computed = [n for n in graph.nodes if _computes(n)]
    if not computed:
        return 0
    split = _Split(graph, set(computed))
    for n in list(graph.nodes):
        split.take(n)
    split.join()
    counters["inductor"]["npu_split_int64"] += len(computed)
    return len(computed)


def _is_long(x):
    """Whether `x`, an argument of an op, is an npu tensor of 64-bit integers."""
    val = get_fake(x, None) if isinstance(x, torch.fx.Node) else None
    return isinstance(val, torch.Tensor) and val.dtype == LONG and val.is_npu


def _is_integer(x):
    """Whether `x`, an argument of an op, is an integer or a tensor of them, of no more than 64 bits with their sign."""
    val = get_fake(x, None) if isinstance(x, torch.fx.Node) else x
    return type(val) is int or isinstance(val, torch.Tensor) and val.dtype in (LONG, torch.int32, torch.bool)


def _computes(n):
    """Whether node `n` computes on 64-bit integers what long_steps.py has steps for."""
    if n.op != "call_function" or not any(map(_is_long, n.args[:2])) or not all(map(_is_integer, n.args[:2])):
        return False
    if n.target in QUOTIENTS:
        rounds = n.target is aten.floor_divide.default or n.kwargs.get("rounding_mode") in ("floor", "trunc")
        return rounds and type(n.args[1]) is int and n.args[1] != 0
    if n.target in REMAINDERS:
        return type(n.args[1]) is int and n.args[1] != 0
    if n.target is aten.clamp.default:
        return n.args[1:] == (INT32.min, INT32.max)
    return n.target in COMPARISONS or n.target is aten.neg.default or n.target in SUMS and not n.kwargs


class _Written(Steps):
    """The steps as the nodes `split`, a _Split, makes of them."""

    def __init__(self, split):
        super().__init__(split._emit)
        self.split = split

    def long_divide(self, x, divisor):
        if all(isinstance(half, int) for half in x):
            return super().long_divide(x, divisor)
        low, high = (half if isinstance(half, torch.fx.Node) else self.split._constant(half) for half in x)
        made = rounds(divisor, x[1] == 0)
        parts = [part if not isinstance(part, Step) else self.split.call(
            LONG_DIVISION, low, None if x[1] == 0 else high, divisor, i) for i, part in enumerate(made.results)]
        return tuple(parts[:2]), tuple(parts[2:])


class _Split:
    """The halves of a graph's 64-bit integers: made {node: (low, high)}, each a node or an int."""

    def __init__(self, graph, computed):
        self.graph, self.computed, self.made, self.known, self.copied = graph, computed, {}, {}, []
        self.steps, self.wanted = _Written(self), set()
        left = [x for n in computed for x in n.args[:2] if isinstance(x, torch.fx.Node)]
        while left:
            x = left.pop()
            if x not in self.wanted:
                self.wanted.add(x)
                if x.target in MOVES:
                    left.append(x.args[0])
                elif x.target is aten.where.self and _is_long(x):
                    left += x.args[1:]

    def call(self, target, *args, **kwargs):
        """A new node behind the last one made, in place of a part of the node at hand."""
        with self.graph.inserting_before(self.before):
            new = self.graph.call_function(target, args, kwargs)
        meta = {k: v for k, v in self.node.meta.items() if k != "val"}
        with get_fake(self.like, None).fake_mode:
            new.meta.update(meta, val=target(*map_arg(args, lambda x: x.meta["val"]), **kwargs))
        return new

    def _constant(self, value, dtype=HALF):
        """The node of a known half or truth, or a number of `dtype`, one for the graph, before all others."""
        dtype = torch.bool if type(value) is bool else dtype
        key = dtype, value
        if key not in self.known:
            before, self.before = self.before, next(n for n in self.graph.nodes if n.op != "placeholder")
            self.known[key] = self.call(aten.full.default, [], value, dtype=dtype,
                                        device=get_fake(self.like, None).device)
            self.before = before
        return self.known[key]

    def _emit(self, op, *operands):
        args = [x if isinstance(x, torch.fx.Node) else self._constant(x) for x in operands]
        return self.call(torch.ops.torchsim.multiply_high.default if op == "mulhi" else OPS[op], *args)

    def take(self, n):
        """Write the steps of node `n` if it computes on such integers, or its halves if something does on it."""
        self.node, self.before = n, n.next
        if n in self.computed:
            self.like = next(filter(_is_long, n.args[:2]))
            made = self._compute(n, *(self.halves(x) for x in n.args[:2]))
            if isinstance(made, tuple):
                self.made[n] = made
                return
            made = self._in_shape(made, n)
            n.replace_all_uses_with(made)
        elif n in self.wanted and isinstance(get_fake(n, None), torch.Tensor):
            self.like = n
            self.made[n] = self._halves_of(n)
            if self.made[n] is None:
                both = self.call(torch.ops.torchsim.halves.default, n)
                self.made[n] = tuple(self._part(both, i) for i in (0, 1))
                self.copied.append(n)

    def _part(self, both, i):
        """Half `i` of the two results of node `both`."""
        with self.graph.inserting_before(self.before):
            new = self.graph.call_function(operator.getitem, (both, i))
        new.meta.update({k: v for k, v in both.meta.items() if k != "val"}, val=both.meta["val"][i])
        return new

    def halves(self, x):
        return halves(x) if type(x) is int else self.made[x]

    def _compute(self, n, a, b=None):
        """The halves of what node `n` computes of `a` and `b`, or the truth a comparison is."""
        steps, target = self.steps, n.target
        if target in COMPARISONS:
            return COMPARISONS[target](steps, a, b)
        if target is aten.neg.default:
            return steps.negate(a)
        if target is aten.clamp.default:
            return steps.saturate(a)
        if target in SUMS:
            return SUMS[target](steps, a, b)
        if target in QUOTIENTS:
            return steps.quotient(a, n.args[1], n.kwargs.get("rounding_mode", "floor") == "floor")
        return steps.remainder(a, n.args[1], REMAINDERS[target])

    def _halves_of(self, n):
        """The halves of node `n`, which computes nothing on such integers; None where they are cut from its result."""
        val, x = get_fake(n, None), n.args[0] if n.args else None
        if val.dtype != LONG:
            return self._widened(n, val.dtype)
        if n.target is CONVERT and _is_integer(x):
            return self._widened(x, get_fake(x, None).dtype)
        if n.target is aten.full.default and type(n.args[1]) is int:
            return halves(n.args[1])
        if n.target is IOTA and n.kwargs["start"] >= 0 and n.kwargs["step"] > 0 and (
                n.kwargs["start"] + x * n.kwargs["step"] <= ONES):
            return self.call(IOTA, x, **{**n.kwargs, "dtype": HALF}), 0
        if n.target in MOVES:
            return tuple(part if type(part) is int else self.call(n.target, part, *n.args[1:], **n.kwargs)
                         for part in self._in_shapes(x))
        if n.target is aten.where.self:
            return self.steps.choose(n.args[0], *(self.made[x] for x in n.args[1:]))
        return None

    def _widened(self, x, dtype):
        """The halves of `x`, truths or 32-bit integers, whose high half repeats the sign, a shift to XLA."""
        low = self.call(CONVERT, x, HALF)
        if dtype == torch.bool:
            return low, 0
        sign = self.call(OPS["shr"], x, self._constant(31, torch.int32))
        return low, self.call(CONVERT, sign, HALF)

    def _in_shapes(self, n):
        """The halves of node `n`, each that is no int in its shape."""
        return tuple(part if type(part) is int else self._in_shape(part, n) for part in self.made[n])

    def _in_shape(self, part, n):
        """`part` of what `n` computes, maybe made of smaller operands, in the shape of `n`; a known one as a tensor."""
        shape = list(get_fake(n, None).shape)
        if not isinstance(part, torch.fx.Node):
            return self.call(aten.full.default, shape, part, dtype=torch.bool if type(part) is bool else HALF,
                             device=get_fake(n, None).device)
        return part if list(part.meta["val"].shape) == shape else self.call(aten.expand.default, part, shape)

    def join(self):
        """Have what moves or converts a number made in halves read them, and what takes 32 bits of it the low one."""
        for n in self.made:
            if n in self.copied or not _is_long(n):
                continue
            users = [x for x in n.users if x not in self.computed and not (x in self.made and x not in self.copied)]
            if not users:
                continue
            self.node, self.like = n, n
            last = [part for part in self.made[n] if isinstance(part, torch.fx.Node)]
            order = {x: i for i, x in enumerate(self.graph.nodes)}
            self.before = max([n, *last], key=order.get).next
            narrow = [x for x in users
                      if x.target in (CONVERT, PACK) and get_fake(x, None).dtype in (torch.int32, HALF)]
            if narrow:
                low = self.call(CONVERT, self._in_shape(self.made[n][0], n), torch.int32)
            for user in narrow:
                user.replace_input_with(n, low)
                users.remove(user)
            if not users:
                continue
            whole = self.call(torch.ops.torchsim.joined.default, *(self._in_shape(part, n) for part in self.made[n]))
            for user in users:
                user.replace_input_with(n, whole)
