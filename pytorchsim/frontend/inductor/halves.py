"""64-bit integers in two buffers of 32 bits, as XLA holds them for a TPU, which has none: what a loop makes of such
elements is written as their low and high halves, and a loop that reads them computes on the 64-bit number, but one
that only moves them moves each half by itself. Any other op's 64-bit tensors, and a graph's results, stay whole."""

import contextlib
import dataclasses
import functools
from contextvars import ContextVar

import sympy
import torch
from torch._inductor import ir
from torch._inductor.ops_handler import WrapperHandler
from torch._inductor.virtualized import OpsValue, V, ops

HALF = torch.uint32

_lib = torch.library.Library("torchsim", "FRAGMENT")
_lib.define("halves(Tensor self) -> (Tensor, Tensor)", tags=torch.Tag.pt2_compliant_tag)
_lib.define("joined(Tensor low, Tensor high) -> Tensor", tags=torch.Tag.pt2_compliant_tag)
_lib.define("multiply_high(Tensor a, Tensor b) -> Tensor", tags=[torch.Tag.pt2_compliant_tag, torch.Tag.pointwise])
torch.library.impl("torchsim::multiply_high", "CompositeExplicitAutograd", lib=_lib)(
    lambda a, b: (a.to(torch.int64) * b.to(torch.int64) >> 32).to(HALF))
torch.library.register_fake("torchsim::multiply_high", lib=_lib)(lambda a, b: torch.add(a, b))
torch.library.impl("torchsim::halves", "CompositeExplicitAutograd", lib=_lib)(
    lambda x: (x.to(HALF), (x >> 32).to(HALF)))
torch.library.impl("torchsim::joined", "CompositeExplicitAutograd", lib=_lib)(
    lambda low, high: (high.to(torch.int64) << 32) | low.to(torch.int64))
torch.library.register_fake("torchsim::halves", lib=_lib)(
    lambda x: (torch.empty_like(x, dtype=HALF), torch.empty_like(x, dtype=HALF)))
torch.library.register_fake("torchsim::joined", lib=_lib)(lambda low, high: torch.empty_like(low, dtype=torch.int64))

HALVES, JOINED = torch.ops.torchsim.halves.default, torch.ops.torchsim.joined.default
MULTIPLY_HIGH = torch.ops.torchsim.multiply_high.default

_WHOLE = ContextVar("npu_whole_integers", default=False)


class Joined(ir.Pointwise):
    """The 64-bit elements of two buffers of 32 bits, put together in each kernel that reads them."""


class Long:
    """A 64-bit integer of a loop body: what emits its low half, its high one and the number, each once if asked."""

    def __init__(self, low, high, whole):
        self.low, self.high, self.whole = map(functools.cache, (low, high, whole))


class Halves(WrapperHandler):
    """The ops of a loop body in which a selection, a constant, a loop's place and a conversion to 32 bits take a Long
    half by half, and every other op the whole number."""

    def _default(self, name, args, kwargs):
        whole = lambda x: x.whole() if isinstance(x, Long) else x
        return getattr(self._inner, name)(*map(whole, args), **{key: whole(x) for key, x in kwargs.items()})

    def split(self, number):
        """The Long of a 64-bit number the body computed."""
        if isinstance(number, Long):
            return number
        inner = self._inner
        return Long(lambda: inner.to_dtype(number, HALF), lambda: inner.to_dtype(
            inner.bitwise_right_shift(number, inner.constant(32, torch.int64)), HALF), lambda: number)

    def constant(self, value, dtype):
        inner = self._inner
        if dtype != torch.int64 or not isinstance(value, int):
            return inner.constant(value, dtype)
        return Long(lambda: inner.constant(value & 0xFFFFFFFF, HALF),
                    lambda: inner.constant(value >> 32 & 0xFFFFFFFF, HALF), lambda: inner.constant(value, dtype))

    def index_expr(self, expr, dtype):
        inner = self._inner
        if dtype != torch.int64 or not isinstance(expr, sympy.Symbol):
            return inner.index_expr(expr, dtype)
        return Long(lambda: inner.index_expr(expr, HALF), lambda: inner.constant(0, HALF),
                    lambda: inner.index_expr(expr, dtype))

    def where(self, condition, a, b):
        inner = self._inner
        if not isinstance(a, Long) and not isinstance(b, Long):
            return inner.where(condition, a, b)
        a, b = self.split(a), self.split(b)
        return Long(*(lambda part=part: inner.where(condition, getattr(a, part)(), getattr(b, part)())
                      for part in ("low", "high", "whole")))

    def to_dtype(self, x, dtype, *args, **kwargs):
        if isinstance(x, Long) and dtype in (torch.int32, HALF):
            return x.low() if dtype == HALF else self._inner.to_dtype(x.low(), dtype)
        return self._default("to_dtype", (x, dtype, *args), kwargs)


@contextlib.contextmanager
def by_halves():
    """Trace loop bodies with Halves."""
    handler = V.ops
    if isinstance(handler, Halves):
        yield handler
        return
    with V.set_ops_handler(Halves(handler)):
        yield V.ops


@contextlib.contextmanager
def _held(whole):
    """Give each 64-bit tensor that gets a buffer one of 64-bit integers where `whole`, else two."""
    token = _WHOLE.set(whole)
    try:
        yield
    finally:
        _WHOLE.reset(token)


def _plain(value):
    return value.value if isinstance(value, OpsValue) else value


def widen(load):
    """The body of a conversion of the 32-bit integers `load` gives to 64 bits: the high half is the sign's."""
    def body(index):
        x = load(index)
        if not isinstance(V.ops, Halves):
            return ops.to_dtype(x, torch.int64)
        inner, x = V.ops._inner, _plain(x)
        sign = lambda: inner.bitwise_right_shift(x, inner.constant(31, torch.int32))
        return OpsValue(Long(lambda: inner.to_dtype(x, HALF), lambda: inner.to_dtype(sign(), HALF),
                             lambda: inner.to_dtype(x, torch.int64)))
    return body


def join(low, high, like):
    """The Joined of two tensors of halves, with the sizes of the loop `like`."""
    load_low, load_high = low.make_loader(), high.make_loader()

    def whole(index):
        upper, lower = (ops.to_dtype(load(index), torch.int64) for load in (load_high, load_low))
        return ops.bitwise_or(ops.bitwise_left_shift(upper, ops.constant(32, torch.int64)), lower)

    def body(index):
        if not isinstance(V.ops, Halves):
            return whole(index)
        inner = V.ops._inner

        def outside(load):
            with V.set_ops_handler(inner):
                return _plain(load(index))
        return OpsValue(Long(*(lambda load=load: outside(load) for load in (load_low, load_high, whole))))

    made = Joined(device=like.get_device(), dtype=torch.int64, inner_fn=body, ranges=like.get_size())
    made._post_init_setattr("origin_node", like.get_origin_node())
    made._post_init_setattr("halves", (low, high))
    return made


def joined(low, high):
    """The 64-bit integers of two tensors of halves, as what reads them sees them."""
    return ir.TensorBox.create(join(low, high, low))


def buffers(box):
    """The tensors that hold the realized TensorBox `box`: its two halves, or itself."""
    made = box.data.data if isinstance(box.data, ir.StorageBox) else None
    return made.halves if isinstance(made, Joined) else (box,)


def _seen(x):
    """The buffers of the halves that the TensorBox `x` shows, seen as it sees them, or None."""
    views, box = [], x.data
    while isinstance(box, ir.BaseView) and not isinstance(box, ir.DtypeView):
        views.append(box)
        box = box.data
    if not isinstance(box, ir.StorageBox) or not isinstance(box.data, Joined):
        return None
    out = [half.data for half in box.data.halves]
    for view in reversed(views):
        out = [dataclasses.replace(view, data=half) for half in out]
    return tuple(map(ir.TensorBox, out))


def parts(x):
    """The low and the high half of the TensorBox `x` of 64-bit integers: those it shows, else two loops, which each
    reader computes or a buffer holds as any other loop."""
    return _seen(x) or loops(x)


def loops(x, kinds=(ir.Pointwise, ir.Pointwise)):
    """The low and the high half of the elements of `x`, 64-bit integers: two loops, of `kinds`, with no buffer yet."""
    load = x.make_loader()

    def made(kind, part):
        def body(index):
            with by_halves() as handler:
                return OpsValue(getattr(handler.split(_plain(load(index))), part)())
        return kind.create(device=x.get_device(), dtype=HALF, inner_fn=body, ranges=x.get_size(),
                           origin_node=x.get_origin_node() or V.graph.current_node, traceback=x.get_traceback())
    return tuple(map(made, kinds, ("low", "high")))


def _stored(made):
    """The two loops `made` of the halves of one value, the low one first, in buffers that name its node and the half."""
    for half, is_upper in zip(made, (False, True)):
        maker = half.data.data.get_origin_node()
        half.realize()
        half.data.data.made_for = maker, None
        half.data.data.is_upper = is_upper
    return made


def value_of(buffer):
    """The node whose 64-bit integers `buffer` holds a half of, or None."""
    if buffer.get_dtype() != HALF:
        return None
    return getattr(buffer, "made_for", (None,))[0] or buffer.get_origin_node()


def of_one_value(a, b):
    """Whether buffers `a` and `b` hold the two halves of one value."""
    return a.get_dtype() == b.get_dtype() == HALF and (
        a.get_origin_node() is b.get_origin_node() or value_of(a) is value_of(b))


def store_halves(box, kinds=None):
    """Write the loop in the StorageBox `box` as two buffers, loops of `kinds` or its own, which it then joins."""
    box.data = join(*_stored(loops(box.data, kinds or (type(box.data),) * 2)), box.data)


def _is_split(box):
    """Whether the StorageBox `box` holds a loop over 64-bit integers on npu that is stored as halves."""
    made = box.data
    return (isinstance(made, ir.Pointwise) and not isinstance(made, ir.Scatter) and made.get_dtype() == torch.int64
            and ir.get_device_type(made) == "npu" and not _WHOLE.get()
            and not any(user.op == "output" for user in V.graph.current_node.users))


def _install_multiply_high():
    """Lower torchsim.multiply_high, the high 32 bits of the product of two halves, to Triton's tl.umulhi."""
    from torch._inductor import ops_handler
    from torch._inductor.codegen.triton import TritonOverrides
    from torch._inductor.dtype_propagation import DtypePropagationOpsHandler
    from torch._inductor.lowering import lowerings, make_pointwise, register_lowering

    ops_handler.OpsHandler.multiply_high = lambda self, a, b: NotImplemented
    ops_handler.DefaultHandler.multiply_high = ops_handler.DefaultHandler._call_default("multiply_high")
    DtypePropagationOpsHandler.multiply_high = lambda self, a, b: HALF
    TritonOverrides.multiply_high = staticmethod(lambda a, b: f"tl.umulhi({a}, {b})")
    if MULTIPLY_HIGH not in lowerings:
        register_lowering(MULTIPLY_HIGH, broadcast=True, type_promotion_kind=None)(
            lambda a, b: make_pointwise(lambda x, y: ops.multiply_high(x, y))(a, b))


def install(moves):
    """Store loops as halves where Inductor gives them a buffer, but what an op that `moves` does not name asks for."""
    from torch._inductor.graph import GraphLowering
    from torch._inductor.lowering import lowerings

    lowerings[HALVES], lowerings[JOINED] = parts, joined
    _install_multiply_high()
    strides = ir.ExternKernel.require_strides.__func__
    realize, call, output = ir.StorageBox.realize, GraphLowering.call_function, GraphLowering.output

    def realize_halves(self):
        if not _is_split(self):
            return realize(self)
        if not isinstance(self.data, Joined):
            store_halves(self)

    def whole(upstream):
        def call_whole(*args, **kwargs):
            with _held(whole=True):
                return upstream(*args, **kwargs)
        return call_whole

    def require_strides(cls, x, *args, **kwargs):
        """Upstream's, for each half."""
        made = _seen(x) if isinstance(x, ir.TensorBox) else None
        if made is None:
            return strides(cls, x, *args, **kwargs)
        laid = tuple(strides(cls, half, *args, **kwargs) for half in made)
        return x if all(a is b for a, b in zip(made, laid)) else joined(*laid)

    def call_function(self, target, args, kwargs):
        with contextlib.nullcontext() if moves(target) else _held(whole=True):
            return call(self, target, args, kwargs)

    def traced(store):
        def store_halves_read(self, *args, **kwargs):
            """Upstream's, with the halves a body does not use not read."""
            if ir.get_device_type(self) != "npu":
                return store(self, *args, **kwargs)
            with by_halves():
                return store(self, *args, **kwargs)
        return store_halves_read

    ir.StorageBox.realize, ir.ExternKernel.require_strides = realize_halves, classmethod(require_strides)
    for name in ("realize_input", "copy_input"):
        setattr(ir.ExternKernel, name, staticmethod(whole(getattr(ir.ExternKernel, name))))
    ir.MutationLayoutSHOULDREMOVE.realize_into = staticmethod(whole(ir.MutationLayoutSHOULDREMOVE.realize_into))
    GraphLowering.call_function, GraphLowering.output = call_function, whole(output)
    for loop, name in ((ir.Pointwise, "store_output"), (ir.Scatter, "store_output"), (ir.Reduction, "store_reduction")):
        setattr(loop, name, traced(getattr(loop, name)))
