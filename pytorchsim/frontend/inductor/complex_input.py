"""A graph's complex inputs lowered as two real planes, the real one, then the imaginary one, as a TPU holds them: a
placeholder complex_to_real marks (meta META, the order of its dimensions in memory) is a buffer of the real dtype and
size [2, *shape], which the wrapper makes of the argument (planes)."""

import sympy
import torch
from torch.utils._sympy.functions import FloorDiv
from torch.utils.weak import WeakIdKeyDictionary

from pytorchsim import config

logger = config.setup_logger()

META = "npu_complex_planes"

PAD = 128
"""The second plane starts at the next multiple of PAD elements behind the first."""

_COPIES = WeakIdKeyDictionary()


def install():
    """Give a marked placeholder's buffer the planes' layout: Inductor reads its example input, not the node's value."""
    from torch._inductor.graph import GraphLowering
    from torch._inductor.ir import FixedLayout

    upstream = GraphLowering.placeholder
    if getattr(upstream, "_npu_complex_planes", False):
        return

    def placeholder(self, target, args, kwargs):
        """Inductor's, a marked input's buffer being what planes returns for it."""
        x = upstream(self, target, args, kwargs)
        order = self.current_node.meta.get(META)
        if order is not None:
            buffer = x.data.data
            layout = buffer.layout
            strides = [sympy.sympify(s) for s in _get_strides(layout.size, order)]
            buffer.layout = FixedLayout(
                layout.device, layout.dtype.to_real(), [sympy.Integer(2), *layout.size], strides)
            self.graph_input_storage_offsets[buffer.get_name()] = sympy.Integer(0)
            buffer.holds_planes = True
        return x

    placeholder._npu_complex_planes = True
    GraphLowering.placeholder = placeholder


def holds_planes(buffer):
    """Whether `buffer` is a complex input, held as its two planes."""
    return getattr(buffer, "holds_planes", False)


def mark(node):
    """Make the complex placeholder `node` stand for its planes."""
    from torch._inductor.virtualized import V

    val = node.meta["val"]
    order = _get_order([_hint(s) for s in val.shape], [_hint(s) for s in val.stride()])
    with V.fake_mode:
        node.meta["val"] = torch.empty_strided(
            [2, *val.shape], _get_strides(val.shape, order), dtype=val.dtype.to_real(), device=val.device)
    node.meta[META] = order


def planes(x, order):
    """The values of the complex `x` as its planes, each dense in `order`: the copy an earlier call made of this tensor
    while it holds these values, else a new one."""
    values = torch.view_as_real(x.detach().resolve_conj())
    strides = _get_strides(x.shape, order)
    copy = _COPIES.get(x)
    if copy is None or list(copy.stride()) != strides or not torch.equal(copy.movedim(0, -1), values):
        copy = _COPIES[x] = torch.empty_strided((2, *x.shape), strides, dtype=values.dtype, device=x.device)
        copy.movedim(0, -1).copy_(values)
        logger.info("[complex_input] a complex input of %s copied as planes, outside the simulated time",
                    list(x.shape))
    return copy


def _hint(size):
    """The example's value of a size or stride."""
    return size.node.hint if isinstance(size, torch.SymInt) else size


def _get_order(sizes, strides):
    """The dimensions in the order a tensor's memory has them, innermost first; one of size 1 or stride 0, which has no
    place of its own, just outside the next dimension."""
    order = sorted((d for d in range(len(sizes)) if sizes[d] > 1 and strides[d]), key=lambda d: (strides[d], -d))
    for d in reversed(range(len(sizes))):
        if d not in order:
            order.insert(order.index(d + 1) + 1 if d + 1 < len(sizes) else 0, d)
    return order


def _get_strides(sizes, order):
    """The strides of [2, *sizes] with each plane dense in `order`: the planes' distance, then the dimensions'."""
    strides, count = [0] * len(sizes), 1
    for d in order:
        strides[d], count = count, count * sizes[d]
    rounded = count + PAD - 1
    pads = FloorDiv(rounded, PAD) if isinstance(rounded, sympy.Basic) else rounded // PAD
    return [pads * PAD, *strides]
