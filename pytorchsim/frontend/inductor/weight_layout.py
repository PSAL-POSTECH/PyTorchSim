"""An inference graph's convolution weights laid out once, before it runs, in the order their kernel reads them: copied
at the first call and again only where a weight changed. A GraphModule's meta names them: META, {the input's index: its
stride order}, read as laid_out(input, order); and what folded convolutions read, FOLDED (fold.fold_convolutions)."""

import torch
from torch.utils.weak import WeakIdKeyDictionary

from pytorchsim import config
from pytorchsim.frontend.inductor.fold import fold_convolutions
from pytorchsim.frontend.inductor.templates.common import is_npu

logger = config.setup_logger()

META, FOLDED = "npu_weight_stride_orders", "npu_folded_inputs"

OUTPUTS_LAST = (0, 1, 3, 2)

_COPIES = WeakIdKeyDictionary()


def install():
    """Compile an inference graph over its weights laid out so: Inductor hands no hook a graph's inputs."""
    from torch._inductor import compile_fx
    upstream = compile_fx._compile_fx_inner

    def _compile_fx_inner(gm, example_inputs, *args, **kwargs):
        """Inductor's, the weights _get_weights names in their orders among `example_inputs`, and the folded copies."""
        if kwargs.get("is_inference"):
            example_inputs = list(example_inputs)
            gm.meta[FOLDED] = fold_convolutions(gm, example_inputs)
            gm.meta[META] = _get_weights(gm, example_inputs, kwargs.get("static_input_idxs") or ())
            for i, order in gm.meta[META].items():
                example_inputs[i] = _turned(example_inputs[i], order)
        return upstream(gm, example_inputs, *args, **kwargs)

    compile_fx._compile_fx_inner = _compile_fx_inner


def laid_out(weight, order):
    """`weight` dense in Inductor's stride order `order`: itself where it is, else the copy an earlier call made while
    the two are equal, else a new one. A write through .data leaves a tensor's version, so the values are compared."""
    if weight.permute(_axes(order)).is_contiguous():
        return weight
    copy = _COPIES.get(weight)
    if copy is None or not copy.permute(_axes(order)).is_contiguous() or not torch.equal(copy, weight):
        copy = _COPIES[weight] = _turned(weight.detach(), order)
        logger.info("[weight_layout] a weight of %s copied in stride order %s, outside the simulated time",
                    list(weight.shape), order)
    return copy


def _axes(order):
    """The axes of a tensor of stride order `order`, outermost in memory first."""
    return sorted(range(len(order)), key=order.__getitem__, reverse=True)


def _turned(weight, order):
    """A dense copy of `weight` in stride order `order`."""
    axes = _axes(order)
    return weight.permute(axes).contiguous().permute([axes.index(d) for d in range(len(axes))])


def _get_weights(gm, example_inputs, static):
    """{index: stride order} of the static npu inputs `gm` reads as the weights of convolutions alone, all in that
    order, in a graph Inductor lays out channels last."""
    from torch._inductor.graph import GraphLowering
    inputs, found = gm.graph.find_nodes(op="placeholder"), {}
    for i in static:
        weight, orders = example_inputs[i], {_order(inputs[i], user) for user in inputs[i].users}
        if isinstance(weight, torch.Tensor) and is_npu(weight) and len(orders) == 1:
            order, = orders
            if order is not None and len(order) == weight.dim():
                found[i] = order
    return found if found and GraphLowering.decide_layout_opt(gm, is_inference=True) else {}


def _order(node, user):
    """The stride order `user` reads `node` in where it is a convolution of these weights: npu's template a dot's right
    operand, its rows one after another, Inductor's channels last; None for any other reader."""
    from torch._inductor.ir import NHWC_STRIDE_ORDER
    if (user.op != "call_function" or user.target is not torch.ops.aten.convolution.default
            or user.all_input_nodes.count(node) != 1 or user.args[1] is not node or user.args[6]):
        return None
    return OUTPUTS_LAST if user.args[8] == 1 else tuple(NHWC_STRIDE_ORDER)
