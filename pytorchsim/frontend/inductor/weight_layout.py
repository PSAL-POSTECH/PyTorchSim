"""An inference graph's convolution weights laid out once, before it runs: its wrapper makes each copy at the first
call and again only where the weight changed, where Inductor turns a contiguous weight at every call. A GraphModule's
meta names them: META, the inputs read as channels_last(input)."""

import torch
from torch.utils.weak import WeakIdKeyDictionary

from pytorchsim import config
from pytorchsim.frontend.inductor.templates.common import is_npu

logger = config.setup_logger()

META = "npu_channels_last_inputs"

_COPIES = WeakIdKeyDictionary()


def install():
    """Compile an inference graph over its channels-last weights: Inductor hands no hook a graph's inputs."""
    from torch._inductor import compile_fx
    upstream = compile_fx._compile_fx_inner

    def _compile_fx_inner(gm, example_inputs, *args, **kwargs):
        """Inductor's, the weights _get_weights names channels last among `example_inputs`."""
        if kwargs.get("is_inference"):
            example_inputs = list(example_inputs)
            gm.meta[META] = _get_weights(gm, example_inputs, kwargs.get("static_input_idxs") or ())
            for i in gm.meta[META]:
                example_inputs[i] = example_inputs[i].contiguous(memory_format=torch.channels_last)
        return upstream(gm, example_inputs, *args, **kwargs)

    compile_fx._compile_fx_inner = _compile_fx_inner


def channels_last(weight):
    """`weight` in channels last: itself where it is, else the copy an earlier call made while the two are equal, else
    a new one. A write through .data leaves a tensor's version as it was, so the values are what is compared."""
    if weight.is_contiguous(memory_format=torch.channels_last):
        return weight
    copy = _COPIES.get(weight)
    if copy is None or not torch.equal(copy, weight):
        copy = _COPIES[weight] = weight.detach().contiguous(memory_format=torch.channels_last)
        logger.info("[weight_layout] a weight of %s copied channels last, outside the simulated time",
                    list(weight.shape))
    return copy


def _get_weights(gm, example_inputs, static):
    """The indices of the static npu inputs `gm` reads as the weights of convolutions alone, none of a single pixel,
    in a graph Inductor lays out channels last."""
    from torch._inductor.graph import GraphLowering
    inputs = gm.graph.find_nodes(op="placeholder")
    found = [i for i in static if isinstance(example_inputs[i], torch.Tensor) and is_npu(example_inputs[i])
             and example_inputs[i].dim() == 4 and tuple(example_inputs[i].shape[2:]) != (1, 1)
             and inputs[i].users and all(_is_weight(inputs[i], user) for user in inputs[i].users)]
    return found if found and GraphLowering.decide_layout_opt(gm, is_inference=True) else []


def _is_weight(node, user):
    """Whether `user` is a convolution that reads `node` as its weights alone."""
    return (user.op == "call_function" and user.target is torch.ops.aten.convolution.default
            and user.all_input_nodes.count(node) == 1 and user.args[1] is node and not user.args[6])
