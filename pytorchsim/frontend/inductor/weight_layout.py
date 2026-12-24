"""An inference graph's convolution weights laid out once, before it runs: its wrapper makes each copy at the first
call and again only where the weight changed, where Inductor turns a contiguous weight at every call. A GraphModule's
meta names them: META the inputs read as channels_last(input), COLUMNS {input: columns' arguments}."""

import torch
from torch.utils.weak import WeakIdKeyDictionary

from pytorchsim import config
from pytorchsim.frontend.inductor.templates.common import is_npu

logger = config.setup_logger()

META = "npu_channels_last_inputs"

COLUMNS = "npu_conv_columns_inputs"

_COPIES = WeakIdKeyDictionary()


def install():
    """Compile an inference graph over its channels-last weights: Inductor hands no hook a graph's inputs."""
    from torch._inductor import compile_fx

    from pytorchsim.frontend.inductor.templates import conv_columns
    upstream = compile_fx._compile_fx_inner

    def _compile_fx_inner(gm, example_inputs, *args, **kwargs):
        """Inductor's, the weights _get_weights names channels last among `example_inputs`."""
        if kwargs.get("is_inference"):
            example_inputs = list(example_inputs)
            gm.meta[META] = _get_weights(gm, example_inputs, kwargs.get("static_input_idxs") or ())
            gm.meta[COLUMNS] = _rewrite_columns(gm, gm.meta[META])
            for i in gm.meta[META]:
                example_inputs[i] = example_inputs[i].contiguous(memory_format=torch.channels_last)
            for i, how in gm.meta[COLUMNS].items():
                example_inputs[i] = conv_columns.laid_out(example_inputs[i], *how)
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


def columns(weight, stride_w, count):
    """`weight` as conv_columns.laid_out gives it, made again only where the weight changed."""
    from pytorchsim.frontend.inductor.templates import conv_columns
    kept = _COPIES.get(weight)
    if not isinstance(kept, tuple) or not torch.equal(kept[0], weight):
        rows = conv_columns.laid_out(weight.detach().cpu(), stride_w, count)
        kept = _COPIES[weight] = weight.detach().clone(), rows.to(weight.device)
        logger.info("[weight_layout] a weight of %s laid out for %d columns a row, outside the simulated time",
                    list(weight.shape), count)
    return kept[1]


def _rewrite_columns(gm, weights):
    """Each convolution of `gm` whose weights are the input `weights` names, for it alone, that conv_columns takes as a
    torchsim.conv_columns, its input taken off `weights`; {input: columns' arguments}."""
    from pytorchsim.frontend.inductor.templates import conv_columns
    inputs, how = gm.graph.find_nodes(op="placeholder"), {}
    for i in list(weights):
        conv, *others = inputs[i].users
        x, _, bias, stride, padding, *rest = conv.args
        count = 0 if others else conv_columns.columns_of(x.meta["val"], inputs[i].meta["val"], bias, stride, padding,
                                                         *rest)
        if not count:
            continue
        val = inputs[i].meta["val"]
        with gm.graph.inserting_before(conv):
            new = gm.graph.call_function(torch.ops.torchsim.conv_columns.default, (
                x, inputs[i], list(val.shape[2:]), list(stride), list(padding), count))
        new.meta = dict(conv.meta)
        conv.replace_all_uses_with(new)
        gm.graph.erase_node(conv)
        with val.fake_mode:
            inputs[i].meta["val"] = conv_columns.laid_out(val, stride[1], count)
        inputs[i].meta.pop("tensor_meta", None)
        weights.remove(i)
        how[i] = (stride[1], count)
    if how:
        gm.recompile()
    return how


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
