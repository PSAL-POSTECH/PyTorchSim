"""Where Inductor meets the npu's own templates: a channels-last conv2d, a conv of few channels, a max pool."""

import torch

from pytorchsim.frontend.inductor.templates.common import is_npu, with_spec


def install():
    """Offer each, keep a conv's output channels last, and give templates' epilogues their loads (epilogue_loads)."""
    from pytorchsim.frontend.inductor.templates import epilogue_loads

    _offer_channels_last_conv2d()
    _keep_conv_output_channels_last()
    _offer_max_pool2d()
    _offer_conv_columns()
    epilogue_loads.install()


def _offer_channels_last_conv2d():
    """A conv2d on npu takes conv_channels_last's choices where it has a tile, elsewhere Inductor's template's."""
    from torch._inductor.ir import Buffer, MutableBox
    from torch._inductor.kernel import conv as conv_kernel
    from torch._inductor.lowering import aten, lowerings as L

    from pytorchsim.frontend.inductor.templates import conv_channels_last

    upstream = conv_kernel.conv2d_template.maybe_append_choice
    upstream_layout, upstream_convolution = conv_kernel.conv_layout, conv_kernel.convolution
    template = conv_channels_last.conv_channels_last_template
    append = with_spec(template, template.maybe_append_choice)

    def maybe_append_choice(choices, *, input_nodes, layout, **kwargs):
        if is_npu(layout) and conv_channels_last.append_choices(choices, append, input_nodes=input_nodes,
                                                              layout=layout, **kwargs):
            return None
        return upstream(choices, input_nodes=input_nodes, layout=layout, **kwargs)

    def conv_layout(x, weight, bias, *args, **kwargs):
        layout = upstream_layout(x, weight, bias, *args, **kwargs)
        return conv_channels_last.output_layout(x, weight, layout, *args, **kwargs) if is_npu(layout) else layout

    def convolution(*args, **kwargs):
        out = upstream_convolution(*args, **kwargs)
        node = out
        while isinstance(node, MutableBox):
            node = node.data
        if isinstance(node, Buffer) and isinstance(node.layout, conv_channels_last.ChannelsLastLayout):
            return L[aten.permute](out, [0, 3, 1, 2])
        return out

    conv_kernel.conv2d_template.maybe_append_choice = maybe_append_choice
    conv_kernel.conv_layout, conv_kernel.convolution = conv_layout, convolution
    L.update({op: convolution for op in (aten.convolution, aten.convolution.default) if op in L})


def _offer_conv_columns():
    """The conv2d weight_layout names torchsim.conv_columns, by its template."""
    from torch._inductor.lowering import register_lowering

    from pytorchsim.frontend.inductor.templates import conv_columns

    template = conv_columns.conv_columns_template
    append = with_spec(template, template.maybe_append_choice)
    register_lowering(torch.ops.torchsim.conv_columns.default, type_promotion_kind=None)(
        lambda *args: conv_columns.lower(append, *args))


def _keep_conv_output_channels_last():
    """A conv's output on npu is channels last where its input or weights are, as on CUDA: PyTorch's rule answers
    contiguous for a backend it does not know."""
    upstream = torch._C._conv_determine_backend_memory_format

    def memory_format(x, weight, backend):
        if backend == torch._C._ConvBackend.Overrideable and x.dim() == 4 and any(
                t.is_contiguous(memory_format=torch.channels_last) and not t.is_contiguous() for t in (x, weight)):
            return torch.channels_last
        return upstream(x, weight, backend)

    torch._C._conv_determine_backend_memory_format = memory_format


def _offer_max_pool2d():
    """A max_pool2d on npu is max_pool's template where it has a tile and nobody reads the indices, elsewhere Inductor's
    loops: both ops a pool reaches the lowering as, its window up to 25 taps or over."""
    from torch._inductor.lowering import aten, lowerings as L, prims

    from pytorchsim.frontend.inductor.templates import max_pool

    template = max_pool.max_pool_template
    append = with_spec(template, template.maybe_append_choice)

    def lowering(upstream):
        def max_pool2d(x, *args, **kwargs):
            pooled = max_pool.lower(append, x, *args, **kwargs) if is_npu(x.get_device()) else None
            return upstream(x, *args, **kwargs) if pooled is None else (pooled, None)
        return max_pool2d

    for op in (aten.max_pool2d_with_indices, prims._low_memory_max_pool_with_offsets):
        L.update({o: lowering(L[o]) for o in (op, op.default) if o in L})
