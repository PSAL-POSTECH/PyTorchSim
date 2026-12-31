"""Where Inductor meets the npu's own templates: a channels-last conv2d and a max pool."""

import torch

from pytorchsim.frontend.inductor.templates.common import is_npu, with_spec


def install():
    """Offer each and keep a conv's output channels last."""
    _offer_conv2d()
    _keep_conv_output_channels_last()
    _offer_max_pool2d()


def _offer_conv2d():
    """A conv2d on npu is conv_channels_last's template where it has a tile, elsewhere Inductor's lowering, which reads
    the weights channels last and no other way."""
    from torch._inductor.lowering import aten, lowerings as L

    from pytorchsim.frontend.inductor.templates import conv_channels_last

    template = conv_channels_last.conv_channels_last_template
    append = with_spec(template, template.maybe_append_choice)

    def lowering(upstream):
        def convolution(x, weight, bias, *args):
            if not is_npu(x.get_device()):
                return upstream(x, weight, bias, *args)
            out = conv_channels_last.lower(append, x, weight, *args)
            if out is None:
                return upstream(x, weight, bias, *args)
            return out if bias is None else L[aten.add](out, L[aten.view](bias, [out.get_size()[1], 1, 1]))
        return convolution

    L.update({op: lowering(L[op]) for op in (aten.convolution, aten.convolution.default) if op in L})


def _keep_conv_output_channels_last():
    """A conv's output on npu is channels last where its input or weights are, as on CUDA: PyTorch's rule answers
    contiguous for a backend it does not know, Overrideable. The tensors are asked for no device: a fake one's is meta
    here."""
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
