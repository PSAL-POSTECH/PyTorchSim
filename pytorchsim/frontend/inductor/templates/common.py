"""What the npu's own templates share: the device tests, how many tiles one is offered, the scratchpad budget."""

import torch
from torch._inductor.runtime.hints import TRITON_MAX_TENSOR_NUMEL  # noqa: F401

from pytorchsim import config


def is_npu(obj):
    """Whether a device, device string, tensor, layout or node is on this device."""
    dev = getattr(obj, "device", obj)
    dev = getattr(dev, "device", dev)
    if isinstance(dev, str):
        dev = torch.device(dev)
    return getattr(dev, "type", None) == "npu"


def is_lowering_npu():
    """Whether the graph being lowered right now targets this device."""
    from torch._inductor.virtualized import V

    try:
        return V.graph.get_current_device_or_throw().type == "npu"
    except (AttributeError, RuntimeError):
        return False


def offered():
    """How many tiles a template is offered: the top k in timing mode when the strategy autotunes, else one."""
    from pytorchsim.frontend.inductor.templates import mm
    return mm.offered()


def fits_scratchpad(tiles):
    """triton_kernels.fits_scratchpad."""
    from pytorchsim.frontend.inductor import triton_kernels
    return triton_kernels.fits_scratchpad(tiles)


def tog_takes_masked_rows():
    """Whether a kernel of several output rows' programs may mask the input rows it reads: a timed run needs the tile
    graph of it, which a compiler builds where its kernel_object contract states TOG_MASKED_ROWS."""
    from pytorchsim.backend import compiler_bridge
    contract = compiler_bridge.compiler_contract("kernel_object")
    return not config.pytorchsim_timing_mode or bool(getattr(contract, "TOG_MASKED_ROWS", False))


def next_pow2(n):
    """The least power of two at or above `n` (1 for 0)."""
    return 1 << max(0, (int(n) - 1).bit_length())


def with_spec(template, append):
    """`append`, a template's maybe_append_choice, with the options a choice is compiled and timed with before its final
    kernel exists, for an output on npu; the final kernel's own replace them."""
    from pytorchsim.frontend.inductor.backend_options import options, tensor_arg

    def maybe_append_choice(choices, *, input_nodes, layout, **kwargs):
        if is_npu(layout):
            from torch._inductor.virtualized import V
            grid = template.grid(*V.graph.sizevars.optimization_hints(layout.size), kwargs)
            args = [tensor_arg("in", n.get_layout()) for n in input_nodes] + [tensor_arg("out", layout)]
            kwargs["triton_meta"] = {"backend_options": options(args, grid, ["z", "y", "x"], True)}
        return append(choices, input_nodes=input_nodes, layout=layout, **kwargs)

    return maybe_append_choice
