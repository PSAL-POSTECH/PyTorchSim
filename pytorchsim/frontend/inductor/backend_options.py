"""A kernel's triton_meta["backend_options"], which Inductor hands to PTB's Triton backend: the JSON spec of what
the Triton IR does not say (each tensor's role, dtype and span, the grid, grid rule and launch axes, the scalars),
the TOG flag and the machine file; TemplateMeta, a template kernel's triton_meta that adds them."""

import json

from torch._inductor.codegen.common import TensorArg
from torch._inductor.virtualized import V

from pytorchsim import config


def backend_options(kernel, grid, parallel_axes, grid_rule, mutated_arg_names=(), scalar_values=None):
    """The options of `kernel`, read while its graph is live: a tensor Inductor writes in place or lists as
    mutated is inout, another in or out by the kernel's buffers; its span is its layout's storage size."""
    hint = V.graph.sizevars.optimization_hint
    buffers = kernel.args
    args = []
    for arg in buffers.python_argdefs()[2]:
        if not isinstance(arg, TensorArg):
            continue
        if arg.buffer in buffers.inplace_buffers or arg.name in mutated_arg_names:
            role = "inout"
        else:
            role = "in" if arg.buffer in buffers.input_buffers else "out"
        span = V.graph.get_buffer(arg.buffer).get_layout().storage_size()
        args.append({"role": role, "dtype": str(arg.dtype).removeprefix("torch."), "shape": [int(hint(span))]})
    spec = {"args": args, "grid": [int(g) for g in grid], "grid_rule": grid_rule,
            "parallel_axes": list(parallel_axes), "extra": {"scalar_values": scalar_values or {}}}
    return {"pytorchsim_spec": json.dumps(spec), "pytorchsim_tog": bool(config.pytorchsim_timing_mode),
            "pytorchsim_target": config.CONFIG_MACHINE_FILE}


class TemplateMeta(dict):
    """A template kernel's triton_meta, preset by NpuScheduling: jit_lines updates it once the kernel's arguments
    are whole, fused epilogue and prologue included, and PTB's options join it there: the template's own grid
    over its three axes, which its blocks cover (grid_rule true)."""

    def __init__(self, kernel):
        super().__init__(kernel.triton_meta or {})
        self.kernel = kernel

    def update(self, *args, **kwargs):
        super().update(*args, **kwargs)
        kernel = self.kernel
        grid = kernel.grid_fn(*V.graph.sizevars.optimization_hints(kernel.call_sizes), kernel.meta)
        self["backend_options"] = backend_options(kernel, grid, ["z", "y", "x"], True)
