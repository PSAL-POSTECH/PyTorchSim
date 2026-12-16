"""A kernel's triton_meta["backend_options"], which Inductor hands to PTB's Triton backend: the JSON spec of what
the Triton IR does not say (tensors' roles, dtypes and spans, grid, grid rule, launch axes, scalars, what stays
on chip), the TOG flag, the machine file and, on the host device, the host lowering; TemplateMeta adds them to a
template kernel."""

import json

from torch._inductor.codegen.common import TensorArg
from torch._inductor.virtualized import V
from torch._prims_common import compute_required_storage_length

from pytorchsim import config
from pytorchsim.frontend.inductor import graph_memory


def backend_options(kernel, grid, parallel_axes, grid_rule, mutated_arg_names=(), scalar_values=None):
    """The options of `kernel`, read while its graph is live: a tensor Inductor writes in place or lists as mutated is
    inout, another in or out by the kernel's buffers; its span is its layout's storage size. on_chip is graph_memory's.
    A tensor passed by value (a CPU scalar) is a scalar of the kernel, not a tensor of the spec."""
    buffers = kernel.args
    signature = (kernel.triton_meta or {}).get("signature", {})
    args, placed = [], []
    for arg in buffers.python_argdefs()[2]:
        if not isinstance(arg, TensorArg) or not str(signature.get(arg.name, "*")).startswith("*"):
            continue
        if arg.buffer in buffers.inplace_buffers or arg.name in mutated_arg_names:
            role = "inout"
        else:
            role = "in" if arg.buffer in buffers.input_buffers else "out"
        args.append(tensor_arg(role, V.graph.get_buffer(arg.buffer).get_layout()))
        placed.append((arg.buffer, role))
    return options(args, grid, parallel_axes, grid_rule, scalar_values, graph_memory.on_chip(placed))


def tensor_arg(role, layout, view=False):
    """A tensor of the spec: its role (in, out, inout), dtype and storage span in elements, `layout`'s storage
    size, or for a `view` handed to a launch at its first element, its span from there."""
    span = compute_required_storage_length(layout.size, layout.stride, 0) if view else layout.storage_size()
    return {"role": role, "dtype": str(layout.dtype).removeprefix("torch."),
            "shape": [int(V.graph.sizevars.optimization_hint(span))]}


def options(args, grid, parallel_axes, grid_rule, scalar_values=None, on_chip=()):
    """The options of a kernel whose tensors are `args` (tensor_arg's), launched over `grid`; `on_chip`, the
    indices of the args it keeps in the scratchpad, is stated only when some argument stays on chip."""
    spec = {"args": args, "grid": [int(g) for g in grid], "grid_rule": grid_rule,
            "parallel_axes": list(parallel_axes), "extra": {"scalar_values": scalar_values or {}}}
    if on_chip:
        spec["on_chip"] = list(on_chip)
    return {"pytorchsim_spec": json.dumps(spec), "pytorchsim_tog": bool(config.pytorchsim_timing_mode),
            "pytorchsim_target": config.CONFIG_MACHINE_FILE,
            "pytorchsim_lowering": "host" if config.pytorchsim_functional_device == "host" else ""}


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
