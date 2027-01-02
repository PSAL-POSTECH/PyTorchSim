"""A kernel's triton_meta["backend_options"], which Inductor hands to PTB's Triton backend: the JSON spec of what
the Triton IR does not say (tensors' roles, dtypes, spans, sizes, strides and memory, grid, grid rule, launch axes,
scalars), the TOG flag, the machine file and, on the host device, the host lowering; TemplateMeta adds them to a
template kernel."""

import json

from torch._inductor.codegen.common import TensorArg
from torch._inductor.virtualized import V
from torch._prims_common import compute_required_storage_length

from pytorchsim import config
from pytorchsim.frontend.inductor import memory_space_assignment


def backend_options(kernel, grid, parallel_axes, grid_rule, mutated_arg_names=(), scalar_values=None):
    """The options of `kernel`, read while its graph is live: a tensor Inductor writes in place or lists as mutated is
    inout, another in or out by the kernel's buffers; its memory is memory_space_assignment's, asked of every buffer
    an argument is (one written in place of another is both), its sizes and strides those of its layout
    (slot_fields), and its readers how the graph's kernels walk it. One the scratchpad holds that is the buffer of an
    earlier argument, as one read and written in place is, names that argument.
    A tensor passed by value (a CPU scalar) is a scalar of the kernel, not a tensor of the spec."""
    buffers = kernel.args
    signature = (kernel.triton_meta or {}).get("signature", {})
    tensors, placed, real = [], [], V.graph.scheduler and V.graph.scheduler.mutation_real_name
    for arg in buffers.python_argdefs()[2]:
        if not isinstance(arg, TensorArg) or not str(signature.get(arg.name, "*")).startswith("*"):
            continue
        if arg.buffer in buffers.inplace_buffers or arg.name in mutated_arg_names:
            role = "inout"
        else:
            role = "in" if arg.buffer in buffers.input_buffers else "out"
        tensors.append((role, V.graph.get_buffer(arg.buffer).get_layout()))
        inplaced = buffers.inplace_buffers.get(arg.buffer)
        placed.append((inplaced.other_names if inplaced else (arg.buffer,), role))
    args = [tensor_arg(role, layout, memory)
            for (role, layout), memory in zip(tensors, memory_space_assignment.memories(placed))]
    held = {}
    for k, (arg, ((name, *_), _)) in enumerate(zip(args, placed)):
        name = real.get(name, name) if real else name
        arg.update(memory_space_assignment.slot_fields(name, arg["memory"]))
        if arg["memory"] == memory_space_assignment.SCRATCHPAD and held.setdefault(name, k) != k:
            arg["same_as"] = held[name]
    for arg, (names, _) in zip(args, placed):
        arg["readers"] = memory_space_assignment.readers(names)
    return options(args, grid, parallel_axes, grid_rule, scalar_values)


def tensor_arg(role, layout, memory=memory_space_assignment.DRAM, view=False):
    """A tensor of the spec: its role (in, out, inout), dtype, storage span in elements (`layout`'s storage size, or
    for a `view` handed to a launch at its first element, its span from there), the memory it is in, its sizes and
    its strides."""
    span = compute_required_storage_length(layout.size, layout.stride, 0) if view else layout.storage_size()
    ints = lambda values: [int(V.graph.sizevars.optimization_hint(v)) for v in values]
    return {"role": role, "dtype": str(layout.dtype).removeprefix("torch."), "shape": ints([span]),
            "memory": memory, "sizes": ints(layout.size), "strides": ints(layout.stride)}


def options(args, grid, parallel_axes, grid_rule, scalar_values=None):
    """The options of a kernel whose tensors are `args` (tensor_arg's), launched over `grid`."""
    spec = {"args": args, "grid": [int(g) for g in grid], "grid_rule": grid_rule,
            "parallel_axes": list(parallel_axes), "extra": {"scalar_values": scalar_values or {}}}
    return {"pytorchsim_spec": json.dumps(spec), "pytorchsim_tog": bool(config.pytorchsim_timing_mode),
            "pytorchsim_target": config.CONFIG_MACHINE_FILE,
            "pytorchsim_lowering": "host" if config.pytorchsim_functional_device == "host" else ""}


class TemplateMeta(dict):
    """A template kernel's triton_meta, preset by NpuScheduling: jit_lines updates it once the kernel's arguments
    are whole, fused epilogue and prologue included, and PTB's options join it there: the template's own grid
    over its three axes, which its blocks cover (grid_rule true). mutated: the buffers it writes a part of."""

    def __init__(self, kernel, mutated=()):
        super().__init__(kernel.triton_meta or {})
        self.kernel, self.mutated = kernel, mutated

    def update(self, *args, **kwargs):
        super().update(*args, **kwargs)
        kernel = self.kernel
        grid = kernel.grid_fn(*V.graph.sizevars.optimization_hints(kernel.call_sizes), kernel.meta)
        outputs = kernel.args.output_buffers
        self["backend_options"] = backend_options(
            kernel, grid, ["z", "y", "x"], True, [outputs[name] for name in self.mutated if name in outputs])
