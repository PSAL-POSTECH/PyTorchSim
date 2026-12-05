"""npu refuses an extern aten call: Inductor would run it on the CPU, outside the generated code, where
TOGSim times nothing. Every fallback enters through FallbackKernel.create; the aten choice autotune can
pick for mm or conv is a second door, not guarded here."""

import functools

import torch

from pytorchsim.frontend import count

ALLOWED = frozenset()


class ExternOnNpu(RuntimeError):
    """An op reached the edge of the generated code on npu with no lowering and no kernel of its own."""


def install():
    """Make Inductor's fallback refuse on npu, once; every other device keeps Inductor's behaviour."""
    from torch._inductor import ir

    create = ir.FallbackKernel.create.__func__
    if getattr(create, "_npu_refuses", False):
        return

    @functools.wraps(create)
    def refusing_create(cls, kernel, *args, **kwargs):
        name = _name(kernel)
        if _on_npu(args, kwargs) and name not in ALLOWED:
            count(name, "fallback")
            raise ExternOnNpu(
                f"{name} has no npu lowering, so Inductor would call it outside the generated code, on "
                f"the CPU, where nothing is timed. Give it a lowering (torch._inductor.lowering."
                f"user_lowerings) or a kernel of its own (torch.library.triton_op), or name it in "
                f"pytorchsim/frontend/inductor/extern.py ALLOWED with the measurement that allows it."
            )
        return create(cls, kernel, *args, **kwargs)

    refusing_create._npu_refuses = True
    ir.FallbackKernel.create = classmethod(refusing_create)


def _on_npu(args, kwargs):
    """Whether an argument the fallback gets lives on npu, asked the way lowerings ask (ir.get_device_type);
    the graph's current_device is set only while autotuning or generating code, never while lowering."""
    from torch._inductor import ir
    from torch.utils._pytree import tree_leaves

    return any(
        isinstance(a, (ir.IRNode, torch.device)) and ir.get_device_type(a) == "npu"
        for a in tree_leaves((args, kwargs))
    )


def _name(kernel):
    """The op Inductor is falling back to, as native_functions spells it."""
    name = getattr(kernel, "name", None)
    return name() if callable(name) else str(kernel)
