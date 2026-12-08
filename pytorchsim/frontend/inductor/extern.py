"""npu refuses an op Inductor would hand to aten, which runs on the CPU outside the generated kernels where
TOGSim times nothing; every such fallback goes through FallbackKernel.create. Two paths bypass it and are not
refused here: the aten choice template autotuning offers for mm and conv, and collective kernels."""

import functools

import torch
from torch._dynamo.utils import counters


class ExternOnNpu(RuntimeError):
    """An op reached the edge of the generated code on npu with no lowering and no kernel of its own."""


def install():
    """Make Inductor's fallback refuse on npu, once: an argument on npu (ir.get_device_type, as lowerings ask;
    the graph's current_device is unset while lowering) raises; every other device keeps Inductor's behaviour."""
    from torch._inductor import ir
    from torch.utils._pytree import tree_leaves

    upstream = ir.FallbackKernel.create.__func__
    if getattr(upstream, "_npu_refuses", False):
        return

    @functools.wraps(upstream)
    def create(cls, kernel, *args, **kwargs):
        """FallbackKernel.create, refusing an argument on npu."""
        if any(isinstance(a, (ir.IRNode, torch.device)) and ir.get_device_type(a) == "npu"
               for a in tree_leaves((args, kwargs))):
            counters["inductor"][f"npu_{kernel}_fallback"] += 1
            raise ExternOnNpu(
                f"{kernel} has no npu lowering, so Inductor would call it outside the generated code, on the "
                f"CPU, where nothing is timed. Give it a lowering (torch._inductor.lowering.user_lowerings) or "
                f"a Triton kernel of its own (torch.library.wrap_triton)."
            )
        return upstream(cls, kernel, *args, **kwargs)

    create._npu_refuses = True
    ir.FallbackKernel.create = classmethod(create)

