"""What PyTorchSim plugs into torch.compile, one package per layer it meets:

    dynamo.py    npu's DeviceInterface, registered when torch._dynamo is first imported
    autograd/    the graph passes around AOTAutograd: the pre-grad pass, then the post-grad passes
    inductor/    npu inside Inductor: the extern calls it refuses, its lowerings and codegen
    dispatcher/  ops with a Triton kernel of their own, registered at the npu dispatch keys
    tiling.py    the block and mm tile sizes this machine takes, which both read

What compiles and runs a kernel after Inductor is pytorchsim/backend and pytorchsim/simulator.

Beside install(), this file answers what every layer asks: whether something is on the npu, a node's fake
tensor and its shape, the record of what each rewrite did, and how a pass joins one of Inductor's slots.
"""

import torch

#: rewrite name -> {"rewritten" | "fallback": n}: what each pass of this package rewrote, and what it
#: declined, for a test or a log to read.
CALLS = {}


def install():
    """Plug npu into Inductor, once."""
    global _installed
    if _installed:
        return
    from pytorchsim.frontend import autograd
    from pytorchsim.frontend.inductor import extern

    autograd.install()
    extern.install()
    _installed = True


_installed = False


def count(name, route="rewritten"):
    """One more node `name` took down `route`, in CALLS; returns 1, to sum over a graph."""
    counts = CALLS.setdefault(name, {})
    counts[route] = counts.get(route, 0) + 1
    return 1


def append_pass(slot, pass_object):
    """Put `pass_object` in that Inductor config slot, after whatever another device left there."""
    from torch._inductor import config as inductor_config
    from torch._inductor.custom_graph_pass import get_custom_graph_passes

    passes = get_custom_graph_passes(getattr(inductor_config, slot))
    if pass_object not in passes:
        setattr(inductor_config, slot, [*passes, pass_object])


def value(obj):
    """An fx node's fake tensor, or the tensor itself, else None; get_fake reads the meta key its graph
    carries (torch/_inductor/fx_utils.py:871)."""
    from torch import fx
    from torch._inductor.fx_utils import get_fake

    v = get_fake(obj, None) if isinstance(obj, fx.Node) else obj
    return v if isinstance(v, torch.Tensor) else None


def shape(obj):
    """Its shape as ints, or None when it carries no tensor or any dim of it is symbolic; a caller that
    compares two shapes would otherwise read two different symbolic dims as the same."""
    v = value(obj)
    if v is None:
        return None
    dims = list(v.shape)
    return dims if all(isinstance(d, int) for d in dims) else None


def is_npu(obj):
    """Whether a tensor or an fx node's value is on this device; is_npu is the property openreg's
    registration generates (torch/utils/backend_registration.py:190)."""
    v = value(obj)
    return v is not None and v.is_npu
