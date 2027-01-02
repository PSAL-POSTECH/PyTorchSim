"""What PyTorchSim plugs into torch.compile, one package per layer it meets:

    dynamo/        npu's DeviceInterface: the device questions Dynamo and Inductor ask
    pregrad/       the graph passes before AOTAutograd, Inductor's pre_grad_custom_pass
    decomposition/ the ops npu preserves through AOTAutograd, and the decompositions only npu has
    postgrad/      the graph passes after AOTAutograd, Inductor's npu's device_custom_pass
    inductor/      npu inside Inductor: its scheduling and generated kernel, the extern calls it refuses, the ops it
                   lowers itself, the config of its templates
"""

import os

import torch
from torch._functorch.compile_utils import fx_graph_cse
from torch._inductor.custom_graph_pass import CustomGraphModulePass, CustomGraphPass, get_hash_for_files
from torch._subclasses.fake_tensor import unset_fake_temporarily

LIFTED = (torch.ops.aten.lift_fresh.default, torch.ops.aten.lift_fresh_copy.default)


def install():
    """Plug npu into Inductor, once."""
    global _installed
    if _installed:
        return
    from pytorchsim.frontend import decomposition, dynamo, inductor, postgrad, pregrad

    dynamo.install()
    pregrad.install()
    decomposition.install()
    postgrad.install()
    inductor.install()
    _installed = True


_installed = False


def append_pass(slot, pass_object):
    """Put `pass_object` in that Inductor config slot, after whatever another device left there."""
    from torch._inductor import config as inductor_config
    from torch._inductor.custom_graph_pass import get_custom_graph_passes

    passes = get_custom_graph_passes(getattr(inductor_config, slot))
    if pass_object not in passes:
        setattr(inductor_config, slot, [*passes, pass_object])


class GraphPasses(CustomGraphPass):
    """Passes run in order over one graph, each returning how many nodes it changed; with cleanup, a change
    is followed by dead-code elimination (post_grad_passes recompiles the module itself). Its uuid hashes the
    package's files."""

    def __init__(self, package_file, passes, cleanup=False):
        self.directory = os.path.dirname(package_file)
        self.passes = passes
        self.cleanup = cleanup

    def __call__(self, graph):
        changed = sum(p(graph) for p in self.passes)
        if self.cleanup and changed:
            graph.eliminate_dead_code()

    def uuid(self):
        names = sorted(f for f in os.listdir(self.directory) if f.endswith(".py"))
        return get_hash_for_files(tuple(os.path.join(self.directory, f) for f in names))


class GraphModulePasses(GraphPasses, CustomGraphModulePass):
    """GraphPasses in a slot that hands over the GraphModule, as a device's custom pass does; first the values the graph
    computes twice are made one, as XLA does and AOTAutograd does for training alone, then `opens` puts the ops of a call
    in its place: what those compute twice is what XLA's fusion computes in each of its readers, after that."""

    def __init__(self, package_file, passes, opens, cleanup=False):
        super().__init__(package_file, passes, cleanup)
        self.opens = opens

    def __call__(self, gm):
        _share_constants(gm)
        gm.graph = fx_graph_cse(gm.graph)
        self.opens(gm.graph)
        super().__call__(gm.graph)


def _share_constants(gm):
    """Read the tensors of the same values that tracing lifted out of the program, one each time it met them, as one,
    and a row of the integers from 0 as the places they are, as XLA's simplifier does."""
    seen = {}
    for node in gm.graph.find_nodes(op="get_attr"):
        x = getattr(gm, node.target, None)
        if type(x) is torch.Tensor and all(user.target in LIFTED for user in node.users):
            with unset_fake_temporarily():
                held = x.detach().cpu().contiguous()
                key = x.dtype, x.shape, held.view(-1).view(torch.uint8).numpy().tobytes()
                counts = x.dim() == 1 and x.numel() > 1 and not (x.is_floating_point() or x.dtype == torch.bool) and (
                    torch.equal(held, torch.arange(x.numel(), dtype=x.dtype)))
            if counts:
                _count(gm.graph, node, x)
                continue
            if seen.setdefault(key, node) is not node:
                node.replace_all_uses_with(seen[key])
                gm.graph.erase_node(node)


def _count(graph, node, x):
    """Replace what reads `node`, the integers `x` from 0, by an iota."""
    for user in list(node.users):
        with graph.inserting_before(user):
            places = graph.call_function(torch.ops.prims.iota.default, (x.numel(),), dict(
                start=0, step=1, dtype=x.dtype, device=x.device, requires_grad=False))
        places.meta = dict(user.meta)
        user.replace_all_uses_with(places)
        graph.erase_node(user)
    graph.erase_node(node)
