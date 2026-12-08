"""What PyTorchSim plugs into torch.compile, one package per layer it meets:

    dynamo/        npu's DeviceInterface: the device questions Dynamo and Inductor ask
    pregrad/       the graph passes before AOTAutograd, Inductor's pre_grad_custom_pass
    decomposition/ the ops npu preserves through AOTAutograd, and the decompositions only npu has
    postgrad/      the graph passes after AOTAutograd, Inductor's npu's device_custom_pass
    inductor/      npu inside Inductor: its scheduling and generated kernel, the extern calls it refuses, the ops it
                   lowers itself, the config of its templates
"""

import os

from torch._inductor.custom_graph_pass import CustomGraphModulePass, CustomGraphPass, get_hash_for_files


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
    """GraphPasses in a slot that hands over the GraphModule, as a device's custom pass does."""

    def __call__(self, gm):
        super().__call__(gm.graph)
