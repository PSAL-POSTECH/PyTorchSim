"""The ops npu lowers itself, where Inductor asks user_lowerings first (graph.py:1558): the call is traced
with make_fx and inlined into the graph being lowered, as Inductor inlines a custom op's implementation
(kernel/custom_op.py:787), so a Triton kernel reaches the scheduler as a UserDefinedTritonKernel."""

import functools
from unittest import mock

import torch
from torch import fx
from torch._dynamo.utils import counters
from torch._higher_order_ops.triton_kernel_wrap import triton_kernel_wrapper_mutation
from torch.utils._pytree import tree_flatten, tree_unflatten

from pytorchsim import config

logger = config.setup_logger()

class Decline(str):
    """Why impl does not take a call that is its own: plan returns it in place of the plan."""


class NpuLowering:
    """Ops npu lowers itself: plan picks impl's plan, a Decline, or None for a call that is not its own; impl
    computes the op (a Triton kernel through wrap_triton, or aten ops); npu_fallback, the same result as aten
    ops, runs for a Decline (without one, a Decline goes to Inductor's own lowering). has_slot: whether the kernel
    writes its one result in the slot assign_layouts.py gives the call."""

    name = None
    ops = ()
    has_slot = False
    npu_fallback = None

    def arguments(self, op, *args, **kwargs):
        """A call of `op` as the arguments plan, impl and npu_fallback take."""
        return args

    def plan(self, *args):
        """What impl reads (a kernel's blocks), a Decline, or None when the call is not this lowering's."""
        raise NotImplementedError

    def impl(self, plan, *args):
        """The op computed: aten ops, or a kernel launch, wrap_triton(kernel)[grid](...), which make_fx
        records as one node."""
        raise NotImplementedError

    def prepare(self, op, *args, **kwargs):
        """The IR arguments (args, kwargs) that impl takes for a call it computes."""
        return args, kwargs

    def outputs(self, op, result, *args):
        """`op`'s outputs from `result`; the result itself unless the op returns more."""
        return result


def install(lowerings):
    """Put each op of each NpuLowering in user_lowerings, once."""
    from torch._inductor.lowering import user_lowerings

    for npu_lowering in lowerings:
        for op in npu_lowering.ops:
            if getattr(user_lowerings.get(op), "_npu_lowering", None) is not npu_lowering:
                user_lowerings[op] = _handler(npu_lowering, op)


def trace_node(n):
    """(the graph FX node `n`, a call of an op npu lowers, is lowered to, its placeholders `n`'s operands; how it is
    lowered), or (None, "") for one left to Inductor."""
    from torch._inductor.lowering import user_lowerings

    leaves, spec = tree_flatten((n.args, n.kwargs))
    where = [i for i, leaf in enumerate(leaves) if isinstance(leaf, fx.Node)]
    fakes = [leaves[i].meta["val"] for i in where]
    npu_lowering = user_lowerings[n.target]._npu_lowering
    return _trace(npu_lowering, n.target, leaves, spec, where, fakes, fakes[0].fake_mode)[:2]


def has_kernel(gm):
    """Whether what a call is lowered to launches a kernel written by hand; it may where it is left to Inductor."""
    return gm is None or any(n.target is triton_kernel_wrapper_mutation for n in gm.graph.nodes)


def _trace(npu_lowering, op, leaves, spec, where, fakes, fake_mode, prepared=None):
    """trace_node of a call whose flat arguments are `leaves`, `fakes` in the places `where`; the call impl takes is
    `prepared`'s own four of these, where it is given."""
    from torch._inductor.decomposition import select_decomp_table
    from torch.fx.experimental.proxy_tensor import make_fx

    def call(*tensors):
        filled = list(leaves)
        for i, tensor in zip(where, tensors):
            filled[i] = tensor
        call_args, call_kwargs = tree_unflatten(filled, spec)
        return npu_lowering.arguments(op, *call_args, **call_kwargs)

    with fake_mode:
        plan = npu_lowering.plan(*call(*fakes))
    if isinstance(plan, Decline):
        logger.info("%s on npu: %s declines it (%s), so %s", op.name(), npu_lowering.name, plan,
                    "its npu_fallback runs" if npu_lowering.npu_fallback else "Inductor lowers it")
    if plan is None or (isinstance(plan, Decline) and npu_lowering.npu_fallback is None):
        return None, "", ()
    route, run = ("npu_fallback", npu_lowering.npu_fallback) if isinstance(plan, Decline) else (
        "impl", functools.partial(npu_lowering.impl, plan))
    if route == "impl" and prepared is not None:
        leaves, spec, where, fakes = prepared()

    def traced(*tensors):
        called = call(*tensors)
        return npu_lowering.outputs(op, run(*called), *called)

    with fake_mode:
        graph = make_fx(traced, decomposition_table=select_decomp_table(), tracing_mode="symbolic")(*fakes)
    return graph, route, [leaves[i] for i in where]


def _give_slot(graph, call):
    """Give each tensor that a kernel in `graph`, which `call` is lowered to, writes in the shape of the call's results
    the slot assign_layouts.py gave the call, if it gave one."""
    from torch._inductor.virtualized import V

    from pytorchsim.frontend.postgrad.assign_layouts import SLOT

    if SLOT not in call.meta or not isinstance(call.meta["val"], tuple):
        return
    for made in graph.graph.find_nodes(op="call_function", target=torch.ops.aten.empty.memory_format):
        if made.meta["val"].shape == call.meta["val"][0].shape:
            made.meta[SLOT] = call.meta[SLOT]
            V.graph.env[made].data.data.made_for = made, None


def _handler(npu_lowering, op):
    """None off npu or for a call plan leaves to Inductor; else the call traced, its dots given their operands as the
    graph's are, and inlined, its arguments asked of the IR the way lowerings ask (ir.get_device_type,
    ir_node_to_tensor). The names of the operands' graphs are the call's own. What a kernel written by hand reads is
    made for it alone (scheduling.made_apart), and what is computed of its results is left to what reads that: no node
    is one of the traced graph's outputs, each of which Inductor would give a buffer."""

    def handler(*args, **kwargs):
        from torch._inductor import ir
        from torch._inductor.codegen.subgraph import inline_subgraph_to_ir_nodes
        from torch._inductor.virtualized import V

        from pytorchsim.frontend.inductor import scheduling
        from pytorchsim.frontend.postgrad.compute_dot_operands import compute_dot_operands

        def flat(call):
            leaves, spec = tree_flatten(call)
            where = [i for i, leaf in enumerate(leaves) if isinstance(leaf, ir.IRNode)]
            with V.fake_mode:
                return leaves, spec, where, [ir.ir_node_to_tensor(leaves[i]) for i in where]

        if not any(isinstance(x, ir.IRNode) and ir.get_device_type(x) == "npu" for x in tree_flatten((args, kwargs))[0]):
            return None
        graph, route, inputs = _trace(npu_lowering, op, *flat((args, kwargs)), V.fake_mode,
                                      lambda: flat(npu_lowering.prepare(op, *args, **kwargs)))
        if graph is None:
            counters["inductor"][f"npu_{npu_lowering.name}_inductor"] += 1
            return None
        if has_kernel(graph):
            inputs = [scheduling.made_apart(x) for x in inputs]
            output = graph.graph.output_node()
            results, form = tree_flatten(output.args[0])
            output.args = ((),)
        with V.fake_mode:
            compute_dot_operands(graph.graph)
        with mock.patch.object(V.graph, "seen_subgraphs", {}):
            result = inline_subgraph_to_ir_nodes(graph, inputs, npu_lowering.name)
        if has_kernel(graph):
            _give_slot(graph, V.current_node)
            result = tree_unflatten([V.graph.env[x] if isinstance(x, fx.Node) else x for x in results], form)
        if npu_lowering.has_slot and route == "impl":
            result.data.data.made_for = V.current_node, None
        counters["inductor"][f"npu_{npu_lowering.name}_{route}"] += 1
        return result

    handler._npu_lowering = npu_lowering
    return handler
