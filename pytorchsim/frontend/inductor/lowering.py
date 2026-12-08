"""The ops npu lowers itself, where Inductor asks user_lowerings first (graph.py:1558): the call is traced
with make_fx and inlined into the graph being lowered, as Inductor inlines a custom op's implementation
(kernel/custom_op.py:787), so a Triton kernel reaches the scheduler as a UserDefinedTritonKernel."""

import functools

from torch._dynamo.utils import counters
from torch.utils._pytree import tree_flatten, tree_unflatten

from pytorchsim import config

logger = config.setup_logger()


class Decline(str):
    """Why impl does not take a call that is its own: plan returns it in place of the plan."""


class NpuLowering:
    """Ops npu lowers itself: plan picks impl's plan, a Decline, or None for a call that is not its own; impl
    computes the op (a Triton kernel through wrap_triton, or aten ops); npu_fallback, the same result as aten
    ops, runs for a Decline (without one, a Decline goes to Inductor's own lowering)."""

    name = None
    ops = ()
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


def _handler(npu_lowering, op):
    """None off npu or for a call plan leaves to Inductor; else the call traced and inlined, its arguments
    asked of the IR the way lowerings ask (ir.get_device_type, ir_node_to_tensor)."""

    def handler(*args, **kwargs):
        from torch._inductor import ir
        from torch._inductor.codegen.subgraph import inline_subgraph_to_ir_nodes
        from torch._inductor.decomposition import select_decomp_table
        from torch._inductor.virtualized import V
        from torch.fx.experimental.proxy_tensor import make_fx

        leaves, spec = tree_flatten((args, kwargs))
        where = [i for i, leaf in enumerate(leaves) if isinstance(leaf, ir.IRNode)]
        if not any(ir.get_device_type(leaves[i]) == "npu" for i in where):
            return None

        def call(*tensors):
            filled = list(leaves)
            for i, tensor in zip(where, tensors):
                filled[i] = tensor
            call_args, call_kwargs = tree_unflatten(filled, spec)
            return npu_lowering.arguments(op, *call_args, **call_kwargs)

        with V.fake_mode:
            fakes = [ir.ir_node_to_tensor(leaves[i]) for i in where]
            plan = npu_lowering.plan(*call(*fakes))
        if isinstance(plan, Decline):
            logger.info("%s on npu: %s declines it (%s), so %s", op.name(), npu_lowering.name, plan,
                        "its npu_fallback runs" if npu_lowering.npu_fallback else "Inductor lowers it")
        if plan is None or (isinstance(plan, Decline) and npu_lowering.npu_fallback is None):
            counters["inductor"][f"npu_{npu_lowering.name}_inductor"] += 1
            return None
        route, run = ("npu_fallback", npu_lowering.npu_fallback) if isinstance(plan, Decline) else (
            "impl", functools.partial(npu_lowering.impl, plan))

        def traced(*tensors):
            called = call(*tensors)
            return npu_lowering.outputs(op, run(*called), *called)

        with V.fake_mode:
            tracer = make_fx(traced, decomposition_table=select_decomp_table(), tracing_mode="symbolic")
            graph = tracer(*fakes)
        result = inline_subgraph_to_ir_nodes(graph, [leaves[i] for i in where], npu_lowering.name)
        counters["inductor"][f"npu_{npu_lowering.name}_{route}"] += 1
        return result

    handler._npu_lowering = npu_lowering
    return handler
