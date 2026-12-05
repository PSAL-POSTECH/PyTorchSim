"""What npu adds after AOTAutograd (Inductor's post_grad_custom_post_pass): what cannot be seen one op at a
time. How an op is computed is the lowering's call, not a rewrite here.

    fold_view_chains, fold_identity_expands, fold_duplicate_consts   the folds upstream leaves behind
    complex_real_pairs                                              complex values as real [..., 2] pairs
    install_scatter_chain                                           no pass: it patches Inductor's reinplace
"""

import dataclasses
import os

import torch
from torch import fx
from torch.fx import traceback as fx_traceback
from torch._guards import detect_fake_mode
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files
from torch._inductor.fx_utils import get_mutated_input_nodes

from pytorchsim import config
from pytorchsim.frontend import append_pass, count, is_npu, shape, value

logger = config.setup_logger()

aten = torch.ops.aten

#: A view's result follows from its own target shape, so it can read past an op that keeps the element order.
#: permute and expand are not in the inner set: they reorder or repeat, and reading past them changes values.
VIEW_OUTER = ("view", "_unsafe_view", "reshape")
VIEW_INNER = ("view", "_unsafe_view", "reshape", "squeeze", "unsqueeze", "alias")
CONSTS = ("arange", "full", "scalar_tensor", "iota")


class _PostGradPass(CustomGraphPass):
    """The folds over one graph's npu nodes; its uuid hashes this file, so an edit is a new cache key."""

    def __call__(self, graph: fx.Graph) -> None:
        folded = (fold_view_chains(graph) + fold_identity_expands(graph) + fold_duplicate_consts(graph)
                  + complex_real_pairs(graph))
        if folded:
            graph.eliminate_dead_code()
            if graph.owning_module is not None:
                graph.owning_module.recompile()

    def uuid(self):
        return get_hash_for_files((os.path.abspath(__file__),))


pytorchsim_post_grad_pass = _PostGradPass()


def install():
    """Add pytorchsim_post_grad_pass to post_grad_custom_post_pass, after any pass already there, and patch
    the reinplace rule this pass cannot reach."""
    append_pass("post_grad_custom_post_pass", pytorchsim_post_grad_pass)
    install_scatter_chain()


def install_scatter_chain():
    """A view scatter onto another scatter's result is written in place on npu. Inductor's reinplace has no
    hook, so its rule (fx_passes/reinplace.py:241) is read and replaced; upstream's own veto is kept."""
    from torch._inductor.fx_passes import reinplace
    from torch._inductor.fx_utils import get_node_storage

    scatter = reinplace._generalized_scatter
    op = reinplace.inplaceable_ops[scatter]
    if getattr(op.extra_check, "npu_chain", False):
        return
    upstream = op.extra_check

    def check(node):
        """Upstream's answer, plus a chain of npu scatters, which it leaves functional one copy at a time."""
        inp, src = node.args[0], node.args[1]
        if isinstance(inp, fx.Node) and isinstance(src, fx.Node):
            storage = get_node_storage(inp)
            # reinplace.py:254, kept ahead of our own answer: a copy that reads what it overwrites
            if storage is not None and storage == get_node_storage(src):
                return False
        base = reinplace._get_view_base(inp)
        chained = base.target in (scatter, reinplace._inplace_generalized_scatter)
        return (is_npu(node) and chained) or upstream(node)

    check.npu_chain = True
    check.upstream = upstream
    reinplace.inplaceable_ops[scatter] = dataclasses.replace(op, extra_check=check)


def fold_view_chains(graph):
    """A view of a view reads the first one's input instead, so a chain of reshapes becomes one; the inner
    view goes when nothing else reads it. Returns how many it rewired."""
    folded = 0
    for node in list(graph.nodes):
        if not is_npu(node) or _name(node) not in VIEW_OUTER:
            continue
        inner = node.args[0] if node.args else None
        if not (_is_node(inner) and _name(inner) in VIEW_INNER and inner.args):
            continue
        node.replace_input_with(inner, inner.args[0])
        folded += count("fold_view_chains")
    return folded


def fold_identity_expands(graph):
    """An expand whose result has the shape it was given is its input; the result's shape has already resolved
    the -1s of the call. Returns how many it took out."""
    folded = 0
    for node in list(graph.nodes):
        if not is_npu(node) or _name(node) != "expand" or not node.args:
            continue
        if shape(node) is None or shape(node) != shape(node.args[0]):
            continue
        node.replace_all_uses_with(node.args[0])
        folded += count("fold_identity_expands")
    return folded


def fold_duplicate_consts(graph):
    """One arange, full or iota stands for every identical call in the graph: the same values built twice are
    two buffers. Returns how many calls it dropped."""
    folded, seen = 0, {}
    for node in list(graph.nodes):
        if not is_npu(node) or _name(node) not in CONSTS or _mutated(node):
            continue
        key = (_name(node), repr(node.args), repr(sorted(node.kwargs.items())))
        first = seen.get(key)
        if first is None:
            seen[key] = node
            continue
        node.replace_all_uses_with(first)
        folded += count("fold_duplicate_consts")
    return folded


def complex_real_pairs(graph):
    """Each group of npu complex values whose ops _REAL_PAIR covers becomes real [..., 2] pairs, and every
    view_as_real of one reads its pair; a group with anything else in it stays, logged with why. Inductor has
    no complex of its own, so a group left here reaches an aten call outside the simulator."""
    fake_mode = detect_fake_mode()
    changed = 0
    for group in _complex_groups([n for n in graph.nodes if _is_complex(n) and is_npu(n)]):
        why = _why_not_real(group)
        if why is not None:
            count("complex_real_pairs", "fallback")
            logger.info("[post_grad] %d complex nodes stay: %s; they run as %s",
                        len(group), why, _fallback_route(group[0].target))
            continue
        _to_real_pairs(graph, fake_mode, group)
        count("complex_real_pairs", "rewritten")
        changed += 1
    return changed


def _complex_groups(nodes):
    """The nodes grouped by the complex values joining them, each group in graph order."""
    parent = {n: n for n in nodes}

    def root(n):
        while parent[n] is not n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for n in nodes:
        for a in n.all_input_nodes:
            if a in parent:
                parent[root(a)] = root(n)
    groups = {}
    for n in nodes:
        groups.setdefault(root(n), []).append(n)
    return list(groups.values())


def _why_not_real(group):
    """Why the group has no real-pair form, or None: an op _REAL_PAIR has no rule for, or a complex value read
    by anything but view_as_real and the rules themselves."""
    for n in group:
        if n.target not in _REAL_PAIR:
            return f"{n.op} {n.target}"
        for user in n.users:
            if user.target is not aten.view_as_real.default and user.target not in _REAL_PAIR:
                return f"{user.op} {user.name} reads {n.name}'s complex value"
    return None


def _to_real_pairs(graph, fake_mode, group):
    """Rewrite one group: every complex value becomes its [..., 2] pair, every view_as_real reads the pair."""
    tracer, pair = fx.proxy.GraphAppendingTracer(graph), {}
    for n in group:
        pair[n] = _REAL_PAIR[n.target](_inserter(graph, tracer, fake_mode, n), n, pair)
    for n in group:
        for user in list(n.users):
            if user.target is aten.view_as_real.default:
                user.replace_all_uses_with(pair[n])


def _inserter(graph, tracer, fake_mode, origin):
    """call(target, *args): a node just before origin, carrying origin's provenance; its fake value is set
    here because nothing after this pass sets one."""
    def unwrap(a):
        if isinstance(a, (list, tuple)):
            return type(a)(unwrap(x) for x in a)
        return value(a) if isinstance(a, fx.Node) else a

    def call(target, *args, **kwargs):
        with graph.inserting_before(origin), fx_traceback.preserve_node_meta(), \
                fx_traceback.set_current_meta(origin):
            node = tracer.create_node("call_function", target, args, kwargs)
        if fake_mode is not None:
            with fake_mode:
                node.meta["val"] = target(*unwrap(args), **unwrap(kwargs))
        return node

    return call


def _pair_of_view(call, n, pair):
    """view_as_complex(x): its pair is x."""
    return n.args[0]


def _pair_of_unsqueeze(call, n, pair):
    """unsqueeze(z, dim): the pair unsqueezed before its last axis."""
    dim = n.args[1]
    return call(aten.unsqueeze.default, pair[n.args[0]], dim if dim >= 0 else dim - 1)


def _pair_of_mul(call, n, pair):
    """z * w as (zr*wr - zi*wi, zr*wi + zi*wr) when w is complex; z * r scales the pair when r is real."""
    a, b = n.args[0], n.args[1]
    cx, other = (a, b) if _is_complex(a) else (b, a)
    if not (_is_complex(other) or isinstance(other, complex)):
        if isinstance(other, fx.Node):
            other = call(aten.unsqueeze.default, other, -1)
        return call(aten.mul.Tensor, pair[cx], other)
    ar, ai = call(aten.select.int, pair[cx], -1, 0), call(aten.select.int, pair[cx], -1, 1)
    if isinstance(other, complex):
        br, bi = other.real, other.imag
    else:
        br, bi = call(aten.select.int, pair[other], -1, 0), call(aten.select.int, pair[other], -1, 1)
    re = call(aten.sub.Tensor, call(aten.mul.Tensor, ar, br), call(aten.mul.Tensor, ai, bi))
    im = call(aten.add.Tensor, call(aten.mul.Tensor, ar, bi), call(aten.mul.Tensor, ai, br))
    return _pair(call, re, im)


def _pair_of_polar(call, n, pair):
    """polar(abs, angle): its pair is (abs*cos(angle), abs*sin(angle))."""
    r, angle = n.args[:2]
    return _pair(call, call(aten.mul.Tensor, r, call(aten.cos.default, angle)),
                 call(aten.mul.Tensor, r, call(aten.sin.default, angle)))


_REAL_PAIR = {
    aten.polar.default: _pair_of_polar,
    aten.view_as_complex.default: _pair_of_view,
    aten.unsqueeze.default: _pair_of_unsqueeze,
    aten.mul.Tensor: _pair_of_mul,
    aten.mul.Scalar: _pair_of_mul,
}


def _pair(call, re, im):
    """The [..., 2] real pair of re and im."""
    return call(aten.cat.default, [call(aten.unsqueeze.default, re, -1),
                                   call(aten.unsqueeze.default, im, -1)], -1)


def _is_complex(node):
    v = value(node)
    return v is not None and v.is_complex()


def _fallback_route(target):
    """Where a node left as `target` runs: Inductor's own kernel, or an extern aten call on the CPU, outside
    the simulator, when Inductor has no lowering for it."""
    from torch._inductor.lowering import fallbacks, lowerings

    packet = getattr(target, "overloadpacket", None)
    lowered = target in lowerings or packet in lowerings
    if lowered and target not in fallbacks and packet not in fallbacks:
        return "Inductor's own kernel"
    return "an extern aten call on the CPU (not simulated)"


def _is_node(node):
    """Whether this is a call_function node, the only kind these folds rewrite."""
    return isinstance(node, fx.Node) and node.op == "call_function"


def _name(node):
    """A node's op name without its overload, else None."""
    if not _is_node(node):
        return None
    target = getattr(node.target, "overloadpacket", node.target)
    return getattr(target, "__name__", None) or str(target).rsplit(".", 1)[-1]


def _mutated(node):
    """Whether any user writes into this node (by its schema, fx_utils.get_mutated_input_nodes): two such
    buffers hold the same values only until one is written, so they are not one buffer."""
    return any(node in get_mutated_input_nodes(user) for user in node.users)
