"""The post-grad pass complex_to_real: npu complex values as real [..., 2] pairs, which Inductor can lower."""

import torch
from torch import fx
from torch._dynamo.utils import counters
from torch._inductor.fx_utils import get_fake

from pytorchsim import config

logger = config.setup_logger()

aten = torch.ops.aten


def complex_to_real(graph):
    """Each group of npu complex values whose ops _REPLACEMENTS covers becomes real [..., 2] pairs, every view_as_real
    of one reading its pair (FakeTensorUpdater fills the new nodes' values); a group with anything else in it
    stays, logged with why."""
    changed = 0
    for group in _connected_complex_nodes([n for n in graph.nodes if _is_complex_node(n) and get_fake(n, None).is_npu]):
        why = _unsupported_reason(group)
        if why is not None:
            counters["inductor"]["npu_complex_to_real_fallback"] += 1
            logger.info("[complex_to_real] %d complex nodes stay: %s", len(group), why)
            continue
        _replace_complex_group(graph, group)
        counters["inductor"]["npu_complex_to_real"] += 1
        changed += 1
    return changed


def _connected_complex_nodes(nodes):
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


def _unsupported_reason(group):
    """Why the group has no real-pair form, or None: an op _REPLACEMENTS has no rule for, or a complex value read
    by anything but view_as_real and the rules themselves."""
    for n in group:
        if n.target not in _REPLACEMENTS:
            return f"{n.op} {n.target}"
        for user in n.users:
            if user.target is not aten.view_as_real.default and user.target not in _REPLACEMENTS:
                return f"{user.op} {user.name} reads {n.name}'s complex value"
    return None


def _replace_complex_group(graph, group):
    """Rewrite one group: every complex value becomes its [..., 2] pair, every view_as_real reads the pair."""
    pair = {}
    for n in group:
        pair[n] = _REPLACEMENTS[n.target](_call_before(graph, n), n, pair)
    for n in group:
        for user in list(n.users):
            if user.target is aten.view_as_real.default:
                user.replace_all_uses_with(pair[n])


def _call_before(graph, origin):
    """call(target, *args): a call_function node just before origin."""
    def call(target, *args, **kwargs):
        with graph.inserting_before(origin):
            return graph.call_function(target, args, kwargs)

    return call


def _view_as_complex_replacement(call, n, pair):
    """view_as_complex(x): its pair is x."""
    return n.args[0]


def _unsqueeze_replacement(call, n, pair):
    """unsqueeze(z, dim): the pair unsqueezed before its last axis."""
    dim = n.args[1]
    return call(aten.unsqueeze.default, pair[n.args[0]], dim if dim >= 0 else dim - 1)


def _mul_replacement(call, n, pair):
    """z * w as (zr*wr - zi*wi, zr*wi + zi*wr) when w is complex; z * r scales the pair when r is real."""
    a, b = n.args[0], n.args[1]
    cx, other = (a, b) if _is_complex_node(a) else (b, a)
    if not (_is_complex_node(other) or isinstance(other, complex)):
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
    return _stack_real_imag(call, re, im)


def _polar_replacement(call, n, pair):
    """polar(abs, angle): its pair is (abs*cos(angle), abs*sin(angle))."""
    r, angle = n.args[:2]
    return _stack_real_imag(call, call(aten.mul.Tensor, r, call(aten.cos.default, angle)),
                 call(aten.mul.Tensor, r, call(aten.sin.default, angle)))


_REPLACEMENTS = {
    aten.polar.default: _polar_replacement,
    aten.view_as_complex.default: _view_as_complex_replacement,
    aten.unsqueeze.default: _unsqueeze_replacement,
    aten.mul.Tensor: _mul_replacement,
    aten.mul.Scalar: _mul_replacement,
}


def _stack_real_imag(call, re, im):
    """The [..., 2] real pair of re and im."""
    return call(aten.cat.default, [call(aten.unsqueeze.default, re, -1),
                                   call(aten.unsqueeze.default, im, -1)], -1)


def _is_complex_node(node):
    v = get_fake(node, None) if isinstance(node, fx.Node) else None
    return isinstance(v, torch.Tensor) and v.is_complex()
