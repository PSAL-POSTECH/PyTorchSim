"""The post-grad pass complex_to_real: npu complex values as real [..., 2] pairs, which Inductor can lower; an input is
held as its real and imaginary planes (inductor/complex_input.py)."""

import torch
from torch import fx
from torch._dynamo.utils import counters
from torch._inductor.fx_utils import get_fake, get_fake_args_kwargs
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.backend.compiler_bridge import compiler_contract
from pytorchsim.frontend.inductor import complex_input

logger = config.setup_logger()

aten = torch.ops.aten
_COMPLEX_VIEWS = (aten.unsqueeze.default, aten.expand.default, aten.copy.default)


def complex_to_real(graph):
    """Each group of npu complex values whose ops _REPLACEMENTS covers becomes real [..., 2] pairs, every view_as_real
    of one reading its pair; a group with anything else in it stays, logged with why."""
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
    by anything but view_as_real and the group itself."""
    members = set(group)
    for n in group:
        if _rule_name(n) not in _REPLACEMENTS:
            return f"{n.op} {n.target}"
        for user in n.users:
            if user.target is not aten.view_as_real.default and user not in members:
                return f"{user.op} {user.name} reads {n.name}'s complex value"
    return None


def _replace_complex_group(graph, group):
    """Rewrite one group: every complex value becomes its [..., 2] pair, every view_as_real is that pair; the calls
    of the group are erased."""
    pair = {}
    body = next(n for n in graph.nodes if n.op != "placeholder")
    for n in group:
        origin = body if n.op == "placeholder" else n
        pair[n] = _REPLACEMENTS[_rule_name(n)](_call_before(graph, origin), n, pair)
    for n in group:
        for user in list(n.users):
            if user.target is aten.view_as_real.default:
                user.replace_all_uses_with(pair[n])
                graph.erase_node(user)
    for n in reversed(group):
        if n.op != "placeholder":
            graph.erase_node(n)


def _rule_name(n):
    """What _REPLACEMENTS knows the node by: the op it calls, or "placeholder" for an input."""
    return n.op if n.op == "placeholder" else n.target


def _call_before(graph, origin):
    """call(target, *args, **kwargs): a call_function node just before origin, with its value for the passes after."""
    def call(target, *args, **kwargs):
        with graph.inserting_before(origin):
            node = graph.call_function(target, args, kwargs)
        _, fake_args, fake_kwargs = get_fake_args_kwargs(node)
        with V.fake_mode:
            node.meta["val"] = target(*fake_args, **fake_kwargs)
        return node

    return call


def _placeholder_replacement(call, n, pair):
    """An input: it becomes its planes (inductor/complex_input.py), and its pair is the view that has them last."""
    complex_input.mark(n)
    return call(aten.permute.default, n, [*range(1, get_fake(n, None).dim()), 0])


def _view_as_complex_replacement(call, n, pair):
    """view_as_complex(x): its pair is x."""
    return n.args[0]


def _unsqueeze_replacement(call, n, pair):
    """unsqueeze(z, dim): the pair unsqueezed before its last axis."""
    dim = n.args[1]
    return call(aten.unsqueeze.default, pair[n.args[0]], dim if dim >= 0 else dim - 1)


def _expand_replacement(call, n, pair):
    """expand(z, sizes): the pair expanded, its last axis kept."""
    return call(aten.expand.default, pair[n.args[0]], [*n.args[1], 2])


def _empty_strided_replacement(call, n, pair):
    """empty_strided(sizes, strides): an empty pair of the real dtype, the strides counted in real elements."""
    sizes, strides = n.args[:2]
    return call(aten.empty_strided.default, [*sizes, 2], [*(2 * s for s in strides), 1],
                **{**n.kwargs, "dtype": get_fake(n, None).dtype.to_real()})


def _copy_replacement(call, n, pair):
    """copy(z, w): w's pair copied into z's, that of a real w with a zero imaginary part."""
    z, w = n.args[:2]
    source = pair[w] if w in pair else _stack_real_imag(call, w, call(aten.zeros_like.default, w))
    return call(aten.copy.default, pair[z], source)


def _mul_replacement(call, n, pair):
    """z * w as (zr*wr - zi*wi, zr*wi + zi*wr) when w is complex; z * r scales the pair when r is real."""
    a, b = n.args[0], n.args[1]
    cx, other = (a, b) if a in pair else (b, a)
    if not (other in pair or isinstance(other, complex)):
        if isinstance(other, fx.Node):
            other = call(aten.unsqueeze.default, other, -1)
        return call(aten.mul.Tensor, pair[cx], other)
    ar, ai = _parts(call, cx, pair)
    if isinstance(other, complex):
        br, bi = other.real, other.imag
    else:
        br, bi = _parts(call, other, pair)
    re = call(aten.sub.Tensor, call(aten.mul.Tensor, ar, br), call(aten.mul.Tensor, ai, bi))
    im = call(aten.add.Tensor, call(aten.mul.Tensor, ar, bi), call(aten.mul.Tensor, ai, br))
    return _stack_real_imag(call, re, im)


def _parts(call, z, pair):
    """The real and the imaginary part of the pair of `z`, made once: the views `z` is of a complex value are taken of
    that value's parts."""
    if (z, "parts") in pair:
        return pair[z, "parts"]
    source = z.args[int(z.target is aten.copy.default)] if z.target in _COMPLEX_VIEWS else None
    if source not in pair:
        parts = _cut(call, z, pair[z])
    elif z.target is aten.unsqueeze.default:
        parts = [call(z.target, part, z.args[1]) for part in _parts(call, source, pair)]
    else:
        parts = [call(aten.expand.default, part, [*get_fake(z, None).shape]) for part in _parts(call, source, pair)]
    pair[z, "parts"] = parts
    return parts


def _cut(call, z, pair):
    """The two parts of `z`, an input's cut from its planes, others from `pair`. In XLA an input's are a custom call
    each, a real tensor's a slice each, of every other element of its rows, which no fusion takes, or, where the pairs
    lie over the lanes and fill the sublanes, a convolution, one in a fusion."""
    if z.op == "placeholder":
        parts = [call(aten.select.int, z, 0, i) for i in (0, 1)]
    elif z.target is aten.view_as_complex.default:
        *rows, k, _ = get_fake(pair, None).shape
        row = call(aten.reshape.default, pair, [*rows, 2 * k])
        parts = [call(aten.slice.Tensor, row, len(rows), i, 2 * k, 2) for i in (0, 1)]
    else:
        parts = [call(aten.select.int, pair, -1, i) for i in (0, 1)]
    if z.op == "placeholder" or z.target is aten.view_as_complex.default:
        lanes, sublanes = int(config.CONFIG_MACHINE.vector_lanes), compiler_contract("scratchpad").SUBLANES
        rows = z.op == "placeholder" or not sublanes <= max(get_fake(z, None).shape[:-1], default=1) < lanes
        for part in parts:
            part.meta["npu_convolution"] = not rows
        for i in (0, 1) if rows else (1,):
            parts[i] = call(aten.clone.default, parts[i])
            parts[i].meta.update(inductor_realize_to_strides=True, npu_own_kernel=True)
    return parts


def _polar_replacement(call, n, pair):
    """polar(abs, angle): its pair is (abs*cos(angle), abs*sin(angle))."""
    r, angle = n.args[:2]
    return _stack_real_imag(call, call(aten.mul.Tensor, r, call(aten.cos.default, angle)),
                 call(aten.mul.Tensor, r, call(aten.sin.default, angle)))


_REPLACEMENTS = {
    "placeholder": _placeholder_replacement,
    aten.polar.default: _polar_replacement,
    aten.view_as_complex.default: _view_as_complex_replacement,
    aten.unsqueeze.default: _unsqueeze_replacement,
    aten.expand.default: _expand_replacement,
    aten.empty_strided.default: _empty_strided_replacement,
    aten.copy.default: _copy_replacement,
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
