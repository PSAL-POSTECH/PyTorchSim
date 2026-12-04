"""What npu adds after AOTAutograd (Inductor's post_grad_custom_post_pass): what cannot be seen one op at a
time. How an op is computed is the lowering's call, not a rewrite here.

    fold_view_chains, fold_identity_expands, fold_duplicate_consts   the folds upstream leaves behind
"""

import os

import torch
from torch import fx
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files
from torch._inductor.fx_utils import get_mutated_input_nodes

from pytorchsim.frontend import append_pass, count, is_npu, shape

aten = torch.ops.aten

#: A view's result follows from its own target shape, so it can read past an op that keeps the element order.
#: permute and expand are not in the inner set: they reorder or repeat, and reading past them changes values.
VIEW_OUTER = ("view", "_unsafe_view", "reshape")
VIEW_INNER = ("view", "_unsafe_view", "reshape", "squeeze", "unsqueeze", "alias")
CONSTS = ("arange", "full", "scalar_tensor", "iota")


class _PostGradPass(CustomGraphPass):
    """The folds over one graph's npu nodes; its uuid hashes this file, so an edit is a new cache key."""

    def __call__(self, graph: fx.Graph) -> None:
        folded = fold_view_chains(graph) + fold_identity_expands(graph) + fold_duplicate_consts(graph)
        if folded:
            graph.eliminate_dead_code()
            if graph.owning_module is not None:
                graph.owning_module.recompile()

    def uuid(self):
        return get_hash_for_files((os.path.abspath(__file__),))


pytorchsim_post_grad_pass = _PostGradPass()


def install():
    """Add pytorchsim_post_grad_pass to post_grad_custom_post_pass, after any pass already there."""
    append_pass("post_grad_custom_post_pass", pytorchsim_post_grad_pass)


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
