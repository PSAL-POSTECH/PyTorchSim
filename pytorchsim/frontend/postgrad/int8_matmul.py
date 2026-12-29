"""An int8 matmul widened to int32, mm(a.to(int32), b.to(int32)), as aten._int_mm(a, b): equal bit for bit, and the
one Inductor has an mm template for."""

import torch

aten, prims = torch.ops.aten, torch.ops.prims


def _int8_source(node):
    """The 2-D int8 value `node` widens to int32, else None."""
    if not isinstance(node, torch.fx.Node) or node.target is not prims.convert_element_type.default:
        return None
    source, dtype = node.args
    value = source.meta.get("val")
    wide = dtype == torch.int32 and value is not None and value.dtype == torch.int8 and value.dim() == 2
    return source if wide else None


def int8_matmul(graph):
    changed = 0
    for node in graph.find_nodes(op="call_function", target=aten.mm.default):
        a, b = map(_int8_source, node.args)
        if a is None or b is None:
            continue
        with graph.inserting_before(node):
            new = graph.call_function(aten._int_mm.default, (a, b))
        new.meta.update(node.meta)
        node.replace_all_uses_with(new)
        graph.erase_node(node)
        changed += 1
    return changed
