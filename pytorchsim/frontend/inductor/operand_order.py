"""The order of what a kernel reads, as XLA's fusion leaves the operands of the instruction it makes: what is fused is
replaced by what it reads, put behind the other operands, in the order of its queue (fusion_order.operands)."""

import math
import operator

import torch
from torch._higher_order_ops import invoke_quant
from torch._inductor.fx_utils import get_fake
from torch._inductor.loop_body import LoopBody
from torch.utils import _pytree as pytree

from pytorchsim.frontend.inductor import (
    fusion_order, kernel_order, matmul_fusion, memory_space_assignment)
from pytorchsim.frontend.postgrad.compute_dot_operands import DOT_OPERANDS, _is_of_a_reduction

aten, MADE_ONCE = torch.ops.aten, torch.ops.torchsim.made_once.default


class OperandOrder:
    """What each scheduler node of `nodes` computes in the post-grad `graph` they were lowered from, and what each node of
    the graph reads once all is fused, `ran` being what fusion_order.run gives for it."""

    def __init__(self, nodes, graph, ran):
        self.parts = [part for node in nodes for part in node.get_nodes()]
        self.makers = {name: part for part in self.parts for name in part.get_buffer_names()}
        self.place = {n: i for i, n in enumerate(graph.nodes)}
        self.fused = fusion_order.operands(graph, ran)
        self.sources = {n.name: n for n in graph.nodes if n.op == "placeholder"}
        self.computes = {}
        for part in self.parts:
            self.computes[part] = self._computed(part)
        self._tell_pieces()
        self.sources |= {name: self.computes[part] for name, part in self.makers.items()}

    def _computed(self, part):
        """The node of the graph whose value the scheduler node `part` computes: the last of those it came from."""
        origin = part.node.get_origin_node() if part.node is not None else None
        origins = [n for n in getattr(part.node, "origins", ()) if n in self.place]
        origin = origin if origin in self.place else max(origins, key=self.place.get, default=None)
        return origin and (self._operand_held(part, origin) or fusion_order.source(origin))

    def _place_of_half(self, name):
        """The place of buffer `name` among those of one node: of the two halves of 64-bit integers the upper first."""
        return not getattr(getattr(self.makers.get(name), "node", None), "is_upper", False), name

    def _operand_held(self, part, origin):
        """The operand of `origin` the scheduler node `part` holds where its size is another than that of `origin`, as
        one Inductor converts to the type of the result in a buffer of its own; None where it holds the result."""
        value, layout = fusion_order.get_fake(origin, None), getattr(part.node, "layout", None)
        if not isinstance(value, torch.Tensor) or layout is None or math.prod(layout.size) == value.numel():
            return None
        names = {dep.name for dep in part.read_writes.reads}
        read = {self.sources.get(name) or self.computes.get(self.makers.get(name)) for name in names}
        return read.pop() if len(read) == 1 and read <= {*map(fusion_order.source, origin.all_input_nodes)} else None

    def _tell_pieces(self):
        """Correct what each part of a concatenation computes: of its pieces that no other node's buffer holds, one each,
        in order, for the parts that read none of them. One concatenation's correction does not change another's."""
        made, told = {*self.computes.values()}, {}
        for n in filter(self._is_joined, made):
            pieces = self.fused.get(n, [])
            parts = [part for part in self.parts if self.computes[part] is n and not {
                self.computes.get(self.makers.get(dep.name)) for dep in part.read_writes.reads}.intersection(pieces)]
            left = [x for x in pieces if x not in made]
            if len(pieces) > 1 and len(left) == len(parts):
                told.update(zip(parts, left))
        self.computes |= told

    @staticmethod
    def _is_loops(part):
        return isinstance(getattr(part, "_body", None), LoopBody)

    @staticmethod
    def _is_joined(n):
        return getattr(n, "target", None) is aten.cat.default

    @staticmethod
    def _is_quant_joined(n):
        """Whether the node `n` computes a concatenation in the dot that reads it (compute_dot_operands)."""
        if getattr(n, "target", None) is not invoke_quant:
            return False
        end, = pytree.tree_leaves(getattr(n.graph.owning_module, n.args[0].target).graph.output_node().args)
        end = fusion_order.source(end)
        while end.target is aten.clone.default:
            end = fusion_order.source(end.args[0])
        return end.target is aten.cat.default

    def _is_taken_in(self, n, dot):
        """Whether the node `n` is a concatenation that the node `dot` alone reads, as it is."""
        return self._is_joined(n) and len(n.users) == 1 and n in self.fused.get(dot, ())

    def _read_by(self, n, read):
        """What the node `n` reads once all is fused, `read` from memory; the last first of a concatenation, in XLA the
        maximum of its padded parts, where the last is fused first, and in the place of a part that is one itself, done
        in the same kernel, what that reads. A slice from further on is one of each part."""
        inputs = self.fused.get(n, [])
        if getattr(n, "target", None) is aten.slice.Tensor and n.args[2] and inputs[0] not in read:
            return self.fused.get(inputs[0], []) if self._is_joined(inputs[0]) else inputs
        if not self._is_joined(n):
            return inputs
        left = []
        for part in inputs[::-1]:
            while part not in read and getattr(part, "target", None) is MADE_ONCE:
                part = fusion_order.source(part.args[0])
            left += self._read_by(part, read) if part not in read and self._is_joined(part) else [part]
        return [*dict.fromkeys(left)]

    def _left(self, n, read, dot=None):
        """The nodes `read` from memory, and `dot`, in the order the kernel of node `n` has them; what the queue leaves
        apart and the kernel computes, as a slice, is fused after the others, the latest first: what it reads goes behind. One
        of several results of a kernel is that kernel's."""
        of_tuple = lambda x: x.args[0] if getattr(x, "target", None) is operator.getitem and x not in read else x
        reads = lambda n: [of if (of := of_tuple(x)) in read else x for x in self._read_by(n, read)]
        left, fused = [*dict.fromkeys(reads(n))], set()
        while inner := [x for x in left if x not in read and x is not dot]:
            latest = max(inner, key=lambda x: self.place.get(x, -1))
            fused.add(latest)
            left.remove(latest)
            left += [x for x in reads(latest) if x not in left and x not in fused]
        return left

    @staticmethod
    def _is_rounded_later(n, dot):
        """Whether the node `n`, which the matmul `dot` is added to, is a reduction's result in bf16 whose rounding XLA
        fuses into the sum after the matmul (matmul_fusion.joins_a_sum_first)."""
        made, value = get_fake(n, None), get_fake(dot, None)
        if dot.target is not aten.mm.default or made.dtype != torch.bfloat16 or made.numel() != value.numel() or not (
                torch.Tag.reduction in getattr(n.target, "tags", ()) or _is_of_a_reduction(n)):
            return False
        return matmul_fusion.joins_a_sum_first(*get_fake(dot.args[0], None).shape, value.shape[-1])

    @staticmethod
    def _is_reduced_first(dot):
        """Whether XLA fuses what reads the result of the matmul `dot` into the reduction behind it before the matmul."""
        if getattr(dot, "target", None) not in DOT_OPERANDS:
            return False
        made, inner = get_fake(dot, None), get_fake(dot.args[DOT_OPERANDS[dot.target][0]], None).shape[-1]
        return not matmul_fusion.joins_a_sum_first(made.numel() // made.shape[-1], inner, made.shape[-1], 1)

    @staticmethod
    def _takes_joined_first(dot, joined):
        """Whether XLA fuses the concatenation `joined`, an operand of the matmul `dot`, into it before the other operand,
        which it fuses too where that is a reshape, and before it fuses the matmul into a reduction: where the
        concatenation fills as many tiles as the other operand, and as the matmul's result, or more."""
        def tiles(x):
            rows = [int(n) for n in get_fake(x, None).shape]
            return kernel_order.tiled_elements(rows, range(len(rows), 0, -1))
        operands = [dot.args[at] for at in DOT_OPERANDS[dot.target]]
        other = next(source for x in operands if (source := fusion_order.source(x)) is not joined)
        is_reshaped = get_fake(other, None).dim() != get_fake(dot, None).dim()
        before_reduction = tiles(dot) <= tiles(joined)
        return is_reshaped and before_reduction and tiles(other) <= tiles(joined), before_reduction

    def _folds_anew(self, parts):
        """Those of a dot's `parts` that reduce what they compute on its result, which others read too: XLA makes one
        instruction of the two after the dot's own fusion."""
        result = next(part for part in reversed(parts) if not part.is_reduction())
        made = {buf.get_name() for buf in result.get_outputs()}
        readers = [part for part in self.parts if made & {dep.name for dep in part.read_writes.reads}]
        return [part for part in readers if part in parts and not {*readers} <= {*parts} and self.computes[result]
                not in map(fusion_order.source, self.computes[part].all_input_nodes)]

    def of(self, node):
        """The buffers the kernel `node` reads, in order: those of the result XLA makes last, which the others join, first;
        of a hand-written one those its `operand_args` name. A dot comes with what its node reads, as its bias, before
        what it reads itself; what is fused into it goes behind the rest, but before it where a reduction reads the
        result, as XLA makes one instruction of the two and numbers it anew; of those in this kernel _folds_anew. What is
        rounded after the dot is fused goes last, as does what a dot reads that goes into a reduction behind the rest
        (_is_reduced_first), and a concatenation the dot alone reads, not broadcast, which XLA fuses into the dot too,
        before the other operand or the reduction where _takes_joined_first."""
        parts = sorted(node.get_nodes(), key=self.parts.index)
        dot = next((part for part in parts if part.is_template()), None)
        if dot is None and not all(map(self._is_loops, parts)):
            return memory_space_assignment.operand_arguments(node)
        folds = self._folds_anew(parts) if dot is not None else []
        parts = [part for part in parts if part not in folds]
        made = {name for part in parts for name in part.get_buffer_names()}
        names = sorted({dep.name for part in parts for dep in part.read_writes.reads}, key=self._place_of_half)
        read = {}
        for name in names:
            if name not in made and self.sources.get(name) is not None:
                read.setdefault(self.sources[name], []).append(name)
        ends = [part for part in parts if not {*names} & set(part.get_buffer_names())]
        lasts = [self.computes[part] for part in ends]
        lasts = sorted(filter(None, lasts), key=lambda n: self.place.get(n, -1), reverse=True)
        buffers = lambda nodes: [name for n in nodes for name in read.get(n, ())]
        if dot is None:
            return [*dict.fromkeys(name for n in lasts for name in buffers(self._left(n, read)))]
        product, given = self.computes[dot], [x.get_name() for x in dot.node.inputs if hasattr(x, "get_name")]
        itself = [name for name in given if name in names and name not in made]
        bias = [n for n in (product, *self.fused.get(product, ())) if n in read]
        around = [*dict.fromkeys(x for n in lasts if n is not product for x in self._left(n, read, product))]
        at = around.index(product) if product in around else 0
        before, after = around[:at], around[at + 1:] if product in around else []
        into = [n for n in self._left(product, read) if n not in bias]
        results = {buf.get_name() for buf in parts[-1].get_outputs()}
        is_reduced = any(part.is_reduction() and results & {dep.name for dep in part.read_writes.reads}
                         for part in self.parts)
        late = [n for n in before if self._is_rounded_later(n, product)]
        before = [n for n in before if n not in late]
        rest = [*into, *after, *late] if is_reduced else [*after, *into, *late]
        joined = [name for name in itself if self._is_taken_in(self.sources.get(name), product)]
        itself = [name for name in itself if name not in joined]
        if ends and all(part.is_reduction() for part in ends) and self._is_reduced_first(product):
            before, rest = [*before, *after], [*into, *late]
        first = [x for x in buffers([*before, *bias]) if x not in itself and x not in joined]
        order = [*dict.fromkeys([*first, *itself, *buffers(rest), *joined])]
        whole = next((n for n in self.fused.get(product, ()) if self._is_taken_in(n, product) or self._is_quant_joined(
            n)), None)
        if whole is None or not ends or not all(part.is_reduction() for part in ends) or self._is_reduced_first(product):
            return order
        pieces = {*joined, *buffers(self._left(whole, read))}
        before_other, before_reduction = self._takes_joined_first(product, whole)
        others = [name for name in order if name not in pieces and name in {*itself, *buffers(into)}]
        early = [] if before_other else others if before_reduction else [name for name in order if name not in pieces]
        return [*early, *(name for name in order if name in pieces), *(
            name for name in order if name not in pieces and name not in early)]
