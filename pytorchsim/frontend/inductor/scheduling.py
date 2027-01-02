"""npu's Inductor backend: NpuScheduling, upstream's Triton scheduling with each kernel planned at codegen, no fusion
of nodes whose axes do not nest, and a buffer for what XLA fuses into no reader (a reduction, what a broadcast reads);
NpuWrapperCodegen, no-op device overrides, the post-grad passes as custom pass."""

import dataclasses
import functools
import itertools
import math
import operator
import sys
import unittest.mock
import weakref

import sympy
import torch
from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor import scheduler as torch_scheduler
from torch._inductor.codegen.common import (
    BackendFeature,
    NoOpDeviceOpOverrides,
    register_backend_for_device,
    register_device_op_overrides,
)
from torch._inductor.codegen.simd import CantSplit, SIMDKernel
from torch._inductor.codegen.triton import PLAIN_REDUCTION_TYPES, FixedTritonConfig, TritonScheduling
from torch._inductor.dependencies import MemoryDep, WeakDep
from torch._inductor.fx_utils import get_node_storage
from torch._inductor.loop_body import LoopBody, MemoryUsageType
from torch._inductor.runtime import hints
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.runtime.runtime_utils import ceildiv, last_power_of_2, next_power_of_2
from torch._inductor.scheduler import BaseSchedulerNode, NopKernelSchedulerNode, Scheduler, SchedulerNode
from torch._inductor.utils import convert_shape_to_inductor, prefix_is_reduction
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._sympy.functions import FloorDiv
from triton._utils import TRITON_MAX_TENSOR_NUMEL

from pytorchsim import config
from pytorchsim.frontend.decomposition import gather_rows
from pytorchsim.frontend.decomposition.softmax import ROW_MAX, joins_matmul, reads_rows, row_loop
from pytorchsim.frontend.inductor import (fusion_order, gather_window, halves, kernel_order, long_division,
                                          memory_space_assignment, operand_order, reduction_window)
from pytorchsim.frontend.inductor.backend_options import TemplateMeta
from pytorchsim.frontend.inductor.kernel import NpuKernel
from pytorchsim.frontend.inductor.templates import chained_mm, mm
from pytorchsim.frontend.inductor.wrapper import NpuWrapperCodegen
from pytorchsim.frontend.postgrad.compute_dot_operands import _is_elementwise, is_padded

logger = config.setup_logger()

FREE_OPS = frozenset(("load", "constant", "index_expr"))
SIBLING_OPERANDS = 19       # xla_tpu_multioutput_fusion_max_operands

EXPENSIVE_OPS = frozenset(("indirect_indexing", "load_seed", "sin", "cos", "tan"))

INDEXING_OPS = tuple(getattr(getattr(torch.ops.aten, name), overload) for name, overload in (
    ("index", "Tensor"), ("_unsafe_index", "Tensor"), ("gather", "default"), ("index_put", "default"),
    ("_unsafe_index_put", "default"), ("index_put_", "default"), *((name + mode, overload) for name, overload in (
        ("scatter", "src"), ("scatter", "value"), ("scatter_add", "default"), ("scatter_reduce", "two"))
        for mode in ("", "_"))))

DIVIDING_OPS = frozenset(("floordiv", "truncdiv", "mod", "remainder", "fmod"))

DIVISIONS = tuple(getattr(torch.ops.aten, name) for name in ("div", "floor_divide", "fmod", "remainder"))

GATHERING_OPS = INDEXING_OPS[:3]

SLICING_OPS = tuple(getattr(getattr(torch.ops.aten, name), overload) for name, overload in (
    ("slice", "Tensor"), ("select", "int"), ("split", "Tensor"), ("split_with_sizes", "default"), ("unbind", "int")))

SCATTERS = (torch.ops.aten.index_put.default, torch.ops.aten.index_put_.default)

JOINING_OPS = (torch.ops.aten.cat.default, torch.ops.aten.constant_pad_nd.default)

RESHAPES = (torch.ops.aten.view.default, torch.ops.aten._unsafe_view.default, torch.ops.aten.reshape.default)
COPIED_VIEWS = (*RESHAPES, torch.ops.aten.permute.default, torch.ops.aten.transpose.int, torch.ops.aten.t.default,
                torch.ops.aten.unsqueeze.default, torch.ops.aten.squeeze.dim, torch.ops.aten.squeeze.dims)

MATMULS = frozenset((torch.ops.aten.mm.default, torch.ops.aten.mm.dtype, torch.ops.aten.addmm.default))

MOVES = memory_space_assignment.FREE_OPS | {"where", "ge", "gt", "le", "lt", "and_", "logical_and", "bitwise_and"}

TILE_AXES = 4
"""The most axes a Triton tile of a loop kernel has."""


def is_whole_tiles(x, whole):
    """Whether the slice `x` is the first elements of `whole` and fills as many tiles on the v6e: XLA makes
    a bitcast of it, no kernel."""
    (_, view), (_, full) = map(ir.as_storage_and_layout, (x, whole))
    if (view.offset, list(view.stride)) != (full.offset, list(full.stride)) or not all(
            isinstance(n, (int, sympy.Integer)) for n in (*view.size, *full.size)):
        return False
    part, every = (kernel_order.tiled_elements([int(n) for n in t.size], full.stride) for t in (view, full))
    return part == every


class Alone(ir.Pointwise):
    """What a kernel computes that nothing is fused with, as XLA's custom calls, gathers and clamps of their indices
    are, and which every kernel reads from memory, even places or a constant, that Inductor would write into each."""

    def num_reads(self):
        """At least one: Inductor inlines a buffer whose kernel reads nothing."""
        return max(1, super().num_reads())


class HighHalf(Alone):
    """The high 32 bits of each 64-bit element of a graph input."""


class Coordinates(ir.Pointwise):
    """The places of a gather or scatter with the coordinates of each as the last dimension, which XLA computes in."""


class Concatenation(ir.Pointwise):
    """The elements of the tensors a cat joins, which a slice of it reads where they lie."""


class Padded(Concatenation):
    """A concatenation each of its readers computes (_install_concatenations), or a part that one cuts of an operand."""


class Strided(ir.Pointwise):
    """Every n-th element of a tensor, which a kernel cuts out for all that read them: XLA lays them out anew between
    the slice and a reader of other tensors too."""


def _gathers_or_scatters(node):
    """Whether a scheduler node loads or stores at computed indices that differ over its loops: a row chosen once for
    the whole kernel is XLA's dynamic-slice or dynamic-update-slice."""
    body = getattr(node, "_body", None)
    if not isinstance(body, LoopBody):
        return isinstance(getattr(node.node, "data", None), ir.Scatter)
    loops = {v for some in body.vars for v in some}
    symbols = {symbol for usage in (MemoryUsageType.LOAD, MemoryUsageType.STORE) for access in body.memory_usage[usage]
               for symbol in body.indexing_exprs[access.index_name].free_symbols & set(body.indirect_vars)}
    return any(not memory_space_assignment.is_steady(body, symbol, dict.fromkeys(loops)) for symbol in symbols)


def _writes_as_is(node):
    """Whether a scheduler node writes a tensor in memory, nothing computed on it, into a part of another."""
    made = getattr(node.node, "data", None)
    return isinstance(made, ir.Scatter) and made.inner_fn_opcount().used_ops <= {"load"}


def _is_long_divisor(value, dtype):
    """Whether a division of `dtype` integers by the constant `value` is one XLA writes out bit by bit on a TPU, about
    1,700 instructions: a 64-bit one by no power of two."""
    return dtype == torch.int64 and isinstance(value, int) and abs(value).bit_count() != 1


def _long_divisions(nodes):
    """How many divisions of _is_long_divisor the loops of scheduler `nodes` compute, one for both halves of a value."""
    made = {}
    for node in nodes:
        body = getattr(node, "_body", None)
        if not isinstance(body, LoopBody):
            continue
        blocks = (body.root_block, *body.subblocks.values())
        count = sum(n.target in DIVIDING_OPS and isinstance(n.args[-1], torch.fx.Node)
                    and n.args[-1].target == "constant" and _is_long_divisor(*n.args[-1].args[-2:])
                    for block in blocks for n in block.graph.nodes)
        value = halves.value_of(node.node) or node
        made[value] = max(count, made.get(value, 0))
    return sum(made.values())


def _are_halves(nodes):
    """Whether scheduler `nodes` are the two loops that make the halves of one value of 64-bit integers."""
    return len(nodes) == 2 and all(type(n) is SchedulerNode and not n.is_template() for n in nodes) and (
        halves.of_one_value(*(n.node for n in nodes)))


def _divides_long(node):
    """Whether what FX node `node` computes inline, each step the one reader of the last, holds such a division."""
    if node.op != "call_function" or torch.Tag.pointwise not in getattr(node.target, "tags", ()):
        return False
    if node.target.overloadpacket in DIVISIONS and len(node.args) > 1 and _is_long_divisor(
            node.args[1], getattr(node.meta.get("val"), "dtype", None)):
        return True
    return any(len(x.users) == 1 and _divides_long(x) for x in node.all_input_nodes)


def _repeats(node2, node1):
    """Whether node2 reads a tensor of several elements that node1 makes once for each step of a loop of its own."""
    made = {name for n in node1.get_nodes() for name in n.get_buffer_names()
            if V.graph.scheduler.name_to_buf[name].node.get_numel() != 1}
    for body in (n._body.merge_loops() for n in node2.get_nodes() if isinstance(getattr(n, "_body", None), LoopBody)):
        loops = {v for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns) if n != 1}
        if any(not loops <= index.free_symbols for name in made for index in body.get_all_read_expr(name)):
            return True
    return False


def split(lengths, cores):
    """{prefix: (programs, piece)} of the pointwise axes `lengths`, outermost first: an axis takes
    min(len, cores left) programs in pieces of cdiv(len, programs), and leaves the cores it did not use to the
    next. An axis of unknown length is one piece."""
    out = {}
    for prefix, n in lengths.items():
        piece = ceildiv(n, min(n, cores)) if isinstance(n, int) else n
        programs = ceildiv(n, piece) if isinstance(n, int) else 1
        out[prefix] = (programs, piece)
        cores //= programs
    return out


def _most_elements(lengths):
    """The most elements of a block over the axes `lengths`: Triton's own limit for a reduction, and Inductor's lower
    one for a pointwise kernel."""
    return TRITON_MAX_TENSOR_NUMEL if any(map(prefix_is_reduction, lengths)) else hints.TRITON_MAX_TENSOR_NUMEL


def blocks(lengths, lane, lanes, halve=True):
    """{prefix: block} of the axes `lengths`, outermost first, as PTB places them: the axes inside the lane axis (the
    outermost of length above one; those outside it 1) filled innermost-out within one lane's `lane` elements, a
    power of two over each or the largest left, which it loops over; the lane axis over `lanes` with what is left.
    Where that does not divide the lane axis, `halve` halves the pointwise axes inside instead, outermost first, until
    it is whole: PTB cuts a whole block to the axis's length, and computes the end of a last block in vain."""
    prefixes, most = list(lengths), _most_elements(lengths)
    at = next((i for i, p in enumerate(prefixes) if lengths[p] != 1), 0)
    out, budget = {}, max(min(lane, most), 1)
    for prefix in reversed(prefixes[at + 1:]):
        n = lengths[prefix]
        out[prefix] = min(next_power_of_2(n) if isinstance(n, int) else budget, last_power_of_2(budget))
        budget //= out[prefix]
    inner = math.prod(out.values())
    room = max(min(lane // inner * lanes, most // inner), 1)
    n = lengths[prefixes[at]]
    out[prefixes[at]] = min(next_power_of_2(n) if isinstance(n, int) else room, last_power_of_2(room))
    if halve and isinstance(n, int) and n % out[prefixes[at]]:
        short, cut = next_power_of_2(n) // out[prefixes[at]], {}
        for prefix in prefixes[at + 1:]:
            if not prefix_is_reduction(prefix) and lengths[prefix] == out[prefix]:
                cut[prefix] = min(short, out[prefix])
                short //= cut[prefix]
        if short == 1:
            out = {p: b // cut.get(p, 1) for p, b in out.items()}
            out[prefixes[at]] = next_power_of_2(n)
    return {**dict.fromkeys(prefixes[:at], 1), **out}


def minor_axis(nodes, lengths, lanes, slots=()):
    """The axis of `lengths` the lanes take in the reductions `nodes`, as XLA lays a reduce's operand: the one walking
    the dimension over the lanes of the widest read, where that is one of `slots`, else the one the read steps by least
    in memory (row-major, a reduced axis no exception), of at least lanes / 4 elements; or None."""
    axes = [p for p, n in lengths.items() if n != 1]
    widest, minor, real = 0, None, V.graph.scheduler.mutation_real_name
    for body in (n._body.merge_loops() for n in nodes):
        loops = [(v, n) for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns) if n != 1]
        if [n for _, n in loops] != [lengths[p] for p in axes] or not all(isinstance(lengths[p], int) for p in axes):
            continue
        for entry in body.memory_usage[MemoryUsageType.LOAD]:
            name = real.get(entry.buffer_name, entry.buffer_name)
            strides = V.graph.sizevars.stride_vars(body.indexing_exprs[entry.index_name], [v for v, _ in loops])
            read = [(s, p) for s, p in zip(strides, axes) if s != 0]
            width = math.prod(lengths[p] for _, p in read)
            if width > widest and all(s.is_Integer for s, _ in read):
                at, widest = memory_space_assignment.slot_layout(name) if name in slots else None, width
                over = [p for s, p in read if at and (s, lengths[p]) == (at.step, at.columns)]
                minor = next((p for p in over or [p for _, p in sorted(read)] if lengths[p] * 4 >= lanes), None)
    return minor


def minor_blocks(lengths, minor, lane, lanes):
    """`blocks` with the lanes on the axis `minor`: a reduction whole over them (each lane reduces its share, the lanes'
    partials are folded once), any other axis one element a lane; every other axis innermost-out within one lane; then
    what is left to `minor`."""
    whole = next_power_of_2(lengths[minor])
    room = last_power_of_2(max(min(lane * lanes, _most_elements(lengths)), 1))
    out = {minor: min(whole, room if prefix_is_reduction(minor) else lanes)}
    budget = max(min(lane * lanes // max(out[minor], lanes), room // out[minor]), 1)
    for prefix in reversed([p for p in lengths if p != minor]):
        out[prefix] = min(next_power_of_2(lengths[prefix]), last_power_of_2(budget))
        budget //= out[prefix]
    out[minor] = min(whole, out[minor] * last_power_of_2(budget))
    return {p: out[p] for p in lengths}


def walked_axes(nodes, names, lengths):
    """{buffer: the axes of `lengths` its index walks} of each of the buffers `names` that the loops `nodes` access:
    every axis where an index is taken from another buffer, or the loops are not the kernel's."""
    axes = [p for p, n in lengths.items() if n != 1]
    kept = [p for p in axes if not prefix_is_reduction(p)]
    walked = {name: set() for name in names}
    for body in (n._body.merge_loops() for n in nodes):
        loops = [(v, n) for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns) if n != 1]
        own = next((some for some in (axes, kept) if [lengths[p] for p in some] == [n for _, n in loops]), None)
        steady = {v for vs in body.vars for v in vs}
        for entry in (e for entries in body.memory_usage.values() for e in entries if e.buffer_name in walked):
            used = body.indexing_exprs[entry.index_name].free_symbols
            walked[entry.buffer_name].update(
                axes if own is None or not used <= steady else (p for p, (v, _) in zip(own, loops) if v in used))
    return walked


def lane_bytes(walked, plan, lane_axis, lanes):
    """The bytes of a lane that the tiles of the buffers `walked` (walked_axes) take at the blocks `plan`, `lane_axis`
    over the lanes."""
    return sum(V.graph.get_dtype(name).itemsize
               * math.prod(ceildiv(plan[p], lanes) if p == lane_axis else plan[p] for p in axes)
               for name, axes in walked.items())


def block_plans(lengths, lane, lanes, minor=None, halve=True):
    """`blocks`, or `minor_blocks` of the axis `minor`, of a lane of `lane` elements, then of half as many, and so on to
    one: each different plan once."""
    plans = []
    while lane >= 1:
        plan = minor_blocks(lengths, minor, lane, lanes) if minor else blocks(lengths, lane, lanes, halve)
        if plan not in plans:
            plans.append(plan)
        lane //= 2
    return plans


def whole_plans(lengths, lane, lanes):
    """`block_plans` of the reduced axes within what the pointwise ones, a block each, leave of a lane of `lane` elements;
    none where they leave nothing or an axis's length is unknown."""
    reduced = {p: n for p, n in lengths.items() if prefix_is_reduction(p)}
    if not reduced or not all(isinstance(n, int) for n in lengths.values()):
        return []
    whole = {p: next_power_of_2(n) for p, n in lengths.items() if p not in reduced}
    size = math.prod(whole.values())
    room = min(lane // ceildiv(size, lanes), TRITON_MAX_TENSOR_NUMEL // size)
    return [{**whole, **plan} for plan in block_plans(reduced, room, 1)]


def one_each(axes, ranges, reduction_numel):
    """Whether a node's `ranges` take the kernel `axes` one each, so its index needs no division of an axis."""
    groups = [*axes[0], *axes[1]]
    try:
        placed, _ = SIMDKernel._split_iteration_ranges(
            groups, SIMDKernel.prepare_split_iteration_lengths(groups, ranges, reduction_numel))
    except CantSplit:
        return False
    return all(len(p) <= 1 for p in placed)


def divides_axis(layout, ranges):
    """Whether a loop of `ranges` that writes a tensor of `layout` ends inside one of its axes, which a kernel that
    walks those axes would address through // and %. One over several axes at once does not, nor one that ends at whole
    rounds of the lanes in the last axis, a head's features of a row of all heads', whose registers are the loop's."""
    def ends(sizes):
        return set(itertools.accumulate((n for n in reversed(sizes) if n != 1), operator.mul))
    axes = sorted(zip(layout.stride, layout.size), key=lambda a: int(a[0]), reverse=True)
    inside = ends([n for sizes in ranges for n in sizes]) - ends([n for _, n in axes])
    row = next((n for _, n in reversed(axes) if n != 1), 1)
    return any(end > row or end % config.CONFIG_MACHINE.vector_lanes for end in inside)


class NpuScheduling(TritonScheduling):
    """Upstream's scheduling, generating NpuKernels; no foreach kernel, whose programs are every tensor's blocks
    side by side and not a core's work each."""

    kernel_type = NpuKernel
    backend_features = TritonScheduling.backend_features - {BackendFeature.FOREACH}

    def can_fuse(self, node1, node2):
        """Upstream's answer, and no unless one node's merged ranges are axes every other node's ranges take one
        each: those are the kernel's axes, and a node that divides one would address through // and %. No either where
        one is Alone. The axes of a template are its output's, for the loops that follow it; what computes an operand
        divides none of the operand's. A dot's own operand (compute_dot_operands) goes into that dot alone. What joins a
        template that reduces its output is asked of the kernel without the reduction, and must leave room for what is
        folded. What one broadcasts of what the other makes is fused into no reader, and neither a copy to other lanes
        (but with another such, _moves_for_one) nor a node the post-grad passes gave a kernel of its own joins any, but
        for the reduction of a copied part (_folds_copy). No kernel holds two long divisions (_is_long_divisor), as no
        fusion of XLA's. The maxima of the rows a dot makes are computed in its kernel only where attention_fusion.py
        has them there (joins_matmul)."""
        if any(map(_is_alone, (*node1.get_nodes(), *node2.get_nodes()))) and not _folds_copy(node1, node2):
            return False
        own = [not n.is_template() and not V.graph.invoke_quant_ops.isdisjoint(n.get_operation_names())
               for n in (node1, node2)]
        if own[1] or own[0] and not node2.is_template():
            return False
        if _repeats(node2, node1) or _repeats(node1, node2):
            return False
        nodes = [*node1.get_nodes(), *node2.get_nodes()]
        if any(isinstance(getattr(n.node, "data", None), Alone) for n in nodes) or _long_divisions(nodes) > 1:
            return False
        template = next((i for i, n in enumerate(nodes) if n.is_template()), None)
        if template is not None and not all(map(joins_matmul, nodes[template + 1:])):
            return False
        if template is not None and mm.reduces(nodes):
            if not self._joins_template(node1, node2) or not mm.holds_folded(nodes):
                return False
        elif not super().can_fuse(self._ahead_of(node2, node1), node2):
            return False
        if any(memory_space_assignment.copies_to_other_lanes(node) for node in nodes) and not _moves_for_one(
                self.scheduler, node1, node2):
            return False
        if not all(type(n) is SchedulerNode for n in nodes):
            return True
        if template is not None:
            render = nodes[template].node
            taken = {x.get_name(): x.get_layout() for x in render.inputs}
            if any(n.node.get_name() in taken and divides_axis(taken[n.node.get_name()], n._body.merge_loops().sizes)
                   for n in nodes[:template]):
                return False
            return all(self._walks_output(nodes[template], n) for n in nodes[template + 1:] if not n.is_reduction())
        _, (_, reduction_numel) = max(nodes, key=lambda n: int(n.is_reduction())).group
        ranges = [n._body.merge_loops().sizes for n in nodes]
        return any(all(one_each(axes, r, reduction_numel) for r in ranges) for axes in ranges)

    @staticmethod
    def _ahead_of(node, group):
        """What upstream's can_fuse takes for the kernel `group` before `node`: its template where loops of an operand come
        first, whose size it else takes for the kernel's; the group where `node` reads one of these."""
        nodes = group.get_nodes()
        at = next((i for i, n in enumerate(nodes) if n.is_template()), 0)
        operands = {name for n in nodes[:at] for name in n.get_buffer_names()}
        return nodes[at] if at and operands.isdisjoint(node.used_buffer_names()) else group

    @staticmethod
    def _walks_output(template, node):
        """Whether each axis of the loop `node` is one of the output of the scheduler node `template`."""
        sizes = [n for n in template.node.get_layout().size if n != 1]
        return one_each((sizes, []), node._body.merge_loops().sizes, 1)

    def can_follow(self, template, node):
        """Whether a kernel can compute the loop `node` behind `template`, even one that makes another dot's operand."""
        return super().can_fuse(template, node) and self._walks_output(template, node)

    def _joins_template(self, node1, node2):
        """Upstream's can_fuse of two kernels, one a template's that reduces its output, asked of its template and what
        computes the operand node1 is part of; a kernel does not read back what it reduced."""
        if node1.is_template():
            template = next(n for n in node1.get_nodes() if n.is_template())
            reduced = {name for n in node1.get_nodes() if n.is_reduction() for name in n.get_buffer_names()}
            return (not node2.is_reduction() and reduced.isdisjoint(node2.used_buffer_names())
                    and super().can_fuse(template, node2))
        made = node1.get_buffer_names()
        return all(super(NpuScheduling, self).can_fuse(node1, n) for n in node2.get_nodes()
                   if n.is_template() or not made.isdisjoint(n.used_buffer_names()) and not n.is_reduction())

    def can_fuse_reduction_epilogue(self, node1, node2):
        """Whether node2, one reduction, folds the rows or the batch of the output of the mm template of node1
        (mm.folded_axis), in a tile there is room for (mm.holds_folded). XLA fuses such a reduction into the dot that
        makes its operand, which has the parts of a row for a dimension unless a bias is added before the view, but one
        of several that read it, none computed from it, into the others. None that reads what another kernel computes
        from node1, of which Inductor asks no more. One of the rows' maxima only where attention_fusion.py has them
        there (joins_matmul)."""
        nodes, scheduler = node1.get_nodes(), self.scheduler
        if not joins_matmul(node2):
            return False
        if not any(n.is_template() for n in nodes) or not _is_reduction(node2) or mm.reduces(nodes) or not isinstance(
                node2.node.data, ir.Reduction) or node2.node.data.reduction_type not in PLAIN_REDUCTION_TYPES:
            return False
        others = {scheduler.mutation_renames.get(dep.name, dep.name) for dep in node2.unmet_dependencies}
        makers = [scheduler.name_to_buf[name].defining_op_name() for name in others - node1.get_buffer_names()]
        if any(node1.get_operation_names() & scheduler.name_to_fused_node[maker].ancestors for maker in makers):
            return False
        axis, template = mm.folded_axis(nodes, node2), next(n.node for n in nodes if n.is_template())
        if axis is None:
            return False
        reads = node2._body.get_all_read_expr
        if (axis == -1 and node2.group[1][1] != template.get_layout().size[-1]
                and not (len(template.inputs) == 2 and reads(template.get_name()))):
            return False
        made = {name for n in nodes if n.is_template() or not n.is_reduction() for name in n.get_buffer_names()}
        if any(_is_reduction(user.node) and user.node is not node2
               and user.node.ancestors.isdisjoint(node2.get_operation_names())
               for name in made if reads(name) for user in self.scheduler.name_to_buf[name].users):
            return False
        return mm.holds_folded([*nodes, node2])

    def can_fuse_horizontal(self, node1, node2):
        """can_fuse, and no when either convolves, when either of two siblings, not _are_halves, gathers, scatters or
        writes a row of memory, or one only slices and the other computes more (_slices_beside), when they read no tensor
        (but a truth value) in common (but _moves_for_one), no two results have the same _computed_type and
        _computed_dimensions (without those of one element where they are columns, _reads_column), or they read more
        than SIBLING_OPERANDS: as in XLA, whose sibling fusion takes none of them. Inductor asks here for a reduction
        and what reads it too."""
        read = lambda a, b: not a.get_buffer_names().isdisjoint(b.used_buffer_names())
        nodes = (*node1.get_nodes(), *node2.get_nodes())
        if any(map(_convolves, nodes)):
            return False
        if not read(node1, node2) and not read(node2, node1) and not _moves_for_one(self.scheduler, node1, node2):
            sizes = [{(_computed_type(b.node), len(size) if _reads_column(n) else rank, *size) for n in node.get_nodes()
                      for b in n.get_outputs() if _is_read_outside(b, node)
                      for rank, *size in [_computed_dimensions(b.node)]} for node in (node1, node2)]
            operands = [{dep.name for dep in node.read_writes.reads if not _is_truth(dep.name)}
                        for node in (node1, node2)]
            if any(a.isdisjoint(b) for a, b in (operands, sizes)) or not _are_halves(nodes) and any(
                    _gathers_or_scatters(n) or _writes_as_is(n) for n in nodes):
                return False
            if not _are_halves(nodes) and not all(map(_slices_alone, (node1, node2))) and any(
                    _only_converts(n) or _only_repeats(n) or _slices_beside(n, other)
                    for n, other in ((node1, node2), (node2, node1))):
                return False
            if _operands(nodes) > SIBLING_OPERANDS:
                return False
        return self.can_fuse(node1, node2)

    def can_fuse_vertical(self, node1, node2):
        """can_fuse, and no when node2 scatters or convolves, reads node1's output in another order than it writes its
        own (_reorders), or reads node1's reduction or its conversion, unless all node2 does is convert a reduction: as
        in XLA, a scatter reads its operands from memory, and a convolution what others read too, a copy that reorders a
        tensor is fused into no producer, and a reduction, which its kernel writes converted, is fused into no reader,
        nor a reduction behind a reshape of what it reads (made_once). Nor is a transpose fused into a dot, whose
        windows would each turn it, nor what computes on a tensor, no dot's result, whose batches and rows lie in
        another order: XLA fuses the copy that turns them, and nothing before it. Nor is what one dot alone reads fused
        into the dot before it. A row's maximum is computed before no dot whose tile has a part of the row. What a
        post-grad pass has readers take from memory is fused into none, and no reduction beside one of another type."""
        if len({_computed_type(n.node) for n in (*node1.get_nodes(), *node2.get_nodes()) if _is_reduction(n)}) > 1:
            return False
        if any(map(_is_read_from_memory, node1.get_nodes())):
            return False
        if node1.is_template() and _is_dot_input(node2):
            return False
        if any(isinstance(getattr(n.node, "data", None), ir.Scatter) or _convolves(n) for n in node2.get_nodes()):
            return False
        ends = {name for n in node1.get_nodes() if _is_reduction(n) or self._converts_reduction(n)
                for name in n.get_buffer_names()}
        if (any(dep.name in ends for dep in node2.unmet_dependencies)
                and not all(self._converts_reduction(n) for n in node2.get_nodes())):
            return False
        if node2.is_template() and all(type(n) is SchedulerNode and not n.is_template() and not _reads_assigned(n)
                                       and memory_space_assignment.transposes(n._body) for n in node1.get_nodes()):
            return False
        if not _takes_in(node1, node2):
            return False
        made = {name for n in node1.get_nodes() for name in n.get_buffer_names()}
        dots = {name for name, x in V.graph.name_to_buffer.items() if isinstance(x, ir.TemplateBuffer)}
        if node2.is_template() and any(_reorders(n, n.used_buffer_names() - made - dots, free=2)
                                       for n in node1.get_nodes() if not _reads_assigned(n)):
            return False
        if node2.is_template() and any(map(reads_rows, node1.get_nodes())) and not mm.holds_operand_rows(node2, node1):
            return False
        if any(map(_is_strided, node1.get_nodes())) and len({dep.name for dep in node2.read_writes.reads}) > 1:
            return False
        if any(_reorders(n, made) for n in node2.get_nodes()):
            return False
        viewed = made & getattr(V.graph, "npu_viewed", set())
        if any(_is_reduction(n) and not viewed.isdisjoint(n.used_buffer_names()) for n in node2.get_nodes()):
            return False
        return self.can_fuse(node1, node2)

    def get_fusion_pair_priority(self, node1, node2):
        """A matmul or a convolution takes what computes on its result before a kernel without one does, as in XLA's
        programs. Of two whose results one loop reads, the one that computes an operand takes it (_computes_operand)."""
        if node1.is_template() and not node2.is_template():
            taker, rivals = node1.get_template_node(), [
                x for name in node2.used_buffer_names()
                if isinstance(x := V.graph.name_to_buffer.get(name), ir.TemplateBuffer)]
            return int(taker in rivals and not _computes_operand(self.scheduler, taker)
                       and any(_computes_operand(self.scheduler, x) for x in rivals))
        return int(not node2.is_template())

    def _converts_reduction(self, node):
        """Whether node's whole body is one load of a reduction's result, its to_dtype or its logical_not, by which
        Inductor writes an all as an any, and one store."""
        if type(node) is not SchedulerNode or node.is_template() or node.is_reduction():
            return False
        body = node._body
        loads = body.memory_usage[MemoryUsageType.LOAD]
        if not (len(loads) == 1 and len(body.memory_usage[MemoryUsageType.STORE]) == 1 and len(body.submodules) == 1
                and (body.has_op("to_dtype") or body.has_op("logical_not"))
                and body.root_block.contains_only_ops(("load", "to_dtype", "logical_not", "store"))):
            return False
        source = self.scheduler.name_to_buf.get(loads[0].buffer_name)
        return source is not None and _is_reduction(source.defining_op)

    @staticmethod
    def is_own_buffer(made, broadcast):
        """Whether `made`, no buffer yet, is one where it is read again. Through a broadcast: whatever is computed, as
        XLA fuses no operand of a broadcast, but one element, which a kernel computes once either way. By several
        readers: what XLA's IsExpensive names; the rest is computed in each."""
        if not isinstance(made, ir.Pointwise) or isinstance(made, (halves.Joined, Padded)) or all(
                n == 1 for n in made.get_size()):
            return False
        used = made.inner_fn_opcount().used_ops
        return not FREE_OPS.issuperset(used) if broadcast else not EXPENSIVE_OPS.isdisjoint(used)

    def codegen_template(self, template_node, epilogue_nodes, prologue_nodes, **kwargs):
        """Upstream's; the kernel of two matmuls is the last one's, what makes its A no prologue of it: the loops that
        compute a tensor either reads are, and the rest goes with its epilogue (NpuTemplateKernel tells them apart)."""
        inner, outer = memory_space_assignment.made_inside([*prologue_nodes, template_node, *epilogue_nodes])
        if inner:
            first, last = (next(i for i, n in enumerate(nodes) if n.is_template()) for nodes in (inner, outer))
            template_node, prologue_nodes = outer[last], [*inner[:first], *outer[:last]]
            epilogue_nodes = [*inner[first:], *outer[last + 1:]]
        return super().codegen_template(template_node, epilogue_nodes, prologue_nodes, **kwargs)

    def _codegen_single_template(self, kernel, render, template_node, epilogue_nodes, prologue_nodes, **kwargs):
        """Upstream's, at a tile that fits what is fused, and the kernel's triton_meta preset so PTB's options join it
        when its decorator renders. A kernel of two matmuls reads the tensors of both."""
        node = V.graph.scheduler.current_node
        matmuls = [template_node, *(n for n in epilogue_nodes if n.is_template())]
        render = chained_mm.fit(kernel, node) if len(matmuls) > 1 else mm.fit(kernel, render, node)
        kernel.triton_meta = TemplateMeta(
            kernel, {name for n in epilogue_nodes for made in n.get_outputs() for name in made.get_mutations()})
        read = set().union(*(n.used_buffer_names() for n in matmuls))
        with unittest.mock.patch.object(template_node, "used_buffer_names", lambda: read):
            return super()._codegen_single_template(
                kernel, render, template_node, epilogue_nodes, prologue_nodes, **kwargs)

    def create_kernel_choices(self, kernel_features, kernel_args, kernel_kwargs):
        """One kernel, planned here as a fixed config: its pointwise axes split over the cores, and XLA's window
        (reduction_window) over axes it ends in, or a block per axis within the scratchpad its buffers share; also at
        smaller blocks (`smaller`), which FirstFit builds when it does not fit. Persistent if reduced axes fit whole."""
        if any(node.is_split_scan() for node in kernel_features.scheduler_nodes()):
            return super().create_kernel_choices(kernel_features, kernel_args, kernel_kwargs)
        lengths = {p: max(int(n), 1) if isinstance(n, (int, sympy.Integer)) else n
                   for p, n in kernel_args[0].items()
                   if kernel_features.is_reduction() or not prefix_is_reduction(p)}
        lengths = self._loops_apart(kernel_features, lengths)
        cores = DeviceProperties.create(V.graph.get_current_device_or_throw()).multi_processor_count
        self.kernel_type.apply_feature_required_overrides(kernel_features, kernel_kwargs)
        cut = split({p: n for p, n in lengths.items() if not prefix_is_reduction(p)}, cores)
        gathered = gather_window.plans(kernel_features, {p: cut[p][1] if p in cut else n for p, n in lengths.items()})
        lengths, plans, past = not gathered and self._windows(kernel_features, lengths) or (lengths, None, {})
        npu_split = split({p: n for p, n in lengths.items() if not prefix_is_reduction(p)}, cores)
        pieces = {p: npu_split[p][1] if p in npu_split else n for p, n in lengths.items()}
        kernels = []
        for steps in plans or self._block_plans(kernel_features, lengths, pieces, gathered):
            steps = {p: min(n, pieces[p]) if isinstance(pieces[p], int) else n for p, n in steps.items()} \
                if plans else steps
            block = {p: next_power_of_2(n) for p, n in steps.items()}
            kwargs = {**kernel_kwargs, "npu_split": npu_split, "npu_steps": steps, "npu_past": past}
            if kernel_features.is_reduction():
                persistent = kwargs.setdefault("override_persistent_reduction", all(
                    isinstance(n, int) and steps[p] >= n
                    for p, n in lengths.items() if prefix_is_reduction(p)))
                if persistent:
                    block = {p: b for p, b in block.items() if not prefix_is_reduction(p)}
            kwargs["fixed_config"] = FixedTritonConfig({f"{p.upper()}BLOCK": b for p, b in block.items()})
            tiling = {p: sympy.sympify(n) for p, n in lengths.items()}
            kernels += super().create_kernel_choices(kernel_features, [tiling, *kernel_args[1:]], kwargs)
        kernels[0].smaller = kernels[1:]
        return kernels[:1]

    def _loops_apart(self, features, lengths):
        """The kernel axes `lengths`, or, where a loop of the kernel has one more than upstream makes axes and the others
        go over the same, an axis for each of its loops."""
        nodes = [] if features.is_reduction() else [*features.scheduler_nodes()]
        most = max((n.get_ranges()[0] for n in nodes), key=len, default=())
        if len(most) != TILE_AXES or not all(isinstance(size, (int, sympy.Integer)) for size in most) or not all(
                self.kernel_type.is_compatible(most, n.get_ranges()) for n in nodes):
            return lengths
        return dict(zip("wzyx", map(int, most)))

    @staticmethod
    def _windows(features, lengths):
        """reduction_window.plan, of the windows that loops_over_lanes takes; None for none."""
        return reduction_window.plan(features, lengths, lambda axes, steps: memory_space_assignment.loops_over_lanes(
            V.graph.scheduler.current_node, steps, axes, config.CONFIG_MACHINE.vector_lanes))

    @staticmethod
    def _block_plans(features, lengths, pieces, gathered):
        """The blocks to try, largest first, of a kernel no window is found for, `pieces` of its axes `lengths` a
        core: those of a gather of whole rows (gather_window) first; last those with the lanes along each long axis in
        turn, where slots allow no other; whole over the rows a row_max reads (reads_rows), the last axis where the
        kernel reduces."""
        machine = config.CONFIG_MACHINE
        held = sum(V.graph.get_dtype(name).itemsize for name in features.buf_accesses())
        minor = minor_axis(features.reduction_nodes(), lengths, machine.vector_lanes,
                           memory_space_assignment.held_in_scratchpad(V.graph.scheduler.current_node)[0])
        lane = max(machine.spad_budget // held, 1)
        walked = walked_axes(features.scheduler_nodes(), features.buf_accesses(), lengths)
        lane_axis = minor or next((p for p, n in pieces.items() if n != 1), None)
        plans, unhalved = (
            [plan for plan in block_plans(pieces, machine.spad_budget, machine.vector_lanes, minor, halve)
             if lane_bytes(walked, plan, lane_axis, machine.vector_lanes) <= machine.spad_budget]
            for halve in (True, False))
        plans = gathered + [p for p in plans if p not in gathered]
        by_axis = [block_plans(pieces, lane, machine.vector_lanes, p) for p, n in pieces.items()
                   if isinstance(n, int) and n >= machine.vector_lanes and not prefix_is_reduction(p)]
        tries = [plans, unhalved, whole_plans(pieces, lane, machine.vector_lanes), *by_axis]
        if any(map(reads_rows, features.scheduler_nodes())):
            body = next(n._body.merge_loops() for n in features.scheduler_nodes() if reads_rows(n))
            loops = [v for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns) if n != 1]
            axes = [p for p in lengths if lengths[p] != 1]
            rows = axes[-1] if features.reduction_nodes() or len(axes) != len(loops) else axes[
                loops.index(row_loop(body))]
            tries = [[p for p in some if p[rows] >= pieces[rows]] for some in tries]
            if not any(tries):
                raise RuntimeError(f"no block of whole rows of {pieces[rows]} fits {features.scheduler_nodes()}")
        return next((taken for some in tries if (
            taken := [p for p in some if memory_space_assignment.loops_over_lanes(
                V.graph.scheduler.current_node, p, pieces, machine.vector_lanes)])), next(filter(None, tries), [])[:1])

    def codegen_node_schedule_with_kernel(self, node_schedule, kernel):
        """Upstream's, for the kernel and its smaller ones; one that would not take the kernel's own launch (other
        arguments, or another buffer kept inside the kernel) is dropped. No output is written in place of an input where
        the kernel has tensors in both memories: an argument is in one."""
        in_place = inductor_config.inplace_buffers and memory_space_assignment.in_one_memory(
            V.graph.scheduler.current_node)
        with inductor_config.patch(inplace_buffers=in_place):
            super().codegen_node_schedule_with_kernel(node_schedule, kernel)
        smaller, kernel.smaller = getattr(kernel, "smaller", ()), []
        for other in smaller:
            with inductor_config.patch(inplace_buffers=in_place):
                super().codegen_node_schedule_with_kernel(node_schedule, other)
            if _launch(other) == _launch(kernel):
                kernel.smaller.append(other)
            else:
                logger.info("[first_fit] blocks %s dropped: another launch", other.fixed_config.config)


def _reorders(node, names, free=0):
    """Whether the loop `node` reads a buffer of `names` along its axes in another order than it writes its output, but
    for the order of the output's last `free` axes among themselves."""
    if node.is_template() or not isinstance(node._body, LoopBody):
        return False
    body, axes = node._body, _loop_axes(node._body)
    start = {v: 0 for vs in body.vars for v in vs}
    steps = {kind: [[index.subs({**start, v: unit}) - index.subs(start) for v, unit in axes]
                    for index in (sympy.sympify(body.indexing_exprs[e.index_name])
                                  for e in body.memory_usage[kind] if e.buffer_name in held)]
             for kind, held in ((MemoryUsageType.LOAD, names), (MemoryUsageType.STORE, node.get_buffer_names()))}
    for read, write in itertools.product(*steps.values()):
        both = sorted((int(by), int(to)) for by, to in zip(read, write) if all(x.is_Integer and x for x in (by, to)))
        last = sorted(to for _, to in both)[:free]
        if any(a[1] > b[1] and not (a[1] in last and b[1] in last) for a, b in itertools.combinations(both, 2)):
            return True
    return False


def _loop_axes(body):
    """[(loop variable, positions a step)] of the axes `body` walks: a loop Inductor merged of several is as many, cut
    where an index takes a quotient or a remainder of its position."""
    hint, axes = V.graph.sizevars.optimization_hint, []
    parts = [part for index in body.indexing_exprs.values()
             for part in sympy.sympify(index).atoms(FloorDiv, ir.ModularIndexing)]
    for v, n in ((v, int(hint(n))) for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns)):
        cuts = {1, n}
        for part in parts:
            if part.args[0] == v and all(x.is_Integer for x in part.args[1:]):
                cuts |= {int(part.args[1]), math.prod(map(int, part.args[1:]))}
        cuts = sorted(x for x in cuts if x <= n)
        if any(high % low for low, high in itertools.pairwise(cuts)):
            cuts = [1, n]
        axes += [(v, low) for low, high in itertools.pairwise(cuts) if high > low]
    return axes


def _operands(nodes):
    """The tensors scheduler nodes `nodes` read and do not make, each part one of them cuts from a tensor counted for
    itself."""
    real, made = V.graph.scheduler.mutation_real_name, {name for n in nodes for name in n.get_buffer_names()}
    elements = lambda name: V.graph.sizevars.optimization_hint(V.graph.get_numel(real.get(name, name)))
    reads = [dep for n in nodes for dep in n.read_writes.reads if dep.name not in made]
    cuts = [dep for dep in reads if isinstance(dep, MemoryDep)
            and V.graph.sizevars.optimization_hint(dep.get_numel()) < elements(dep.name)]
    return len(cuts) + len({dep.name for dep in reads if dep not in cuts})


def _made_by(node):
    """The graph node whose value the scheduler node `node` computes, a half of it too; None for several."""
    if type(node) is not SchedulerNode:
        return None
    return halves.value_of(node.node) or node.node.get_origin_node()


def _is_alone(node):
    """Whether what `node` computes has a kernel of its own: a post-grad pass gave it one, or it is Alone."""
    if isinstance(getattr(node.node, "data", None), Alone):
        return True
    made = _made_by(node)
    return made is not None and bool(made.meta.get("npu_own_kernel"))


def _folds_copy(node1, node2):
    """Whether `node1` copies a part of a tensor and `node2` is one reduction of that copy alone: XLA fuses the slice
    into the reduction, and the slice, which reads the same tensor, beside it."""
    if not all(type(n) is SchedulerNode for n in (node1, node2)) or not _is_reduction(node2):
        return False
    made = {V.graph.scheduler.mutation_renames.get(name, name) for name in node1.get_buffer_names()}
    return memory_space_assignment._only_copies(node1) and {dep.name for dep in node2.read_writes.reads} == made


def _is_read_from_memory(node):
    """Whether what `node` computes is a buffer to its readers, though its kernel makes other things with it. A reader's
    copy of that buffer, which Inductor names by the same node of the graph, is none."""
    made = _made_by(node)
    if made is None or not made.meta.get("npu_read_from_memory"):
        return False
    real = V.graph.scheduler.mutation_real_name
    reads = [V.graph.try_get_buffer(real.get(dep.name, dep.name)) for dep in node.read_writes.reads]
    return not any(getattr(x, "made_for", (getattr(x, "origin_node", None),))[0] is made for x in reads)


def _is_truth(name):
    """Whether buffer `name` holds truth values, which XLA fuses no siblings for."""
    return V.graph.get_dtype(name) == torch.bool


def _reads_column(node):
    """Whether all `node` reads is one element of each round of lanes of its tensors: XLA's tpu-copy-normalizer lays
    such a result over the lanes without its dimensions of one element."""
    reads = [dep for dep in node.read_writes.reads if isinstance(dep, MemoryDep)]
    return bool(reads) and all(memory_space_assignment.is_column(dep) for dep in reads)


def _is_strided(node):
    """Whether `node` cuts out every n-th element of a tensor (Strided)."""
    return isinstance(getattr(node.node, "data", None), Strided)


@functools.lru_cache(maxsize=1)
def _has_taps(graph):
    """Whether a node of `graph`, which is being lowered, is part of a convolution (narrow_convolution)."""
    return any(n.meta.get("npu_convolution") or n.meta.get("npu_taps") for n in graph.nodes)


def _is_computed_of_taps(n):
    """Whether graph node `n` is an operation of a convolution written as its taps, or elementwise ones on its result."""
    left, seen = [n] if _has_taps(n.graph) else [], set()
    while left:
        n = left.pop()
        if n.meta.get("npu_convolution") or n.meta.get("npu_taps"):
            return True
        if _is_elementwise(n) and n not in seen:
            seen.add(n)
            left.extend(n.all_input_nodes)
    return False


def _convolves(node):
    """Whether the loop `node` computes a convolution that narrow_convolution wrote as its taps, and does not only copy
    a part of its result."""
    return type(node) is SchedulerNode and any(made.meta.get("npu_taps") for made in node.node.get_origins()) and not (
        isinstance(node._body, LoopBody) and memory_space_assignment.FREE_OPS.issuperset(node._body.op_counts))


def _is_reduction(node):
    """Whether `node` is one generated reduction."""
    return type(node) is SchedulerNode and not node.is_template() and node.is_reduction()


def _reads_assigned(node):
    """Whether all `node` does is read one tensor in the slot assign_layouts gave it, which put a copy of its own before
    a dot that reads it in another."""
    if type(node) is not SchedulerNode or node.is_template() or not memory_space_assignment._only_copies(node):
        return False
    real = V.graph.scheduler.mutation_real_name
    reads = [real.get(e.buffer_name, e.buffer_name) for e in node._body.memory_usage[MemoryUsageType.LOAD]]
    return len(reads) == 1 and memory_space_assignment.assigned_slot(V.graph.get_buffer(reads[0])) is not None


def _is_dot_input(node):
    """Whether all `node` does is compute what one matmul, and nothing else, reads."""
    if type(node) is not SchedulerNode or node.is_template() or node.is_reduction():
        return False
    users = [user.node for out in node.get_outputs() for user in out.users]
    return (len(users) == 1 and hasattr(users[0], "is_template") and users[0].is_template()
            and node.get_name() in users[0].get_template_node_or_throw().get_allowed_prologue_inps())


def _computes_operand(scheduler, template):
    """Whether the kernel of `template` computes one of its operands, by more than a conversion and of no other
    template's result: XLA has fused that dot last, and the last one fused takes a sum of two."""
    made = [scheduler.name_to_buf[name] for name in template.get_allowed_prologue_inps()
            if name in scheduler.name_to_buf]
    return any(type(op := buf.defining_op) is SchedulerNode and not op.is_template() and not op.is_reduction()
               and len(buf.users) == 1 and not _only_converts(op) and not any(
                   isinstance(V.graph.name_to_buffer.get(dep.name), ir.TemplateBuffer) for dep in op.read_writes.reads)
               for buf in made)


def _writes_result(node1, node2):
    """Whether all `node2` does is compute on results of node1, which nothing else reads, and write into a part of a
    tensor: XLA fuses such a dynamic-update-slice into the dot. One that cuts a tile has a result of its own kernel to
    read (separate_scatters)."""
    if type(node2) is not SchedulerNode or not isinstance(getattr(node2.node, "data", None), ir.Pointwise):
        return False
    out, *more = node2.get_outputs()
    read = [node1.scheduler.name_to_buf[name] for name in node1.get_buffer_names() & node2.used_buffer_names()]
    return not more and not out.get_aliases() and len(out.get_mutations()) == 1 and bool(read) and all(
        len(buf.users) == 1 for buf in read)


def _follows_template(made):
    """Whether the Pointwise `made` computes on, more than converts, the whole result of a matmul or a convolution and
    can end its kernel: nothing else it reads is computed from that result."""
    if (FREE_OPS | {"to_dtype"}).issuperset(made.inner_fn_opcount().used_ops):
        return False
    hint = lambda sizes: math.prod(int(V.graph.sizevars.optimization_hint(n)) for n in sizes)
    reads = set(made.get_read_names())
    return any(isinstance(x, ir.TemplateBuffer) and hint(x.get_size()) == hint(made.get_size())
               and name not in _sources(reads - {name}) for name in reads for x in (V.graph.name_to_buffer.get(name),))


def _sources(names):
    """The buffers that the buffers `names` are computed from, at any distance."""
    found, left = set(), list(names)
    while left:
        made = V.graph.name_to_buffer.get(left.pop())
        if isinstance(made, ir.TemplateBuffer):
            read = {x.get_name() for x in made.inputs} - found
        else:
            read = set(made.get_read_names()) - found if isinstance(made, ir.Operation) else set()
        found |= read
        left += read
    return found


def _stays_in_place(copy):
    """Whether node `copy` has each element where what it copies has it in the scratchpad (assign_layouts)."""
    from pytorchsim.frontend.postgrad.assign_layouts import SLOT, _slot_of

    return SLOT in copy.meta and _slot_of(copy.args[0]) == copy.meta[SLOT]


def _is_written(node):
    """Whether an op of the graph writes in place into the memory of graph node `node`'s tensor: it is one buffer then,
    which what reads it after the write sees."""
    held = get_node_storage(node)
    return held is not None and any(
        isinstance(op.target, torch._ops.OpOverload) and op.target._schema.is_mutable
        and isinstance(op.args[0], torch.fx.Node) and get_node_storage(op.args[0]) == held for op in node.graph.nodes)


def made_apart(x, constants=None):
    """`x`, or where it is a computed value on npu, `x` of a buffer that the slices and concatenations of it, and kernels
    written by hand, share. What else reads the value computes it: XLA duplicates what is not expensive into each reader
    that can fuse it, and these fuse no computation, a pad or a concatenation (`constants` no None) not even places or,
    if so, a constant. Its slot is that of the value's node."""
    if not isinstance(x, ir.TensorBox) or ir.get_device_type(x) != "npu":
        return x
    views, made = [], x.data
    while isinstance(made, ir.BaseView) and type(made) is not ir.View:
        views.append(made)
        made = made.data
    held = made.unwrap_view() if isinstance(made, ir.BaseView) else made
    value = held.data if isinstance(held, ir.StorageBox) else held
    joined = constants is not None and isinstance(value, ir.Pointwise)
    used = value.inner_fn_opcount().used_ops if joined else frozenset()
    joined = joined and "load" not in used and FREE_OPS.issuperset(used) and (constants or "index_expr" in used)
    if not joined and (not NpuScheduling.is_own_buffer(value, broadcast=True)
                       or NpuScheduling.is_own_buffer(value, broadcast=False)):
        return x
    from torch._inductor.lowering import lowerings

    buffers = V.graph.__dict__.setdefault("npu_made_apart", {})
    if id(made) not in buffers:
        x = ir.TensorBox(made)
        buffer = lowerings[torch.ops.aten.clone.default](x) if not joined else Alone.create(
            device=x.get_device(), dtype=x.get_dtype(), inner_fn=x.make_loader(), ranges=x.get_size())
        buffer.realize()
        if getattr(value, "origin_node", None) is not None:
            for held in halves.buffers(buffer):
                held.data.data.made_for = value.origin_node, None
        buffers[id(made)] = made, buffer.data
    out = buffers[id(made)][1]
    for view in reversed(views):
        out = dataclasses.replace(view, data=out)
    return ir.TensorBox(out)


def _made_for_pairs(x):
    """`x`, or where it views a buffer of made_apart of several rows, the same view of another one: XLA moves the
    reshape to pairs above what computes such a value, which it then computes in that shape too."""
    views, made = [], x.data
    while isinstance(made, ir.BaseView) and type(made) is not ir.View:
        views.append(made)
        made = made.data
    buffers = V.graph.__dict__.setdefault("npu_made_apart", {})
    value = next((value for value, buffer in buffers.values() if buffer is made), None)
    if value is None or math.prod(value.get_size()[:-1]) == 1:
        return x
    from torch._inductor.lowering import lowerings

    if (id(value), "pairs") not in buffers:
        *rows, elements = value.get_size()
        paired = ir.TensorBox(ir.View.create(value, [*rows, elements // 2, 2]))
        buffer = lowerings[torch.ops.aten.clone.default](paired)
        buffer.realize()
        buffers[id(value), "pairs"] = value, ir.View.create(buffer.data, [*rows, elements])
    out = buffers[id(value), "pairs"][1]
    for view in reversed(views):
        out = dataclasses.replace(view, data=out)
    return ir.TensorBox(out)


def _launch(kernel):
    """What a call of `kernel` takes and leaves to the graph."""
    _, call_args, _, arg_types = kernel.args.python_argdefs()
    return (call_args, arg_types, kernel.args.workspace_args, kernel.removed_buffers, kernel.inplaced_to_remove,
            kernel.inplace_update_buffers)


def _install_own_buffers():
    """Settle what is a buffer where Inductor does, at lowering (what it leaves inlined is no node can_fuse could
    refuse): is_own_buffer and fusion_order for a value read again, which expand and a graph node of several users ask,
    what several read of a computation on a matmul's or a convolution's result, which that kernel then ends in, as XLA's
    output fusion does, a reduction's conversion to a narrower dtype, and no limit on what one loop reads, nor on what
    an operand given to its dot computes, as XLA's fusions have none. A kernel's copy of an argument has the slot of the
    argument's node, and a buffer names its node behind a view too."""
    from torch._inductor import graph
    from torch._inductor.lowering import lowerings, user_lowerings

    convert = torch.ops.prims.convert_element_type.default
    if convert in user_lowerings:
        return
    upstream, exceeded = ir.StorageBox.should_realize_on_reuse, ir.StorageBox.has_exceeded_max_reads
    copy = ir.ExternKernel.copy_input

    def copy_input(x):
        made, held = copy(x), x.data if isinstance(x, ir.TensorBox) else None
        origin = getattr(held.data, "origin_node", None) if isinstance(held, ir.StorageBox) else None
        if origin is not None and ir.get_device_type(x) == "npu":
            made.data.data.made_for = origin, None
        return made

    def name_maker(upstream, result, n):
        """Upstream's note of the graph node `n` on the buffer it makes, also where that is seen with the strides `n` has
        for its dimensions of one element: what the post-grad passes ask of `n` holds for its kernel."""
        view = result.data if isinstance(result, ir.TensorBox) else None
        if isinstance(view, ir.ReinterpretView) and isinstance(view.data, ir.StorageBox) and isinstance(
                view.data.data, ir.ComputedBuffer) and [*view.data.data.data.origins] == [n]:
            result = ir.TensorBox(view.data)
        upstream(result, n)

    def is_cut(made):
        """Whether all `made`, the graph node being lowered, does is convert what a slice reads: XLA lays the result out
        for its readers in a copy, which all read, but one that is a convolution (complex_to_real)."""
        return (isinstance(made, ir.Pointwise) and made.inner_fn_opcount().used_ops == {"load", "to_dtype"}
                and any(user.target in SLICING_OPS and not user.meta.get("npu_convolution")
                        for user in V.current_node.users))

    large = ir.Loops.has_large_inner_fn

    def has_large_inner_fn(self, threshold=None):
        """Upstream's answer, but no to the limit it states where it lowers a node (100 operations) in a graph of an
        operand's own, or of a convolution and what computes on it: a buffer there would take the operand out of its
        dot, or cut the convolution's kernel."""
        inside = threshold is not None and (
            V.current_node.graph is not V.graph.module.graph or _is_computed_of_taps(V.current_node))
        return not (inside and ir.get_device_type(self) == "npu") and large(self, threshold)

    def stays(box):
        """Whether XLA's fusion leaves in memory what the graph's current node computes into `box`: what
        compute_dot_operands was told, or the order of the graph as it is; None where fusion_order does not say."""
        if ir.get_device_type(box) != "npu" or not isinstance(box.data, ir.Pointwise):
            return None
        made = fusion_order.source(V.graph.current_node)
        if "npu_stays" in made.meta:
            return made.meta["npu_stays"]
        if "npu_fusion_order" not in V.graph.__dict__:
            V.graph.npu_fusion_order, _ = fusion_order.stays(V.graph.graph)
        return V.graph.npu_fusion_order.get(made)

    def should_realize_on_reuse(self, users, *, graph_reuse=True):
        """is_own_buffer or is_cut on npu or a value read again that holds a long division or follows a matmul, unless
        its rows' maximum is read; else no for a row's maximum, which each kernel that reads it computes, and for what
        matmuls alone read, which each computes (_install_prologues, or a graph of its own), else fusion_order's answer,
        else upstream's by counts of reads and operations. graph_reuse is False where expand asks."""
        if graph_reuse and V.current_node.target is ROW_MAX and ir.get_device_type(self) == "npu":
            return False
        own = users > 1 and ir.get_device_type(self) == "npu" and (
            NpuScheduling.is_own_buffer(self.data, broadcast=not graph_reuse)
            or graph_reuse and is_cut(self.data)
            or graph_reuse and isinstance(self.data, ir.Pointwise) and _divides_long(V.graph.current_node)
            or V.current_node.graph is V.graph.module.graph
            and (fusion_order._takes_a_matmul(V.graph.current_node)
                 or not any(r.target is ROW_MAX for r in V.graph.current_node.users))
            and NpuScheduling.is_own_buffer(self.data, broadcast=True) and _follows_template(self.data))
        if own or not (graph_reuse and ir.get_device_type(self) == "npu" and isinstance(self.data, ir.Pointwise)):
            return own or upstream(self, users, graph_reuse=graph_reuse)
        if _readers(V.current_node) <= MATMULS:
            return False
        kept = stays(self) if users > 1 else None
        return upstream(self, users, graph_reuse=graph_reuse) if kept is None else kept

    def convert_reduction(x, dtype):
        """Upstream's lowering, realized, for a reduction's result in a narrower dtype, 32-bit integers widened by
        halves.widen, else None, upstream's."""
        if dtype == torch.int64 and ir.get_device_type(x) == "npu" and x.get_dtype() == torch.int32:
            return ir.Pointwise.create(device=x.get_device(), dtype=dtype, inner_fn=halves.widen(x.make_loader()),
                                       ranges=x.get_size())
        made = x.data.data if isinstance(x, ir.TensorBox) and isinstance(x.data, ir.StorageBox) else None
        if not (isinstance(made, ir.ComputedBuffer) and isinstance(made.data, ir.Reduction)
                and ir.get_device_type(x) == "npu" and dtype.itemsize < x.get_dtype().itemsize):
            return None
        out = lowerings[convert](x, dtype)
        out.realize()
        return out

    ir.StorageBox.should_realize_on_reuse = should_realize_on_reuse
    ir.StorageBox.has_exceeded_max_reads = lambda self: ir.get_device_type(self) != "npu" and exceeded(self)
    ir.Loops.has_large_inner_fn = has_large_inner_fn
    ir.ExternKernel.copy_input = staticmethod(copy_input)
    user_lowerings[convert] = convert_reduction
    graph.assign_origin_node = functools.partial(name_maker, graph.assign_origin_node)


def _put_in_rows(put, copied, x, indices, values, accumulate=False, is_slice=False):
    """The index_put `put` into `x`, or a copy of it, made with the indexed dimensions outermost, as XLA lays the result
    of a scatter; what reads it sees x's order, of a copy in place. None where they are, or x has a buffer, but for one slice (`is_slice`) of a
    copy, which XLA turns there and back. `values`: what it writes, given what it writes into."""
    from torch._inductor.lowering import clone, permute

    sizes, at = x.get_size(), [d for d, index in enumerate(indices) if index is not None]
    rest = [d for d in range(len(sizes)) if d not in at]
    held = isinstance(x.data, ir.BaseView) or ir.IRNode.is_realized_node(x.data.data)
    if held and not (is_slice and copied) or all(sizes[d] == 1 for d in rest if d < at[-1]) or any(
            indices[d].get_dtype() in (torch.bool, torch.uint8) for d in at):
        return None
    x, order = clone(x) if copied else x, at + rest
    rows = clone(permute(x, order))
    rows.realize()
    rows.data.freeze_layout()
    rows.data.data.made_for = V.current_node, order
    seen = permute(rows, [order.index(d) for d in range(len(sizes))])
    put(seen, indices, values(seen, len(rest) > 1), accumulate)
    if copied:
        return seen
    x.data.data = clone(seen).data.data
    return x


def _install_data_movement():
    """Make a buffer of each computed operand of a slice, a concatenation, a pad, an index, an index_put or a copy that
    reorders it: XLA fuses no computation into one of them. A slice and a copy are computed too where they are joined
    or padded. An operand of the first three has its dimensions in order in memory and no padding, which Inductor adds
    to a buffer whose layout is open. An index_put's result is laid out by _put_in_rows."""
    from torch._inductor import inductor_prims
    from torch._inductor.lowering import (
        _full, _unsafe_index_put_, clone, index_impl_helper, index_put_, index_put_impl_, lowerings, make_pointwise,
        permute, to_dtype, user_lowerings)
    from torch._inductor.virtualized import ops
    from torch._prims_common import canonicalize_dim
    from torch.utils._pytree import tree_leaves, tree_map

    from pytorchsim.frontend.postgrad.assign_layouts import CHOICE

    def realize_operands(*args, **kwargs):
        """None, for upstream's lowering, with the computed operands realized."""
        for x in tree_leaves((args, kwargs)):
            if not isinstance(x, ir.TensorBox) or ir.get_device_type(x) != "npu":
                continue
            made = x.data.unwrap_view() if isinstance(x.data, ir.BaseView) else x.data
            if NpuScheduling.is_own_buffer(made.data if isinstance(made, ir.StorageBox) else made, broadcast=True):
                x.realize()

    def saturate(index):
        """The body of a 64-bit index's conversion to 32 bits: one that has no such value stays outside every tensor."""
        bound = torch.iinfo(torch.int32)
        low, high = (ops.constant(value, torch.int64) for value in (bound.min, bound.max))
        return ops.to_dtype(ops.minimum(ops.maximum(index, low), high), torch.int32)

    def keep_alone(x):
        """The buffer of `x`, written by a kernel that nothing is fused with."""
        made = Alone.create(device=x.get_device(), dtype=x.get_dtype(), inner_fn=x.make_loader(), ranges=x.get_size())
        made.realize()
        return made

    def reads_scalars(x):
        """Whether `x` is computed, of nothing but tensors of one element."""
        made = x.data.unwrap_view() if isinstance(x.data, ir.BaseView) else x.data
        made = made.data if isinstance(made, ir.StorageBox) else made
        return isinstance(made, ir.Pointwise) and all(read.is_scalar() for read in made.get_reads())

    def count_from_start(index, size):
        """`index` into `size` elements, a negative one, which counts from the end, made the place it names."""
        def wrap(i):
            zero, n = (ops.constant(value, index.get_dtype()) for value in (0, size))
            return ops.where(ops.lt(i, zero), ops.add(i, n), i)
        return make_pointwise(wrap)(index)

    def is_places(x):
        """Whether `x` is computed, of nothing but its own places."""
        made = x.data.unwrap_view() if isinstance(x.data, ir.BaseView) else x.data
        made = made.data if isinstance(made, ir.StorageBox) else made
        return isinstance(made, ir.Pointwise) and made.inner_fn_opcount().used_ops == {"index_expr"}

    def make_index(index, size=None):
        """A buffer of `index` as 32-bit integers, one for all scatters and gathers of the graph that read it, of XLA's
        dimensions, the last one the coordinates of a place, by which what else reads `index` is no sibling. One element
        stays as it is: XLA makes that a dynamic slice or update, whose place is a scalar. A 64-bit one into `size`
        elements counts from the start first: in a kernel before, with its siblings, where it is made of a tensor longer
        than a row of lanes, which XLA holds in longer tiles than its coordinates, across which it fuses nothing."""
        if index is None or index.get_numel() == 1:
            return index
        if index.get_dtype() != torch.int64 or not isinstance(size, (int, sympy.Integer)):
            size = None
        made = V.graph.__dict__.setdefault("npu_indices", {})
        if (id(index), size) not in made:
            narrow, shape = index, index.get_size()
            if index.get_dtype() == torch.int64:
                wrapped = index if size is None else count_from_start(index, int(size))
                apart = (size is not None and len(shape) == 1 and shape[0] > config.CONFIG_MACHINE.vector_lanes
                         and not reads_scalars(index))
                if apart:
                    wrapped.realize()
                load = make_pointwise(saturate, override_return_dtype=torch.int32)(wrapped).make_loader()
                places = (Alone if apart else Coordinates).create(
                    device=index.get_device(), dtype=torch.int32, inner_fn=lambda at: load(at[:-1]),
                    ranges=[*shape, 1])
                places.realize()
                narrow = ir.TensorBox(ir.View.create(places.data, shape))
            narrow.realize()
            made[id(index), size] = index, narrow
        return made[id(index), size][1]

    def make_gather_index(index, size, wraps):
        """make_index's buffer clamped into a dimension of `size` elements, one for all gathers by `index`, in a kernel
        as XLA's; where `wraps`, a negative index counts from the end. An iota is computed in that kernel, but a row that
        is no whole number of chunks is a part of one the kernel pads, and XLA fuses no iota into a pad."""
        if size == 1:
            return _full(0, index.get_device(), torch.int64, index.get_size())
        wraps = wraps and isinstance(size, (int, sympy.Integer))
        if is_places(index) and index.get_dtype() == torch.int64 and index.get_numel() % gather_window.CHUNK_ELEMENTS == 0:
            narrow = make_pointwise(saturate, override_return_dtype=torch.int32)(
                count_from_start(index, int(size)) if wraps else index)
        else:
            narrow = make_index(index, size if wraps else None)
        if narrow is index or not isinstance(size, (int, sympy.Integer)) or size > torch.iinfo(torch.int32).max:
            return narrow
        size = int(size)
        made = V.graph.__dict__.setdefault("npu_gather_indices", {})
        if (id(index), size) not in made:
            def clamp(i):
                zero, last = (ops.constant(value, torch.int32) for value in (0, size - 1))
                if wraps and index.get_dtype() != torch.int64:
                    i = ops.where(ops.lt(i, zero), ops.add(i, ops.constant(size, torch.int32)), i)
                return ops.minimum(ops.maximum(i, zero), last)
            shape = narrow.get_size()
            short = -shape[0] % gather_window.CHUNK_ELEMENTS if len(shape) == 1 else 0
            if short:
                narrow = lowerings[torch.ops.aten.constant_pad_nd.default](
                    narrow, [0, short], torch.iinfo(torch.int32).max)
            place = keep_alone(make_pointwise(clamp)(narrow))
            made[id(index), size] = index, ir.TensorBox(ir.SliceView.create(place, 0, 0, shape[0])) if short else place
        return made[id(index), size][1]

    def are_rows(sizes, index):
        """Whether `index` has places in each row of a tensor of `sizes`, which one integer each holds packed."""
        shape = [*sizes, *index.get_size()]
        return (len(shape) == 4 and all(isinstance(n, (int, sympy.Integer)) for n in shape) and shape[0] == shape[2]
                and index.get_numel() > 1 and sum(gather_rows.row_bits(int(n)) for n in sizes) <= 31)

    def pack_places(index, rows, columns):
        """A row-wise gather's `index`, clamped, as XLA has it: a kernel writes each place's row, if there are several,
        one the row and the column, and another the two in one integer, the row in the low bits, all laid out as the
        last, which has the layout of `index`."""
        low, narrow = gather_rows.row_bits(rows), make_index(index)
        shape, load = list(narrow.get_size()), narrow.make_loader()
        create = lambda ranges, body: ir.Pointwise.create(
            device=index.get_device(), dtype=torch.int32, inner_fn=body, ranges=ranges)

        def keep(x):
            made = keep_alone(x)
            made.data.data.made_for = V.current_node, None
            return made

        row_of = create(shape, lambda at: ops.index_expr(at[0], torch.int32))
        row_of = (keep(row_of) if rows > 1 else row_of).make_loader()

        def place(idx):
            of, *at = idx
            return ops.where(ops.eq(ops.index_expr(of, torch.int32), ops.constant(0, torch.int32)),
                             row_of(at), load(at))
        places = keep(create([2, *shape], place)).make_loader()

        def pack(idx):
            row, column = (ops.minimum(ops.maximum(places([sympy.Integer(k), *idx]), ops.constant(0, torch.int32)),
                                       ops.constant(size - 1, torch.int32)) for k, size in enumerate((rows, columns)))
            return ops.bitwise_or(ops.bitwise_left_shift(column, ops.constant(low, torch.int32)), row)
        return keep_alone(create(shape, pack))

    def pick_places(x, places):
        """The elements of the rows `x` at the packed `places`, a kernel of its own."""
        rows, columns = map(int, x.get_size())
        x = copy_part(x)
        realize_operands(x, places)
        load, place = x.make_loader(), places.make_loader()

        def pick(idx):
            at, low = place(idx), gather_rows.row_bits(rows)
            row, column = (ops.bitwise_and(at, ops.constant((1 << low) - 1, torch.int32)),
                           ops.bitwise_right_shift(at, ops.constant(low, torch.int32))) if low else (None, at)
            return load([ops.indirect_indexing(i, sympy.Integer(size), check=False, wrap_neg=False) if size > 1
                         else sympy.S.Zero for i, size in ((row, rows), (column, columns))])
        return keep_alone(ir.Pointwise.create(
            device=x.get_device(), dtype=x.get_dtype(), inner_fn=pick, ranges=places.get_size()))

    def gather(op, from_memory):
        def lower(x, *args, **kwargs):
            """Upstream's lowering of `op`, by indices clamped in a kernel before it, which are places as they are, of a
            tensor in memory: a part of a buffer, or a copy, is one first."""
            if ir.get_device_type(x) != "npu" or kwargs:
                return from_memory(x, *args, **kwargs)
            sizes, clamped = x.get_size(), False
            if op is torch.ops.aten.gather.default:
                dim, index, *rest = args
                if dim % len(sizes) == 1 and are_rows(sizes, index):
                    return pick_places(x, pack_places(index, *map(int, sizes)))
                args = dim, make_gather_index(index, sizes[dim], False), *rest
            else:
                if any(index is not None and index.get_dtype() in (torch.bool, torch.uint8) for index in args[0]):
                    return from_memory(x, *args)
                indices = args[0]
                args = [None if index is None else make_gather_index(index, sizes[d], True)
                        for d, index in enumerate(indices)],
                clamped = all(index is None or place is not index for index, place in zip(indices, args[0]))
            x = copy_part(x)
            made = x.data.data if isinstance(x, ir.TensorBox) and isinstance(x.data, ir.StorageBox) else None
            if isinstance(made, ir.Pointwise) and made.inner_fn_opcount().used_ops == {"load"}:
                x.realize()
            realize_operands(x, *args)
            if clamped:
                ranges, load, _ = index_impl_helper(x, *args, check=False, wrap_neg=False)
                out = ir.Pointwise.create(device=x.get_device(), dtype=x.get_dtype(), inner_fn=load, ranges=ranges)
            else:
                out = lowerings[op](x, *args)
            looped = out.get_numel() * out.get_dtype().itemsize >= gather_window.LEAST_GATHERED_BYTES
            return out if looped or out.get_numel() == 1 else keep_alone(out)
        return lower

    def fill_uninitialized(x):
        """Give an `x` that torch.empty made, which a scatter reads, the value XLA's program holds for it: torch's own
        fill of uninitialized memory, an integer's largest value and a float's NaN."""
        made = x.data.data if isinstance(x.data, ir.StorageBox) else None
        if not (isinstance(made, ir.ComputedBuffer) and made.is_no_op() and x.get_numel() != 0):
            return
        dtype = x.get_dtype()
        value = float("nan") if dtype.is_floating_point else True if dtype == torch.bool else torch.iinfo(dtype).max
        x.data.data = _full(value, x.get_device(), dtype, x.get_size()).data.data

    def is_inside(indices, bounds, x):
        """Whether each of `indices`, one or None a dimension of `x`, is in it, one element: XLA's check before the
        dynamic-update-slice it makes of a scatter to one place, a kernel for all writes of the same `bounds`."""
        aten = torch.ops.aten
        checked = vars(V.graph).setdefault("npu_index_checks", {})
        if (inside := checked.get(tuple(bounds))) is None:
            places = {d: (i.make_loader(), n) for d, (i, n) in enumerate(zip(indices, x.get_size())) if i is not None}

            def is_outside(idx):
                outside = ops.constant(False, torch.bool)
                for d, (place, n) in places.items():
                    at = place([sympy.S.Zero] * len(indices[d].get_size()))
                    beyond = ops.or_(ops.lt(at, ops.constant(-n, torch.int32)), ops.ge(at, ops.constant(n, torch.int32)))
                    here = ops.eq(ops.index_expr(idx[0], torch.int32), ops.constant(d, torch.int32))
                    outside = ops.or_(outside, ops.and_(here, beyond))
                return outside

            checks = ir.Pointwise.create(device=x.get_device(), dtype=torch.bool, inner_fn=is_outside,
                                         ranges=[len(x.get_size())])
            inside = lowerings[aten.logical_not.default](lowerings[aten.any.dim](checks, 0))
            inside.realize()
            checked[tuple(bounds)] = inside
        return inside

    def update_slice(indices, values, source, x, whole_tiles):
        """What an index_put of one index an indexed dimension writes into `x`: `values`, or what `x` has there where
        the index is outside (is_inside). The choice is in one kernel with `values` and the write, or between them where
        the slice cuts tiles of `x`, the copy the write is into, or where XLA chooses in another order, CHOICE of the
        node, of copies in that, what is there of `source`, which `x` copies, and copied back."""
        aten = torch.ops.aten
        bounds = [(node, n) for node, n in zip(V.current_node.args[1], x.get_size()) if node is not None]
        inside = is_inside(indices, bounds, x)
        choose, take = lowerings[aten.where.self], lowerings[aten.index.Tensor]
        if order := V.current_node.meta.get(CHOICE):
            values.realize()
            kept = take(source, indices)
            kept.realize()
            kept = laid_out(permute(kept, order))
            chosen = choose(inside, permute(values, order), kept)
            chosen.realize()
            chosen.data.freeze_layout()
            for made in (kept, chosen):
                made.data.data.made_for = V.current_node.args[2], order
            return laid_out(permute(chosen, [order.index(d) for d in range(len(order))]))
        if not whole_tiles:
            values.realize()
        values = choose(inside, values, take(x, indices))
        if not whole_tiles:
            values.realize()
            values.data.data.is_chosen = True
        return values

    def laid_out(x):
        """A copy of `x` with its dimensions in order in memory."""
        made = clone(x)
        made.realize()
        made.data.freeze_layout()
        return made

    def in_rows(op, put, copied, x, indices, values, accumulate=False):
        """The index_put `op` by _put_in_rows, else upstream's: of one index by update_slice, else in a kernel that only
        scatters, as XLA fuses nothing into a scatter and converts its indices to 32 bits in a kernel before it. A mask
        is left to upstream, which also keeps in memory values read from `x`, as its indices may repeat. 64-bit integers
        that have no buffer are put half by half."""
        if any(index is not None and index.get_dtype() in (torch.bool, torch.uint8) for index in indices):
            return realize_operands(x, indices, values)
        if ir.get_device_type(x) != "npu":
            return None
        fill_uninitialized(x)
        if x.get_dtype() == torch.int64 and not accumulate and isinstance(x.data, ir.StorageBox) and isinstance(
                x.data.data, ir.Pointwise):
            values = to_dtype(values, torch.int64)
            written = (halves.loops if values.get_numel() == 1 else halves.parts)(values)
            made = halves.joined(*(in_rows(op, put, True, half, indices, value)
                                   for half, value in zip(halves.loops(x), written)))
            if copied:
                return made
            x.data.data = made.data.data
            return x
        realize_operands(x)
        is_slice = not accumulate and all(index is None or index.get_numel() == 1 for index in indices)
        if values.get_numel() != 1:
            values = to_dtype(values, x.get_dtype())
            if not is_slice:
                values.realize()
        indices = [make_index(index, n) for index, n in zip(indices, x.get_size())]
        update = lambda x, whole_tiles: values
        if is_slice:
            update = functools.partial(update_slice, indices, values, x)
            put = functools.partial(index_put_impl_, check=put is index_put_)
        with ir.ComputedBuffer.force_realize():
            rows = _put_in_rows(put, copied, x, indices, update, accumulate, is_slice)
            if rows is None:
                last = max(d for d, index in enumerate(indices) if index is not None)
                if copied:
                    x = laid_out(x)
                elif is_slice:
                    x.realize()
                rows = put(x, indices, update(x, last < len(x.get_size()) - 2), accumulate)
            return rows

    def order_operands(*args, **kwargs):
        """realize_operands, and the layout of each computed operand fixed, in the order a transpose reads it in."""
        realize_operands(*args, **kwargs)
        for x in tree_leaves((args, kwargs)):
            if isinstance(x, ir.TensorBox) and ir.get_device_type(x) == "npu":
                made = x.data.unwrap_view() if isinstance(x.data, ir.BaseView) else x.data
                if isinstance(made, ir.StorageBox) and isinstance(made.data, ir.ComputedBuffer):
                    if isinstance(made.data.layout, ir.FlexibleLayout) and isinstance(
                            x.data, ir.PermuteView) and x.data.data is made:
                        made.data.freeze_layout_with_fill_order(x.data.dims[::-1])
                    made.data.freeze_layout()

    def copy_part(x):
        """A buffer of the elements of `x` where it is a view of a part of one on npu or, unrealized, a copy, else
        `x`."""
        if not isinstance(x, ir.TensorBox) or ir.get_device_type(x) != "npu" or not isinstance(x.data, ir.BaseView):
            return x
        whole = x.data.unwrap_view()
        made = whole.data if isinstance(whole, ir.StorageBox) else whole
        if isinstance(made, ir.Pointwise) and made.inner_fn_opcount().used_ops == {"load"}:
            x.realize()
            return x
        if not V.graph.sizevars.statically_known_true(sympy.Lt(x.get_numel(), whole.get_numel())):
            return x
        if isinstance(x.data, ir.ReinterpretView) and x.data.data is whole and is_whole_tiles(x, whole):
            return x
        copy = lowerings[torch.ops.aten.clone.default](x)
        copy.realize()
        return copy

    def realize_reordered(x, **kwargs):
        """None, for upstream's lowering, with `x` realized where it is a computed value in another order: XLA fuses
        nothing into a transpose, but one between layouts that leave each element in its place, a bitcast. A cast alone is
        as well done after it. A dot's operand is in the order the dot reads it in, named by XLA's dimension labels."""
        if V.current_node.graph is not V.graph.module.graph or _stays_in_place(V.current_node):
            return
        made, moves = x.data if isinstance(x, ir.TensorBox) else x, False
        while isinstance(made, ir.BaseView):
            if isinstance(made, ir.PermuteView):
                moved = [d for d, n in zip(made.dims, made.get_size()) if n != 1]
                moves |= moved != sorted(moved)
            made = made.data
        made = made.data if isinstance(made, ir.StorageBox) else made
        if moves and ir.get_device_type(x) == "npu" and isinstance(made, ir.Pointwise) and not (
                made.inner_fn_opcount().used_ops <= {"load", "to_dtype"}):
            x.realize()

    def index(op):
        def lower(x, *args, **kwargs):
            """Upstream's lowering of `op`, which reads `x` in memory: a part of a buffer, or a copy, is one first."""
            x = copy_part(x)
            made = x.data.data if isinstance(x, ir.TensorBox) and isinstance(x.data, ir.StorageBox) else None
            if isinstance(made, ir.Pointwise) and ir.get_device_type(x) == "npu" and (
                    made.inner_fn_opcount().used_ops == {"load"}):
                x.realize()
            realize_operands(x, *args, **kwargs)
            return lowerings[op](x, *args, **kwargs)
        return lower

    def scatter(op):
        def lower(x, dim, index, src, **kwargs):
            """Upstream's lowering of `op`, or, where each of several rows of `x` takes one element, a choice at each
            place between it and that of `x`, as XLA makes of such a scatter: its reader fuses it, but not what makes the
            elements. It compares 64-bit places by halves, each in a kernel of its own. Of one row XLA makes a
            dynamic-update-slice, a kernel, of what it writes if the place is inside (is_inside)."""
            sizes = list(x.get_size())
            dim = canonicalize_dim(len(sizes), dim)
            if ir.get_device_type(x) != "npu" or kwargs or list(index.get_size()) != [
                    1 if d == dim else n for d, n in enumerate(sizes)]:
                return realize_operands(x, dim, index, src, **kwargs)
            if index.get_numel() == 1:
                realize_operands(x, dim, index, src)
                aten, node = torch.ops.aten, V.current_node
                value = src if isinstance(src, ir.IRNode) else _full(src, x.get_device(), x.get_dtype(), index.get_size())
                inside = is_inside([index if d == dim else None for d in range(len(sizes))],
                                   [(node.args[2], sizes[dim])], x)
                kept = lowerings[aten.gather.default](x, dim, index)
                return lowerings[aten.scatter.src](x, dim, index, lowerings[aten.where.self](inside, value, kept))
            load_high = None
            if index.get_dtype() == torch.int64:
                is_low = lambda i: ops.eq(ops.bitwise_right_shift(i, ops.constant(32, torch.int64)),
                                          ops.constant(0, torch.int64))
                low = lambda i: ops.to_dtype(i, halves.HALF)
                load_high = keep_alone(make_pointwise(is_low, override_return_dtype=torch.bool)(index)).make_loader()
                index = keep_alone(make_pointwise(low, override_return_dtype=halves.HALF)(index))
            else:
                index = make_index(index)
            if isinstance(src, ir.IRNode) and src.get_numel() != 1:
                src.realize()
            load_x, load_index = x.make_loader(), index.make_loader()
            load_src = src.make_loader() if isinstance(src, ir.IRNode) else (
                lambda at: ops.constant(src, x.get_dtype()))

            def choose(at):
                one = [0 if d == dim else i for d, i in enumerate(at)]
                here = ops.eq(load_index(one), ops.index_expr(at[dim], index.get_dtype()))
                here = here if load_high is None else ops.and_(load_high(one), here)
                return ops.where(here, load_src(one), load_x(at))
            return ir.TensorBox(ir.Pointwise.create(
                device=x.get_device(), dtype=x.get_dtype(), inner_fn=choose, ranges=sizes))
        return lower

    def scatter_add(x, dim, index, src):
        """The sum at each place of `x` of it and the elements of `src` whose index names the place, as the accelerator has
        no atomic add: `x`, a fill too, `index` and `src` are buffers first, as XLA fuses nothing into a scatter."""
        sizes = list(x.get_size())
        dim = canonicalize_dim(len(sizes), dim)
        picks = index.get_size()[dim]
        if ir.get_device_type(x) != "npu" or list(index.get_size()) != [
                picks if d == dim else n for d, n in enumerate(sizes)] or index.get_size() != src.get_size():
            return realize_operands(x, dim, index, src)
        index = make_index(index)
        made = x.data.data if isinstance(x.data, ir.StorageBox) else None
        if isinstance(made, ir.Pointwise) and not made.num_reads():
            x = keep_alone(x)
        realize_operands(x, src)
        with ir.ComputedBuffer.force_realize():
            load_x, load_index, load_src = x.make_loader(), index.make_loader(), src.make_loader()

        def pick(at, picked):
            """What the element `picked` adds to the place `at`; the first brings that of `x` too."""
            one = [picked[0] if d == dim else i for d, i in enumerate(at)]
            here = ops.eq(load_index(one), ops.index_expr(at[dim], index.get_dtype()))
            first = ops.eq(ops.index_expr(picked[0], torch.int32), ops.constant(0, torch.int32))
            zero = ops.constant(0, x.get_dtype())
            return ops.add(ops.where(here, load_src(one), zero), ops.where(first, load_x(at), zero))
        out = ir.Reduction.create(
            device=x.get_device(), dst_dtype=x.get_dtype(), src_dtype=x.get_dtype(), inner_fn=pick, ranges=sizes,
            reduction_ranges=[picks], reduction_type="sum")
        out.realize()
        return out

    def join(op):
        def lower(*args, **kwargs):
            """Upstream's lowering of `op`, on buffers alone, but of a pad that a convolution's kernel computes."""
            if V.current_node.meta.get("npu_convolution"):
                with inductor_config.patch(force_pointwise_cat=True):
                    return lowerings[op](*args, **kwargs)
            apart = (lambda x: x) if any(map(_is_written, V.current_node.all_input_nodes)) else functools.partial(
                made_apart, constants=op is torch.ops.aten.constant_pad_nd.default)
            args, kwargs = tree_map(lambda x: apart(copy_part(x)), (args, kwargs),
                                    is_leaf=lambda x: isinstance(x, ir.IRNode))
            order_operands(*args, **kwargs)
            out = lowerings[op](*args, **kwargs)
            made = out.data.data if isinstance(out.data, ir.StorageBox) else None
            if type(made) is ir.Pointwise and op is torch.ops.aten.cat.default and ir.get_device_type(out) == "npu":
                out = Concatenation.create(device=made.get_device(), dtype=made.get_dtype(), inner_fn=made.inner_fn,
                                           ranges=made.get_size())
            return out
        return lower

    def cut(op):
        def lower(x, *args, **kwargs):
            """Upstream's lowering of `op`, on a buffer unless what makes `x` is computed with what reads the part: a
            convolution (complex_to_real), or a concatenation (_install_concatenations, Concatenation), whose part is a
            buffer where a pass wants one or a reader does not compute on it: a view's would be the whole's."""
            made = x.data.unwrap_view() if isinstance(x.data, ir.BaseView) else x.data
            if isinstance(made, ir.StorageBox) and isinstance(made.data, Concatenation):
                out = lowerings[op](x, *args, **kwargs)
                if isinstance(made.data, Padded) and ("inductor_realize_to_strides" in V.current_node.meta
                                                      or not _is_computed_on(V.current_node, None)):
                    out = lowerings[torch.ops.aten.clone.default](out)
                    out.realize()
                return out
            source = V.current_node.args[0]
            while source.target in RESHAPES:
                source = source.args[0]
            convolves = V.current_node.meta.get("npu_convolution")
            if not convolves and not _joins_in_readers(source):
                x = x if _is_written(source) else made_apart(x)
                order_operands(x)
            out = lowerings[op](x, *args, **kwargs)
            if V.current_node.meta.get("npu_cut_in_pad"):
                return Padded.create(device=out.get_device(), dtype=out.get_dtype(), inner_fn=out.make_loader(),
                                     ranges=out.get_size())
            return apart(out, *args, **kwargs) if op is torch.ops.aten.slice.Tensor and not convolves else out
        return lower

    def apart(part, dim=0, start=None, end=None, step=1):
        """`part`, a slice of `step`, or where that is no 1 a buffer of its elements (Strided), if what reads it
        does not copy them in a kernel of its own."""
        if step == 1 or ir.get_device_type(part) != "npu" or all(
                user.meta.get("npu_own_kernel") for user in V.current_node.users):
            return part
        part = _made_for_pairs(part)
        out = Strided.create(device=part.get_device(), dtype=part.get_dtype(),
                             inner_fn=part.data.make_loader(), ranges=part.get_size())
        out.realize()
        return out

    user_lowerings[torch.ops.aten.clone.default] = realize_reordered
    for op in INDEXING_OPS:
        user_lowerings[op] = realize_operands
    for op in SLICING_OPS:
        user_lowerings[op] = cut(op)
    for op in GATHERING_OPS:
        user_lowerings[op] = gather(op, index(op))
    aten = torch.ops.aten
    lowerings[gather_rows.PACK], lowerings[gather_rows.PICK] = pack_places, pick_places
    for op in (aten.scatter.src, aten.scatter.value):
        user_lowerings[op] = scatter(op)
    user_lowerings[aten.scatter_add.default] = scatter_add
    for op in JOINING_OPS:
        user_lowerings[op] = join(op)
    for op, put, copied in (
            (aten.index_put.default, index_put_, True), (aten.index_put_.default, index_put_, False),
            (aten._unsafe_index_put.default, _unsafe_index_put_, True),
            (inductor_prims._unsafe_index_put_, _unsafe_index_put_, False)):
        user_lowerings[op] = functools.partial(in_rows, op, put, copied)


def _install_places():
    """One buffer for the equal ranges of places of a graph that only scatters write, or kernels of a lowering's own
    read: XLA fuses an iota into neither, and makes equal ones once."""
    from torch._inductor.lowering import lowerings, user_lowerings

    iota = torch.ops.prims.iota.default

    def reads_buffer(node, user):
        """Whether `user` takes `node` from memory and leaves it as it is."""
        if user.target is torch.ops.aten.expand.default and user.meta["val"].shape == node.meta["val"].shape:
            return bool(user.users) and all(reads_buffer(user, u) for u in user.users)
        if isinstance(user.target, torch._ops.HigherOrderOperator) or user.target is halves.HALVES:
            return user.graph is not V.graph.graph
        return user.target in SCATTERS and user.args[2] is node and user.args[0] is not node

    def places(length, **kwargs):
        """Upstream's lowering, or the buffer of an equal one."""
        node = V.current_node
        if kwargs.get("device") is None or torch.device(kwargs["device"]).type != "npu" or not (
                node.users and all(reads_buffer(node, user) for user in node.users)):
            return None
        made = V.graph.__dict__.setdefault("npu_places", {})
        key = length, kwargs["start"], kwargs["step"], kwargs["dtype"]
        if key not in made:
            made[key] = lowerings[iota](length, **kwargs)
            made[key].realize()
        return made[key]

    user_lowerings[iota] = places


def _install_gather_loops():
    """Compute a sum over the rows a gather picks in the kernel that reads it, a matmul's as one of its loops, where XLA
    runs the three in one loop (gather_window)."""
    from torch._inductor.lowering import lowerings, to_dtype, user_lowerings

    add, mm, total = torch.ops.aten.add.Tensor, torch.ops.aten.mm.default, torch.ops.aten.sum.dim_IntList

    def sum_of_picks(x, *args, **kwargs):
        """Upstream's lowering of a sum, unrolled into its reader; None for any other sum."""
        node = V.graph.current_node
        loop = gather_window.loop_of_reduction(node) if ir.get_device_type(x) == "npu" else None
        if loop is None or not loop.with_reader:
            return None
        with inductor_config.patch(unroll_reductions_threshold=loop.picks + 1):
            out = lowerings[total](x, *args, **kwargs)
        node.meta["loops"] = out.data.data
        return out

    def add_to_picks(bias, a, b, *, beta=1, alpha=1, layout=None):
        """An addmm of such a sum, whose loops go behind the matmul though Inductor gives so many a buffer; else None."""
        node, dtypes = V.graph.current_node.args[0], []
        while node.target in gather_window.CONVERSIONS:
            dtypes.insert(0, node.args[1])
            node = node.args[0]
        if beta != 1 or alpha != 1 or "loops" not in node.meta:
            return None
        bias = node.meta["loops"]
        with ir.IRNode.current_origins(bias.origins):
            bias = functools.reduce(to_dtype, dtypes, ir.TensorBox.create(bias))
            return lowerings[add](lowerings[mm](a, b), bias)

    user_lowerings[total], user_lowerings[torch.ops.aten.addmm.default] = sum_of_picks, add_to_picks


def _install_concatenations():
    """Make a buffer of each operand a concatenation would compute, once for every element of the result, as XLA fuses
    none but a padded concatenation into one; one Pointwise of a concatenation XLA pads (is_padded) and all its readers
    compute on (_is_computed_on); and a buffer of any other stack along the last dimension, computed as one loop."""
    from torch._inductor.lowering import pointwise_cat, user_lowerings

    def cat(inputs, dim=0):
        """The stack, or else the lowering _install_data_movement gives a concatenation."""
        if ir.get_device_type(inputs[0]) != "npu":
            return join(inputs, dim)
        if not any(map(_is_written, V.current_node.all_input_nodes)):
            inputs = [made_apart(x, constants=len(inputs) > 2) for x in inputs]
        for x in inputs:
            made = x.data.unwrap_view() if isinstance(x.data, ir.BaseView) else x.data
            made = made.data if isinstance(made, ir.StorageBox) else made
            if NpuScheduling.is_own_buffer(made, broadcast=True):
                x.realize()
        alike = len({len(x.get_size()) for x in inputs}) == 1 and len(inputs[0].get_size()) > 1
        last = len(inputs[0].get_size()) - 1
        stack = alike and dim % (last + 1) == last and all(x.get_size()[last] == 1 for x in inputs) and len(
            {x.get_dtype() for x in inputs}) == 1
        if alike and is_padded(V.current_node) and not _is_written(V.current_node) and (
                _is_computed_on(V.current_node, dim % (last + 1))):
            V.current_node.meta["npu_in_readers"] = True
            with inductor_config.patch(force_pointwise_cat=True):
                made = join(inputs, dim).data.data
            return Padded.create(device=made.get_device(), dtype=made.get_dtype(), inner_fn=made.inner_fn,
                                 ranges=made.get_size())
        if not stack:
            return join(inputs, dim)
        stacked = pointwise_cat(inputs, last)
        stacked.realize()
        return stacked

    join, user_lowerings[torch.ops.aten.cat.default] = user_lowerings[torch.ops.aten.cat.default], cat


def _joins_in_readers(node):
    """Whether `node` is a concatenation its readers compute (_install_concatenations), or computed on all of one for a
    single reader: XLA moves a slice of it to before that computation, and to the padded operands."""
    def is_on_one(n):
        return "npu_in_readers" in n.meta or torch.Tag.pointwise in getattr(n.target, "tags", ()) and any(
            x.meta["val"].shape == n.meta["val"].shape and is_on_one(x) for x in n.all_input_nodes)

    return "npu_in_readers" in node.meta or len(node.users) == 1 and is_on_one(node)


def _is_computed_on(node, dim):
    """Whether all that reads `node`, a concatenation along `dim`, a reshape with that dimension, or a part of one,
    computes on each element once or reduces them, as a dot's computed operand does, pads it or only cuts it: XLA has
    a maximum of its padded operands, which it fuses, as any elementwise op, but not into a copy, call or broadcast."""
    for user in node.users:
        tags = getattr(user.target, "tags", ())
        if user.target in RESHAPES:
            old, new = node.meta["val"].shape, user.meta["val"].shape
            at = None if dim is None else next((d for d, n in enumerate(new) if n == old[dim] and
                                                math.prod(new[d + 1:]) == math.prod(old[dim + 1:])), None)
            inside = at is not None and _is_computed_on(user, at)
        elif user.target is torch.ops.higher_order.invoke_quant:
            graph = node.graph.owning_module.get_submodule(user.args[0].target).graph
            placeholders = [n for n in graph.nodes if n.op == "placeholder"]
            inside = all(_is_computed_on(p, dim) for p, read in zip(placeholders, user.args[1:]) if read is node)
        elif user.target is torch.ops.aten.cat.default:
            inside = is_padded(user) and not _is_written(user)
        elif user.target is torch.ops.aten.slice.Tensor and node.target is torch.ops.aten.cat.default:
            inside = True
        elif user.target in (*SLICING_OPS, operator.getitem, torch.ops.aten.unsqueeze.default):
            inside = _is_computed_on(user, None)
        elif torch.Tag.pointwise in tags or user.target is torch.ops.prims.convert_element_type.default:
            inside = statically_known_true(user.meta["val"].numel() <= node.meta["val"].numel())
        else:
            inside = torch.Tag.reduction in tags or user.target is torch.ops.torchsim.made_once.default
        if not inside:
            return False
    return True


def _install_prologues():
    """Compute what a matmul reads inside it, as XLA fuses a dot's operands: Inductor would keep out what reads more
    bytes than it makes or a GPU would compute in fp32. One that several read has a copy in each
    (compute_dot_operands)."""
    upstream, fusable = (
        BaseSchedulerNode.can_codegen_in_low_precision, Scheduler.check_prologue_fusion_heuristics_fusable)

    def check_prologue_fusion_heuristics_fusable(self, prologue_node, template_node, why):
        """Yes on npu, else upstream's answer."""
        return template_node.get_device().type == "npu" or fusable(self, prologue_node, template_node, why)

    def can_codegen_in_low_precision(self):
        """Yes for nodes on npu that only move elements, else upstream's answer."""
        return all(type(n) is SchedulerNode and not n.is_template() and n.get_device().type == "npu"
                   and MOVES.issuperset(n._body.op_counts) for n in self.get_nodes()) or upstream(self)

    BaseSchedulerNode.can_codegen_in_low_precision = can_codegen_in_low_precision
    Scheduler.check_prologue_fusion_heuristics_fusable = check_prologue_fusion_heuristics_fusable


def _install_written_results():
    """Fuse a write of a template's result into a part of a tensor (_writes_result) into its kernel; upstream fuses a
    template's epilogue that mutates a tensor only where it is an atomic add."""
    upstream = torch_scheduler._can_fuse_atomic_add_template_epilogue

    def can_fuse_mutation(template_node, epilogue_node):
        """Upstream's answer, and yes for such a write on npu."""
        return upstream(template_node, epilogue_node) or (
            template_node.get_device().type == "npu" and _writes_result(template_node, epilogue_node))

    torch_scheduler._can_fuse_atomic_add_template_epilogue = can_fuse_mutation


def _readers(node):
    """The targets of what reads graph node `node`, through reshapes."""
    return {t for user in node.users for t in (_readers(user) if user.target in RESHAPES else (user.target,))}


def _install_views():
    """Lower a view of a view as one of what the first views, whose index Inductor would compute through both."""
    from torch._inductor.lowering import user_lowerings

    def view(x, sizes):
        """The view; None, for upstream's, where `x` is none."""
        made = x.data if isinstance(x, ir.TensorBox) else x
        return ir.TensorBox(ir.View.create(made.data, sizes)) if type(made) is ir.View and (
            ir.get_device_type(x) == "npu") else None

    for op in RESHAPES:
        user_lowerings[op] = view


def _merged_beside(merge, body, loops):
    """LoopBody `body` with its loops merged by `merge`, `loops` apart."""
    exprs = body.indexing_exprs
    apart = {f"lane_loop{k}": v for k, v in enumerate(loops)}
    body.indexing_exprs = {**exprs, **apart}
    try:
        merged = merge(body)
    finally:
        body.indexing_exprs = exprs
    for name in apart:
        merged.indexing_exprs.pop(name, None)
    return merged


def _install_loops():
    """Give a merged npu loop body the sizes its loops had at first as `dimensions`: XLA iterates over those. Keep the
    loops over a buffer's lanes (memory_space_assignment.lane_loops) and over the rows a row_max reads apart."""
    upstream = LoopBody.merge_loops

    def merge_loops(self):
        """Upstream's on npu, with an index of each such loop alone among the body's, which no merged loop gives: of
        those over the lanes and of the rows that lie together, the last joined again where a tile has too few axes."""
        stored = self.memory_usage[MemoryUsageType.STORE] or self.memory_usage[MemoryUsageType.LOAD]
        if not stored or V.graph.get_buffer(stored[0].buffer_name).get_device().type != "npu":
            return upstream(self)
        lanes, rows = memory_space_assignment.lane_loops(self)
        if "row_max" in self.op_counts:
            lanes = list(dict.fromkeys([row_loop(self), *lanes]))
        loops = list(dict.fromkeys([*lanes, *rows]))
        tries = (_merged_beside(upstream, self, loops[:kept]) for kept in range(len(loops), -1, -1))
        merged = next((merged for merged in tries if len(merged.iter_vars) <= TILE_AXES), None) or _merged_beside(
            upstream, self, lanes)
        merged.dimensions = getattr(self, "dimensions", self.sizes)
        return merged

    LoopBody.merge_loops = merge_loops


def _install_shared_values():
    """Trace what several ops of a loop body read, and no buffer holds, once for each place: upstream traces it again
    for each reader, twice as often with each step of a chain that reads its values twice."""
    upstream, traced = ir.Pointwise.make_loader, weakref.WeakKeyDictionary()

    def make_loader(self):
        load = upstream(self)
        if ir.get_device_type(self) != "npu":
            return load

        def load_once(index):
            if not all(isinstance(at, (int, sympy.Expr)) for at in index):
                return load(index)
            values, key = traced.setdefault(V.ops, {}), (id(self), *index)
            if key not in values:
                values[key] = self, load(index)
            return values[key][1]
        return load_once

    ir.Pointwise.make_loader = make_loader


def _install_siblings():
    """Fuse npu kernels that read one tensor however far apart they stand, and however little of what they read is
    shared: XLA refuses only what would not fit in HBM."""
    def leave_out_npu(upstream):
        """Upstream's rule against a fusion of two nodes, which no npu node is under."""
        return functools.wraps(upstream)(lambda self, node1, node2: getattr(
            node1.get_device(), "type", None) != "npu" and upstream(self, node1, node2))

    for rule in ("are_long_distant_nodes", "can_fusion_increase_peak_memory"):
        setattr(Scheduler, rule, leave_out_npu(getattr(Scheduler, rule)))


def _install_moves():
    """Fuse two npu kernels that only move elements, of whatever tensors, for one reader (_moves_for_one), as XLA does;
    Inductor pairs, and scores above nothing, only kernels that share a tensor. Siblings fuse last, in XLA's order."""
    pairs, score = Scheduler.get_possible_fusions, Scheduler._score_fusion_memory_for_can_fuse

    def get_possible_fusions(self, nodes, is_reorder_round):
        """Upstream's pairs, and then those. Of npu kernels it tries all pairs that read one tensor, not each with the 64
        behind it alone: XLA's list of readers is cut by READER_SLICE only."""
        limit = {"max_fusion_buffer_group_pairwise_attempts": len(nodes)} if any(
            getattr(n.get_device(), "type", None) == "npu" for n in nodes) else {}
        with inductor_config.patch(limit):
            found = _siblings_last(self, nodes, pairs(self, nodes, is_reorder_round))
        sizes = {n: _made_sizes(n) for n in nodes if getattr(n.get_device(), "type", None) == "npu"
                 and all(type(x) is SchedulerNode and not x.is_template() for x in n.get_nodes())}
        return found + [pair for pair in itertools.combinations(sizes, 2) if sizes[pair[0]] & sizes[pair[1]]
                        and _moves_for_one(self, *pair) and pair not in found
                        and self.can_fuse(*pair, is_reorder_round)]

    def score_for_can_fuse(self, node1, node2, **kwargs):
        """Upstream's score, or for those, and for siblings that read other parts of one tensor, the bytes they make, or
        more: as many as Inductor fuses for."""
        found = score(self, node1, node2, **kwargs)
        if found or not (_moves_for_one(self, node1, node2) or _reads_beside(node1, node2)):
            return found
        return max(inductor_config.score_fusion_memory_threshold, sum(
            b.node.get_layout().storage_size() for n in (node1, node2) for b in n.get_outputs()))

    Scheduler.get_possible_fusions, Scheduler._score_fusion_memory_for_can_fuse = get_possible_fusions, score_for_can_fuse


def _install_matches():
    """Match an index with a tile's blocks once: many loops share few indices, and each fusion tried asks again."""
    from torch._inductor.codegen.block_analysis import BlockPatternMatcher

    matched = functools.lru_cache(maxsize=None)(BlockPatternMatcher.match_mod_div_block_expr)

    def match(cls, *args):
        """Upstream's, in lists of the caller's own."""
        found = matched(*args)
        return None if found is None else tuple(map(list, found))

    BlockPatternMatcher.match_mod_div_block_expr = classmethod(match)


def _siblings_last(scheduler, nodes, found):
    """Pairs `found` of `nodes` with the npu siblings behind the others, in the order XLA's multi-output fusion takes
    them: by the bytes both read, then from the last kernel of the program on, each with the partners its tensor lists,
    latest first (_listed). So one kernel is filled after another. It pairs readers of one READER_SLICE of a tensor's list
    alone, and those of two only in a pass behind it."""
    place = {n: i for i, n in enumerate(sorted(nodes, key=lambda n: n.min_order))}
    siblings = [pair for pair in found if _reads_beside(*pair)]
    real = V.graph.scheduler.mutation_real_name
    size = lambda name: V.graph.get_buffer(real.get(name, name)).get_layout().storage_size()
    listed = functools.cache(lambda name: {n: i for i, n in enumerate(_listed(place, name))})

    def order(pair):
        partner, lead = sorted(pair, key=place.get)
        shared = {dep.name for dep in lead.read_writes.reads} & {dep.name for dep in partner.read_writes.reads}
        sizes = {name: size(name) for name in sorted(shared)}
        part = lambda name, n: listed(name)[n] // fusion_order.READER_SLICE
        apart = all(part(name, lead) != part(name, partner) for name in sizes)
        return apart, -sum(sizes.values()), -place[lead], -listed(max(sizes, key=sizes.get))[partner]

    return [pair for pair in found if not _reads_beside(*pair)] + sorted(siblings, key=order)


def _listed(nodes, name):
    """Those of `nodes`, in the program's order, that read tensor `name`, as XLA lists them once its slices are fused,
    the largest first and of equal ones the last (fusion_order): the first reader of a part takes the slice's place, and
    the others go to the end of the list. Where one only copies the part, the slice goes into that one, and then it into
    the others, behind all else, the last copy made, the first in the program, first. What reads the whole tensor reads
    no slice, and stays."""
    parts, whole = {}, V.graph.get_numel(V.graph.scheduler.mutation_real_name.get(name, name))
    for n in nodes:
        if part := frozenset(dep for dep in n.read_writes.reads if dep.name == name):
            size = max(dep.get_numel() for dep in part)
            parts.setdefault((size, n if size == whole else part), []).append(n)
    copies = {part: next((n for n in readers if _only_moves(n)), None) for part, readers in parts.items()}
    fused = sorted(reversed(parts), key=lambda part: -part[0])
    return [copies[part] or readers[0] for part, readers in parts.items()] + [
        n for part in fused if copies[part] is None for n in reversed(parts[part][1:])] + [
        n for part in reversed(fused) if copies[part] for n in parts[part] if n is not copies[part]]


def _fused(graph):
    """What fusion_order.run gives for the graph that `graph` has lowered, which nothing changes any more; run once."""
    if "npu_fused" not in graph.__dict__:
        graph.npu_fused = fusion_order.run(graph.graph)
    return graph.npu_fused


def _takes_in(node1, node2):
    """Whether node2 is the kernel that XLA joins to a value of node1 which stays in memory (fusion_order.takers), or
    reads none; asked of loops alone, no dot's or convolution's kernel."""
    graph = V.graph
    if any(n.is_template() for n in (*node1.get_nodes(), *node2.get_nodes())):
        return True
    if "npu_takers" not in graph.__dict__:
        graph.npu_takers = fusion_order.takers(_fused(graph))
    made = {b.get_name(): fusion_order.source(origin) for n in node1.get_nodes() for b in n.get_outputs()
            if (origin := b.node.get_origin_node()) is not None}
    read = [(n, graph.npu_takers[made[name]]) for n in node2.get_nodes() for name in n.used_buffer_names()
            if made.get(name) in graph.npu_takers]
    return not read or any((origin := n.node.get_origin_node()) is not None and fusion_order.source(origin) in into
                           for n, into in read if n.node is not None)


def _is_read_outside(buf, node):
    """Whether anything but the kernel `node` reads the scheduler's buffer `buf`, which it makes."""
    return any(user.get_name() not in node.get_operation_names() for user in buf.users)


def _computed_type(made):
    """The type XLA compares of siblings' results: that of buffer `made` below its conversions, of a reduction that of
    what it reduces. A 64-bit integer is two of 32 bits without a sign."""
    from pytorchsim.frontend.postgrad.assign_layouts import CONVERT, VIEWS

    dtype, n = made.get_dtype(), made.get_origin_node()
    if not isinstance(getattr(made, "data", None), ir.Reduction) and n is not None and (
            getattr(n.meta.get("val"), "dtype", None) == dtype):
        while n.target is CONVERT or n.target in VIEWS:
            n = n.args[0]
        dtype = n.meta["val"].dtype
    return torch.uint32 if dtype == torch.int64 else dtype


def _computed_dimensions(made):
    """In how many dimensions XLA computes buffer `made`, and the lengths of those of several elements: a reshape that
    only adds or removes some of one element is left outside a fusion, and moved behind an op of one operand, unless
    something else reads it too, or a slice. A transpose that only moves some of one element is such a reshape.
    A transpose that alone reads a result is computed with it.
    A reduction, converted or not, is computed in the dimensions of what it reads. What its reader's lowering made a
    buffer of has no node but those it is computed for: the last of its shape among them is its own, where there is one;
    what update_slice chooses between two tensors is none of theirs."""
    from pytorchsim.frontend.postgrad.assign_layouts import (
        CONVERT, KEPT, ORDERS, VIEWS, _is_elementwise, _moves_units)

    cut, permute = torch.ops.aten.slice.Tensor, torch.ops.aten.permute.default

    def shape(n):
        val = n.meta.get("val")
        return tuple(convert_shape_to_inductor(val.shape)) if isinstance(val, torch.Tensor) else None

    def lengths(size):
        return tuple(n for n in size if n != 1)

    def computed(n, size):
        while len(n.users) == 1 and (user := next(iter(n.users))).target in ORDERS:
            n, size = user, shape(user)
        rank, several, op, stays = len(size), lengths(size), False, False
        while len(n.all_input_nodes) == 1 and (
                n.target in {*VIEWS, *KEPT, cut} or _is_elementwise(n) or n.target is permute and _moves_units(n)):
            before = shape(n.all_input_nodes[0])
            if before is None or n.target is not cut and lengths(before) != lengths(size):
                break
            stays = stays or op and len(n.users) > 1
            if stays and n.target in VIEWS and len(before) != len(size):
                break
            op = _is_elementwise(n) and n.target is not CONVERT
            n, rank, size = n.all_input_nodes[0], len(before), before
        return rank, *several

    size, n = tuple(made.get_layout().size), made.get_origin_node()
    if isinstance(getattr(made, "data", None), Coordinates) or getattr(made, "is_chosen", False):
        return len(size), *lengths(size)
    origins = [n] if n is not None else getattr(getattr(made, "data", None), "origins", ())
    below = n
    while below is not None and below.target is CONVERT:
        below = below.args[0]
    is_reduced = below is not n and torch.Tag.reduction in getattr(below.target, "tags", ())
    if is_reduced or isinstance(getattr(made, "data", None), ir.Reduction):
        for x in [below] if is_reduced else origins:
            if torch.Tag.reduction in getattr(x.target, "tags", ()):
                return computed(x.all_input_nodes[0], shape(x.all_input_nodes[0]))
    alike = [x for x in origins if x is n or shape(x) == size]
    nodes = [x for x in alike if not any(x in reader.all_input_nodes for reader in alike)]
    found = {computed(x, size) for x in nodes}
    return found.pop() if len(found) == 1 else (len(size), *lengths(size))


def _reads_beside(*nodes):
    """Whether npu kernels `nodes`, neither of which reads the other's result, read a tensor in common, if
    other parts of it: XLA fuses such siblings, as the slices a split or an unbind makes, where Inductor counts only
    what is read at the same place."""
    reads, made = ([{dep.name for dep in deps(n)} for n in nodes] for deps in (
        lambda n: n.read_writes.reads, lambda n: n.read_writes.writes))
    return all(getattr(n.get_device(), "type", None) == "npu" for n in nodes) and bool(set.intersection(*reads)) and (
        set.union(*reads).isdisjoint(set.union(*made)))


def _only_moves(node):
    """Whether scheduler node `node` is an npu kernel that reads tensors and only moves their elements."""
    return getattr(node.get_device(), "type", None) == "npu" and bool(node.read_writes.reads) and (
        memory_space_assignment._only_copies(node))


def _made_sizes(node):
    """The sizes of the tensors scheduler node `node` makes, but those of 1."""
    return {tuple(size for size in b.node.get_layout().size if size != 1) for b in node.get_outputs()}


def _moves_for_one(scheduler, *nodes):
    """Whether npu kernels `nodes` read results of one kernel (_reads_one_kernel), or only move elements, of no tensor in
    common, for one reader in the graph: parts that a loop kernel reads, not a dot or a kernel of its own, or scatters'
    results turned back (_turns_back). What they make has the same dimensions. XLA fuses two such fusions, no copy or
    slice that stands as an instruction."""
    again = _reads_one_kernel(scheduler, *nodes)
    if not again and not all(map(_only_moves, nodes)):
        return False
    if set.intersection(*({read.name for read in n.read_writes.reads} for n in nodes)):
        return False
    if not set.intersection(*map(_made_sizes, nodes)):
        return False
    if again:
        return len({_computed_dimensions(b.node)[1:] for n in nodes for b in n.get_outputs()}) == 1
    readers = set.intersection(*({user.node.get_name() for b in n.get_outputs() for user in b.users} for n in nodes))
    readers.discard("OUTPUT")
    if all(map(_turns_back, nodes)):
        return bool(readers)
    readers = [{scheduler.name_to_fused_node.get(user.node.get_name()) for b in n.get_outputs() for user in b.users}
               for n in nodes]
    return all(map(_slices_alone, nodes)) and any(
        type(each.node) is ir.ComputedBuffer for reader in set.intersection(*readers) - {None}
        if not reader.is_template() for each in reader.get_nodes())


def _reads_one_kernel(scheduler, *nodes):
    """Whether npu loop kernels `nodes` each read one result of one and the same kernel, and are fusions to XLA, which
    has them as siblings: each computes several operations, or one of them copies its tensor into other tiles, a unit
    dimension being the rows or lanes of some (assign_layouts). XLA's multi-output fusion runs twice, so the readers of
    what the second run joined stay apart."""
    if any(len(n.read_writes.reads) != 1 or not isinstance(getattr(x.node, "data", None), (ir.Pointwise, ir.Reduction))
           for n in nodes for x in n.get_nodes()):
        return False
    moves = memory_space_assignment.FREE_OPS - {"reduction"} | {"to_dtype"}
    operations = lambda n: sum(k for x in n.get_nodes() for op, k in x._body.op_counts.items() if op not in moves)
    if not any("npu_tiled" in getattr(b.node.origin_node, "meta", {}) for n in nodes for b in n.get_outputs()) and any(
            operations(n) < 2 for n in nodes):
        return False
    makers = {(buf := scheduler.name_to_buf.get(read.name)) and scheduler.name_to_fused_node.get(buf.defining_op_name())
              for n in nodes for read in n.read_writes.reads}
    return len(makers) == 1 and None not in makers and not _joins_readers(*makers)


def _joins_readers(node):
    """Whether the loops of the kernel `node` fall into parts with no tensor in common: siblings that read results of one
    kernel (_reads_one_kernel), which XLA joins in the second run of its multi-output fusion."""
    parts = []
    for n in node.get_nodes():
        names = {dep.name for dep in (*n.read_writes.reads, *n.read_writes.writes)}
        beside = [part for part in parts if part & names]
        parts = [part for part in parts if not part & names] + [names.union(*beside)]
    return len(parts) > 1


def _turns_back(node):
    """Whether scheduler node `node` copies the results of scatters, laid out by the scattered dimensions
    (_put_in_rows), in the order of their tensors, which have unit dimensions: XLA's scatter drops those, and a reshape
    follows."""
    real = V.graph.scheduler.mutation_real_name
    made = [V.graph.name_to_buffer.get(real.get(read.name, read.name)) for read in node.read_writes.reads]
    return bool(made) and all(getattr(x, "made_for", (None, None))[1] is not None for x in made) and all(
        1 in b.node.get_layout().size for b in node.get_outputs())


def _only_converts(node):
    """Whether all the kernel of scheduler node `node` does is copy tensors, or parts of them, into another type: XLA
    fuses such a kernel into no sibling, as it does one that copies them as they are, but parts beside parts."""
    real = V.graph.scheduler.mutation_real_name
    dtype = lambda name: V.graph.get_buffer(real.get(name, name)).get_dtype()
    return memory_space_assignment._only_copies(node) and all(
        dtype(made) != dtype(read.name) for n in node.get_nodes() for made in n.get_buffer_names()
        for read in n.read_writes.reads)


def _only_repeats(node):
    """Whether all the kernel of scheduler node `node` does is repeat tensors: to XLA a broadcast, which it fuses into no
    sibling."""
    real = V.graph.scheduler.mutation_real_name
    elements = lambda name: V.graph.get_buffer(real.get(name, name)).get_numel()
    return memory_space_assignment._only_copies(node) and all(
        elements(made) > elements(read.name) for n in node.get_nodes() for made in n.get_buffer_names()
        for read in n.read_writes.reads)


def _slices_beside(node, other):
    """Whether all the kernel of scheduler node `node` does is copy parts of tensors, one negated or none, and a loop of
    `other` has more than one operation: XLA fuses a slice beside another negated, or one a number is added to."""
    moves = {*memory_space_assignment.FREE_OPS, "to_dtype"}
    computes = lambda body: sum(n for op, n in body.op_counts.items() if op not in moves)
    return _slices_alone(node, {"neg"}) and any(
        computes(n._body) > 1 for n in other.get_nodes() if isinstance(getattr(n, "_body", None), LoopBody))


def _slices_alone(node, but=frozenset()):
    """Whether all the kernel of scheduler node `node` does is copy parts of tensors, `but` ops left aside."""
    real = V.graph.scheduler.mutation_real_name
    elements = lambda name: V.graph.get_buffer(real.get(name, name)).get_numel()
    return memory_space_assignment._only_copies(node, but) and all(
        elements(made) < elements(read.name) for n in node.get_nodes() for made in n.get_buffer_names()
        for read in n.read_writes.reads)


def _install_dot_operands():
    """Fuse what a dot computes (compute_dot_operands) whichever views lie between them: where upstream compares a read
    and a write of as many loops as they stand, compare the elements they walk too; and walk an operand as the dot reads
    it, where Inductor orders its loops by the tensors it is computed from."""
    upstream, fuse_nodes = Scheduler.fusable_read_and_write, Scheduler.fuse_nodes

    def fusable_read_and_write(self, read, write):
        """Upstream's answer, or for an operand of a dot its answer on the loops merged."""
        if upstream(self, read, write):
            return True
        made = self.name_to_buf.get(write.name)
        return (made is not None and made.defining_op_name() in V.graph.invoke_quant_ops
                and isinstance(read, MemoryDep) and upstream(self, read.normalize(), write.normalize()))

    def fuse_nodes_in_order(self, nodes):
        """Upstream's, the loops of each operand of a dot in the order it is written first."""
        for node in nodes:
            if not node.is_template() and not node.is_reduction() and not V.graph.invoke_quant_ops.isdisjoint(
                    node.get_operation_names()):
                write, = node.read_writes.writes
                steps = [int(write.index.coeff(v)) for v in write.var_names]
                order = sorted(range(len(steps)), key=lambda at: -steps[at])
                if order != sorted(order):
                    node.apply_new_loop_order(order)
        return fuse_nodes(self, nodes)

    Scheduler.fusable_read_and_write, Scheduler.fuse_nodes = fusable_read_and_write, fuse_nodes_in_order


def _moves_halves(target):
    """Whether the lowering of the op `target` may leave its 64-bit operands and results as halves: one that computes
    element by element, or that moves, widens or gathers elements."""
    if torch.Tag.pointwise in getattr(target, "tags", ()):
        return True
    aten = torch.ops.aten
    return target in (*RESHAPES, *GATHERING_OPS, *SCATTERS, aten.clone.default, aten.expand.default,
                      aten.permute.default, aten.unsqueeze.default, aten.squeeze.dim, aten.scatter_add.default,
                      aten.topk.default, aten.sort.default, aten.sort.stable, halves.HALVES, halves.JOINED,
                      torch.ops.prims.iota.default, torch.ops.prims.convert_element_type.default)


def _install_halves():
    """Hold 64-bit integers in halves (halves.py), a graph's inputs too: a kernel writes the low 32 bits of each element
    of one and another the high ones (X64SplitLow, X64SplitHigh), and what reads the input reads those."""
    from torch._inductor.graph import GraphLowering

    halves.install(_moves_halves)
    long_division.install()
    upstream = GraphLowering.placeholder

    def placeholder(self, target, args, kwargs):
        """Upstream's, or its join; one that is written in place, or that the graph returns, stays the input itself."""
        x, users = upstream(self, target, args, kwargs), self.current_node.users
        if not (users and isinstance(x, ir.TensorBox) and ir.get_device_type(x) == "npu" and x.get_dtype() == torch.int64):
            return x
        if any(user.op == "output" or getattr(getattr(user.target, "_schema", None), "is_mutable", False) for user in users):
            return x
        read = ir.Pointwise.create(device=x.get_device(), dtype=x.get_dtype(), inner_fn=x.make_loader(),
                                   ranges=x.get_size())
        halves.store_halves(read.data, (Alone, HighHalf))
        return read

    GraphLowering.placeholder = placeholder


def _install_order():
    """Order an npu graph's kernels as XLA's memory scheduler does (kernel_order.xla_order), upstream's aside, with the
    graph's inputs."""
    from torch._inductor import memory

    upstream = memory.reorder_for_peak_memory

    def reorder(nodes, name_to_buf, name_to_fused_node, graph_inputs, graph_outputs):
        """Upstream's order, or XLA's of a graph with npu kernels: its scheduler's, then the copies of graph inputs made
        to be written in place first, the last first, as its copy insertion makes them anew right after the inputs. A
        returned None has no buffer and is no value of the schedule."""
        order = upstream(nodes, name_to_buf, name_to_fused_node, graph_inputs, graph_outputs)
        if not any(node.get_device() is not None and node.get_device().type == "npu" for node in nodes):
            return order
        inputs = [name for name, x in V.graph.graph_inputs.items() if not isinstance(x, sympy.Expr)]
        renames = V.graph.scheduler.mutation_renames
        first = [node for node in nodes if memory_space_assignment.copied_to_write(node, nodes)]
        places = [*inputs, *first, *(node for node in nodes if node not in first)]
        at = {place: i for i, place in enumerate(places)}
        makers = {name: node for node in nodes for name in node.get_buffer_names()}
        outputs = [name for name in graph_outputs if V.graph.try_get_buffer(name) is not None]
        returned = [renames.get(name, name) for name in (*outputs, *(name for name in inputs if name in renames))]
        operands = operand_order.OperandOrder(nodes, V.graph.graph, _fused(V.graph))
        copied = gather_window.copied(nodes)
        read = {node: gather_window.visited(node, lambda name: at.get(makers.get(name, name), -1)) for node in copied}
        steps = [_input_step(place) if place in inputs else
                 _order_step(place, at, makers, read[place] if place in read else operands.of(place)) for place in places]
        loops = {at[node]: (_loop_copies(parts, node, at, makers), sorted(at[makers[name]] for name in held))
                 for node, (parts, held) in copied.items()}
        copies = {at[dep.name]: (at[node], node.get_first_name()) for node in first for dep in node.read_writes.reads}
        steps = kernel_order.with_loops(kernel_order.with_copies(steps, copies), loops)
        steps = kernel_order.with_scalars(steps, *_scalars(nodes, at, makers))
        highs = {name: at[node] for node in nodes if _is_high_half(node) for name in node.get_buffer_names()}
        steps = kernel_order.with_numbers(steps, _numbers(nodes, at, makers, highs))
        views = {(at[node], name): (at[makers.get(name, name)], shape) for node in nodes for name, shape in (
            *_copied_view(node, makers, operands), *_turned_operands(node, at, makers, operands),
            *_read_as_a_column(node, makers), *_read_from_the_start(node, makers))}
        turned = [at[node] for node in nodes if _joins_lanes(node, operands)]
        steps = kernel_order.with_shapes(kernel_order.with_views(steps, views, turned), *_shapes_read(
            nodes, at, makers, operands))
        parts = {at[node]: [(at[makers[name]], name) for name in _first_elements(node) if makers.get(name) not in (
            None, node)] for node in nodes}
        steps = kernel_order.with_parts(steps, parts)
        steps = kernel_order.with_halves(steps, _high_halves(nodes))
        returned = [half for name in returned for half in ((name, (name, "high")) if _is_long(name) else (name,))]
        fills = {at[node] for node in nodes if _is_fill(node)}
        offloaded = {at[node] for node in nodes if any(map(memory_space_assignment._is_offloaded, node.get_nodes()))}
        free = offloaded | {at[node] for node in nodes if _is_broadcast(node) or _is_iota(node)} if offloaded else None
        readers = _listed_readers(nodes, at, operands)
        order = kernel_order.sink_fills(
            steps, kernel_order.xla_order(steps, returned, _more(nodes), free, readers), fills)
        ahead = 0
        for i in order:
            if i >= len(places):
                ahead += i >= len(steps) or not kernel_order.copies_for_a_loop(steps[i])
            elif not isinstance(places[i], str) and places[i] not in first:
                places[i].steps_ahead, ahead = ahead, 0
        order = [places[i] for i in order if i < len(places)]
        order = [place for place in order if not isinstance(place, str)]
        return first[::-1] + [node for node in order if node not in first]

    memory.reorder_for_peak_memory = reorder


def _listed_readers(nodes, at, operands):
    """{a buffer, or the place in `at` of an input: the places of those of `nodes` that read it, as XLA lists them}."""
    read = {dep.name for node in nodes for dep in node.read_writes.reads} | {*V.graph.get_output_names()}
    held = {operands.computes[part]: at[node] for node in nodes for part in node.get_nodes()
            if read.intersection(part.get_buffer_names()) and operands.computes[part] is not None}
    real, loaded = V.graph.scheduler.mutation_real_name, {}
    for part, value in operands.computes.items():
        if value in held:
            names = {name for dep in part.read_writes.reads for name in (dep.name, real.get(dep.name, dep.name))}
            loaded.setdefault(value, set()).update(map(operands.sources.get, names))
    listed = fusion_order.readers(V.graph.graph, held, loaded)
    names = {name: value for name, value in operands.sources.items() if name in at or name in operands.makers}
    return {at.get(name, name): [held[n] for n in listed[value] if n in held]
            for name, value in names.items() if value in listed}


def _tiled_size(buffer):
    """The bytes XLA counts for `buffer`: those of the slot assign_layouts gave it, else of its dimensions in the order
    that takes the fewest. A size of 1 is no dimension, but where picks_a_row."""
    layout, slot = buffer.get_layout(), memory_space_assignment.assigned_slot(buffer)
    word = max(4 // layout.dtype.itemsize, 1)
    sizes = slot[0] if slot else [int(V.graph.sizevars.optimization_hint(n)) for n in layout.size]
    sizes = [n for n in sizes if n != 1] or [1]
    if picks_a_row(buffer):
        held = kernel_order.tiled_elements((1, sizes[-1] if slot else sizes[0]), (2, 1), word)
        held *= math.prod(sizes[:-1] if slot else sizes[1:])
    elif slot:
        held = kernel_order.tiled_elements(sizes, range(len(sizes), 0, -1), word)
    else:
        held = kernel_order.least_bytes(sizes, word)
    return held * layout.dtype.itemsize


def picks_a_row(buffer):
    """Whether `buffer` holds only what one index of the last dimension of a tensor of pairs picks, or an op makes of each
    element of that alone: XLA keeps that dimension, the rows of its tiles, with a size of 1."""
    made = getattr(buffer, "origin_node", None)
    rank = len(buffer.get_size()) if made is not None else 0
    while made is not None and len(made.all_input_nodes) == 1 and (
            made.target is torch.ops.aten.unsqueeze.default and rank < made.meta["val"].dim() or
            made.target in (torch.ops.torchsim.made_once.default, torch.ops.aten.slice.Tensor,
                            torch.ops.aten.permute.default, torch.ops.aten.clone.default)
            or torch.Tag.pointwise in getattr(made.target, "tags", ())):
        made = made.all_input_nodes[0]
    if made is None or made.target is not torch.ops.aten.select.int:
        return False
    source, dim = made.args[0].meta["val"], made.args[1]
    return dim % source.dim() == source.dim() - 1 and source.shape[-1] == 2 and source.dim() > 1


def _input_step(name):
    """The kernel_order.Step of a graph input."""
    numel = V.graph.sizevars.optimization_hint(V.graph.get_numel(name))
    return kernel_order.Step((), {}, frozenset(), int(numel) == 1)


def _loop_copies(names, node, at, makers):
    """(place of what makes it, buffer, bytes) of the buffers `names` that the loop of `node` takes copies of, in the
    order they are made; `at` and `makers` as _order_step's."""
    copies = [(at[makers.get(name, name)], name, _tiled_size(V.graph.get_buffer(name)))
              for name in names if makers.get(name) is not node]
    return sorted(copies)


def _order_step(node, at, makers, operands):
    """The kernel_order.Step of a scheduler node whose memory upstream has planned; `at` {node or graph input: place in
    the graph}, `makers` {buffer: the node that makes it}, `operands` the buffers it reads first, behind one it only
    writes a part of, the first operand of XLA's dynamic-update-slice. What it writes in place is a buffer of its own;
    one no other kernel reads, an argument only read (uncounted_arguments) and the bytes of an empty one are not
    counted. A buffer of 64-bit integers is two."""
    hint, made, elements = V.graph.sizevars.optimization_hint, {}, 0
    is_empty = isinstance(node, NopKernelSchedulerNode) and not node.read_writes.reads
    only_read = memory_space_assignment.uncounted_arguments(node)
    for buf in node.get_outputs():
        name = buf.get_name()
        real = V.graph.scheduler.mutation_real_name.get(name)
        if real in only_read or not _is_read_outside(buf, node):
            continue
        made[name] = 0
        if real is not None:
            made[name] = _tiled_size(V.graph.get_buffer(real))
        elif buf.mpi_buffer.size_free and not is_empty:
            made[name] = _tiled_size(buf.node)
            elements += int(hint(buf.node.get_numel()))
    before = {makers[dep.name] for dep in node.unmet_dependencies if makers.get(dep.name) not in (None, node)}
    before |= {dep.name for dep in node.read_writes.reads if dep.name in at}
    used = {dep.name for dep in node.unmet_dependencies if not (isinstance(dep, WeakDep) and dep.is_fake)}
    before = {at[place] for place in before}
    first = [at[place] for place in (makers.get(name, name) for name in operands) if place in at]
    real = V.graph.scheduler.mutation_real_name
    written = {real[buf.get_name()] for buf in node.get_outputs() if buf.get_name() in real}
    onto = {at[makers[name]] for name in used if real.get(name) in written and at.get(makers.get(name)) in before}
    first = [*sorted(onto - {*first}), *first]
    before = (*(place for place in dict.fromkeys(first) if place in before), *sorted(before - {*first}))
    replaced = _replaced(node, made)
    for name in [name for name in made if _is_long(name)]:
        made[name, "high"] = made[name] // 2
        made[name] -= made[name, "high"]
    used |= {(name, "high") for name in used if _is_long(name)}
    return kernel_order.Step(before, made, frozenset(used), elements == 1, replaced, reads=_read_by_result(node))


def _read_by_result(node):
    """{buffer that scheduler node `node` makes: the buffers of other kernels it is computed from}."""
    read = {}
    for sub in node.get_nodes():
        names = {dep.name for dep in sub.read_writes.reads}
        names = names.union(*(read[name] for name in names if name in read)) - read.keys()
        read.update((name, frozenset(names)) for name in sub.get_buffer_names())
    return read


def _copied_view(node, makers, operands):
    """[(buffer, shape)] of the view of another kernel's result that scheduler node `node` only copies, or []: one of
    another shape, whose elements lie as the view's, as they do not where a dimension is cut or joined but by whole
    tiles (_joins_lanes)."""
    made = operands.computes.get(node)
    if made is None or made.target is not torch.ops.aten.clone.default:
        return []
    view = source = made.args[0]
    while source.target in COPIED_VIEWS:
        source = source.args[0]
    shape = lambda x: [n for n in x.meta["val"].shape if n != 1]
    if view.meta["val"].shape == source.meta["val"].shape or (
            view.target in RESHAPES and shape(view) != shape(view.args[0]) and not _joins_lanes(node, operands)):
        return []
    return [(dep.name, tuple(view.meta["val"].shape)) for dep in node.read_writes.reads
            if makers.get(dep.name) not in (None, node) and operands.sources.get(dep.name) is source]


def _turned_operands(node, at, makers, operands):
    """[(buffer, shape)] of what the hand-written kernel of scheduler node `node` reads in other dimensions than those it
    is made in; a copy to another layout that the graph turns back (assign_layouts) keeps those of what it copies."""
    if not isinstance(getattr(node, "node", None), ir.UserDefinedTritonKernel):
        return []
    lies = lambda x: [(n, step) for n, step in zip(x.shape, x.stride()) if n != 1]
    turn = lambda n, x: x.reshape(n.meta["val"].shape) if n.target in RESHAPES else n.target(x, *n.args[1:])
    plain = lambda n: torch.empty(n.meta["val"].shape, device="meta")
    origins, found = gather_window._origins(node), []
    for name in {dep.name for dep in node.read_writes.reads}:
        made = operands.sources.get(name)
        if makers.get(name) is node or makers.get(name, name) not in at or not isinstance(
                getattr(made, "meta", {}).get("val"), torch.Tensor):
            continue
        if made.target is torch.ops.aten.clone.default and made.args[0].target in COPIED_VIEWS and len(made.users) == 1:
            view, (back, *_) = made.args[0], made.users
            copied = plain(view.args[0])
            if back.target in COPIED_VIEWS and lies(turn(back, turn(view, copied))) == lies(copied):
                made = back
        views = [(made, plain(made))]
        for view, x in views:
            views += [(n, turn(n, x)) for n in view.users if n.target in COPIED_VIEWS]
        found += [(name, tuple(x.shape)) for view, x in views
                  if lies(x) != lies(views[0][1]) and origins.intersection(view.users)]
    return found


def _read_as_a_column(node, makers):
    """[(buffer, shape)] of what scheduler node `node` reads or makes as a column, as XLA's reduce-window of a vector is
    over one (the attribute sums_a_column): its operand, each through a bitcast of its own, or its result, which a kernel
    that repeats it reads through a bitcast apart from the others'."""
    over = lambda n: memory_space_assignment._kernel_attribute(n, "sums_a_column", False)
    written = {V.graph.scheduler.mutation_real_name.get(dep.name) for dep in node.read_writes.writes}
    names = {dep.name for dep in node.read_writes.reads if makers.get(dep.name) not in (None, node)} - written
    if over(node):
        return [(name, ("column", node.get_name())) for name in names]
    repeats = isinstance(getattr(node.node, "data", None), ir.Pointwise) and len(node.node.get_size()) > 1
    return [(name, "repeated" if repeats else "vector") for name in names if over(makers[name])]


def _read_from_the_start(node, makers):
    """[(buffer, shape)] of what scheduler node `node` reads the first elements of where they lie, by an as_strided: a
    bitcast to XLA, as any other part is a slice, a kernel of its own."""
    found = []
    for n in gather_window._origins(node):
        if n.target is torch.ops.aten.as_strided.default and n.meta["val"].is_contiguous() and not (
                n.meta["val"].storage_offset()):
            source = n.args[0]
            while source.target is torch.ops.torchsim.made_once.default:
                source = source.args[0]
            made = {dep.name: gather_window._origins(makers[dep.name]) for dep in node.read_writes.reads
                    if makers.get(dep.name) not in (None, node)}
            found += [(name, tuple(n.meta["val"].shape)) for name, of in made.items() if source in of and n not in of]
    return found


def _joins_lanes(node, operands):
    """Whether scheduler node `node` only copies a reshape of its operand that cuts the last dimension into rows that
    fill tiles and lanes that do, or joins such: XLA's copy to another layout between two bitcasts, no reshape."""
    made = operands.computes.get(node)
    if made is None or made.target is not torch.ops.aten.clone.default or made.args[0].target not in RESHAPES:
        return False
    after = view = made.args[0]
    while view.target in RESHAPES:
        view = view.args[0]
    before, after = ([n for n in x.meta["val"].shape if n != 1] for x in (view, after))
    if not before or not after or before[-1] == after[-1]:
        return False
    lanes, whole = sorted((before[-1], after[-1]))
    return lanes % fusion_order.LANES == 0 and whole % lanes == 0 and (
        after[-1] == whole or after[-2] % fusion_order.SUBLANES == 0)


def _shapes_read(nodes, at, makers, operands):
    """kernel_order.with_shapes' operands: of each buffer that kernels of `nodes`, copies aside, read in several shapes,
    those each reads it in, a transpose or a unit dimension aside; and those of them whose maker, a loop that reduces
    nothing, XLA computes again for a shape that lies as the other, one fusion of both then."""
    shape = lambda n: tuple(size for size in n.meta["val"].shape if size != 1)
    found, several, computed = {}, {}, set()
    for node in nodes:
        origins = gather_window._origins(node)
        for name in {dep.name for dep in node.read_writes.reads}:
            source, maker = operands.sources.get(name), makers.get(name, name)
            value = getattr(source, "meta", {}).get("val")
            if maker is node or maker not in at or not isinstance(value, torch.Tensor) or value.dtype == torch.int64:
                continue
            views, read = [(source, False)], []
            for view, is_turned in views:
                views += [(n, is_turned or n.target not in RESHAPES and shape(n) != shape(view)) for n in view.users
                          if n.target in COPIED_VIEWS]
                if not any(n in origins and n.target not in COPIED_VIEWS for n in view.users):
                    continue
                several.setdefault(name, set()).add(shape(view))
                read.append(None if is_turned or shape(view) == shape(source) else shape(view))
                if read[-1] and maker in nodes and _is_plain_loop(maker) and (
                        fusion_order.placed(view.meta["val"]) == fusion_order.placed(value)):
                    computed.add(name)
            if any(read) and not _only_moves(node):
                found[at[node], name] = (at[maker], [*dict.fromkeys(read)])
    return {key: read for key, read in found.items() if len(several[key[1]]) > 1}, computed


def _is_plain_loop(node):
    """Whether scheduler node `node` is a loop kernel that computes something, no dot, and reduces nothing."""
    return not _only_moves(node) and all(isinstance(getattr(part.node, "data", None), ir.Pointwise)
                                         for part in node.get_nodes())


def _more(nodes):
    """How many instructions XLA's graph has beside kernel_order's steps of `nodes`: the constant of each fill, but not
    even the fill where hand-written kernels only write to its buffer; those a hand-written kernel stands for; and the
    bitcast of each single element that a kernel takes out of a tensor."""
    def only_written(user, name):
        if not isinstance(getattr(user, "node", None), ir.UserDefinedTritonKernel):
            return False
        written = {dep.name for dep in user.node.arg_accesses.read_writes.writes}
        return all(param in written for param, arg in user.node.kernel_args.items()
                   if isinstance(arg, ir.IRNode) and arg.get_name() == name)

    hint = V.graph.sizevars.optimization_hint
    more = sum(int(hint(V.graph.get_numel(buf.get_name()))) == 1 and bool(buf.users)
               for node in nodes if _only_moves(node) for buf in node.get_outputs())
    for node in nodes:
        more += memory_space_assignment._kernel_attribute(node, "instructions", 1) - 1
        made = getattr(node.node, "data", None)
        if isinstance(made, ir.Pointwise) and not isinstance(made, ir.Scatter) and (
                made.inner_fn_opcount().used_ops == {"constant"}):
            users = [(user.node, buf.get_name()) for buf in node.get_outputs() for user in buf.users]
            more += -1 if users and all(only_written(*user) for user in users) else 1
    return more


def _first_elements(node):
    """The vectors scheduler node `node` reads whole but for their first elements, and whole but for as many last ones:
    XLA reads a slice there, which is a bitcast of the vector where the two fill the same tiles."""
    found, size = [], lambda name: int(V.graph.sizevars.optimization_hint(V.graph.get_numel(name)))
    reads = [dep for dep in node.read_writes.reads if isinstance(dep, MemoryDep)]
    for name in sorted({dep.name for dep in reads}):
        places = [(dep.index, int(dep.get_numel())) for dep in reads if dep.name == name]
        behind = [int(a - b) for a, n in places for b, m in places
                  if (a - b).is_Integer and a - b > 0 and min(n, m) >= size(name) - int(a - b)]
        buf = V.graph.get_buffer(name)
        if behind and buf.has_tensor_output() and size(name) in buf.get_size():
            word = max(4 // V.graph.get_dtype(name).itemsize, 1)
            held = {kernel_order.tiled_elements((n,), (1,), word) for n in (size(name), size(name) - max(behind))}
            found += [name] * (len(held) == 1)
    return found


def _is_fill(node):
    """Whether scheduler node `node` fills a tensor with a constant, all of it, not some places of it as a scatter does,
    which reads the tensor it writes to, nor a single element without a dimension; or only repeats the elements of an
    input of the graph, in the dimensions it has then: with a reshape behind it that is a fusion to XLA, which stays
    where it is."""
    made, hint = getattr(node.node, "data", None), V.graph.sizevars.optimization_hint
    if not isinstance(made, ir.Pointwise) or isinstance(made, ir.Scatter):
        return False
    ops, size, read = made.inner_fn_opcount().used_ops, int(hint(node.node.get_numel())), node.read_writes.reads
    if ops != {"load"}:
        return ops == {"constant"} and bool(node.node.get_layout().size)
    sizes = {tuple(k for k in n.meta["val"].shape if k != 1) for n in gather_window._origins(node)
             if n.target is torch.ops.aten.expand.default}
    return len(read) == 1 and sizes <= _made_sizes(node) and all(dep.name in V.graph.graph_inputs and int(hint(
        V.graph.graph_inputs[dep.name].get_numel())) < size for dep in read)


def _is_broadcast(node):
    """Whether scheduler node `node` only repeats the elements of a tensor, XLA's broadcast: a reshape behind it that
    leaves the last dimension as it is, is a bitcast, another a fusion with it."""
    made, origins = getattr(node.node, "data", None), gather_window._origins(node)
    repeats = [n for n in origins if n.target is torch.ops.aten.expand.default]
    if not isinstance(made, ir.Pointwise) or isinstance(made, ir.Scatter) or not repeats or (
            made.inner_fn_opcount().used_ops != {"load"} or len(node.read_writes.reads) != 1):
        return False
    last = lambda sizes: next((n for n in reversed(sizes) if n != 1), 1)
    return all(last(n.meta["val"].shape) == last(sizes) for n in repeats for sizes in _made_sizes(node))


def _is_iota(node):
    """Whether scheduler node `node` only counts the places of a tensor from zero, XLA's iota; from another number, or
    by more than one, it is a fusion."""
    made, counts = getattr(node.node, "data", None), [
        n for n in gather_window._origins(node) if n.target is torch.ops.prims.iota.default]
    return isinstance(made, ir.Pointwise) and not isinstance(made, ir.Scatter) and not node.read_writes.reads and (
        made.inner_fn_opcount().used_ops == {"index_expr"}) and bool(counts) and all(
        (n.kwargs.get("start", 0), n.kwargs.get("step", 1)) == (0, 1) for n in counts)


def _scalars(nodes, at, makers):
    """The ops on single elements that the kernels of `nodes` compute inside, as kernel_order.with_scalars takes them:
    XLA fuses none into a kernel. A mean is its reduction and a multiply; `at` and `makers` as _order_step's."""
    graph, hint = V.graph.graph, V.graph.sizevars.optimization_hint
    position = {n: i for i, n in enumerate(graph.nodes)}
    mean, convert = torch.ops.aten.mean.dim, torch.ops.prims.convert_element_type.default
    negation = torch.ops.aten.logical_not.default
    anys = (torch.ops.aten.any.default, torch.ops.aten.any.dim, torch.ops.aten.any.dims)
    views = (*COPIED_VIEWS, torch.ops.aten.clone.default, torch.ops.aten.expand.default,
             torch.ops.torchsim.made_once.default)
    computed_from_inputs = set()
    for n in graph.nodes:
        if n.op == "placeholder" or computed_from_inputs.intersection(n.all_input_nodes):
            computed_from_inputs.add(n)

    def is_view(n):
        """A convert right behind a reduction is part of it, as XLA fuses it; so is the last not of an `all`, which
        PyTorch computes as not any not and the v6e's program as one reduction by and."""
        if n.target is negation:
            made = source(n.args[0])
            return made.target in anys and source(made.args[0]).target is negation
        if n.target is convert:
            made = source(n.args[0]).target
            return made is not mean and torch.Tag.reduction in getattr(made, "tags", ())
        return n.target in views

    def source(n):
        while is_view(n):
            n = n.args[0]
        return n

    def users(n):
        for user in n.users:
            yield from users(user) if is_view(user) else (user,)

    def count(n):
        """XLA's instructions on single elements that compute `n`; those on 64-bit integers are with_numbers'."""
        value = n.meta.get("val")
        if n not in computed_from_inputs or is_view(n) or not isinstance(value, torch.Tensor) or (
                int(hint(value.numel())) != 1):
            return 0
        if any(x.meta["val"].dtype in (torch.int64, halves.HALF) for x in (n, *n.all_input_nodes)
               if isinstance(x.meta.get("val"), torch.Tensor)):
            return 0
        if n.target is torch.ops.aten.sigmoid.default:
            return 4
        return int(n.target is mean or torch.Tag.pointwise in getattr(n.target, "tags", ()))

    kernels = [node for node in nodes if not isinstance(node, NopKernelSchedulerNode)]
    held = {n.target: n for n in graph.find_nodes(op="placeholder")}
    made = {}
    for node in kernels:
        for sub in (sub for sub in node.get_nodes() if isinstance(sub.node, ir.ComputedBuffer)):
            name, origins = sub.node.get_name(), [n for n in sub.node.get_origins() if n in position]
            if origins and int(hint(V.graph.get_numel(name))) == 1:
                held[name] = source(max(origins, key=position.get))
                if not sub.is_reduction() and count(held[name]):
                    made[held[name]] = (at[node], name)
    ops, readers = {}, {}
    for node in kernels:
        origins = {n for sub in node.get_nodes() if isinstance(sub.node, ir.ComputedBuffer)
                   for n in sub.node.get_origins() if n in position}
        reads = {held[dep.name]: (at[makers.get(dep.name, dep.name)], dep.name) for dep in node.read_writes.reads
                 if dep.name in held and makers.get(dep.name) is not node
                 and int(hint(V.graph.get_numel(dep.name))) == 1}
        if not reads:
            continue
        found, computed = dict(reads), []
        for n in sorted(origins, key=position.get):
            operands = [found[x] for x in map(source, n.all_input_nodes) if x in found]
            if n in reads:
                operands = [reads[n]] if n.target is mean else []
            if not operands or not count(n) or made.get(n, (None,))[0] == at[node]:
                continue
            computed.append(n)
            if n in made:
                found[n] = made[n]
                continue
            for i in range(count(n)):
                size = kernel_order.tiled_bytes((1,), (1,), n.meta["val"].dtype.itemsize)
                ops.setdefault((n, i), (operands, size))
                operands = [(n, i)]
            found[n] = operands[0]

        def read(n):
            """Whether the kernel computes more on `n` than single elements."""
            rest = {user for user in users(n) if user in origins}
            return not rest or not rest.issubset(computed)

        own = [found[n] for n in computed if read(n)]
        dropped = [taken for n, taken in reads.items() if n in computed or not read(n)]
        if computed:
            readers[at[node]] = (own, dropped)
    return ops, readers


def _high_halves(nodes):
    """{buffer of the high half of a 64-bit number: that of its low one} where one of scheduler `nodes` makes both."""
    made = [[buf.node for buf in node.get_outputs() if isinstance(buf.node, ir.ComputedBuffer)] for node in nodes]
    return {high.get_name(): low.get_name() for buffers in made for low, high in itertools.combinations(buffers, 2)
            if halves.of_one_value(low, high)}


def _is_high_half(node):
    """Whether scheduler node `node` makes the high half of a single 64-bit number that other kernels read."""
    if not isinstance(getattr(node.node, "data", None), HighHalf):
        return False
    return int(V.graph.sizevars.optimization_hint(node.node.get_numel())) == 1


def _numbers(nodes, at, makers, highs):
    """{(the step of the low 32 bits of a 64-bit number, of its high): {step of a node that reads it: its uses}}, as
    with_numbers takes; `highs`: {buffer of high 32 bits: its step}. XLA reads a number as a vector of one element, in a
    kernel that does not convert it, through a reshape."""
    found, graph = {}, V.graph.graph
    source_of = lambda name: next(iter(makers[name].read_writes.reads)).name
    sources = {source_of(high): high for high in highs}
    read = {name: {dep.name for dep in node.read_writes.reads} for name, node in makers.items()
            if name not in highs and V.graph.get_dtype(name) == halves.HALF}
    lows = {sources[source_of(name)]: name for name, names in read.items()
            if len(names) == 1 and names <= sources.keys()}
    for node in nodes:
        for sub in node.get_nodes():
            body = getattr(sub, "_body", None)
            for high, low, values in _numbers_read(body, lows) if body else ():
                uses = found.setdefault((at[makers[low]], highs[high]), {}).setdefault(at[node], set())
                uses |= _uses_of(values, high)
                number, = (n for n in graph.find_nodes(op="placeholder") if n.target == source_of(low))
                parts = [part for user in number.users if user.target is halves.HALVES for part in user.users]
                vectors = {user for n in (number, *parts) for user in n.users
                           if isinstance(held := user.meta.get("val"), torch.Tensor)
                           and held.numel() == 1 and held.dim() != number.meta["val"].dim()}
                if "itself" in uses and vectors & set(sub.node.get_origins()):
                    uses.add("reshaped")
    return found


def _numbers_read(body, lows):
    """(the buffer of its high half, of its low one, its values) for each 64-bit number LoopBody `body` reads of `lows`,
    {high: low}: the number joined of both, or the halves where it computes on those."""
    graph, joined = body.root_block.graph, set()
    for value in graph.find_nodes(op="call_method", target="bitwise_or"):
        high, low = (_loaded(half) for half in value.args[1:3])
        if high in lows and lows[high] == low:
            joined.add(high)
            yield high, low, {value}
    loads = [n for n in graph.find_nodes(op="call_method", target="load")]
    for high, low in lows.items():
        values = {n for n in loads if n.args[1] in (high, low)}
        if high not in joined and values:
            yield high, low, values


def _uses_of(values, high):
    """What becomes of the 64-bit number that is `values` of a loop body, itself or its halves, as with_numbers names it:
    "index" where it, wrapped or moved by constants alone, is the place of a load or store; "moved" where a constant is
    added to it, and where its halves are read for that alone, its carry too; "sum" where something else is added; what
    is added to its half in buffer `high` is the carry of that."""
    def steady(value):
        """Whether `value` is the same in each element: a constant, or made of the number and constants alone."""
        return not isinstance(value, torch.fx.Node) or value.op == "placeholder" or value in values or (
            value.op == "call_method" and value.target not in ("load", "get_index") and all(map(steady, value.all_input_nodes)))

    def adds_constant(value):
        """Whether a constant is added to what is made of `value`, a half, and constants alone."""
        return any(steady(user) and (adds_constant(user) or user.target == "add" and not any(
            n.target == "constant" and n.args[1] == 0 for n in user.args[1:])) for user in value.users if user.users)

    moves = all(value.target == "load" for value in values) and any(
        adds_constant(value) for value in values if value.args[1] != high)

    def uses(value):
        found = set()
        for user in value.users:
            if user.op == "call_module" and str(user.target).startswith("set_indirect"):
                found.add("index")
            elif user.target == "to_dtype" and user.args[2] == torch.float32 and value in values:
                found.add("float")
            else:
                beyond = uses(user) if user.users and steady(user) else {"itself"}
                if moves and user.users and steady(user) and "itself" in beyond:
                    beyond = beyond - {"itself"} | {"moved"}
                carries = value.target == "load" and value.args[1] == high
                adds = user.target == "add" and not carries and beyond != {"index"} and not all(
                    n is value or n.target == "constant" and n.args[1] == 0 for n in user.args[1:])
                found |= {"moved"} if adds and steady(user) and value in values else beyond | ({"sum"} if adds else set())
        return found

    return set().union(*map(uses, values))


def _loaded(value):
    """The buffer that `value` of a loop body is an element of, through conversions, shifts and masks, or None."""
    while isinstance(value, torch.fx.Node) and value.target != "load":
        value = value.args[1] if value.op == "call_method" and len(value.args) > 1 else None
    return value.args[1] if isinstance(value, torch.fx.Node) else None


def _is_long(name):
    """Whether the buffer `name` holds 64-bit integers, which XLA has as two results of 32 bits."""
    return V.graph.get_dtype(V.graph.scheduler.mutation_real_name.get(name, name)) == torch.int64


def _replaced(node, made):
    """The buffers whose place a result of `node`, one of `made`, may take as XLA's buffers do: it is computed from them
    element by element, whatever else goes into it, and is of their type."""
    dtype = V.graph.get_dtype

    @functools.cache
    def kept(name):
        """Whether each element of the buffer `name` is read for the same element of a result alone."""
        for part in node.get_nodes():
            reads = [dep for dep in part.read_writes.reads if dep.name == name]
            if not reads:
                continue
            writes = list(part.read_writes.writes)
            if part.is_reduction() or part.is_template() or [len(reads), len(writes)] != [1, 1] or not all(
                    isinstance(dep, MemoryDep) for dep in (*reads, *writes)):
                return False
            read, write = reads[0].normalize(), writes[0].normalize()
            if (read.index, read.size) != (write.index, write.size) or write.name not in made and not kept(write.name):
                return False
        return True

    results = {dtype(name) for name in made}
    return frozenset(dep.name for dep in node.read_writes.reads if dtype(dep.name) in results and kept(dep.name))


def install():
    """Register npu with Inductor: NpuScheduling and NpuWrapperCodegen, no-op device overrides, the post-grad
    passes for npu graphs; and, process-wide, keep every axis of a kernel its own (up to three pointwise), a reduction
    one kernel (upstream splits one of few outputs for a GPU's parallelism, and unrolls one of few elements into what
    reads it) that computes what it reads whatever tiling that had alone (can_fuse holds the axes against each other),
    of as many ops as it takes, round a cast of an intermediate, and fuse chained matmuls behind Inductor's fusion."""
    from pytorchsim.frontend.postgrad import PASSES

    register_backend_for_device("npu", NpuScheduling, NpuWrapperCodegen, device_custom_pass=PASSES)
    register_device_op_overrides("npu", NoOpDeviceOpOverrides())
    _install_own_buffers()
    _install_data_movement()
    _install_gather_loops()
    _install_concatenations()
    _install_places()
    _install_prologues()
    _install_written_results()
    _install_views()
    _install_siblings()
    _install_matches()
    _install_moves()
    _install_dot_operands()
    _install_loops()
    _install_shared_values()
    _install_halves()
    _install_order()
    inductor_config.triton.prefer_nd_tiling = True
    inductor_config.triton.max_tiles = 3
    inductor_config.triton.tile_reductions = True
    inductor_config.triton.tiling_prevents_reduction_fusion = False
    inductor_config.split_reductions = False
    inductor_config.unroll_reductions_threshold = 1
    inductor_config.max_fusion_size = sys.maxsize
    inductor_config.emulate_precision_casts = True
    inductor_config._post_fusion_custom_pass = chained_mm.FuseChained()
