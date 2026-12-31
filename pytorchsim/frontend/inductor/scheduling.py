"""npu's Inductor backend: NpuScheduling, upstream's Triton scheduling with each kernel planned at codegen, no fusion
of nodes whose axes do not nest, and a buffer for what XLA fuses into no reader (a reduction, what a broadcast reads);
NpuWrapperCodegen, no-op device overrides, the post-grad passes as custom pass."""

import collections
import functools
import itertools
import math
import operator

import sympy
import torch
from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor.codegen.common import (
    BackendFeature,
    NoOpDeviceOpOverrides,
    register_backend_for_device,
    register_device_op_overrides,
)
from torch._inductor.codegen.simd import CantSplit, SIMDKernel
from torch._inductor.codegen.triton import PLAIN_REDUCTION_TYPES, FixedTritonConfig, TritonScheduling
from torch._inductor.loop_body import LoopBody, MemoryUsageType
from torch._inductor.runtime import hints
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.runtime.runtime_utils import ceildiv, last_power_of_2, next_power_of_2
from torch._inductor.scheduler import BaseSchedulerNode, Scheduler, SchedulerNode
from torch._inductor.utils import prefix_is_reduction, sympy_dot
from torch._inductor.virtualized import V
from triton._utils import TRITON_MAX_TENSOR_NUMEL

from pytorchsim import config
from pytorchsim.frontend.inductor import memory_space_assignment, reduction_window
from pytorchsim.frontend.inductor.backend_options import TemplateMeta
from pytorchsim.frontend.inductor.kernel import NpuKernel
from pytorchsim.frontend.inductor.templates import mm
from pytorchsim.frontend.inductor.wrapper import NpuWrapperCodegen

logger = config.setup_logger()

FREE_OPS = frozenset(("load", "constant", "to_dtype", "index_expr"))

EXPENSIVE_OPS = frozenset(("indirect_indexing", "load_seed", "sin", "cos", "tan"))

INDEXING_OPS = tuple(getattr(getattr(torch.ops.aten, name), overload) for name, overload in (
    ("index", "Tensor"), ("_unsafe_index", "Tensor"), ("gather", "default"), ("index_put", "default"),
    ("_unsafe_index_put", "default"), ("index_put_", "default")))

SLICING_OPS = tuple(getattr(getattr(torch.ops.aten, name), overload) for name, overload in (
    ("slice", "Tensor"), ("select", "int"), ("split", "Tensor"), ("split_with_sizes", "default"), ("unbind", "int")))

JOINING_OPS = (torch.ops.aten.cat.default, torch.ops.aten.constant_pad_nd.default)


def _gathers_or_scatters(node):
    """Whether a scheduler node stores at computed indices, or loads at ones that differ over its loops: a row chosen
    once for the whole kernel is XLA's dynamic-slice."""
    if isinstance(getattr(node.node, "data", None), ir.Scatter):
        return True
    body = getattr(node, "_body", None)
    if not isinstance(body, LoopBody):
        return False
    loops = {v for some in body.vars for v in some}
    symbols = {symbol for load in body.memory_usage[MemoryUsageType.LOAD]
               for symbol in body.indexing_exprs[load.index_name].free_symbols & set(body.indirect_vars)}
    return any(not memory_space_assignment.is_steady(body, symbol, dict.fromkeys(loops)) for symbol in symbols)
RESHAPES = (torch.ops.aten.view.default, torch.ops.aten._unsafe_view.default, torch.ops.aten.reshape.default)

MATMULS = frozenset((torch.ops.aten.mm.default, torch.ops.aten.mm.dtype, torch.ops.aten.addmm.default))

MOVES = memory_space_assignment.FREE_OPS | {"where", "ge", "gt", "le", "lt", "and_", "logical_and", "bitwise_and"}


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
    """The most elements of a block over the axes `lengths`: Triton's own limit for a reduction, as reduction_window's
    tiles have, and Inductor's lower one for a pointwise kernel."""
    return TRITON_MAX_TENSOR_NUMEL if any(map(prefix_is_reduction, lengths)) else hints.TRITON_MAX_TENSOR_NUMEL


def blocks(lengths, lane, lanes):
    """{prefix: block} of the axes `lengths`, outermost first, as PTB places them: the axes inside the lane axis (the
    outermost of length above one; those outside it 1) filled innermost-out within one lane's `lane` elements, a power
    of two over each or the largest left, which it loops over; the lane axis over `lanes` with what is left."""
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
    if isinstance(n, int) and n % out[prefixes[at]]:
        short, cut = next_power_of_2(n) // out[prefixes[at]], {}
        for prefix in prefixes[at + 1:]:
            if not prefix_is_reduction(prefix) and lengths[prefix] == out[prefix]:
                cut[prefix] = min(short, out[prefix])
                short //= cut[prefix]
        if short == 1:
            out = {p: b // cut.get(p, 1) for p, b in out.items()}
            out[prefixes[at]] = next_power_of_2(n)
    return {**dict.fromkeys(prefixes[:at], 1), **out}


def minor_axis(nodes, lengths, lanes):
    """The axis of `lengths` the lanes take in the reductions `nodes`, as XLA lays a reduce's operand: the one the widest
    read steps by least in memory (row-major, a reduced axis no exception), of at least lanes / 4 elements; or None."""
    axes = [p for p, n in lengths.items() if n != 1]
    widest, minor = 0, None
    for body in (n._body.merge_loops() for n in nodes):
        loops = [(v, n) for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns) if n != 1]
        if [n for _, n in loops] != [lengths[p] for p in axes] or not all(isinstance(lengths[p], int) for p in axes):
            continue
        for index in body.get_read_exprs():
            strides = V.graph.sizevars.stride_vars(index, [v for v, _ in loops])
            read = [(s, p) for s, p in zip(strides, axes) if s != 0]
            width = math.prod(lengths[p] for _, p in read)
            if width > widest and all(s.is_Integer for s, _ in read):
                widest = width
                minor = next((p for _, p in sorted(read) if lengths[p] * 4 >= lanes), None)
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


def block_plans(lengths, lane, lanes, minor=None):
    """`blocks`, or `minor_blocks` of the axis `minor`, of a lane of `lane` elements, then of half as many, and so on to
    one: each different plan once."""
    plans = []
    while lane >= 1:
        plan = minor_blocks(lengths, minor, lane, lanes) if minor else blocks(lengths, lane, lanes)
        if plan not in plans:
            plans.append(plan)
        lane //= 2
    return plans


def whole_plans(lengths, lane, lanes):
    """`block_plans` of the reduced axes within what the pointwise ones, a block each, leave of a lane of `lane`
    elements; none where they leave nothing or an axis's length is unknown."""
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
    walks those axes would address through // and %; one over several axes at once does not."""
    def ends(sizes):
        return set(itertools.accumulate((n for n in reversed(sizes) if n != 1), operator.mul))
    axes = sorted(zip(layout.stride, layout.size), key=lambda a: int(a[0]), reverse=True)
    return not ends([n for sizes in ranges for n in sizes]) <= ends([n for _, n in axes])


class NpuScheduling(TritonScheduling):
    """Upstream's scheduling, generating NpuKernels; no foreach kernel, whose programs are every tensor's blocks
    side by side and not a core's work each."""

    kernel_type = NpuKernel
    backend_features = TritonScheduling.backend_features - {BackendFeature.FOREACH}

    def can_fuse(self, node1, node2):
        """Upstream's answer, and no unless one node's merged ranges are axes every other node's ranges take one each:
        those are the kernel's axes, and a node that divides one would address through // and %. The axes of a
        template are its output's, for the loops that follow it."""
        own = [not n.is_template() and not V.graph.invoke_quant_ops.isdisjoint(n.get_operation_names())
               for n in (node1, node2)]
        if own[1] or own[0] and not node2.is_template():
            return False
        nodes = [*node1.get_nodes(), *node2.get_nodes()]
        template = next((i for i, n in enumerate(nodes) if n.is_template()), None)
        if template is not None and mm.reduces_rows(nodes):
            if not self._joins_template(node1, node2) or not mm.holds_rows(nodes):
                return False
        elif not super().can_fuse(node1, node2):
            return False
        if any(memory_space_assignment.copies_to_other_lanes(node) for node in nodes):
            return False
        if not all(type(n) is SchedulerNode for n in nodes):
            return True
        if template is not None:
            render = nodes[template].node
            taken = {x.get_name(): x.get_layout() for x in render.inputs}
            if any(n.node.get_name() in taken and divides_axis(taken[n.node.get_name()], n._body.merge_loops().sizes)
                   for n in nodes[:template]):
                return False
            sizes = [n for n in render.get_layout().size if n != 1]
            return all(one_each((sizes, []), n._body.merge_loops().sizes, 1) for n in nodes[template + 1:]
                       if not n.is_reduction())
        _, (_, reduction_numel) = max(nodes, key=lambda n: int(n.is_reduction())).group
        ranges = [n._body.merge_loops().sizes for n in nodes]
        return any(all(one_each(axes, r, reduction_numel) for r in ranges) for axes in ranges)

    def _joins_template(self, node1, node2):
        """Upstream's can_fuse of two kernels, one a template's that reduces its rows, asked of its template and what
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
        """Whether node2, one reduction, folds each row of the output of the mm template of node1, as the template or
        a loop behind it makes it, or each of the equal parts of a row of the product itself, in a tile of whole rows
        (mm.holds_rows)."""
        nodes = node1.get_nodes()
        template = next((n.node for n in nodes if n.is_template()), None)
        if template is None or not _is_reduction(node2) or mm.reduces_rows(nodes) or not isinstance(
                node2.node.data, ir.Reduction) or node2.node.data.reduction_type not in PLAIN_REDUCTION_TYPES:
            return False
        body, layout = node2._body.merge_loops(), template.get_layout()
        made = {name for n in nodes if not n.is_template() for name in n.get_buffer_names()} | {template.get_name()}
        kept, folded = (math.prod(sizes) for sizes in body.sizes)
        rows = [n for n in layout.size if n != 1]
        if len(rows) < 2 or not all(isinstance(n, (int, sympy.Integer)) for n in (kept, folded, *layout.size)):
            return False
        product = len(template.inputs) == 2 and body.get_all_read_expr(template.get_name())
        whole = folded == layout.size[-1] or (
            product and folded == next_power_of_2(int(folded)) and layout.size[-1] % folded == 0)
        walk = sympy_dot(ir.FlexibleLayout.contiguous_strides([n for sizes in body.sizes for n in sizes]),
                         [v for vs in body.vars for v in vs])
        reads = [index for name in made for index in body.get_all_read_expr(name)]
        if any(_is_reduction(user.node) and user.node is not node2 for name in made if body.get_all_read_expr(name)
               for user in self.scheduler.name_to_buf[name].users):
            return False
        return (whole and kept * folded == math.prod(layout.size) and reads != []
                and all(sympy.expand(index - walk) == 0 for index in reads) and mm.holds_rows([*nodes, node2]))

    def can_fuse_horizontal(self, node1, node2):
        """can_fuse, and no when either gathers or scatters: as in XLA, whose sibling fusion takes neither."""
        if any(_gathers_or_scatters(n) for n in (*node1.get_nodes(), *node2.get_nodes())):
            return False
        return self.can_fuse(node1, node2)

    def can_fuse_vertical(self, node1, node2):
        """can_fuse, and no when node2 scatters, or reads node1's reduction or its conversion, unless all node2 does
        is convert a reduction: as in XLA, a scatter reads its operands from memory, and a reduction, which its kernel
        writes converted, is fused into no reader."""
        if node1.is_template() and _is_dot_input(node2):
            return False
        if any(isinstance(getattr(n.node, "data", None), ir.Scatter) for n in node2.get_nodes()):
            return False
        ends = {name for n in node1.get_nodes() if _is_reduction(n) or self._converts_reduction(n)
                for name in n.get_buffer_names()}
        if (any(dep.name in ends for dep in node2.unmet_dependencies)
                and not all(self._converts_reduction(n) for n in node2.get_nodes())):
            return False
        if node2.is_template() and all(type(n) is SchedulerNode and not n.is_template()
                                       and memory_space_assignment.transposes(n._body) for n in node1.get_nodes()):
            return False
        return self.can_fuse(node1, node2)

    def get_fusion_pair_priority(self, node1, node2):
        """A matmul or a convolution takes what computes on its result before a kernel without one does."""
        return 0 if node1.is_template() or node2.is_template() else 1

    def _converts_reduction(self, node):
        """Whether node's whole body is one load of a reduction's result, its to_dtype and one store."""
        if type(node) is not SchedulerNode or node.is_template() or node.is_reduction():
            return False
        body = node._body
        loads = body.memory_usage[MemoryUsageType.LOAD]
        if not (len(loads) == 1 and len(body.memory_usage[MemoryUsageType.STORE]) == 1 and len(body.submodules) == 1
                and body.has_op("to_dtype") and body.root_block.contains_only_ops(("load", "to_dtype", "store"))):
            return False
        source = self.scheduler.name_to_buf.get(loads[0].buffer_name)
        return source is not None and _is_reduction(source.defining_op)

    @staticmethod
    def is_own_buffer(made, broadcast):
        """Whether `made`, no buffer yet, is one where it is read again. Through a broadcast: whatever is computed, as
        XLA fuses no operand of a broadcast, but one element, which a kernel computes once either way. By several
        readers: what XLA's IsExpensive names; the rest is computed in each."""
        if not isinstance(made, ir.Pointwise) or all(n == 1 for n in made.get_size()):
            return False
        used = made.inner_fn_opcount().used_ops
        return not FREE_OPS.issuperset(used) if broadcast else not EXPENSIVE_OPS.isdisjoint(used)

    def _codegen_single_template(self, kernel, render, *args, **kwargs):
        """Upstream's, at a tile that fits what is fused, and the kernel's triton_meta preset so PTB's options join it
        when its decorator renders."""
        render = mm.fit(kernel, render, V.graph.scheduler.current_node)
        kernel.triton_meta = TemplateMeta(kernel)
        return super()._codegen_single_template(kernel, render, *args, **kwargs)

    def create_kernel_choices(self, kernel_features, kernel_args, kernel_kwargs):
        """One kernel, planned here as a fixed config: its pointwise axes split over the cores, a block per axis within
        the scratchpad its buffers share (a reduction persistent when its axes fit whole), or XLA's window
        (reduction_window) where it ends in a reduce. The buffers the compiler adds are not counted, so it holds itself
        at smaller blocks too (`smaller`), which FirstFit builds when it does not fit."""
        if any(node.is_split_scan() for node in kernel_features.scheduler_nodes()):
            return super().create_kernel_choices(kernel_features, kernel_args, kernel_kwargs)
        lengths = {p: max(int(n), 1) if isinstance(n, (int, sympy.Integer)) else n
                   for p, n in kernel_args[0].items()
                   if kernel_features.is_reduction() or not prefix_is_reduction(p)}
        cores = DeviceProperties.create(V.graph.get_current_device_or_throw()).multi_processor_count
        npu_split = split({p: n for p, n in lengths.items() if not prefix_is_reduction(p)}, cores)
        machine = config.CONFIG_MACHINE
        held = sum(V.graph.get_dtype(name).itemsize for name in kernel_features.buf_accesses())
        self.kernel_type.apply_feature_required_overrides(kernel_features, kernel_kwargs)
        kernels = []
        pieces = {p: npu_split[p][1] if p in npu_split else n for p, n in lengths.items()}
        minor = minor_axis(kernel_features.reduction_nodes(), lengths, machine.vector_lanes)
        lane = max(machine.spad_budget // held, 1)
        walked = walked_axes(kernel_features.scheduler_nodes(), kernel_features.buf_accesses(), lengths)
        lane_axis = minor or next((p for p, n in pieces.items() if n != 1), None)
        plans = [plan for plan in block_plans(pieces, machine.spad_budget, machine.vector_lanes, minor)
                 if lane_bytes(walked, plan, lane_axis, machine.vector_lanes) <= machine.spad_budget]
        window = reduction_window.blocks(kernel_features, pieces) if kernel_features.is_reduction() else None
        if window:
            plans = [window] + [p for p in plans if p != window]
        by_axis = (block_plans(pieces, lane, machine.vector_lanes, p) for p, n in pieces.items()
                   if isinstance(n, int) and n >= machine.vector_lanes and not prefix_is_reduction(p))
        plans = next((taken for some in (plans, whole_plans(pieces, lane, machine.vector_lanes), *by_axis) if (
            taken := [p for p in some if memory_space_assignment.loops_over_lanes(
                V.graph.scheduler.current_node, p, pieces, machine.vector_lanes)])), plans[:1])
        for block in plans:
            kwargs = {**kernel_kwargs, "npu_split": npu_split}
            if kernel_features.is_reduction():
                persistent = kwargs.setdefault("override_persistent_reduction", all(
                    isinstance(n, int) and block[p] >= n for p, n in lengths.items() if prefix_is_reduction(p)))
                if persistent:
                    block = {p: b for p, b in block.items() if not prefix_is_reduction(p)}
            kwargs["fixed_config"] = FixedTritonConfig({f"{p.upper()}BLOCK": b for p, b in block.items()})
            kernels += super().create_kernel_choices(kernel_features, kernel_args, kwargs)
        kernels[0].smaller = kernels[1:]
        return kernels[:1]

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


def _is_reduction(node):
    """Whether `node` is one generated reduction."""
    return type(node) is SchedulerNode and not node.is_template() and node.is_reduction()


def _is_dot_input(node):
    """Whether all `node` does is compute what one matmul, and nothing else, reads."""
    if type(node) is not SchedulerNode or node.is_template() or node.is_reduction():
        return False
    users = [user.node for out in node.get_outputs() for user in out.users]
    return (len(users) == 1 and hasattr(users[0], "is_template") and users[0].is_template()
            and node.get_name() in users[0].get_template_node_or_throw().get_allowed_prologue_inps())


def _follows_template(made):
    """Whether the Pointwise `made` computes on the whole result of a matmul or a convolution."""
    hint = lambda sizes: math.prod(int(V.graph.sizevars.optimization_hint(n)) for n in sizes)
    made_by = (V.graph.name_to_buffer.get(dep.name) for dep in made.get_reads())
    return any(isinstance(x, ir.TemplateBuffer) and hint(x.get_size()) == hint(made.get_size()) for x in made_by)


def _launch(kernel):
    """What a call of `kernel` takes and leaves to the graph."""
    _, call_args, _, arg_types = kernel.args.python_argdefs()
    return (call_args, arg_types, kernel.args.workspace_args, kernel.removed_buffers, kernel.inplaced_to_remove,
            kernel.inplace_update_buffers)


def _install_own_buffers():
    """Settle what is a buffer where Inductor does, at lowering (what it leaves inlined is no node can_fuse could
    refuse)."""
    from torch._inductor.lowering import lowerings, user_lowerings

    convert = torch.ops.prims.convert_element_type.default
    if convert in user_lowerings:
        return
    upstream = ir.StorageBox.should_realize_on_reuse

    def should_realize_on_reuse(self, users, *, graph_reuse=True):
        """is_own_buffer on npu, or upstream's answer, but for what matmuls alone read, which each computes
        (_install_prologues, or a graph of its own); graph_reuse is False where expand asks."""
        own = users > 1 and ir.get_device_type(self) == "npu" and (
            NpuScheduling.is_own_buffer(self.data, broadcast=not graph_reuse)
            or V.current_node.graph is V.graph.module.graph
            and NpuScheduling.is_own_buffer(self.data, broadcast=True) and _follows_template(self.data))
        if own or not (graph_reuse and ir.get_device_type(self) == "npu" and isinstance(self.data, ir.Pointwise)):
            return own or upstream(self, users, graph_reuse=graph_reuse)
        return not _readers(V.current_node) <= MATMULS and upstream(self, users)

    def convert_reduction(x, dtype):
        """Upstream's lowering, realized, for a reduction's result in a narrower dtype; else None, upstream's."""
        made = x.data.data if isinstance(x, ir.TensorBox) and isinstance(x.data, ir.StorageBox) else None
        if not (isinstance(made, ir.ComputedBuffer) and isinstance(made.data, ir.Reduction)
                and ir.get_device_type(x) == "npu" and dtype.itemsize < x.get_dtype().itemsize):
            return None
        out = lowerings[convert](x, dtype)
        out.realize()
        return out

    ir.StorageBox.should_realize_on_reuse = should_realize_on_reuse
    user_lowerings[convert] = convert_reduction


def _put_in_rows(put, copied, x, indices, values, accumulate=False):
    """The index_put `put` into `x`, or a copy of it, that no buffer holds, made in one with the indexed dimensions
    outermost, as XLA lays a scatter's result; what reads it sees x's order. None where they are, or x has a buffer."""
    from torch._inductor.lowering import clone, permute

    sizes, at = x.get_size(), [d for d, index in enumerate(indices) if index is not None]
    rest = [d for d in range(len(sizes)) if d not in at]
    if isinstance(x.data, ir.BaseView) or ir.IRNode.is_realized_node(x.data.data) or all(
            sizes[d] == 1 for d in rest if d < at[-1]) or any(
            indices[d].get_dtype() in (torch.bool, torch.uint8) for d in at):
        return None
    x, order = clone(x) if copied else x, at + rest
    rows = clone(permute(x, order))
    rows.realize()
    rows.data.freeze_layout()
    seen = permute(rows, [order.index(d) for d in range(len(sizes))])
    put(seen, indices, values, accumulate)
    x.data.data = clone(seen).data.data
    return x


def _install_data_movement():
    """Make a buffer of each computed operand of a slice, a concatenation, a pad, an index or an index_put: XLA fuses
    no computation into one of them. A slice is computed too where it is joined or padded."""
    from torch._inductor import inductor_prims
    from torch._inductor.lowering import _unsafe_index_put_, index_put_, lowerings, user_lowerings
    from torch.utils._pytree import tree_leaves, tree_map

    def realize_operands(*args, **kwargs):
        """None, for upstream's lowering, with the computed operands realized."""
        for x in tree_leaves((args, kwargs)):
            if not isinstance(x, ir.TensorBox) or ir.get_device_type(x) != "npu":
                continue
            made = x.data.unwrap_view() if isinstance(x.data, ir.BaseView) else x.data
            if NpuScheduling.is_own_buffer(made.data if isinstance(made, ir.StorageBox) else made, broadcast=True):
                x.realize()

    def in_rows(put, copied, x, *args, **kwargs):
        """_put_in_rows of `x`, or of a copy of it, with its operands realized."""
        realize_operands(x, *args, **kwargs)
        return _put_in_rows(put, copied, x, *args, **kwargs) if ir.get_device_type(x) == "npu" else None

    def order_operands(*args, **kwargs):
        """realize_operands, and the layout of each computed operand fixed."""
        realize_operands(*args, **kwargs)
        for x in tree_leaves((args, kwargs)):
            if isinstance(x, ir.TensorBox) and ir.get_device_type(x) == "npu":
                made = x.data.unwrap_view() if isinstance(x.data, ir.BaseView) else x.data
                if isinstance(made, ir.StorageBox) and isinstance(made.data, ir.ComputedBuffer):
                    made.data.freeze_layout()

    def copy_part(x):
        """A buffer of the elements of `x` where it is a view of a part of one on npu, else `x`."""
        if not isinstance(x, ir.TensorBox) or ir.get_device_type(x) != "npu" or not isinstance(x.data, ir.BaseView):
            return x
        whole = x.data.unwrap_view()
        if not V.graph.sizevars.statically_known_true(sympy.Lt(x.get_numel(), whole.get_numel())):
            return x
        copy = lowerings[torch.ops.aten.clone.default](x)
        copy.realize()
        return copy

    def join(op):
        def lower(*args, **kwargs):
            """Upstream's lowering of `op`, on buffers alone."""
            args, kwargs = tree_map(copy_part, (args, kwargs), is_leaf=lambda x: isinstance(x, ir.IRNode))
            order_operands(*args, **kwargs)
            return lowerings[op](*args, **kwargs)
        return lower

    for op in INDEXING_OPS:
        user_lowerings[op] = realize_operands
    for op in SLICING_OPS:
        user_lowerings[op] = order_operands
    for op in JOINING_OPS:
        user_lowerings[op] = join(op)
    aten = torch.ops.aten
    for op, put, copied in (
            (aten.index_put.default, index_put_, True), (aten.index_put_.default, index_put_, False),
            (aten._unsafe_index_put.default, _unsafe_index_put_, True),
            (inductor_prims._unsafe_index_put_, _unsafe_index_put_, False)):
        user_lowerings[op] = functools.partial(in_rows, put, copied)


def _install_concatenations():
    """Make a buffer of each operand a concatenation would compute, once for every element of the result, as XLA fuses
    none into one; one Pointwise of a concatenation that only matmuls read, which is fused into the matmul's input,
    its operands that turn their buffer's axes copied first; and a buffer of a stack along the last dimension."""
    from torch._inductor.lowering import clone, pointwise_cat, user_lowerings

    def cat(inputs, dim=0):
        """The Pointwise, or else the lowering _install_data_movement gives a concatenation."""
        if ir.get_device_type(inputs[0]) != "npu":
            return join(inputs, dim)
        for x in inputs:
            made = x.data.unwrap_view() if isinstance(x.data, ir.BaseView) else x.data
            made = made.data if isinstance(made, ir.StorageBox) else made
            if NpuScheduling.is_own_buffer(made, broadcast=True):
                x.realize()
        alike = len({(x.get_dtype(), len(x.get_size())) for x in inputs}) == 1 and len(inputs[0].get_size()) > 1
        last = len(inputs[0].get_size()) - 1
        if alike and dim % (last + 1) == last and all(x.get_size()[last] == 1 for x in inputs):
            stacked = pointwise_cat(inputs, last)
            stacked.realize()
            return stacked
        if not alike or not _readers(V.current_node) <= MATMULS:
            return join(inputs, dim)
        inputs = [_copied(x) if _is_transposed(x.data) else x for x in inputs]
        return pointwise_cat(inputs, dim % len(inputs[0].get_size()))

    def _copied(x):
        """`x` in a buffer of its own axis order."""
        copy = clone(x)
        copy.realize()
        return copy

    join, user_lowerings[torch.ops.aten.cat.default] = user_lowerings[torch.ops.aten.cat.default], cat


def _is_transposed(x):
    """Whether the views `x` is made of read a buffer's axes in another order than the buffer has them."""
    while isinstance(x, ir.BaseView):
        if isinstance(x, ir.PermuteView):
            return True
        if isinstance(x, ir.ReinterpretView):
            strides = [s for n, s in zip(x.layout.size, x.layout.stride) if n != 1]
            if any(a < b for a, b in zip(strides, strides[1:])):
                return True
        x = x.data
    return False


def _install_prologues():
    """Compute what a matmul reads inside it, as XLA fuses a dot's operands: Inductor would keep out what reads more
    bytes than it makes or a GPU would compute in fp32. One that several read has a copy in each
    (compute_dot_operands)."""
    upstream, fusable = BaseSchedulerNode.can_codegen_in_low_precision, Scheduler.check_prologue_fusion_heuristics_fusable

    def check_prologue_fusion_heuristics_fusable(self, prologue_node, template_node, why):
        """Yes on npu, else upstream's answer."""
        return template_node.get_device().type == "npu" or fusable(self, prologue_node, template_node, why)

    def can_codegen_in_low_precision(self):
        """Yes for such nodes on npu, else upstream's answer."""
        return all(type(n) is SchedulerNode and not n.is_template() and n.get_device().type == "npu"
                   and MOVES.issuperset(n._body.op_counts) for n in self.get_nodes()) or upstream(self)

    BaseSchedulerNode.can_codegen_in_low_precision = can_codegen_in_low_precision
    Scheduler.check_prologue_fusion_heuristics_fusable = check_prologue_fusion_heuristics_fusable


def _readers(node):
    """The targets of what reads graph node `node`, through reshapes."""
    return {t for user in node.users for t in (_readers(user) if user.target in RESHAPES else (user.target,))}


def _install_loops():
    """Keep the loops over a buffer's lanes (memory_space_assignment.lane_loops) apart where Inductor merges a
    node's."""
    upstream = LoopBody.merge_loops

    def merge_loops(self):
        """Upstream's on npu, with an index of each such loop alone among the body's, which no merged loop gives."""
        stored = self.memory_usage[MemoryUsageType.STORE] or self.memory_usage[MemoryUsageType.LOAD]
        if not stored or V.graph.get_buffer(stored[0].buffer_name).get_device().type != "npu":
            return upstream(self)
        exprs = self.indexing_exprs
        apart = {f"lane_loop{k}": v for k, v in enumerate(memory_space_assignment.lane_loops(self))}
        self.indexing_exprs = {**exprs, **apart}
        try:
            merged = upstream(self)
        finally:
            self.indexing_exprs = exprs
        for name in apart:
            merged.indexing_exprs.pop(name, None)
        return merged

    LoopBody.merge_loops = merge_loops


def _install_views():
    """Lower a view of a view as one of what the first views, whose index Inductor would compute through both; and
    write a loop's buffer again in the shape a view reads it in, where a slot of that shape has another dimension over
    the lanes, as XLA copies it (a matmul's or a convolution's buffer is laid out as it is read)."""
    from torch._inductor.lowering import clone, lowerings, user_lowerings

    def lowering(op):
        def view(x, sizes):
            """The view or its copy; None, for upstream's, where it is neither."""
            if ir.get_device_type(x) != "npu":
                return None
            made = x.data if isinstance(x, ir.TensorBox) else x
            out = ir.TensorBox(ir.View.create(made.data, sizes)) if type(made) is ir.View else None
            read = out or lowerings[op](x, sizes)
            if not _moves_lanes(x, read):
                return out
            copy = clone(read)
            copy.realize()
            return copy
        return view

    for op in RESHAPES:
        user_lowerings[op] = lowering(op)


def _moves_lanes(x, view):
    """Whether `x` is a loop's buffer and a slot of the shape of `view`, its reshape, has another dimension over the
    lanes."""
    made = x.data.unwrap_view() if isinstance(x.data, ir.BaseView) else x.data
    made = made.data if isinstance(made, ir.StorageBox) else made
    if type(made) is not ir.ComputedBuffer:
        return False
    shapes = made.get_size(), view.get_size()
    return all(isinstance(n, (int, sympy.Integer)) for shape in shapes for n in shape) and len(
        {memory_space_assignment.lane_dimension([int(n) for n in shape]) for shape in shapes}) > 1


def _install_order():
    """Order an npu graph's kernels as the v6e's are: by the one of two of XLA's HloMemoryScheduler's orders with the
    lower peak, the post order or the depth-first one, the first in a tie; no layer measured was in its third, the
    greedy one."""
    from torch._inductor import memory

    upstream = memory.reorder_for_peak_memory

    def reorder(nodes, name_to_buf, name_to_fused_node, graph_inputs, graph_outputs):
        """Upstream's order where no node is on npu, else XLA's; what a kernel alone reads of its own takes no
        memory."""
        if not any(node.get_device() is not None and node.get_device().type == "npu" for node in nodes):
            return upstream(nodes, name_to_buf, name_to_fused_node, graph_inputs, graph_outputs)
        _, inputs = memory.prepare_planning_info(nodes, name_to_buf, name_to_fused_node, graph_inputs, graph_outputs)
        for node in nodes:
            for buf in node.get_outputs():
                if buf.get_name() not in graph_outputs and buf.users and all(
                        name_to_fused_node.get(user.get_name()) is node for user in buf.users):
                    buf.mpi_buffer.size_alloc = buf.mpi_buffer.size_free = 0
            node.mpi_node.size = sum(buf.mpi_buffer.size_alloc for buf in node.get_outputs())
        return min(_depth_first_orders(nodes, graph_outputs), key=lambda order: memory.estimate_peak_memory(order, inputs, graph_outputs)[0])

    memory.reorder_for_peak_memory = reorder


def _depth_first_orders(nodes, outputs):
    """XLA's post order and DFS of the kernels `nodes`, both from the graph's `outputs` down, each kernel after its
    operands: as the kernel reads them, or those with the most other users above them first, then the most bytes. What
    reads nothing, the room a kernel is given for its result, comes last."""
    made = {name: node for node in nodes for name in node.get_buffer_names()}
    before = {node: list(node.mpi_node.pred_nodes) for node in nodes}
    operands = {node: list(dict.fromkeys(p for p in [made.get(name) for name in _reads(node)] + before[node]
                                         if p in before[node])) for node in nodes}
    users = collections.Counter(p for ps in operands.values() for p in ps)
    extra, held, seen = {}, {}, 0
    for node in nodes:
        size = sum(int(V.graph.sizevars.optimization_hint(V.graph.get_numel(name))) * V.graph.get_dtype(name).itemsize
                   for name in node.get_buffer_names())
        seen += size
        extra[node] = min(max(users[node] - 1, 0) + sum(extra[p] for p in operands[node]), len(nodes))
        held[node] = min(size + sum(held[p] for p in operands[node]), seen)
    roots = list(dict.fromkeys(made[name] for name in outputs if name in made))

    def order(key):
        done, out = set(), []
        todo = [(node, False) for node in reversed(sorted(roots, key=key) + nodes)]
        while todo:
            node, ready = todo.pop()
            if ready:
                out.append(node)
            elif node not in done:
                done.add(node)
                todo.append((node, True))
                todo += [(p, False) for p in reversed(sorted(operands[node], key=key)) if p not in done]
        return out

    is_room = {node: not _reads(node) for node in nodes}
    return order(is_room.get), order(lambda node: (is_room[node], -extra[node], -held[node]))


def _reads(node):
    """The buffers `node` reads, in the order its nodes do: a template's or extern call's inputs, a loop's loads."""
    out = []
    for sub in node.get_nodes():
        body = getattr(sub, "_body", None)
        if isinstance(body, LoopBody):
            out += [entry.buffer_name for entry in body.memory_usage[MemoryUsageType.LOAD]]
        else:
            out += [x.get_name() for x in getattr(sub.node, "inputs", ()) if hasattr(x, "get_name")]
    return [V.graph.scheduler.mutation_real_name.get(name, name) for name in out]


def install():
    """Register npu with Inductor: NpuScheduling and NpuWrapperCodegen, no-op device overrides, the post-grad
    passes for npu graphs; and, process-wide, keep every axis of a kernel its own (up to three pointwise), a reduction
    one kernel (upstream splits one of few outputs for a GPU's parallelism), and round a cast of an intermediate."""
    from pytorchsim.frontend.postgrad import PASSES

    register_backend_for_device("npu", NpuScheduling, NpuWrapperCodegen, device_custom_pass=PASSES)
    register_device_op_overrides("npu", NoOpDeviceOpOverrides())
    _install_own_buffers()
    _install_data_movement()
    _install_concatenations()
    _install_prologues()
    _install_views()
    _install_order()
    _install_loops()
    inductor_config.triton.prefer_nd_tiling = True
    inductor_config.triton.max_tiles = 3
    inductor_config.triton.tile_reductions = True
    inductor_config.split_reductions = False
    inductor_config.emulate_precision_casts = True
