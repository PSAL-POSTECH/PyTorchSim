"""npu's Inductor backend: NpuScheduling, upstream's Triton scheduling with each kernel planned at codegen, no fusion
of nodes whose axes do not nest, and a buffer for what XLA fuses into no reader (a reduction, what a broadcast reads);
NpuWrapperCodegen, no-op device overrides, the post-grad passes as custom pass."""

import dataclasses
import math
import weakref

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
from torch._inductor.codegen.triton import FixedTritonConfig, TritonScheduling
from torch._inductor.dependencies import MemoryDep
from torch._inductor.loop_body import LoopBody, MemoryUsageType
from torch._inductor.runtime import hints
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.runtime.runtime_utils import ceildiv, last_power_of_2, next_power_of_2
from torch._inductor.scheduler import Scheduler, SchedulerNode
from torch._inductor.utils import prefix_is_reduction
from torch._inductor.virtualized import V
from triton._utils import TRITON_MAX_TENSOR_NUMEL

from pytorchsim import config
from pytorchsim.frontend.decomposition.softmax import reads_rows, row_loop
from pytorchsim.frontend.inductor import (
    gather_window, halves, kernel_order, long_division, memory_space_assignment, reduction_window)
from pytorchsim.frontend.inductor.backend_options import TemplateMeta
from pytorchsim.frontend.inductor.kernel import NpuKernel
from pytorchsim.frontend.inductor.wrapper import NpuWrapperCodegen

logger = config.setup_logger()

FREE_OPS = frozenset(("load", "constant", "to_dtype", "index_expr"))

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

RESHAPES = (torch.ops.aten.view.default, torch.ops.aten._unsafe_view.default, torch.ops.aten.reshape.default)
TILE_AXES = 4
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
    power of two over each or the largest left, which it loops over; the lane axis over `lanes` with what is left."""
    prefixes = list(lengths)
    at = next((i for i, p in enumerate(prefixes) if lengths[p] != 1), 0)
    out, budget = {}, max(min(lane, TRITON_MAX_TENSOR_NUMEL), 1)
    for prefix in reversed(prefixes[at + 1:]):
        n = lengths[prefix]
        out[prefix] = min(next_power_of_2(n) if isinstance(n, int) else budget, last_power_of_2(budget))
        budget //= out[prefix]
    inner = math.prod(out.values())
    room = max(min(lane // inner * lanes, TRITON_MAX_TENSOR_NUMEL // inner), 1)
    n = lengths[prefixes[at]]
    out[prefixes[at]] = min(next_power_of_2(n) if isinstance(n, int) else room, last_power_of_2(room))
    return {**dict.fromkeys(prefixes[:at], 1), **out}


def minor_axis(nodes, lengths, lanes, slots=()):
    """The axis of `lengths` the lanes take in the reductions `nodes`, as XLA lays a reduce's operand: the one walking
    the dimension over the lanes of the widest read, where that is one of `slots`, else the one the read steps by least
    in memory (row-major, a reduced axis no exception), of at least lanes / 4 elements; or None."""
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
    room = last_power_of_2(max(min(lane * lanes, TRITON_MAX_TENSOR_NUMEL), 1))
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


class NpuScheduling(TritonScheduling):
    """Upstream's scheduling, generating NpuKernels; no foreach kernel, whose programs are every tensor's blocks
    side by side and not a core's work each."""

    kernel_type = NpuKernel
    backend_features = TritonScheduling.backend_features - {BackendFeature.FOREACH}

    def can_fuse(self, node1, node2):
        """Upstream's answer, and no unless one node's merged ranges are axes every other node's ranges take one
        each: those are the kernel's axes, and a node that divides one would address through // and %."""
        if not super().can_fuse(node1, node2):
            return False
        nodes = [*node1.get_nodes(), *node2.get_nodes()]
        if not all(type(n) is SchedulerNode and not n.is_template() for n in nodes):
            return True
        _, (_, reduction_numel) = max(nodes, key=lambda n: int(n.is_reduction())).group
        ranges = [n._body.merge_loops().sizes for n in nodes]
        return any(all(one_each(axes, r, reduction_numel) for r in ranges) for axes in ranges)

    can_fuse_horizontal = can_fuse

    def can_fuse_vertical(self, node1, node2):
        """can_fuse, and no when node2 reads node1's reduction or that reduction's conversion, unless all node2 does is
        convert a reduction: as in XLA, a reduction is fused into no reader and its kernel writes it converted."""
        ends = {name for n in node1.get_nodes() if _is_reduction(n) or self._converts_reduction(n)
                for name in n.get_buffer_names()}
        if (any(dep.name in ends for dep in node2.unmet_dependencies)
                and not all(self._converts_reduction(n) for n in node2.get_nodes())):
            return False
        return self.can_fuse(node1, node2)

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

    def _codegen_single_template(self, kernel, *args, **kwargs):
        """Upstream's, the kernel's triton_meta preset so PTB's options join it when its decorator renders."""
        kernel.triton_meta = TemplateMeta(kernel)
        return super()._codegen_single_template(kernel, *args, **kwargs)

    def create_kernel_choices(self, kernel_features, kernel_args, kernel_kwargs):
        """One kernel, planned here as a fixed config: its pointwise axes split over the cores, and XLA's window
        (reduction_window) over axes it ends in, or a block per axis within the scratchpad its buffers share; also at
        smaller blocks (`smaller`), which FirstFit builds when it does not fit. Persistent if reduced axes fit whole."""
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
                    isinstance(n, int) and block[p] >= n for p, n in lengths.items() if prefix_is_reduction(p)))
                if persistent:
                    block = {p: b for p, b in block.items() if not prefix_is_reduction(p)}
            kwargs["fixed_config"] = FixedTritonConfig({f"{p.upper()}BLOCK": b for p, b in block.items()})
            kernels += super().create_kernel_choices(kernel_features, kernel_args, kwargs)
        kernels[0].smaller = kernels[1:]
        return kernels[:1]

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


def _launch(kernel):
    """What a call of `kernel` takes and leaves to the graph."""
    _, call_args, _, arg_types = kernel.args.python_argdefs()
    return (call_args, arg_types, kernel.args.workspace_args, kernel.removed_buffers, kernel.inplaced_to_remove,
            kernel.inplace_update_buffers)


def _install_own_buffers():
    """Settle what is a buffer where Inductor does, at lowering (what it leaves inlined is no node can_fuse could
    refuse): is_own_buffer in StorageBox's rule for a value read again, which expand and a graph node of several users
    ask, and a reduction's conversion to a narrower dtype, which the reduction's kernel writes."""
    from torch._inductor.lowering import lowerings, user_lowerings

    convert = torch.ops.prims.convert_element_type.default
    if convert in user_lowerings:
        return
    upstream = ir.StorageBox.should_realize_on_reuse

    def should_realize_on_reuse(self, users, *, graph_reuse=True):
        """is_own_buffer on npu, or upstream's answer; graph_reuse is False where expand asks."""
        own = (users > 1 and ir.get_device_type(self) == "npu"
               and NpuScheduling.is_own_buffer(self.data, broadcast=not graph_reuse))
        return own or upstream(self, users, graph_reuse=graph_reuse)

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




def install():
    """Register npu with Inductor: NpuScheduling and NpuWrapperCodegen, no-op device overrides, the post-grad
    passes for npu graphs; and, process-wide, keep every axis of a kernel its own (up to three pointwise), a reduction
    one kernel (upstream splits one of few outputs for a GPU's parallelism), and round a cast of an intermediate."""
    from pytorchsim.frontend.postgrad import PASSES

    register_backend_for_device("npu", NpuScheduling, NpuWrapperCodegen, device_custom_pass=PASSES)
    register_device_op_overrides("npu", NoOpDeviceOpOverrides())
    _install_own_buffers()
    _install_dot_operands()
    _install_loops()
    _install_shared_values()
    _install_halves()
    inductor_config.triton.prefer_nd_tiling = True
    inductor_config.triton.max_tiles = 3
    inductor_config.triton.tile_reductions = True
    inductor_config.split_reductions = False
    inductor_config.emulate_precision_casts = True
