"""npu's Inductor backend: NpuScheduling, upstream's Triton scheduling with each kernel planned at codegen, no fusion
of nodes whose axes do not nest, and a buffer for what XLA fuses into no reader (a reduction, what a broadcast reads);
NpuWrapperCodegen, no-op device overrides, the post-grad passes as custom pass."""

import math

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
from torch._inductor.custom_graph_pass import CustomSchedulerPass, get_hash_for_files
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.runtime.hints import TRITON_MAX_TENSOR_NUMEL, DeviceProperties
from torch._inductor.runtime.runtime_utils import ceildiv, last_power_of_2, next_power_of_2
from torch._inductor.scheduler import (
    FusedSchedulerNode, SchedulerNode, pick_loop_order, refresh_group_node_dependencies)
from torch._inductor.utils import prefix_is_reduction
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.inductor import memory_space_assignment, reduction_window
from pytorchsim.frontend.inductor.backend_options import TemplateMeta
from pytorchsim.frontend.inductor.kernel import NpuKernel
from pytorchsim.frontend.inductor.wrapper import NpuWrapperCodegen

logger = config.setup_logger()

FREE_OPS = frozenset(("load", "constant", "to_dtype", "index_expr"))

EXPENSIVE_OPS = frozenset(("indirect_indexing", "load_seed", "sin", "cos", "tan"))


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


def blocks(lengths, lane, lanes):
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
    room = last_power_of_2(max(min(lane * lanes, TRITON_MAX_TENSOR_NUMEL), 1))
    out = {minor: min(whole, room if prefix_is_reduction(minor) else lanes)}
    budget = max(min(lane * lanes // max(out[minor], lanes), room // out[minor]), 1)
    for prefix in reversed([p for p in lengths if p != minor]):
        out[prefix] = min(next_power_of_2(lengths[prefix]), last_power_of_2(budget))
        budget //= out[prefix]
    out[minor] = min(whole, out[minor] * last_power_of_2(budget))
    return {p: out[p] for p in lengths}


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


def one_each(axes, ranges, reduction_numel):
    """Whether a node's `ranges` take the kernel `axes` one each, so its index needs no division of an axis."""
    groups = [*axes[0], *axes[1]]
    try:
        placed, _ = SIMDKernel._split_iteration_ranges(
            groups, SIMDKernel.prepare_split_iteration_lengths(groups, ranges, reduction_numel))
    except CantSplit:
        return False
    return all(len(p) <= 1 for p in placed)


class LanesFirst(CustomSchedulerPass):
    """Inductor's scheduler nodes once fused: a pointwise npu kernel whose outermost loop, the lanes', is shorter than
    they are has the longest loop its accesses put neither outside nor inside the ones before it moved there."""

    def __call__(self, nodes):
        lanes = config.CONFIG_MACHINE.vector_lanes
        for node in nodes:
            parts = node.get_nodes()
            if node.get_device() is None or node.get_device().type != "npu" or any(
                    type(n) is not SchedulerNode or n.is_template() or n.is_reduction() for n in parts):
                continue
            for part in parts:
                part.merge_loops()
            (sizes, *others), steps = {tuple(n._sizes[0]) for n in parts}, [s for n in parts for s in _steps(n._body)]
            if others or not all(isinstance(n, (int, sympy.Integer)) for n in sizes) or not sizes or sizes[0] >= lanes:
                continue
            free = [k for k, n in enumerate(sizes) if n > sizes[0] and all(_unordered(steps, i, k) for i in range(k))]
            if free:
                first = max(free, key=lambda k: sizes[k])
                for part in parts:
                    part.apply_new_loop_order([first, *(k for k in range(len(sizes)) if k != first)])
            if isinstance(node, FusedSchedulerNode):
                refresh_group_node_dependencies(node)
        return nodes

    def uuid(self):
        """What Inductor adds to the key of a compiled graph it caches: a hash of this file."""
        return get_hash_for_files((__file__,))


def _steps(body):
    """The elements each access of a loop body moves a step of each of its loops."""
    return [V.graph.sizevars.stride_hints(body.indexing_exprs[e.index_name], [*body.iter_vars, *body.reduce_vars])
            for entries in body.memory_usage.values() for e in entries if e.buffer_name is not None]


def _unordered(steps, i, k):
    """Whether accesses that move `steps` leave upstream no reason to put loop `i` outside loop `k` or inside it."""
    return all(pick_loop_order([[s[a], s[b]] for s in steps], (2, 2)) == [1, 0] for a, b in ((i, k), (k, i)))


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
        plans = block_plans(pieces, max(machine.spad_budget // held, 1), machine.vector_lanes, minor)
        window = reduction_window.blocks(kernel_features, pieces) if kernel_features.is_reduction() else None
        if window:
            plans = [window] + [p for p in plans if p != window]
        for block in memory_space_assignment.over_lanes(plans, pieces, machine.vector_lanes):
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


def install():
    """Register npu with Inductor: NpuScheduling, NpuWrapperCodegen, no-op device overrides, npu's post-grad passes and
    LanesFirst; and, process-wide, keep every axis of a kernel its own (up to three pointwise), a reduction one kernel
    (upstream splits one of few outputs for a GPU's parallelism), and round a cast of an intermediate."""
    from pytorchsim.frontend.postgrad import PASSES

    register_backend_for_device("npu", NpuScheduling, NpuWrapperCodegen, device_custom_pass=PASSES)
    register_device_op_overrides("npu", NoOpDeviceOpOverrides())
    _install_own_buffers()
    inductor_config._post_fusion_custom_pass = LanesFirst()
    inductor_config.triton.prefer_nd_tiling = True
    inductor_config.triton.max_tiles = 3
    inductor_config.triton.tile_reductions = True
    inductor_config.split_reductions = False
    inductor_config.emulate_precision_casts = True
