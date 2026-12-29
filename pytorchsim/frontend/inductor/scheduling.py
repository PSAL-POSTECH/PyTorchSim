"""npu's Inductor backend: NpuScheduling, upstream's Triton scheduling with each kernel planned at codegen (the
pointwise axes split over the machine's cores, one block per axis within the scratchpad) and no fusion of nodes
whose axes do not nest; NpuWrapperCodegen, no-op device overrides, the post-grad passes as custom pass."""

import math

import sympy
from torch._inductor import config as inductor_config
from torch._inductor.codegen.common import (
    BackendFeature,
    NoOpDeviceOpOverrides,
    register_backend_for_device,
    register_device_op_overrides,
)
from torch._inductor.codegen.simd import CantSplit, SIMDKernel
from torch._inductor.codegen.triton import FixedTritonConfig, TritonScheduling
from torch._inductor.runtime.hints import TRITON_MAX_TENSOR_NUMEL, DeviceProperties
from torch._inductor.runtime.runtime_utils import ceildiv, last_power_of_2, next_power_of_2
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import prefix_is_reduction
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.inductor import graph_memory
from pytorchsim.frontend.inductor.backend_options import TemplateMeta
from pytorchsim.frontend.inductor.kernel import NpuKernel
from pytorchsim.frontend.inductor.wrapper import NpuWrapperCodegen

logger = config.setup_logger()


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


def block_plans(lengths, lane, lanes):
    """`blocks` of a lane of `lane` elements, then of half as many, and so on to one: each different plan once."""
    plans = []
    while lane >= 1:
        plan = blocks(lengths, lane, lanes)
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

    can_fuse_vertical = can_fuse
    can_fuse_horizontal = can_fuse

    def _codegen_single_template(self, kernel, *args, **kwargs):
        """Upstream's, the kernel's triton_meta preset so PTB's options join it when its decorator renders."""
        kernel.triton_meta = TemplateMeta(kernel)
        return super()._codegen_single_template(kernel, *args, **kwargs)

    def create_kernel_choices(self, kernel_features, kernel_args, kernel_kwargs):
        """One kernel, planned here: the split of its pointwise axes over the cores, a block per axis within the
        scratchpad the kernel's buffers share (a reduction persistent when its axes fit whole), as a fixed config. The
        buffers the compiler adds are not counted, so the kernel holds the same one at smaller blocks (`smaller`),
        which FirstFit builds when it does not fit."""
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
        plans = block_plans(pieces, max(machine.spad_budget // held, 1), machine.vector_lanes)
        for block in graph_memory.over_lanes(plans, pieces, machine.vector_lanes):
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
        in_place = inductor_config.inplace_buffers and graph_memory.in_one_memory()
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


def _launch(kernel):
    """What a call of `kernel` takes and leaves to the graph."""
    _, call_args, _, arg_types = kernel.args.python_argdefs()
    return (call_args, arg_types, kernel.args.workspace_args, kernel.removed_buffers, kernel.inplaced_to_remove,
            kernel.inplace_update_buffers)


def install():
    """Register npu with Inductor: NpuScheduling and NpuWrapperCodegen, no-op device overrides, the post-grad
    passes for npu graphs; and, process-wide, keep every axis of a kernel its own (up to three pointwise) and a
    reduction one kernel: upstream splits one of few outputs for a GPU's parallelism."""
    from pytorchsim.frontend.postgrad import PASSES

    register_backend_for_device("npu", NpuScheduling, NpuWrapperCodegen, device_custom_pass=PASSES)
    register_device_op_overrides("npu", NoOpDeviceOpOverrides())
    inductor_config.triton.prefer_nd_tiling = True
    inductor_config.triton.max_tiles = 3
    inductor_config.triton.tile_reductions = True
    inductor_config.split_reductions = False
