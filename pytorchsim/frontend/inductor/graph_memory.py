"""Where a graph's buffers live between its kernels (XLA's memory space assignment, the scratchpad as alternate
memory): a buffer between kernels stays on chip, and an input is copied there ahead of its reader (copy_ahead), while
the lane bytes held fit the compiler's resident budget. A kernel states its share as the spec's on_chip."""

import weakref
from typing import NamedTuple

from torch._inductor.virtualized import V

from pytorchsim import config

logger = config.setup_logger()

_PLANS = weakref.WeakKeyDictionary()

KERNELS_AHEAD = 2


class Kernel(NamedTuple):
    """A kernel of the schedule: the buffers it writes and reads, and whether it can read and write the scratchpad
    (an npu Triton kernel; an extern call or another device's kernel moves DRAM)."""
    name: str
    writes: tuple
    reads: tuple
    on_chip: bool = True


class Plan(NamedTuple):
    """`owner` {buffer: the kernel index writing it}; `reads` and `writes` per kernel index, the buffers it reads
    from and writes only to the scratchpad; `intervals` {buffer: (first, last kernel index)} of every assignment;
    `copies` {kernel index: the inputs whose copies start with it}."""
    owner: dict
    reads: dict
    writes: dict
    intervals: dict
    copies: dict = {}


def assign(kernels, lane_bytes, capacity, graph_outputs=()):
    """The Plan of `kernels` in schedule order, given `lane_bytes` {buffer: a lane's bytes held whole} and a lane's
    `capacity`. Candidates go by saved DMAs over interval length; a far reader that does not fit reads DRAM, and the
    producer writes DRAM unless every reader reads on chip and the buffer is no graph output."""
    owner = {b: i for i, k in enumerate(kernels) for b in k.writes}
    readers = {}
    for j, k in enumerate(kernels):
        for b in k.reads:
            readers.setdefault(b, []).append(j)
    candidates = []
    for buffer, first in owner.items():
        later = [j for j in readers.get(buffer, ()) if j > first]
        on_chip = [j for j in later if kernels[j].on_chip]
        if buffer not in lane_bytes or not kernels[first].on_chip or first in readers.get(buffer, ()) or not on_chip:
            continue
        saved = len(on_chip) + (len(on_chip) == len(later) and buffer not in graph_outputs)
        candidates.append((-saved / (on_chip[-1] - first + 1), first, buffer, on_chip))
    live = [0] * len(kernels)
    reads, writes, intervals = {}, {}, {}
    for _, first, buffer, on_chip in sorted(candidates):
        size, taken = lane_bytes[buffer], list(on_chip)
        while taken and any(live[j] + size > capacity for j in range(first, taken[-1] + 1)):
            taken.pop()
        if not taken:
            continue
        intervals[buffer] = (first, taken[-1])
        for j in range(first, taken[-1] + 1):
            live[j] += size
        for j in taken:
            reads.setdefault(j, set()).add(buffer)
        if set(readers[buffer]) - {first} <= set(taken) and buffer not in graph_outputs:
            writes.setdefault(first, set()).add(buffer)
    return Plan(owner, reads, writes, intervals)


def copy_inputs(kernels, plan, lane_bytes, capacity, inputs, ahead=KERNELS_AHEAD):
    """`plan` with each of `inputs`, buffers no kernel writes, copied `ahead` kernels before its first reader, as v6e
    XLA starts most of its copies, and held to its last where it fits; the first kernel's have none before them."""
    live = [sum(lane_bytes[b] for b, (first, last) in plan.intervals.items() if first <= j <= last)
            for j in range(len(kernels))]
    readers = {}
    for j, k in enumerate(kernels):
        for b in k.reads:
            if b in inputs and b in lane_bytes and b not in plan.owner:
                readers.setdefault(b, []).append(j)
    reads, copies, intervals = {j: set(b) for j, b in plan.reads.items()}, {}, dict(plan.intervals)
    for buffer, at in readers.items():
        first, last = max(0, at[0] - ahead), at[-1]
        if not at[0] or not all(kernels[j].on_chip for j in at) or \
                any(live[j] + lane_bytes[buffer] > capacity for j in range(first, last + 1)):
            continue
        intervals[buffer] = (first, last)
        copies.setdefault(first, []).append(buffer)
        for j in range(first, last + 1):
            live[j] += lane_bytes[buffer]
        for j in at:
            reads.setdefault(j, set()).add(buffer)
    return plan._replace(reads=reads, intervals=intervals, copies=copies)


def copies_ahead():
    """Whether graphs compiled now copy their inputs ahead: a timed run on a Simulator that runs a kernel beside
    those behind it. With any other an input stated in on_chip would be read for nothing."""
    from pytorchsim.simulator.timing import togsim
    return bool(config.pytorchsim_timing_mode) and togsim.takes("LAUNCH_KERNEL_ASYNC")


def copies_with(node):
    """The inputs whose copies start with the scheduler's `node`, none before the plan of its graph is made."""
    plan = _PLANS.get(V.graph.scheduler)
    if plan is None or not plan.copies:
        return []
    written = [w.name for w in node.read_writes.writes if w.name in plan.owner]
    return plan.copies.get(plan.owner[written[0]], []) if written else []


def on_chip(args):
    """The indices of `args` ([(buffer, role)] in spec order) the kernel keeps in the scratchpad under the plan of
    the graph being generated; none before the scheduler is built (a choice benchmarked while lowering) or for a
    kernel that writes no buffer of the plan."""
    scheduler = V.graph.scheduler
    if scheduler is None:
        return []
    if scheduler not in _PLANS:
        _PLANS[scheduler] = _plan(scheduler.nodes)
    plan = _PLANS[scheduler]
    written = [b for b, role in args if role != "in" and b in plan.owner]
    if not written:
        return []
    j = plan.owner[written[0]]
    return [i for i, (b, role) in enumerate(args)
            if (role != "out" and b in plan.reads.get(j, ())) or (role != "in" and b in plan.writes.get(j, ()))]


def _plan(nodes):
    """The Plan of the scheduler's final `nodes` (fused and reordered), each assignment logged."""
    from torch._inductor import ir
    from torch._inductor.scheduler import NopKernelSchedulerNode

    from pytorchsim.backend import compiler_bridge

    scratchpad, target = compiler_bridge.compiler_contract("scratchpad"), compiler_bridge.target()
    hint = V.graph.sizevars.optimization_hint
    kernels, sizes = [], {}
    for node in nodes:
        if isinstance(node, NopKernelSchedulerNode):
            continue
        device = node.get_device()
        npu = not node.is_extern() and device is not None and device.type == "npu"
        writes = tuple(w.name for w in node.read_writes.writes)
        reads = tuple(r.name for r in node.read_writes.reads)
        kernels.append(Kernel(node.get_name(), writes, reads, npu))
        for name in (*writes, *(r for r in reads if r in V.graph.graph_inputs)) if npu else ():
            layout = getattr(V.graph.try_get_buffer(name), "layout", None)
            if isinstance(layout, ir.Layout):
                span = int(hint(layout.storage_size()))
                sizes[name] = scratchpad.resident_lane_bytes(target, (span,), layout.dtype.itemsize)
    outputs, budget = set(V.graph.get_output_names()), scratchpad.resident_budget(target)
    plan = assign(kernels, sizes, budget, outputs)
    if copies_ahead():
        plan = copy_inputs(kernels, plan, sizes, budget, set(V.graph.graph_inputs) - outputs)
    for buffer, (first, last) in sorted(plan.intervals.items(), key=lambda kv: kv[1]):
        logger.info("[graph_memory] %s on chip over kernels %d..%d (%s..%s)", buffer, first, last,
                    kernels[first].name, kernels[last].name)
    return plan
