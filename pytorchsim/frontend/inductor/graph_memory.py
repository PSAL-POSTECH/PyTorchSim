"""Where a graph's buffers live between its kernels (XLA's memory space assignment, the scratchpad as alternate
memory): a buffer one kernel writes and a later one reads stays on chip while the lane bytes held at every kernel of
its interval fit the compiler's resident budget. A kernel states its share as the spec's on_chip."""

import weakref
from typing import NamedTuple

from torch._inductor.virtualized import V

from pytorchsim import config

logger = config.setup_logger()

_PLANS = weakref.WeakKeyDictionary()


class Kernel(NamedTuple):
    """A kernel of the schedule: the buffers it writes and reads, and whether it can read and write the scratchpad
    (an npu Triton kernel; an extern call or another device's kernel moves DRAM)."""
    name: str
    writes: tuple
    reads: tuple
    on_chip: bool = True


class Plan(NamedTuple):
    """`owner` {buffer: the kernel index writing it}; `reads` and `writes` per kernel index, the buffers it reads
    from and writes only to the scratchpad; `intervals` {buffer: (first, last kernel index)} of every assignment."""
    owner: dict
    reads: dict
    writes: dict
    intervals: dict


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
        kernels.append(Kernel(node.get_name(), writes, tuple(r.name for r in node.read_writes.reads), npu))
        for name in writes if npu else ():
            layout = getattr(V.graph.try_get_buffer(name), "layout", None)
            if isinstance(layout, ir.Layout):
                span = int(hint(layout.storage_size()))
                sizes[name] = scratchpad.resident_lane_bytes(target, (span,), layout.dtype.itemsize)
    plan = assign(kernels, sizes, scratchpad.resident_budget(target), set(V.graph.get_output_names()))
    for buffer, (first, last) in sorted(plan.intervals.items(), key=lambda kv: kv[1]):
        logger.info("[graph_memory] %s on chip over kernels %d..%d (%s..%s)", buffer, first, last,
                    kernels[first].name, kernels[last].name)
    return plan
