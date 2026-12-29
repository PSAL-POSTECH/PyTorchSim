"""Where a graph's buffers live between its kernels (XLA's memory space assignment, the scratchpad as alternate
memory): a buffer one kernel writes and later ones read is in the scratchpad for every kernel that touches it while the
lane bytes held at every kernel of its interval fit the compiler's resident budget, else in DRAM for all of them. A
kernel states each of its tensors' memory in the spec."""

import math
import weakref
from typing import NamedTuple

import sympy
from torch._inductor.virtualized import V

from pytorchsim import config

logger = config.setup_logger()

DRAM, SCRATCHPAD = "dram", "scratchpad"

_PLANS = weakref.WeakKeyDictionary()


class Kernel(NamedTuple):
    """A kernel of the schedule: the buffers it writes and reads, and those of them it takes in DRAM alone."""
    name: str
    writes: tuple
    reads: tuple
    dram: frozenset = frozenset()


class Plan(NamedTuple):
    """`held` per kernel index, the buffers it has in the scratchpad; `intervals` {buffer: (first, last kernel index)}
    of each such buffer; `index` {kernel name: its index}; `kernels`, the schedule."""
    held: dict
    intervals: dict
    index: dict
    kernels: list


def assign(kernels, lane_bytes, capacity, dram=()):
    """The Plan of `kernels` in schedule order, given `lane_bytes` {buffer: a lane's bytes of its slot} and a lane's
    `capacity`; the buffers `dram`, the graph's inputs and outputs, stay there. Candidates go by saved DMAs over
    interval length; one that does not fit from its first kernel to its last is in DRAM throughout."""
    touched = {}
    for j, k in enumerate(kernels):
        for b in {*k.writes, *k.reads}:
            touched.setdefault(b, []).append(j)
    candidates = []
    for buffer, at in touched.items():
        first = kernels[at[0]]
        if (buffer not in lane_bytes or buffer in dram or len(at) == 1 or buffer in first.reads
                or any(buffer in kernels[j].dram for j in at)):
            continue
        candidates.append((-len(at) / (at[-1] - at[0] + 1), at[0], buffer))
    live = [0] * len(kernels)
    held, intervals = {}, {}
    for _, _, buffer in sorted(candidates):
        at, size = touched[buffer], lane_bytes[buffer]
        span = range(at[0], at[-1] + 1)
        if any(live[j] + size > capacity for j in span):
            continue
        intervals[buffer] = (at[0], at[-1])
        for j in span:
            live[j] += size
        for j in at:
            held.setdefault(j, set()).add(buffer)
    return Plan(held, intervals, {k.name: j for j, k in enumerate(kernels)}, kernels)


def memories(args):
    """The memory of each of `args` ([(the buffers it is, role)] in spec order) for the kernel being generated; DRAM
    before the scheduler generates a node (a choice benchmarked while lowering)."""
    plan, j = _current()
    if j is None:
        return [DRAM] * len(args)
    real, held = V.graph.scheduler.mutation_real_name, plan.held.get(j, set())
    return [SCRATCHPAD if {real.get(b, b) for b in buffers} <= held else DRAM for buffers, _ in args]


def in_one_memory():
    """Whether the kernel being generated has every tensor it reads or writes in one memory."""
    plan, j = _current()
    if j is None:
        return True
    held = plan.held.get(j, set())
    return not held or {*plan.kernels[j].reads, *plan.kernels[j].writes} <= held


def _current():
    """(the graph's Plan, the index in it of the kernel being generated); None for the index when there is none."""
    scheduler = V.graph.scheduler
    node = getattr(scheduler, "current_node", None)
    if node is None:
        return None, None
    if scheduler not in _PLANS:
        _PLANS[scheduler] = _plan(scheduler.nodes)
    plan = _PLANS[scheduler]
    return plan, plan.index.get(node.get_name())


def _plan(nodes):
    """The Plan of the scheduler's final `nodes` (fused and reordered), each assignment logged."""
    from torch._inductor.scheduler import NopKernelSchedulerNode

    from pytorchsim.backend import compiler_bridge

    scratchpad, target = compiler_bridge.compiler_contract("scratchpad"), compiler_bridge.target()
    hint, real = V.graph.sizevars.optimization_hint, V.graph.scheduler.mutation_real_name
    kernels, sizes = [], {}
    for node in nodes:
        if isinstance(node, NopKernelSchedulerNode):
            continue
        writes, reads = (tuple(dict.fromkeys(real.get(d.name, d.name) for d in deps))
                         for deps in (node.read_writes.writes, node.read_writes.reads))
        dram = frozenset(_takes_in_dram(node, {*writes, *reads}))
        kernels.append(Kernel(node.get_name(), writes, reads, dram))
        for name in set(writes) - dram:
            layout = V.graph.get_buffer(name).get_layout()
            sizes[name] = scratchpad.argument_lane_bytes(
                target, *([int(hint(n)) for n in ns] for ns in (layout.size, layout.stride)), layout.dtype.itemsize)
    ends = {real.get(name, name) for name in (*V.graph.get_output_names(), *V.graph.graph_inputs)}
    plan = assign(kernels, sizes, scratchpad.resident_budget(target), ends)
    for buffer, (first, last) in sorted(plan.intervals.items(), key=lambda kv: kv[1]):
        logger.info("[graph_memory] %s in the scratchpad over kernels %d..%d (%s..%s)", buffer, first, last,
                    kernels[first].name, kernels[last].name)
    return plan


def slot_layout(name):
    """The compiler's ScratchpadLayout of buffer `name`; None for one it lays out in no way, a tensor that is not
    dense."""
    from pytorchsim.backend import compiler_bridge

    layout, hint = V.graph.get_buffer(name).get_layout(), V.graph.sizevars.optimization_hint
    try:
        return compiler_bridge.compiler_contract("scratchpad").scratchpad_layout(
            [int(hint(n)) for n in layout.size], [int(hint(st)) for st in layout.stride],
            compiler_bridge.target().vector_lanes)
    except ValueError:
        return None


def is_view(axes, offset, at):
    """Whether a kernel that walks `axes` [(size, elements a step)] of a tensor from element `offset` sees its slot,
    laid out as `at`, as it is: the last dimension walked from lane 0, one element a lane, by axes that step powers of
    two or whole lane rounds, and past its end only where it is a power of two long."""
    # With a partial last round a multi-row slot restarts at lane zero on each row. PTB cannot
    # prove lane alignment for a column loop or address a full block padded past the row.
    if at.rows > 1 and at.columns > at.lanes and at.columns % at.lanes:
        return False
    # A group of columns repeated by an inner broadcast becomes a divided index when the axes
    # are merged. Its tile keeps the repeat axis and no longer has unit stride on the lane axis.
    steps = [step for size, step in axes if size != 1]
    if any(1 < step < at.columns and inner == 0 for step, inner in zip(steps, steps[1:])):
        return False
    walked = sorted((step, size) for size, step in axes if size != 1 and step != 0)
    across, reach = [(step, size) for step, size in walked if step % at.columns], 1
    if any(step < 0 or step > at.columns for step, _ in across) or not across and at.columns != 1 or offset < 0:
        return False
    for step, size in across:
        if step != reach or step % at.lanes and step & (step - 1):
            return False
        reach *= size
    past = reach > at.columns
    return offset % at.columns % at.lanes == 0 and not (past and (offset % at.columns or at.columns & (at.columns - 1)))


def _prologue_widths(subs):
    """For each prologue, the length of the contiguous axis the template reads from its result."""
    prologue, template, _ = subs[0].get_prologue_template_epilogue(subs)
    inner = {name: size for name, axes, _ in _walks(template) for size, step in axes if step == 1 and size > 1}
    return {sub: max((inner.get(name, 1) for name in sub.get_buffer_names()), default=1) for sub in prologue}


def _wrapped(template):
    """The inputs of an mm template whose tile may pass the tensor's end, where the template's index wraps to its first
    row again (`% M` of the left one, `% N` of the right): a tile's side is a power of two of at least eight."""
    hint = V.graph.sizevars.optimization_hint
    left, right = (template.node.inputs[k] for k in (0, 1))
    a, b, c = ([int(hint(n)) for n in x.get_layout().size] for x in (left, right, template.node))
    if len(a) not in (2, 3) or len(b) != len(a) or a[-1] != b[-2] or c[-2:] != [a[-2], b[-1]]:
        return set()
    return {x.get_name() for x, n in ((left, a[-2]), (right, b[-1])) if n < 8 or n & (n - 1)}


def _linear_over(axes, width):
    """Whether the inner `width` positions of a prologue walk take one constant step. A template
    flattens them to one index. A change of stride inside it turns the load into a gather."""
    span, next_step = 1, None
    for size, step in reversed(axes):
        if span >= width:
            break
        if size == 1:
            continue
        if next_step is not None and step != next_step:
            return False
        span *= size
        next_step = size * step
    return span % width == 0


def _takes_in_dram(node, names):
    """Those of the buffers `names` that `node` takes in DRAM alone: all, where it is no generated npu kernel, whose
    tiles are not known here, its device has several cores, or it is a convolution's or a pool's template, which masks
    its tiles at an image's borders; a tensor no slot holds (not dense, bool); one it accesses by no view of its slot
    (is_view), or by an index that wraps (_wrapped)."""
    import torch
    from torch._inductor.runtime.hints import DeviceProperties

    device, real = node.get_device(), V.graph.scheduler.mutation_real_name
    if (device is None or device.type != "npu" or node.is_extern()
            or DeviceProperties.create(device).multi_processor_count > 1 or _walks_an_image(node)):
        return set(names)
    out = set()
    for name in names:
        buffer = V.graph.try_get_buffer(name)
        if getattr(buffer, "layout", None) is None or buffer.dtype == torch.bool or slot_layout(name) is None:
            out.add(name)
    subs = node.get_nodes()
    widths = _prologue_widths(subs) if node.is_template() and len(subs) > 1 else {}
    template = next((sub for sub in subs if sub.is_template()), None)
    wrapped = _wrapped(template) if template is not None else set()
    for sub in subs:
        for name, axes, offset in _walks(sub):
            wraps = (name if sub is template else sub.get_name()) in wrapped
            name = real.get(name, name)
            if name in names and name not in out and (
                    wraps or axes is None or not is_view(axes, offset, slot_layout(name))
                    or (sub in widths and not _linear_over(axes, widths[sub]))):
                out.add(name)
    return out


def _walks_an_image(node):
    """Whether `node` holds a template of a tensor with height and width: a convolution's or a pool's."""
    return any(sub.is_template() and len(sub.node.get_layout().size) == 4 for sub in node.get_nodes())


def _walks(node):
    """(buffer, [(size, elements a step)] or None, first element) of each access of one scheduler node: a template's
    inputs and output by their layouts, a loop's by its indices; None for one no such steps say (an index that is no sum
    of the loops' positions, an indirect one but a row chosen once for the whole kernel)."""
    from torch._inductor.loop_body import LoopBody

    hint = V.graph.sizevars.optimization_hint
    if node.is_template():
        for x in (*node.node.inputs, node.node):
            layout = x.get_layout()
            yield (x.get_name(), [(int(hint(n)), int(hint(st))) for n, st in zip(layout.size, layout.stride)],
                   int(hint(layout.offset)))
        return
    body = getattr(node, "_body", None)
    if not isinstance(body, LoopBody):
        yield from ((dep.name, None, 0) for dep in (*node.read_writes.reads, *node.read_writes.writes))
        return
    sizes = {v: int(hint(n)) for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns)}
    for entry in (e for entries in body.memory_usage.values() for e in entries if e.buffer_name is not None):
        yield (entry.buffer_name, *_steps(body, body.indexing_exprs[entry.index_name], sizes, entry.buffer_name))


def _steps(body, index, sizes, name):
    """([(size, elements a step)] of the loops `sizes` {variable: size} that `index` of buffer `name` walks, its first
    element), or (None, 0). A steady indirect index counts as none of it where it steps whole rows of the slot."""
    from torch.utils._sympy.functions import Identity

    index = sympy.expand(sympy.sympify(index).replace(Identity, lambda x: x))
    axes, rest = [], index
    for v, n in sizes.items():
        step = index.coeff(v)
        if not step.is_Integer:
            return None, 0
        axes.append((n, int(step)))
        rest -= step * v
    at = slot_layout(V.graph.scheduler.mutation_real_name.get(name, name))
    for symbol in sorted(rest.free_symbols, key=str):
        step = rest.coeff(symbol)
        if at is None or not step.is_Integer or int(step) % at.columns or not _is_steady(body, symbol, sizes):
            return None, 0
        rest -= step * symbol
    rest = sympy.expand(rest)
    return (axes, int(rest)) if rest.is_Integer else (None, 0)


def _is_steady(body, symbol, sizes):
    """Whether the indirect index `symbol` of a loop body is one value for all its iterations: nothing it is computed
    from is indexed by a loop variable."""
    graph = body.root_block.graph
    made = next((n for n in graph.nodes if n.op == "call_module" and n.target == f"set_{symbol}"), None)
    if made is None:
        return False
    todo, seen = list(made.all_input_nodes), set()
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        if n.op == "call_module" and n.target != "get_index":
            return False
        moving = sizes.keys() | set(body.indirect_vars)
        if n.op == "call_module" and body.indexing_exprs[n.args[0]].free_symbols & moving:
            return False
        todo += n.all_input_nodes
    return True


def over_lanes(plans, lengths, lanes):
    """Those of the block `plans` [{axis: block}] of the kernel axes `lengths` that walk the last dimension of every
    tensor the kernel being generated has in the scratchpad from lane 0 at each step, by whole lane rounds or to its
    end, and not on into the next row, which starts at lane 0 again. When none does, each with its axes along one
    brought to such a block, the others halved, outermost first, to keep its size."""
    steps = _lane_steps(lengths)

    def past(plan, p):
        return any(min(plan[p], lengths[p]) * step > columns for step, columns in steps[p])

    def short(plan, p):
        return any(plan[p] * step % lanes and plan[p] * step < min(lengths[p] * step, columns)
                   for step, columns in steps[p])

    fit = [plan for plan in plans if not any(past(plan, p) or short(plan, p) for p in steps)]
    if fit:
        return fit
    out = []
    for plan in plans:
        size, moved = math.prod(plan.values()), dict(plan)
        for p in steps:
            while past(moved, p) and moved[p] > 1:
                moved[p] //= 2
            while short(moved, p):
                moved[p] *= 2
        for p in moved:
            while p not in steps and moved[p] > 1 and math.prod(moved.values()) > size:
                moved[p] //= 2
        if moved not in out:
            out.append(moved)
    return out


def _lane_steps(lengths):
    """{axis: {(the elements a step of it moves along the last dimension of a tensor the kernel being generated has in
    the scratchpad, that dimension's length)}} of the kernel axes `lengths` that walk one; a node whose loops are not
    those axes, or those a reduction leaves, says none."""
    from torch._inductor.utils import prefix_is_reduction

    plan, j = _current()
    if j is None:
        return {}
    node, held, real = V.graph.scheduler.current_node, plan.held.get(j, set()), V.graph.scheduler.mutation_real_name
    axes, out = [p for p, n in lengths.items() if n != 1], {}
    kept = [p for p in axes if not prefix_is_reduction(p)]
    for sub in node.get_nodes():
        for name, walked, _ in _walks(sub):
            name = real.get(name, name)
            loops = [(n, step) for n, step in walked or () if n != 1]
            over = next((ps for ps in (axes, kept) if [n for n, _ in loops] == [lengths[p] for p in ps]), None)
            if name not in held or over is None:
                continue
            for p, (_, step) in zip(over, loops):
                columns = slot_layout(name).columns
                if step % columns:
                    out.setdefault(p, set()).add((step, columns))
    return out
