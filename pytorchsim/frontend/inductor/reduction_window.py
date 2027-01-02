"""The window a kernel of loops walks its tensors by, as XLA chooses a loop fusion's or a lone operation's on a TPU: the
fewest cycles by EstimateTotalCycles over the dimensions its loops had before Inductor merged them, in chunks of 8 rows
by 128 lanes; and a copy to other lanes' by permutation_util. The constants are tpu-reversing-notes'."""

import collections
import itertools
import math
import operator
from typing import NamedTuple

import sympy
import torch
from torch._inductor.fx_utils import get_fake
from torch._inductor.ir import ModularIndexing
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2
from torch._inductor.utils import prefix_is_reduction
from torch._inductor.virtualized import V
from torch.utils._sympy.functions import FloorDiv
from triton._utils import TRITON_MAX_TENSOR_NUMEL

from pytorchsim import config
from pytorchsim.frontend.decomposition.softmax import reads_rows, row_loop
from pytorchsim.frontend.inductor import long_division, memory_space_assignment

logger = config.setup_logger()

GRANULE_BYTES = 32
CHUNK = 128
CHUNK_BYTES = GRANULE_BYTES * CHUNK
DEFAULT_SCOPED_BYTES = 32 << 20
RESERVED_BYTES = 512 << 10
DRAM_BYTES_PER_SECOND = 1.638e12
DMA_LATENCY_SECONDS = 1200e-9
CLOCK_HZ = 1.75e9
SPAD_BYTES_PER_CYCLE = 2 * 4096
LOOP_CYCLES, PERMUTE_CYCLES, SUMS_LATENCY = 16, 100, 2100
LANE_REDUCE_CYCLES = 2
CHUNKS_IN_FLIGHT, CHUNKS_IN_FLIGHT_MANY, MANY_PARAMETERS = 1024, 128, 13
UPDATE_CHUNKS = 64
MAX_BOUND_CHUNKS, MAX_PERMUTED_CHUNKS = 1024, 768
FAST_REDUCTION_KEPT = 128
WINDOWED_REDUCE_SHARE = 0.75
MOST_POINTWISE_AXES = 4

ALU = {"load": 0, "store": 0, "store_reduction": 0, "get_index": 0, "constant": 0, "to_dtype": 0, "neg": 0, "sqrt": 0,
       "pad": 2, "reduction": 2, "exp": 2, "tanh": 2, "rsqrt": 2, "truediv": 3, "div": 3, "log": 3, "pow": 3,
       "floor": 3, "ceil": 3, "round": 3, "sigmoid": 5, "erf": 21, "cos": 129, "sin": 129}
ADJUSTED = {"reduction", "exp", "tanh", "rsqrt", "log", "pow", "floor", "ceil", "round", "sigmoid"}
MOVE_CYCLES = 2
MOST_INSTRUCTIONS = 1000
DIVISIONS, DIVISION_INSTRUCTIONS = ("floordiv", "truncdiv"), 1721


def units(rank):
    """The elements of a chunk along each dimension of a tensor of `rank`, major to minor."""
    return [1024] if rank == 1 else [1] * (rank - 2) + [8, 128]


def _scoped_bytes():
    """The scratchpad a kernel has for its tiles."""
    return config.CONFIG_MACHINE.spad_scoped * config.CONFIG_MACHINE.vector_lanes or DEFAULT_SCOPED_BYTES


class Read(NamedTuple):
    """How a fusion reads one tensor: elements a 4-byte word holds, chunks in one of the tensor's (tile_rows), whether
    in the scratchpad and of integers; `axes`, the fusion's it walks, major to minor in the tensor; `parts`, {axis: (the
    tensor's length there, the first element read, the elements of the axis before it)} of the axes it holds in part or
    has one element of; `outer`: whether of the fusion's folded axis it takes the outer part alone; `picked`: (elements,
    the one it reads) of the dimension beside the lanes' of which it reads one element, which XLA keeps, of size 1; or
    None."""
    pack: int
    short: int
    on_chip: bool
    integer: bool
    axes: tuple
    parts: dict
    outer: bool = False
    picked: tuple | None = None


class Fusion:
    """sizes, reduced: of each axis, major to minor; reads: Reads; ops: (ALU cost, axes of the broadcast alone feeding
    it, or None); outputs: (elements a word holds, chunks in one, whether in the scratchpad) of each whole one; reduces:
    how many results each has; alone: whether it is one operation that XLA fused with none; long: whether
    it has more instructions than XLA searches a window for, which leaves the least one; fold: (the axis XLA made of two
    by a bitcast, the inner one's length), or None; whole: the axes a row_max is over, which every window holds; staged:
    whether it is XLA's fusion of one copy, of what a loop holds (*_vmem_stage), which reads as a lone copy does."""

    def __init__(self, sizes, reduced, reads, ops, outputs, reduces, alone=False, long=False, fold=None,
                 whole=(), staged=False):
        self.latency, self.bytes_per_cycle = DMA_LATENCY_SECONDS * CLOCK_HZ, DRAM_BYTES_PER_SECOND / CLOCK_HZ
        self.sizes, self.reduced, self.reads, self.ops = sizes, reduced, reads, ops
        self.outputs, self.reduces, self.alone, self.long = outputs, reduces, alone, long
        self.whole, self.row_maximum, self.staged = whole, bool(whole) and bool(reduces), staged
        self.units, self.fold = units(len(sizes)), fold
        self.counts = [ceildiv(n, u) for n, u in zip(sizes, self.units)]
        kept = [n for n, r in zip(sizes, reduced) if not r]
        fast = len(kept) == 1 and kept[0] < FAST_REDUCTION_KEPT
        self.sublane_tiles = len(sizes) >= 2 and reduced[-1] and not reduced[-2] and not fast
        in_dram = not all([*(read.on_chip for read in reads), *(on_chip for *_, on_chip in outputs)])
        copies = alone and bool(reads) and self._kind(reads[0]) == "copy"
        copy = copies and in_dram
        self.most = CHUNKS_IN_FLIGHT_MANY if len(reads) >= MANY_PARAMETERS or alone and not copy else CHUNKS_IN_FLIGHT
        self.windowed = math.prod(kept) * 4 > WINDOWED_REDUCE_SHARE * _scoped_bytes()
        self.permutes = copies and reads[0].axes[-1] != len(sizes) - 1

    def _kind(self, read):
        """How XLA's fusion has `read`: a part of the tensor or padded, repeated along an axis, copied or as it is."""
        if read.parts:
            return "part"
        if read.outer:
            return "broadcast"
        walked = tuple(a for a, n in enumerate(self.sizes) if n != 1)
        axes = tuple(a for a in read.axes if self.sizes[a] != 1)
        if len(axes) < len(walked):
            return "broadcast"
        copies = (self.alone or self.staged) and not self.reduces and read.pack == self.outputs[0][0]
        return "whole" if axes == walked and not copies else "copy"

    def cost(self, window):
        """(estimated cycles, granules of scratchpad at two copies) of `window`, in chunks an axis; where no output is
        as wide as the f32 accumulator, a window of 4-byte elements more holds it. A reduce of several results takes a
        cycle an element it keeps, and a granule there, and one back where it goes on in the next trip; one whose result
        is too large to stay in the scratchpad, a cycle a granule it writes."""
        if self.permutes:
            return self._permuted_cost(window)
        if self.row_maximum:
            return self._row_maximum_cost(window)
        chunks, last = math.prod(window), len(window) - 1
        trips = [ceildiv(c, w) for c, w in zip(self.counts, window)]
        moved = compute = held = 0
        for read in self.reads:
            kind, own, pack = self._kind(read), chunks, read.pack * read.short
            if kind == "broadcast":
                own = self._own_chunks(window, read)
                over = math.prod(self._taken(window, read, a)[0] for a in read.axes)
                compute += over * (1 if read.axes[-1] == last else 16 if read.integer else 8)
                held += CHUNK * over + 2 * (CHUNK // pack) * own
                taken = own * CHUNK // pack if own == chunks else 0
            else:
                own = chunks if kind == "whole" else self._own_chunks(window, read)
                taken = own * CHUNK // pack
                if kind == "copy" and read.on_chip:
                    taken = 0
                held += 2 * taken
                if kind != "copy" or not read.on_chip or read.axes[-2:] != (last - 1, last):
                    compute += (own if kind == "part" else chunks) // 4 * self._strided(window, read, kind)
            if taken:
                moved += max(1, round(taken * self.bytes_per_cycle / SPAD_BYTES_PER_CYCLE / read.pack)) \
                    if read.on_chip else taken
        alu = sum(a * (min(1, math.prod(window[x] for x in axes) / chunks) if axes else 1) for a, axes in self.ops)
        compute += 0 if self.alone else int(alu * chunks) // 4
        for pack, short, on_chip in self.outputs:
            compute += pack * (chunks // 4)
            moved += 0 if on_chip else chunks * CHUNK // (pack * short)
            held += 2 * (chunks * CHUNK // (pack * short))
        if all(pack * short != 1 for pack, short, _ in self.outputs):
            moved += chunks * CHUNK
            held += chunks * CHUNK
        kept = math.prod(1 if r else w for w, r in zip(window, self.reduced))
        held += sum(self.reduces) * CHUNK * kept
        single = self.reduces.count(1)
        if self.windowed:
            written = single * CHUNK * self._kept_chunks(window)
            compute += written
            moved += written
        if self.sublane_tiles:
            compute = max(compute, LANE_REDUCE_CYCLES * single * chunks // window[-1])
        padded = (max(0, min(w, w * n - c)) * (chunks // w) for w, n, c in zip(window, trips, self.counts))
        compute += len(self.reduces) * sum(padded)
        for _ in range(len(self.reduces) - single):
            elements = kept * math.prod(u for u, r in zip(self.units, self.reduced) if not r)
            compute += elements
            moved += elements * (2 if math.prod(trips) > 1 else 1)
        compute = int(compute)
        transfer = int(self.latency + moved * GRANULE_BYTES / self.bytes_per_cycle) if moved else 0
        bound = max(transfer, compute)
        if chunks > self.most:
            bound = bound * chunks // self.most
        n = math.prod(trips)
        return transfer + compute + LOOP_CYCLES * n + (n - 1) * bound, held

    def _strided(self, window, read, kind):
        """How many times the cycles of a copy inside a fusion those of one in order are, where its rows are another
        axis in the tensor: it reads 8 rows' tiles at once, of `window` only as many as that has in chunks."""
        copies = kind == "copy" and not self.alone and not self.staged and len(window) > 1
        return 8 / min(8, window[-2]) if copies and read.axes[-2] != len(window) - 2 else 1

    def _row_maximum_cost(self, window):
        """`cost` of a kernel with a row_max and a reduce: XLA's output fusion of a reduce-window (CWN-28). Between two trips
        its f32 sums are moved where no output on chip can hold them; it holds what it reads and writes of a tensor but one
        on chip in whole chunks, a part of an output twice, and the reduce's result, of which fewer than 8 chunks wait."""
        chunks, trips = math.prod(window), math.prod(map(ceildiv, self.counts, window))
        full = [read for read in self.reads if self._kind(read) != "broadcast"]
        compute = (len(full) + sum(pack for pack, *_ in self.outputs)) * (chunks // 4)
        compute += int(sum(a for a, _ in self.ops) * chunks) // 4
        compute += sum(math.prod(self._taken(window, read, a)[0] for a in read.axes)
                       for read in self.reads if read not in full)
        if self.sublane_tiles:
            compute = max(compute, LANE_REDUCE_CYCLES * chunks // window[-1])
        else:
            kept = math.prod(w for w, r in zip(window, self.reduced) if not r)
            compute += (chunks // kept - 1) * max(0, 8 - kept) // 4
        own = lambda pack, short: chunks * CHUNK // (pack * short)
        cycles = lambda granules: int(SUMS_LATENCY + granules * GRANULE_BYTES / self.bytes_per_cycle) if granules else 0
        read = sum(own(r.pack, r.short) for r in full if not r.on_chip)
        written = sum(own(pack, short) for pack, short, on_chip in self.outputs if not on_chip)
        if all(pack * short != 1 for pack, short, _ in self.outputs):
            written += chunks * CHUNK
        held = sum(chunks * CHUNK for r in full if r.short > 1 or not r.on_chip)
        held += sum(own(pack, short) for pack, short, on_chip in self.outputs
                    if short > 1 or not on_chip) * (1 if trips == 1 else 2)
        held += sum(self.reduces) * CHUNK * self._kept_chunks(self.counts)
        return cycles(CHUNK // full[0].pack) + cycles(read) + compute + (trips - 1) * max(
            compute, cycles(read + written)), held

    def _permuted_cost(self, window):
        """(estimated cycles, granules) of `window` of a copy that has another axis over the lanes, None for one that
        ends inside a chunk of the tensor it reads."""
        [read], sizes = self.reads, self.sizes
        elements = [min(w * u, n) for w, u, n in zip(window, self.units, sizes)]
        taken = 1
        for a, unit in zip(read.axes, units(len(read.axes))):
            if elements[a] < sizes[a] and elements[a] % unit:
                return None
            taken *= ceildiv(elements[a], unit)
        made = math.prod(window)
        if made > MAX_BOUND_CHUNKS or taken > MAX_BOUND_CHUNKS:
            return None
        cycles = PERMUTE_CYCLES
        for chunks, on_chip in ((made, self.outputs[0][-1]), (taken, read.on_chip)):
            cycles += 0 if on_chip else int(self.latency + chunks * CHUNK_BYTES / self.bytes_per_cycle)
        return cycles * math.prod(ceildiv(c, w) for c, w in zip(self.counts, window)), (made + taken) * CHUNK

    def _taken(self, window, read, axis):
        """(chunks of `window`, chunks, elements) of `axis` as `read` has it: of a folded one maybe the outer part."""
        inner = self.fold[1] if read.outer and axis == self.fold[0] else 1
        return max(1, window[axis] // inner), self.counts[axis] // inner, self.sizes[axis] // inner

    def _own_chunks(self, window, read):
        """The chunks of the tensor that `window` of the fusion takes of what `read` reads."""
        out = 1
        for a, unit in zip(read.axes, units(len(read.axes))):
            taken, count, size = self._taken(window, read, a)
            elements, mine, whole = taken * self.units[a], self.units[a], taken == count
            if a in read.parts:
                length, first, before = read.parts[a]
                base, start = ceildiv(length, unit), first or before
                taken = min(ceildiv(elements, unit), ceildiv(self.sizes[a], unit))
                skipped = ceildiv(before, unit) if before else -(first // unit)
                apart = start % unit and (before or start % unit + self.sizes[a] > unit)
                if apart and taken < base + skipped:
                    taken += 1
                else:
                    skipped = int(math.fmod(skipped, taken))
                own = min(taken, max(1, base + skipped))
                out *= 1 if own > 1 and base == 1 and skipped > 0 else own
            else:
                pad = 0 if whole or elements % unit == 0 else max(0, unit - mine)
                out *= max(1, ceildiv(min(elements, size) if whole else elements + pad, unit))
        return out

    def _kept_chunks(self, window):
        """The chunks of a reduce's result that `window` makes."""
        kept = [min(w * u, n) for w, u, n, r in zip(window, self.units, self.sizes, self.reduced) if not r]
        return math.prod(map(ceildiv, kept, units(len(kept))))

    def _bounds(self, axis):
        """The window bounds of an axis: the least chunks of each trip count, whole tiles of 16 where a reduce over the
        lanes keeps the rows, all of them with a row_max; every one of a copy to other lanes; of a folded axis all or a
        power of two, that is a window of the two it is made of."""
        count, out = self.counts[axis], []
        if axis in self.whole or self.row_maximum and self.sublane_tiles and axis == len(self.counts) - 2:
            return [count]
        for w in range(1, (count if self.row_maximum else min(count, MAX_BOUND_CHUNKS)) + 1):
            if self.sublane_tiles and axis == len(self.counts) - 2:
                if w != count and (w % 16 and 16 % w or ceildiv(ceildiv(count, 16) * 16, ceildiv(count, w)) != w):
                    continue
            elif not self.permutes and ceildiv(count, ceildiv(count, w)) != w:
                continue
            if self.fold and axis == self.fold[0] and w != count:
                inner = self.fold[1]
                if w & (w - 1) or (inner % w if w < inner else w % inner or count // inner % (w // inner)):
                    continue
            out.append(w)
        return out

    def windows(self, limit, takes=lambda window: True):
        """The window of fewest cycles within `limit` granules that `takes` takes, then those within half as many, and
        so on to the least; of equals the smaller, then the wider over the lanes, with a row_max the narrower. A copy to other
        lanes takes the first of equals, and the one of fewest granules where none is within the limit."""
        costs, out = [], []
        for w in itertools.product(*map(self._bounds, range(len(self.counts)))):
            if math.prod(w) <= MAX_BOUND_CHUNKS or not self.permutes:
                if (cost := self.cost(w)) is not None:
                    costs.append(((*cost, 0 if self.permutes else w[-1] if self.row_maximum else -w[-1]), w))
        limit = min(limit, MAX_PERMUTED_CHUNKS * CHUNK) if self.permutes else limit
        costs.sort(key=lambda c: c[0])
        while costs:
            best = next((w for (_, held, _), w in costs if held <= limit and takes(w)), None)
            if best is None:
                break
            if best not in out:
                out.append(best)
            limit = min(limit, self.cost(best)[1]) // 2
        least = tuple(self._bounds(axis)[0] for axis in range(len(self.counts)))
        if self.permutes and not out and costs:
            least = min(costs, key=lambda c: c[0][1])[1]
        return out + [least] * (least not in out)


def _in_memory_order(name, on_chip):
    """Whether buffer `name` lies as its strides have it: one in DRAM that no slot was assigned."""
    real = V.graph.scheduler.mutation_real_name.get(name, name)
    return not on_chip and memory_space_assignment.assigned_slot(V.graph.get_buffer(real)) is None


def _short(name, on_chip):
    """How many times the tile of buffer `name` goes into a chunk: its rows, the second-minor dimension's, or the
    elements of its one dimension, to a power of two, where they are fewer. Those of an assigned slot are the slot's,
    which has none of the tensor's unit dimensions."""
    sizes, pack = [int(n) for n in V.graph.get_buffer(name).get_layout().size], _pack(name)
    if len(sizes) < 2:
        return 1024 // min(1024, max(next_power_of_2(sizes[0]) if sizes else 1, CHUNK * pack))
    slot, _, is_assigned = memory_space_assignment.shape_in(name, on_chip)
    if is_assigned and len(slot) > 1:
        return _tiles(slot[-2], pack)
    order = None if _in_memory_order(name, on_chip) else memory_space_assignment.slot_layout(name)
    strides = V.graph.get_buffer(name).get_layout().stride
    minor = sorted(range(len(sizes)), key=lambda d: (order.element(int(strides[d])) if order else int(strides[d]), -d))
    return _tiles(sizes[minor[1]], pack)


def _tiles(rows, pack):
    """How many tiles go into a chunk where the second-minor dimension has `rows` and a word holds `pack` elements."""
    return 8 // min(8, max(next_power_of_2(rows), pack))


def _pack(name):
    """The elements of buffer `name` in a word."""
    return max(4 // V.graph.get_dtype(name).itemsize, 1)


def _boundaries(sizes):
    """The products of the last sizes of `sizes`, one after another: where an axis over them all may be cut."""
    return set(itertools.accumulate((n for n in reversed(sizes) if n != 1), lambda a, b: a * b, initial=1))


def _quotients(nodes):
    """The elements of the kernel's walk inside each axis that a load of the loops `nodes` takes the quotient of: of a
    tensor repeated along a part of that axis."""
    out = set()
    for body in (node._body.merge_loops() for node in nodes if not node.is_reduction()):
        loops = [(v, int(n)) for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns) if n != 1]
        quotients = [x.args for index in body.indexing_exprs.values() for x in sympy.sympify(index).atoms(FloorDiv)]
        inner = math.prod(n for _, n in loops)
        for v, n in loops:
            inner //= n
            out |= {inner * int(by) for x, by, *_ in quotients if x == v and by.is_Integer and n % by == 0}
    return out


def _axes(nodes, lengths):
    """[(kernel axis, length, elements of the kernel's walk inside it)], outermost first, of the dimensions XLA iterates
    over: those the axes `lengths` had before Inductor merged the loops of `nodes`, of a reduce its operand's, split as
    a reshape of its result splits what it keeps, else a result's; `lengths` where some end inside others."""
    whole, folds = math.prod(lengths.values()), any(map(prefix_is_reduction, lengths))
    own = _boundaries(lengths.values())
    ends = set(own)
    for node in nodes:
        if node.is_reduction() != folds or not folds and not _leaves(node, nodes):
            continue
        kept, folded = ([int(n) for n in part] for part in getattr(node._body, "dimensions", node._body.sizes))
        if math.prod(kept) * math.prod(folded) != whole:
            continue
        if folds:
            kept = _kept_dimensions(node, math.prod(kept)) or kept
        ends |= _boundaries([*kept, *folded])
    ends |= _quotients(nodes)
    ordered = sorted(ends)
    if any(b % a for a, b in zip(ordered, ordered[1:])):
        ordered = sorted(own)
    out, outer = [], whole
    for p, n in lengths.items():
        inner = outer // n
        cuts = [end for end in reversed(ordered) if inner <= end <= outer]
        out += [(p, high // low, low) for high, low in zip(cuts, cuts[1:])]
        outer = inner
    return out


def _leaves(node, nodes):
    """Whether a kernel of `nodes` leaves a result of `node`."""
    return any(not b.users or any(u.node not in nodes for u in b.users) for b in node.get_outputs())


def _kept_dimensions(node, kept):
    """The outer dimensions of `kept` elements of the largest buffer the reduction `node` reads; None where none end
    there, or it reads none."""
    body = node._body
    names = {entry.buffer_name for entry in body.memory_usage[MemoryUsageType.LOAD]}
    sizes = max(([int(n) for n in V.graph.get_buffer(name).get_layout().size] for name in names), key=math.prod,
                default=[])
    ends = list(itertools.accumulate(sizes, lambda a, b: a * b))
    return sizes[:ends.index(kept) + 1] if kept in ends else None


def _along(body, axes):
    """{loop variable: [(axis, elements of the variable a step of it)]} of the loops of `body` over `axes`, (length,
    elements of the kernel's walk inside) each; None where one ends inside an axis."""
    out, inner = {}, math.prod(n for n, _ in axes)
    loops = [(v, int(n)) for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns) if n != 1]
    whole = math.prod(n for _, n in loops)
    scale = inner // whole if whole and inner % whole == 0 else 0
    if not scale:
        return None
    for v, n in loops:
        outer, inner = inner, inner // n
        taken = [(d, low // inner) for d, (size, low) in enumerate(axes) if inner <= low and low * size <= outer]
        if math.prod(axes[d][0] for d, _ in taken) != n:
            return None
        out[v] = taken
    return out


def _read(name, body, index_name, along, axes, on_chip):
    """(the Read of one load of buffer `name`, the elements it steps along each axis); None where its index is no sum of
    the positions along `axes`."""
    index = sympy.expand(sympy.sympify(body.indexing_exprs[index_name]).replace(
        lambda x: type(x).__name__ == "Identity", lambda x: x.args[0]))
    at, steps = dict.fromkeys(along), {}
    if any(symbol not in at and not memory_space_assignment.is_steady(body, symbol, at)
           for symbol in index.free_symbols):
        return None
    bounds, limits = memory_space_assignment._mask_bounds(body, name, index_name), {}
    index, walked = _by_axis(index, along, axes)
    for v, taken in along.items():
        if v in index.free_symbols:
            return None
        low = max(bounds.get(v, (0, 0))[0], 0)
        high = min(bounds.get(v, (0, math.inf))[1], math.prod(axes[d][0] for d, _ in taken))
        for d, inside in taken:
            step = index.coeff(walked[d])
            if not step.is_Integer or step < 0 or walked[d] in (index - step * walked[d]).free_symbols:
                return None
            if step:
                steps[d] = int(step)
            limits[d] = low // inside % axes[d][0], ceildiv(high - low, inside) if inside == taken[0][1] else math.inf
    offset = index.subs(dict.fromkeys(index.free_symbols, 0))
    numel = int(V.graph.sizevars.optimization_hint(V.graph.get_numel(name)))
    offset, parts, outer, padded = max(int(offset), 0), {}, numel, _padded(name)
    for d in sorted(steps, key=steps.get, reverse=True):
        before, count = limits[d]
        length, first = padded.get(steps[d]) or max(outer // steps[d], 1), offset // steps[d]
        length = min(length, first + count) if before else length
        offset -= first * steps[d]
        if first or before or length != axes[d][0]:
            parts[d] = length, first, before
        outer = steps[d]
    parts.update({d: (1, 0, before) for d, (before, count) in limits.items() if count == 1 and d not in steps})
    return Read(_pack(name), _short(name, on_chip), on_chip, not V.graph.get_dtype(name).is_floating_point, (), parts,
                picked=_picked(name, {step: axes[d][0] for d, step in steps.items()}, offset)), steps


def _padded(name):
    """{elements a step: length} of the dimensions of buffer `name` where its strides leave gaps between its rows, else
    none."""
    hint, layout = V.graph.sizevars.optimization_hint, V.graph.get_buffer(name).get_layout()
    held = {int(hint(step)): int(hint(n)) for n, step in zip(layout.size, layout.stride) if int(hint(n)) != 1}
    return held if max((step * n for step, n in held.items()), default=1) > math.prod(held.values()) else {}


def _picked(name, steps, offset):
    """(elements, place) of the one element, `offset` past where the axes start, that a load of buffer `name` by `steps`
    {elements: how many} reads of the dimension its slot has beside the lanes' one, or of what is left inside its steps
    there; None where it reads more, as one axis over both dimensions does, or walks no lanes."""
    at, (sizes, strides, *_) = memory_space_assignment.slot_layout(name), memory_space_assignment.slot_shape(name)
    dims = sorted((at.element(step), step, n) for n, step in zip(sizes, strides) if n != 1) if at else []
    if len(dims) < 2:
        return None
    (_, lanes, columns), (_, inner, n) = dims[:2]
    if not any(lanes <= step < lanes * columns for step in steps) or any(
            step < inner < step * length for step, length in steps.items()):
        return None
    left = min((step for step in steps if inner <= step < inner * n), default=inner * n) // inner
    return (left, offset // inner % left) if left > 1 else None


def _by_axis(index, along, axes):
    """(`index` with each loop variable of `along` as a sum of positions along `axes`, and its quotient or remainder as
    that of the axes left, {axis: its position}); the variables stay where one ends inside an axis."""
    walked = {d: sympy.Dummy(integer=True) for taken in along.values() for d, _ in taken}

    def part(v, low, high=math.inf):
        inside = [(d, by) for d, by in along.get(v, ()) if low <= by < high]
        if v not in along or any(by < cut < by * axes[d][0] for d, by in along[v] for cut in (low, high)):
            return None
        return sum((walked[d] * (by // low) for d, by in inside), sympy.Integer(0))

    def parts(x):
        got = part(x.args[0], int(x.args[1]), math.prod(map(int, x.args[1:])) if len(x.args) > 2 else math.inf) \
            if all(n.is_Integer for n in x.args[1:]) else None
        return x if got is None else got

    index = index.replace(lambda x: isinstance(x, (FloorDiv, ModularIndexing)), parts)
    if not index.has(FloorDiv, ModularIndexing):
        index = index.xreplace({v: part(v, 1) for v in along})
    return sympy.expand(index), walked


def _operator(node):
    """The operator the reduction `node` computes a result of: the graph's node it was decomposed from, or itself."""
    made = [source[-1].name for fx in node.node.get_origins() if (source := fx.meta.get("from_node"))]
    return made[-1] if made else node.get_name()


def _is_a_pad(node):
    """Whether the loop `node` is one pad, which XLA has as an instruction without ALU, whatever fills its padding."""
    from pytorchsim.frontend.postgrad.assign_layouts import KEPT

    return {fx.target for fx in node.node.get_origins()} - KEPT == {torch.ops.aten.constant_pad_nd.default}


def _only_adds_units(view):
    """Whether the reshape `view` only adds or removes dimensions of size 1, which XLA fuses as a bitcast with the slice
    or pad it reads."""
    before, after = (get_fake(x, None).shape for x in (view.args[0], view))
    return before != after and [n for n in before if n != 1] == [n for n in after if n != 1]


def _reshapes_a_part(node):
    """Whether XLA fuses a bitcast with the slice or pad of the loop `node`, which it otherwise leaves unfused: the part
    is reshaped or reordered by the loop, or by a later reshape that only adds units, or is of a view or transpose of
    what is computed element by element, through such operations too, which XLA does after the slice."""
    from pytorchsim.frontend.postgrad.assign_layouts import KEPT, ORDERS, SPLITS, VIEWS

    made = node.node.get_origins()
    parts = {fx for fx in made if fx.target in (*SPLITS, torch.ops.aten.slice.Tensor, torch.ops.aten.select.int)}

    def reorders(fx):
        return fx.target in ORDERS or (
            fx.target in VIEWS and get_fake(fx, None).shape != get_fake(fx.args[0], None).shape)

    def computed(fx):
        return torch.Tag.pointwise in getattr(fx.target, "tags", ())

    before, seen = [(x, False) for fx in parts for x in fx.all_input_nodes], set()
    while before:
        fx, through = before.pop()
        if fx in made and (fx, through) not in seen:
            seen.add((fx, through))
            if reorders(fx) and (through or any(map(computed, fx.all_input_nodes))):
                return True
            if computed(fx):
                before += [(x, True) for x in fx.all_input_nodes]
    for fx in sorted(made):
        if fx not in parts and not parts.isdisjoint(x.args[0] if x.target is operator.getitem else x
                                                    for x in fx.all_input_nodes):
            if reorders(fx):
                return True
            parts.add(fx)
    readers = [user for fx in made for user in fx.users if user not in made]
    while readers:
        fx = readers.pop()
        if fx.op == "call_function" and fx.target in KEPT:
            readers += fx.users
        elif fx.op == "call_function" and fx.target in VIEWS and _only_adds_units(fx):
            return True
    return False


def _is_long_division(fx):
    """Whether operation `fx` divides integers by what is no constant power of two, which XLA divides by with shifts."""
    by = fx.args[-1]
    return fx.target in DIVISIONS and not (getattr(by, "target", None) == "constant"
                                           and by.args[1] > 0 and math.log2(by.args[1]).is_integer())


def _in_slot(name, steps, on_chip):
    """The axes that walk buffer `name` by `steps` {axis: elements}, major to minor as it lies in the scratchpad or DRAM:
    one assigned a layout has all its dimensions in an order, of which ScratchpadLayout says the two minor ones."""
    sizes, strides, assigned = shape = memory_space_assignment.shape_in(name, on_chip)
    at = None if _in_memory_order(name, on_chip) else memory_space_assignment._layout_of(*shape)
    dims = sorted(((step, math.prod(sizes[d + 1:])) for d, step in enumerate(strides) if sizes[d] != 1), reverse=True)

    def place(step):
        if not assigned or _in_memory_order(name, on_chip):
            return at.element(step) if at else step
        out = 0
        for stride, before in dims:
            out, step = out + step // stride * before, step % stride
        return out

    return tuple(sorted(steps, key=lambda d: place(steps[d]), reverse=True))


def _reduced_order(node, walk):
    """The axes of `walk` [(length, elements of the kernel's walk inside)], major to minor in the slot that
    assign_layouts gave what the reduction `node` folds: XLA computes in that layout, whichever that of the tensors it
    reads is. None where it has no slot, or an axis is no dimension of it."""
    from pytorchsim.frontend.postgrad.assign_layouts import _slot_of

    made = next((fx for fx in node.node.get_origins() if torch.Tag.reduction in getattr(fx.target, "tags", ())), None)
    slot = made and _slot_of(made.args[0])
    if not slot:
        return None
    sizes = [int(n) for n in get_fake(made.args[0], None).shape]
    dims = made.args[1] if len(made.args) > 1 else None
    folded = {d % len(sizes) for d in ([dims] if isinstance(dims, int) else dims or range(len(sizes)))}
    inner, inside = {}, 1
    for d in reversed([*(d for d in range(len(sizes)) if d not in folded), *sorted(folded)]):
        inner[d], inside = inside, inside * sizes[d]
    at = {(size, inner[d] * step): i for i, (size, d, step) in enumerate(slot) if d is not None}
    axes = [d for d, (n, _) in enumerate(walk) if n != 1]
    return tuple(sorted(axes, key=lambda d: at[walk[d]])) if all(walk[d] in at for d in axes) else None


class _Loops:
    """The loops of a kernel over `axes` (_axes) as XLA's fusion has them, a repeated operation once: reads {key: Read};
    ops, outputs: a Fusion's; roots: (elements, axes) of what each reduce reads; order: the axes of the first result;
    rows: those a row_max is over. A value is (its number, the axes of the broadcast alone feeding it or None, whether
    of loop positions alone)."""

    def __init__(self, nodes, axes):
        scheduler = V.graph.scheduler
        self.nodes, self.walk = nodes, [(n, inner) for _, n, inner in axes]
        self.real = lambda name: scheduler.mutation_real_name.get(name, name)
        self.in_reads, self.in_writes = memory_space_assignment.held_in_scratchpad(scheduler.current_node)
        self.folds = any(prefix_is_reduction(p) for p, _, _ in axes)
        self.reads, self.ops, self.outputs, self.roots, self.order = {}, [], [], [], None
        self.made, self.counted, self.instructions, self.rows = {}, set(), 0, set()
        self.numbers = collections.defaultdict(itertools.count().__next__)

    def add(self, node):
        """Take the loops of `node`; whether XLA has them in the fusion."""
        body = node._body.merge_loops()
        self.body, self.along, self.node = body, _along(body, self.walk), node
        if self.along is None:
            return False
        if self.folds and math.prod(int(n) for part in body.sizes for n in part) != math.prod(n for n, _ in self.walk):
            return True
        if reads_rows(node):
            self.rows |= {d for d, _ in self.along[row_loop(body)]}
        self.at = {v: sympy.Symbol(str(taken)) for v, taken in self.along.items()}
        if not node.is_reduction():
            self.outputs += [(_pack(name), _short(name, on_chip), on_chip) for b in node.get_outputs()
                             if _leaves(node, self.nodes) for name in [b.get_name()]
                             for on_chip in [self.real(name) in self.in_writes]]
        return self._block(body.root_block.graph) is not None

    def _block(self, graph):
        """The value a block of the body returns, or None where it loads what is no part of a tensor along the axes."""
        values, out = {}, (self.numbers["none"], None, False)
        for fx in graph.nodes:
            if fx.op == "output" or fx.op == "call_method" and fx.target == "output":
                out = values.get(fx.args[-1] if fx.args else None, out)
                continue
            fed = [values[a] for a in fx.all_input_nodes if a in values and a.target != "constant"]
            if fx.op == "placeholder" or fx.op == "call_module" and fx.target == "get_index":
                name = fx.args[0] if fx.args else fx.target
                index = self.body.indexing_exprs.get(name)
                place = name if index is None else str(sympy.sympify(index).xreplace(self.at))
                values[fx] = self.numbers[place], None, True
            elif fx.op == "call_module" and fx.target in self.body.subblocks:
                inner = self._block(self.body.subblocks[fx.target].graph)
                if inner is None:
                    return None
                key = fx.target.rstrip("0123456789"), *(f[0] for f in fed), inner[0]
                values[fx] = self.numbers[key], *inner[1:]
            elif fx.op == "call_method" and fx.target == "load":
                values[fx] = self._load(fx.args[1], fx.args[2].args[0])
                if values[fx] is None:
                    return None
            elif fx.op == "call_method":
                values[fx] = self._operation(fx, fed)
                out = values[fx] if fx.target == "store" else out
            else:
                values[fx] = self.numbers[str(fx.target), *(f[0] for f in fed)], None, all(f[2] for f in fed)
        return out

    def _load(self, name, index_name):
        """The value a load reads: what the kernel made, or a tensor's."""
        got = _read(name, self.body, index_name, self.along, self.walk, self.real(name) in self.in_reads)
        if got is None:
            return None
        read, steps = got
        if name in self.made:
            return self.made[name]
        seen = steps.keys() | read.parts.keys()
        over = tuple(sorted(steps)) if steps and len(seen) < len(self.walk) else None
        read = read._replace(axes=_in_slot(name, steps, read.on_chip) if steps else ())
        key = self.real(name), tuple(sorted(steps.items())), tuple(sorted(read.parts.items())), read.picked
        if steps and key not in self.reads:
            self.reads[key] = read
            self.ops += [(MOVE_CYCLES, None)] * bool(read.parts)
        if steps and self.folds:
            order = _reduced_order(self.node, self.walk) or read.axes
            self.roots.append((math.prod(self.walk[d][0] for d in steps), order))
        return self.numbers[key], over, False

    def _operation(self, fx, fed):
        """The value of operation `fx` on the values `fed`, its cost counted at its first; a reduce of several results
        counts once."""
        literals = tuple(str(a) for a in fx.args[1:] if not hasattr(a, "op"))
        key = self.numbers[fx.target, literals, *(f[0] for f in fed)]
        if fx.target == "constant":
            return key, None, False
        if fx.target in ("store", "store_reduction"):
            if fx.target == "store" and self.order is None and not self.folds:
                got = _read(fx.args[1], self.body, fx.args[2].args[0], self.along, self.walk, False)
                self.order = got and _in_slot(fx.args[1], got[1], self.real(fx.args[1]) in self.in_writes)
            value = next((f for f in reversed(fed) if not f[2]), (key, None, False))
            self.made.update(dict.fromkeys(self.node.get_buffer_names(), value))
            return value
        if fed and all(f[2] for f in fed):
            return key, None, True
        over = {f[1] for f in fed if not f[2]}
        over = next(iter(over)) if len(over) == 1 else None
        if fx.target == "long_division":
            at = literals[:-1], *(f[0] for f in fed)
            steps = {(at, step) for step in long_division.needed(fx)} - self.counted
            self.ops.append((len(steps), None))
            self.instructions += len(steps)
            self.counted |= steps
            return key, over, False
        counted = _operator(self.node) if fx.target == "reduction" else key
        if counted not in self.counted and (cost := ALU.get(fx.target, 1)):
            self.ops.append((cost, over if fx.target in ADJUSTED else None))
        if counted not in self.counted:
            self.instructions += DIVISION_INSTRUCTIONS if _is_long_division(fx) else 1
        self.counted.add(counted)
        return key, over, False


def _with_units(read, order):
    """`read` with the axes it holds one element of, which it does not step along, each where the fusion's `order` has
    it: a tensor stacked beside others, which XLA pads along a dimension of size 1, its tiles' row beside the lanes."""
    axes = list(read.axes)
    for d in sorted(read.parts.keys() - set(axes), key=order.index, reverse=True):
        inner = [i for i, a in enumerate(axes) if order.index(a) > order.index(d)]
        axes.insert(inner[0] if inner else len(axes), d)
    has_one_row = len(axes) > 1 and axes[-2] not in read.axes
    return read._replace(axes=tuple(axes), short=_tiles(1, read.pack) if has_one_row else read.short)


def _folded(order, sizes, reduced, reads, repeats=()):
    """(`order` with the two side by side, the outer's place) of the kept axes XLA folds into one, or (order, None):
    every one of `reads`, [{axis: elements a step}], that takes the inner has the two as one row, another takes the
    outer alone, and either a reduce folds the rows of a tile (XLA moves such a product's reshape behind one over the
    lanes) or the inner is one of `repeats`, which XLA has as one dimension with the outer."""
    kept = [d for d in order[:-2] if not reduced[d]]
    reduces = any(reduced[d] for d in order)
    if reduced[order[-1]] or not reduces and not repeats:
        return order, None
    for a, b in itertools.permutations(kept, 2):
        with_inner = [s for s in reads if b in s]
        if abs(order.index(a) - order.index(b)) == 1 and (reduces or b in repeats) and with_inner and any(a in s and b not in s for s in reads) \
                and all(s.get(a) == s[b] * sizes[b] for s in with_inner):
            at = min(order.index(a), order.index(b))
            return (*order[:at], a, b, *order[at + 2:]), at
    return order, None


def _fusion(nodes, axes):
    """The kernel of the loops `nodes` over `axes` (_axes) as (its Fusion, the place in `axes` of each of its axes), or
    None where it is no loop fusion of XLA's: a loop that ends inside an axis, one that takes a reduce's result back
    over its axis, or a load of rows an index picks along the axes, which the v6e gathers in a loop of its own. One
    whose every load reads one element of the dimension beside the lanes' has that too, of size 1."""
    from pytorchsim.frontend.inductor import gather_window

    loops, reduced = _Loops(nodes, axes), [prefix_is_reduction(p) for p, _, _ in axes]
    folded = {name for n in nodes if n.is_reduction() for name in n.get_operation_names()}
    if any(not n.is_reduction() and n.ancestors & folded and math.prod(map(int, n._body.sizes[0])) == math.prod(
            n for _, n, _ in axes) for n in nodes) or not all(map(loops.add, nodes)):
        return None
    order = max(loops.roots, key=lambda r: r[0], default=(0, None))[1] if loops.folds else loops.order
    if order is None or loops.folds and not loops.reads:
        return None
    missing = [d for d in range(len(axes)) if d not in order]
    order = (*(d for d in missing if not reduced[d]), *(d for d in missing if reduced[d]), *order)
    lengths, picks = [n for _, n, _ in axes], len(order) > 1 and not loops.folds and bool(loops.reads) and all(
        r.picked and r.axes[-1] == order[-1] for r in loops.reads.values())
    if picks:
        one, lengths, reduced = len(axes), [*lengths, 1], [*reduced, False]
        order = (*order[:-1], one, order[-1])
        loops.ops += [(MOVE_CYCLES, None) for r in loops.reads.values() if not r.parts]
        loops.reads = {key: r._replace(short=_tiles(r.picked[0], r.pack), axes=(*r.axes[:-1], one, r.axes[-1]),
                                       parts={**r.parts, one: (*r.picked, 0)}) for key, r in loops.reads.items()}
        loops.outputs = [(pack, _tiles(1, pack), on_chip) for pack, _, on_chip in loops.outputs]
    loops.reads = {key: _with_units(r, order) for key, r in loops.reads.items()}
    quotients = _quotients(nodes)
    folded, at = _folded(order, lengths, reduced, [dict(steps) for _, steps, *_ in loops.reads],
                         {d for d in range(1, len(axes)) if axes[d - 1][2] in quotients})
    if at is not None and any({folded[at], folded[at + 1]} & r.parts.keys() for r in loops.reads.values()):
        at = None
    order = order if at is None else folded
    place = {d: i - (at is not None and i > at) for i, d in enumerate(order)}
    reads = [r._replace(axes=tuple(dict.fromkeys(place[d] for d in r.axes)),
                        parts={place[d]: part for d, part in r.parts.items()},
                        outer=at is not None and order[at] in r.axes and order[at + 1] not in r.axes)
             for r in loops.reads.values()]
    ops = [(cost, tuple(sorted({place[d] for d in over})) if over else None) for cost, over in loops.ops]
    reduces = tuple(collections.Counter(_operator(n) for n in nodes if n.is_reduction()).values())
    alone = len(nodes) == 1 and not reduces and len(reads) <= 1 and (
        all(op == (MOVE_CYCLES, None) for op in ops) or _is_a_pad(nodes[0])) and not (
        any(r.parts for r in reads) and _reshapes_a_part(nodes[0]))
    staged = alone and any(gather_window.staged_from(name) is not None for name in nodes[0].get_buffer_names())
    ops = [(MOVE_CYCLES, None)] if staged or alone and _is_a_pad(nodes[0]) else ops
    ops += [(MOVE_CYCLES, None) for r in reads if not r.parts and len(r.axes) == len(set(place.values()))
            and r.axes != tuple(range(len(r.axes)))]
    sizes, folds, fold = [lengths[d] for d in order], [reduced[d] for d in order], None
    if at is not None:
        fold, inner = (at, sizes[at + 1]), sizes.pop(at + 1)
        sizes[at] *= inner
        folds.pop(at + 1)
    return Fusion(sizes, folds, reads, ops, loops.outputs, reduces, alone and not staged,
                  loops.instructions > MOST_INSTRUCTIONS, fold, {place[d] for d in loops.rows}, staged), order


def _update_window(node, axes, order):
    """(chunks a trip takes, elements in a chunk, whether it takes one more) along each axis of `order` of a loop that
    writes a part of a tensor in place, its rows or lanes no whole chunks: XLA's dynamic-update-slice takes 64 chunks a
    trip, the minor axes first, and loops over a part of a dimension as if it crossed a chunk's edge. None for others."""
    scheduler, body = V.graph.scheduler, node._body.merge_loops()
    [entry] = body.memory_usage[MemoryUsageType.STORE]
    name = scheduler.mutation_real_name.get(entry.buffer_name)
    along = _along(body, [(n, inner) for _, n, inner in axes])
    got = name and _read(entry.buffer_name, body, entry.index_name, along, [(n, inner) for _, n, inner in axes], False)
    if not got:
        return None
    index, steps = sympy.sympify(body.indexing_exprs[entry.index_name]), got[1]
    at, shape = memory_space_assignment.slot_layout(name), memory_space_assignment.slot_shape(name)[:2]
    place = lambda step: at.element(step) if at else step
    dims = sorted((place(stride), -d, n, stride) for d, (n, stride) in enumerate(zip(*shape)))
    dims = dims[:1 if _is_one_row(name) else 2]
    start, elements, crossed, partial = int(index.subs(dict.fromkeys(index.free_symbols, 0))), {}, set(), False
    for (_, _, length, stride), unit in zip(dims, (CHUNK, 8)):
        if length == 1:
            continue
        axis = next((d for d, step in steps.items() if step == stride), None)
        taken = 1 if axis is None else axes[axis][1]
        partial |= taken != length and bool(taken % unit or start // stride % length % unit)
        elements[axis] = unit
        if 1 < taken < length:
            crossed.add(axis)
    if not partial:
        return None
    window, left = [], UPDATE_CHUNKS
    for d in reversed(order):
        window.insert(0, min(ceildiv(axes[d][1], elements.get(d, 1)), left) if d < len(axes) else 1)
        left //= window[0]
    return tuple(window), [elements.get(d, 1) for d in order], [d in crossed for d in order]


def _is_one_row(name):
    """Whether buffer `name` is a copy of one row of each matrix of a tensor: XLA keeps that unit dimension as the rows
    of the copy's chunks, where our slots leave it out."""
    from pytorchsim.frontend.postgrad.assign_layouts import _slot_of, _whole

    made = getattr(V.graph.get_buffer(name), "origin_node", None)
    part = made and made.target is torch.ops.aten.clone.default and _whole(made.args[0])
    if not part or part.target is not torch.ops.aten.slice.Tensor:
        return False
    slot = _slot_of(part.args[0])
    return bool(slot) and len(slot) > 1 and part.meta["val"].shape[slot[-2][1]] == 1


def _groups(axes, steps, alone=()):
    """The places of `axes` in groups, each one axis of the kernel whose tiles, `steps` elements of each a trip, are
    runs of it: neighbours of one kernel axis (_run), none of them in `alone`."""
    out = [(d,) for d in range(len(axes))]
    for d in range(len(axes) - 1, 0, -1):
        both = (d - 1, *out[d])
        if axes[d - 1][0] == axes[d][0] and not {*both} & {*alone} and _run(both, axes, steps):
            out[d - 1:d + 1] = [both]
    return out


def _run(group, axes, steps):
    """The elements a trip takes of the axes `group`, outermost first, walked as one: all of the inner ones and one of
    the outer, whose last trip may be short where none is outside it; None where they are no run."""
    lead = next((i for i, d in enumerate(group) if steps[d] != 1), len(group) - 1)
    first, inner = group[lead], group[lead + 1:]
    if any(steps[d] < axes[d][1] for d in inner) or lead and axes[first][1] % steps[first]:
        return None
    return steps[first] * math.prod(axes[d][1] for d in inner)


def plan(features, lengths, takes):
    """({kernel axis prefix: length}, [{prefix: elements a trip takes}], {prefix: (elements past the length its loop goes
    on for, elements a trip steps)}) of the loops kernel `features`, whose axes Inductor makes `lengths`, by XLA's window
    of those `takes`(the two) takes and the next smaller ones, all over the first's axes; or None where it has none."""
    if not all(isinstance(n, int) for n in lengths.values()) or math.prod(lengths.values()) == 1:
        return None
    nodes, name = list(features.scheduler_nodes()), V.graph.scheduler.current_node.get_name()
    axes = [a for a in _axes(nodes, lengths) if a[1] != 1]
    got = _fusion(nodes, axes)
    if got is None:
        logger.info("[window] %s of %s: no loop fusion", name, [n for _, n, _ in axes])
        return None
    fusion, order = got
    update = _update_window(nodes[0], axes, order) if fusion.alone and fusion.outputs else None
    past = {}
    if update:
        fusion.units = update[1]
        past = {d: (u, w * u) for d, w, u, crossed in zip(order, *update) if crossed}
        fusion.counts = [ceildiv(n, u) for n, u in zip(fusion.sizes, fusion.units)]
    alone = [] if any(not prefix_is_reduction(p) for p, _, _ in axes) else [1]

    def tile(window):
        whole = [min(w * u, n) for w, u, n in zip(window, fusion.units, fusion.sizes)]
        if fusion.fold:
            at, inner = fusion.fold
            whole[at:at + 1] = max(1, whole[at] // inner), min(whole[at], inner)
        steps = dict(zip(order, whole))
        return [steps[d] for d in range(len(axes))]

    def laid(groups, steps):
        folded = sum(prefix_is_reduction(axes[group[0]][0]) for group in groups)
        prefixes = ["w", "z", "y", "x"][-max(len(groups) - folded, 1):] + [f"r{i}_" for i in range(folded)]
        taken = alone + [_run(group, axes, steps) for group in groups]
        if len(groups) - folded > MOST_POINTWISE_AXES or None in taken or math.prod(
                map(next_power_of_2, taken)) > TRITON_MAX_TENSOR_NUMEL:
            return None
        whole = dict(zip(prefixes, alone + [math.prod(axes[d][1] for d in group) for group in groups]))
        steps = dict(zip(prefixes, taken))
        return (whole, steps) if takes(whole, steps) else None

    limit = 0 if fusion.long else (_scoped_bytes() - RESERVED_BYTES) // GRANULE_BYTES
    windows = [update[0]] if update else fusion.windows(
        limit, lambda window: laid(_groups(axes, tile(window)), tile(window)))
    groups = _groups(axes, tile(windows[0]), past)
    plans = [got for w in windows if (got := laid(groups, tile(w)))]
    cost = fusion.cost(windows[0])
    logger.info("[window] %s of %s: chunks %s of %s, trips %s, %s cycles", name, fusion.sizes, windows[0],
                fusion.counts, [ceildiv(c + (d in past), w) for d, c, w in zip(order, fusion.counts, windows[0])],
                cost and cost[0])
    if not plans:
        return None
    own = zip([*plans[0][0]][len(alone):], groups)
    return plans[0][0], [steps for _, steps in plans], {p: past[d] for p, (d, *_) in own if d in past}
