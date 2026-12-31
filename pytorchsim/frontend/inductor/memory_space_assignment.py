"""Where every value of a compiled graph lives between its kernels: XLA's memory space assignment (MSA) as libtpu runs
it for v6e, DRAM the default memory and the scratchpad the alternate one. The plan is the memory each kernel's tensors are
stated in, and the copies between them (prefetch.py): inputs no kernel writes and results copied out before, in, and
results that leave the scratchpad before their last use, out."""

import bisect
import math
import statistics
import weakref
from collections import Counter
from typing import NamedTuple

import sympy

from pytorchsim import config

logger = config.setup_logger()

DRAM, SPAD, SCRATCHPAD = "dram", "spad", "scratchpad"
FITS, FULL, TOO_LONG, TOO_SHORT, NOT_ON_CHIP, BUSY, HOME, NOT_MADE, SLICED = (
    "fits", "no room", "too long", "too short", "not on chip", "copies too slow", "needs DRAM", "copy not made", "a slice from DRAM")

MIB = 1 << 20
OVERLAY_ROWS = 16
_PLANS, _SLOTS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()

FREE_OPS = frozenset({"load", "store", "store_reduction", "output", "constant", "get_index", "index_expr",
                      "value_expr", "indirect_indexing", "check_bounds", "identity", "masked", "reduction"})
TRANSCENDENTAL_OPS = frozenset({
    "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "cos", "cosh", "erf", "exp", "exp2", "expm1", "log",
    "log10", "log1p", "log2", "pow", "rsqrt", "sigmoid", "sin", "sinh", "sqrt", "tan", "tanh"})

SPARSE_CORE_OPS = frozenset({"histc"})


class Options(NamedTuple):
    """libtpu 0.0.53.1's settings: the scratchpad's bandwidth over DRAM's; least, preferred and longest time on chip in
    copy times (the longest of a copy of the whole budget); repacks a graph, copies in flight; and when a copy is cut in
    slices, at what cost, the program prefetch is freed early and a copy is dropped as inefficient."""
    spad_over_dram: float = 13.0
    least: float = 1.0
    preferred: float = 2.0
    longest: float = 8.0
    repacks: int = 4
    in_flight: int = 40
    slice_from: int = MIB
    slice_bytes: int = 4 * MIB
    slice_cost: float = 1.8
    free_early: float = 0.6
    inefficient: float = 0.5
    counted_from: int = MIB
    align: int = 4096


class Walk(NamedTuple):
    """One access of a kernel: the `axes` [(size, elements a step)] it walks of a tensor from element `offset` (None
    where no such steps say), a number every steady index adds a multiple of (0 for none), and the (low, high) part of
    the axis that steps one element a load's masks leave, None for a store."""
    axes: list | None
    offset: int = 0
    steady: int = 0
    live: tuple | None = None


class Side(NamedTuple):
    """What is fused to one side of a template: ops {op: how many an element}; reads and writes [(buffer's bytes an
    element, whether in DRAM, whether it runs down the rows, whether along the columns)]; whether the matrix lies with
    its rows over the lanes, not its columns."""
    ops: dict
    reads: list
    writes: list
    rows_over_lanes: bool = False


class Machine(NamedTuple):
    """Scratchpad bytes over all lanes, those each kernel keeps for its own buffers, and the peak rates: DRAM bytes,
    floating-point operations, transcendentals and cycles a second."""
    capacity: int
    scoped: int
    dram: float
    flops: float
    transcendentals: float
    clock: float

    @property
    def budget(self):
        return self.capacity - self.scoped


class Kernel(NamedTuple):
    """A kernel of the schedule: compute seconds, bytes read and written of each buffer, the buffers it takes in DRAM
    alone, `slices` {buffer read in part: [(offset, elements, whether read in another order than the buffer's)]}, the
    scratchpad the v6e's kernel of it keeps, 0 for what all do, and the bytes of the largest result it gathers."""
    name: str
    compute: float
    reads: dict
    writes: dict
    dram: frozenset = frozenset()
    slices: dict = {}
    scoped: int = 0
    gathered: int = 0


class Value(NamedTuple):
    """A buffer, an input or a constant: its bytes, the scratchpad bytes it takes over all lanes, the length of its
    outermost axis (what a copy is cut along), whether it exists before the first kernel, whether the graph returns
    it, whether every use reads it as a factor of a matrix product, and whether it is a single element."""
    name: str
    bytes: int
    footprint: int
    rows: int = 1
    is_input: bool = False
    is_output: bool = False
    is_weight: bool = False
    is_scalar: bool = False


class Allocation:
    """A stay of a value in `space` over the kernels start..end, at `offset` on chip, by its kind: "home" where defined,
    "copy", "slices", "evicted" or "program", there before the first kernel. A copy runs between `after` and `before`.
    `pieces` [(first kernel, bytes from offset, bytes)]; `uses` the kernels served; `since`, its last writer."""

    def __init__(self, kind, space, start, end, offset=None, after=None, before=None, pieces=()):
        self.kind, self.space, self.start, self.end, self.offset = kind, space, start, end, offset
        self.after, self.before, self.pieces = after, before, list(pieces)
        self.uses, self.since, self.again = [], start, None

    @property
    def ready(self):
        """The kernel after which a copy out of here may start."""
        return max(self.since, self.start if self.before is None else self.before)


class Copy(NamedTuple):
    """A copy of `name` into the scratchpad, or `out` of it, beside the kernels: launched before kernel `launched`, done
    before kernel `needed`, of `bytes` bytes from byte `start` of the tensor on, at the same place of its slot."""
    name: str
    launched: int
    needed: int
    start: int
    bytes: int
    out: bool = False


class Plan(NamedTuple):
    """`placed`, the finished Assignment; `reads` and `writes` per kernel index, the buffers it finds on chip and leaves
    only on chip in it; `index` {kernel name: index}."""
    placed: object
    reads: dict
    writes: dict
    index: dict

    @property
    def cross_program_prefetch(self):
        """The input on chip before the first kernel, or None."""
        stays = self.placed.allocations
        return next((name for name in stays if any(a.kind == "program" for a in stays[name])), None)

    @property
    def copies(self):
        """The Copy of each piece brought in beside the kernels and of each result taken out, in launch order."""
        found = []
        for name, stays in self.placed.allocations.items():
            found += [Copy(name, t, a.before, start, size) for a in stays if a.kind in ("copy", "slices")
                      for t, start, size in a.pieces]
            found += [Copy(name, a.after + 1, a.before, 0, self.placed.sizes[name], True) for a in stays
                      if a.kind == "evicted"]
        return sorted(found, key=lambda copy: copy.launched)


class Assignment:
    """MSA's state over `kernels`: time t is kernel t, -1 before the first and len(kernels) the graph's end. `budget`:
    the scratchpad less all kernels' own share, or, as in XLA, all of it where a hand-written kernel states its own.
    `allocations` {value: [Allocation]}; `why` {(value, kernel index): why that use reads DRAM}."""

    def __init__(self, kernels, values, machine, copy_bytes=None, options=Options()):
        self.kernels, self.values, self.machine, self.options = kernels, values, machine, options
        self.end, self.copy_bytes = len(kernels), copy_bytes
        self.elapsed = [max(k.compute, self._memory(k)) for k in kernels]
        self.until = [0.0]
        for seconds in self.elapsed:
            self.until.append(self.until[-1] + seconds)
        self.slots = [int(seconds * 1e12) for seconds in self.elapsed]
        self.scoped = [k.scoped or machine.scoped for k in kernels]
        self.budget = machine.capacity if any(k.scoped for k in kernels) else machine.budget
        self.longest = options.longest * self.budget / machine.dram
        self.chunks, self.copies = [], []
        self.in_dram, self.allocations, self.why, self.repacks = set(), {}, {}, 0
        self.uses = {v.name: [j for j, k in enumerate(kernels) if v.name in k.reads or v.name in k.writes]
                     for v in values}
        self.writers = {v.name: [j for j, k in enumerate(kernels) if v.name in k.writes] for v in values}
        self.sizes = {v.name: v.footprint for v in values}

    def _memory(self, kernel, on_chip=0):
        total = sum(kernel.reads.values()) + sum(kernel.writes.values())
        return (total - on_chip * (1 - 1 / self.options.spad_over_dram)) / self.machine.dram

    def interval(self, a, b):
        """The seconds the kernels strictly between a and b take."""
        return self.until[b] - self.until[a + 1] if b > a else 0.0

    def saved(self, name, t):
        """The seconds kernel t gains by finding `name` on chip."""
        if t == self.end:
            return 0.0
        kernel = self.kernels[t]
        return self.elapsed[t] - max(kernel.compute, self._memory(kernel, kernel.reads.get(name, 0)))

    def copy_time(self, value):
        return (self.copy_bytes or value.bytes) / self.machine.dram

    def _gain(self, t, on_chip):
        """Memory time saved at kernel t where memory bounds it, else its memory time less its compute time."""
        kernel = self.kernels[t]
        memory = self._memory(kernel)
        return memory - self._memory(kernel, on_chip) if memory > kernel.compute else memory - kernel.compute

    def _definitions(self, value):
        """[(definition, last use)] of the values the buffer holds in turn: an in-place write ends one and starts the
        next in the same place."""
        starts = [-1] * value.is_input + self.writers[value.name]
        returned = value.is_output or (value.is_input and self.writers[value.name])
        ends = starts[1:] + [self.end if returned else max([starts[-1], *self.uses[value.name]])]
        return list(zip(starts, ends))

    def priority(self, value):
        """MSA's order: memory-boundedness over the square root of the size, then size, live length, last use and
        definition; the first of the values sharing the buffer counts."""
        def boundedness(start):
            gain = self._gain(start, self.kernels[start].writes[value.name]) if start >= 0 else 0.0
            for t in self.uses[value.name]:
                if t > self._definitions(value)[0][0]:
                    use = self._gain(t, self.kernels[t].reads.get(value.name, 0))
                    gain = gain + use if gain > 0 and use > 0 else max(gain, use)
            return gain / math.sqrt(max(value.bytes, 1))

        return min((-boundedness(start), -value.bytes, (0 - self.end) if start < 0 else start - end, end, start)
                   for start, end in self._definitions(value))

    def _free(self, a, b):
        """The free regions [low, high) over the kernels a..b, past the kernels' own share."""
        low = max(self.scoped[max(a, 0):b + 1], default=self.machine.scoped)
        for lo, hi in sorted((o, o + size) for p, q, o, size in self.chunks if p <= b and q >= a):
            if lo > low:
                yield low, lo
            low = max(low, hi)
        yield low, math.inf

    def _fit(self, size, a, b, offset=None):
        """The offset of the smallest free gap over a..b that holds `size`, or `offset` if it is free; else None."""
        limit, align = self.machine.capacity, self.options.align
        if offset is not None:
            free = any(lo <= offset and offset + size <= hi for lo, hi in self._free(a, b))
            return offset if free and offset + size <= limit else None
        gaps = [(hi - lo, lo, -(-lo // align) * align) for lo, hi in self._free(a, b)]
        gap = min((g for g in gaps if g[2] + size <= g[1] + g[0]), default=None)
        return gap[2] if gap and gap[2] + size <= limit else None

    def _reach(self, t, times):
        """The uses from t on, up to the first a stay on chip would be too long for."""
        i = j = bisect.bisect_left(times, t)
        while j + 1 < len(times) and self.longest > self.interval(times[j], times[j + 1]):
            j += 1
        return times[i:j + 1]

    def _place(self, size, a, t, times, offset=None):
        """An offset free over a..t, one that stays free up to the latest use in reach first."""
        if offset is not None:
            return self._fit(size, a, t, offset)
        found = (self._fit(size, a, last) for last in reversed(self._reach(t, times)))
        return next((o for o in found if o is not None), None)

    def _in_time(self, new):
        """Whether the copies with `new` all finish: served in start order, one at a time, each kernel's
        elapsed time offered once."""
        at, used = -1, 0
        for after, before, need, _ in sorted(self.copies + new, key=lambda c: (c[0], c[3])):
            if after + 1 > at:
                at, used = after + 1, 0
            while need > 0:
                if at >= before:
                    return False
                room = self.slots[at] - used
                if room > need:
                    used, need = used + need, 0
                else:
                    at, used, need = at + 1, 0, need - room
        return True

    def _in_flight(self, a, b, more=0):
        """Whether the copies running over a..b, and `more`, are as many as may be."""
        return sum(p + 1 <= b and q >= a for p, q, *_ in self.copies) + more >= self.options.in_flight

    def _seconds(self, size, cost=1.0):
        return int(size / self.machine.dram * cost * 1e12)

    def _add_copy(self, after, before, need):
        self.copies.append((after, before, need, len(self.copies)))

    def _closest(self, value, first, last, use):
        """The start in first..last whose interval to the use is closest to the preferred one."""
        target = self.options.preferred * self.copy_time(value)
        return min(range(first, last + 1), key=lambda t: abs(target - self.interval(t, use)))

    def _starts(self, value, first, use):
        """The starts to try for a copy done before `use`: those with the copy time between start and use (the time
        the use saves counted) and no longer than the longest, the preferred one first, then later and earlier."""
        last = use - 1
        needed = self.options.least * self.copy_time(value) - self.saved(value.name, use)
        while last >= first and needed > self.interval(last, use):
            last -= 1
        while first < last and self.longest < self.interval(first, use):
            first += 1
        if first > last:
            return
        later = earlier = self._closest(value, first, last, use)
        up = True
        while later <= last or earlier >= first:
            if up:
                yield later
                later += 1
                up = earlier < first
            else:
                t, target = earlier, 0.0
                if later > last:
                    target = self.interval(t, use) + self.interval(first, use) / 100
                yield t
                earlier -= 1
                while earlier >= first and self.interval(earlier, use) < target:
                    earlier -= 1
                up = later <= last

    def _slices(self, value):
        """The bytes of the pieces a copy is cut into along the value's outermost axis, none for a whole copy."""
        if value.bytes < self.options.slice_from:
            return []
        row = value.bytes / value.rows
        rows = max(1, math.ceil(self.options.slice_bytes / row))
        count = math.ceil(value.rows / rows)
        size = int(rows * row)
        return [size] * (count - 1) + [value.footprint - size * (count - 1)] if count > 1 else []

    def _slice_starts(self, count, first, use):
        """A start for each piece, spread evenly over the time from `first` to the use."""
        total = self.interval(first, use)
        if first >= use - 2 or total <= 0:
            return [first] * count
        starts, last, t = [first], first, first
        while t < use - 1 and len(starts) < count:
            if self.interval(t, use) < total * (count - len(starts)) / count:
                starts.append(last)
                continue
            if last != t and self.interval(last, t + 1) > 0:
                last = t
            t += 1
        return starts + [last] * (count - len(starts))

    def _fit_slices(self, sizes, starts, end):
        """The lowest offset, in the smallest gap, where piece i is free from its own start on."""
        align, fits = self.options.align, []
        for lo, hi in self._free(max(starts) + 1, end):
            tries = [-(-lo // align) * align] + [o + size for _, _, o, size in self.chunks if lo <= o + size < hi]
            for offset in sorted(set(tries)):
                if offset + sum(sizes) > min(hi, self.machine.capacity):
                    continue
                at = [offset + sum(sizes[:i]) for i in range(len(sizes))]
                if all(self._fit(s, t + 1, end, o) is not None for s, t, o in zip(sizes, starts, at)):
                    fits.append((hi - lo, offset))
                    break
        return min(fits)[1] if fits else None

    def _copy_slices(self, value, sizes, starts, use, times):
        """(FITS, the allocation) of a copy in pieces started at `starts`, or (why not, None)."""
        if any(self._in_flight(t, use, i) for i, t in enumerate(starts)):
            return BUSY, None
        cost = self.options.slice_cost
        if not self._in_time([(t, use, self._seconds(s, cost), math.inf) for t, s in zip(starts, sorted(sizes))]):
            return BUSY, None
        for end in reversed(self._reach(use, times)):
            for order in (starts, starts[::-1]):
                offset = self._fit_slices(sizes, order, end)
                if offset is None:
                    continue
                pieces = sorted((t + 1, sum(sizes[:i]), sizes[i]) for i, t in enumerate(order))
                if not self._in_time([(t - 1, use, self._seconds(s, cost), math.inf) for t, _, s in pieces]):
                    return BUSY, None
                for t, at, size in pieces:
                    self.chunks.append((t, use, offset + at, size))
                    self._add_copy(t - 1, use, self._seconds(size))
                return FITS, Allocation("slices", SPAD, starts[0], use, offset, starts[0], use, pieces)
        return FULL, None

    def _copy_whole(self, value, start, use, times):
        """(FITS, the offset) of a whole copy after kernel `start`, or (why not, None)."""
        if self._in_flight(start, use):
            return BUSY, None
        if not self._in_time([(start, use, self._seconds(value.bytes), math.inf)]):
            return BUSY, None
        offset = self._place(value.footprint, start + 1, use, times)
        return (FULL, None) if offset is None else (FITS, offset)

    def _prefetch(self, value, home, use, times):
        """(FITS, the allocation) of a copy of `value` from its DRAM `home` done before `use`: at the first start
        where its pieces fit, else the first where the whole copy does; or (why not, None)."""
        if value.is_input and self.writers[value.name] or home.kind == "home" and not value.is_input:
            return NOT_MADE, None
        sizes, whole, why = self._slices(value), None, TOO_SHORT
        full_at = -math.inf
        for start in self._starts(value, home.ready, use):
            if start <= full_at:
                return FULL, None
            starts = self._slice_starts(len(sizes), start, use) if sizes else []
            if len(set(starts)) > 1:
                why, allocation = self._copy_slices(value, sizes, starts, use, times)
                if allocation:
                    return FITS, allocation
                full_at = max(full_at, start) if why == FULL else full_at
            if whole is None:
                got, offset = self._copy_whole(value, start, use, times)
                if got == FITS:
                    whole = (start, offset)
                else:
                    why = got
                    full_at = max(full_at, start) if why == FULL and not sizes else full_at
            if whole and not sizes:
                break
        if whole is None:
            return why, None
        start, offset = whole
        self.chunks.append((start + 1, use, offset, value.footprint))
        self._add_copy(start, use, self._seconds(value.bytes))
        return FITS, Allocation("copy", SPAD, start, use, offset, start, use, [(start + 1, 0, value.footprint)])

    def _needs_dram(self, name, t):
        """Whether `name` is in DRAM at t: the graph's ends, a kernel that moves DRAM, a copy found inefficient."""
        return t in (-1, self.end) or name in self.kernels[t].dram or (name, t) in self.in_dram

    def _slice_from_dram(self, value, held, use):
        """Whether all `use` reads of a result `held` on chip are slices that stand alone in XLA, which takes one from
        DRAM where the value can be copied out and the slice in before the first kernel that reads it: its sync slice
        replacement. One read in the value's order is fused with its reader instead."""
        slices = self.kernels[use].slices.get(value.name, ()) if use < self.end else ()

        def has_time(offset, elements):
            first = next(t for t in self.uses[value.name] if t < self.end and any(
                part[:2] == (offset, elements) for part in self.kernels[t].slices.get(value.name, ())))
            size = self._seconds(value.bytes) + self._seconds(self.kernels[use].reads[value.name])
            return self._in_time([(held.since, first, size, math.inf)])

        return bool(slices) and all(turned and has_time(offset, n) for offset, n, turned in slices)

    def _stay(self, value, valid, last, use, times):
        """FITS when the value stays on chip from `last`, its definition or a use there, to `use`; else why not."""
        held = valid[-1] if valid else None
        if held and held.space != SPAD:
            return NOT_ON_CHIP
        if held and not value.is_input and self._slice_from_dram(value, held, use):
            return SLICED
        if self.longest <= self.interval(last, use):
            return TOO_LONG
        start = held.end + 1 if held else last
        offset = self._place(value.footprint, start, use, times, held and held.offset)
        if offset is None:
            return FULL
        if held is None:
            held = Allocation("home", SPAD, last, use, offset, pieces=[(last, 0, value.footprint)])
            valid.append(held)
        if start <= use:
            self.chunks.append((start, use, offset, value.footprint))
        held.end = max(held.end, use)
        return FITS

    def _serve(self, value, valid, last, use, times):
        """(whys, the allocation) that serves `use`, `valid` the allocations holding the value since kernel `last`:
        (FITS,), or what each try on chip failed for, the last one deciding."""
        whys = ()
        dram = self._needs_dram(value.name, use)
        if not dram and not self._needs_dram(value.name, last):
            why = self._stay(value, valid, last, use, times)
            if why == FITS:
                return (FITS,), valid[-1]
            whys += (why,)
        home = next((a for a in reversed(valid) if a.space == DRAM), None)
        if home is None:
            home = self._evict(value, valid[-1], use) if valid else Allocation("home", DRAM, last, use)
            valid.append(home)
        if dram or home.kind == "evicted" and value.name in self.kernels[use].slices:
            whys += (HOME,)
        else:
            why, copy = self._prefetch(value, home, use, times)
            if copy:
                valid.append(copy)
                return (FITS,), copy
            whys += (why,)
        home.end = max(home.end, use)
        return whys, home

    def _evict(self, value, held, use):
        """The DRAM allocation from which `use` reads a result `held` on chip until then: its copy starts after the
        result's last writer and is done by the last kernel that finds it on chip, waited for where that is too soon."""
        after, before = held.since, held.end + 1
        if self._in_time([(after, before, self._seconds(value.bytes), math.inf)]):
            self._add_copy(after, before, self._seconds(value.bytes))
        return Allocation("evicted", DRAM, after, use, after=after, before=before)

    def _allocate(self, value):
        """(whether a try found no room, the allocations, {use: why it reads DRAM}) over the uses in time order."""
        definitions = self._definitions(value)
        last = definitions[0][0]
        times = [t for t in self.uses[value.name] if t > last]
        times += [self.end] if definitions[-1][1] == self.end else []
        valid = [Allocation("home", DRAM, -1, -1)] if value.is_input else []
        out, full, why = list(valid), False, {}
        for use in times:
            whys, served = self._serve(value, valid, last, use, times)
            served.uses.append(use)
            out += [a for a in valid if a not in out]
            full |= FULL in whys
            if whys[-1] != FITS:
                why[use] = whys[-1]
            if use < self.end and value.name in self.kernels[use].writes:
                served.since = use
                valid = [served]
            last = use
        return full, out, why

    def _inefficient(self, value, allocations):
        """The uses of copies that move more than they save: used bytes under half of those copied."""
        def used(t):
            return self.kernels[t].reads.get(value.name, 0) + self.kernels[t].writes.get(value.name, 0)

        return {(value.name, t) for a in allocations if a.kind in ("copy", "slices")
                and self.options.inefficient * value.bytes > sum(used(t) for t in a.uses if t < self.end)
                for t in a.uses}

    def _repack(self):
        """Place every allocation again, by length on chip and size; whether they all fit."""
        held = [a for allocations in self.allocations.values() for a in allocations if a.space == SPAD]
        moves, old, self.chunks = [], self.chunks, []

        def key(a):
            first = max(t for t, _, _ in a.pieces) if a.kind == "slices" else a.pieces[0][0]
            return -((self.end if a.again is not None else a.end) - first), -max(at + size for _, at, size in a.pieces)

        for a in sorted(held, key=key):
            spans = [(t, a.end, at, size) for t, at, size in a.pieces]
            if a.again is not None:
                spans.append((a.again, self.end, 0, a.pieces[0][2]))
            free = [(-math.inf, math.inf)]
            for t, end, at, size in spans:
                gaps = [(lo - at, hi - at - size) for lo, hi in self._free(t, end) if hi - lo >= size]
                free = [(max(x, u), min(y, v)) for x, y in free for u, v in gaps if max(x, u) <= min(y, v)]
            align = self.options.align
            tries = [(hi - lo, lo, -(-lo // align) * align) for lo, hi in free]
            best = min((g for g in tries if g[2] <= g[1] + g[0]), default=None)
            if best is None or best[2] + max(at + size for _, _, at, size in spans) > self.machine.capacity:
                self.chunks = old
                return False
            self.chunks += [(t, end, best[2] + at, size) for t, end, at, size in spans]
            moves.append((a, best[2]))
        for a, offset in moves:
            a.offset = offset
        return True

    def _program_prefetch(self):
        """The one input resident before the first kernel: the largest weight that fits over the whole graph, freed and
        copied again before the end when the candidates exceed the budget and it is held for a small part of the time.
        None in a graph that gathers a kernel's own scratchpad or more, a loop in the v6e's program."""
        if any(kernel.gathered >= self.machine.scoped for kernel in self.kernels):
            return

        def written(v):
            return sum(sum(self.kernels[t].writes.values()) for t in self.uses[v.name])

        weights = [v for v in self.values if v.is_weight and v.footprint <= self.budget
                   and not any(v.name in self.kernels[t].dram for t in self.uses[v.name])]
        demand = sum(v.footprint for v in self.values if not v.is_scalar and v.footprint <= self.budget)
        for v in sorted(weights, key=lambda v: (-v.bytes, -written(v), self.uses[v.name][-1])):
            offset = self._fit(v.footprint, 0, self.end)
            if offset is None:
                continue
            first, last = self.uses[v.name][0], self.uses[v.name][-1]
            again = self._closest(v, last, self.end - 1, self.end)
            held = max(self.interval(again, self.end), v.bytes / self.machine.dram) + self.interval(-1, last)
            early = (demand > self.budget and last < again
                     and held < self.options.free_early * self.interval(-1, self.end))
            a = Allocation("program", SPAD, 0, last if early else self.end, offset, None, first, [(0, 0, v.footprint)])
            a.uses = list(self.uses[v.name])
            self.chunks.append((0, a.end, offset, v.footprint))
            if early:
                a.again = again
                self.chunks.append((again, self.end, offset, v.footprint))
            self.allocations[v.name] = [Allocation("home", DRAM, -1, self.end), a]
            return

    def run(self):
        """Decide every value, in MSA's order."""
        self._program_prefetch()
        for value in sorted((v for v in self.values if self.uses[v.name]), key=self.priority):
            if value.name in self.allocations:
                continue
            allocations, repacked = None, False
            fits = not value.is_scalar and value.footprint <= self.budget
            while fits:
                before = list(self.chunks), list(self.copies)
                full, allocations, why = self._allocate(value)
                bad = self._inefficient(value, allocations) - self.in_dram
                repack = full and not repacked and self.repacks < self.options.repacks
                if not repack and not bad:
                    break
                (self.chunks, self.copies), allocations = before, None
                if repack:
                    repacked, self.repacks = True, self.repacks + 1
                    self._repack()
                else:
                    self.in_dram |= bad
            if allocations is None:
                start = self._definitions(value)[0][0]
                home = Allocation("home", DRAM, start, self.end)
                home.uses = [t for t in self.uses[value.name] if t > start]
                reason = "single element" if value.is_scalar else "larger than the budget"
                allocations, why = [home], dict.fromkeys(home.uses, reason)
            self.allocations[value.name] = allocations
            self.why.update({(value.name, t): reason for t, reason in why.items()})
        return self


def assign(kernels, values, machine, copy_bytes=None):
    """The Plan of `kernels` in schedule order. A kernel has a tensor in one memory: it reads on chip what an allocation
    there serves it, and leaves on chip what it defines in one or writes in place there."""
    placed = Assignment(kernels, values, machine, copy_bytes).run()
    reads, writes = {}, {}
    for value in values:
        stays = [a for a in placed.allocations.get(value.name, ()) if a.space == SPAD]
        for t in {t for a in stays for t in a.uses}:
            reads.setdefault(t, set()).add(value.name)
        for t in placed.writers[value.name] if not value.is_input else ():
            if any(t == a.start or t in a.uses for a in stays):
                writes.setdefault(t, set()).add(value.name)
    return Plan(placed, reads, writes, {k.name: j for j, k in enumerate(kernels)})


def memories(args):
    """The memory of each of `args` ([(the buffers it is, role)] in spec order) for the kernel being generated: the
    scratchpad where every buffer it reads through the argument is found there, and every one it writes left there, in
    one layout; DRAM before the scheduler generates a node (a choice benchmarked while lowering)."""
    from torch._inductor.virtualized import V

    scheduler, plan = V.graph.scheduler, _get_plan()
    j = plan and plan.index.get(scheduler.current_node.get_name())
    if j is None:
        return [DRAM] * len(args)
    kernel, out = plan.placed.kernels[j], []
    for buffers, role in args:
        names = {scheduler.mutation_real_name.get(b, b) for b in buffers}
        read = names & kernel.reads.keys() if role != "out" else set()
        written = names & kernel.writes.keys() if role != "in" else set()
        held = (read | written and read <= plan.reads.get(j, set()) and written <= plan.writes.get(j, set())
                and len({slot_layout(name) for name in read | written}) == 1)
        out.append(SCRATCHPAD if held else DRAM)
    return out


def in_one_memory(node):
    """Whether the kernel of scheduler node `node` has every tensor it reads or writes in one memory, and there each it
    writes laid out as those of the same size it reads, whose place it could take; or no plan is made."""
    plan = _get_plan()
    j = plan and plan.index.get(node.get_name())
    if j is None:
        return True
    kernel, reads, writes = plan.placed.kernels[j], plan.reads.get(j, set()), plan.writes.get(j, set())
    if not reads and not writes:
        return True
    alike = all(slot_layout(r) == slot_layout(w) for w, size in kernel.writes.items() for r, n in kernel.reads.items()
                if n == size)
    return kernel.reads.keys() <= reads and kernel.writes.keys() <= writes and alike


def read_in_scratchpad(node):
    """The buffers the kernel of scheduler node `node` reads in the scratchpad, a mutated one by its own name."""
    plan = _get_plan()
    return plan.reads.get(plan.index.get(node.get_name()), set()) if plan else set()


def template_sides(node):
    """The Sides of the template of scheduler node `node`: of each input, itself or the loops fused into it, in the
    template's order, then of its output."""
    from torch._inductor.virtualized import V

    plan, real, hint = _get_plan(), V.graph.scheduler.mutation_real_name, V.graph.sizevars.optimization_hint
    j, nodes = plan.index[node.get_name()], node.get_nodes()
    kernel, held = plan.placed.kernels[j], plan.reads.get(j, set()) | plan.writes.get(j, set())
    at = next(i for i, sub in enumerate(nodes) if sub.is_template())

    def side(loops, of):
        made, ops, met, over = int(hint(V.graph.get_numel(of))), Counter(), {}, []
        for body, elements, _ in _loops(loops):
            for op, n in body.op_counts.items():
                ops[op] += n * elements / made
        for name, walk in _kernel_walks(node, loops):
            *rows, column = [step != 0 for n, step in walk.axes or () if n != 1] or [True]
            met[real.get(name, name), any(rows), column] = None
            if any(rows) and column:
                over.append(_has_rows_over_lanes(real.get(name, name), [step for n, step in walk.axes if n != 1]))
        ends = lambda names: [(V.graph.get_dtype(name).itemsize, name not in held, rows, column)
                              for name, rows, column in met if name in names]
        return Side(ops, ends(kernel.reads), ends(kernel.writes), any(over[:1]))

    def whole(node):
        """What reads or writes the tensor of `node` as it is, a bias maybe a row of it, and whether its rows lie over
        the lanes."""
        name, of = node.get_name(), real.get(node.get_name(), node.get_name())
        axes = [(n, int(hint(st))) for n, st in zip(node.get_layout().size, node.get_layout().stride)]
        *rows, column = [n == 1 or st != 0 for n, st in axes]
        return ([(V.graph.get_dtype(name).itemsize, of not in held, any(rows), column)],
                _has_rows_over_lanes(of, [st for n, st in axes if n != 1]))

    out, sides, group, inputs = [], {}, [], [x.get_name() for x in nodes[at].node.inputs]
    for sub in nodes[:at]:
        group.append(sub)
        for name in sub.get_buffer_names() & set(inputs):
            sides[name], group = side(group, name), []
    for x in nodes[at].node.inputs:
        reads, over = whole(x)
        out.append(sides.get(x.get_name()) or Side({}, reads, [], over))
    made = nodes[at].node
    behind = side(nodes[at + 1:], made.get_name())
    if real.get(made.get_name(), made.get_name()) in kernel.writes:
        writes, over = whole(made)
        behind = behind._replace(writes=writes + behind.writes, rows_over_lanes=over)
    return [*out, behind]


def _has_rows_over_lanes(name, steps):
    """Whether the slot of buffer `name`, a matrix whose axes step `steps` elements, the columns' last, has its rows
    over the lanes: of the two, the dimension over the lanes is as far a step as the rows' or as near a one as the
    columns'."""
    at = slot_layout(name)
    if at is None or len(steps) < 2:
        return False
    *_, row, column = steps
    return at.step >= row if row > column else at.step < column


def template_tiles(node):
    """(bytes an element, rows, columns, whether a view of a slot where whole) of the tiles the mm kernel of scheduler
    node `node` holds beside its sum, sides named m, n, k or 1: its inputs', or the reads' fused into one, each along
    what it is read along; and those of what is fused behind it or stored, if in DRAM or repeated along the rows."""
    from torch._inductor.virtualized import V

    plan, real = _get_plan(), V.graph.scheduler and V.graph.scheduler.mutation_real_name
    j = plan and plan.index.get(node.get_name())
    if j is None:
        return None
    kernel, held = plan.placed.kernels[j], plan.reads.get(j, set()) | plan.writes.get(j, set())
    nodes, tiles, accessed = node.get_nodes(), [], kernel.reads.keys() | kernel.writes.keys()
    at = next(i for i, sub in enumerate(nodes) if sub.is_template())
    size = lambda name: V.graph.get_dtype(name).itemsize

    def along(walk, sides):
        *rows, column = [step != 0 for n, step in walk.axes or () if n != 1] or [True]
        return sides[0] if any(rows or [column]) else "1", sides[1] if column else "1"

    for name, sides, made in _template_inputs(nodes, at):
        if made:
            reads = {(real.get(read, read), *along(walk, sides)) for read, walk in _kernel_walks(node, made)}
            tiles += [(size(read), *of, read in held and of == [*sides]) for read, *of in sorted(reads) if read in accessed]
        else:
            tiles.append((size(name), *sides, sides != "mn" and real.get(name, name) in held))
    behind = set()
    for name, walk in _kernel_walks(node, nodes[at + 1:]):
        rows, column = along(walk, "mn")
        if (name := real.get(name, name)) in accessed and (name not in held or column == "1"):
            behind.add((name, rows, column))
    out = real.get(nodes[at].node.get_name(), nodes[at].node.get_name())
    if out in accessed and out not in held:
        behind.add((out, "m", "n"))
    return tiles + [(size(name), rows, columns, False) for name, rows, columns in sorted(behind)]


def _template_inputs(nodes, at):
    """(name, the sides it runs along, the nodes that make it in the kernel) of each input of the mm template
    `nodes`[`at`]."""
    *bias, a, b = (x.get_name() for x in nodes[at].node.inputs)
    inputs, group = {a: "mk", b: "kn", **{x: "mn" for x in bias}}, []
    for sub in nodes[:at]:
        group.append(sub)
        if names := [name for name in inputs if name in sub.get_buffer_names()]:
            yield from ((name, inputs.pop(name), group) for name in names)
            group = []
    for name, sides in inputs.items():
        yield name, sides, []


def slot_layout(name):
    """The compiler's ScratchpadLayout of the slot of buffer `name`; None for one it lays out in no way, a tensor that
    is not dense."""
    return _layout_of(*slot_shape(name))


def slot_fields(name):
    """slot_shape as the fields of a kernel spec's tensor."""
    return dict(zip(("sizes", "strides", "laid_by"), slot_shape(name)))


def slot_shape(name):
    """The (sizes, strides, what lays it out) the slot of buffer `name` is laid out by: the tensor's, its rows with
    the padding Inductor gives them."""
    from torch._inductor.virtualized import V

    scheduler, layout = V.graph.scheduler, V.graph.get_buffer(name).get_layout()
    slots = _SLOTS.setdefault(scheduler, {})
    if name not in slots:
        real = scheduler.mutation_real_name
        slots[name] = *_with_padding(layout), ""
        if name not in V.graph.graph_inputs:
            walks = [walk for node in scheduler.nodes for b, walk in _kernel_walks(node) if real.get(b, b) == name]
            seen = lambda shape, turns: all(sees_slot(walk, at) and (turns or not _turns(walk, at))
                                            for at in [_layout_of(*shape)] for walk in walks)
            own, sources = slots[name][:2], [*map(slot_shape, _computed_from(name))]
            laid_by = "dot" if _is_a_product(name) or any(source[2] == "dot" for source in sources) else ""
            shapes = lambda of: [(*shape, by) for by in dict.fromkeys((laid_by, "")) for shape in of(*own)]
            tried = [] if any(map(_picks, walks)) else [([*_calls(name), *sources], True), (shapes(_slot_shapes), False)]
            slots[name] = next((shape for tries, turns in (*tried, (shapes(_merged), True)) for shape in tries
                                if seen(shape, turns)), slots[name])
    return slots[name]


def lane_loops(body):
    """The loops of the LoopBody `body` that walk a buffer's dimension over the lanes where that is not its last: merged
    with another, such a loop would leave the lanes to elements that lie in one."""
    from torch._inductor.loop_body import MemoryUsageType
    from torch._inductor.virtualized import V

    hint, loops = V.graph.sizevars.optimization_hint, []
    sizes = {v: int(hint(n)) for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns)}
    for kind in (MemoryUsageType.LOAD, MemoryUsageType.STORE):
        for entry in body.memory_usage[kind]:
            at = _layout_of(*_with_padding(V.graph.get_buffer(entry.buffer_name).get_layout()))
            if at is None or at.step == 1:
                continue
            steps = V.graph.sizevars.stride_vars(body.indexing_exprs[entry.index_name], list(sizes))
            loops += [v for (v, n), step in zip(sizes.items(), steps) if n == at.columns and step == at.step]
    return list(dict.fromkeys(loops))


def _computed_from(name):
    """The buffers of its size the kernels make that a loop which writes buffer `name` reads along the very axes it
    writes it by."""
    from torch._inductor.virtualized import V

    scheduler = V.graph.scheduler
    real = lambda walk: (scheduler.mutation_real_name.get(walk[0], walk[0]), walk[1])
    for node in (sub for group in scheduler.nodes for sub in group.get_nodes() if not sub.is_template()):
        if name not in {scheduler.mutation_real_name.get(dep.name, dep.name) for dep in node.read_writes.writes}:
            continue
        walks = [real(walk) for walk in _walks(node)]
        written = [walk.axes for buffer, walk in walks if buffer == name and walk.axes and not walk.offset]
        yield from (buffer for buffer, walk in walks if buffer != name and buffer not in V.graph.graph_inputs
                    and walk.axes in written and not walk.offset
                    and V.graph.get_buffer(buffer).get_numel() == V.graph.get_buffer(name).get_numel())


def _calls(name):
    """The slot_shape of buffer `name` in the dimensions of the template that made it to move a tensor to them
    (`moves`), and of each kernel that takes or makes it as XLA's custom calls do, one whose Triton function says
    `is_a_call`."""
    from torch._inductor.virtualized import V

    for group in V.graph.scheduler.nodes:
        for sub in group.get_nodes():
            if name in sub.get_buffer_names() and sub.is_template() and getattr(sub.node.make_kernel_render, "moves", False):
                yield *_with_padding(sub.node.get_layout()), ""
        for kernel in (sub.node for sub in group.get_nodes()):
            for buffer, walk in _argument_walks(kernel):
                if buffer == name and getattr(kernel.get_kernel_and_metadata()[0], "is_a_call", False):
                    yield *map(list, zip(*walk.axes)), "call"


def _is_a_product(name):
    """Whether a template of the graph, or the loops fused behind one, write buffer `name`."""
    from torch._inductor.virtualized import V

    real = V.graph.scheduler.mutation_real_name
    for group in V.graph.scheduler.nodes:
        nodes = list(group.get_nodes())
        at = next((i for i, sub in enumerate(nodes) if sub.is_template()), len(nodes))
        if any(real.get(dep.name, dep.name) == name for sub in nodes[at:] for dep in sub.read_writes.writes):
            return True
    return False


def _with_padding(layout):
    """The (sizes, strides) of a tensor's `layout`, its last dimension in memory running to where the next one steps."""
    from torch._inductor.virtualized import V

    hint = V.graph.sizevars.optimization_hint
    sizes, strides = ([int(hint(n)) for n in of] for of in (layout.size, layout.stride))
    dims = sorted((st, d) for d, (n, st) in enumerate(zip(sizes, strides)) if n != 1)
    if len(dims) > 1 and dims[0][0] == 1 and dims[1][0] > sizes[dims[0][1]]:
        sizes = [dims[1][0] if d == dims[0][1] else n for d, n in enumerate(sizes)]
    return sizes, strides


def _slot_shapes(sizes, strides):
    """The _merged shapes of a dense tensor with a dimension beside a last one of whole lane rounds, the longest first,
    as XLA lays the query [1, 28, 1024, 128]: a lane holds a head's tokens one after another."""
    from pytorchsim.backend import compiler_bridge

    last = min(((st, n) for n, st in zip(sizes, strides) if n != 1), default=(1, 1))
    if last[1] % compiler_bridge.target().vector_lanes:
        return []
    beside = lambda shape: [n for _, n in sorted((st, n) for n, st in zip(*shape) if n != 1)[1:2]]
    return sorted(filter(beside, _merged(sizes, strides)), key=beside, reverse=True)


def _merged(sizes, strides):
    """The (sizes, strides) of a dense tensor, then those with its last two dimensions merged, and so on to one."""
    yield sizes, strides
    dims = sorted(((st, n) for n, st in zip(sizes, strides) if n != 1), reverse=True)
    while len(dims) > 1 and dims[-2][0] == math.prod(dims[-1]):
        (_, outer), (stride, inner) = dims[-2:]
        dims[-2:] = [(stride, outer * inner)]
        yield [n for _, n in dims], [st for st, _ in dims]


def _layout_of(sizes, strides, laid_by=""):
    from pytorchsim.backend import compiler_bridge

    try:
        return compiler_bridge.compiler_contract("scratchpad").scratchpad_layout(
            sizes, strides, compiler_bridge.target().vector_lanes, laid_by)
    except ValueError:
        return None


def lane_dimension(sizes):
    """(elements, step) of the dimension a slot of a contiguous tensor of `sizes` has over the lanes."""
    at = _layout_of(sizes, [math.prod(sizes[d + 1:]) for d in range(len(sizes))])
    return at.columns, at.step


def sees_slot(walk, at, whole=False):
    """Whether the compiler takes the tile of `walk` from the slot laid out as `at`: a view of it, or, unless only a
    `whole` one will do, a load whose lanes it converts."""
    if at is None or walk.axes is None or walk.steady % (at.columns * at.step):
        return False
    if not at.in_memory_order:
        walk = _in_slot_order(walk, at)
        return walk is not None and is_view(walk.axes, walk.offset, at)
    return is_view(walk.axes, walk.offset, at) or not whole and _is_converted(walk, at)


def _in_slot_order(walk, at):
    """The part of `walk` its masks leave, by the numbers the slot `at` orders the tensor's elements by; None where it
    starts before the tensor or an axis leaves the dimension it starts in other than at its end."""
    axes = [part for size, step in _live_axes(walk) for part in at.at_dimensions(size, step)]
    offset = walk.offset + (walk.live[0] if walk.live else 0)
    if offset < 0 or any(step < 0 or at.element(step * (size - 1)) != at.element(step) * (size - 1)
                              for size, step in axes if size > 0):
        return None
    return Walk([(size, at.element(step)) for size, step in axes], at.element(offset))


def is_view(axes, offset, at):
    """Whether a kernel that walks `axes` [(size, elements a step)] of a tensor from element `offset` sees its slot,
    laid out as `at`, as it is: the last dimension walked from lane 0, one element a lane, by axes that step powers of
    two one after another or whole lane rounds, and past its end only where it is a power of two long."""
    walked = sorted((step, size) for size, step in axes if size != 1 and step != 0)
    across, reach = [(step, size) for step, size in walked if step % at.columns], 1
    if any(step < 0 or step > at.columns for step, _ in across) or not across and at.columns != 1 or offset < 0:
        return False
    for step, size in across:
        if step < reach or (reach == 1 or step % at.lanes) and (step != reach or step & (step - 1)):
            return False
        reach = step * size
    past = reach > at.columns
    return offset % at.columns % at.lanes == 0 and not (past and (offset % at.columns or at.columns & (at.columns - 1)))


def _live_axes(walk):
    """The axes [(size, elements a step)] of `walk`, the one over the elements as long as its masks leave it."""
    return [(min(size, walk.live[1] - walk.live[0]) if walk.live and step == 1 else size, step)
            for size, step in walk.axes]


def _picks(walk):
    """Whether an axis of `walk` picks a row of the tensor a step by an index."""
    return bool(walk.steady) and any(step == walk.steady and n > 1 for n, step in walk.axes or ())


def _turns(walk, at):
    """Whether an axis of `walk`, the part its masks leave, runs past the end of a row of the slot laid out as `at`."""
    if at.step != 1:
        walk = _in_slot_order(walk, at)
    return any(step % at.columns and step * size > at.columns for size, step in _live_axes(walk))


def _is_converted(walk, at):
    """Whether a load is of a tile that starts off lane 0, a view of the slot but for that, which the compiler carries
    across the lanes: its axis over the lanes no longer than they are and, masked, inside one row of the slot; each lane
    round it reads starts at lane 0 of the slot or of the tile."""
    lanes = max((size for size, step in walk.axes if step == 1), default=0)
    axes = walk.live and _live_axes(walk)
    if not axes or not 1 < lanes <= at.lanes or not is_view(axes, 0, at) or at.rows != 1 and any(
            step % at.columns and step % at.lanes for size, step in walk.axes if size != 1 and step != 1):
        return False
    low, high = walk.live
    row, column = divmod(walk.offset + low, at.columns)
    if row < 0 or column + high - low > at.columns:
        return False
    while low < high:
        lane = column % at.lanes
        if lane and low:
            return False
        width = min(at.lanes - lane, high - low)
        low, column = low + width, column + width
    return True


def cross_program_prefetch():
    """The graph input a kernel loads into the scratchpad before the graph's first, or None."""
    plan = _get_plan()
    return plan and plan.cross_program_prefetch


def copies_to_launch():
    """(the Copies of the graph being generated, the index of the kernel being generated); ((), None) for no kernel
    of the plan."""
    from torch._inductor.virtualized import V

    plan = _get_plan()
    at = plan and plan.index.get(V.graph.scheduler.current_node.get_name())
    return (plan.copies, at) if at is not None else ((), None)


def _get_plan():
    """The Plan of the graph being generated, made at its first kernel; None before."""
    from torch._inductor.virtualized import V

    scheduler = V.graph.scheduler
    if scheduler is None or scheduler.current_node is None:
        return None
    if scheduler not in _PLANS:
        _PLANS[scheduler] = _plan(scheduler)
    return _PLANS[scheduler]


def _plan(scheduler):
    """The logged Plan of the scheduler's final nodes (fused and reordered)."""
    from torch._inductor.scheduler import NopKernelSchedulerNode

    from pytorchsim.backend import compiler_bridge

    machine = _machine(compiler_bridge.target())
    nodes, kernels, unwritten = [], [], set()
    for node in scheduler.nodes:
        reads, writes = _accesses(node, reads=True), _accesses(node, reads=False)
        if isinstance(node, NopKernelSchedulerNode):
            unwritten.update(writes)
            continue
        reads = {name: size for name, size in reads.items() if name not in unwritten}
        unwritten.difference_update(writes)
        nodes.append(node)
        kernels.append(Kernel(node.get_name(), _compute_seconds(node, machine), reads, writes,
                              frozenset(_takes_in_dram(node, reads.keys() | writes.keys())), _slices(node, reads),
                              _kernel_attribute(node, "scoped_bytes", 0), _gathered(node)))
    values = _values(nodes, kernels)
    schedule = [k for node, kernel in zip(nodes, kernels) for k in (*_weight_copies(node), kernel)]
    plan = assign(schedule, values, machine, _copy_bytes(nodes, values))
    _log(plan)
    return plan


def _machine(target):
    """The Machine `target` states, less the 16 chunks, a register of every lane each, libtpu's OverlayReservedVmemBytes
    keeps for v6e. A matrix unit takes, a cycle, tpu_mxu_registers rows times the format's tpu_mxu_macs_per_pe, of
    registers x lanes elements each, into as many results: a multiply and an add each."""
    lanes, clock, mxu = target.vector_lanes, target.core_freq_mhz * 1e6, target.cp
    registers = mxu.get("tpu_mxu_registers", 0)
    macs = (registers * lanes) ** 2 * registers * mxu.get("tpu_mxu_macs_per_pe", {}).get("bf16", 0)
    vector = lanes * target.vlen_bits // 32
    capacity = (target.spad_size - OVERLAY_ROWS * target.vlen_bits // 8) * lanes
    return Machine(capacity, target.spad_scoped * lanes, config.machine_dram_bandwidth(),
                   max(2 * macs * mxu.get("tpu_mxu_units", 1), vector) * clock, vector * clock, clock)


def _takes_in_dram(node, names):
    """Those of the buffers `names` that `node` takes in DRAM alone: all, where it is on no npu or one of several cores,
    or holds a convolution's or a pool's template of an image not folded, whose tile starts before it at a border; a
    hand-written kernel's but those it says it takes from their slots (_taken_from_slots); a tensor no slot holds (not
    dense); the result of an op the v6e runs off the TensorCore, which it leaves in HBM (_from_sparse_core); one it
    accesses in a way the compiler does not take from its slot (sees_slot), an input by a load it converts too: one is
    prefetched for the kernels that see it as it is; one it makes out of other lanes' elements (_moves_over_lanes); and
    one it stores rows of by an index, for which the kernel holds a copy of it, that is as large as a kernel's own
    scratchpad."""
    from torch._inductor.runtime.hints import DeviceProperties
    from torch._inductor.virtualized import V

    from pytorchsim.backend import compiler_bridge

    device, real = node.get_device(), V.graph.scheduler.mutation_real_name
    if (device is None or device.type != "npu" or DeviceProperties.create(device).multi_processor_count > 1
            or any(sub.is_template() and all(len(x.get_layout().size) == 4 for x in (sub.node, sub.node.inputs[0]))
                   for sub in node.get_nodes())):
        return set(names)
    if node.is_extern():
        return set(names) - _taken_from_slots(node.node)
    out = set()
    for name in names:
        buffer = V.graph.try_get_buffer(name)
        if getattr(buffer, "layout", None) is None or slot_layout(name) is None:
            out.add(name)
    for sub in node.get_nodes():
        if _from_sparse_core(sub):
            out |= names & {real.get(name, name) for name in sub.get_buffer_names()}
    scoped = _machine(compiler_bridge.target()).scoped
    stored = {real.get(dep.name, dep.name) for dep in node.read_writes.writes}
    for name, walk in _kernel_walks(node):
        name = real.get(name, name)
        if name not in names or name in out:
            continue
        size = int(V.graph.sizevars.optimization_hint(V.graph.get_numel(name))) * V.graph.get_dtype(name).itemsize
        whole = name in V.graph.graph_inputs
        if not sees_slot(walk, slot_layout(name), whole=whole) or name in stored and _picks(walk) and size >= scoped:
            out.add(name)
    for sub in node.get_nodes():
        made = real.get(sub.get_name(), sub.get_name())
        if made in names and made not in out and not sub.is_template() and _moves_over_lanes(sub, slot_layout(made)):
            out.add(made)
    return out


def _moves_over_lanes(node, at):
    """Whether one scheduler node fills lanes of its result's slot, laid out as `at`, with elements it loads for others:
    a load repeats along some of the axes that number the lanes and steps along the rest."""
    walks = [(name, [(n, step) for n, step in walk.axes]) for name, walk in _walks(node) if walk.axes]
    for written in (axes for name, axes in walks if name == node.get_name()):
        over = [d for d, (n, step) in enumerate(written) if n != 1 and 0 < at.element(step) < at.lanes]
        for name, axes in walks:
            if name != node.get_name() and [n for n, _ in axes] == [n for n, _ in written]:
                steps = [axes[d][1] != 0 for d in over]
                if any(steps) and not all(steps):
                    return True
    return False


def _kernel_walks(node, nodes=None):
    """(buffer, Walk) of each access of a kernel, or of its `nodes`: their _walks, the loops of one fused into a
    template by the axes the template's tile runs along, and by the parts of them a loop there is of: its output's
    behind it, and before it those of the input made there."""
    from torch._inductor.virtualized import V

    from pytorchsim.backend import compiler_bridge

    hint, members = V.graph.sizevars.optimization_hint, list(node.get_nodes())
    at = next((i for i, sub in enumerate(members) if sub.is_template()), None)
    own = _loop_axes(members) if at is None else []

    def tile_of(sub):
        if at is None:
            return own
        x = next((x for later in members[members.index(sub):at] for x in members[at].node.inputs
                  if x.get_name() in later.get_buffer_names()), members[at].node)
        return [n for size in x.get_layout().size if (n := int(hint(size))) != 1]

    for sub in members if nodes is None else nodes:
        tile = tile_of(sub)
        for name, walk in _walks(sub):
            loops = [(n, step) for n, step in walk.axes or () if n != 1]
            if len(tile) > 1 and not sub.is_template():
                axes = _along(tile, loops)
                if at is not None and _leaves_a_run(tile, axes, compiler_bridge.target().vector_lanes):
                    walk = Walk(None)
                elif axes != loops:
                    walk = walk._replace(axes=axes, live=walk.live and (0, axes[-1][0]))
            yield name, walk


def _loop_axes(nodes):
    """The lengths of the axes a kernel of the loops `nodes` walks, outermost first: the loops of the one with the most,
    once merged, which the others' are divided by."""
    from torch._inductor.loop_body import LoopBody
    from torch._inductor.virtualized import V

    hint = V.graph.sizevars.optimization_hint
    bodies = [body.merge_loops() for sub in nodes if isinstance(body := getattr(sub, "_body", None), LoopBody)]
    ranges = [[n for sizes in body.sizes for n in sizes] for body in bodies]
    return max(([n for size in sizes if (n := int(hint(size))) != 1] for sizes in ranges), key=len, default=[])


def _along(tile, loops):
    """`loops` [(size, elements a step)], outermost first, with each that runs over several of the axes `tile`, sizes of
    the same elements, cut where one ends; as they are where they do not run along them."""
    axes, left = [], list(tile)
    if math.prod(n for n, _ in loops) != math.prod(tile):
        return loops
    for n, step in reversed(loops):
        while n > 1:
            size = min(n, left[-1])
            if n % size or left[-1] % size:
                return loops
            axes.insert(0, (size, step))
            n, step, left[-1] = n // size, step * size, left[-1] // size
            if left[-1] == 1:
                left.pop()
    return axes


def _leaves_a_run(tile, axes, lanes):
    """Whether an axis of `tile`, which `axes` run along (_along), goes on elsewhere behind a run of elements longer
    than a lane round: its lane tiles then lie at no one distance in the slot."""
    inner = list(reversed(axes))
    for size in reversed(tile):
        part = []
        while inner and math.prod(n for n, _ in part) < size:
            part.append(inner.pop(0))
        run = 1
        for n, step in part:
            if step != run and part[0][1] == 1:
                if run > lanes:
                    return True
                break
            run *= n
    return False


def _slices(node, names):
    """Kernel.slices of `node` for those of the buffers `names` it reads parts of alone, by its _kernel_walks."""
    from torch._inductor.virtualized import V

    hint, real = V.graph.sizevars.optimization_hint, V.graph.scheduler.mutation_real_name
    out, whole = {}, set()
    for name, walk in _kernel_walks(node):
        name = real.get(name, name)
        if name not in names:
            continue
        steps = [(step, n) for n, step in walk.axes or () if n != 1 and step != 0]
        elements = math.prod(n for _, n in steps)
        if walk.axes is None or walk.steady or elements >= int(hint(V.graph.get_numel(name))):
            whole.add(name)
        else:
            out.setdefault(name, []).append((walk.offset, elements, steps != sorted(steps, reverse=True)))
    return {name: parts for name, parts in out.items() if name not in whole}


def _kernel_attribute(node, attribute, default):
    """What the Triton function of a hand-written kernel's `node` states as `attribute`; `default` for any other
    node."""
    from torch._inductor import ir

    if not isinstance(node.node, ir.UserDefinedTritonKernel):
        return default
    return getattr(node.node.get_kernel_and_metadata()[0], attribute, default)


def _weight_copies(node):
    """The copies the v6e's program has before `node` and ours does not run, a Kernel each for the plan's times: of the
    arguments its Triton function's `copied_args` names, which XLA lays out anew in DRAM."""
    from torch._inductor.virtualized import V

    out = []
    for param in _kernel_attribute(node, "copied_args", ()):
        name = node.node.kwargs[param].get_name()
        size = int(V.graph.sizevars.optimization_hint(V.graph.get_numel(name))) * V.graph.get_dtype(name).itemsize
        out.append(Kernel(f"copy of {name}", 0.0, {"": size}, {"": size}))
    return out


def _taken_from_slots(kernel):
    """The buffers the hand-written `kernel` takes from their slots, by its _argument_walks."""
    return {name for name, walk in _argument_walks(kernel)
            if walk.offset == 0 and sees_slot(walk, slot_layout(name), whole=True)}


def _argument_walks(kernel):
    """(buffer, Walk) of each argument the hand-written `kernel` may take from its slot, those its Triton function's
    `scratchpad_args` names: walked by its own sizes, as a template's are."""
    from torch._inductor import ir
    from torch._inductor.virtualized import V

    if not isinstance(kernel, ir.UserDefinedTritonKernel):
        return
    hint, real = V.graph.sizevars.optimization_hint, V.graph.scheduler.mutation_real_name
    for param in getattr(kernel.get_kernel_and_metadata()[0], "scratchpad_args", ()):
        layout, name = kernel.kwargs[param].get_layout(), kernel.kwargs[param].get_name()
        yield real.get(name, name), Walk([(int(hint(n)), int(hint(st))) for n, st in zip(layout.size, layout.stride)],
                                         int(hint(layout.offset)))


def _from_sparse_core(node):
    """Whether one scheduler node computes an aten op of SPARSE_CORE_OPS, those seen to run on the v6e's SparseCores
    (histc: libtpu makes its scatter scatter_offload_async, operands and result in HBM), by the op each of its FX nodes
    was decomposed from."""
    import torch

    origins = node.node.get_origins() if node.node is not None else ()
    ops = (origin.meta.get("original_aten") for origin in origins)
    return any(isinstance(op, torch._ops.OpOverload) and op._opname in SPARSE_CORE_OPS for op in ops)


def _walks(node, merged=False):
    """(buffer, Walk) of each access of one scheduler node: a template's inputs and output by their layouts, a
    hand-written kernel's by its _argument_walks, a loop's by its indices."""
    from torch._inductor.loop_body import LoopBody, MemoryUsageType
    from torch._inductor.virtualized import V

    hint = V.graph.sizevars.optimization_hint
    if node.is_template():
        render = node.node.make_kernel_render
        for x in (*node.node.inputs, node.node):
            if x is not node.node and getattr(render, "reads_runs", False):
                yield x.get_name(), Walk(None)
                continue
            layout = x.get_layout()
            yield x.get_name(), Walk([(int(hint(n)), int(hint(st))) for n, st in zip(layout.size, layout.stride)],
                                     int(hint(layout.offset)))
        return
    body = getattr(node, "_body", None)
    if not isinstance(body, LoopBody):
        real, stated = V.graph.scheduler.mutation_real_name, list(_argument_walks(node.node))
        deps = {real.get(dep.name, dep.name) for dep in (*node.read_writes.reads, *node.read_writes.writes)}
        yield from stated
        yield from ((name, Walk(None)) for name in sorted(deps - {name for name, _ in stated}))
        return
    body = body.merge_loops() if merged else body
    sizes = {v: int(hint(n)) for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns)}
    for kind, entries in body.memory_usage.items():
        for entry in (e for e in entries if e.buffer_name is not None):
            bounds = _mask_bounds(body, entry.index_name) if kind is MemoryUsageType.LOAD else None
            yield entry.buffer_name, _steps(body, body.indexing_exprs[entry.index_name], sizes, bounds)


def _steps(body, index, sizes, bounds):
    """The Walk of `index` over the loops `sizes` {variable: size}, `bounds` {variable: (low, high)} the masks of a load
    and None for a store. One that starts before the tensor, as a later part of a concatenation is read, starts at the
    first row its masks leave."""
    from torch.utils._sympy.functions import Identity

    index, loops = _strip_mine(sympy.sympify(index).replace(Identity, lambda x: x), sizes)
    if bounds and not bounds.keys() <= loops.keys():
        return Walk(None)
    index = sympy.expand(index)
    axes, rest, live, steady = [], index, None, 0
    for v, n in loops.items():
        step = index.coeff(v)
        if not step.is_Integer:
            return Walk(None)
        axes.append((n, int(step)))
        rest -= step * v
        if bounds is not None and step == 1 and n != 1:
            low, high = bounds.get(v, (0, n))
            live = max(low, 0), min(high, n)
    for symbol in sorted(rest.free_symbols, key=str):
        step = rest.coeff(symbol)
        if not step.is_Integer:
            return Walk(None)
        if not is_steady(body, symbol, sizes):
            picking = _picking_axes(body, symbol, sizes, axes, int(step))
            if not picking:
                return Walk(None)
            axes = [(n, int(step) if d in picking else by) for d, (n, by) in enumerate(axes)]
        steady = math.gcd(steady, int(step))
        rest -= step * symbol
    rest = sympy.expand(rest)
    if not rest.is_Integer:
        return Walk(None)
    offset = int(rest)
    for d, (v, (n, step)) in enumerate(zip(loops, axes)):
        low = max((bounds or {}).get(v, (0, n))[0], 0)
        if offset < 0 and step > 1 and low < n:
            axes[d], offset = (n - low, step), offset + low * step
    return Walk(axes, offset, steady, live)


def _picking_axes(body, symbol, sizes, axes, step):
    """The places in `axes`, those of the loops `sizes`, of the loops whose positions pick the indirect index `symbol`,
    which picks whole rows of `step` elements, the axes of lesser steps walk; none where it does not."""
    made = next((n for n in body.root_block.graph.nodes if n.op == "call_module" and n.target == f"set_{symbol}"), None)
    todo, seen, chosen = list(made.all_input_nodes) if made is not None else [], set(), set()
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        if n.op == "call_module" and n.target != "get_index":
            return set()
        if n.op == "call_module":
            chosen |= body.indexing_exprs[n.args[0]].free_symbols
        todo += n.all_input_nodes
    at = {d for d, v in enumerate(sizes) if v in chosen}
    if len(axes) != len(sizes) or not chosen <= sizes.keys() or any(axes[d][1] != 0 for d in at):
        return set()
    row = sorted((st, n) for d, (n, st) in enumerate(axes) if d not in at and n != 1 and st < step)
    whole = step > 1 and all(st == math.prod(n for _, n in row[:d]) for d, (st, _) in enumerate(row))
    return at if whole and math.prod(n for _, n in row) == step else set()


def copies_to_other_lanes(node):
    """Whether all the scheduler node `node` does is write one whole buffer again, where the slots of the two have other
    dimensions over the lanes."""
    from torch._inductor.loop_body import LoopBody, MemoryUsageType
    from torch._inductor.virtualized import V

    body = getattr(node, "_body", None)
    if node.is_template() or not isinstance(body, LoopBody):
        return False
    loads, stores = (body.memory_usage[kind] for kind in (MemoryUsageType.LOAD, MemoryUsageType.STORE))
    if not (len(loads) == len(stores) == 1 and FREE_OPS.issuperset(body.op_counts)):
        return False
    source, target = ((*_with_padding(V.graph.get_buffer(e[0].buffer_name).get_layout()),) for e in (loads, stores))
    held = [_layout_of(*shape) for shape in (source, target)]
    return math.prod(source[0]) == math.prod(target[0]) and None not in held and len(
        {(at.columns, at.step) for at in held}) > 1


def transposes(body):
    """Whether all the loops of `body` do is store the elements of one buffer in another order of the axes."""
    from torch._inductor.loop_body import MemoryUsageType

    loads, stores = (body.memory_usage[kind] for kind in (MemoryUsageType.LOAD, MemoryUsageType.STORE))
    if not (len(loads) == len(stores) == 1 and FREE_OPS.issuperset(body.op_counts)):
        return False
    sizes = {v: n for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns)}
    if not all(sympy.sympify(n).is_Integer for n in sizes.values()):
        return False
    pair = sympy.Tuple(*(body.indexing_exprs[e[0].index_name] for e in (loads, stores)))
    pair, loops = _strip_mine(pair, {v: int(n) for v, n in sizes.items()})
    steps = [[index.coeff(v) for v, n in loops.items() if n != 1] for index in map(sympy.expand, pair)]
    if not all(step.is_Integer and step > 0 for walk in steps for step in walk):
        return False
    read, written = (sorted(range(len(walk)), key=walk.__getitem__) for walk in steps)
    return read != written


def _strip_mine(index, sizes):
    """`index` over the loops `sizes` with each it takes a quotient or a remainder of cut into those that count them, as
    Inductor's kernels cut it: 16 by 2 for a loop of 32 whose position is halved. (index, their sizes)."""
    from torch._inductor.ir import ModularIndexing
    from torch.utils._sympy.functions import FloorDiv

    loops = {}
    for v, n in sizes.items():
        spans = {t: (t.args[1], t.args[1] * t.args[2] if isinstance(t, ModularIndexing) else sympy.oo)
                 for t in index.atoms(FloorDiv, ModularIndexing) if t.args[0] == v}
        cuts = sorted({1, n, *(end for span in spans.values() for end in span if end < n)})
        if len(cuts) < 3 or any(high % low for low, high in zip(cuts, cuts[1:])):
            loops[v] = n
            continue
        parts = {low: sympy.Symbol(f"{v}_{low}", integer=True) for low in cuts[:-1]}
        loops.update((parts[low], int(high // low)) for low, high in zip(cuts, cuts[1:]))
        index = index.xreplace({t: sum(part * (step // low) for step, part in parts.items() if low <= step < end)
                                for t, (low, end) in spans.items()})
        index = index.xreplace({v: sum(part * step for step, part in parts.items())})
    return index, loops


def _mask_bounds(body, index_name):
    """{loop variable: (low, high)} of the constants `ops.masked` compares it with around the one block of the loop body
    that computes index `index_name`; {} where one block does so outside a mask."""
    blocks = [body.root_block, *body.subblocks.values()]
    names = [None, *body.subblocks]
    users = [name for name, block in zip(names, blocks) if any(
        n.target == "get_index" and n.args == (index_name,) for n in block.graph.nodes)]
    if len(users) != 1 or users[0] is None:
        return {}
    call = next((n for block in blocks for n in block.graph.nodes if n.target == users[0]), None)
    bounds, todo = {}, [call.args[0]] if call is not None and users[0].startswith("masked_subblock") else []
    while todo:
        n = todo.pop()
        if n.target == "and_":
            todo += n.args[1:]
        elif n.target in ("lt", "ge"):
            var, limit = n.args[1:]
            var = var.args[1] if var.target == "index_expr" else var
            if var.target != "get_index" or limit.target != "constant":
                continue
            low, high = bounds.get(v := body.indexing_exprs[var.args[0]], (-math.inf, math.inf))
            bounds[v] = (low, min(high, limit.args[1])) if n.target == "lt" else (max(low, limit.args[1]), high)
    return bounds


def is_steady(body, symbol, sizes):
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
        if n.op == "call_module" and body.indexing_exprs[n.args[0]].free_symbols & (sizes.keys() | set(body.indirect_vars)):
            return False
        todo += n.all_input_nodes
    return True


def loops_over_lanes(node, plan, lengths, lanes):
    """Whether blocks `plan` {axis: block} of the kernel axes `lengths` walk the dimension over the lanes of every
    tensor `node` has in the scratchpad from lane 0 at each step: whole, or by whole lane rounds."""
    from torch._inductor.virtualized import V

    assigned = _get_plan()
    j = assigned and assigned.index.get(node.get_name())
    if j is None:
        return True
    held, real = assigned.reads.get(j, set()) | assigned.writes.get(j, set()), V.graph.scheduler.mutation_real_name
    axes = [p for p, n in lengths.items() if n != 1]
    for sub in node.get_nodes():
        for name, walk in (*_walks(sub), *_walks(sub, merged=True)):
            name = real.get(name, name)
            loops = [(n, step) for n, step in walk.axes or () if n != 1]
            if name not in held or [n for n, _ in loops] != [lengths[p] for p in axes]:
                continue
            at = slot_layout(name)
            if any(at.element(start) % at.columns % lanes for p, (n, step) in zip(axes, loops)
                   for start in range(0, n * abs(step), plan[p] * abs(step) or 1)):
                return False
    return True


def readers(names):
    """How each kernel of the graph that reads the buffers `names`, one tensor, walks it: [{"loops": [[size, elements
    a step]], "reduced": the same of those it folds}], longest step first, a loop as long as the load's masks leave
    it; one that is no such step (a reshape's, of two dimensions that do not lie in a row) is left out."""
    from torch._inductor.virtualized import V

    scheduler, out = V.graph.scheduler, []
    if scheduler is None or scheduler.current_node is None:
        return out
    real = scheduler.mutation_real_name
    names = {real.get(name, name) for name in names}
    for node in scheduler.nodes:
        for sub in node.get_nodes():
            out += [walked for name, walked in _loop_steps(sub) if real.get(name, name) in names]
    return out + [{"loops": [], "reduced": [], "lanes": step} for step in sorted(_lane_steps(names, scheduler.nodes))]


def _lane_steps(names, nodes):
    """The steps, in the buffers `names`, of the dimension a hand-written kernel of `nodes` takes over the lanes: the
    last of the tensor it is handed, as XLA lays a custom call's operands. A buffer read whole for each element of one
    computed from it has the step its loop has there; a slice, a mask, a fold or a store at an index ends the way."""
    from torch._inductor import ir
    from torch._inductor.loop_body import LoopBody, MemoryUsageType
    from torch._inductor.virtualized import V
    from torch.utils._sympy.functions import Identity

    hint, real = V.graph.sizevars.optimization_hint, V.graph.scheduler.mutation_real_name
    subs, seen = [sub for node in nodes for sub in node.get_nodes()], {}

    def steps(body, entry):
        """{loop variable: elements a step} of an access, None unless each loop takes such a step, whole."""
        index = sympy.expand(sympy.sympify(body.indexing_exprs[entry.index_name]).replace(Identity, lambda x: x))
        variables, bounds = body.vars[0], _mask_bounds(body, entry.index_name)
        found = {v: index.coeff(v) for v in variables}
        if bounds or index.subs({v: 0 for v in variables}) != 0 or any(
                not step.is_Integer or v in (index - step * v).free_symbols for v, step in found.items()):
            return None
        return {v: int(step) for v, step in found.items()}

    def asked(names):
        if names in seen:
            return seen[names]
        out = seen[names] = set()
        for sub in subs:
            if isinstance(sub.node, ir.UserDefinedTritonKernel):
                written = {dep.name for dep in sub.node.arg_accesses.read_writes.writes}
                for param, arg in sub.node.kernel_args.items():
                    if isinstance(arg, ir.IRNode) and param not in written and real.get(
                            arg.get_name(), arg.get_name()) in names:
                        last = list(zip(arg.get_layout().size, arg.get_layout().stride))[-1:]
                        out |= {int(hint(step)) for n, step in last if int(hint(n)) > 1}
            body = getattr(sub, "_body", None)
            if not isinstance(body, LoopBody) or any(int(hint(n)) != 1 for n in body.sizes[1]):
                continue
            size = math.prod(int(hint(n)) for n in body.sizes[0])
            for load in body.memory_usage[MemoryUsageType.LOAD]:
                if real.get(load.buffer_name, load.buffer_name) not in names or int(
                        hint(V.graph.get_numel(load.buffer_name))) != size or (read := steps(body, load)) is None:
                    continue
                for store in body.memory_usage[MemoryUsageType.STORE]:
                    if (stored := steps(body, store)) is None:
                        continue
                    lanes = asked(frozenset({real.get(store.buffer_name, store.buffer_name)}))
                    out |= {read[v] for v, step in stored.items() if step in lanes}
        return out

    return asked(frozenset(names))


def _loop_steps(node):
    """(buffer, readers' entry) of each load of a scheduler node: by its loop body's indices, or a template's
    layouts."""
    from torch._inductor.loop_body import LoopBody, MemoryUsageType
    from torch._inductor.virtualized import V
    from torch.utils._sympy.functions import Identity

    hint = V.graph.sizevars.optimization_hint
    ordered = lambda steps: sorted(([n, step] for n, step in steps if n != 1 and step), key=lambda x: -abs(x[1]))
    if node.is_template():
        for x in node.node.inputs:
            layout = x.get_layout()
            steps = [(int(hint(n)), int(hint(step))) for n, step in zip(layout.size, layout.stride)]
            yield x.get_name(), {"loops": ordered(steps), "reduced": []}
        return
    body = getattr(node, "_body", None)
    for entry in body.memory_usage[MemoryUsageType.LOAD] if isinstance(body, LoopBody) else ():
        index = sympy.expand(sympy.sympify(body.indexing_exprs[entry.index_name]).replace(Identity, lambda x: x))
        bounds, loops, reduced = _mask_bounds(body, entry.index_name), [], []
        for steps, variables, sizes in zip((loops, reduced), body.vars, body.sizes):
            for v, n in zip(variables, sizes):
                step, n = index.coeff(v), int(hint(n))
                if step.is_Integer and v not in (index - step * v).free_symbols:
                    low, high = bounds.get(v, (0, n))
                    steps.append((min(high, n) - max(low, 0), int(step)))
        yield entry.buffer_name, {"loops": ordered(loops), "reduced": ordered(reduced)}


def _accesses(node, reads):
    """{buffer: bytes} `node` reads (or writes), upstream's count: a fused node's accesses together, at most the
    buffer and none of one that stays inside it, by whatever axes the loops that read it walk it; a template reads its
    inputs whole. A mutated buffer goes by its own name; a dependence that only orders is no access."""
    from torch._inductor.dependencies import WeakDep
    from torch._inductor.virtualized import V

    kinds = {"include_reads": reads, "include_writes": not reads}
    parts = Counter()
    for sub in node.get_nodes():
        parts.update(sub.get_read_write_buffer_accesses(**kinds))
    whole = node.get_read_write_buffer_accesses(**kinds)
    for sub in node.get_nodes() if reads else ():
        for x in sub.node.inputs if sub.is_template() else ():
            if x.get_name() in node.get_buffer_names():
                continue
            size = V.graph.sizevars.optimization_hint(V.graph.get_numel(x.get_name()), fallback=0)
            whole[x.get_name()] = parts[x.get_name()] = int(size) * x.get_dtype().itemsize
    out, made = {}, node.get_buffer_names() if reads else ()
    for dep in node.read_writes.reads if reads else node.read_writes.writes:
        if not isinstance(dep, WeakDep) and dep.name not in made and (dep.name in whole or not whole):
            name = V.graph.scheduler.mutation_real_name.get(dep.name, dep.name)
            out[name] = max(out.get(name, 0), min(whole.get(dep.name, 0), parts[dep.name]))
    return out


def _loops(nodes):
    """(loop body, elements it runs over, elements it leaves) of each loop nest of the scheduler nodes `nodes`."""
    from torch._inductor.loop_body import LoopBody
    from torch._inductor.scheduler import SchedulerNode
    from torch._inductor.utils import sympy_product
    from torch._inductor.virtualized import V

    for sub in nodes:
        if isinstance(sub, SchedulerNode) and isinstance(sub._body, LoopBody):
            kept, reduced = (V.graph.sizevars.optimization_hint(sympy_product(r), fallback=1) for r in sub.get_ranges())
            yield sub._body, int(kept * reduced), int(kept)


def _compute_seconds(node, machine):
    """The node's operations at the machine's peak rates, one cycle at least: each arithmetic op of a loop once per
    element (a reduction once per element it folds in), and upstream's flop count of a template or an extern call, from
    the ops a user kernel was lowered from, but of a template that only `moves` the input of the one that computes."""
    from torch._inductor.fx_utils import count_flops_fx

    flops, transcendentals = 0, 0
    for body, elements, kept in _loops(node.get_nodes()):
        transcendentals += elements * sum(n for op, n in body.op_counts.items() if op in TRANSCENDENTAL_OPS)
        flops += elements * sum(n for op, n in body.op_counts.items() if op not in FREE_OPS | TRANSCENDENTAL_OPS)
        flops += (elements - kept) * body.op_counts["store_reduction"]
    for sub in node.get_nodes():
        if (sub.is_template() or sub.is_extern()) and not getattr(
                getattr(sub.node, "make_kernel_render", None), "moves", False):
            flops += sub.estimate_flops() or sum(count_flops_fx(origin) or 0 for origin in sub.node.origins)
    return max(1 / machine.clock, flops / machine.flops, transcendentals / machine.transcendentals)


def _values(nodes, kernels):
    """The Value of every npu tensor the kernels touch."""
    from torch._inductor import ir
    from torch._inductor.utils import sympy_product
    from torch._inductor.virtualized import V

    from pytorchsim.backend import compiler_bridge

    scratchpad, target = compiler_bridge.compiler_contract("scratchpad"), compiler_bridge.target()
    hint, real = V.graph.sizevars.optimization_hint, V.graph.scheduler.mutation_real_name
    returned = {real.get(name, name) for name in V.graph.get_output_names()}
    values = []
    for name in dict.fromkeys(name for k in kernels for name in (*k.reads, *k.writes)):
        buffer = V.graph.try_get_buffer(name)
        layout = getattr(buffer, "layout", None)
        if not isinstance(layout, ir.Layout) or layout.device.type != "npu":
            continue
        span, itemsize = int(hint(layout.storage_size())), layout.dtype.itemsize
        axes = [(int(hint(stride)), int(hint(size))) for stride, size in zip(layout.stride, layout.size)]
        written = any(name in k.writes for k in kernels)
        is_input = name in V.graph.graph_inputs or not written
        at = slot_layout(name)
        values.append(Value(
            name, span * itemsize,
            scratchpad.argument_lane_bytes(target, elem_bytes=itemsize, **slot_fields(name)) * target.vector_lanes
            if at else span * itemsize,
            1 if at and at.step != 1 else max((axis for axis in axes if axis[1] > 1), default=(1, 1))[1], is_input, name in returned,
            name in V.graph.graph_inputs and name not in returned and not written and _is_weight(name, nodes),
            int(hint(sympy_product(layout.size))) <= 1))
    return values


def _is_weight(name, nodes):
    """Whether every reader of `name` is a contraction template of more than one row that takes it as a factor (addmm's
    bias comes first), as XLA's LooksLikeAnActivation leaves it: the v6e has a product of one row as a reduction."""
    from torch._inductor.virtualized import V

    readers = [sub for node in nodes for sub in node.get_nodes() if any(d.name == name for d in sub.read_writes.reads)]
    return bool(readers) and all(
        sub.is_template() and name in [x.get_name() for x in sub.node.inputs[-2:]]
        and name not in [x.get_name() for x in sub.node.inputs[:-2]]
        and V.graph.sizevars.optimization_hint(sub.node.get_layout().size[-2]) > 1 for sub in readers)


def _gathered(node):
    """The bytes of the largest result a loop of `node` loads by an index that differs over its iterations."""
    from torch._inductor.loop_body import LoopBody, MemoryUsageType
    from torch._inductor.virtualized import V

    out = 0
    for sub in node.get_nodes():
        body = getattr(sub, "_body", None)
        if not isinstance(body, LoopBody):
            continue
        loops = {v: n for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns)}
        found = {symbol for entry in body.memory_usage[MemoryUsageType.LOAD]
                 for symbol in body.indexing_exprs[entry.index_name].free_symbols & set(body.indirect_vars)}
        if any(not is_steady(body, symbol, loops) for symbol in found):
            layout = sub.node.get_layout()
            out = max(out, int(V.graph.sizevars.optimization_hint(layout.storage_size())) * layout.dtype.itemsize)
    return out


def _copy_bytes(nodes, values):
    """The one size every copy is timed at: the median of the graph's values over 1 MiB, those inside its kernels
    included (what a kernel reads, and each op of a loop at its dtype but a to_dtype to the dtype its operand has), at
    most the largest value between kernels."""
    import torch
    from torch._inductor.codegen.common import DataTypePropagation, OptimizationContext

    between = {v.name: v.bytes for v in values}
    sizes = list(between.values())
    for node in nodes:
        for sub in node.get_nodes():
            sizes += [between[name] for name in _accesses(sub, reads=True) if name in between]
        for body, elements, _ in _loops(node.get_nodes()):
            DataTypePropagation.propagate_loopbody(body)
            made = {n: n.meta[OptimizationContext.key].dtype for n in body.get_nodes()
                    if OptimizationContext.key in n.meta}
            dtypes = [made[n] for n in made if n.op == "call_method" and n.target not in FREE_OPS
                      and not (n.target == "to_dtype" and made.get(n.args[1]) == made[n])]
            sizes += [elements * dtype.itemsize for dtype in dtypes if isinstance(dtype, torch.dtype)]
    counted = [size for size in sizes if size > Options().counted_from]
    return min(statistics.median_high(counted), max(between.values())) if counted else None


def _stays(done, name):
    """The allocations of `name`, in words."""
    mib, said = 1 / MIB, []
    for a in done.allocations[name]:
        where = f"@{a.offset * mib:.3f}" if a.space == SPAD else ""
        after = "before the graph" if a.after is None else a.after
        moved = "" if a.before is None else f" copied {after}->{a.before}"
        cut = f" in {len(a.pieces)}" if a.kind == "slices" else ""
        again = "" if a.again is None else f", again after {a.again}"
        said.append(f"{a.kind} {a.space}{where} {a.start}..{a.end}{moved}{cut}{again}")
    return "; ".join(said)


def _log(plan):
    """Log the machine, each kernel's estimate and what it finds and leaves on chip, each value's stays, and each use of
    an input with its time test."""
    done, us, mib = plan.placed, 1e6, 1 / MIB
    machine, dram = done.machine, done.machine.dram
    copy = (done.copy_bytes or 0) / dram * us
    logger.info("[msa] scratchpad %.2f MiB, kernels' own %.2f, budget %.2f; DRAM %.1f GB/s, %.1f TFLOP/s, %.3f T "
                "transcendentals/s; copy size %.2f MiB = %.2f us, preferred %.2f, longest %.1f",
                machine.capacity * mib, machine.scoped * mib, machine.budget * mib, dram / 1e9, machine.flops / 1e12,
                machine.transcendentals / 1e12, (done.copy_bytes or 0) * mib, copy, done.options.preferred * copy,
                done.longest * us)
    for j, k in enumerate(done.kernels):
        logger.info("[msa] kernel %d %s: compute %.3f us, %.3f MiB read, %.3f written, elapsed %.3f us, starts at "
                    "%.2f; on chip in %s out %s", j, k.name, k.compute * us, sum(k.reads.values()) * mib,
                    sum(k.writes.values()) * mib, done.elapsed[j] * us, done.until[j] * us,
                    sorted(plan.reads.get(j, ())), sorted(plan.writes.get(j, ())))
    for v in sorted((v for v in done.values if v.name in done.allocations), key=done.priority):
        logger.info("[msa] %s %.4f MiB%s%s: %s", v.name, v.bytes * mib, " input" * v.is_input,
                    " output" * v.is_output, _stays(done, v.name))
        for t in done.uses[v.name] if v.is_input else ():
            served = next((a for a in done.allocations[v.name] if t in a.uses and a.space == SPAD), None)
            before, saved = done.interval(-1, t) * us, done.saved(v.name, t) * us
            logger.info("[msa]   use at %d %s: interval %.2f + saved %.2f = %.2f us of %.2f: %s", t,
                        done.kernels[t].name, before, saved, before + saved, done.copy_time(v) * us,
                        f"on chip by {served.kind} {served.after}->{served.before}" if served
                        else f"DRAM, {done.why.get((v.name, t))}")
