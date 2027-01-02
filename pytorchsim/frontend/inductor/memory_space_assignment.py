"""Where every value of a compiled graph lives between its kernels: XLA's memory space assignment (MSA) as libtpu runs
it for v6e, DRAM the default memory and the scratchpad the alternate one, but for its evictions, which nothing makes:
only inputs no kernel writes are copied (prefetch.py), and a result a kernel takes in DRAM stays there. The plan is the
memory each kernel's tensors are stated in, and those copies."""

import bisect
import itertools
import math
import statistics
import weakref
from collections import Counter
from typing import NamedTuple

import sympy

from pytorchsim import config
from pytorchsim.frontend.inductor.kernel_order import (element_bytes, keeps_rows, picked_bytes,
                                                       slice_bytes, tiled_bytes)

logger = config.setup_logger()

DRAM, SPAD, SCRATCHPAD = "dram", "spad", "scratchpad"
FITS, FULL, TOO_LONG, TOO_SHORT, NOT_ON_CHIP, BUSY, HOME, NOT_MADE = (
    "fits", "no room", "too long", "too short", "not on chip", "copies too slow", "needs DRAM", "copy not made")

MIB = 1 << 20
OVERLAY_ROWS = 16
_PLANS, _SLOTS, _LOADS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_WALKS = weakref.WeakKeyDictionary()

FREE_OPS = frozenset({"load", "store", "store_reduction", "output", "constant", "get_index", "index_expr",
                      "value_expr", "indirect_indexing", "check_bounds", "identity", "masked", "reduction"})
TRANSCENDENTAL_OPS = frozenset({
    "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "cos", "cosh", "erf", "exp", "exp2", "expm1", "log",
    "log10", "log1p", "log2", "pow", "rsqrt", "sigmoid", "sin", "sinh", "sqrt", "tan", "tanh"})

SPARSE_CORE_OPS = frozenset({"histc"})
LEAST_OFFLOADED_INDICES = 1025
VECTOR_OPS = {"mul": (1, 0, 0), "add": (0, 1, 0), "sub": (0, 1, 0), "load": (0, 0, 1), "store": (0, 0, 0.5),
              "to_dtype": (0, 0, 0), "truediv": (3, 2, 9), "reciprocal": (3, 2, 9), "sigmoid": (3, 3, 11)}
CHUNK_BYTES, WINDOW_SHARE = 4096, 0.8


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
    """A kernel of the schedule: its compute seconds, the bytes it reads and writes of each buffer, and those of them it
    takes in DRAM alone."""
    name: str
    compute: float
    reads: dict
    writes: dict
    dram: frozenset = frozenset()


class Value(NamedTuple):
    """A buffer, an input or a constant: its bytes, the scratchpad bytes it takes over all lanes, the length of its
    outermost axis (what a copy is cut along), whether it exists before the first kernel, whether the graph returns
    it, whether every use reads it as a contraction's second operand, and whether it is a single element."""
    name: str
    bytes: int
    footprint: int
    rows: int = 1
    is_input: bool = False
    is_output: bool = False
    is_weight: bool = False
    is_scalar: bool = False
    @property
    def size(self):
        return self.tiled or self.bytes


class Allocation:
    """A stay of a value in `space` over the kernels start..end, at `offset` on chip. kind: "home" (where it was defined),
    "copy", "slices" or "program" (resident before the first kernel); a copy runs between kernels `after` and `before`.
    `pieces` [(first kernel, bytes from offset, bytes)]; `uses` the kernels served; `since`, its last writer."""

    def __init__(self, kind, space, start, end, offset=None, after=None, before=None, pieces=()):
        self.kind, self.space, self.start, self.end, self.offset = kind, space, start, end, offset
        self.after, self.before, self.pieces = after, before, list(pieces)
        self.uses, self.since, self.again = [], start, None

    @property
    def ready(self):
        """The kernel after which a copy out of here may start."""
        return max(self.since, self.start if self.before is None else self.before)


class Prefetch(NamedTuple):
    """A copy of input `name` into the scratchpad beside the kernels: launched before kernel `launched`, done before
    kernel `used`, of `bytes` bytes from byte `start` of the input on, at the same place of its slot."""
    name: str
    launched: int
    used: int
    start: int
    bytes: int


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
    def prefetches(self):
        """The Prefetch of each piece brought in beside the kernels, in the order they are launched."""
        return sorted((Prefetch(name, t, a.before, start, size) for name, stays in self.placed.allocations.items()
                       for a in stays if a.kind in ("copy", "slices") for t, start, size in a.pieces),
                      key=lambda prefetch: prefetch.launched)


class Assignment:
    """MSA's state over `kernels`: time t is kernel t, -1 before the first and len(kernels) the graph's end. Only
    inputs no kernel writes are copied; a result the graph returns, or a kernel takes in DRAM alone, is there always.
    `allocations` {value: [Allocation]}; `why` {(value, kernel index): why that use reads DRAM}."""

    def __init__(self, kernels, values, machine, copy_bytes=None, options=Options()):
        self.kernels, self.values, self.machine, self.options = kernels, values, machine, options
        self.end, self.copy_bytes = len(kernels), copy_bytes
        self.elapsed = [max(k.compute, self._memory(k)) for k in kernels]
        self.until = [0.0]
        for seconds in self.elapsed:
            self.until.append(self.until[-1] + seconds)
        self.slots = [int(seconds * 1e12) for seconds in self.elapsed]
        self.longest = options.longest * machine.budget / machine.dram
        self.chunks, self.copies = [], []
        self.in_dram, self.allocations, self.why, self.repacks = set(), {}, {}, 0
        self.uses = {v.name: [j for j, k in enumerate(kernels) if v.name in k.reads or v.name in k.writes]
                     for v in values}
        self.writers = {v.name: [j for j, k in enumerate(kernels) if v.name in k.writes] for v in values}
        for v in values:
            if not v.is_input and (v.is_output or any(v.name in kernels[t].dram for t in self.uses[v.name])):
                self.in_dram.update((v.name, t) for t in self.uses[v.name])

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
        low = self.machine.scoped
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

    def _in_time(self, new, copies=None):
        """Whether the `copies`, those in if none are named, with `new` all finish: served in start order, one at a
        time, each kernel's elapsed time offered once."""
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
        if not value.is_input or self.writers[value.name]:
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

    def _stay(self, value, valid, last, use, times):
        """FITS when the value stays on chip from `last`, its definition or a use there, to `use`; else why not."""
        held = valid[-1] if valid else None
        if held and held.space != SPAD:
            return NOT_ON_CHIP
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
        """(why, the allocation) that serves `use`, `valid` the allocations holding the value since kernel `last`."""
        dram = self._needs_dram(value.name, use)
        if not dram and not self._needs_dram(value.name, last):
            why = self._stay(value, valid, last, use, times)
            if why == FITS:
                return why, valid[-1]
        home = next((a for a in reversed(valid) if a.space == DRAM), None)
        if home is None:
            home = Allocation("home", DRAM, valid[-1].since if valid else last, use)
            valid.append(home)
        why = HOME
        if not dram:
            why, copy = self._prefetch(value, home, use, times)
            if copy:
                valid.append(copy)
                return why, copy
        home.end = max(home.end, use)
        return why, home

    def _allocate(self, value):
        """(the last failure or FITS, the allocations, {use: why it reads DRAM}) over the value's uses in time order."""
        definitions = self._definitions(value)
        last = definitions[0][0]
        times = [t for t in self.uses[value.name] if t > last]
        times += [self.end] if definitions[-1][1] == self.end else []
        valid = [Allocation("home", DRAM, -1, -1)] if value.is_input else []
        out, status, why = list(valid), FITS, {}
        for use in times:
            got, served = self._serve(value, valid, last, use, times)
            served.uses.append(use)
            out += [a for a in valid if a not in out]
            if got != FITS:
                why[use] = got
                status = status if got == HOME else got
            if use < self.end and value.name in self.kernels[use].writes:
                served.since = use
                valid = [served]
            last = use
        return status, out, why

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
        """The one input resident before the first kernel: the largest weight that fits over the whole graph, freed
        after its last use and copied again before the end when the candidates exceed the budget and it is held for a
        small part of the time."""
        def written(v):
            return sum(sum(self.kernels[t].writes.values()) for t in self.uses[v.name])

        weights = [v for v in self.values if v.is_weight and v.footprint <= self.machine.budget
                   and not any(v.name in self.kernels[t].dram for t in self.uses[v.name])]
        demand = sum(v.footprint for v in self.values if not v.is_scalar and v.footprint <= self.machine.budget)
        for v in sorted(weights, key=lambda v: (-v.bytes, -written(v), self.uses[v.name][-1])):
            offset = self._fit(v.footprint, 0, self.end)
            if offset is None:
                continue
            first, last = self.uses[v.name][0], self.uses[v.name][-1]
            again = self._closest(v, last, self.end - 1, self.end)
            held = max(self.interval(again, self.end), v.bytes / self.machine.dram) + self.interval(-1, last)
            early = (demand > self.machine.budget and last < again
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
            fits = not value.is_scalar and value.footprint <= self.machine.budget
            while fits:
                before = list(self.chunks), list(self.copies)
                status, allocations, why = self._allocate(value)
                bad = self._inefficient(value, allocations) - self.in_dram
                repack = status == FULL and not repacked and self.repacks < self.options.repacks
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
    """The Plan of `kernels` in schedule order. A kernel has a tensor in one memory, and no copy moves a result
    between them: a result is on chip for every kernel that touches it or for none, an input for those that find it."""
    placed = Assignment(kernels, values, machine, copy_bytes).run()
    reads, writes = {}, {}
    for value in values:
        name = value.name
        found = {t for a in placed.allocations.get(name, ()) if a.space == SPAD for t in a.uses}
        if not value.is_input and not (found and found >= set(placed.uses[name][1:])):
            continue
        for t in found:
            reads.setdefault(t, set()).add(name)
        for t in placed.writers[name] if not value.is_input else ():
            writes.setdefault(t, set()).add(name)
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
    """Whether the kernel of scheduler node `node` has every tensor it reads or writes in one memory, or no plan is
    made."""
    plan = _get_plan()
    j = plan and plan.index.get(node.get_name())
    if j is None:
        return True
    kernel, reads, writes = plan.placed.kernels[j], plan.reads.get(j, set()), plan.writes.get(j, set())
    return not reads and not writes or kernel.reads.keys() <= reads and kernel.writes.keys() <= writes


def held_in_scratchpad(node):
    """The buffers the kernel of scheduler node `node` reads in the scratchpad and those it leaves only there, a mutated
    one by its own name."""
    plan = _get_plan()
    j = plan and plan.index.get(node.get_name())
    return (set(), set()) if j is None else (plan.reads.get(j, set()), plan.writes.get(j, set()))


def made_inside(nodes):
    """(those of scheduler nodes `nodes`, in order, that make A of the last matmul of a kernel, a matmul among them, the
    others): none and all of a kernel of one matmul."""
    last = max(i for i, sub in enumerate(nodes) if sub.is_template())
    if not any(sub.is_template() for sub in nodes[:last]):
        return [], list(nodes)
    wanted, inner = {nodes[last].node.inputs[-2].get_name()}, []
    for sub in reversed(nodes[:last]):
        if not wanted.isdisjoint(sub.get_buffer_names()):
            inner.insert(0, sub)
            wanted |= {dep.name for dep in sub.read_writes.reads}
    return inner, [sub for sub in nodes if sub not in inner]


def template_tiles(node, casts=False, nodes=None):
    """(bytes an element, rows, columns, whether a view of a slot where whole) of the tiles the mm kernel of scheduler node
    `node`, or its `nodes` about one, holds beside its sum, sides named m, n, k or 1: its inputs', or the reads' fused
    into one, each along what it is read along, with `casts` also the input they are cast to; and those of what is fused
    behind it or stored, if in DRAM or repeated along the rows."""
    from torch._inductor.virtualized import V

    plan, real = _get_plan(), V.graph.scheduler and V.graph.scheduler.mutation_real_name
    j = plan and plan.index.get(node.get_name())
    if j is None:
        return None
    kernel, held = plan.placed.kernels[j], plan.reads.get(j, set()) | plan.writes.get(j, set())
    nodes, tiles, accessed = nodes or node.get_nodes(), [], kernel.reads.keys() | kernel.writes.keys()
    at = next(i for i, sub in enumerate(nodes) if sub.is_template())
    size = lambda name: V.graph.get_dtype(name).itemsize

    def along(walk, sides):
        """The sides of `sides`, or 1, that `walk` steps along."""
        *rows, column = [step != 0 for n, step in walk.axes or () if n != 1] or [True]
        return sides[0] if any(rows or [column]) else "1", sides[1] if column else "1"

    for name, sides, made in _template_inputs(nodes, at):
        if made:
            reads = {(real.get(read, read), *along(walk, sides), walk.offset) for read, walk in _kernel_walks(node, made)}
            tiles += [(size(read), *of, read in held and of == [*sides])
                      for read, *of, _ in sorted(reads, key=lambda of: of[:-1]) if read in accessed]
            if casts and any(size(read) != size(name) for read, *_ in reads if read in accessed):
                tiles.append((size(name), *sides, False))
        elif real.get(name, name) in accessed:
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
    inputs, group = [(a, "mk"), (b, "kn"), *((x, "mn") for x in bias)], []
    for sub in nodes[:at]:
        group.append(sub)
        if made := [found for found in inputs if found[0] in sub.get_buffer_names()]:
            yield from ((*found, group) for found in made)
            inputs, group = [found for found in inputs if found not in made], []
    for found in inputs:
        yield *found, []


def template_sides(node, matrix=0, nodes=None):
    """({"mk" for A, "kn" for B, "mn" for the output: (loads, ops)}, [(buffer, in the scratchpad) they write]) of the mm
    kernel of scheduler node `node`, or of its `nodes` about one mm, as it is fused and placed: a load is (buffer, in the
    scratchpad, whether it differs along the rows, the columns, has its rows next to each other, and differs with the
    matrix of a batch), an op (its name, elements). matrix: the rows of a matrix, where those of an mm are of several.
    None before a plan."""
    from torch._inductor.virtualized import V

    plan, real = _get_plan(), V.graph.scheduler and V.graph.scheduler.mutation_real_name
    j = plan and plan.index.get(node.get_name())
    if j is None:
        return None
    kernel, held = plan.placed.kernels[j], plan.reads.get(j, set()) | plan.writes.get(j, set())
    nodes = nodes or node.get_nodes()
    at = next(i for i, sub in enumerate(nodes) if sub.is_template())
    *_, left, _ = nodes[at].node.inputs
    size = {d: int(V.graph.sizevars.optimization_hint(n)) for d, n in zip(
        "mnk", (matrix or nodes[at].node.get_size()[-2], nodes[at].node.get_size()[-1], left.get_size()[-1]))}
    sides_of = ["mn"] * (len(nodes[at].node.inputs) - 2) + ["mk", "kn"]
    walks = {(name, axes): walk for axes, (name, walk) in zip(sides_of, _walks(nodes[at]))}

    def loads_of(subs, accessed, axes, template_reads=()):
        found = {}
        for name, walk in [*_kernel_walks(node, subs), *((n, walks[n, axes]) for n in template_reads)]:
            if (name := real.get(name, name)) in accessed:
                *rows, _ = [step for n, step in walk.axes or () if n != 1] or [1]
                each, down, across = _sides_walked(walk.axes, size[axes[0]], size[axes[1]])
                found[name, walk.offset] = (name, name in held, down, across, 1 in rows, each)
        return list(found.values())

    ops = lambda subs: [(op, elements) for body, elements, _ in _loops(subs) for op in _computes(body)]
    sides = {}
    for name, axes, made in _template_inputs(nodes, at):
        loads, of = loads_of(made, kernel.reads, axes, () if made else (name,)), ops(made)
        before = sides.get(axes, ([], []))
        sides[axes] = before[0] + loads, before[1] + of
    behind, of = sides.get("mn", ([], []))
    sides["mn"] = behind + loads_of(nodes[at + 1:], kernel.reads, "mn"), of + ops(nodes[at + 1:])
    written = {real.get(dep.name, dep.name) for sub in nodes for dep in sub.read_writes.writes}
    return sides, [(name, name in held) for name in sorted(kernel.writes) if name in written]


def _sides_walked(axes, rows, columns):
    """Whether a tensor walked by `axes` [(size, step)], the last of which make up a matrix of `rows` by `columns`, steps
    along the matrices before it, along its rows and along its columns."""
    if axes is None:
        return False, False, True
    bounds = (rows * columns, math.inf), (columns, rows * columns), (1, columns)
    walked, count = [False] * 3, 1
    for n, step in reversed(axes):
        inner, count = count, count * n
        if step and n != 1:
            walked = [done or inner < high and count > low for done, (low, high) in zip(walked, bounds)]
    return tuple(walked)


def slot_layout(name):
    """The compiler's ScratchpadLayout of the slot of buffer `name`; None for one it lays out in no way, a tensor that
    is not dense."""
    return _layout_of(*slot_shape(name))


def shape_in(name, on_chip):
    """The slot_shape of buffer `name`, or for one a kernel has in DRAM the assigned_slot it lies there by, if any."""
    from torch._inductor.virtualized import V

    name = V.graph.scheduler.mutation_real_name.get(name, name)
    return (None if on_chip else assigned_slot(V.graph.get_buffer(name))) or slot_shape(name)


def assigned_slot(buffer, source=None):
    """The (sizes, strides, True) of the slot assign_layouts gave the node that made `buffer`, a buffer or a loop not
    stored, or `source`, the node of an input of the graph, or None; its strides are an input's own in memory or those of
    a buffer of the node's shape but for unit dimensions, as one that is channels last has, or of one `made_for` a node,
    with the node's dimensions in another order, or several of its tensor one after another. A unit dimension of the
    slot that is none of the node's steps one element."""
    from torch._inductor import ir
    from torch._inductor.virtualized import V

    from pytorchsim.frontend.postgrad.assign_layouts import SLOT

    made, order = getattr(buffer, "made_for", (source or getattr(buffer, "origin_node", None), None))
    if made is None or not made.meta.get(SLOT):
        return None
    hint, shape, slot = V.graph.sizevars.optimization_hint, made.meta["val"].shape, made.meta[SLOT]
    cut = [math.prod(size for size, d, _ in slot if d == e) for e in range(len(shape))]
    layout = buffer.get_layout() if source or isinstance(buffer, ir.Buffer) else None
    times = int(hint(buffer.get_numel())) // max(math.prod(shape), 1) if layout and hasattr(buffer, "made_for") else 1
    if times * math.prod(shape) != int(hint(buffer.get_numel())) or cut != list(shape) or math.prod(cut) != math.prod(
            size for size, _, _ in slot):
        return None
    strides = [math.prod(shape[d + 1:]) for d in range(len(shape))]
    held = [(int(hint(n)), int(hint(step))) for n, step in zip(layout.size, layout.stride)] if layout else []
    held, long = [x for x in held if x[0] != 1], [d for d in order or range(len(shape)) if shape[d] != 1]
    several = held[:1] if times > 1 else []
    if several and several[0] != (times, math.prod(shape)):
        return None
    held = held[len(several):]
    if [n for n, _ in held] == [shape[d] for d in long]:
        for d, (_, step) in zip(long, held):
            strides[d] = step
    return [*(n for n, _ in several), *(size for size, _, _ in slot)], [
        *(step for _, step in several), *(step if d is None else step * strides[d] for _, d, step in slot)], True


def slot_shape(name):
    """The (sizes, strides) the slot of buffer `name` is laid out by: the tensor's; or, for one the kernels make and
    walk across its last dimensions, those with as many of the last merged as the walks run along, so that every
    walk's rows are the slot's where one shape allows it (_breaks_rows)."""
    from torch._inductor.virtualized import V

    scheduler, layout = V.graph.scheduler, V.graph.get_buffer(name).get_layout()
    slots = _SLOTS.setdefault(scheduler, {})
    if name not in slots:
        hint, real = V.graph.sizevars.optimization_hint, scheduler.mutation_real_name
        slots[name] = [int(hint(n)) for n in layout.size], [int(hint(st)) for st in layout.stride]
        if name not in V.graph.graph_inputs:
            walks = [walk for node in scheduler.nodes for sub in node.get_nodes() for b, walk in _walks(sub)
                     if real.get(b, b) == name]
            seen = [shape for shape in _merged(*slots[name]) if all(sees_slot(walk, _layout_of(*shape)) for walk in walks)]
            slots[name] = next((shape for shape in seen if not any(
                _breaks_rows(walk.axes, _layout_of(*shape)) for walk in walks)), seen[0] if seen else slots[name])
    return slots[name]


def lane_loops(body):
    """The loops of the LoopBody `body` that walk a buffer's dimension over the lanes, where this is not the last in
    memory or ends inside a lane round: merged with another, such a loop would leave the lanes to elements of one; and
    those over the rows that lie together. In an assigned_slot in memory's order those are kept that meet at a row's
    end. The largest buffer's first."""
    from torch._inductor.loop_body import MemoryUsageType
    from torch._inductor.virtualized import V

    hint, lanes, rows = V.graph.sizevars.optimization_hint, [], []
    sizes = {v: int(hint(n)) for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns)}
    accesses = [(V.graph.get_buffer(entry.buffer_name), entry.index_name)
                for kind in (MemoryUsageType.LOAD, MemoryUsageType.STORE) for entry in body.memory_usage[kind]]
    for buffer, index in sorted(accesses, key=lambda access: -hint(access[0].get_numel())):
        slot = assigned_slot(buffer)
        at = _layout_of(*(slot or _own_shape(buffer.get_layout())))
        if at is None or at.in_memory_order and (at.rows == 1 or not slot and at.columns % at.lanes == 0):
            continue
        steps = V.graph.sizevars.stride_vars(body.indexing_exprs[index], list(sizes))
        walked = [(v, (n, step)) for (v, n), step in zip(sizes.items(), steps)]
        inner = at.inner_step * (at.columns if at.inner_step >= at.step else 1)
        lanes += [v for v, (n, step) in walked if (n, step) == (at.columns, at.step)
                  or at.in_memory_order and n != 1 and step == at.columns]
        rows += [v for v, walk in walked if walk == (at.inner_rows, inner)]
    return list(dict.fromkeys(lanes)), list(dict.fromkeys(rows))


def _own_shape(layout):
    """The (sizes, strides) of a tensor's `layout`, _with_padding."""
    from torch._inductor.virtualized import V

    hint = V.graph.sizevars.optimization_hint
    return _with_padding([int(hint(n)) for n in layout.size], [int(hint(st)) for st in layout.stride])


def _with_padding(sizes, strides):
    """The (sizes, strides) of a tensor whose last dimension in memory runs to where the next one steps."""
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


def _breaks_rows(axes, at):
    """Whether a walk of `axes` has other rows than a slot laid out as `at`: it runs on past the last dimension into the
    next row, or walks shorter rows of its own inside one."""
    across = [(size, step) for size, step in axes if size != 1 and step % at.columns]
    return math.prod(size for size, _ in across) > at.columns or any(step != 1 for _, step in across)


def _layout_of(sizes, strides):
    from pytorchsim.backend import compiler_bridge

    try:
        return compiler_bridge.compiler_contract("scratchpad").scratchpad_layout(
            sizes, strides, compiler_bridge.target().vector_lanes)
    except ValueError:
        return None


def lane_dimension(sizes, strides=None):
    """(elements, step) of the dimension a slot of a tensor of `sizes`, contiguous unless `strides` are given, has over
    the lanes, one for all slots whose elements lie on the lanes in memory order: of a single row, or of rows of whole
    rounds of the lanes. None for a tensor that has no slot."""
    at = _layout_of(sizes, strides or [math.prod(sizes[d + 1:]) for d in range(len(sizes))])
    if at is None:
        return None
    in_order = at.step == 1 and (at.rows == 1 or at.columns % at.lanes == 0)
    return (at.lanes, 1) if in_order else (at.columns, at.step)


def is_column(dep):
    """Whether the MemoryDep `dep` reads one element of the dimension its buffer has over the lanes, in several rows."""
    from torch._inductor.virtualized import V

    hint = V.graph.sizevars.optimization_hint
    buffer = V.graph.get_buffer(V.graph.scheduler.mutation_real_name.get(dep.name, dep.name))
    at = _layout_of(*(assigned_slot(buffer) or _own_shape(buffer.get_layout())))
    walked = [(int(hint(n)), dep.index.coeff(v)) for v, n in zip(dep.var_names, dep.size) if n != 1]
    return at is not None and bool(walked) and at.columns != 1 and all(step != at.step for _, step in walked) and (
        math.prod(n for n, _ in walked) * at.columns <= int(hint(buffer.get_numel())))


def sees_slot(walk, at, whole=False):
    """Whether the compiler takes the tile of `walk` from the slot laid out as `at`: a view of it, or, unless only a
    `whole` one will do, a load whose lanes it converts. A tile that fills the lanes and runs on is no view of a slot
    whose rows end before the lanes do, but may be one _is_reshaped. A gather of single elements takes them from a slot of
    one row, and a load of a single element at a known place, which every lane is given, from any."""
    if at is None or walk.axes is None:
        return False
    if walk.turns and not whole and not walk.steady and all(size == 1 for size, _ in walk.axes):
        return 0 <= walk.offset < at.rows * at.columns
    if walk.picks:
        return not whole and at.rows == 1 and len(walk.axes) == 1
    if _is_one_column(walk, at) or not whole and _is_out_of_all_of_it(walk, at):
        return True
    if walk.steady % (at.columns * at.step):
        return False
    if not at.in_memory_order:
        ordered = _in_slot_order(walk, at)
        if ordered is None or is_view(ordered.axes, ordered.offset, at):
            return ordered is not None
        live = walk.live if at.step == 1 else None
        return not whole and _is_converted(
            ordered._replace(offset=ordered.offset - (live or (0, 0))[0], live=live, turns=walk.turns), at)
    if at.rows != 1 and any(step == 1 and at.columns < at.lanes < size for size, step in _live_axes(walk)):
        return not whole and _is_reshaped(walk, at)
    return is_view(walk.axes, walk.offset, at) or not whole and (
        _is_converted(walk, at) or _is_a_column(walk, at) or _is_reshaped(walk, at) or _is_out_of_a_run(walk, at))


def _is_out_of_a_run(walk, at):
    """Whether a load's tile is a part of a run of the slot that the compiler lays out by the steps of its axes, as the
    halves of a rotary embedding, every second element, are. Each axis but the outermost is one tile's, of no more
    elements than lanes."""
    axes = sorted((step, size) for size, step in _live_axes(walk) if size != 1)
    run = walk.turns and not walk.steady and walk.offset >= 0 and at.run_of(axes, walk.offset)
    return bool(run) and all(size <= at.lanes for size, _ in run[2][:-1])


def _is_out_of_all_of_it(walk, at):
    """Whether a load's tile runs past the end of a row of the slot that the next row does not follow there, and the
    compiler takes it out of the whole tensor laid out in memory order: a flat loop's, or one that walks as many steps
    over the lanes as there are lanes or fewer."""
    axes = [(step, size) for size, step in _live_axes(walk)]
    walked = sorted(axis for axis in axes if axis[1] != 1)
    if not walk.turns or walk.offset < 0 or not walked or axes[0][1] == 1 or (
            at.in_memory_order and len(walked) != 1 and axes[0][0] == 1):
        return False
    run = at.whole_run_of(walked, walk.offset, walk.steady)
    return bool(run) and (
        len(run[2]) == 1 or run[2][walked.index(axes[0]) + len(run[2]) - len(walked)][0] <= at.lanes)


def _is_one_column(walk, at):
    """Whether an access runs along a slot of rows of one element, all in one lane as XLA lays a top-k's results, in one
    loop, whose tile the compiler lays over the lanes."""
    return (at.columns == 1 != at.rows and walk.offset == 0 and not walk.steady
            and [step for size, step in _live_axes(walk) if size != 1] == [1])


def _is_a_column(walk, at):
    """Whether a load steps whole rows of the slot along every axis: a column of it, as XLA reads a slice of one element
    of the last dimension, which the compiler lays over the tile's lanes."""
    return (walk.turns and at.rows != 1 and walk.offset >= 0 and walk.steady % at.columns == 0
            and all(step > 0 and step % at.columns == 0 for size, step in walk.axes if size != 1))


def _is_reshaped(walk, at):
    """Whether a load is of rows that end inside a lane round, of the tile out of a slot of one row or of the slot into
    one run of the tile: XLA's reshape of f32[320] to [32,10] and back, which the compiler makes a move for each lane
    the rows start in or each row, here no more than lanes. A run out of rows of the slot lies over the tile's lanes."""
    axes = sorted((step, size) for size, step in _live_axes(walk) if size != 1)
    if not walk.turns or walk.steady or walk.offset or not at.in_memory_order or not axes or axes[0][0] != 1:
        return False
    if at.rows != 1:
        inner = next(step for size, step in reversed(_live_axes(walk)) if size != 1)
        return (at.columns % at.lanes != 0 and inner == 1 and axes[0][1] <= at.columns * at.lanes
                and all(step % at.columns == 0 for step, _ in axes[1:]))
    starts = [(at.lanes // math.gcd(step, at.lanes), size) for step, size in axes[1:]]
    return (all(step * size <= above for (step, size), (above, _) in zip(axes, axes[1:]))
            and math.prod(n if size % n == 0 else size for n, size in starts) <= at.lanes)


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
    return offset % at.columns % at.lanes == 0 and not (past and (
        offset % at.columns or at.columns & (at.columns - 1) or any(at.columns % step for step, _ in across)))


def _live_axes(walk):
    """The axes [(size, elements a step)] of `walk`, the one over the elements as long as its masks leave it."""
    return [(min(size, walk.live[1] - walk.live[0]) if walk.live and step == 1 else size, step)
            for size, step in walk.axes]


def _picks(walk):
    """Whether an axis of `walk` picks a row of the tensor a step by an index."""
    return bool(walk.steady) and any(step == walk.steady and n > 1 for n, step in walk.axes or ())


def _turns(walk, at, above=0):
    """Whether an axis of `walk`, the part its masks leave, that steps more than `above` elements runs past the end of a
    row of the slot laid out as `at`."""
    if not at.in_memory_order:
        walk = _in_slot_order(walk, at)
    return any(step % at.columns and step > above and step * size > at.columns for size, step in _live_axes(walk))


def _is_converted(walk, at):
    """Whether a load is of a tile that starts off lane 0, a view of the slot but for that, which the compiler carries
    across the lanes: its axis over the lanes no longer than they are and, masked, inside one row of the slot; each lane
    round it reads starts at lane 0 of the slot or of the tile."""
    lanes = max((size for size, step in walk.axes if step == 1), default=0)
    if walk.live is None or not 1 < lanes <= at.lanes or not is_view(walk.axes, 0, at) or at.rows != 1 and any(
            step % at.columns for size, step in walk.axes if size != 1 and step != 1):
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
    return (plan.prefetches, at) if at is not None else ((), None)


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
    from pytorchsim.frontend.inductor import gather_window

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
                              frozenset(_takes_in_dram(node, reads.keys() | writes.keys()))))
    values = _values(nodes, kernels)
    plan = assign(kernels, values, machine, _copy_bytes(nodes, values))
    _log(plan)
    return plan


def _machine(target):
    """The Machine `target` states. A matrix unit takes, a cycle, tpu_mxu_registers rows times the format's
    tpu_mxu_macs_per_pe, of registers x lanes elements each, into as many results: a multiply and an add each."""
    lanes, clock, mxu = target.vector_lanes, target.core_freq_mhz * 1e6, target.cp
    registers = mxu.get("tpu_mxu_registers", 0)
    macs = (registers * lanes) ** 2 * registers * mxu.get("tpu_mxu_macs_per_pe", {}).get("bf16", 0)
    vector = lanes * target.vlen_bits // 32
    return Machine(target.spad_size * lanes, target.spad_scoped * lanes, config.machine_dram_bandwidth(),
                   max(2 * macs * mxu.get("tpu_mxu_units", 1), vector) * clock, vector * clock, clock)


def _prologue_widths(subs):
    """For each prologue, the length of the contiguous axis the template reads from its result."""
    prologue, template, _ = subs[0].get_prologue_template_epilogue(subs)
    inner = {name: size for name, walk in _walks(template) for size, step in walk.axes if step == 1 and size > 1}
    return {sub: max((inner.get(name, 1) for name in sub.get_buffer_names()), default=1) for sub in prologue}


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
    """(buffer, Walk) of each access of a kernel, or of its `nodes`: their _walks, the loops of one fused into a template
    by the axes the template's tile runs along, and by the parts of them a loop there is of: its output's behind it, and
    before it those of the input made there; by none where an axis of the tile leaves a run (_leaves_a_run). Those of a
    kernel without one are cut by its _loop_axes."""
    from torch._inductor.virtualized import V

    hint, members = V.graph.sizevars.optimization_hint, list(node.get_nodes())
    templates = [i for i, sub in enumerate(members) if sub.is_template()]
    own = [] if templates else _loop_axes(members)

    def tile_of(sub):
        if not templates:
            return own
        x = next((x for at in templates for later in members[members.index(sub):at] for x in members[at].node.inputs
                  if x.get_name() in later.get_buffer_names()), members[templates[-1]].node)
        return [n for size in x.get_layout().size if (n := int(hint(size))) != 1]

    for sub in members if nodes is None else nodes:
        tile, walks = tile_of(sub), list(_walks(sub))
        order = _tile_order(tile, walks) if templates and sub.is_reduction() else None
        for name, walk in walks:
            loops = [walk.axes[d] for d in order or range(len(walk.axes or ())) if walk.axes[d][0] != 1]
            if len(tile) > 1 and not sub.is_template():
                axes = _along(tile, loops)
                if _leaves_a_run(tile, axes, bool(templates)):
                    walk = Walk(None)
                elif axes != loops:
                    walk = walk._replace(axes=axes, live=walk.live and (0, axes[-1][0]))
            yield name, walk._replace(turns=walk.turns and not templates)


def _tile_order(tile, walks):
    """The places of a reduction's loops in the order of the axes `tile` it folds, the steps they take in what it reads of
    that size, as the folded one is its last loop wherever the tile has it; None where no access of `walks` says."""
    for _, walk in walks:
        if walk.axes and math.prod(n for n, _ in walk.axes) == math.prod(tile) and all(st for n, st in walk.axes if n != 1):
            return sorted(range(len(walk.axes)), key=lambda d: -walk.axes[d][1])
    return None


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


def _leaves_a_run(tile, axes, template=True):
    """Whether an axis of `tile`, which `axes` run along (_along), one index in a `template`'s kernel and several in a
    reduction's, goes on elsewhere behind steps no power of two in number, which end inside its tile, a power of two
    long."""
    inner = list(reversed(axes))
    for size in reversed(tile):
        part = []
        while inner and math.prod(n for n, _ in part) < size:
            part.append(inner.pop(0))
        runs = [math.prod(n for n, _ in part[:k]) for k in range(1, len(part)) if part[k][1] != math.prod(part[k - 1])]
        if template and any(run & (run - 1) for run in runs):
            return True
    return False


def _slices(node, names):
    """Kernel.slices of `node` for those of the buffers `names` it reads parts of alone, by its _kernel_walks. XLA's
    slice stands alone where the kernel computes nothing and reads nothing else, in another order than the buffer's."""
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
    alone = not whole and sum(map(len, out.values())) == 1 and _only_copies(node)
    return {name: [(offset, n, turned and alone) for offset, n, turned in parts]
            for name, parts in out.items() if name not in whole}


def _kernel_attribute(node, attribute, default):
    """What the Triton function of a hand-written kernel's `node` states as `attribute`; `default` for any other node."""
    from torch._inductor import ir

    if not isinstance(node.node, ir.UserDefinedTritonKernel):
        return default
    return getattr(node.node.get_kernel_and_metadata()[0], attribute, default)


def _only_copies(node, but=frozenset()):
    """Whether the kernel of scheduler node `node` moves elements and computes nothing, `but` ops left aside."""
    from torch._inductor.loop_body import LoopBody



def uncounted_arguments(node):
    """The buffers, as the graph first names them, whose bytes XLA leaves out of the cost of the hand-written kernel of
    `node` and which that only reads, by its Triton function's `uncounted_args`: the weight of a ragged dot."""
    from torch._inductor.virtualized import V

    names = (node.node.kwargs[param].get_name() for param in _kernel_attribute(node, "uncounted_args", ()))
    return sorted(V.graph.scheduler.mutation_real_name.get(name, name) for name in names)


def operand_arguments(node):
    """The buffers the hand-written kernel of `node` reads, as its dependencies name them, in the order XLA's fusion has
    these operands, by its Triton function's `operand_args`."""
    from torch._inductor.virtualized import V

    real = V.graph.scheduler.mutation_real_name
    read = {real.get(dep.name, dep.name): dep.name for dep in node.read_writes.reads}
    names = (node.node.kwargs[param].get_name() for param in _kernel_attribute(node, "operand_args", ()))
    return [read[name] for name in names if name in read]


def _picked_arguments(node):
    """The buffers the hand-written kernel of `node` reads a row of a step, by its Triton function's `picked_args`: XLA
    counts nothing for them, and so no copy brings them on chip, as none does a mask in the v6e's program."""
    from torch._inductor.virtualized import V

    for param in _kernel_attribute(node, "picked_args", ()):
        name = node.node.kwargs[param].get_name()
        yield V.graph.scheduler.mutation_real_name.get(name, name)


def copied_to_write(node, nodes):
    """Whether `node` copies a graph input as it is for one of `nodes` to write in place, as XLA's copy insertion does:
    where XLA lays the input out row by row (keeps_rows) and a run of it is written; else its copy changes the layout."""
    from torch._inductor.loop_body import LoopBody, MemoryUsageType
    from torch._inductor.virtualized import V

    body, real = getattr(node, "_body", None), V.graph.scheduler.mutation_real_name
    if not isinstance(body, LoopBody):
        return False
    loads, stores = (body.memory_usage[kind] for kind in (MemoryUsageType.LOAD, MemoryUsageType.STORE))
    if (len(loads) != 1 or len(stores) != 1 or loads[0].buffer_name not in V.graph.graph_inputs
            or {n.target for n in body.root_block.graph.nodes if n.op == "call_method"} != {"load", "store"}
            or body.indexing_exprs[loads[0].index_name] != body.indexing_exprs[stores[0].index_name]):
        return False
    source, made = (V.graph.get_buffer(each[0].buffer_name).get_layout() for each in (loads, stores))
    hint, name = V.graph.sizevars.optimization_hint, stores[0].buffer_name
    sizes, strides = ([int(hint(n)) for n in each] for each in (source.size, source.stride))
    outer = [st for n, st in zip(sizes, strides) if n != 1]
    if (list(source.size), list(source.stride)) != (list(made.size), list(made.stride)) \
            or outer != sorted(outer, reverse=True) or not keeps_rows(sizes):
        return False
    writers = [sub for each in nodes for sub in each.get_nodes()
               if any(real.get(dep.name) == name for dep in sub.read_writes.writes)]
    written = [walk for sub in writers for b, walk in _walks(sub) if real.get(b, b) == name]
    return bool(written) and all(map(_is_run, written))


def _is_run(walk):
    """Whether what `walk` goes over lies in a run of the tensor."""
    steps = sorted((step, n) for n, step in walk.axes or () if n != 1)
    return walk.axes is not None and all(step == math.prod(n for _, n in steps[:d]) for d, (step, _) in enumerate(steps))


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
        if kernel.kwargs.get(param) is None:
            continue
        if next_step is not None and step != next_step:
            return False
        span *= size
        next_step = size * step
    return span % width == 0


def _from_sparse_core(node):
    """Whether one scheduler node computes an aten op of SPARSE_CORE_OPS, those seen to run on the v6e's SparseCores
    (histc: libtpu makes its scatter scatter_offload_async, operands and result in HBM), by the op each of its FX nodes
    was decomposed from."""
    import torch
    from torch._inductor.virtualized import V

    origins = node.node.get_origins() if node.node is not None else ()
    ops = (origin.meta.get("original_aten") for origin in origins)
    return any(isinstance(op, torch._ops.OpOverload) and op._opname in SPARSE_CORE_OPS for op in ops)


def _is_offloaded(node):
    """Whether one scheduler node is a scatter or a gather that libtpu has the SparseCores compute."""
    return node.is_reduction() and _from_sparse_core(node) or _is_offloaded_gather(node)

def _walks_an_image(node):
    """Whether `node` holds a template of a tensor with height and width: a convolution's or a pool's."""
    return any(sub.is_template() and len(sub.node.get_layout().size) == 4 for sub in node.get_nodes())

def _is_offloaded_gather(node):
    """Whether one scheduler node gathers single elements that libtpu 0.0.54 has the SparseCores gather, operands and
    result in HBM: by LEAST_OFFLOADED_INDICES indices or more, and fewer than twice the elements they pick from."""
    import torch

    from pytorchsim.frontend.decomposition.gather_rows import PICK

    aten = torch.ops.aten
    for n in node.node.get_origins() if getattr(getattr(node, "_body", None), "indirect_vars", ()) else ():
        if n.target is aten.gather.default:
            shapes = [n.args[2].meta["val"].shape]
        elif n.target is PICK:
            shapes = [n.args[1].meta["val"].shape]
        elif n.target in (aten.index.Tensor, aten._unsafe_index.Tensor):
            shapes = [x.meta["val"].shape for x in n.args[1] if x is not None]
        else:
            continue
        picked = torch.broadcast_shapes(*shapes).numel()
        if picked == n.meta["val"].numel() and LEAST_OFFLOADED_INDICES <= picked < 2 * n.args[0].meta["val"].numel():
            return True
    return False


def _beside_sparse_cores(nodes, kernels):
    """The indices of the `kernels` beside which a program of the SparseCores (_is_offloaded) runs, whose result kernel
    i makes: libtpu starts it, without its operands, right behind the program before it, but ahead of the last loop
    between the two (_loop_buffers), and the first of all ahead of the graph's first kernel."""
    found, free = set(), 0
    for i, node in enumerate(nodes):
        if any(map(_is_offloaded, node.get_nodes())):
            found.update(range(max((j for j in range(free, i) if kernels[j].loop), default=free), i))
            free = i
    return found


def _walks(node, merged=False):
    """(buffer, Walk) of each access of one scheduler node: a template's inputs and output by their layouts, a
    hand-written kernel's by its _argument_walks, a loop's by its indices; a Walk of no axes for one no such steps say
    (the runs of pixels a conv's windows share, an index that is no sum of the loops' positions, an indirect one but for
    a row chosen once for the whole kernel, whole rows its loops pick, or the elements of a row a store scatters over
    it, walked as the row). `merged`: over the loops with those that run on in every access made one, as a kernel's
    axes are. What only allocates a buffer accesses none."""
    from torch._inductor.loop_body import LoopBody, MemoryUsageType
    from torch._inductor.scheduler import NopKernelSchedulerNode
    from torch._inductor.virtualized import V

    hint = V.graph.sizevars.optimization_hint
    if node.is_template():
        for x in (*node.node.inputs, node.node):
            layout = x.get_layout()
            yield x.get_name(), Walk([(int(hint(n)), int(hint(st))) for n, st in zip(layout.size, layout.stride)],
                                     int(hint(layout.offset)))
        return
    body = getattr(node, "_body", None)
    if not isinstance(body, LoopBody):
        yield from ((dep.name, Walk(None)) for dep in (*node.read_writes.reads, *node.read_writes.writes))
        return
def _body_walks(body, turns):
    """The _walks of the loop body `body`, found once as its _body_steps are; `turns`: whether it may turn a tensor."""
    from torch._inductor.loop_body import MemoryUsageType
    from torch._inductor.virtualized import V

    hint = V.graph.sizevars.optimization_hint
    sizes = {v: int(hint(n)) for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns)}
    for kind, entries in body.memory_usage.items():
        for entry in (e for e in entries if e.buffer_name is not None):
            index, numel = body.indexing_exprs[entry.index_name], int(hint(V.graph.get_numel(entry.buffer_name)))
            if kind is MemoryUsageType.STORE and index in body.indirect_vars:
                yield entry.buffer_name, Walk([(numel, 1)])
                continue
            bounds = _mask_bounds(body, entry.buffer_name, entry.index_name) if kind is MemoryUsageType.LOAD else None
            walk = _element_gather(body, index, sizes) or _steps(body, index, sizes, bounds)
            yield entry.buffer_name, walk._replace(turns=bounds is not None and turns)


def _element_gather(body, index, sizes):
    """The Walk of an access at an index that a loop computes for each of its positions, or None. XLA keeps the table of
    such a gather, unless it _is_offloaded_gather, in the scratchpad whatever the numbers of indices and elements."""
    loops = [n for n in sizes.values() if n != 1]
    if len(loops) != 1 or index not in body.indirect_vars or is_steady(body, index, sizes):
        return None
    return Walk([(loops[0], 1)], 0, 1, picks=True)


def _steps(body, index, sizes, bounds):
    """The Walk of `index` over the loops `sizes` {variable: size}, `bounds` {variable: (low, high)} the masks of a load
    and None for a store."""
    from torch.utils._sympy.functions import Identity

    index = sympy.expand(sympy.sympify(index).replace(Identity, lambda x: x))
    axes, rest, live, steady = [], index, None, 0
    for v, n in sizes.items():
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
        steady = math.gcd(steady, int(step))
        rest -= step * symbol
    rest = sympy.expand(rest)
    return Walk(axes, int(rest), steady, live) if rest.is_Integer else Walk(None)

def _strip_mine(index, sizes):
    """`index` over the loops `sizes` with each it takes a quotient or a remainder of cut into those that count them, the
    outermost first, as Inductor's kernels cut it: 16 by 2 for a loop of 32 whose position is halved. (index, their
    sizes)."""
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
        loops.update((parts[low], int(high // low)) for low, high in reversed([*zip(cuts, cuts[1:])]))
        index = index.xreplace({t: sum(part * (step // low) for step, part in parts.items() if low <= step < end)
                                for t, (low, end) in spans.items()})
        index = index.xreplace({v: sum(part * step for step, part in parts.items())})
    return index, loops


def _mask_bounds(body, name, index_name):
    """{loop variable: (low, high)} of the constants `ops.masked` compares it, or it and a constant, with around the one
    block of the loop body that takes an element of buffer `name` at index `index_name` and around each block that holds
    it, as a concatenation inside a padded one has; {} where one does so outside a mask."""
    blocks = [body.root_block, *body.subblocks.values()]
    names = [None, *body.subblocks]
    users = [taker for taker, block in zip(names, blocks) if any(
        n.target == "get_index" and n.args == (index_name,) and any(
            use.target in ("load", "store", "store_reduction") and use.args[1] == name for use in n.users)
        for n in block.graph.nodes)]
    if len(users) != 1 or users[0] is None:
        return {}
    bounds, todo, inside = {}, [], users[0]
    while inside is not None and inside.startswith("masked_subblock"):
        inside, call = next(((name, n) for name, block in zip(names, blocks) for n in block.graph.nodes
                             if n.target == inside), (None, None))
        todo += [call.args[0]] if call is not None else []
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


def copies_to_other_lanes(node):
    """Whether all the scheduler node `node` does is write one whole buffer again, a copy assign_layouts put there, one
    made in another order than its node's, or one where the slots of the two have other dimensions over the lanes."""
    import torch
    from torch._inductor.loop_body import LoopBody, MemoryUsageType
    from torch._inductor.virtualized import V

    body = getattr(node, "_body", None)
    if node.is_template() or not isinstance(body, LoopBody):
        return False
    loads, stores = (body.memory_usage[kind] for kind in (MemoryUsageType.LOAD, MemoryUsageType.STORE))
    if not (len(loads) == len(stores) == 1 and FREE_OPS.issuperset(body.op_counts)):
        return False
    read, made = (V.graph.get_buffer(e[0].buffer_name) for e in (loads, stores))
    if read.get_numel() != made.get_numel():
        return False
    if assigned_slot(made):
        return getattr(made, "made_for", (None, None))[1] is not None or (
            getattr(made.origin_node, "target", None) is torch.ops.aten.clone.default)
    source, target = (_own_shape(b.get_layout()) for b in (read, made))
    held = {lane_dimension(*shape) for shape in (source, target)}
    return math.prod(source[0]) == math.prod(target[0]) and None not in held and len(held) > 1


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


def _tile_starts(size, step, block, live):
    """The elements, from the first it takes, at which the tiles of `block` indices of an axis [size, elements a step] of a
    load start: of one that steps one element only those of the part `live` its masks leave, where it takes any."""
    low, high = live if live and step == 1 else (0, size)
    block = max(block, 1)
    return [max(start - low, 0) * abs(step) for start in range(0, size, block) if low < start + block and start < high]


def loops_over_lanes(node, plan, lengths, lanes):
    """Whether blocks `plan` {axis: block} of the kernel axes `lengths` walk the dimension over the lanes of every tensor
    `node` has in the scratchpad from lane 0 at each step, whole or by whole lane rounds; or, of one it only reads, by
    equal parts of a lane round; or, as XLA does, from any lane of one of whole lane rounds it repeats along another axis
    or of a single row it folds one into; but for a gather of single elements."""
    from torch._inductor.virtualized import V

    assigned = _get_plan()
    j = assigned and assigned.index.get(node.get_name())
    if j is None:
        return True
    written, real = assigned.writes.get(j, set()), V.graph.scheduler.mutation_real_name
    held = assigned.reads.get(j, set()) | written
    axes = [p for p, n in lengths.items() if n != 1]
    for sub in node.get_nodes():
        for name, walk in (*_walks(sub), *_walks(sub, merged=True)):
            name = real.get(name, name)
            loops = _along([lengths[p] for p in axes], [(n, step) for n, step in walk.axes or () if n != 1])
            if name not in held or [n for n, _ in loops] != [lengths[p] for p in axes]:
                continue
            at = slot_layout(name)
            taken = {p: plan[p] * abs(step) // at.step for p, (_, step) in zip(axes, loops) if step and (
                at.step % step == 0 and plan[p] * step % at.step == 0)}
            parts = [p for p, (_, step) in zip(axes, loops)
                     if not walk.picks and p in taken and (
                         name not in written and lanes % taken[p] == 0
                         or at.element(abs(step)) == 1 and (at.rows == 1 or name not in written and at.columns % lanes == 0)
                         and any(not along for _, along in loops))]
            if any(at.element(start) % at.columns % lanes for p, (n, step) in zip(axes, loops) if p not in parts
                   for start in _tile_starts(n, step, plan[p], walk.live)):
                return False
    return True


def readers(names):
    """How each kernel of the graph that reads the buffers `names`, one tensor, walks it: [{"loops": [[size, elements a
    step]], "reduced": the same of those it folds}], longest step first, a loop as long as the load's masks leave
    it; one that is no such step (a reshape's, of two dimensions that do not lie in a row) is left out. A
    hand-written kernel's walk is not known: it is {"loops": [], "reduced": [], "lanes": step}, the step of the
    dimension it takes over the lanes, also where the tensor comes to it through elementwise ops of other
    kernels. Found once for a tensor while no kernel's loops change."""
    from torch._inductor.virtualized import V

    scheduler = V.graph.scheduler
    if scheduler is None or scheduler.current_node is None:
        return []
    real = scheduler.mutation_real_name
    names = frozenset(real.get(name, name) for name in names)
    subs = [sub for node in scheduler.nodes for sub in node.get_nodes()]
    loops = [*subs, *(getattr(sub, "_body", None) for sub in subs)]
    seen, found = getattr(scheduler, "npu_readers", ((), {}))
    if len(seen) != len(loops) or any(a is not b for a, b in zip(seen, loops)):
        scheduler.npu_readers = loops, found = loops, {}
    if names not in found:
        found[names] = [walked for sub in subs for name, walked in _loop_steps(sub) if real.get(name, name) in names]
        found[names] += [{"loops": [], "reduced": [], "lanes": step}
                         for step in sorted(_lane_steps(names, scheduler.nodes))]
    return list(found[names])


def _lane_steps(names, nodes):
    """The steps, in the buffers `names`, of the dimension a hand-written kernel of `nodes` takes over the lanes: the
    last of the tensor it is handed, as XLA lays a custom call's operands. A buffer read whole for each element of
    one computed from it has the step its loop has there; a slice, a mask, a fold or a store at an index ends the
    way."""
    from torch._inductor import ir
    from torch._inductor.loop_body import LoopBody, MemoryUsageType
    from torch._inductor.virtualized import V
    from torch.utils._sympy.functions import Identity

    hint, real = V.graph.sizevars.optimization_hint, V.graph.scheduler.mutation_real_name
    subs, seen = [sub for node in nodes for sub in node.get_nodes()], {}

    def steps(body, entry):
        """{loop variable: elements a step} of an access, None unless each loop takes such a step, whole."""
        index = sympy.expand(sympy.sympify(body.indexing_exprs[entry.index_name]).replace(Identity, lambda x: x))
        variables, bounds = body.vars[0], _mask_bounds(body, entry.buffer_name, entry.index_name)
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
    """(buffer, readers' entry) of each load of a scheduler node: by its loop body's indices, or a template's layouts."""
    from torch._inductor.loop_body import LoopBody
    from torch._inductor.virtualized import V

    hint, body = V.graph.sizevars.optimization_hint, getattr(node, "_body", None)
    if node.is_template():
        for x in node.node.inputs:
            layout = x.get_layout()
            steps = [(int(hint(n)), int(hint(step))) for n, step in zip(layout.size, layout.stride)]
            yield x.get_name(), {"loops": _longest_first(steps), "reduced": []}
    elif isinstance(body, LoopBody):
        if body not in _LOADS:
            _LOADS[body] = list(_body_steps(body))
        yield from _LOADS[body]


def _longest_first(steps):
    return sorted(([n, step] for n, step in steps if n != 1 and step), key=lambda x: -abs(x[1]))


def _body_steps(body):
    """The _loop_steps of the loop body `body`: found once, since every buffer asked for looks through every node and a
    node whose loops change gets another body."""
    from torch._inductor.loop_body import MemoryUsageType
    from torch._inductor.virtualized import V
    from torch.utils._sympy.functions import Identity

    hint = V.graph.sizevars.optimization_hint
    for entry in body.memory_usage[MemoryUsageType.LOAD]:
        index = sympy.expand(sympy.sympify(body.indexing_exprs[entry.index_name]).replace(Identity, lambda x: x))
        bounds, loops, reduced = _mask_bounds(body, entry.buffer_name, entry.index_name), [], []
        for steps, variables, sizes in zip((loops, reduced), body.vars, body.sizes):
            for v, n in zip(variables, sizes):
                step, n = index.coeff(v), int(hint(n))
                if step.is_Integer and v not in (index - step * v).free_symbols:
                    low, high = bounds.get(v, (0, n))
                    steps.append((min(high, n) - max(low, 0), int(step)))
        yield entry.buffer_name, {"loops": _longest_first(loops), "reduced": _longest_first(reduced)}


def _accesses(node, reads):
    """{buffer: bytes} `node` reads (or writes), upstream's count: a fused node's accesses together, at most the buffer,
    none of one that stays inside it and no read of one it makes; a template reads its inputs whole. A mutated buffer
    goes by its own name; a dependence that only orders is no access."""
    from torch._inductor.dependencies import WeakDep
    from torch._inductor.virtualized import V

    kinds = {"include_reads": reads, "include_writes": not reads}
    made, parts = node.get_buffer_names() if reads else (), Counter()
    for sub in node.get_nodes():
        parts.update(sub.get_read_write_buffer_accesses(**kinds))
    whole = node.get_read_write_buffer_accesses(**kinds)
    for sub in node.get_nodes() if reads else ():
        for x in sub.node.inputs if sub.is_template() else ():
            size = V.graph.sizevars.optimization_hint(V.graph.get_numel(x.get_name()), fallback=0)
            whole[x.get_name()] = parts[x.get_name()] = int(size) * x.get_dtype().itemsize
    out = {}
    for dep in node.read_writes.reads if reads else node.read_writes.writes:
        if not isinstance(dep, WeakDep) and dep.name not in made and (dep.name in whole or not whole):
            name = V.graph.scheduler.mutation_real_name.get(dep.name, dep.name)
            out[name] = max(out.get(name, 0), min(whole.get(dep.name, 0), parts[dep.name]))
    if (_splits_an_input(node) or not reads and _sorts_or_scans(node)
            or reads and _kernel_attribute(node, "fills_and_scatters", False)):
        return dict.fromkeys(out, 0)
    picked = {name: _at_elements(node, name, reads) for name in out}
    written = {V.graph.scheduler.mutation_real_name.get(dep.name, dep.name): None for dep in node.read_writes.writes}
    scattered = [name for name in written if _at_elements(node, name, reads=False)]
    uncounted = scattered[:1] if reads else scattered[1:]
    return {name: 0 if name in uncounted else picked[name] or reads and _sliced(node, name)
            or _tiled(node, name, size) for name, size in out.items()}


def _splits_an_input(node):
    """Whether `node` takes one half of each 64-bit element of a graph input, an integer's or a complex number's: XLA's
    X64SplitLow or X64SplitHigh, a custom call whose bytes its cost analysis does not know."""
    from torch._inductor.virtualized import V

    from pytorchsim.frontend.inductor import complex_input

    read, written = ({dep.name for dep in deps} for deps in (node.read_writes.reads, node.read_writes.writes))
    if (len(read) != 1 or len(written) != 1 or not read <= V.graph.graph_inputs_original.keys()
            or not _only_copies(node, {"bitwise_right_shift"})):
        return False
    source, half = V.graph.graph_inputs_original[min(read)], V.graph.get_buffer(min(written))
    if complex_input.holds_planes(source):
        elements = [int(V.graph.sizevars.optimization_hint(V.graph.get_numel(name))) for name in (*read, *written)]
        return elements[0] == 2 * elements[1]
    return source.get_dtype().itemsize == 8 and half.get_dtype().itemsize == 4


def _constant_bytes(node):
    """The bytes of the constant that is an operand of XLA's op for `node`, no part of a fusion's computation: what a
    broadcast fills a tensor with, what a scan or a reduction starts at, but for a sum of elements under 32 bits, which
    is fused with their conversion, and what a custom fusion or a reduction of windows takes, by its Triton function's
    `takes_a_constant`."""
    from torch._inductor import ir
    from torch._inductor.loop_body import LoopBody

    from pytorchsim.frontend.inductor import kernel_order

    body = getattr(node, "_body", None)
    if isinstance(body, LoopBody):
        ops = {op for op, n in body.op_counts.items() if n}
        summed = any(x.target == "reduction" and x.args[-2] == "sum" and x.args[1].itemsize < 4 for x in body.get_nodes())
        alone = ops <= FREE_OPS and not summed and (node.is_reduction() or not ops & {"load", "index_expr"})
        taken = alone or isinstance(getattr(node.node, "data", None), ir.Scan)
    else:
        taken = _kernel_attribute(node, "takes_a_constant", False)
    return kernel_order.tiled_bytes([1], [1], 4) if taken else 0


def _sorts_or_scans(node):
    """Whether `node` is a cumulative op, or a hand-written kernel its function's `sorts` says to be a sort of values
    with their places. XLA counts no bytes for the results of a sort or scan that has several, which take the operands'
    place."""
    from torch._inductor import ir

    return (isinstance(getattr(getattr(node, "node", None), "data", None), ir.Scan)
            or _kernel_attribute(node, "sorts", False))


def _at_elements(node, name, reads):
    """The bytes XLA counts for buffer `name` of which `node` reads, or writes, an element at an index for each of its
    positions: element_bytes, written ones of a 64-bit type those of one of its halves. None where it does not, and for
    a gather of the SparseCores (_is_offloaded_gather), whose tiles the TensorCore does not move."""
    from torch._inductor.loop_body import LoopBody, MemoryUsageType
    from torch._inductor.virtualized import V

    hint, itemsize = V.graph.sizevars.optimization_hint, V.graph.get_dtype(name).itemsize
    for sub in node.get_nodes():
        body = getattr(sub, "_body", None)
        if not isinstance(body, LoopBody) or _is_offloaded_gather(sub):
            continue
        sizes = {v: int(hint(n)) for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns)}
        for entry in body.memory_usage[MemoryUsageType.LOAD if reads else MemoryUsageType.STORE]:
            index = body.indexing_exprs[entry.index_name]
            if (V.graph.scheduler.mutation_real_name.get(entry.buffer_name, entry.buffer_name) == name
                    and index in body.indirect_vars and not is_steady(body, index, sizes)):
                picked = [n for n in sizes.values() if n != 1] or [1]
                return element_bytes(picked, itemsize if reads else min(itemsize, 4))
    return None


def _sliced(node, name):
    """The bytes XLA counts for buffer `name` where `node` reads slices of it or rows an index picks (_picked): each
    slice's whole tiles, and once the whole for all that read it otherwise; they may be more than the buffer has. The
    whole where the slices are of a concatenation of it (_is_joined), None where it reads neither."""
    from torch._inductor.virtualized import V

    real = V.graph.scheduler.mutation_real_name
    slices, picked, others = set(), set(), False
    for walk in (walk for b, walk in _kernel_walks(node) if real.get(b, b) == name):
        if _picks(walk) and (size := _picked(name, walk)):
            picked.add((size, walk.offset, tuple(walk.axes)))
            continue
        if walk.axes is None or walk.steady or walk.picks:
            return None
        axes = _sliced_axes(name, walk)
        if axes is not None:
            slices.add((walk.offset + (walk.live[0] if walk.live else 0), axes))
        else:
            others = True
    itemsize = V.graph.get_dtype(name).itemsize
    if not slices and not picked:
        return None
    if slices and _is_joined(node, name):
        return _tiled_bytes(name)
    parts = sum(slice_bytes(*zip(*axes), itemsize) for _, axes in slices)
    parts += sum(size for size, *_ in picked)
    return parts + others * _tiled_bytes(name)


def _is_joined(node, name):
    """Whether `node` computes a concatenation of buffer `name`, not of slices of it: XLA pads each operand and takes the
    maximum, and counts all of what a pad reads, also where only a slice of the result is used. What is made while the
    concatenation is lowered, an operand computed for it, has no node of its own: the last of its origins is the cat."""
    import torch
    from torch._inductor.virtualized import V

    from pytorchsim.frontend.inductor import fusion_order, scheduling

    def made_from(buffer):
        origin = None if buffer in inputs else V.graph.get_buffer(buffer).get_origin_node()
        return inputs.get(buffer) if origin is None else fusion_order.source(origin)

    inputs = {n.name: n for n in V.graph.graph.nodes if n.op == "placeholder"}
    source = made_from(name)
    join = max(V.graph.get_buffer(name).origins, default=None) if source is None else None
    for sub in (sub for sub in node.get_nodes() if sub.node is not None and sub.node.get_origin_node() is not None):
        read = {made_from(buffer) for buffer in sub.used_buffer_names() - sub.get_buffer_names()}
        left, seen = [(sub.node.get_origin_node(), False)], set()
        while left:
            n, joined = left.pop()
            if joined and n is source or n is join and n.target is torch.ops.aten.cat.default:
                return True
            if (n, joined) in seen or n in read:
                continue
            seen.add((n, joined))
            joined = n.target is torch.ops.aten.cat.default or joined and n.target not in scheduling.SLICING_OPS
            left += [(fusion_order.source(x), joined) for x in n.all_input_nodes]
    return False


def _sliced_axes(name, walk):
    """The axes ((size, step), ...) of the slice `walk` reads of buffer `name`, in the order of its slot where that is not
    the memory's, with (1, step) for each dimension of the slot it takes one index of, or of each pair along it one
    element; None where it reads the whole."""
    from torch._inductor.virtualized import V

    axes = tuple((n, step) for n, step in _live_axes(walk) if step and n != 1)
    if math.prod(n for n, _ in axes) >= int(V.graph.sizevars.optimization_hint(V.graph.get_numel(name))):
        return None
    at, (sizes, strides, _) = slot_layout(name), slot_shape(name)
    if at and not at.in_memory_order and (laid := _in_slot_order(walk._replace(axes=axes), at)):
        axes, strides = tuple(laid.axes), [math.prod(sizes[i + 1:]) for i in range(len(sizes))]
    along = lambda n, stride: [step for m, step in axes if step < stride * n and stride < step * m]
    axes += tuple((1, stride) for n, stride in zip(sizes, strides)
                  if n != 1 and min(along(n, stride), default=math.inf) > stride)
    return axes if len(axes) > 1 or _is_a_vector(name) else (*axes, (1, math.prod(sizes)))


def _ranked(name, axes):
    """The sizes and the strides of a part of buffer `name` walked by `axes`: of two dimensions at least where the
    buffer has them (_is_a_vector), as the tiles of a tensor of one dimension are others than those of a single row."""
    return zip(*axes, *[(1, 1)] * (not axes if _is_a_vector(name) else 2 - len(axes)))


def _picked(name, walk):
    """The bytes XLA counts for the rows `walk` picks of buffer `name` by an index, by the slot's layout; None where no
    dimension of the slot is the picked one."""
    from torch._inductor.virtualized import V

    sizes, strides, assigned = slot_shape(name)
    at = next((d for d, stride in enumerate(strides) if stride == walk.steady and sizes[d] != 1), None)
    rows = [n for n, step in walk.axes if step == walk.steady and n != 1]
    order = range(len(sizes), 0, -1) if assigned else strides
    return None if at is None else picked_bytes(rows, sizes, order, at, V.graph.get_dtype(name).itemsize)


def _tiled(node, name, size):
    """The bytes XLA counts for `size` bytes `node` accesses of buffer `name`: whole tiles of the tensor, or of the part
    of it a kernel that takes less walks."""
    from torch._inductor.virtualized import V

    layout = getattr(V.graph.try_get_buffer(name), "layout", None)
    if not size or not hasattr(layout, "stride"):
        return size
    real, itemsize, whole = V.graph.scheduler.mutation_real_name, layout.dtype.itemsize, _tiled_bytes(name)
    if size >= int(V.graph.sizevars.optimization_hint(V.graph.get_numel(name))) * itemsize:
        return whole
    shapes = [_live_axes(walk) for b, walk in _kernel_walks(node) if real.get(b, b) == name and walk.axes]
    axes = [[(n, step) for n, step in shape if step] for shape in shapes]
    padding = [tiled_bytes(*_ranked(name, shape), itemsize) / (math.prod(n for n, _ in shape) * itemsize)
               for shape in axes if shape]
    return min(whole, int(size * max(padding, default=1)))


def _tiled_bytes(name):
    """The bytes of buffer `name` in whole tiles of its slot's layout, an assigned one's unit dimensions too."""
    from torch._inductor.virtualized import V

    sizes, strides, assigned = slot_shape(name)
    if _is_a_vector(name):
        sizes, strides, assigned = [math.prod(sizes)], [1], False
    elif len(sizes) < 2:
        sizes, strides = [1, *sizes], [math.prod(sizes), *strides]
    elif part := _picked_row(name):
        return part
    itemsize = V.graph.get_dtype(name).itemsize
    return slice_bytes(sizes, range(len(sizes), 0, -1), itemsize) if assigned else tiled_bytes(sizes, strides, itemsize)


def _picked_row(name):
    """The bytes of buffer `name` where a loop makes it of one index of the last dimension of a tensor of pairs, a slice
    whose dimensions it keeps; None for any other."""
    from torch._inductor.virtualized import V

    from pytorchsim.frontend.inductor import scheduling

    scheduler = V.graph.scheduler
    real, buffer = scheduler.mutation_real_name, V.graph.try_get_buffer(name)
    if name in V.graph.graph_inputs or not scheduling.picks_a_row(buffer):
        return None
    for node in (sub for group in scheduler.nodes for sub in group.get_nodes() if not sub.is_template()):
        if name in {real.get(dep.name, dep.name) for dep in node.read_writes.writes}:
            read = {(b, tuple(walk.axes)): walk for b, walk in _walks(node) if real.get(b, b) != name and walk.axes}
            if len(read) == 1:
                [((source, _), walk)] = read.items()
                axes = _sliced_axes(real.get(source, source), walk)
                return axes and slice_bytes(*zip(*axes), V.graph.get_dtype(name).itemsize)
    return None


def _comes_of_a_reshape(name):
    """Whether a kernel of its own gives buffer `name`, all of whose dimensions but one are 1, its dimensions, copying
    elements of another, a vector too or for a concatenation; or whether a loop computes it of such a buffer."""
    from torch._inductor.virtualized import V

    scheduler = V.graph.scheduler
    real = lambda x: scheduler.mutation_real_name.get(x, x)
    elements = lambda x: int(V.graph.sizevars.optimization_hint(V.graph.get_numel(x)))
    made = {}
    for group in scheduler.nodes:
        for node in group.get_nodes():
            for dep in node.read_writes.writes:
                made.setdefault(real(dep.name), (group, node))
    left, seen = [name], {name}
    while left:
        name = left.pop()
        group, node = made.get(name, (None, None))
        if node is None or node.is_template() or node.is_reduction():
            continue
        read = {real(dep.name) for dep in node.read_writes.reads} - {name}
        if len(group.get_nodes()) == len(node.read_writes.reads) == len(read) == 1 and _only_copies(group):
            if sum(n != 1 for n in slot_shape(*read)[0]) < 2 or any(
                    "pad" in _computes(body) for other in scheduler.nodes
                    if name in {real(dep.name) for dep in other.read_writes.reads}
                    for body, *_ in _loops(other.get_nodes())):
                return True
            continue
        more = [x for x in read - seen - {*V.graph.graph_inputs}
                if elements(x) > 1 and sum(n != 1 for n in slot_shape(x)[0]) == 1]
        seen.update(more)
        left += more
    return False


def _is_a_vector(name):
    """Whether buffer `name` has one dimension in XLA's program: it does where one of its dimensions alone is over 1, but
    an input or a result of the graph has the dimensions it has here, and so has what the one kernel that reads it gets
    by a loop over such a tensor, element by element: XLA folds the reshape to one dimension into its only reader. What
    _comes_of_a_reshape has them too."""
    from torch._inductor.virtualized import V

    scheduler = V.graph.scheduler
    real = lambda x: scheduler.mutation_real_name.get(x, x)
    elements = lambda x: int(V.graph.sizevars.optimization_hint(V.graph.get_numel(x)))
    name, kept = real(name), {*V.graph.graph_inputs, *map(real, V.graph.get_output_names())}
    sizes = slot_shape(name)[0]
    if len(V.graph.get_buffer(name).get_size()) > 1 and sum(n != 1 for n in sizes) < 2 and _comes_of_a_reshape(name):
        return False
    if len(sizes) < 2:
        return True
    if name in kept or sum(n != 1 for n in sizes) > 1:
        return False
    names = lambda deps: {real(dep.name) for dep in deps}
    if sum(name in names(node.read_writes.reads) - names(node.read_writes.writes) for node in scheduler.nodes) != 1:
        return True
    taken = {real(x) for group in scheduler.nodes if name in names(group.read_writes.writes)
             for node in group.get_nodes() if not node.is_template() for x in names(node.read_writes.reads)}
    return not any(x in kept and hasattr(V.graph.try_get_buffer(x), "layout") and elements(x) == elements(name)
                   and len(slot_shape(x)[0]) > 1 for x in taken)


def _in_windows(node, reads, writes, machine):
    """({buffer: bytes} of `reads`, of `writes`) of a dot of `node` by the windows XLA has it in: a factor again for each
    window that reads it, a buffer both are made of for each of the two, and the last window whole."""
    from torch._inductor.virtualized import V

    if (dot := _dot(node)) is None:
        return {}, {}
    at, (_, _, k), fused = dot
    real, (a, b) = V.graph.scheduler.mutation_real_name, (x.get_name() for x in node.get_nodes()[at].node.inputs[-2:])
    first, second, output, parts, part, *_ = _dot_trips(node, dot, machine)
    deep = parts * part / math.ceil(k / config.CONFIG_MACHINE.vector_lanes)
    size = lambda name: V.graph.sizevars.optimization_hint(V.graph.get_numel(name))
    taken = Counter({real.get(b, b): second})
    for name in {real.get(name, name) for name in {dep.name for sub in fused for dep in sub.read_writes.reads} or {a}}:
        taken[name] += first
    made = _made_elements(node.get_nodes()[at])
    return ({name: int(reads[name] * trips * deep) for name, trips in taken.items() if name in reads},
            {name: int(writes[name] * output) for name in writes if size(name) == made})


def _loops(nodes):
    """(loop body, elements it runs over, elements it leaves) of each loop nest of the scheduler nodes `nodes`."""
    from torch._inductor.loop_body import LoopBody
    from torch._inductor.scheduler import SchedulerNode
    from torch._inductor.utils import sympy_product
    from torch._inductor.virtualized import V

    for sub in node.get_nodes():
        if isinstance(sub, SchedulerNode) and isinstance(sub._body, LoopBody):
            kept, reduced = (V.graph.sizevars.optimization_hint(sympy_product(r), fallback=1) for r in sub.get_ranges())
            yield sub._body, int(kept * reduced), int(kept)


def _computes(body):
    """The op of each node of loop `body` that computes on tensors' elements, not on where they lie, which XLA states by
    the shapes; "pad" for a load where the tensor ends before the loop, as the parts of a concatenation do."""
    lies, masked = set(), [block.graph for name, block in body.subblocks.items() if name.startswith("masked_subblock")]
    for node in body.get_nodes():
        feeds = [x for x in node.all_input_nodes if x.op != "placeholder" and x.target not in ("constant", "get_index")]
        if node.op != "call_method":
            continue
        if node.target == "index_expr" or feeds and lies.issuperset(feeds):
            lies.add(node)
        else:
            yield "pad" if node.target == "load" and node.graph in masked else node.target


def _rounded_products(body, made):
    """The products of two bf16 tensors the loop `body` sums in fp32, a matmul XLA makes a loop: it rounds each, in two
    ops more, the reduce-precision and a conversion. `made`: _value_types."""
    import torch

    def halves(n):
        while n.target == "to_dtype" and made.get(n.args[1]) == torch.float32:
            n = n.args[1]
        return n.target == "to_dtype" and made.get(n.args[1]) == torch.bfloat16

    return {n for n in body.get_nodes() if n.target == "mul" and made.get(n) == torch.float32
            and n.args[1] is not n.args[2] and all(halves(x) for x in n.args[1:])
            and any(user.target == "reduction" for user in n.users)}


def _free_conversions(body, made, converted):
    """The conversions of the loop `body` that are no op in XLA: to the type a value has (`made`: _value_types), and of
    the elements another loop of the kernel reads and converts too, `converted` so far."""
    place = {v: sympy.Symbol(f"loop{i}") for i, v in enumerate(itertools.chain(*body.vars))}
    for n in body.get_nodes():
        if n.target != "to_dtype":
            continue
        x = n.args[1]
        if made.get(x) == made.get(n):
            yield n.target
            continue
        while x.target == "to_dtype" and made.get(x.args[1]) == made.get(x):
            x = x.args[1]
        if x.target == "load":
            index = sympy.sympify(body.indexing_exprs[x.args[2].args[0]]).xreplace(place)
            key = (x.args[1], index, made.get(n), str(body.sizes))
            if key in converted:
                yield n.target
            converted.add(key)


def _once(body):
    """The ops of the loop `body` on single elements alone, a constant or an element at a fixed place, which XLA leaves
    out of the loop (scheduling._scalars): their names."""
    found, walked = {}, set(itertools.chain(*body.vars))
    for n in body.get_nodes():
        if n.op == "call_method" and (
                n.target == "constant" or n.target == "load" and (
                    not walked & body.indexing_exprs[n.args[2].args[0]].free_symbols)
                or n.target not in FREE_OPS and all(x in found for x in n.all_input_nodes if x.op != "placeholder")):
            found[n] = n.target
    return [op for op in found.values() if op not in FREE_OPS]


def _compute_seconds(node, machine):
    """The node's operations at the machine's peak rates, one cycle at least: each arithmetic op of a loop once per
    element (a reduction once per element it folds in), and upstream's flop count of a template or an extern call, from
    the ops a user kernel was lowered from."""
    from torch._inductor.fx_utils import count_flops_fx

    if _kernel_attribute(node, "is_a_call", False):
        return 1 / machine.clock
    stated = _kernel_attribute(node, "flops", None)
    flops, transcendentals, widened = stated(node.node.kwargs) if stated else 0, 0, set()
    for sub in node.get_nodes():
        for body, elements, kept in _loops([sub]):
            made = _value_types(body)
            ops = body.op_counts - Counter(_once(body)) - Counter(_free_conversions(body, made, widened))
            transcendentals += elements * sum(n for op, n in ops.items() if op in TRANSCENDENTAL_OPS)
            flops += elements * sum(n for op, n in ops.items() if op not in FREE_OPS | TRANSCENDENTAL_OPS)
            flops += (elements - kept) * ops["store_reduction"]
            flops += 2 * elements * len(_rounded_products(body, made))
    for sub in node.get_nodes():
        if sub.is_template() or sub.is_extern():
            flops += sub.estimate_flops() or sum(count_flops_fx(origin) or 0 for origin in sub.node.origins)
    return max(1 / machine.clock, flops / machine.flops, transcendentals / machine.transcendentals,
               _dot_seconds(node, machine))


def _dot(node):
    """(the index of the dot template in `node`'s nodes, its M, N and K, the nodes fused into its first factor), or
    None."""
    from torch._inductor.virtualized import V

    nodes, hint = node.get_nodes(), V.graph.sizevars.optimization_hint
    at = next((i for i, sub in enumerate(nodes) if sub.is_template()), None)
    if at is None or len(nodes[at].node.inputs) < 2:
        return None
    a, b = nodes[at].node.inputs[-2:]
    a, b = (x.get_layout().size for x in (a, b))
    if not 2 <= len(b) <= 3 or not len(b) <= len(a) <= len(b) + 1:
        return None
    m, n, k = (int(hint(x)) for x in (math.prod(a[len(b) - 2:-1]), b[-1], a[-1]))
    fused = next((group for _, sides, group in _template_inputs(nodes, at) if sides == "mk"), [])
    return at, (m, n, k), fused


def _dot_trips(node, dot, machine):
    """(how often the windows of a `_dot` of `node` read its first factor, its second, what they write of its output to
    what that has, the windows of K, the lane rounds of each) (window_trips), by what its slots have over the lanes, the
    heads, and the columns a head has over the lanes in whole registers to its own. Where M is over the lanes in both the
    first and the output, XLA takes the second factor first, its N for M. Of rows in parts_of two dimensions a window has
    one of the inner: 8 chunks of a first factor whose lanes hold those one after another, and the output counts once."""
    from torch._inductor.virtualized import V

    from pytorchsim.frontend.inductor.matmul_window import heads_of, parts_of, rows_over_lanes

    at, (m, n, k), fused = dot
    nodes, real, walks = node.get_nodes(), V.graph.scheduler.mutation_real_name, list(_kernel_walks(node))
    hint, batch = V.graph.sizevars.optimization_hint, math.prod(nodes[at].node.inputs[-1].get_size()[:-2])
    size = lambda name: int(hint(V.graph.get_numel(name))) // int(hint(batch))
    a, b = (x.get_name() for x in nodes[at].node.inputs[-2:])
    behind = [name for sub in fused for name, _ in _walks(sub)] or [a]
    read = [name for name in dict.fromkeys(real.get(name, name) for name in behind)
            if name not in node.get_buffer_names() and size(name) in (k, m * k)]
    made = [name for sub in nodes[:at - 1 if at else None:-1] for x in sub.get_buffer_names()
            if size(name := real.get(x, x)) == m * n]

    def side(pair, names, unsaid):
        rows = int(hint(batch)) * dict(m=m, k=k)[pair[0]]
        over = (rows_over_lanes(name, True, walks, rows) for name in names)
        return next((pair[not turned] for turned in over if turned is not None), unsaid)

    firsts = [name for name in read if size(name) == m * k] if fused else [a]
    first, second, output = side("mk", firsts, "k"), side("kn", [b], "k"), side("mn", made, "n")
    heads = heads_of(node, n) if len(nodes[at].node.get_size()) == 2 else 1
    if first == output == "m":
        second, first, output, *window = window_trips(
            n, m, k, machine, second.replace("n", "m") + "nn", (0, len(read)), batch=int(hint(batch)))
        return first, second, output, *window, heads, 1
    outer, inner = parts_of(node, m) if int(hint(batch)) == heads == 1 else (1, m)
    groups = inner if outer > 1 else 1
    further = sum(8 if groups > 1 and slot_layout(name).inner_step != groups else 1 for name in read)
    first, second, output, *window = window_trips(
        m, n, k, machine, first + second + output, (further, 0), heads, groups, int(hint(batch)))
    lanes, width = int(config.CONFIG_MACHINE.vector_lanes), n // heads
    padded = math.ceil(width / lanes) * lanes / width if heads > 1 and output == "n" else 1
    return first, second, output if groups == 1 else 1, *window, heads, padded


def _dot_seconds(node, machine):
    """XLA's vector time of a dot fusion: what is fused into its first factor once for each window of N, the rest once,
    a sum of the output for each lane round of K; of the factors, a load an element each time one is read and half a one
    to place the first, for each head again, as a window has one. Products take one unit of a cycle, sums the other, the
    rest either (VECTOR_OPS), a chunk of a register of every lane each. A hand-written kernel states its own (`units`)."""
    rate = lambda units: max(units[0], units[1], sum(units) / 2) / machine.transcendentals
    if stated := _kernel_attribute(node, "units", None):
        return rate(stated(node.node.kwargs, machine))
    if (dot := _dot(node)) is None:
        return 0
    at, (m, n, k), fused = dot
    (trips, again, held, parts, part, heads, padded), nodes = _dot_trips(node, dot, machine), node.get_nodes()
    ahead = set(fused)
    made = _made_elements(nodes[at])
    batch, k = made // (m * n), parts * part * config.CONFIG_MACHINE.vector_lanes
    read = (_loads_and_roundings(node, fused, batch * max(m, k)) if fused else 1) + 0.5 * heads
    units = [0, held * padded * made * parts * (part - 1), batch * k * read * m * trips
             + batch * k * n * again + made * parts * (parts > 1)]
    for sub in nodes:
        for body, elements, _ in _loops([sub]):
            for op, count in body.op_counts.items():
                taken = VECTOR_OPS.get(op, (0, 0, op not in FREE_OPS)) if sub not in ahead or op not in (
                    "load", "store") else (0, 0, 0)
                units = [u + t * count * elements * (trips if sub in ahead else 1) for u, t in zip(units, taken)]
    return rate(units)


def _loads_and_roundings(node, fused, side):
    """The units an element of a dot's first factor takes beside the ops of the nodes `fused` into it: a load of each
    tensor of more elements than a `side` of it has, none of one repeated along the other, and a rounding of each op in bf16, done in f32;
    none of these where the tensors are matrices, as dots make them: XLA moves the reshape behind the ops."""
    import torch
    from torch._inductor.virtualized import V

    hint, own, loads, rounded = V.graph.sizevars.optimization_hint, node.get_buffer_names(), set(), 0
    for body, _, _ in _loops(fused):
        dtypes = {}
        for op in body.root_block.graph.nodes:
            if op.target == "load":
                dtypes[op] = V.graph.get_dtype(op.args[1])
                if op.args[1] not in own and int(hint(V.graph.get_numel(op.args[1]))) > side:
                    loads.add(op.args[1])
            elif op.target == "to_dtype":
                dtypes[op] = op.args[2]
            elif taken := {dtypes[x] for x in op.all_input_nodes if x in dtypes}:
                dtypes[op] = torch.bfloat16 if taken == {torch.bfloat16} else torch.float32
                rounded += taken == {torch.bfloat16} and op.target not in FREE_OPS
    matrices = all(len(V.graph.get_buffer(name).get_layout().size) == 2 for name in loads)
    return len(loads) + rounded * (not matrices)


def _made_elements(sub):
    """How many elements the result of `sub` has."""
    from torch._inductor.utils import sympy_product
    from torch._inductor.virtualized import V

    return int(V.graph.sizevars.optimization_hint(sympy_product(sub.node.get_layout().size)))


def window_trips(m, n, k, machine, lanes="kkn", behind=(0, 0), heads=1, groups=1, batch=1):
    """How often a dot reads its first factor, its second and its output in the windows XLA estimates before it assigns
    memory, the last one counted whole, then the windows of K and the lane rounds each takes. Where all of N and K fit
    the window's share of a kernel's scratchpad, a window takes what they leave of M, 16 chunks a step; else, where all
    of M and N fit, of K; else of N, once more the first factor for each: what the least window of all of K leaves, two
    chunks of each side along K and the chunks `behind` A and B, of the tensors a side is computed from. `lanes`: the
    dimensions of A, B and the output over them; a window of N stays in one of the `heads`, one of M in a `groups`. Of a
    `batch` of products a window has as many whole ones as the scratchpad holds beside the least window."""
    over, n = int(config.CONFIG_MACHINE.vector_lanes), n // heads
    budget = int(machine.scoped // CHUNK_BYTES * WINDOW_SHARE)
    chunks = lambda size, over_lanes: math.ceil(size / (over if over_lanes else 8))
    first, second = (chunks(k, side == "k") for side in lanes[:2])
    step, count = 1 if lanes[1] == "n" else 16, chunks(n, lanes[1] == "n")
    made = 2 if "n" != lanes[2] or step == 1 else 2 * 8 / over
    left = budget - (2 + behind[0]) * first - (2 + behind[1]) * second - 2
    each = chunks(m, lanes[0] == "m") * first + chunks(n, lanes[1] == "n") * second
    each += chunks(m, lanes[2] == "m") * chunks(n, lanes[2] == "n")
    if batch > 1 and left >= each:
        window = min(left // each, batch)
        held = math.ceil(batch / window) * window / batch
        return held, held, held, 1, math.ceil(k / over)
    fit = left // (2 * second + made)
    depth = math.ceil(k / over)
    if fit >= count:
        left = budget - (2 + behind[0]) * first - (2 * second + made) * count
        taken = 2 * first * (8 / over if lanes[0] == "m" else 1) + made * count * (8 / over if lanes[2] == "m" else 1)
        if left >= taken:
            size = math.ceil(m / groups / 8)
            window = min(max(int(left // taken) // 16 * 16, 16), size)
            held = math.ceil(size / window) * window / size
            return held, 1, held, 1, depth
        fit = count
    window, rows = max(fit // step * step, step), math.ceil(m / 8)
    trips = math.ceil(count / window)
    least = [chunks(size, side != "k") for size, side in zip((m, n), lanes)]
    each = sum(size * (1 if side == "k" else over // 8) for size, side in zip(least, lanes))
    part = (budget - 2 * rows * math.ceil(n / over) - 3 * sum(least)) // each
    if part > 0 and math.ceil(depth / part) < trips * math.ceil(rows / 16):
        return 1, 1, 1, math.ceil(depth / part), min(part, depth)
    held = max(trips * window / count, 1)
    return trips, held, held, 1, depth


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
        held = slot_layout(name) is not None
        values.append(Value(
            name, span * itemsize,
            scratchpad.argument_lane_bytes(target, *slot_shape(name), itemsize) * target.vector_lanes
            if held else span * itemsize,
            max((axis for axis in axes if axis[1] > 1), default=(1, 1))[1], is_input, name in returned,
            name in V.graph.graph_inputs and name not in returned and not written and _is_weight(name, nodes),
            int(hint(sympy_product(layout.size))) <= 1))
    return values


def _is_weight(name, nodes):
    """Whether every reader of `name` is a contraction template that takes it as its second operand,
    the last of its inputs (addmm's bias comes first)."""
    readers = [sub for node in nodes for sub in node.get_nodes() if any(d.name == name for d in sub.read_writes.reads)]
    return bool(readers) and all(
        sub.is_template() and name in [x.get_name() for x in sub.node.inputs[-2:]]
        and name not in [x.get_name() for x in sub.node.inputs[:-2]]
        and V.graph.sizevars.optimization_hint(sub.node.get_layout().size[-2]) > 1 for sub in readers)


def _loop_buffers(node, kernel, nodes):
    """(Those of its buffers the loop the v6e has for `node` takes a part at a time to or from HBM: its results and what
    it reads row by row of a result's size, in HBM all their life; those it keeps a copy of in VMEM, laid in HBM: what a
    kernel of its own copies, and another that others read too)."""
    from pytorchsim.frontend.inductor import gather_window

    size = max(kernel.writes.values())
    tables = {name for sub in node.get_nodes() for name in gathered_from(sub)}
    streamed = {*kernel.writes} | {name for name, n in kernel.reads.items()
                                   if n >= size and name not in tables and gather_window.goes_through(node, name)}
    copied = {name: gather_window.staged_from(name) for name in kernel.reads}
    others = {d.name for other in nodes if other is not node and copied.keys().isdisjoint(other.get_buffer_names())
              for d in other.read_writes.reads}
    held = {name for name, sources in copied.items() if sources is None and name in others}
    return streamed, held.union(*filter(None, copied.values())) - streamed


def gathered_from(sub):
    """The buffers a loop loads by an index that differs over its iterations."""
    from torch._inductor.loop_body import LoopBody, MemoryUsageType

    body = getattr(sub, "_body", None)
    if not isinstance(body, LoopBody):
        return set()
    loops = {v: n for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns)}
    return {entry.buffer_name for entry in body.memory_usage[MemoryUsageType.LOAD]
            if any(not is_steady(body, symbol, loops)
                   for symbol in body.indexing_exprs[entry.index_name].free_symbols & set(body.indirect_vars))}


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
        for body, elements, _ in _loops(node):
            DataTypePropagation.propagate_loopbody(body)
            made = {n: n.meta[OptimizationContext.key].dtype for n in body.get_nodes()
                    if OptimizationContext.key in n.meta}
            dtypes = [made[n] for n in made if n.op == "call_method" and n.target not in FREE_OPS
                      and not (n.target == "to_dtype" and made.get(n.args[1]) == made[n])]
            sizes += [elements * dtype.itemsize for dtype in dtypes if isinstance(dtype, torch.dtype)]
    counted = [size for size in sizes if size > Options().counted_from]
    return min(statistics.median_high(counted), max(between.values())) if counted else None


def _value_types(body):
    """The dtype of each value of the loop `body`, by its node: Inductor's own, but a choice's is that of its branches,
    which Inductor promotes with the condition's, and bool and uint32 have no promotion."""
    from torch._inductor.codegen.common import DataTypePropagation, OptimizationContext

    class Types(DataTypePropagation):
        def deduce_node_dtype(self, node):
            if node.target == "where":
                return node.args[-1].meta[OptimizationContext.key].dtype
            return super().deduce_node_dtype(node)

    Types.propagate_loopbody(body)
    return {n: n.meta[OptimizationContext.key].dtype for n in body.get_nodes() if OptimizationContext.key in n.meta}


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
