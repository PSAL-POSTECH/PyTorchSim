"""Where every value of a compiled graph lives between its kernels: XLA's memory space assignment (MSA) as libtpu runs
it for v6e, DRAM the default memory and the scratchpad the alternate one, but for its evictions, which nothing makes:
only inputs no kernel writes are copied (prefetch.py), and a result a kernel takes in DRAM stays there. The plan is the
memory each kernel's tensors are stated in, and those copies."""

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
FITS, FULL, TOO_LONG, TOO_SHORT, NOT_ON_CHIP, BUSY, HOME, NOT_MADE = (
    "fits", "no room", "too long", "too short", "not on chip", "copies too slow", "needs DRAM", "copy not made")

MIB = 1 << 20
_PLANS, _SLOTS, _WALKS, _TILINGS = (weakref.WeakKeyDictionary() for _ in range(4))

FREE_OPS = frozenset({"load", "store", "store_reduction", "output", "constant", "get_index", "index_expr",
                      "value_expr", "indirect_indexing", "check_bounds", "identity", "masked", "reduction"})
TRANSCENDENTAL_OPS = frozenset({
    "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "cos", "cosh", "erf", "exp", "exp2", "expm1", "log",
    "log10", "log1p", "log2", "pow", "rsqrt", "sigmoid", "sin", "sinh", "sqrt", "tan", "tanh"})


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


def read_in_scratchpad(node):
    """The buffers the kernel of scheduler node `node` reads in the scratchpad, a mutated one by its own name."""
    plan = _get_plan()
    return plan.reads.get(plan.index.get(node.get_name()), set()) if plan else set()


def slot_layout(name):
    """The compiler's ScratchpadLayout of the slot of buffer `name`; None for one it lays out in no way, a tensor that
    is not dense."""
    return _layout_of(*slot_shape(name))


def slot_shape(name):
    """The (sizes, strides) the slot of buffer `name` is laid out by: the tensor's; or, for one the kernels make and
    walk across its last dimensions, those with as many of the last merged as the walks run along, so that every
    loop's rows are the slot's where one shape allows it (_breaks_rows)."""
    from torch._inductor.virtualized import V

    scheduler, layout = V.graph.scheduler, V.graph.get_buffer(name).get_layout()
    slots = _SLOTS.setdefault(scheduler, {})
    if name not in slots:
        hint, real = V.graph.sizevars.optimization_hint, scheduler.mutation_real_name
        slots[name] = [int(hint(n)) for n in layout.size], [int(hint(st)) for st in layout.stride]
        if name not in V.graph.graph_inputs:
            uses = [(sub, node) for node in scheduler.nodes for sub in node.get_nodes()]
            walks = [walk for sub, node in uses for b, walk in _walks(sub, node) if real.get(b, b) == name]
            loops = [walk for sub, _ in uses for b, walk in _walks(sub) if real.get(b, b) == name]
            seen = [shape for shape in _merged(*slots[name]) if all(sees_slot(walk, _layout_of(*shape)) for walk in walks)]
            slots[name] = next((shape for shape in seen if not any(
                _breaks_rows(walk.axes, _layout_of(*shape)) for walk in loops)), seen[0] if seen else slots[name])
    return slots[name]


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


def sees_slot(walk, at, whole=False):
    """Whether the compiler takes the tile of `walk` from the slot laid out as `at`: a view of it, or, unless only a
    `whole` one will do, a load whose lanes it converts."""
    if at is None or walk.axes is None or walk.steady % at.columns:
        return False
    return is_view(walk.axes, walk.offset, at) or not whole and _is_converted(walk, at)


def is_view(axes, offset, at):
    """Whether a kernel that walks `axes` [(size, elements a step)] of a tensor from element `offset` sees its slot,
    laid out as `at`, as it is: the last dimension walked from lane 0, one element a lane, by one axis over the lanes
    and others that step whole lane rounds, and past its end only where it is a power of two long."""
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
        if step != reach or step != 1 and step % at.lanes:
            return False
        reach *= size
    past = reach > at.columns
    return offset % at.columns % at.lanes == 0 and not (past and (offset % at.columns or at.columns & (at.columns - 1)))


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


def prefetches_due():
    """(the Prefetches of the graph being generated, the index of the kernel being generated); ((), None) for no kernel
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


def _wrapped(template):
    """The inputs of an mm template whose tile may pass the tensor's end, where the template's index wraps to its first
    row again (`% M` of the left one, `% N` of the right): a tile's side is a power of two of at least eight. The two
    operands are the last inputs: an addmm's bias comes first."""
    from torch._inductor.virtualized import V

    hint = V.graph.sizevars.optimization_hint
    left, right = template.node.inputs[-2:]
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
    its tiles at an image's borders; a tensor no slot holds (not dense, bool); one it accesses in a way the compiler
    does not take from its slot (sees_slot), an input by a load it converts too: one is prefetched for the kernels that
    see it as it is; by an index that wraps (_wrapped); or by a template's tile, longer than the lanes, of rows that are
    parts of the slot's: a view has a row's lane rounds one after another or its rows, not both."""
    import torch
    from torch._inductor.runtime.hints import DeviceProperties
    from torch._inductor.virtualized import V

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
    row = int(V.graph.sizevars.optimization_hint(template.node.get_layout().size[-1])) if template is not None else 0
    for sub in subs:
        for name, walk in _walks(sub, node):
            wraps = (name if sub is template else sub.get_name()) in wrapped
            name = real.get(name, name)
            if name not in names or name in out:
                continue
            at, run = slot_layout(name), widths.get(sub, row)
            if sub is template:
                run = max((size for size, step in walk.axes if step == 1), default=1)
            if (wraps or at.lanes < run < at.columns or not sees_slot(walk, at, whole=name in V.graph.graph_inputs)
                    or (sub in widths and not _linear_over(walk.axes, widths[sub]))):
                out.add(name)
    return out


def _walks_an_image(node):
    """Whether `node` holds a template of a tensor with height and width: a convolution's or a pool's."""
    return any(sub.is_template() and len(sub.node.get_layout().size) == 4 for sub in node.get_nodes())


def _walks(node, kernel=None):
    """(buffer, Walk) of each access of one scheduler node, along the axes of `kernel`, the one it is generated in, or
    its own loops: a template's by the layouts, a loop's by its indices; a Walk of no axes for one no such steps say (an
    index that is no sum of the loops' positions, an indirect one but a row chosen once for the whole kernel)."""
    found = _WALKS.setdefault(node, {})
    if (kernel is None) not in found:
        found[kernel is None] = list(_find_walks(node, kernel))
    return found[kernel is None]


def _find_walks(node, kernel):
    """What _walks keeps."""
    from torch._inductor.loop_body import LoopBody, MemoryUsageType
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
    sizes = {v: int(hint(n)) for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns)}
    taken = kernel and _taken(body, kernel) or [[(v, n, 1)] for v, n in sizes.items()]
    for kind, entries in body.memory_usage.items():
        for entry in (e for e in entries if e.buffer_name is not None):
            bounds = _mask_bounds(body, entry.index_name) if kind is MemoryUsageType.LOAD else None
            yield entry.buffer_name, _steps(body, body.indexing_exprs[entry.index_name], sizes, bounds, taken)


def _taken(body, kernel):
    """[[(loop variable of `body`, size, the loop's iterations a step)]]: the loops and parts of loops, outermost first,
    each axis of the generated kernel of scheduler node `kernel` runs along, by upstream's tiling; None for a template's
    kernel, whose index the loops fused to it follow."""
    from torch._inductor.codegen.simd import CantSplit, SIMDKernel
    from torch._inductor.scheduler import SchedulerNode
    from torch._inductor.utils import prefix_is_reduction
    from torch._inductor.virtualized import V

    nodes, hint = kernel.get_nodes(), V.graph.sizevars.optimization_hint
    if not all(type(n) is SchedulerNode and not n.is_template() for n in nodes):
        return None
    if kernel not in _TILINGS:
        _, (numel, reduced) = max(nodes, key=lambda n: int(n.is_reduction())).group
        _TILINGS[kernel] = numel, reduced, kernel.get_tiling(numel, reduced)
    numel, reduced, tiling = _TILINGS[kernel]
    after = math.prod(int(hint(n)) for ns in body.sizes for n in ns) == int(hint(numel))
    axes = [1 if after and prefix_is_reduction(p) else n for p, n in tiling.items()]
    try:
        ranges, loops = SIMDKernel._split_iteration_ranges(
            axes, SIMDKernel.prepare_split_iteration_lengths(axes, body.sizes, reduced))
    except CantSplit:
        return None
    parts = [[(sympy.Dummy(), int(hint(n))) for n in ns] for ns in ranges]
    flat = [part for axis in parts for part, _ in axis]
    along = {part: (v, int(hint(position.coeff(part)))) for vs, group in zip(body.vars, loops)
             for v, loop in zip(vs, group) for position in [sympy.expand(loop(flat))] for part in position.free_symbols}
    return [[(along[part][0], n, along[part][1]) for part, n in axis if part in along] for axis in parts]


def _steps(body, index, sizes, bounds, taken):
    """The Walk of `index` over the loops `sizes` {variable: size} along the kernel's axes `taken` (_taken), none where
    the loops of one are not one run of steps; `bounds` {variable: (low, high)}, a load's masks, None for a store."""
    from torch.utils._sympy.functions import Identity

    index = sympy.expand(sympy.sympify(index).replace(Identity, lambda x: x))
    steps = {v: index.coeff(v) for v in sizes}
    if not all(step.is_Integer for step in steps.values()):
        return Walk(None)
    axes, rest, live, steady = [], index - sum(step * v for v, step in steps.items()), None, 0
    for axis in taken:
        loops = [(n, int(steps[v]) * each) for v, n, each in axis if n != 1]
        if any(step != n * inner for (_, step), (n, inner) in zip(loops, loops[1:])):
            return Walk(None)
        size, step = math.prod(n for n, _ in loops), loops[-1][1] if loops else 0
        axes.append((size, step))
        if bounds is not None and step == 1:
            masks = [bounds[v] for v, n, _ in axis if v in bounds and n != 1]
            whole = len(loops) == 1 and any(n == sizes[v] for v, n, _ in axis if n != 1)
            if whole or not masks:
                low, high = masks[0] if masks else (0, size)
                live = max(low, 0), min(high, size)
    for symbol in sorted(rest.free_symbols, key=str):
        step = rest.coeff(symbol)
        if not step.is_Integer or not _is_steady(body, symbol, sizes):
            return Walk(None)
        steady = math.gcd(steady, int(step))
        rest -= step * symbol
    rest = sympy.expand(rest)
    return Walk(axes, int(rest), steady, live) if rest.is_Integer else Walk(None)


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
        if n.op == "call_module" and body.indexing_exprs[n.args[0]].free_symbols & (sizes.keys() | set(body.indirect_vars)):
            return False
        todo += n.all_input_nodes
    return True


def over_lanes(plans, lengths, lanes):
    """Those of the block `plans` [{axis: block}] of the kernel axes `lengths` that walk the last dimension of every
    tensor the kernel being generated has in the scratchpad from lane 0 at each step, by whole lane rounds or to its
    end, and not on into the next row, which starts at lane 0 again; then the last with the axes that walk none halved
    on to one. When none does, each with its axes along one brought to such a block, the others halved, outermost
    first, to keep its size."""
    steps = _lane_steps(lengths)

    def past(plan, p):
        return any(min(plan[p], lengths[p]) * step > columns for step, columns in steps[p])

    def short(plan, p):
        return any(plan[p] * step % lanes and plan[p] * step < min(lengths[p] * step, columns)
                   for step, columns in steps[p])

    fit = [plan for plan in plans if not any(past(plan, p) or short(plan, p) for p in steps)]
    if fit:
        for p in lengths:
            while p not in steps and fit[-1][p] > 1:
                fit.append({**fit[-1], p: fit[-1][p] // 2})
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
    the scratchpad, that dimension's length, or the axis's where a load's masks leave a part of it inside one row)}} of
    the kernel axes `lengths` that walk one; none of a node of other loops than those, or those a reduction leaves."""
    from torch._inductor.utils import prefix_is_reduction
    from torch._inductor.virtualized import V

    plan, node, real = _get_plan(), V.graph.scheduler.current_node, V.graph.scheduler.mutation_real_name
    j = plan and plan.index.get(node.get_name())
    if j is None:
        return {}
    held = plan.reads.get(j, set()) | plan.writes.get(j, set())
    axes, out = [p for p, n in lengths.items() if n != 1], {}
    kept = [p for p in axes if not prefix_is_reduction(p)]
    for sub in node.get_nodes():
        for name, walk in _walks(sub, node):
            name = real.get(name, name)
            loops = [(n, step) for n, step in walk.axes or () if n != 1]
            over = next((ps for ps in (axes, kept) if [n for n, _ in loops] == [lengths[p] for p in ps]), None)
            if name not in held or over is None:
                continue
            at, (low, high) = slot_layout(name), walk.live or (0, math.inf)
            in_row = (walk.offset + low) % at.columns + high - low <= at.columns
            for p, (n, step) in zip(over, loops):
                if step % at.columns:
                    out.setdefault(p, set()).add((step, max(n, at.columns) if in_row and step == 1 else at.columns))
    return out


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
    return out


def _loops(node):
    """(loop body, elements it runs over, elements it leaves) of each loop nest fused into `node`."""
    from torch._inductor.loop_body import LoopBody
    from torch._inductor.scheduler import SchedulerNode
    from torch._inductor.utils import sympy_product
    from torch._inductor.virtualized import V

    for sub in node.get_nodes():
        if isinstance(sub, SchedulerNode) and isinstance(sub._body, LoopBody):
            kept, reduced = (V.graph.sizevars.optimization_hint(sympy_product(r), fallback=1) for r in sub.get_ranges())
            yield sub._body, int(kept * reduced), int(kept)


def _compute_seconds(node, machine):
    """The node's operations at the machine's peak rates, one cycle at least: each arithmetic op of a loop once per
    element (a reduction once per element it folds in), and upstream's flop count of a template or an extern call, from
    the ops a user kernel was lowered from."""
    from torch._inductor.fx_utils import count_flops_fx

    flops, transcendentals = 0, 0
    for body, elements, kept in _loops(node):
        transcendentals += elements * sum(n for op, n in body.op_counts.items() if op in TRANSCENDENTAL_OPS)
        flops += elements * sum(n for op, n in body.op_counts.items() if op not in FREE_OPS | TRANSCENDENTAL_OPS)
        flops += (elements - kept) * body.op_counts["store_reduction"]
    for sub in node.get_nodes():
        if sub.is_template() or sub.is_extern():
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
        sub.is_template() and name == sub.node.inputs[-1].get_name()
        and name not in [x.get_name() for x in sub.node.inputs[:-1]] for sub in readers)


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
