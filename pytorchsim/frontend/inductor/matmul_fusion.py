"""Whether XLA puts a matmul in the kernel of the matmul that reads its result, as TpuPriorityFusionQueue decides on a
v6e: its order (tpu-reversing-notes evidence/fusion-order.md) and the cycles of its CostModel, read from libtpu 0.0.53.1
(the hexadecimal numbers are that file's addresses). Pure arithmetic: templates/mm.py describes the kernels."""

import math
from collections import Counter
from typing import NamedTuple

CHUNK, SUBLANES = 128, 8
LATCH = 16                   # sublane chunks a matrix unit latches at once
BUDGET = 6553                # chunks of 4 KiB a window may hold: 0.8 of 32 MiB (a0216c0)
WHOLE_SHARE = 0.9            # of it, for a window whole in a dimension (a0216c0)
CHUNK_BYTES, DRAM_BYTES_PER_CYCLE = 4096, 936.0       # a5f4b40
LATENCY = 2100               # of a transfer: 1200 ns at 1750 MHz
GRANULE_COST = 4 * 32 / 936  # a granule read or written, in the queue's score (fusion-order.md 2.3)
UNITS = ("push", "mul", "xlu", "alu0", "alu1", "alu", "eup", "load", "store")

# The bundle slots a chunk of an operation takes (CycleTable by a0353d0); an operation not listed is one of either ALU.
SLOTS = {"add": {"alu1": 1}, "sub": {"alu1": 1}, "mul": {"alu0": 1},
         "truediv": {"eup": 1, "alu0": 3, "alu1": 2, "alu": 9}, "sigmoid": {"eup": 1, "alu0": 3, "alu1": 3, "alu": 11}}


def ceildiv(a, b):
    return -(-a // b)


def _transfer(chunks, pack):
    """The cycles DRAM takes for `chunks` of `pack` elements a word. The queue breaks a tie of two kernels by the last
    bit of their cycles, so this file adds and scales in XLA's order (a027dc0, 10967390)."""
    return chunks * CHUNK_BYTES / pack / DRAM_BYTES_PER_CYCLE


def lanes_last(rows, columns):
    """Whether the lanes take the columns of a rows x columns tensor: the axis that pads less, of equals the last
    (layout-dot-conv.md 4.1, 4.4)."""
    return ceildiv(columns, CHUNK) * ceildiv(rows, SUBLANES) <= ceildiv(rows, CHUNK) * ceildiv(columns, SUBLANES)


class Read(NamedTuple):
    """A tensor a loop reads: elements a 4-byte word holds, and the axis it has one value per position of, "m" the rows
    or "n" the columns; None for a whole one."""
    name: str
    pack: int = 2
    axis: str = None


class Loop(NamedTuple):
    """An elementwise operation, or several in one: what it reads beside the chain's value, {operation: count}, and the
    elements a word holds of its result. widens: it reads the value of a matmul in f32."""
    reads: tuple = ()
    ops: tuple = ()
    pack: int = 2
    widens: bool = False


class Operand(NamedTuple):
    """What a side of a matmul is computed from in its kernel. fused: by a loop fusion. inner: the Product before it."""
    reads: tuple = ()
    ops: tuple = ()
    fused: bool = False
    inner: "Product" = None

    def slots(self):
        out = Counter()
        for op, count in self.ops:
            for unit, n in SLOTS.get(op, {"alu": 1}).items():
                out[unit] += n * count
        return out


class Product(NamedTuple):
    """[m, k] @ [k, n] in a kernel. columns: whether the lanes take the columns of A, of B [n, k] as it is stored, and
    of the result. epilogue: whether loops follow it there. inside: its result is an operand of another's."""
    m: int
    k: int
    n: int
    columns: tuple
    a: Operand
    b: Operand
    c: Operand
    pack: int
    epilogue: bool
    inside: bool = False

    def base(self):
        """The chunks of the whole matmul: am, ak of A, bn, bk of B, cm, cn of the result."""
        size = lambda n, lanes: ceildiv(n, CHUNK if lanes else SUBLANES)
        a, b, c = self.columns
        return dict(am=size(self.m, not a), ak=size(self.k, a), bn=size(self.n, not b), bk=size(self.k, b),
                    cm=size(self.m, not c), cn=size(self.n, c))

    def unit(self, side):
        """Elements a chunk has along the dimension of A, B or the result named as in `base`."""
        a, b, c = self.columns
        return CHUNK if dict(am=not a, ak=a, bn=not b, bk=b, cm=not c, cn=c)[side] else SUBLANES

    def packs(self):
        """Whether A is pushed as pairs of bf16 (a1d6a10): asked of a kernel whose operands are both fusions."""
        a, b, c = self.columns
        if not (self.a.fused and self.b.fused) or self.k <= 8:
            return False
        if a:
            return (self.k % CHUNK == 0 or not b) and self.m > 8 and (c or b)
        return not c or self.m > 8

    def window_inside(self, rows, columns):
        """The window of a matmul in another's operand, of which it makes rows x columns chunks (a033cb0): all of K."""
        w = self.base()
        into = lambda chunks, a, b: min(w[b], ceildiv(chunks * self.unit(a), self.unit(b)))
        return {**w, "cm": rows, "cn": columns, "am": into(rows, "cm", "am"), "bn": into(columns, "cn", "bn")}

    def held(self, w):
        """Chunks the window `w` holds (GetConvMemoryUsage a037180): what is not whole twice."""
        base, used = self.base(), 0
        for operand, sides in ((self.a, ("am", "ak")), (self.b, ("bn", "bk"))):
            used += self._reads(operand, sides, w, base) + math.prod(w[s] for s in sides) * operand.fused
            if operand.inner:
                used += operand.inner.held(operand.inner.window_inside(*(w[s] for s in sides)))
        out, copies = w["cm"] * w["cn"], 1 if (w["cm"], w["cn"]) == (base["cm"], base["cn"]) else 2
        return (used + (out + self._reads(self.c, ("cm", "cn"), w, base)) * self.epilogue
                + out * copies * (not self.inside))

    def _reads(self, operand, sides, w, base):
        total = 0
        for read in operand.reads:
            if read.axis is None:
                total += math.prod(w[s] for s in sides) * (1 if all(w[s] == base[s] for s in sides) else 2)
            else:
                side = sides[self._axis(read)]
                total += ceildiv(w[side] * self.unit(side), 1024) * (1 if w[side] == base[side] else 2)
        return total

    def _axis(self, read):
        return int(read.axis == "n")

    def window(self):
        """The window the fusion pass takes (EstimateConvolutionWindows a0216c0): whole along K, or in the result, the
        one of fewer reads of the operands; else halves of the longest dimension."""
        base, one = self.base(), dict.fromkeys(self.base(), 1)
        held = lambda w: math.ceil(self.held(w))
        least = {side: 1 if self.unit(side) == CHUNK else LATCH for side in base}
        limit, found = WHOLE_SHARE * BUDGET, []

        def grow(w, room, x, y, by_x, by_y):
            """AllocateMinorDimension a03be90: the sides x and y as far as `room` chunks reach."""
            gx, gy = least[x], least[y]
            more = lambda side, unit: min(2 * unit, base[side]) - min(unit, base[side])
            step = more(x, gx) * w[by_x] + more(y, gy) * w[by_y]
            times = max(1, int(max(room, 0) // step)) if step > 0 else max(base.values())
            w[x], w[y] = min(gx * times, base[x]), min(gy * times, base[y])

        w = {**one, "ak": base["ak"], "bk": base["bk"]}
        if held(w) <= limit:
            wide = {**w, "bn": base["bn"], "cn": base["cn"]}
            whole = held(wide) <= limit
            if whole:
                w = wide
            else:
                grow(w, (BUDGET - held(w)) // 2, "bn", "cn", "bk", "cm")
            grow(w, (BUDGET - held(w)) // 2, "am", "cm", "ak", "cn")
            if whole:
                return w
            found.append(w)
        w = {**base, "ak": 1, "bk": 1}
        if held(w) <= limit:
            grow(w, BUDGET - held(w), "ak", "bk", "am", "bn")
            return w
        if found:
            return found[0]
        w, last = dict(base), 1
        area = lambda w: w["am"] * w["ak"] + w["bn"] * w["bk"] + w["cm"] * w["cn"]
        while held(w) > BUDGET and area(w) != last:       # CalculateMinor2DimBounds a0368e0
            last = area(w)
            m, k, n = (w[side] * self.unit(side) for side in ("am", "ak", "bn"))
            x, y, size = (("am", "cm", self.m) if m > k and m > n else ("ak", "bk", self.k) if m <= k and k > n
                          else ("bn", "cn", self.n))
            half = min(w[x] * self.unit(x), size) // 2
            w[x], w[y] = ceildiv(half, self.unit(x)), ceildiv(half, self.unit(y))
        return w

    def _multiply(self, w):
        """The matrix units' slots for a window (RecordConvKernelCycles a044c60)."""
        a, b, c = self.columns
        base, out = Counter(), w["cm"] * w["cn"]
        sized = lambda n, chunks, lanes: ((min(ceildiv(n, SUBLANES), LATCH * chunks), chunks) if lanes
                                          else (chunks, ceildiv(chunks, LATCH)))
        (ks, kt), (ms, mt), (ns, nt) = sized(self.k, w["ak"], a), sized(self.m, w["cm"], not c), sized(self.n, w["bn"],
                                                                                                     not b)
        count, whole = (ms if c else ns) * kt * (nt if c else mt), w["bk"] == self.base()["bk"]
        if not c:
            latch = (ms * kt if a else nt * ks * mt) if b else nt * ms * kt if a else nt * ks * mt
        elif b:
            latch = ns * kt
        else:
            latch = ks * nt if a or nt == 1 else mt * ks * nt
        paired = False
        if c and not b and not a and nt != 1 and self.k >= SUBLANES and not (whole and mt > 1):
            paired = self.packs() and ms > 1
            if ms >= LATCH * mt:
                count = ms // (LATCH * mt) * ceildiv(ks, LATCH) * mt * nt * ceildiv(min(ms, LATCH), 2 if paired else 1)
        base.update(mul=count * (1 if paired else 0.5), push=latch * 0.5, alu1=out * (count // out - 1))
        base["alu"] += w["am"] * w["ak"] // 2 * self.packs() + out * (not whole)
        if c and not b and not a and whole and mt > 1 and nt != 1 and self.packs():
            base["alu"] += LATCH * ceildiv(ks, LATCH) * mt
        return base

    def names(self):
        return {read.name for operand in (self.a, self.b, self.c) for read in operand.reads}

    def _slots(self, w, common=None, seen=None):
        """The slots and transfers of a window for A, B, the matrix units and the result (a02dd10); a tensor both
        matmuls of a kernel read is counted once."""
        a, b, units, c = (Counter() for _ in range(4))
        if common is None:
            inner = [operand.inner for operand in (self.a, self.b) if operand.inner]
            common, seen = {name for p in inner for name in p.names() & self.names()}, set()

        def read(slots, operand, sides, fused):
            chunks = math.prod(w[s] for s in sides)
            for x in operand.reads:
                if x.name in common and x.name in seen:
                    continue
                seen.add(x.name)
                slots["in"] = LATENCY
                if x.axis is None or not fused:
                    slots["in_bytes"] += _transfer(chunks, x.pack)
                    slots.update({"load": chunks, "alu": chunks * (x.pack == 2)} if fused else {})
                    continue
                side = sides[self._axis(x)]
                count = ceildiv(w[side] * self.unit(side), 1024)
                slots["in_bytes"] += _transfer(count, x.pack)
                slots["load"] += count
                if x.pack != 1:            # RecordBroadcastSublaneChunkCycles, RecordVunpackWithShapeCycles
                    slots.update(load=(LATCH - 1) * count, alu=(LATCH + 3 * (x.pack == 2)) * count,
                                 xlu=2 * LATCH * count, alu1=count * (x.pack == 2))
            if fused:
                slots.update({unit: n * chunks for unit, n in operand.slots().items()})

        read(c, self.c, ("cm", "cn"), True)
        for slots, operand, sides in ((a, self.a, ("am", "ak")), (b, self.b, ("bn", "bk"))):
            read(slots, operand, sides, operand.fused)
            if operand.inner:
                for of in operand.inner._slots(operand.inner.window_inside(*(w[s] for s in sides)), common, seen):
                    slots["in"] = max(slots["in"], of.pop("in", 0))
                    slots.update(of)
        units.update(self._multiply(w))
        if not self.inside:
            out = w["cm"] * w["cn"]
            c.update({"out": LATENCY, "out_bytes": _transfer(out, self.pack)})
            if self.epilogue:
                c.update(store=out / self.pack, alu=out / 2 * (self.pack == 2))
        return a, b, units, c

    def cycles(self, before=None):
        """The cycles of the kernel (GetOutputFusionOrConvolutionCycles a027dc0): its first reads, the windows but one,
        and the last. before: this kernel without the loop the queue asks about, whose windows it keeps
        (GetCyclesIfFused)."""
        w, base = (before or self).window(), self.base()
        parts = self._slots(w)
        m, n, k = (ceildiv(base[side], w[side]) for side in ("cm", "cn", "bk"))
        reads_a, reads_b = m * k * (n if m * k > 1 else 1), k * n * (m if k > 1 else 1)       # a02d040
        each = lambda name: max(part[name] for part in parts)
        first = Counter({"in": each("in"), "in_bytes": sum(part["in_bytes"] for part in parts)})
        rest = Counter({"in": each("in") * (m * n * k - 1), "out": each("out") * (m * n * k - 1)})
        last = Counter(out=each("out"))
        for part, times in zip(parts, (reads_a, reads_b, m * n * k, m * n)):
            for unit in (*UNITS, "in_bytes", "out_bytes"):
                rest[unit] += part[unit] * (times - 1)
                last[unit] += part[unit] * (unit != "in_bytes")
        return sum(map(_longest, (rest, first, last)))


def _longest(slots):
    """The cycles of `slots` as bundles: of the fullest unit, what takes either ALU spread over the two
    (MaxResourceCycles)."""
    low, high = sorted((slots["alu0"], slots["alu1"]))
    alu = max(high, (low + high + slots["alu"]) / 2)
    transfer = sum(slots[name] for name in ("in", "in_bytes", "out", "out_bytes"))
    return max(alu, transfer, *(slots[unit] for unit in UNITS if not unit.startswith("alu")))


def _loop_cycles(rows, columns, reads, pack):
    """The cycles of a loop kernel over rows x columns that reads whole tensors of `reads` elements a word: its
    transfers, in windows of at most 128 x 8 chunks (EstimateLoopFusionOrUnfusedHloOutputWindow a022a70)."""
    across, lanes = (ceildiv(rows, SUBLANES), ceildiv(columns, CHUNK)) if lanes_last(rows, columns) else (
        ceildiv(columns, SUBLANES), ceildiv(rows, CHUNK))
    window, count = min(across, CHUNK) * min(lanes, SUBLANES), ceildiv(across, CHUNK) * ceildiv(lanes, SUBLANES)
    read, written = sum(_transfer(window, x) for x in reads), _transfer(window, pack)
    rest = Counter({"in": LATENCY, "in_bytes": read, "out": LATENCY, "out_bytes": written})
    rest = {name: cycles * (count - 1) for name, cycles in rest.items()}
    return sum(map(_longest, (Counter(rest), Counter({"in": LATENCY, "in_bytes": read}),
                              Counter(out=LATENCY, out_bytes=written))))


class Chain:
    """up = [m, h] @ [h, i], the loops `between`, down = [m, i] @ [i, h] and the loops `behind` it, each alone at first.
    norm: the loop that makes up's operand, or None, and users, how many kernels read that."""

    def __init__(self, m, h, i, n, between, behind, norm=None, users=1):
        self.m, self.h, self.i, self.n, self.norm, self.users = m, h, i, n, norm, users
        self.items = [None, *between, None, *behind]
        self.down = len(between) + 1
        self.cut = [True] * (len(self.items) - 1)
        self.whole = {(at, read) for at, loop in enumerate(self.items) if loop for read in loop.reads if read.axis}
        self.whole |= {("norm", read) for read in norm.reads if read.axis} if norm else set()
        self.normed = False

    def _pack(self, at):
        """The elements a word holds of the result of item `at`: a matmul's is f32 where the next loop widens it."""
        if self.items[at]:
            return self.items[at].pack
        after = self.items[at + 1] if at + 1 < len(self.items) else None
        return 1 if after and after.widens else 2

    def _group(self, at):
        first = last = at
        while first and not self.cut[first - 1]:
            first -= 1
        while last < len(self.cut) and not self.cut[last]:
            last += 1
        return first, last

    def _operand(self, first, last, value=None, fused=True, inner=None):
        """The Operand of the loops `first` to `last`, after a tensor of `value` elements a word; a broadcast still in a
        kernel of its own is read whole."""
        reads = [Read(f"value {first}", value)] if value else []
        ops = Counter()
        for at in range(first, last + 1):
            reads += self._reads(at, self.items[at])
            ops.update(dict(self.items[at].ops))
        return Operand(tuple(reads), tuple(ops.items()), fused, inner)

    def _reads(self, at, loop):
        return [read._replace(axis=None) if (at, read) in self.whole else read for read in loop.reads]

    def _up(self, last, wrapped, inside=False):
        x = Operand((Read("norm" if self.norm else "x"),), (), wrapped)
        if self.normed:
            x = Operand(tuple(self._reads("norm", self.norm)), self.norm.ops, True)
        columns = lanes_last(self.m, self.h), lanes_last(self.i, self.h), lanes_last(self.m, self.i)
        return Product(self.m, self.h, self.i, columns, x, Operand((Read("up weight"),), (), wrapped),
                       self._operand(1, last), self._pack(last), last > 0 or wrapped, inside)

    def _cycles(self, first, last, wrapped, met=None):
        """The cycles of the kernel of items `first` to `last`; met: the last of them that was in the first of the two
        kernels it is made of. wrapped: every operand of a matmul is in a fusion, as in the queue's last run."""
        down = self.down
        if first > down or 0 < first and last < down:
            reads = [self._pack(first - 1)] + [read.pack for at in range(first, last + 1)
                                               for read in self._reads(at, self.items[at]) if read.axis is None]
            return _loop_cycles(self.m, self.n if first > down else self.i, reads, self._pack(last))
        if last < down:
            return self._up(last, wrapped).cycles(None if met is None else self._up(met, wrapped))
        if first == 0:
            a = self._operand(met + 1, down - 1, None, wrapped or met + 1 < down, self._up(met, wrapped, True))
        elif first < down:
            a = self._operand(first, down - 1, self._pack(first - 1))
        else:
            a = Operand((Read("value", self._pack(down - 1)),), (), wrapped)
        bare = (first == down or first == 0 and met == down - 1) and not wrapped
        columns = lanes_last(self.m, self.i), lanes_last(self.n, self.i), lanes_last(self.m, self.n)
        kernel = lambda last: Product(self.m, self.i, self.n, columns, a, Operand((Read("down weight"),), (), wrapped),
                                      self._operand(down + 1, last), self._pack(last), last > down or not bare)
        return kernel(last).cycles(kernel(met) if first and met is not None else None)

    def _score(self, at, pack):
        """The queue's score of a tensor written, or read, once (fusion-order.md 2.3 and 3)."""
        columns = self.h if at == "norm" else self.n if at >= self.down else self.i
        return self.m * columns * 4 / pack / 32 * GRANULE_COST

    def _choices(self, wrapped):
        """(priority, what to fuse) of every producer left: a kernel with a matmul by the cycles it saves
        (fusion-order.md 2.2), any other by the bytes, of a broadcast those it writes."""
        if self.norm and not self.normed:
            yield self._score("norm", self.norm.pack) * (1 + self.users), "norm"
        for at, read in self.whole:
            yield self._score(at, read.pack), (at, read)
        for at in range(len(self.cut)):
            if not self.cut[at]:
                continue
            (first, end), (start, last) = self._group(at), self._group(at + 1)
            if first == 0 or first <= self.down <= end:
                apart = self._cycles(first, end, wrapped) + self._cycles(start, last, wrapped)
                yield apart - self._cycles(first, last, wrapped, at), at
            else:
                yield 2 * self._score(at, self._pack(at)), at

    def meets(self):
        """How many loops behind up were in its kernel when the queue put both matmuls in one, None where it does not:
        the producer of the highest priority joins its reader until none has one of zero or more, first with the
        operands of the matmuls as they are, then each in a fusion."""
        for wrapped in (False, True):
            while choices := list(self._choices(wrapped)):
                priority, what = max(choices, key=lambda choice: choice[0])
                if priority < 0:
                    break
                if what == "norm":
                    self.normed = True
                elif isinstance(what, tuple):
                    self.whole.discard(what)
                elif self._group(what)[0] == 0 and self._group(what + 1)[1] >= self.down:
                    return what
                else:
                    self.cut[what] = False
        return None


def takes_product(m, h, i, biased, before, product):
    """Which kernel the queue puts a loop into that reads two matmuls [m, h] @ [h, i], one of them through the loop
    `before`, and makes the A of a third: "first", the kernel of the matmul before `before`, "second", or "reader", the
    third's. biased: both add a bias. The key of `before`'s producer is of when `before` still gave f32, but with a bias,
    where the matmul is a new fusion later (fusion-order.md 4.3)."""
    bias, add = ((Read("bias", 1),), (("add", 1),)) if biased else ((), ())
    columns = lanes_last(m, h), lanes_last(i, h), lanes_last(m, i)

    def kernel(reads=(), ops=()):
        behind = Operand(bias + reads, add + ops, True)
        return Product(m, h, i, columns, Operand((Read("x"),)), Operand((Read("w"),)), behind, 2, bool(add + ops))

    made, one = (Read("made"),), (Read("one", 1),)     # what `before` divides, a broadcast still in a kernel of its own
    bare, first = kernel(), kernel(one, before)
    both = tuple((Counter(dict(before)) + Counter(dict(product))).items())
    loop = _loop_cycles(m, i, (2, 2), 2)
    keys = {"before": bare.cycles() + _loop_cycles(m, i, (2, 1), 2 if biased else 1) - first.cycles(bare),
            "second": bare.cycles() + loop - kernel(made, product).cycles(bare), "reader": m * i * 4 / 32 * GRANULE_COST}
    if keys["before"] > max(keys["second"], keys["reader"]):
        keys["first"] = first.cycles() + loop - kernel(one + made, both).cycles(first)
    del keys["before"]
    return max(keys, key=lambda name: (keys[name], name != "second"))   # of equals the newer id: a fusion's


def joins_a_sum_first(m, k, n, pack=2):
    """Whether the queue fuses the matmul [m, k] @ [k, n] into the loop that reads it, as its sum with a reduction's
    result, before it fuses a tensor of its size with `pack` elements a word, as the rounding of that result or the
    product of the matmul's in f32, which that saves writing and reading."""
    columns = lanes_last(m, k), lanes_last(n, k), lanes_last(m, n)
    kernel = lambda *behind: Product(m, k, n, columns, Operand((Read("x"),)), Operand((Read("w"),)),
                                     Operand(*behind, True), pack, behind != ((), ()))
    bare, summed = kernel((), ()), kernel((Read("sum", pack),), (("add", 1),))
    saved = bare.cycles() + _loop_cycles(m, n, (pack, pack), pack) - summed.cycles(bare)
    return saved > m * n * 8 / pack / 32 * GRANULE_COST
