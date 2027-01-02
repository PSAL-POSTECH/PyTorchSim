"""Whether XLA puts a matmul in the kernel of the matmul that reads its result, as TpuPriorityFusionQueue decides on a
v6e: its order (tpu-reversing-notes evidence/fusion-order.md) and the cycles of its CostModel, read from libtpu 0.0.53.1
(the hexadecimal numbers are that file's addresses). Pure arithmetic: templates/mm.py describes the kernels."""

import math
from collections import Counter
from typing import NamedTuple

CHUNK, SUBLANES = 128, 8
CHUNK_BYTES, DRAM_BYTES_PER_CYCLE = 4096, 936.0       # a5f4b40
LATENCY = 2100               # of a transfer: 1200 ns at 1750 MHz
GRANULE_COST = 4 * 32 / 936  # a granule read or written, in the queue's score (fusion-order.md 2.3)
UNITS = ("push", "mul", "xlu", "alu0", "alu1", "alu", "eup", "load", "store")

# The bundle slots a chunk of an operation takes (CycleTable by a0353d0); an operation not listed is one of either ALU.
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

    def unit(self, side):
        """Elements a chunk has along the dimension of A, B or the result named as in `base`."""
        a, b, c = self.columns
        return CHUNK if dict(am=not a, ak=a, bn=not b, bk=b, cm=not c, cn=c)[side] else SUBLANES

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
