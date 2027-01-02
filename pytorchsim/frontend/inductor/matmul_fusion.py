"""Whether XLA puts a matmul in the kernel of the matmul that reads its result, as TpuPriorityFusionQueue decides on a
v6e: its order (tpu-reversing-notes evidence/fusion-order.md) and the cycles of its CostModel, read from libtpu 0.0.53.1
(the hexadecimal numbers are that file's addresses). Pure arithmetic: templates/mm.py describes the kernels."""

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
