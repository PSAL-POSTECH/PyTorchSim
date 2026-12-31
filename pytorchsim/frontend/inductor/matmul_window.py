"""The cycles XLA expects of a matmul's window on a TPU, by which it picks one: the convolution rule of
tpu-reversing-notes (CWN-12 to CWN-37), of a window of m x n elements of the output and k of the summed dimension."""

import itertools
from typing import NamedTuple

from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.inductor import memory_space_assignment
from pytorchsim.frontend.inductor.reduction_window import ALU, DEFAULT_SCOPED_BYTES, RESERVED_BYTES

GRANULE_BYTES = 32
CHUNK = 128
DRAM_BYTES_PER_CYCLE = 936
SPAD_BYTES_PER_CYCLE = 2 * 4096
READ_LATENCY, WRITE_LATENCY = 1200, 2100
MXU_START_CYCLES = 1024
LOAD_SLOTS, ALU_SLOTS = 3, 4


def window_bytes():
    """The scratchpad bytes a window may hold: a kernel's own, less what XLA keeps for lowering."""
    machine = config.CONFIG_MACHINE
    return (machine.spad_scoped * machine.vector_lanes or DEFAULT_SCOPED_BYTES) - RESERVED_BYTES


def matmul_of(node, m, n, k):
    """The Matmul of the mm kernel of scheduler node `node`, as it is fused and placed; None before a plan."""
    if (found := memory_space_assignment.template_sides(node)) is None:
        return None
    (sides, written), lanes = found, ""
    pack = lambda name: max(4 // V.graph.get_dtype(name).itemsize, 1)
    made = {}
    for axes, elements in (("mk", m * k), ("kn", k * n), ("mn", m * n)):
        loads, ops = sides[axes]
        turned = next((by_rows for _, _, rows, columns, by_rows in loads if rows and columns), False)
        lanes += axes[0] if turned else axes[1]
        made[axes] = Side(tuple(Load(pack(name), on_chip, rows and columns, rows if turned else columns)
                                for name, on_chip, rows, columns, _ in loads),
                          sum(ALU.get(op, 1) * count for op, count in ops if op not in memory_space_assignment.FREE_OPS)
                          / elements)
    outputs = tuple((pack(name), on_chip) for name, on_chip in written)
    return Matmul(m, n, k, lanes, made["mk"], made["kn"], made["mn"], outputs)


class Load(NamedTuple):
    """A tensor a side of the matmul is computed from: elements a 4-byte word holds, whether it is in the scratchpad,
    whether it has every element of the window (else it is broadcast), and whether its elements are over the lanes."""
    pack: int
    on_chip: bool
    whole: bool = True
    over_lanes: bool = True


class Side(NamedTuple):
    """What A, B or the output is fused with: its loads, and the ALU operations an element takes."""
    loads: tuple = (Load(2, False),)
    alu: float = 0

    @property
    def in_place(self):
        """Whether it is a tensor of the scratchpad as it lies there."""
        return len(self.loads) == 1 and self.loads[0].on_chip and self.loads[0].whole and not self.alu

    def cycles(self, chunks, rows, columns):
        if self.in_place:
            return 0
        load = sum(chunks // ALU_SLOTS if x.whole else columns if x.over_lanes else 8 * rows for x in self.loads)
        return load + int(self.alu * chunks / ALU_SLOTS)

    def held(self, chunks, rows, columns, copies):
        """Granules the loads hold, those from DRAM in `copies` windows."""
        held = 0
        for x in self.loads:
            if x.whole:
                held += 0 if x.on_chip else copies * chunks * CHUNK // x.pack
            else:
                held += CHUNK * (columns if x.over_lanes else rows) * (not x.on_chip or not x.over_lanes)
                held += 0 if x.on_chip else copies * CHUNK // x.pack * ceildiv(columns if x.over_lanes else rows, 8)
        return held

    def read(self, chunks):
        """Granules read from DRAM."""
        return sum(chunks * CHUNK // x.pack for x in self.loads if x.whole and not x.on_chip)

    def transfer(self, chunks):
        """The cycles of reading a window: of its bytes the share of the loads in DRAM at DRAM's rate."""
        if not (granules := self.read(chunks)):
            return 0
        far = sum(not x.on_chip for x in self.loads) / len(self.loads)
        size = granules * GRANULE_BYTES
        return int(READ_LATENCY + size * far / DRAM_BYTES_PER_CYCLE + size * (1 - far) / SPAD_BYTES_PER_CYCLE)


class Matmul(NamedTuple):
    """[m, k] @ [k, n]. lanes: the dimension of A, of B and of the output over the lanes. outputs: (elements a word
    holds, whether in the scratchpad) of each tensor written whole."""
    m: int
    n: int
    k: int
    lanes: str = "kkn"
    a: Side = Side()
    b: Side = Side()
    c: Side = Side(())
    outputs: tuple = ((2, False),)

    def _extents(self, window):
        """({dimension: size}, {dimension: elements of it in the window}, the windows along each)."""
        sizes = dict(m=self.m, n=self.n, k=self.k)
        extent = {d: min(w, sizes[d]) for d, w in zip("mnk", window)}
        return sizes, extent, {d: ceildiv(sizes[d], extent[d]) for d in "mnk"}

    def _chunks(self, extent):
        """(rows, columns) in chunks of A's window, B's and the output's."""
        def shape(sides, lane):
            rows = next(d for d in sides if d != lane)
            return ceildiv(extent[rows], 8), ceildiv(extent[lane], CHUNK)
        return [shape(sides, lane) for sides, lane in zip(("mk", "kn", "mn"), self.lanes)]

    def held(self, window):
        """Bytes of the scratchpad a window holds, the more of XLA's two counts: the windows the matmul reads and
        writes, and those with what the operands and the output are fused with."""
        _, extent, trips = self._extents(window)
        (ar, ac), (br, bc), (cr, cc) = self._chunks(extent)
        part_b, part_c = trips["n"] * trips["k"] > 1, trips["m"] * trips["n"] > 1
        a, b, c = ar * ac * CHUNK // (2 if self._packs() else 1), br * bc * CHUNK, cr * cc * CHUNK
        windows = (0 if self.a.in_place else a * (2 if part_b or part_c else 1)) + (
            0 if self.b.in_place else b * (2 if part_b else 1)) + (
            0 if any(on_chip for _, on_chip in self.outputs) else c * (2 if part_c else 1))
        copies = 2 if part_c else 1
        fused = a + self.a.held(ar * ac, ar, ac, 2) + b + self.b.held(br * bc, br, bc, 2 if part_b else 1)
        fused += self.c.held(cr * cc, cr, cc, copies) + sum(copies * c // pack for pack, _ in self.outputs)
        fused += c if all(pack > 1 for pack, _ in self.outputs) else 0
        return max(windows, fused) * GRANULE_BYTES

    def cycles(self, window):
        """(cycles of the whole matmul in windows of (m, n, k) elements, cycles of one)."""
        sizes, extent, trips = self._extents(window)
        whole_k = trips["k"] == 1
        (ar, ac), (br, bc), (cr, cc) = self._chunks(extent)
        a, b, c = ar * ac, br * bc, cr * cc
        mxu, least = self._mxu(extent, sizes, whole_k)
        stored = self.c.cycles(c, cr, cc) + sum(pack * c // ALU_SLOTS for pack, _ in self.outputs)
        work = mxu + self.a.cycles(a, ar, ac) + self.b.cycles(b, br, bc)
        one = max(work + (stored if whole_k else 0), least)
        written = self.c.read(c) + sum(c * CHUNK // pack for pack, on_chip in self.outputs if not on_chip)
        if all(pack > 1 for pack, _ in self.outputs):
            written += c * CHUNK
        store = int(WRITE_LATENCY + written * GRANULE_BYTES / DRAM_BYTES_PER_CYCLE) if written else 0
        last = 0 if any(on_chip for _, on_chip in self.outputs) else store
        read_a, read_b = self.a.transfer(a), self.b.transfer(b)
        n, windows = trips["n"], trips["m"] * trips["n"]
        if whole_k:
            again = max(one, last + read_b + (read_a if trips["m"] > 1 else 0))
            return read_a + read_b + last + one + (n - 1) * again + (windows - n) * max(one, store + read_a), one
        put = stored + c
        total = read_a + read_b + last + put + one + (windows - 1) * max(one + put, store + read_a + read_b)
        return total + windows * (trips["k"] - 1) * max(one, read_a + read_b), one

    def window(self, limit):
        """The (m, n, k) of fewest cycles that holds at most `limit` bytes, or None."""
        a_by_m, b_by_n, c_by_m = self.lanes[0] == "m", self.lanes[1] == "n", self.lanes[2] == "m"

        def sides(size, over_lanes):
            unit = CHUNK if over_lanes else 8
            count = ceildiv(size, unit)
            return [w * unit for w in range(1, count + 1) if ceildiv(count, ceildiv(count, w)) == w]

        windows = itertools.product(sides(self.m, c_by_m or a_by_m), sides(self.n, b_by_n or not c_by_m),
                                    sides(self.k, not (a_by_m and b_by_n)))
        fitting = [(*self.cycles(w), self.held(w), w) for w in windows if self.held(w) <= limit]
        return min(fitting)[-1] if fitting else None

    def tile(self, window, fits):
        """`window` as blocks: each side the power of two over it, then halved, each time the side whose half costs
        fewest cycles, until `fits` takes the tile; None where none does. XLA's window along K, which a program loops
        over, leaves no part of one: a K block that does is halved where its half leaves none."""
        tile = tuple(next_power_of_2(max(min(w, n), CHUNK)) for w, n in zip(window, (self.m, self.n, self.k)))
        while not fits(tile):
            halves = [tile[:i] + (w // 2,) + tile[i + 1:] for i, w in enumerate(tile) if w > CHUNK]
            if not halves:
                return None
            tile = min(halves, key=self.cycles)
        m, n, k = tile
        whole = (m, n, k // 2)
        return whole if CHUNK < k < self.k and self.k % k and self.k % whole[2] == 0 and fits(whole) else tile

    def _mxu(self, extent, sizes, whole_k):
        """(cycles of the matrix units, the least a window takes)."""
        (mc, mt), (nc, nt), (kc, kt) = (self._in_units(extent[d], sizes[d], d, side) for d, side in zip("mnk", "cbb"))
        a_by_m, b_by_n, c_by_m = self.lanes[0] == "m", self.lanes[1] == "n", self.lanes[2] == "m"
        packed = self._packs() and (kc if a_by_m else mc) >= 2
        if c_by_m:
            pushes, tiles, latched = nc, mt if a_by_m else kt, kc if a_by_m else mc
        else:
            pushes = max(mc, 8 * ceildiv(mc, 16)) if a_by_m else mc
            tiles, latched = nt if b_by_n else kt, kc if b_by_n else nc
        latch_pack = 2 if packed and c_by_m and not b_by_n or b_by_n and not c_by_m and kc >= 2 else 1
        loads, pairs = 2 * ceildiv(ceildiv(latched, 16), 2), 2 * ceildiv(tiles, 2)
        products = ceildiv(loads * pairs, 4)
        multiply = ceildiv(pushes * products, (2 if packed else 1) * (nt if a_by_m and b_by_n else 1))
        latch = 2 * latched // latch_pack * (tiles // 4)
        accumulate = pushes * pairs * (loads - whole_k)
        least = MXU_START_CYCLES + ceildiv(max(4 * min(16, latched) // latch_pack, 4 * pushes) * products, 2)
        return (multiply + latch + accumulate) // LOAD_SLOTS, least

    def _packs(self):
        """Whether A is pushed as pairs of bf16."""
        a_by_m, b_by_n, c_by_m = self.lanes[0] == "m", self.lanes[1] == "n", self.lanes[2] == "m"
        if self.k <= 8:
            return False
        if a_by_m:
            return c_by_m or self.m > 8
        return (self.k % CHUNK == 0 or b_by_n) and self.m > 8 and not (c_by_m and b_by_n)

    def _in_units(self, extent, size, dim, side):
        """`extent` of `dim` in 8 elements and in 128, as the operand `side` has it."""
        if self.lanes["abc".index(side)] == dim:
            tiles = ceildiv(extent, CHUNK)
            return min(16 * tiles, ceildiv(size, 8)), tiles
        return ceildiv(extent, 8), ceildiv(extent, CHUNK)
