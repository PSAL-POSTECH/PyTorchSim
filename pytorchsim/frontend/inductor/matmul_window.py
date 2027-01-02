"""The cycles XLA expects of a matmul's window on a TPU, by which it picks one: the convolution rule of
tpu-reversing-notes (CWN-12 to CWN-37), of a window of m x n elements of the output and k of the summed dimension."""

import math
from typing import NamedTuple

import torch
from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.inductor import memory_space_assignment
from pytorchsim.frontend.inductor.reduction_window import DEFAULT_SCOPED_BYTES, RESERVED_BYTES

RAGGED_DOT_BUFFERS = 3
CHUNK = 128
MXU_START_CYCLES = 1024
LOAD_SLOTS, ALU_SLOTS = 3, 4
LATCHED_TILES = 2
HELD_TOTAL_GRANULES = 24 << 15
def scoped_bytes():
    """The scratchpad bytes of a kernel."""
    machine = config.CONFIG_MACHINE
    return machine.spad_scoped * machine.vector_lanes or DEFAULT_SCOPED_BYTES


def window_bytes():
    """The scratchpad bytes a window may hold: a kernel's own, less what XLA keeps for lowering."""
    return scoped_bytes() - RESERVED_BYTES


def rows_over_lanes(name, on_chip, walks, rows):
    """Whether buffer `name`, in the scratchpad or DRAM, has over the lanes one of the axes that make up the `rows` rows
    of a matrix a kernel reads or writes by `walks`; None where a walk does not say."""
    at = memory_space_assignment._layout_of(*memory_space_assignment.shape_in(name, on_chip))
    real = V.graph.scheduler.mutation_real_name
    for axes in (walk.axes for buffer, walk in walks if at and real.get(buffer, buffer) == name and walk.axes):
        count = 1
        for i, (size, _) in enumerate(axes):
            if count == rows and size > 1:
                return any(step == at.step for n, step in axes[:i] if n > 1)
            count *= size
    return None


def heads_of(node, n):
    """The heads XLA keeps as a dimension of their own in the dot of the mm kernel of scheduler node `node`: those of
    the one shape all its readers view its `n` columns by, copies aside, unless several read a view or what turns it; or
    those the kernel folds each of."""
    from pytorchsim.frontend.inductor.templates import mm

    nodes = node.get_nodes()
    if (folded := mm.reduced_parts(nodes) - {n}) and not (mm.reduces_columns(nodes) or mm.reduces_matrices(nodes)):
        return n // min(folded)
    size = lambda x: tuple(d for d in x.meta["val"].shape if d != 1) if _is_view(x) else ()
    seen = _readers([at]) if (at := _dot_of(nodes)) is not None else []
    while any(size(x)[-1:] == (n,) for x in seen):
        seen = [y for x in seen for y in (_readers([x]) if size(x)[-1:] == (n,) else [x])]
    shape = next(iter(shapes)) if len(shapes := {size(x) for x in seen}) == 1 else ()
    shape = shape if all(isinstance(d, int) for d in shape) else ()
    columns = next((shape[i:] for i in range(len(shape)) if math.prod(shape[i:]) == n), ())
    turned = [x for x in _readers(seen) if x.target in (torch.ops.aten.transpose.int, torch.ops.aten.permute.default)]
    return columns[0] if len(columns) > 1 and all(len(_readers([x])) == 1 for x in seen + turned) else 1


def _readers(nodes):
    """What reads `nodes` or a copy of them."""
    found = [user for x in nodes for user in x.users]
    return [y for x in found for y in (_readers([x]) if x.target is torch.ops.aten.clone.default else [x])]


def parts_of(node, m):
    """The `m` rows of scheduler node `node`'s mm kernel as XLA has them, (outer, inner), (1, m) for one dimension:
    a rows_mm's, where that is the last dot of the template's origins; or A comes through a view, and the output's one
    reader views its rows as two dimensions and is not only read by slices, which are taken of the flat output."""
    made = next(sub.node for sub in node.get_nodes() if sub.is_template())
    rows_mm = torch.ops.torchsim.rows_mm.default
    dots = [x for x in made.origins if x.target in (rows_mm, torch.ops.aten.mm.default, torch.ops.aten.bmm.default)]
    if dots and (dot := max(dots)).target is rows_mm:
        left, right = (x.meta["val"].shape for x in dot.args[:2])
        if len(rows := tuple(d for d in left[len(right) - 2:-1] if d != 1)) == 2:
            return rows
    at = _dot_of(node.get_nodes())
    if at is None or not _is_view(at.args[0]):
        return 1, m
    rows = [m]
    while len(rows) == 1:
        readers = [x for x in at.users if x.op != "output" and getattr(x.meta["val"], "shape", (1,)).count(0) == 0]
        if len(readers) != 1 or not _is_view(readers[0]):
            return 1, m
        at = readers[0]
        rows = [d for d in at.meta["val"].shape[:-1] if d != 1]
    slices = torch.ops.aten.slice.Tensor, torch.ops.aten.select.int
    parts = len(rows) == 2 and rows[0] * rows[1] == m and not all(x.target in slices for x in at.users)
    return tuple(rows) if parts else (1, m)


def _is_view(node):
    """Whether the FX node is a view or a reshape."""
    return node.target in (torch.ops.aten.view.default, torch.ops.aten.reshape.default, torch.ops.aten._unsafe_view.default)


def _dot_of(nodes):
    """The mm in the graph that the template of scheduler nodes `nodes` is, or None."""
    made = next(sub.node for sub in nodes if sub.is_template())
    dots = [x for x in made.origins if x.target is torch.ops.aten.mm.default]
    return dots[0] if len(dots) == 1 else None


class Load(NamedTuple):
    """A tensor a side of the matmul is computed from: elements a 4-byte word holds, whether it is in the scratchpad,
    whether it has every element of a matrix (else it is broadcast), whether its elements are over the lanes (None: it
    has one a matrix), whether it has others for each matrix of a batch (else it is spread over them), and, where it is
    joined to others along k, its (first element, elements) there; turned: whether it lies in another order than read."""
    pack: int
    on_chip: bool
    whole: bool = True
    over_lanes: bool = True
    each: bool = True
    part: tuple = None
    turned: bool = False

    @property
    def full(self):
        """Whether it has every element of the operand."""
        return self.whole and self.each


class Chunks(NamedTuple):
    """A window of a side of the matmul: of each of its matrices or heads, `rows` of 8 elements by `columns` of 128 over
    the lanes. tile: the rows a tile of the whole tensor has, 8 or all where fewer. k: the elements of a chunk along k."""
    parts: int
    rows: int
    columns: int
    tile: int = 8
    k: int = CHUNK

    @property
    def count(self):
        return self.parts * self.rows * self.columns

    @property
    def pairs(self):
        """The chunks of it as pairs of bf16, two rows in one."""
        return self.parts * ceildiv(self.rows, 2) * self.columns

    def of(self, load):
        """The chunks read of `load`: of one joined along k, from the first window that touches it to its end."""
        if load.part is None:
            return self.count
        (first, size), along = load.part, self.rows if self.k == 8 else self.columns
        touched = ceildiv(first + size, self.k) - first // self.k // along * along
        return self.count // along * (1 if size <= self.k else min(along, touched))

    def granules(self, load):
        """The granules read of `load`."""
        return self.of(load) * 16 * self.tile // load.pack

class Side(NamedTuple):
    """What A, B or the output is fused with: its loads, and the ALU operations an element takes."""
    loads: tuple = (Load(2, False),)
    alu: float = 0

    @property
    def on_chip(self):
        """Whether it is one tensor of the scratchpad, read as it lies there."""
        return len(self.loads) == 1 and self.loads[0].on_chip and self.loads[0].whole and not self.loads[0].turned

    def read(self, window):
        """Granules read from DRAM; of a matrix spread over a batch, for a window of one."""
        return sum(window.granules(x) for x in self.loads if not x.on_chip and x.whole and (x.each or window.parts == 1))

class Matmul(NamedTuple):
    """`batch` products [m, k] @ [k, n]; shared: the operand "a" or "b" they all have, as XLA keeps the heads of a
    projection or the parts of its rows, beside: whether a row of each part lies beside those of the others, else the rows of
    a part do. A window is (m, n, k, matrices). lanes: the dimension of A, of B and of the output over the lanes.
    outputs: (elements a word holds, whether in the scratchpad) of each tensor written whole; reduced: (the dimensions it
    keeps, "q" the matrices, whether in the scratchpad) of each reduction of the output. inner: the matmul that makes A in
    the kernel, `a` then having no loads."""
    m: int
    n: int
    k: int
    lanes: str = "kkn"
    a: Side = Side()
    b: Side = Side()
    c: Side = Side(())
    outputs: tuple = ((2, False),)
    reduced: tuple = ()
    batch: int = 1
    shared: str = ""
    beside: bool = False
    inner: "Matmul" = None

    def inside(self, m, n, matrices):
        """(cycles, granules held, granules read) of a window of m x n elements of `matrices` of a matmul another reads
        in its kernel: XLA gives it the reader's window and the whole of K."""
        window = m, n, self.k, matrices
        sizes, extent, _ = self._extents(window)
        chunks = self._chunks(extent)
        mxu, least = self._mxu(extent, sizes, True)
        work = sum(side.cycles(w) for side, w in zip((self.a, self.b, self.c), chunks))
        read = sum(side.read(w) for side, w in zip((self.a, self.b, self.c), chunks))
        return max(mxu + work, least), self._held(window, True)[1] - chunks[2].count * CHUNK, read

    def _made(self, extent):
        """`inside` of the matmul that makes A, for the window `extent`; nothing where A is read."""
        return self.inner.inside(extent["m"], extent["k"], extent["q"]) if self.inner else (0, 0, 0)

    @property
    def _left(self):
        """Whether the kernel leaves something it makes in the scratchpad."""
        return any(on_chip for _, on_chip in (*self.outputs, *self.reduced))

    @property
    def flat(self):
        """This product with its heads as one dimension of columns, or its parts as one of rows."""
        if not self.shared:
            return self
        side = {"a": "n", "b": "m"}[self.shared]
        return self._replace(**{side: getattr(self, side) * self.batch}, batch=1, shared="", beside=False)

    def flat_window(self, window):
        """`window` as as many rows and columns of the `flat` product: a chunk past the end of a head or a part is not in it."""
        m, n, k, matrices = window
        flat = {"a": (m, min(n, self.n) * matrices, k, 1), "b": (min(m, self.m) * matrices, n, k, 1)}
        return flat.get(self.shared, window)

    def _extents(self, window):
        """({dimension: size}, {dimension: elements of it in the window}, the windows along each), "q" for the
        matrices."""
        sizes = dict(m=self.m, n=self.n, k=self.k, q=self.batch)
        extent = {d: min(w, sizes[d]) for d, w in zip("mnkq", (*window, 1)[:4])}
        return sizes, extent, {d: ceildiv(sizes[d], extent[d]) for d in sizes}

    def _chunks(self, extent):
        """The Chunks of A's window, B's and the output's."""
        sizes = dict(m=self.m, n=self.n, k=self.k)

        def shape(sides, lane):
            row = next(d for d in sides if d != lane)
            return Chunks(1 if sides == {"a": "mk", "b": "kn"}.get(self.shared) else extent["q"], ceildiv(extent[row], 8),
                          ceildiv(extent[lane], CHUNK), min(8, next_power_of_2(sizes[row])), 8 if row == "k" else CHUNK)
        return [shape(sides, lane) for sides, lane in zip(("mk", "kn", "mn"), self.lanes)]

    def _held(self, window, chained=False):
        """Granules of the windows the matmul reads and writes, of those with what the operands and the output are fused
        with, and of the buffers its instructions still use. An operand it keeps as pairs of bf16 takes half, and a
        window that is all of its tensor is held once. chained, in a kernel of two matmuls, B takes the whole and a broadcast
        of the scratchpad down the rows a chunk a row."""
        chained = chained or self.inner is not None
        sizes, extent, trips = self._extents(window)
        (wa, wb, wc), (whole_a, whole_b, whole_c) = self._chunks(extent), self._chunks(sizes)
        of_a, of_b = (1 if self.shared == side else trips["q"] for side in "ab")
        part_a, part_b, part_c = (trips["m"] * trips["k"] * of_a > 1, trips["n"] * trips["k"] * of_b > 1,
                                  trips["m"] * trips["n"] * trips["q"] > 1)
        a = (wa.pairs if self._packs() else wa.count) * CHUNK
        b, c = wb.count * CHUNK // (2 if self.lanes[1:] == "nn" and wb.rows > 1 and not chained else 1), wc.count * CHUNK
        windows = (0 if self.a.on_chip else a * (2 if part_b or part_c else 1)) + (
            0 if self.b.on_chip else b * (2 if part_b else 1)) + (
            0 if self._left else c * (2 if part_c else 1))
        copies = 2 if part_c else 1
        loaded = self.a.held(wa, whole_a, 2 if part_a else 1) + self.b.held(wb, whole_b, 2 if part_b else 1)
        loaded += self.c.held(wc, whole_c, copies)
        written = [(copies * wc.count * 16 * wc.tile // pack, on_chip) for pack, on_chip in self.outputs]
        at_once = not chained and self._sums_at_once(extent, trips)
        sums = c if all(pack > 1 for pack, _ in self.outputs) and not at_once else 0
        fused = a + b + loaded + sum(size for size, _ in written) + sums + self._made(extent)[1]
        for kept, _ in self.reduced:
            fused += CHUNK * self._kept(wc, kept) + self._total(sizes, kept)[0]
        if chained:
            fused += sum(CHUNK * w.rows for side, w in ((self.a, wa), (self.b, wb), (self.c, wc)) for x in side.loads
                         if x.on_chip and not x.whole and not x.over_lanes)
        padded = a if wa.rows % 2 and self._packs() else 0
        return windows, fused, padded + loaded + sum(size for size, on_chip in written if not on_chip) + sums

    def _kept(self, window, kept):
        """The chunks of the output's `window` that a reduction which keeps the dimensions `kept` leaves."""
        of = {"q": window.parts, self.lanes[2]: window.columns, "mn".replace(self.lanes[2], ""): window.rows}
        return math.prod(of[d] for d in kept)

    def _over_lanes(self, kept):
        """The dimension over the lanes of a reduction of the output which keeps the dimensions `kept`."""
        return self.lanes[2] if self.lanes[2] in kept else kept.replace("q", "") or "q"

    def _total(self, sizes, kept):
        """(granules held of the f32 result of a reduction of the output which keeps the dimensions `kept`, whether they
        are none because it is too large: it is then read and written in DRAM for each window)."""
        *rows, lanes = [sizes[d] for d in sorted(kept, key=self._over_lanes(kept).__eq__) if sizes[d] > 1] or [1]
        chunks = math.prod(ceildiv(n, 8) for n in rows) * ceildiv(lanes, CHUNK) if rows else ceildiv(lanes, 8 * CHUNK)
        spilled = chunks * CHUNK > HELD_TOTAL_GRANULES
        return 0 if spilled else chunks * CHUNK, spilled

    def _sums_at_once(self, extent, trips):
        """Whether a window has all of k latched at once in the matrix units, so that its f32 sums are held nowhere."""
        if trips["k"] > 1 or self.shared == "a" and extent["q"] > 1:
            return False
        if self.lanes[2] == "m":
            return extent["m"] <= CHUNK
        return extent["k"] <= (LATCHED_TILES * CHUNK if self.lanes[1] == "n" else 8)

    def _mxu(self, extent, sizes, whole_k):
        """(cycles of the matrix units, the least a window takes)."""
        (mc, mt), (nc, nt), (kc, kt) = (self._in_units(extent[d], sizes[d], d, side) for d, side in zip("mnk", "cbb"))
        a_by_m, b_by_n, c_by_m = self.lanes[0] == "m", self.lanes[1] == "n", self.lanes[2] == "m"
        packed = self._packs() and (kc if a_by_m else mc) >= 2
        streams, heads, batch = (extent["q"] if self.shared == side else 1 for side in ("b", "a", ""))
        mc = min(mc, self.m // 8)
        if c_by_m:
            pushes, tiles, latched = nc * heads, (mt if a_by_m else kt) * streams, kc if a_by_m else mc
        else:
            pushes = (max(mc, 8 * ceildiv(mc, 16)) if a_by_m else mc) * streams
            tiles, latched = (nt if b_by_n else kt) * heads, kc if b_by_n else nc
        in_pairs = b_by_n and not c_by_m and kc >= 2
        latch_pack = 2 if packed and c_by_m and not b_by_n or in_pairs else 1
        loads, pairs = 2 * ceildiv(ceildiv(latched, 16), 2), 2 * ceildiv(tiles, 2)
        products = ceildiv(loads * pairs, 4)
        multiply = ceildiv(pushes * products * batch, (2 if packed else 1) * (nt if a_by_m and b_by_n else 1))
        latch = 2 * latched // latch_pack * (tiles // 4) * batch
        accumulate = pushes * pairs * (loads - whole_k) * batch
        latching = 4 * min(16, latched) // (2 if in_pairs and (self.shared or self.batch == 1) else 1)
        least = MXU_START_CYCLES + ceildiv(max(latching, 4 * pushes) * products * batch, 2)
        return (multiply + latch + accumulate) // LOAD_SLOTS, least

    def _packs(self):
        """Whether A is pushed as pairs of bf16."""
        a_by_m, b_by_n, c_by_m = self.lanes[0] == "m", self.lanes[1] == "n", self.lanes[2] == "m"
        if self.k <= 8 or self.batch > 1 and not self.shared and (a_by_m or c_by_m or not b_by_n and self.k % CHUNK):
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


class RaggedDot(NamedTuple):
    """[m, k] whose rows go by `groups` times [groups, k, n], in bf16 and in DRAM: the rule of a ragged dot's window
    of tpu-reversing-notes (RAG). A window is of one group and all of k, in units of 8 rows and 128 columns."""
    groups: int
    m: int
    k: int
    n: int

    @property
    def _scoped_bytes(self):
        """The scratchpad of a kernel."""
        return scoped_bytes()

    @property
    def whole_output(self):
        """Whether the f32 sums of all the output are held, from zeros, and written once at the end: where they take
        three quarters of the scratchpad of a kernel at most."""
        return ceildiv(self.m, 8) * ceildiv(self.n, CHUNK) * 8 * CHUNK * 4 <= self._scoped_bytes * 3 // 4
