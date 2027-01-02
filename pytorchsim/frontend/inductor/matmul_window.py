"""The cycles XLA expects of a matmul's window on a TPU, by which it picks one: the convolution rule of
tpu-reversing-notes (CWN-12 to CWN-37), of a window of m x n elements of the output and k of the summed dimension."""

import functools
import itertools
import math
from typing import NamedTuple

import torch
from torch._inductor.dependencies import MemoryDep
from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.inductor import memory_space_assignment
from pytorchsim.frontend.inductor.matmul_fusion import lanes_last
from pytorchsim.frontend.inductor.reduction_window import ALU, DEFAULT_SCOPED_BYTES, RESERVED_BYTES

GRANULE_BYTES = 32
RAGGED_DOT_BUFFERS = 3
RAGGED_DOT_RESERVED_BYTES = 5 << 19
CHUNK = 128
DRAM_BYTES_PER_CYCLE = 936
SPAD_BYTES_PER_CYCLE = 2 * 4096
READ_LATENCY, WRITE_LATENCY = 1200, 2100
MXU_START_CYCLES = 1024
LOAD_SLOTS, ALU_SLOTS = 3, 4
LATCHED_TILES = 2
HELD_TOTAL_GRANULES = 24 << 15
RETRY_BYTES = 2 << 20
REGISTERS = 64
REGISTER_BYTES = 8 * CHUNK * 4
TRANSPOSE_UNITS, TRANSPOSE_DEPTH = 2, 49
TRANSPOSE_ROWS = 16
TRANSPOSE_INSTRUCTIONS = 16 + 16 + 21 + 1
GROUPED_PER_CRITICAL = 64
CHUNK_INSTRUCTIONS = 5, 9, 11
PLAIN_RESIDUAL_ALU = 4
MEASURED_REGISTERS = 17


def scoped_bytes():
    """The scratchpad bytes of a kernel."""
    machine = config.CONFIG_MACHINE
    return machine.spad_scoped * machine.vector_lanes or DEFAULT_SCOPED_BYTES


def window_bytes():
    """The scratchpad bytes a window may hold: a kernel's own, less what XLA keeps for lowering."""
    return scoped_bytes() - RESERVED_BYTES


def matmul_of(node, m, n, k, batch=1, trip=0, nodes=None, known=(None, None, None)):
    """The Matmul of the mm or bmm kernel of scheduler node `node`, or of its `nodes` about one, as it is fused and placed;
    None before a plan. What it writes may be a part of a tensor. trip: the rows a trip of a loop takes, which slices what
    has rows into the scratchpad, for the Matmul of so many. known: the dimensions of A, B and the output over the lanes,
    where no slot has them."""
    from pytorchsim.frontend.inductor.templates import mm

    heads = heads_of(node, n) if batch == 1 and nodes is None else 1
    outer, inner = parts_of(node, m) if batch == heads == 1 and not trip and nodes is None else (1, m)
    if (found := memory_space_assignment.template_sides(node, inner, nodes)) is None:
        return None
    (sides, written), lanes = found, ""
    pack = lambda name: max(4 // V.graph.get_dtype(name).itemsize, 1)
    hint, real = V.graph.sizevars.optimization_hint, V.graph.scheduler.mutation_real_name
    size = {name: int(hint(V.graph.get_numel(name))) for name, _ in written}
    for dep in (dep for sub in nodes or node.get_nodes() for dep in sub.read_writes.writes):
        if (name := real.get(dep.name, dep.name)) in size and isinstance(dep, MemoryDep):
            size[name] = min(size[name], int(hint(dep.get_numel())))
    whole = {name: count == m * n * batch for name, count in size.items()}
    assigned = lambda name: memory_space_assignment.shape_in(name, False)[-1]
    padded = lambda rows: ceildiv(rows, 8) * 8 / rows
    beside = padded(inner) > padded(outer)
    bias = sum(len(sub.node.inputs) - 2 for sub in nodes or node.get_nodes() if sub.is_template())
    walks, made = list(memory_space_assignment._kernel_walks(node, nodes)), {}
    for axes, elements, lane in zip(("mk", "kn", "mn"), (m * k, k * n, m * n), known):
        loads, ops = sides.get(axes) or sides["kn"]
        slots = [(name, on_chip) for name, on_chip, rows, columns, *_ in loads if rows and columns]
        slots += [(name, on_chip) for name, on_chip in written if axes == "mn" and whole[name]]
        slots = [(name, on_chip) for name, on_chip in slots if on_chip or assigned(name)]
        rows = batch * elements // dict(mk=k, kn=n, mn=n)[axes]
        seen = [turned for name, on_chip in slots
                if (turned := rows_over_lanes(name, on_chip, walks, rows)) is not None]
        turned = (seen + [by_rows for _, _, rows, columns, by_rows, _ in loads if rows and columns] + [False])[0]
        turned = lane == axes[0] if lane else turned
        lanes += axes[0] if turned else axes[1]
        sliced = trip > 0 and "m" in axes
        parted = outer > 1 and "m" in axes
        if parted and beside:
            loads = [(name, on_chip, each, columns, by_rows, rows) for name, on_chip, rows, columns, by_rows, each in loads]
        made[axes] = Side(tuple(Load(pack(name), on_chip or sliced, rows and columns,
                                     (rows if turned else columns) if rows or columns else None,
                                     each or batch == 1 and not parted)
                                for name, on_chip, rows, columns, _, each in loads),
                          sum(ALU.get(op, op not in memory_space_assignment.FREE_OPS) * count for op, count in ops)
                          / (elements * batch) + (bias if axes == "mn" else 0))
    outputs = tuple((pack(name), on_chip or trip > 0) for name, on_chip in written if whole[name])
    m, parts = (outer, inner) if beside else (inner, outer)
    n, matrices = n // heads, heads * batch * parts
    kept = {matrices: "q"} if mm.reduces_matrices(nodes or node.get_nodes()) else {
        n: "n", n * matrices: "qn", m * n: "mn", m: "m", m * matrices: "qm"}
    lengths = dict(q=matrices, m=m, n=n)

    def dimensions(name):  # by the axes folded, as two dimensions of one size share a count
        axes = _kept_dims(nodes or node.get_nodes(), name)
        named = axes is not None and math.prod(lengths[d] for d in axes) == size[name]
        return axes if named else kept[size[name]]

    reduced = tuple((dimensions(name).lstrip("q" if matrices == 1 else ""), on_chip)
                    for name, on_chip in written if not whole[name])
    return Matmul(trip or m, n, k, lanes, made["mk"], made["kn"], made["mn"], outputs, reduced, matrices,
                  "a" if heads > 1 else "b" if parts > 1 else "", beside and parts > 1)


def _kept_dims(parts, name):
    """Of "qmn", the dimensions the reductions that make the buffer `name` in the kernel of scheduler nodes `parts`
    leave, by the axis each folds (mm.folded_axis); None where that does not say."""
    from pytorchsim.frontend.inductor.templates import mm

    real = V.graph.scheduler.mutation_real_name
    made = {real.get(dep.name, dep.name): i for i, sub in enumerate(parts) for dep in sub.read_writes.writes}
    gone, left, seen = set(), [name], set()
    while left:
        if (i := made.get(real.get(x := left.pop(), x))) is None or i in seen or parts[i].is_template():
            continue
        seen.add(i)
        if parts[i].is_reduction():
            if (axis := mm.folded_axis(parts[:i], parts[i])) is None:
                return None
            gone |= set({-1: "n", -2: "m", -3: "mn", 0: "q"}[axis])
        left += [dep.name for dep in parts[i].read_writes.reads]
    return "".join(d for d in "qmn" if d not in gone) if gone else None


def chained_matmul_of(node, m, n, k, inner_k, batch=1):
    """The Matmul of scheduler node `node`'s kernel of two matmuls, `batch` of [m, inner_k] @ [inner_k, k] making the A of
    the last: the lanes of what it makes and of a matrix's weights, stored [columns, rows], where they pad less
    (lanes_last)."""
    first, last = memory_space_assignment.made_inside(node.get_nodes())
    by_columns = lanes_last(m, k)
    weights = lambda rows, columns: None if batch > 1 else "k" if lanes_last(rows, columns) else "n"
    inner = matmul_of(node, m, k, inner_k, batch, nodes=first,
                      known=(None, weights(k, inner_k), "n" if by_columns else "m"))
    outer = matmul_of(node, m, n, k, batch, nodes=last, known=("k" if by_columns else "m", weights(n, k), None))
    return outer and outer._replace(a=Side(()), inner=inner._replace(outputs=(), reduced=()))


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

    def spread(self, load):
        """The words of the lanes a broadcast `load` is spread from, or for one down the rows the rows."""
        side = self.rows * self.columns if load.whole else {True: self.columns, False: self.rows}.get(load.over_lanes, 1)
        return side * (self.parts if load.each else 1)

    def touched(self, load, whole):
        """The chunks of a broadcast `load` a window touches, where `whole` is the operand: of matrices that are the rows
        of its tiles, those from any first one."""
        if load.whole:
            return self.rows * self.columns
        elements = {True: CHUNK * self.columns, False: 8 * self.rows}.get(load.over_lanes, 1)
        if not load.each or load.over_lanes is None or whole.parts == 1:
            return ceildiv(elements * (self.parts if load.each else 1), 8 * CHUNK)
        rows = self.parts // 8 if self.parts % 8 == 0 else ceildiv(self.parts - 1, 8) + 1
        return min(ceildiv(whole.parts, 8), rows) * ceildiv(elements, CHUNK)


class Side(NamedTuple):
    """What A, B or the output is fused with: its loads, and the ALU operations an element takes."""
    loads: tuple = (Load(2, False),)
    alu: float = 0

    @property
    def on_chip(self):
        """Whether it is one tensor of the scratchpad, read as it lies there."""
        return len(self.loads) == 1 and self.loads[0].on_chip and self.loads[0].whole and not self.loads[0].turned

    def cycles(self, window):
        if self.on_chip and self.loads[0].each and not self.alu:
            return 0
        load = sum(window.of(x) // ALU_SLOTS if x.full else window.spread(x) * (1 if x.whole or x.over_lanes else 8)
                   for x in self.loads)
        return load + int(self.alu * window.count / ALU_SLOTS)

    def held(self, window, whole, copies):
        """Granules the loads from DRAM hold, in `copies` windows of the `whole` operand; one of the scratchpad is read as it lies there."""
        held = 0
        for x in self.loads:
            if x.full and not x.on_chip:
                held += copies * window.granules(x)
            elif not x.on_chip:
                held += CHUNK * window.spread(x) + copies * CHUNK // x.pack * window.touched(x, whole)
        return held

    def read(self, window):
        """Granules read from DRAM; of a matrix spread over a batch, for a window of one."""
        return sum(window.granules(x) for x in self.loads if not x.on_chip and x.whole and (x.each or window.parts == 1))

    def transfer(self, window, whole):
        """The cycles of reading a window: of its bytes the share of the loads in DRAM, by their chunks in the `whole`
        operand, at DRAM's rate."""
        if not (granules := self.read(window)):
            return 0
        along = whole.rows if whole.k == 8 else whole.columns
        size = lambda x: whole.touched(x, whole) if not x.full else (
            whole.count // along * ceildiv(x.part[1], whole.k) if x.part else whole.count)
        far = sum(size(x) for x in self.loads if not x.on_chip) / sum(map(size, self.loads))
        read = granules * GRANULE_BYTES
        return int(READ_LATENCY + read * far / DRAM_BYTES_PER_CYCLE + read * (1 - far) / SPAD_BYTES_PER_CYCLE)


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

    def _turned(self):
        """This product as XLA makes one whose A and output have the rows over the lanes: B^T @ A^T; else None."""
        if self.lanes[0] != "m" or self.lanes[2] != "m" or self.batch > 1 or self.inner:
            return None
        reduced = tuple(({"m": "n", "n": "m"}[d], on_chip) for d, on_chip in self.reduced)
        return self._replace(m=self.n, n=self.m, a=self.b, b=self.a, reduced=reduced,
                             lanes=self.lanes[1].replace("n", "m") + "nn")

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

    def held(self, window):
        """Bytes of the scratchpad a window holds, the more of XLA's two counts, which has to stay below the limit with
        the first."""
        windows, fused, _ = self._held(window)
        return max(windows + 1, fused) * GRANULE_BYTES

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

    def _spilled(self, window):
        """Bytes of registers XLA spills in the last block of a K loop that rounds, stores and reduces the output, counted
        before generating it: none while its scheduler keeps the stores among the transpositions' instructions.
        MEASURED_REGISTERS, the registers of the row under way, is measured on XLA's compiles and not derived."""
        sizes, extent, trips = self._extents(window)
        if trips["k"] == 1 or not self.outputs or any(pack == 1 for pack, _ in self.outputs) or all(
                self.lanes[2] in kept for kept, _ in self.reduced):
            return 0
        lane, row = self.lanes[2], "mn".replace(self.lanes[2], "")
        wc = self._chunks(extent)[2]
        rows, columns = wc.rows, wc.columns
        transpositions = ceildiv(rows, TRANSPOSE_ROWS)
        residual = any(x.whole for x in self.c.loads)
        per_chunk = CHUNK_INSTRUCTIONS[residual + (residual and self.c.alu > PLAIN_RESIDUAL_ALU)]
        instructions = per_chunk * rows * columns + rows * (columns % 2) - rows + 1
        instructions += TRANSPOSE_INSTRUCTIONS * transpositions - (TRANSPOSE_ROWS * transpositions - rows)
        if trips[lane] > 1:
            instructions += 2 * transpositions
        cut = lambda d, chunks, unit: chunks - (sizes[d] - (trips[d] - 1) * chunks * unit) // unit if trips[d] > 1 else 0
        if masked := cut(row, rows, 8):
            instructions += masked * (columns + 5 + columns % 2) + 9 * transpositions - 9
        if masked := cut(lane, columns, CHUNK):
            instructions += masked * (rows + 5) + 1
        if instructions <= GROUPED_PER_CRITICAL * (TRANSPOSE_ROWS * transpositions + rows):
            return 0
        live = rows * columns + TRANSPOSE_ROWS * transpositions - TRANSPOSE_UNITS * TRANSPOSE_DEPTH
        return (live - REGISTERS + MEASURED_REGISTERS) * REGISTER_BYTES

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

    def cycles(self, window):
        """(cycles of the whole matmul in windows of `window`, cycles of one); a reduction also walks what the last
        windows have past the output's ends."""
        if turned := self._turned():
            return turned.cycles((window[1], window[0], window[2]))
        sizes, extent, trips = self._extents(window)
        whole_k = trips["k"] == 1
        (wa, wb, wc), (whole_a, whole_b, whole_c) = self._chunks(extent), self._chunks(sizes)
        c = wc.count
        mxu, least = self._mxu(extent, sizes, whole_k)
        stored = self.c.cycles(wc) + sum(pack * (c // ALU_SLOTS) for pack, _ in self.outputs)
        spilled = CHUNK * sum(self._kept(wc, kept) for kept, _ in self.reduced if self._total(sizes, kept)[1])
        for kept, _ in self.reduced:
            stored = self._reduce(stored, wc, whole_c, trips, kept)
        stored += spilled
        work = mxu + self.a.cycles(wa) + self.b.cycles(wb)
        made, _, read = self._made(extent)
        one = max(work + (stored if whole_k else 0), least)
        if self.inner:
            one = made + work + (stored if whole_k else 0) + least
        written = self.c.read(wc) + sum(c * 16 * wc.tile // pack for pack, on_chip in self.outputs if not on_chip)
        if all(pack > 1 for pack, _ in self.outputs):
            written += c * CHUNK
        written += 2 * spilled
        store = int(WRITE_LATENCY + written * GRANULE_BYTES / DRAM_BYTES_PER_CYCLE) if written else 0
        last = 0 if self._left else store
        read_a, read_b = self.a.transfer(wa, whole_a), self.b.transfer(wb, whole_b)
        read_a += int(WRITE_LATENCY + read * GRANULE_BYTES / DRAM_BYTES_PER_CYCLE) if read else 0
        batches = 1 if self.shared else trips["q"]
        columns = trips["n"] * (1 if self.shared == "b" else trips["q"])
        windows = trips["m"] * trips["n"] * trips["q"]
        if whole_k:
            total = read_a + read_b + last + one + (batches - 1) * max(one, store + read_a + read_b)
            total += (columns - batches) * max(one, last + read_b + (read_a if windows > columns else 0))
            return total + (windows - columns) * max(one, store + read_a), one
        put = stored + c
        total = read_a + read_b + last + put + one + (windows - 1) * max(one + put, store + read_a + read_b)
        return total + windows * (trips["k"] - 1) * max(one, read_a + read_b), one

    def _reduce(self, stored, window, whole, trips, kept):
        """The `stored` cycles of the output's fusion with those of a reduction in it that keeps the dimensions `kept`."""
        rows, lanes = sorted("mn", key=self.lanes[2].__eq__)
        left, gone = self._kept(window, kept), [d for d in "qmn" if d not in kept and (d != "q" or self.batch > 1)]
        past = sum((getattr(window, side) * trips[d] - getattr(whole, side)) * window.count // getattr(window, side)
                   for side, d in (("parts", "q"), ("rows", rows), ("columns", lanes)))
        if gone == [lanes]:
            return max(stored, 2 * left) + past
        return stored + past + (window.count // left - all(trips[d] == 1 for d in gone)) * max(0, 8 - left) // ALU_SLOTS

    @functools.cache
    def window(self, limit):
        """The window XLA compiles with: that of _search, searched again in fewer bytes, scratchpad operands counted as
        copies, up to twice, while its buffers and spilled registers do not fit the scratchpad together."""
        if turned := self._turned():
            return (found := turned.window(limit)) and (found[1], found[0], *found[2:])
        found = self._search(limit)
        copied = self._replace(**{name: side._replace(loads=tuple(x._replace(on_chip=False) for x in side.loads))
                                  for name, side in zip("abc", (self.a, self.b, self.c))})
        for retry in range(2):
            spilled = found and self._spilled(found)
            if not found or self._held(found)[2] * GRANULE_BYTES + spilled <= scoped_bytes():
                break
            found = self._search(limit - (spilled if retry else RETRY_BYTES), copied) or found
        return found

    def _search(self, limit, copied=None):
        """The (m, n, k, matrices) of fewest cycles that holds at most `limit` bytes, as does `copied`'s, the first of
        equals, or None; what a reduction keeps is cut in whole words of the lanes."""
        a_by_m, b_by_n, c_by_m = self.lanes[0] == "m", self.lanes[1] == "n", self.lanes[2] == "m"

        def sides(size, over_lanes):
            unit = CHUNK if over_lanes else 8
            return [w * unit for w in _splits(ceildiv(size, unit))]

        kept = {self._over_lanes(dims) for dims, _ in self.reduced}
        rows = sides(self.m, c_by_m or a_by_m or "m" in kept)
        if self.batch > 1 and not (self.shared or c_by_m or a_by_m):
            rows = sorted({*rows, *sides(self.m, True)})
        windows = itertools.product(sides(self.n, b_by_n or not c_by_m or "n" in kept), rows, _splits(self.batch),
                                    sides(self.k, not (a_by_m and b_by_n)))
        fitting = [w for n, m, q, k in windows
                   if self.held(w := (m, n, k, q)) <= limit and (copied is None or copied.held(w) <= limit)]
        return min(fitting, key=lambda w: (*self.cycles(w), self._held(w)[1]), default=None)

    def tile(self, window, fits):
        """`window` as blocks: each side the power of two over it, all of one a chunk has, then halved, each time the
        side whose half costs fewest cycles, until `fits` takes the tile; None where none does. XLA's window along K, which
        a program loops over, leaves no part of one: a K block that does is halved where its half leaves none."""
        tile = tuple(next_power_of_2(max(min(w, d), min(d, CHUNK), 8)) for w, d in zip(window, (self.m, self.n, self.k)))
        tile += (next_power_of_2(min(window[3], self.batch)),)
        least = CHUNK, CHUNK, CHUNK, 1
        while not fits(tile):
            halves = [tile[:i] + (w // 2,) + tile[i + 1:] for i, w in enumerate(tile) if w > least[i]]
            if not halves:
                return None
            tile = min(halves, key=self.cycles)
        m, n, k, q = tile
        whole = (m, n, k // 2, q)
        return whole if CHUNK < k < self.k and self.k % k and self.k % whole[2] == 0 and fits(whole) else tile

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


def _splits(count):
    """The window sizes XLA tries along a dimension of `count` units: the smallest of each number of windows."""
    return [w for w in range(1, count + 1) if ceildiv(count, ceildiv(count, w)) == w]


class RaggedDot(NamedTuple):
    """[m, k] whose rows go by `groups` times [groups, k, n], in bf16 and in DRAM: the rule of a ragged dot's window
    of tpu-reversing-notes (RAG). A window is of one group and all of k, in units of 8 rows and 128 columns."""
    groups: int
    m: int
    k: int
    n: int

    def window(self):
        """The (rows, columns) of fewest cycles that fit the scratchpad of a kernel, or None."""
        budget = self._scoped_bytes - RAGGED_DOT_RESERVED_BYTES
        rows, columns = ceildiv(self.m, 8), ceildiv(self.n, CHUNK)
        most = ceildiv(max(CHUNK, ceildiv(self.m, 2 * self.groups)), 8)
        splits = lambda w, size: w == ceildiv(size, ceildiv(size, w))
        windows = [(r, c) for c in range(1, columns + 1) if splits(c, columns) for r in range(1, min(rows, most) + 1)
                   if splits(r, rows) or splits(ceildiv(r, 16), ceildiv(rows, 16))]
        for limit in (budget * 6 // (RAGGED_DOT_BUFFERS + 4), budget):
            if fitting := [(*self.cycles(w), self.held(w), w) for w in windows if self.held(w) <= limit]:
                r, c = min(fitting)[-1]
                return r * 8, c * CHUNK
        return None

    @property
    def _scoped_bytes(self):
        """The scratchpad of a kernel."""
        return scoped_bytes()

    @property
    def whole_output(self):
        """Whether the f32 sums of all the output are held, from zeros, and written once at the end: where they take
        three quarters of the scratchpad of a kernel at most."""
        return ceildiv(self.m, 8) * ceildiv(self.n, CHUNK) * 8 * CHUNK * 4 <= self._scoped_bytes * 3 // 4

    def held(self, window):
        """Bytes of the scratchpad a window holds: the buffers of each side, A unpacked, the mask and the sums."""
        r, c = window
        rows, columns, k = ceildiv(self.m, 8), ceildiv(self.n, CHUNK), ceildiv(self.k, CHUNK)
        chunks = RAGGED_DOT_BUFFERS * ceildiv(self.k, 8) * c + 2 * r
        chunks += (4 * r + r + r % 2 if self.m > 4 else 5) * k
        chunks += 2 * rows * columns if self.whole_output else 0
        chunks += 0 if r >= rows and c >= columns else 4 * r * c
        return chunks * 8 * CHUNK * 2

    def cycles(self, window):
        """(cycles of the whole ragged dot, cycles of one window)."""
        r, c = window
        rows, columns, k8, k = ceildiv(self.m, 8), ceildiv(self.n, CHUNK), ceildiv(self.k, 8), ceildiv(self.k, CHUNK)
        loads, pairs = 2 * ceildiv(k, 2), 2 * ceildiv(c, 2)
        products = ceildiv(loads * pairs, 4)
        multiply = ceildiv(r * products, 2 if r >= 2 else 1)
        mxu = multiply + (2 * k8 // (2 if k8 >= 2 else 1)) * (c // 4) + r * pairs * (loads - 1)
        by_n, by_m = ceildiv(columns, c), ceildiv(rows, r)
        padding = r * (by_n * c - columns) + c * (by_m * r - rows)
        one = max(mxu // LOAD_SLOTS + r * k + k8 * c // ALU_SLOTS + 3 * r * c // ALU_SLOTS + 16 * r + padding
                  + (0 if self.whole_output else CHUNK * r * c), MXU_START_CYCLES + 32 * products)
        a_bytes = r * k * 2048 if self.m > 4 else k * 512 * ceildiv(self.m, 2)
        a = int(READ_LATENCY + a_bytes / DRAM_BYTES_PER_CYCLE)
        b = int(READ_LATENCY + k8 * c * 2048 / DRAM_BYTES_PER_CYCLE)
        out = int(WRITE_LATENCY + r * c * 4096 * (1 if self.whole_output else 3) / DRAM_BYTES_PER_CYCLE)
        again = by_n * (by_n - 1)
        steps = ((by_n - 1, out + b + a), (again, out + b + (a if by_m > 1 else 0)),
                 (by_n * self.groups * by_m - by_n - again, out + a))
        return a + b + out + one + sum(max(count * one, count * move) for count, move in steps), one
