"""The cycles XLA expects of a matmul's window on a TPU, by which it picks one: the convolution rule of
tpu-reversing-notes (CWN-12 to CWN-37), of a window of m x n elements of the output and k of the summed dimension."""

import math
from typing import NamedTuple

import torch
from torch._inductor.runtime.runtime_utils import ceildiv
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.inductor import memory_space_assignment
from pytorchsim.frontend.inductor.reduction_window import DEFAULT_SCOPED_BYTES, RESERVED_BYTES

RAGGED_DOT_BUFFERS = 3
CHUNK = 128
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

class Side(NamedTuple):
    """What A, B or the output is fused with: its loads, and the ALU operations an element takes."""
    loads: tuple = (Load(2, False),)
    alu: float = 0

    @property
    def on_chip(self):
        """Whether it is one tensor of the scratchpad, read as it lies there."""
        return len(self.loads) == 1 and self.loads[0].on_chip and self.loads[0].whole and not self.loads[0].turned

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
