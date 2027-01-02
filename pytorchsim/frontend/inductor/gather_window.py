"""How XLA runs a large gather of whole rows on a TPU: in one loop over its rows with the fusions that read it, by libtpu
0.0.54's PostFusionSubgraphPipeliner (EvaluateFusionSequence @74f3e70, SelectTileSize @74f9b30); a smaller one is a
kernel of its own window. And the blocks of our kernels that gather."""

import math
from collections import Counter
from typing import NamedTuple

import torch
from torch._inductor.loop_body import LoopBody, MemoryUsageType
from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2
from torch._inductor.virtualized import V
from triton._utils import TRITON_MAX_TENSOR_NUMEL

from pytorchsim import config
from pytorchsim.frontend.inductor import matmul_fusion
from pytorchsim.frontend.inductor.reduction_window import DEFAULT_SCOPED_BYTES
from pytorchsim.frontend.postgrad.compute_dot_operands import _source as source

LEAST_GATHERED_BYTES = 32 << 20
RESERVED_BYTES = 2 << 20
DEFAULT_ROWS = 128
LEAST_TRIPS = 4
BLOCK_BYTES = 512
SUBLANES = 8
CHUNK_ELEMENTS = 1024
MOST_DEFAULT_LENGTH = 2048
INDEX_BYTES = 4

aten = torch.ops.aten
PICKS = {aten.index.Tensor, aten._unsafe_index.Tensor}
SUMS = {aten.sum.dim_IntList}
CONVERSIONS = {torch.ops.prims.convert_element_type.default}
STAGED = "npu_staged"
DOTS = {aten.mm.default: 1, aten.addmm.default: 2}


class Gather(NamedTuple):
    """`length` output rows, each from `picks` gathered rows of `row_bytes`; the bytes of each array no trip takes a part
    of, `stationary`, the gathered one with them; the bytes an output row takes of each other array, `streams`, and how
    many arrays of rows the kernel writes."""
    length: int
    picks: int
    row_bytes: int
    stationary: tuple
    streams: tuple
    outputs: int


def _loop_bytes():
    """The loop's share of the scratchpad."""
    machine = config.CONFIG_MACHINE
    return (machine.spad_scoped * machine.vector_lanes or DEFAULT_SCOPED_BYTES) - RESERVED_BYTES


def _is_held(size):
    """Whether a stationary array of `size` bytes stays in the scratchpad during a loop."""
    return size <= _loop_bytes() * 3 // 4


def rows_a_trip(gather):
    """The output rows of a trip, or None where XLA leaves the gather one kernel. A stationary array stays in the
    scratchpad where it takes at most 3/4 of the loop's share (@74f4ab8), which is less for it."""
    length, picks, row_bytes, stationary, streams, outputs = gather
    if length * picks * row_bytes < LEAST_GATHERED_BYTES:
        return None
    limit = _loop_bytes()
    held = sum(n for n in stationary if _is_held(n))
    reshaped = ceildiv(picks, SUBLANES) * SUBLANES if picks % SUBLANES and picks > 1 else 0
    a_row = sum(streams) + (picks + reshaped + outputs) * row_bytes
    align = math.lcm(*(BLOCK_BYTES // math.gcd(BLOCK_BYTES, n) for n in streams))
    whole = picks % SUBLANES == 0
    return (_select_tile(length, a_row, limit - held, whole, align, bool(held) or not whole)
            or held and _select_tile(length, a_row, limit, whole, align, True) or None)


def _select_tile(length, a_row, limit, whole, align, no_default):
    """SelectTileSize: DEFAULT_ROWS where it may be; else the largest power of two of LEAST_TRIPS trips that fits, whole
    chunks and an even trip count first, then whole chunks, then an even count; else the fewest trips that fit."""
    least = max(1 if whole else 16, align)

    def fits(rows, even=True):
        return (rows >= least and rows % align == 0 and length % rows == 0 and length // rows >= LEAST_TRIPS
                and rows * a_row <= limit and not (even and length // rows % 2))

    if not no_default and (whole or length <= MOST_DEFAULT_LENGTH) and fits(DEFAULT_ROWS):
        return DEFAULT_ROWS
    powers = [1 << i for i in reversed(range((length // LEAST_TRIPS).bit_length()))]
    chunks = [rows for rows in powers if rows % CHUNK_ELEMENTS == 0]
    trips = [n for n in range(1, length + 1) if length % n == 0]
    tried = [(rows, True) for rows in chunks] + [(rows, False) for rows in chunks] + [(rows, True) for rows in powers]
    tried += [(length // n, True) for n in trips if n % 2 == 0]
    if whole or length <= MOST_DEFAULT_LENGTH:
        tried += [] if no_default else [(DEFAULT_ROWS, False)]
    tried += [(length // n, False) for n in trips]
    return next((rows for rows, even in tried if fits(rows, even)), 0)


class Loop(NamedTuple):
    """XLA's loop over a gather: the `outer` rows of its results, each of `picks` of the table, those `rows` a trip takes
    (0 for no loop), the reduction `total` of each row's picks, whether the kernel that reads that runs in the loop too
    (`with_reader`), what each of its fusions computes behind the gather or the reduction, and the last node of each."""
    outer: int
    picks: int
    rows: int = 0
    total: torch.fx.Node | None = None
    with_reader: bool = False
    fusions: tuple = ()
    ends: tuple = ()


def _bytes(node):
    return node.meta["val"].numel() * node.meta["val"].dtype.itemsize


def _is_view(node):
    return getattr(node.target, "is_view", False)


def viewed(node):
    """What `node` is a view of, through every view, or itself."""
    while _is_view(node):
        node = node.args[0]
    return node


def _is_computed(node):
    """Whether a loop fusion computes `node`: elementwise, a view, or a dot's own operand (compute_dot_operands), but no
    copy a loop holds."""
    return STAGED not in node.meta and (_is_view(node) or node.target is torch.ops.higher_order.invoke_quant
                                        or torch.Tag.pointwise in getattr(node.target, "tags", ()))


def _fusion_of(node, dot=False):
    """`node` and what is computed of it alone, each step the one reader of the last and of as many elements, as XLA
    fuses none that repeats a result; with `dot`, a matmul it is added to too, as XLA fuses both."""
    nodes = [node]
    while (len(node.users) == 1 and (_is_computed(user := next(iter(node.users))) or dot and user.target in DOTS)
           and user.meta["val"].numel() == node.meta["val"].numel()):
        nodes.append(node := user)
    return nodes


def _has_rows(x, node):
    """Whether `x`, which `node` reads, goes along the first axis of `node`: as all it makes that of does, but what is
    broadcast over that axis."""
    small, whole = (n.meta["val"].shape for n in (x, node))
    if small.numel() >= whole.numel():
        return True
    axis = next(d for d, n in enumerate(whole) if n != 1) - len(whole) + len(small)
    return axis >= 0 and small[axis] != 1


def _operands(last, first, total):
    """What the fusion that makes `last` of `first`, the reduction `total` in it too, reads beside it: (the tensors it
    goes through by rows, those it reads whole, as a dot's second, the dot or None), each tensor with its readers and
    what they read of it, a view or itself."""
    sliced, whole, todo, dot = {}, {}, [(last, True)], None
    while todo:
        node, by_rows = todo.pop()
        second = node.args[DOTS[node.target]] if node.target in DOTS else None
        dot = node if second is not None else dot
        for x in node.all_input_nodes:
            if not isinstance(x.meta.get("val"), torch.Tensor) or x.meta["val"].numel() == 1:
                continue
            read, alone, weight, rows = x, len(x.users) == 1, x is second, by_rows and _has_rows(x, node)
            while x is not first and _is_view(x):
                rows = rows and _has_rows(x.args[0], x)
                x = x.args[0]
                alone = alone and len(x.users) == 1
            if x is first or x.meta["val"].numel() == 1:
                continue
            if x is total or not weight and alone and (_is_computed(x) or dot is None and x.target in DOTS):
                todo.append((x, rows))
            else:
                (sliced if rows and not weight else whole).setdefault(x, []).append((node, read))
    return sliced, whole, dot


def _is_chained(dot, added):
    """Whether XLA has a matmul that makes the A of `dot`, which `added` is added to, in the kernel of `dot`
    (matmul_fusion.Chain); of two matmuls the later one."""
    a, b = (dot.args[DOTS[dot.target] - i] for i in (1, 0))
    made = source(a)
    read = [made] if made.target in DOTS else [source(x) for x in made.all_input_nodes]
    dots = [x for x in read if x.target in DOTS]
    if not dots:
        return False
    up, pack = dots[-1], lambda x: max(4 // x.meta["val"].dtype.itemsize, 1)
    (m, h), i, n = up.args[DOTS[up.target] - 1].meta["val"].shape, up.meta["val"].shape[1], b.meta["val"].shape[1]
    if a.meta["val"].numel() != m * i:
        return False
    body = getattr(dot.graph.owning_module, made.args[0].target).graph.nodes if (
        made.target is torch.ops.higher_order.invoke_quant) else []
    ops = Counter(x.target._schema.name.split("::")[1] for x in body if x.op == "call_function" and _is_computed(x)
                  and not _is_view(x) and x.target not in {*CONVERSIONS, aten.clone.default})
    ops["truediv"] = ops.pop("div", 0)
    others = tuple(matmul_fusion.Read(x.name, pack(x)) for x in dots[:-1])
    between = [] if made is up else [matmul_fusion.Loop(others, tuple(ops.items()), pack(a))]
    behind = [matmul_fusion.Loop((matmul_fusion.Read(added.name, pack(added)),), (("add", 1),), pack(dot))]
    return matmul_fusion.Chain(m, h, i, n, between, behind).meets() is not None


def is_row_pick(node):
    """Whether `node` picks whole rows of a tensor by one index."""
    if node.op != "call_function" or node.target not in PICKS:
        return False
    table, indices = node.args[:2]
    return (len(indices) == 1 and indices[0].meta["val"].dtype not in (torch.bool, torch.uint8)
            and table.meta["val"][0].numel() > 1)


def loop_of(pick):
    """The Loop of XLA (PostFusionSubgraphPipeliner) over the gather `pick`, an FX node that is_row_pick, for static
    shapes: the gather, the fusion that reads it and, behind a reduction of each row's picks, the reduction's one
    reader, a loop's fusion or a dot's; without that reader where the three have no tile, or it holds two matmuls."""
    if "gather_loop" not in pick.meta:
        pick.meta["gather_loop"] = _find_loop(pick)
    return pick.meta["gather_loop"]


def _find_loop(pick):
    index = pick.args[1][0]
    if not all(isinstance(n, int) for x in (pick, pick.args[0], index) for n in x.meta["val"].shape):
        return None
    rows, gathers = index.meta["val"].numel(), _fusion_of(pick)
    last = gathers[-1]
    outer, picks = rows, 1
    reader = next(iter(last.users)) if len(last.users) == 1 else None
    total = None
    if reader is not None and reader.target in SUMS:
        shape = reader.args[0].meta["val"].shape
        dims = sorted(d % len(shape) for d in reader.args[1] or range(len(shape)))
        if dims == list(range(1, len(dims) + 1)) and shape[0] * math.prod(shape[d] for d in dims) == rows:
            total, outer, picks = reader, shape[0], rows // shape[0]

    def tile(ends):
        """The rows a trip of the loop whose fusions end in `ends`, each of what the one before makes."""
        stationary, streams = [_bytes(pick.args[0])], [picks * INDEX_BYTES]
        for first, end in zip([pick, *ends], ends):
            through, constant, _ = _operands(end, first, total)
            stationary += map(_bytes, constant)
            streams.append(_bytes(end) // outer)
            for x in through:
                shape, size = [n for n in x.meta["val"].shape if n != 1], x.meta["val"].dtype.itemsize
                size = min(size, INDEX_BYTES) if len(shape) == 1 else size
                streams.append(math.prod(shape) // outer * size)
        return rows_a_trip(Gather(outer, picks, _bytes(pick) // rows, tuple(stationary), tuple(streams), 0)) or 0

    if total is None:
        return Loop(outer, 1, tile([last]) if last is not pick else 0, fusions=(tuple(gathers[1:]),), ends=(last,))
    end = total
    while len(end.users) == 1 and next(iter(end.users)).target in CONVERSIONS:
        end = next(iter(end.users))
    reads = _fusion_of(end, dot=True)
    last = reads[-1]
    dot = _operands(last, end, total)[2]
    both = tile([end, last]) if last is not end and not (dot and _is_chained(dot, end)) else 0
    return Loop(outer, picks, both or tile([end]), total, both > 0,
                (tuple(gathers[1:]), tuple(reads[1:]) if both else (total,)), (end, last) if both else (end,))


def held_by(pick):
    """What XLA's loop over the gather `pick` holds in the scratchpad for all its trips, a copy made first
    (*_vmem_stage): the table it gathers from and a matrix its dot multiplies by, where they stay there (_is_held), and
    a mask of its rows; {what is read of each: its readers}."""
    loop, held = loop_of(pick), {}
    if loop is None or not loop.rows:
        return held
    found = {pick.args[0]: [(pick, pick.args[0])]}
    for first, end in zip([pick, *loop.ends], loop.ends):
        by_rows, whole, _ = _operands(end, first, loop.total)
        masks = {x: reads for x, reads in by_rows.items() if x.meta["val"].dtype == torch.bool}
        for x, reads in (*whole.items(), *masks.items()):
            found.setdefault(x, []).extend(reads)
    for reader, read in (pair for x, reads in found.items() if _is_held(_bytes(x)) for pair in reads):
        held.setdefault(read, []).append(reader)
    return held


def loop_of_reduction(total, find=loop_of):
    """The Loop whose gather the reduction `total`, an FX node, folds, or None; `find` it in a graph that still changes."""
    node = total.args[0]
    while not is_row_pick(node):
        size = node.meta["val"].numel() if _is_computed(node) else 0
        node = next((x for x in node.all_input_nodes if isinstance(x.meta.get("val"), torch.Tensor)
                     and x.meta["val"].numel() == size), None)
        if node is None:
            return None
    loop = find(node)
    return loop if loop is not None and loop.total is total else None


def reshapes_in_loop(total):
    """Whether XLA folds the reduction `total`, an FX node, in a loop over the gather it folds, each trip of which takes
    the rows it gathered to the shape the reduction reads."""
    loop = loop_of_reduction(total, _find_loop) if total.target in SUMS else None
    return loop is not None and loop.rows > 0


def made_in_loops(graph):
    """What XLA's loops over the gathers of `graph`, which still changes, compute behind each gather, but for a fusion
    with a dot, an operand of it or what it is added to, whose result XLA copies in a kernel of its own."""
    found = [(pick, loop) for pick in filter(is_row_pick, graph.nodes) if (loop := _find_loop(pick)) and loop.rows]
    return {n for pick, loop in found for fusion, first, end in zip(loop.fusions, [pick, *loop.ends], loop.ends)
            if _operands(end, first, loop.total)[2] is None for n in (*fusion, end)}


def _picks(node):
    """The gathers, FX nodes that are is_row_pick, that the kernel of scheduler node `node` computes: it loads by an index
    it loaded, as the kernel that only makes the index, of the same FX node, does not."""
    return [*filter(is_row_pick, {o for sub in node.get_nodes() if getattr(
        getattr(sub, "_body", None), "indirect_vars", ()) for o in sub.node.get_origins()})]


def loops(node):
    """The Loops of the gathers that the kernel of scheduler node `node` computes."""
    return [loop for loop in map(loop_of, _picks(node)) if loop is not None]


def gathered_in_loops(node):
    """The bytes of each gather that the kernel of scheduler node `node` computes in a loop."""
    return [_bytes(pick) for pick in _picks(node) if (loop := loop_of(pick)) is not None and loop.rows]


def trip_bytes(node):
    """(The bytes that the loops in which the kernel of scheduler node `node` gathers hold on chip for a trip, the indices
    of its rows and those rows, their picks padded to the sublanes where a reduction reads them; those rows alone)."""
    held = gathered = 0
    for pick in _picks(node):
        if (loop := loop_of(pick)) is not None and loop.rows:
            rows = _bytes(pick) * loop.rows // loop.outer
            picks = ceildiv(loop.picks, SUBLANES) * SUBLANES if loop.picks > 1 else 1
            held += loop.rows * loop.picks * INDEX_BYTES + rows * picks // loop.picks
            gathered += rows
    return held, gathered


def rows_in_loop(node):
    """The rows a trip of the loop that the kernel of scheduler node `node`, which reads a reduction, runs in, or 0."""
    return next((loop.rows for loop in loops(node) if loop.with_reader), 0)


def goes_through(node, name):
    """Whether the kernel of scheduler node `node` runs in a loop over the rows of the buffer `name`: XLA's loops slice
    what they read, and update what they leave, in HBM."""
    return any(loop.rows for loop in loops(node)) and _real(name) in read_by_rows(node) | {
        _real(made) for made in node.get_buffer_names()}


def _real(name):
    """The buffer `name` is a later state of, or `name`."""
    return V.graph.scheduler.mutation_real_name.get(name, name)


def read_by_rows(node):
    """The buffers of which a loop over the rows that the kernel of scheduler node `node` makes reads a few rows a trip:
    those its parts read along their first axis, but no matrix that a dot multiplies by, nor what computes one."""
    rows, held = set(), set()
    for sub in reversed(node.get_nodes()):
        if isinstance(body := getattr(sub, "_body", None), LoopBody):
            first = next((v for v, n in zip(body.iter_vars, body.sizes[0]) if n != 1), None)
            loads = {(load.buffer_name, body.indexing_exprs[load.index_name]) for load in body.memory_usage[
                MemoryUsageType.LOAD]}
            if held.isdisjoint(sub.get_buffer_names()):
                rows |= {name for name, index in loads if first in index.free_symbols}
            else:
                held |= {name for name, _ in loads}
        elif sub.is_template():
            a, b = (x.get_name() for x in sub.node.inputs[:2])
            rows.add(a)
            held.add(b)
    return {_real(name) for name in rows - held if staged_from(name) is None}


def visited(node, place):
    """The buffers the kernel of scheduler node `node`, which runs in a loop, reads in the order XLA visits them: back
    from its last part, through what the kernel makes itself first, a dot's operands in their order, others as they are
    made (`place`); the indices of the rows and the table last."""
    from pytorchsim.frontend.inductor import memory_space_assignment

    parts = node.get_nodes()
    makers = {name: sub for sub in parts for name in sub.get_buffer_names()}
    read, rows, tables, done = [], set(), set(), set()

    def visit(sub):
        if sub in done:
            return
        done.add(sub)
        names = sorted({dep.name for dep in sub.read_writes.reads}, key=lambda name: (name not in makers, place(name)))
        if sub.is_template():
            operands = [x.get_name() for x in sub.node.inputs]
            names.sort(key=lambda name: operands.index(name) if name in operands else len(operands))
        for name in names:
            if makers.get(name, sub) is sub:
                read.append(name)
            else:
                visit(makers[name])
        if indices := _indices_of(sub).intersection(names):
            rows.update(indices)
            tables.update(memory_space_assignment.gathered_from(sub))

    for sub in reversed(parts):
        visit(sub)
    return [*dict.fromkeys(sorted(read, key=lambda name: (name in rows) + 2 * (name in tables)))]


def _indices_of(sub):
    """The buffers a loop loads the indices of its other accesses from."""
    body = getattr(sub, "_body", None)
    left = [n for n in body.get_nodes() if str(n.target).startswith("set_indirect")] if isinstance(body, LoopBody) else []
    found = set()
    while left:
        n = left.pop()
        found |= {n.args[1]} if n.target == "load" else set()
        left += n.all_input_nodes if n.target != "load" else []
    return found


def staged_from(name):
    """What the kernel that makes the buffer `name`, a copy a loop holds, reads; None for another buffer."""
    made = V.graph.name_to_buffer.get(name)
    node = made.get_origin_node() if made is not None else None
    if node is None or STAGED not in node.meta:
        return None
    return {dep.name for dep in made.get_read_writes().reads}


def run_in_loops(nodes):
    """{scheduler node of `nodes`, in the graph's order: the loops its kernel runs in}. A fusion's kernel is the first
    that computes a part of it."""
    origins = {node: _origins(node) for node in nodes}
    found = {id(loop): loop for node in nodes for loop in map(loop_of, filter(is_row_pick, origins[node]))
             if loop is not None and loop.rows}
    kernels = {}
    for loop in found.values():
        for fusion in loop.fusions:
            node = next((node for node in nodes if not origins[node].isdisjoint(fusion)), None)
            if node is not None:
                kernels.setdefault(node, []).append(loop)
    return kernels


def copied(nodes):
    """{scheduler node of `nodes` whose kernel runs in a loop: (the buffers it takes a few rows a trip, those held)}."""
    out = {}
    for node in run_in_loops(nodes):
        reads = sorted({dep.name for dep in node.read_writes.reads})
        by_rows = read_by_rows(node)
        parts = [name for name in reads if _real(name) in by_rows]
        out[node] = parts, [name for name in reads if staged_from(name) is not None]
    return out


def _origins(node):
    """The FX nodes that the kernel of scheduler node `node` computes something of."""
    return {o for sub in node.get_nodes() if sub.node is not None for o in sub.node.get_origins()}


def _axes_of(body, sizes, axes):
    """(variable, size, kernel axis) of each loop of `body` longer than one."""
    real = [(v, s) for v, s in zip([*body.iter_vars, *body.reduce_vars], sizes) if s != 1]
    return [(v, s, p) for (v, s), p in zip(real, axes)]


def _picked(node, axes, lengths):
    """(buffer, elements a step of the index moves it by, the kernel axes the index differs over) of each access of the
    loop `node` by an index that does; none where its loops are not the kernel's `axes`."""
    if not isinstance(getattr(node, "_body", None), LoopBody):
        return
    body = node._body.merge_loops()
    sizes = [int(s) for part in body.sizes for s in part]
    if [s for s in sizes if s != 1] != [lengths[p] for p in axes]:
        return
    at = {v: p for v, _, p in _axes_of(body, sizes, axes)}
    graph = body.root_block.graph
    for entry in body.memory_usage[MemoryUsageType.LOAD]:
        index = body.indexing_exprs[entry.index_name].expand()
        for symbol in index.free_symbols & set(body.indirect_vars):
            made = next((n for n in graph.nodes if n.op == "call_module" and n.target == f"set_{symbol}"), None)
            todo, over = list(made.all_input_nodes) if made is not None else [], set()
            while todo:
                n = todo.pop()
                if n.op == "call_module" and n.target == "get_index":
                    over |= {at[v] for v in body.indexing_exprs[n.args[0]].free_symbols & at.keys()}
                todo += n.all_input_nodes
            if over and index.coeff(symbol).is_Integer:
                yield entry.buffer_name, int(index.coeff(symbol)), [p for p in axes if p in over]


def plans(features, lengths):
    """The blocks {prefix: block} of a kernel of axes `lengths` that gathers whole rows, XLA's rows a trip
    first, or as many as a Triton tensor holds, then half as many, for a scratchpad it overflows; [] for another kernel,
    or an axis of unknown length."""
    if not all(isinstance(n, int) for n in lengths.values()):
        return []
    axes, whole = [p for p, n in lengths.items() if n != 1], {p: next_power_of_2(n) for p, n in lengths.items()}
    for sub in features.scheduler_nodes():
        for name, step, picking in _picked(sub, axes, lengths):
            if step == 1:
                continue
            outer = picking[0]
            tile = next((loop.rows for loop in loops(sub) if loop.rows and loop.outer == lengths[outer]), whole[outer])
            most = TRITON_MAX_TENSOR_NUMEL * whole[outer] // math.prod(whole.values())
            tile = min(tile, most)  # the loop steps by the exact rows, in a block of the next power of two
            return [{**whole, outer: tile >> i} for i in range(3) if tile >> i]
    return []
