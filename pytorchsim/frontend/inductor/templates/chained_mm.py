"""Two matmuls in one kernel, the first the A of the second (an MLP's up and down projections) with the loops between
them, where XLA fuses both: `fuse`, which runs behind Inductor's fusion, asks matmul_fusion.py; `fit` gives the kernel
the template that makes A inside the loop over K, in the window XLA takes for the pair."""

import contextlib
import functools
import itertools
import math

import sympy
from torch._dynamo.utils import counters
from torch._inductor import ir
from torch._inductor.custom_graph_pass import CustomSchedulerPass, get_hash_for_files
from torch._inductor.kernel.mm import mm_template
from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2
from torch._inductor.scheduler import FusedSchedulerNode, SchedulerNode
from torch._inductor.select_algorithm import TritonTemplate
from torch._inductor.virtualized import V
from triton._utils import TRITON_MAX_TENSOR_NUMEL

from pytorchsim import config
from pytorchsim.frontend.decomposition.softmax import reads_rows
from pytorchsim.frontend.inductor import matmul_fusion, memory_space_assignment
from pytorchsim.frontend.inductor.gemm_tiles import is_held
from pytorchsim.frontend.inductor.matmul_fusion import Chain, Loop, Read
from pytorchsim.frontend.inductor.matmul_window import CHUNK, Matmul, Side, chained_matmul_of, window_bytes
from pytorchsim.frontend.inductor.templates.mm import batched_bmm_template, restate, windowed_bmm_grid, windowed_mm_grid

logger = config.setup_logger()

# x is loaded for each window of columns. xindex is a name load_input assigns, of one shape before a loop and after it.
CHAINED_MM = r"""
{{def_kernel("X", "W", "B")}}
    {% set batched = BLOCK_Q is defined %}
    {% set several = batched and BLOCK_Q > 1 %}
    {% set each = "None, " if several else "" %}
    {% set at_q, read_q = (("matrix",), ("x_matrix",)) if batched else ((), ()) %}
    {% set block_q = ("BLOCK_Q",) if several else () %}
    M = {{size("X", -2)}}
    J = {{size("X", -1)}}
    K = {{size("B", -2)}}
    N = {{size("B", -1)}}

    rm = tl.program_id(0).to(INDEX_DTYPE) * WINDOW_M + tl.arange(0, BLOCK_M).to(INDEX_DTYPE)
    rj = tl.arange(0, BLOCK_J).to(INDEX_DTYPE)
    rk = tl.arange(0, BLOCK_K).to(INDEX_DTYPE)
    row = rm[{{each}}:, None]
    row_mask = (row < M){% if WINDOW_M < BLOCK_M %} & (row < (tl.program_id(0) + 1) * WINDOW_M){% endif %}
    {% if several %}
    BATCH = {{size("X", 0)}}
    matrix = (tl.program_id(1).to(INDEX_DTYPE) * WINDOW_Q + tl.arange(0, BLOCK_Q).to(INDEX_DTYPE))[:, None, None]
    row_mask = row_mask & (matrix < BATCH)
    {% if WINDOW_Q < BLOCK_Q %}
    row_mask = row_mask & (matrix < (tl.program_id(1) + 1) * WINDOW_Q)
    {% endif %}
    x_matrix = matrix % BATCH
    {% elif batched %}
    matrix = x_matrix = tl.program_id(1).to(INDEX_DTYPE)
    {% endif %}
    {% if BLOCK_J != WHOLE_J %}
    x_mask = rj[{{each}}None, :] < J
    {% endif %}
    for n_idx in range(0, tl.cdiv(N, WINDOW_N)):
        rn = n_idx * WINDOW_N + tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
        x_row = (rm % M)[{{each}}:, None]
        x_column = rj[{{each}}None, :]
        {{load_input("X", "x", read_q + ("x_row", "x_column"), mask=None if BLOCK_J == WHOLE_J else "x_mask",
                     indent_width=8, index_shape=block_q + ("BLOCK_M", "BLOCK_J"))}}
        xindex = {{"matrix + " if several}}rk[{{each}}:, None] + rn[{{each}}None, :]
        acc = tl.zeros(({{"BLOCK_Q, " if several}}BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
        for k_idx in range(0, tl.cdiv(K, WINDOW_K)):
            middle = rk[{{each}}None, :] + k_idx * WINDOW_K
            {% if not EVEN_K %}
            k_mask = (rk < K - k_idx * WINDOW_K) & (rk < WINDOW_K)
            b_mask = k_mask[{{each}}:, None]
            {% endif %}
            {% if BLOCK_J != WHOLE_J or not EVEN_K %}
            w_mask = (rj[{{each}}:, None] < J){% if not EVEN_K %} & k_mask[{{each}}None, :]{% endif %}
            {% endif %}
            idx_m = rj[{{each}}:, None]
            idx_n = middle
            {{load_input("W", "w", read_q + ("idx_m", "idx_n"),
                         mask=None if BLOCK_J == WHOLE_J and EVEN_K else "w_mask", indent_width=12,
                         index_shape=block_q + ("BLOCK_J", "BLOCK_K"))}}
            part = tl.dot(x, w, allow_tf32=ALLOW_TF32)
            a_mask = row_mask{% if not EVEN_K %} & k_mask[{{each}}None, :]{% endif %}
            {{made_a("a", at_q + ("row", "middle"), "part", "a_mask", indent_width=12,
                     val_shape=block_q + ("BLOCK_M", "BLOCK_K"))}}
            idx_m = rk[{{each}}:, None] + k_idx * WINDOW_K
            idx_n = (rn % N)[{{each}}None, :]
            {{load_input("B", "b", read_q + ("idx_m", "idx_n"), mask=None if EVEN_K else "b_mask", indent_width=12,
                         index_shape=block_q + ("BLOCK_K", "BLOCK_N"))}}
            acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)

        column = rn[{{each}}None, :]
        mask = row_mask & (column < N){% if WINDOW_N < BLOCK_N %} & (column < (n_idx + 1) * WINDOW_N){% endif %}
        {{store_output(at_q + ("row", "column"), "acc", "mask", indent_width=8,
                       val_shape=block_q + ("BLOCK_M", "BLOCK_N"))}}
"""


chained_mm_template = TritonTemplate(name="chained_mm", grid=windowed_mm_grid, source=CHAINED_MM,
                                     cache_codegen_enabled_for_template=True, prologue_loads_all_inputs=True)


class FuseChained(CustomSchedulerPass):
    """`fuse`, as Inductor's pass behind its fusion."""

    def __call__(self, nodes):
        return fuse(nodes)

    def uuid(self):
        return get_hash_for_files((__file__, matmul_fusion.__file__))


def fuse(nodes):
    """Inductor's kernels `nodes`, a loop that reads two matmuls in the kernel XLA puts it in, and each matmul whose A
    XLA makes in the kernel of the matmul, by another, with that one and the loops between them."""
    scheduler = V.graph.scheduler
    for down in [sub for group in nodes for sub in group.get_nodes() if _is_matmul(sub)]:
        several = len(down.node.get_size()) == 3
        if not several:
            nodes = _regroup(scheduler, nodes, _placed(scheduler, down))
        if (moved := (_chained_batch if several else _chained)(scheduler, down)) is None:
            continue
        last = scheduler.name_to_fused_node[down.get_name()].get_nodes()
        nodes = _regroup(scheduler, nodes, [[*moved, *(sub for sub in last if sub not in moved)]])
        counters["inductor"]["npu_chained_matmuls"] += 1
        logger.info("[mm fusion] %s with %s", down.get_name(), [sub.get_name() for sub in moved])
    return nodes


def _regroup(scheduler, nodes, kernels):
    """The kernels `nodes` with each of `kernels`, lists of scheduler nodes, as one, and what else was with any of them
    as it was."""
    taken = {sub for subs in kernels for sub in subs}
    groups = dict.fromkeys(scheduler.name_to_fused_node[sub.get_name()] for sub in taken)
    if all(any(set(group.get_nodes()) == set(subs) for group in groups) for subs in kernels):
        return nodes
    kernels = [*kernels, *([sub for sub in group.get_nodes() if sub not in taken] for group in groups)]
    made = [subs[0] if len(subs) == 1 else FusedSchedulerNode(scheduler, subs) for subs in kernels if subs]
    for kernel in made:
        scheduler.name_to_fused_node.update((sub.get_name(), kernel) for sub in kernel.get_nodes())
    return scheduler.topological_sort_schedule([group for group in nodes if group not in groups] + made)


def _placed(scheduler, down):
    """The kernels of two matmuls and of `down`, whose A a loop makes of both, one through another loop, with these two
    loops where XLA puts them (matmul_fusion.takes_product); [] where `down` has no such A."""
    a = down.node.inputs[-2]
    size = tuple(int(n) for n in a.get_size())
    paths = sorted(_paths(scheduler, a.get_name(), down, size), key=len, reverse=True)
    if [len(path) for path in paths] != [3, 2] or not _is_whole(a, paths[0][-1].node):
        return []
    (first, before, product), (second, _) = paths
    inner = [int(sub.node.inputs[-2].get_size()[1]) for sub in (first, second)]
    biased = [len(sub.node.inputs) > 2 for sub in (first, second)]
    if inner[0] != inner[1] or biased[0] != biased[1]:
        return []
    ops = [_loops(loop, value.node.get_name(), size)[0].ops for loop, value in ((before, first), (product, before))]
    taker = matmul_fusion.takes_product(size[0], inner[0], size[1], biased[0], *ops)
    ahead, behind = {"first": ([], [[before, product], []]), "second": ([], [[before], [product]]),
                     "reader": ([before, product], [[], []])}[taker]
    with _apart(scheduler, (first, second, before, product)):
        fits = all(_fits_behind(scheduler, sub, loops) for sub, loops in zip((first, second), behind)) and all(
            itertools.starmap(scheduler.can_fuse_vertical, itertools.pairwise([*ahead, down] if ahead else [])))
    if not fits:
        return []
    own = [[sub for sub in scheduler.name_to_fused_node[matmul.get_name()].get_nodes() if sub not in (before, product)]
           for matmul in (first, second, down)]
    logger.info("[mm fusion] %s of %s goes to the %s", product.get_name(), down.get_name(), taker)
    return [[*own[0], *behind[0]], [*own[1], *behind[1]], [*ahead, *own[2]]]


@contextlib.contextmanager
def _apart(scheduler, subs):
    """Each of the scheduler nodes `subs` a kernel of its own for what the scheduler asks of its kernels, whatever
    Inductor has fused it with."""
    held = {sub.get_name(): scheduler.name_to_fused_node[sub.get_name()] for sub in subs}
    scheduler.name_to_fused_node.update((sub.get_name(), sub) for sub in subs)
    try:
        yield
    finally:
        scheduler.name_to_fused_node.update(held)


def _is_matmul(sub):
    """Whether scheduler node `sub` is the template of a matmul of two bf16 or f16 matrices, or of several pairs, in fp32
    too, of more than one row, which XLA has as a convolution: one of a row is a reduction there."""
    node = sub.node
    if not sub.is_template() or not isinstance(node, ir.TritonTemplateBuffer) or node.make_kernel_render is None or (
            node.get_device().type != "npu"):
        return False
    _, render = node.make_kernel_render(node)
    sizes = [n for x in (node, *node.inputs[-2:]) for n in x.get_size()]
    widths = {mm_template.template: (2,), batched_bmm_template.template: (2, 4)}.get(render.args[0], ())
    return (node.inputs[-1].get_dtype().is_floating_point and node.inputs[-1].get_dtype().itemsize in widths
            and all(isinstance(n, (int, sympy.Integer)) and n > 1 for n in sizes))


def _readers(scheduler, name):
    """The scheduler nodes that read buffer `name`, the graph's output one."""
    return {user.node for user in scheduler.name_to_buf[name].users} if name in scheduler.name_to_buf else set()


def _is_whole(x, node):
    """Whether `x`, what a template reads, is the buffer that `node` makes as it lies, but for dimensions of one."""
    axes = lambda layout: ([(n, step) for n, step in zip(layout.size, layout.stride) if n != 1], layout.offset)
    return axes(x.get_layout()) == axes(node.get_layout())


def _fits_behind(scheduler, up, subs):
    """Whether each of the loops `subs`, one behind another, can follow the tile of the matmul template `up`."""
    backend = scheduler.get_backend(up.node.get_device())
    return all(backend.can_follow(up, sub) for sub in subs) and all(
        scheduler.can_fuse_vertical(before, sub) for before, sub in zip(subs, subs[1:]))


def _is_loop(sub, size):
    """Whether scheduler node `sub` is a loop over the elements of a matrix, or several, `size`, that reduces nothing."""
    return (type(sub) is SchedulerNode and not sub.is_template() and not sub.is_reduction() and not reads_rows(sub)
            and isinstance(sub.node, ir.ComputedBuffer) and isinstance(sub.node.data, ir.Pointwise)
            and sub.node.get_numel() == math.prod(size))


def _paths(scheduler, name, reader, size):
    """[[a matmul, the loops behind it, the last of which makes buffer `name`]] of the matmuls of `size` that are read
    by nothing else on the way to `reader`, in the order of the graph."""
    made = scheduler.name_to_buf.get(name)
    sub = made and made.defining_op
    if sub is None or _readers(scheduler, name) != {reader}:
        return []
    if _is_matmul(sub):
        return [[sub]] if tuple(sub.node.get_size()) == tuple(size) else []
    if not _is_loop(sub, size):
        return []
    found = [[*path, sub] for read in sorted({dep.name for dep in sub.read_writes.reads})
             for path in _paths(scheduler, read, sub, size)]
    order = {op.get_operation_name(): i for i, op in enumerate(V.graph.operations)}
    return sorted(found, key=lambda path: order[path[0].node.get_operation_name()])


def _loops(sub, value, size):
    """What matmul_fusion.Chain takes of the loop `sub` over a matrix `size` behind buffer `value`: a Loop, and one more
    for the conversion where it widens to f32, as XLA adds a bias. A conversion costs nothing."""
    pack = lambda dtype: max(4 // dtype.itemsize, 1)
    reads, itemsize = [], V.graph.get_dtype(value).itemsize if value else 2
    for name, walk in memory_space_assignment._walks(sub):
        if name == value or name in sub.get_buffer_names():
            continue
        loops = memory_space_assignment._along(size, [(n, step) for n, step in walk.axes or () if n != 1])
        over = [step != 0 for _, step in loops]
        if over != [False, False]:
            axis = {(True, False): "m", (False, True): "n"}.get(tuple(over))
            reads.append(Read(name, pack(V.graph.get_dtype(name)), axis))
    free = memory_space_assignment.FREE_OPS | {"to_dtype"}
    ops = tuple((op, count) for op, count in sub._body.op_counts.items() if op not in free)
    out, reads = pack(sub.node.get_dtype()), tuple(dict.fromkeys(reads))
    return [Loop(reads, ops, 1, True), Loop(pack=out)] if itemsize == 4 and out > 1 else [Loop(reads, ops, out)]


def _behind(node, size):
    """The Loops of what the matmul template `node` adds itself: a bias, in f32."""
    *bias, _, _ = node.inputs
    axis = lambda x: None if x.get_layout().stride[0] else "n"
    return [loop for x in bias for loop in (
        Loop((Read(x.get_name(), max(4 // x.get_dtype().itemsize, 1), axis(x)),), (("add", 1),), 1, True), Loop())]


def _chained(scheduler, down):
    """The scheduler nodes that XLA has in the kernel of the matmul `down` to make its A, one of them a matmul; None
    where it has none. Of two matmuls the loops between read, the one whose kernel has these loops, or the later one:
    XLA takes the larger id of equals."""
    group = scheduler.name_to_fused_node[down.get_name()].get_nodes()
    a, (m, n) = down.node.inputs[-2], (int(size) for size in down.node.get_size())
    size = m, int(a.get_size()[1])
    behind = group[group.index(down) + 1:]
    alone = sum(sub.is_template() for sub in group) == 1
    if not alone or not all(_is_loop(sub, (m, n)) for sub in behind):
        return None
    paths = _paths(scheduler, a.get_name(), down, size)
    if not paths or not _is_whole(a, paths[-1][-1].node):
        return None
    last = next((path for path in paths if path[-1] in scheduler.name_to_fused_node[path[0].get_name()].get_nodes()),
                paths[-1])
    (up, *between), others = last, [path for path in paths if path is not last]
    if not _fits_behind(scheduler, up, between) or between and not scheduler.can_fuse_vertical(up, between[0]):
        return None
    x = up.node.inputs[-2].get_name()
    norm = scheduler.name_to_buf[x].defining_op if x in scheduler.name_to_buf else None
    inner_k = int(up.node.inputs[-2].get_size()[1])
    norm = _loops(norm, None, (m, inner_k))[0] if norm is not None and _is_loop(norm, (m, inner_k)) else None
    chain = Chain(m, inner_k, size[1], n, _behind(up.node, size) + _all_loops(up, between, size),
                  _behind(down.node, (m, n)) + _all_loops(down, behind, (m, n)), norm, len(_readers(scheduler, x)))
    if (met := chain.meets()) is None:
        return None
    if met == 0:
        ahead = [path[1:] for path in others if _fits_behind(scheduler, up, path[1:])]
        between = [*(sub for loops in ahead for sub in loops if sub not in between), *between]
    own = scheduler.name_to_fused_node[up.get_name()].get_nodes()
    return [*own[:own.index(up)], up, *dict.fromkeys(between)]


def _chained_batch(scheduler, down):
    """`_chained` of a matmul of several matrices: XLA fuses into it, at any size, the one matmul its A is computed from
    where nothing else reads that, unless a loop between them has the matrices over other lanes."""
    group = scheduler.name_to_fused_node[down.get_name()].get_nodes()
    a, size = down.node.inputs[-2], tuple(int(n) for n in down.node.inputs[-2].get_size())
    paths = _paths(scheduler, a.get_name(), down, size)
    if sum(sub.is_template() for sub in group) != 1 or len(paths) != 1 or not _is_whole(a, paths[0][-1].node):
        return None
    (up, *between), = paths
    if any(map(memory_space_assignment.copies_to_other_lanes, between)) or not _fits_behind(scheduler, up, between):
        return None
    own = scheduler.name_to_fused_node[up.get_name()].get_nodes()
    return [*own[:own.index(up) + 1], *between] if sum(sub.is_template() for sub in own) == 1 else None


def _all_loops(first, subs, size):
    """The Loops of the loops `subs`, each behind the one before it and the first behind `first`."""
    return [loop for before, sub in zip((first, *subs), subs) for loop in _loops(sub, before.node.get_name(), size)]


def fit(kernel, node):
    """The render of the kernel of scheduler node `node` for its two matmuls: its template the one above, in the window
    XLA takes for the pair (chained_matmul_of), whose longest side is halved until its tiles fit in the scratchpad."""
    hint = lambda size: int(V.graph.sizevars.optimization_hint(size))
    first, last = memory_space_assignment.made_inside(node.get_nodes())
    up, down = (next(sub for sub in subs if sub.is_template()) for subs in (first, last))
    inner, _ = up.node.make_kernel_render(up.node)
    *bias, _, b = kernel.input_nodes
    x, w = inner.input_nodes[-2:]
    (*batch, m, j), (*_, k, n), size = map(hint, x.get_size()), map(hint, b.get_size()), b.get_dtype().itemsize
    matrices = math.prod(batch)
    kernel.input_nodes, kernel.inner = [*bias, x, w, b], inner
    kernel.made_name = down.node.inputs[-2].get_name()
    kernel.epilogues = first[first.index(up) + 1:], last[last.index(down) + 1:]
    gemm, turned = (m, n, k), {"m": "m", "n": "k", "k": j, "1": "1"}
    matmul = chained_matmul_of(node, m, n, k, j, matrices) or Matmul(
        m, n, k, a=Side(()), batch=matrices, inner=Matmul(m, k, j, outputs=(), batch=matrices))
    tiles = memory_space_assignment.template_tiles
    held = [(4, "m", "K", False), (size, "m", "K", False), *(tiles(node, nodes=last) or [(size, "k", "n", False)])]
    held += [(width, turned[rows], turned[columns], slot) for width, rows, columns, slot in
             tiles(node, nodes=first) or [(size, "m", "k", False), (size, "k", "n", False)]]
    *steps, several = matmul.window(window_bytes()) or (CHUNK, CHUNK, CHUNK, 1)
    block_j = next_power_of_2(max(j, 8))
    while True:
        window = tuple(next_power_of_2(max(d, 8)) if w >= d else w for w, d in zip(steps, gemm))
        blocks = tuple(map(next_power_of_2, window))
        if is_held(several, window, gemm, 4, size, held) and next_power_of_2(several) * max(
                blocks[0], blocks[2]) * block_j <= TRITON_MAX_TENSOR_NUMEL:
            break
        if several > 1:
            several = ceildiv(several, 2)
            continue
        longest = max(range(3), key=steps.__getitem__)
        if steps[longest] <= CHUNK:
            raise RuntimeError(f"{node.get_name()}: no tile of its two matmuls {m}x{j}x{k}x{n} fits beside {held}")
        steps = tuple(ceildiv(step, 2 * CHUNK) * CHUNK if i == longest else step for i, step in enumerate(steps))
    logger.info("[mm tile] %s: %s of %s, window %s, %d of %d matrices, beside %s", node.get_name(), blocks, gemm, steps,
                several, matrices, held)
    kernel.grid_fn = windowed_bmm_grid if batch else windowed_mm_grid
    restate(kernel, {**(dict(BLOCK_Q=next_power_of_2(several), WINDOW_Q=several) if batch else {}),
                     **dict(zip(("BLOCK_M", "BLOCK_N", "BLOCK_K"), blocks)),
                     **dict(zip(("WINDOW_M", "WINDOW_N", "WINDOW_K"), window)), "BLOCK_J": block_j, "WHOLE_J": j,
                     "EVEN_K": k % window[2] == 0 and window[2] == blocks[2]})
    return functools.partial(kernel.render, chained_mm_template.template, kernel.meta)
